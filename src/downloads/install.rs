//! Shared transport, verification, and atomic package publication.
use super::catalog::{Download, File, Package, Release, Source};
use crate::{ErrorKind, RathError, staging};
use sha2::{Digest, Sha256};
use std::{
    io,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const LIMIT: u64 = 192 * 1024 * 1024;

const OP: &str = "install_package";

/// The added CPU checkpoints are larger than the original vision/tool bundles.
fn file_limit(package: Package) -> u64 {
    match package {
        Package::Kokoro => 384 * 1024 * 1024,
        Package::WhisperTurbo => 640 * 1024 * 1024,
        _ => LIMIT,
    }
}

impl Package {
    fn error(self, kind: ErrorKind, message: impl std::fmt::Display) -> RathError {
        RathError::new(kind, format!("{}: {message}", self.label())).with_operation(OP)
    }

    fn io(self, what: impl std::fmt::Display, error: io::Error) -> RathError {
        self.error(ErrorKind::Other, format_args!("{what}: {error}"))
    }

    /// Preserves the response status and transport cause without retaining the request or redirect URL.
    fn network(self, error: reqwest::Error) -> RathError {
        let message = if let Some(status) = error.status() {
            format!("download returned HTTP {status}")
        } else if error.is_timeout() {
            "download timed out".into()
        } else if error.is_redirect() {
            "release redirect failed the HTTPS host or redirect limit check".into()
        } else {
            "could not fetch the pinned release".into()
        };
        self.error(ErrorKind::Transport, message)
            .with_source(RathError::new(
                ErrorKind::Transport,
                error.without_url().to_string(),
            ))
    }
}

/// Installs a pinned package in a versioned subdirectory of an application-owned directory.
///
/// An installed package is reused after verification. Incomplete or modified packages
/// return an error and are preserved. An FFmpeg package contains the paired executables
/// for the current platform. Media processors check tool capabilities when opened.
pub async fn install(package: Package, directory: impl AsRef<Path>) -> Result<PathBuf, RathError> {
    let release = package.release().ok_or_else(|| {
        package.error(
            ErrorKind::UnsupportedCapability,
            "no pinned release is available for this platform",
        )
    })?;
    let root = std::path::absolute(directory.as_ref())
        .map_err(|error| package.io("resolve package directory", error))?;
    let target = root.join(release.directory);
    match tokio::fs::symlink_metadata(&target).await {
        Ok(_) => {
            verify(package, release, &target).await?;
            return Ok(target);
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(package.io("inspect installed release", error)),
    }
    let client = client(package)?;
    provision(package, release, &root, async |download, path| {
        fetch(package, &client, download.url, path).await
    })
    .await
}

/// Checks a caller-supplied installed model without downloading or changing it.
#[cfg(feature = "local-speech")]
pub(crate) async fn verify_installed(package: Package, directory: &Path) -> Result<(), RathError> {
    let release = package.release().ok_or_else(|| {
        package.error(
            ErrorKind::UnsupportedCapability,
            "pinned package unavailable",
        )
    })?;
    verify(package, release, directory).await
}

fn client(package: Package) -> Result<reqwest::Client, RathError> {
    reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(
            if matches!(package, Package::Kokoro | Package::WhisperTurbo) {
                600
            } else {
                120
            },
        ))
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() < 5
                && attempt.url().scheme() == "https"
                && attempt
                    .url()
                    .host_str()
                    .is_some_and(|host| package.trusted_host(host))
            {
                attempt.follow()
            } else {
                attempt.error("untrusted package redirect")
            }
        }))
        .build()
        .map_err(|error| package.network(error))
}

/// Streams bounded downloads into new staged files, including responses without Content-Length.
async fn fetch(
    package: Package,
    client: &reqwest::Client,
    url: &str,
    path: &Path,
) -> Result<(), RathError> {
    let mut response = client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|error| package.network(error))?;
    let limit = file_limit(package);
    if response.content_length().is_some_and(|size| size > limit) {
        return Err(package.error(
            ErrorKind::InvalidResponse,
            "download exceeds release size limit",
        ));
    }
    let mut file = tokio::fs::File::create_new(path)
        .await
        .map_err(|e| package.io("create staged download", e))?;
    let mut size = 0u64;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| package.network(error))?
    {
        size += chunk.len() as u64;
        if size > limit {
            return Err(package.error(
                ErrorKind::InvalidResponse,
                "download exceeded release size limit",
            ));
        }
        file.write_all(&chunk)
            .await
            .map_err(|e| package.io("write staged download", e))?;
    }
    file.flush()
        .await
        .map_err(|e| package.io("flush staged download", e))
}

/// Hashes a bounded regular file before it can be published or reused.
async fn verify_file(package: Package, directory: &Path, pin: &File) -> Result<(), RathError> {
    let path = directory.join(pin.name);
    let meta = tokio::fs::symlink_metadata(&path)
        .await
        .map_err(|e| package.io(format_args!("inspect {}", pin.name), e))?;
    let limit = file_limit(package);
    if !meta.is_file() || meta.len() == 0 || meta.len() > limit {
        return Err(package.error(
            ErrorKind::InvalidResponse,
            format_args!(
                "{} must be a nonempty regular file within the size limit",
                pin.name
            ),
        ));
    }
    let mut file = tokio::fs::File::open(&path)
        .await
        .map_err(|e| package.io(format_args!("read {}", pin.name), e))?
        .take(limit + 1);
    let mut hash = Sha256::new();
    let mut buf = vec![0; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| package.io(format_args!("hash {}", pin.name), e))?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if file.limit() == 0 || format!("{:x}", hash.finalize()) != pin.sha256 {
        return Err(package.error(
            ErrorKind::InvalidResponse,
            format_args!(
                "{} failed pinned SHA-256 verification or exceeds the size limit",
                pin.name
            ),
        ));
    }
    Ok(())
}

/// Verifies a candidate package directory before use.
async fn verify(package: Package, release: &Release, path: &Path) -> Result<(), RathError> {
    if !tokio::fs::symlink_metadata(path)
        .await
        .map_err(|e| package.io("inspect release directory", e))?
        .is_dir()
    {
        return Err(package.error(
            ErrorKind::InvalidResponse,
            "release must be a regular directory",
        ));
    }
    for file in release.files() {
        verify_file(package, path, file).await?;
        #[cfg(unix)]
        if package == Package::Ffmpeg {
            use std::os::unix::fs::PermissionsExt;
            let metadata = tokio::fs::symlink_metadata(path.join(file.name))
                .await
                .map_err(|e| package.io(format_args!("inspect {} permissions", file.name), e))?;
            if metadata.permissions().mode() & 0o111 == 0 {
                return Err(package.error(
                    ErrorKind::InvalidResponse,
                    format_args!("{} is missing execute permission", file.name),
                ));
            }
        }
    }
    Ok(())
}

/// Publishes a complete verified release and rechecks a concurrent winner before reuse.
async fn provision<F>(
    package: Package,
    release: &Release,
    root: &Path,
    download: F,
) -> Result<PathBuf, RathError>
where
    F: AsyncFn(&Download, &Path) -> Result<(), RathError>,
{
    tokio::fs::create_dir_all(root)
        .await
        .map_err(|e| package.io("create package directory", e))?;
    staging::run(
        OP,
        Some(root.to_owned()),
        |e| package.io("create private package staging directory", e),
        |e, installed| {
            package.io(
                if installed {
                    "package installed; staging cleanup failed"
                } else {
                    "staging cleanup failed"
                },
                e,
            )
        },
        async |stage| {
            let pending = stage.join("package");
            tokio::fs::create_dir(&pending)
                .await
                .map_err(|e| package.io("create staged package", e))?;
            populate(package, release, &pending, &download).await?;
            let target = root.join(release.directory);
            for file in release.files() {
                verify_file(package, &pending, file).await?;
            }
            #[cfg(unix)]
            if package == Package::Ffmpeg {
                use std::os::unix::fs::PermissionsExt;
                for file in release.files() {
                    tokio::fs::set_permissions(
                        pending.join(file.name),
                        std::fs::Permissions::from_mode(0o755),
                    )
                    .await
                    .map_err(|e| {
                        package.io(format_args!("set execute permission on {}", file.name), e)
                    })?;
                }
            }
            match publish(pending, target.clone()).await {
                Ok(()) => Ok(target),
                Err(error) => {
                    if tokio::fs::symlink_metadata(&target).await.is_ok() {
                        verify(package, release, &target).await?;
                        Ok(target)
                    } else {
                        Err(package.io("publish package directory", error))
                    }
                }
            }
        },
    )
    .await
}

/// The staging directory lives beside the target, so a rename publishes the whole package at once.
async fn publish(pending: PathBuf, target: PathBuf) -> io::Result<()> {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "redox"
    ))]
    {
        tokio::task::spawn_blocking(move || {
            use rustix::fs::{CWD, RenameFlags, renameat_with};
            renameat_with(CWD, &pending, CWD, &target, RenameFlags::NOREPLACE)
                .map_err(io::Error::from)
        })
        .await
        .map_err(io::Error::other)?
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "redox"
    )))]
    {
        tokio::fs::rename(pending, target).await
    }
}

/// Fetches the manifest's files or verifies and unpacks its archive inside the private staging area.
async fn populate<F>(
    package: Package,
    release: &Release,
    stage: &Path,
    download: &F,
) -> Result<(), RathError>
where
    F: AsyncFn(&Download, &Path) -> Result<(), RathError>,
{
    match &release.source {
        Source::Direct(files) => {
            for file in *files {
                download(file, &stage.join(file.file.name)).await?;
            }
            Ok(())
        }
        Source::TarXz { archive, members } => {
            let path = stage.join(archive.file.name);
            download(archive, &path).await?;
            verify_file(package, stage, &archive.file).await?;
            let dir = stage.to_owned();
            let input = path.clone();
            let members = *members;
            tokio::task::spawn_blocking(move || {
                use std::io::Read;
                let file = std::fs::File::open(input)
                    .map_err(|e| package.io("open verified archive", e))?;
                let decoded = lzma_rust2::XzReader::new(file, false).take(1024 * 1024 * 1024);
                extract_entries(package, &dir, decoded, members)
            })
            .await
            .map_err(io::Error::other)
            .map_err(|e| package.io("extract verified archive", e))??;
            tokio::fs::remove_file(path)
                .await
                .map_err(|e| package.io("remove transport archive", e))
        }
    }
}

/// Copies only expected top-level regular files to fixed fresh paths.
fn extract_entries(
    package: Package,
    stage: &Path,
    reader: impl io::Read,
    members: &[File],
) -> Result<(), RathError> {
    let io = |e| package.io("extract release archive", e);
    for entry in tar::Archive::new(reader).entries().map_err(io)? {
        let mut entry = entry.map_err(io)?;
        let path = entry.path().map_err(io)?;
        let file = members
            .iter()
            .find(|member| path.as_os_str() == member.name)
            .ok_or_else(|| {
                package.error(
                    ErrorKind::InvalidResponse,
                    "unexpected file in release archive",
                )
            })?;
        if !entry.header().entry_type().is_file() || entry.size() == 0 || entry.size() > LIMIT {
            return Err(package.error(
                ErrorKind::InvalidResponse,
                "archive member must be a nonempty regular file within the size limit",
            ));
        }
        let mut dest = std::fs::File::create_new(stage.join(file.name)).map_err(io)?;
        io::copy(&mut entry, &mut dest).map_err(io)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/install.rs"]
mod tests;
