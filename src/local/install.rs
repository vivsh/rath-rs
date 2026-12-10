//! Opt-in installation of checksum-pinned standalone FFmpeg tools.
use super::{MediaProcessor, client::resolve, diagnostic::*, tools};
use crate::RathError;
use sha2::{Digest, Sha256};
use std::{
    io,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const OP: &str = "install_local_tools";
const MAC_RELEASE: &str = "shaka-n8.1.2-2";
const LINUX_RELEASE: &str = "jellyfin-ffmpeg_8.1.3-2_portable_linux64-gpl";
const LINUX_ORIGIN: &str = "https://github.com/jellyfin/jellyfin-ffmpeg/releases/download/v8.1.3-2";
const ARCHIVE_HASH: &str = "1df84d04c4322902dba81c290508cdf3d89524d210b9fe03154bea6c4e3bfbb6";
const LINUX_HASHES: [&str; 2] = [
    "c03a86655431dd0bc2412f0c98c9712445b63c17daee3a9a6e4008c962a56ad1",
    "72733c695f2445f61f79a7b6b68a02a05523c032f28f63649cdfdb2df8cb0622",
];
const LIMIT: u64 = 192 * 1024 * 1024;
const ORIGIN: &str =
    "https://github.com/shaka-project/static-ffmpeg-binaries/releases/download/n8.1.2-2";

/// The reviewed upstream raw-executable suffix and its two SHA-256 digests.
fn distribution() -> Option<(&'static str, [&'static str; 2])> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some((
            MAC_RELEASE,
            [
                "bae78d9849a6e99eadcc83872f4de68adbd149d0847290bbada612d25c12f15e",
                "e510a6099182ab55ab062f7e29d3662e587a954a39d0bbae0c6aa3ad110b5478",
            ],
        )),
        ("linux", "x86_64") if cfg!(target_env = "gnu") => Some((LINUX_RELEASE, LINUX_HASHES)),
        _ => None,
    }
}
fn error(issue: LocalIssue, msg: &str) -> RathError {
    LocalMediaDiagnostic::new(LocalStage::Provisioning, issue).error(OP, msg)
}
fn io(e: io::Error) -> RathError {
    io_error(OP, LocalStage::Provisioning, e)
}
fn pair(dir: &Path) -> MediaProcessor {
    MediaProcessor::with_pair(dir.join("ffmpeg"), dir.join("ffprobe"))
}
/// Hash a regular file before it is ever executed, including on reuse.
async fn verify_file(path: &Path, expected: &str) -> Result<(), RathError> {
    let m = tokio::fs::symlink_metadata(path).await.map_err(io)?;
    if !m.is_file() || m.len() == 0 || m.len() > LIMIT {
        return Err(error(
            LocalIssue::IntegrityFailure,
            "Managed tool is not a regular file of the expected size",
        ));
    }
    let mut f = tokio::fs::File::open(path).await.map_err(io)?;
    let mut hash = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = f.read(&mut buf).await.map_err(io)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if format!("{:x}", hash.finalize()) != expected {
        return Err(error(
            LocalIssue::IntegrityFailure,
            "Managed executable SHA-256 differs from the pinned release",
        ));
    }
    Ok(())
}
/// Recheck both installed files before executing them, then verify the supported profile.
async fn verified(dir: &Path, hashes: [&str; 2]) -> Result<MediaProcessor, RathError> {
    if !tokio::fs::symlink_metadata(dir).await.map_err(io)?.is_dir() {
        return Err(error(
            LocalIssue::IntegrityFailure,
            "Managed release must be a regular directory",
        ));
    }
    let c = pair(dir);
    verify_file(&c.ffmpeg, hashes[0]).await?;
    verify_file(&c.ffprobe, hashes[1]).await?;
    tools::check(&c).await?;
    Ok(c)
}
fn missing(e: &RathError) -> bool {
    e.local_media()
        .is_some_and(|d| d.issue == LocalIssue::MissingTool)
}
/// Resolve a managed or system pair and provision only when at least one system tool is missing.
pub(super) async fn create(root: &Path) -> Result<MediaProcessor, RathError> {
    let root = std::path::absolute(root).map_err(io)?;
    if let Some((release, hashes)) = distribution() {
        let target = root.join(release);
        match tokio::fs::symlink_metadata(&target).await {
            Ok(_) => return verified(&target, hashes).await,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io(e)),
        }
    }
    match (
        resolve(Tool::Ffmpeg, None).await,
        resolve(Tool::Ffprobe, None).await,
    ) {
        (Ok(ffmpeg), Ok(ffprobe)) => {
            let c = MediaProcessor::with_pair(ffmpeg, ffprobe);
            tools::check(&c).await?;
            return Ok(c);
        }
        (Err(e), _) if !missing(&e) => return Err(e),
        (_, Err(e)) if !missing(&e) => return Err(e),
        _ => {}
    }
    let (release, hashes) = distribution().ok_or_else(|| {
        error(
            LocalIssue::UnsupportedPlatform,
            "No managed FFmpeg build for this target; supply installed tools",
        )
    })?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(120))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() < 5
                && attempt.url().scheme() == "https"
                && matches!(
                    attempt.url().host_str(),
                    Some(
                        "github.com"
                            | "release-assets.githubusercontent.com"
                            | "objects.githubusercontent.com"
                    )
                )
            {
                attempt.follow()
            } else {
                attempt.error("untrusted release redirect")
            }
        }))
        .build()
        .map_err(network)?;
    provision(&root, &root.join(release), hashes, async |stage| {
        if release == LINUX_RELEASE {
            install_linux(&client, stage).await?;
        } else {
            for tool in [Tool::Ffmpeg, Tool::Ffprobe] {
                download(
                    &client,
                    &format!("{ORIGIN}/{}-osx-arm64", tool.name()),
                    &stage.join(tool.name()),
                )
                .await?;
            }
        }
        Ok(())
    })
    .await
}
/// Preserve download status and the transport cause without storing the release redirect URL.
fn network(e: reqwest::Error) -> RathError {
    let message = if let Some(s) = e.status() {
        format!("Tool download returned HTTP {s}")
    } else if e.is_timeout() {
        "Tool download timed out".into()
    } else {
        "Could not fetch the pinned FFmpeg release".into()
    };
    error(LocalIssue::DownloadFailure, &message).with_source(RathError::new(
        crate::ErrorKind::Transport,
        e.without_url().to_string(),
    ))
}
/// Stream only the bounded, fixed raw executable; archive entries never become output paths.
async fn download(client: &reqwest::Client, url: &str, path: &Path) -> Result<(), RathError> {
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(network)?
        .error_for_status()
        .map_err(network)?;
    if response.content_length().is_some_and(|n| n > LIMIT) {
        return Err(error(
            LocalIssue::IntegrityFailure,
            "Tool download exceeds release size limit",
        ));
    }
    let mut dest = tokio::fs::File::create_new(path).await.map_err(io)?;
    let mut size = 0u64;
    while let Some(chunk) = response.chunk().await.map_err(network)? {
        size += chunk.len() as u64;
        if size > LIMIT {
            return Err(error(
                LocalIssue::IntegrityFailure,
                "Tool download exceeded release size limit",
            ));
        }
        dest.write_all(&chunk).await.map_err(io)?;
    }
    dest.flush().await.map_err(io)
}
/// Publish the whole qualified pair atomically, validating a competing winner before reuse.
async fn provision<F>(
    root: &Path,
    target: &Path,
    hashes: [&str; 2],
    fetch: F,
) -> Result<MediaProcessor, RathError>
where
    F: AsyncFn(&Path) -> Result<(), RathError>,
{
    tokio::fs::create_dir_all(root).await.map_err(io)?;
    tools::staged(
        OP,
        Some(PathBuf::from(root)),
        LocalStage::Provisioning,
        "Tool pair installed",
        async |stage| {
            let pending = stage.join("tools");
            tokio::fs::create_dir(&pending).await.map_err(io)?;
            fetch(&pending).await?;
            for (tool, hash) in [Tool::Ffmpeg, Tool::Ffprobe].into_iter().zip(hashes) {
                let path = pending.join(tool.name());
                verify_file(&path, hash).await?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    tokio::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                        .await
                        .map_err(io)?;
                }
            }
            tools::check(&pair(&pending)).await?;
            match tokio::fs::rename(&pending, target).await {
                Ok(()) => Ok(pair(target)),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::AlreadyExists | io::ErrorKind::DirectoryNotEmpty
                    ) =>
                {
                    verified(target, hashes).await
                }
                Err(e) => Err(io(e)),
            }
        },
    )
    .await
}
/// Verify the complete versioned archive before opening it on the blocking pool.
async fn install_linux(client: &reqwest::Client, stage: &Path) -> Result<(), RathError> {
    let archive = stage.join("release.tar.xz");
    download(
        client,
        &format!("{LINUX_ORIGIN}/{LINUX_RELEASE}.tar.xz"),
        &archive,
    )
    .await?;
    verify_file(&archive, ARCHIVE_HASH).await?;
    let dir = stage.to_owned();
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let file = std::fs::File::open(dir.join("release.tar.xz")).map_err(io)?;
        extract_entries(
            &dir,
            lzma_rust2::XzReader::new(file, false).take(1024 * 1024 * 1024),
        )
    })
    .await
    .map_err(io::Error::other)
    .map_err(io)??;
    tokio::fs::remove_file(archive).await.map_err(io)
}

/// Copy only the two regular, top-level executables into fresh files at fixed destinations.
fn extract_entries(stage: &Path, reader: impl std::io::Read) -> Result<(), RathError> {
    for entry in tar::Archive::new(reader).entries().map_err(io)? {
        let mut entry = entry.map_err(io)?;
        let path = entry.path().map_err(io)?;
        let tool = [Tool::Ffmpeg, Tool::Ffprobe]
            .into_iter()
            .find(|tool| path.as_os_str() == tool.name())
            .ok_or_else(|| {
                error(
                    LocalIssue::IntegrityFailure,
                    "Unexpected file in FFmpeg release archive",
                )
            })?;
        if !entry.header().entry_type().is_file() || entry.size() == 0 || entry.size() > LIMIT {
            return Err(error(
                LocalIssue::IntegrityFailure,
                "Invalid executable in FFmpeg release archive",
            ));
        }
        let mut dest = std::fs::File::create_new(stage.join(tool.name())).map_err(io)?;
        std::io::copy(&mut entry, &mut dest).map_err(io)?;
    }
    Ok(())
}
#[cfg(test)]
#[path = "tests/install.rs"]
mod tests;
