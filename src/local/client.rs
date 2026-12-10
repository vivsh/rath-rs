use super::{diagnostic::*, tools};
use crate::RathError;
use std::{
    future::Future,
    path::{Path, PathBuf},
};

pub(super) mod private {
    pub trait Sealed {}
}

/// An operation whose result is determined by its request type.
pub trait LocalRequest: private::Sealed + Send {
    /// Value returned after successful validation and execution.
    type Output: Send;
}
/// Typed execution boundary for clients and consumer-owned mocks.
pub trait ExecuteLocal<R: LocalRequest>: Sync {
    /// Runs one operation to completion or returns its diagnostic.
    fn execute(&self, request: R) -> impl Future<Output = Result<R::Output, RathError>> + Send;
}
/// Where to resolve a matching pair of local tools.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub enum ToolSource {
    /// Search PATH at client creation.
    #[default]
    System,
    /// Use exactly the supplied executable locations.
    Explicit { ffmpeg: PathBuf, ffprobe: PathBuf },
    /// Reuse a verified managed pair, then try PATH, then provision into this directory.
    #[cfg(feature = "local-media-install")]
    InstallIfMissing { directory: PathBuf },
}
/// Startup options. Creating a client verifies the selected executables.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MediaProcessorOptions {
    /// Source of the executable pair used by this client.
    pub tools: ToolSource,
}
impl MediaProcessorOptions {
    /// Allows startup to download pinned tools to a caller-owned directory when needed.
    #[cfg(feature = "local-media-install")]
    pub fn with_install_if_missing(mut self, directory: impl Into<PathBuf>) -> Self {
        self.tools = ToolSource::InstallIfMissing {
            directory: directory.into(),
        };
        self
    }
    /// Selects an explicit FFmpeg and ffprobe pair.
    pub fn with_tools(mut self, ffmpeg: impl Into<PathBuf>, ffprobe: impl Into<PathBuf>) -> Self {
        self.tools = ToolSource::Explicit {
            ffmpeg: ffmpeg.into(),
            ffprobe: ffprobe.into(),
        };
        self
    }
    /// Resolves tool paths and checks required capabilities before returning the client.
    pub async fn create(self) -> Result<MediaProcessor, RathError> {
        let (ffmpeg, ffprobe) = match self.tools {
            #[cfg(feature = "local-media-install")]
            ToolSource::InstallIfMissing { directory } => {
                return super::install::create(&directory).await;
            }
            ToolSource::System => (
                resolve(Tool::Ffmpeg, None).await?,
                resolve(Tool::Ffprobe, None).await?,
            ),
            ToolSource::Explicit { ffmpeg, ffprobe } => (
                resolve(Tool::Ffmpeg, Some(ffmpeg)).await?,
                resolve(Tool::Ffprobe, Some(ffprobe)).await?,
            ),
        };
        let client = MediaProcessor::with_pair(ffmpeg, ffprobe);
        tools::check(&client).await?;
        Ok(client)
    }
}
/// Audio and video processor with a verified, immutable FFmpeg and ffprobe pair.
#[derive(Debug)]
pub struct MediaProcessor {
    pub(super) ffmpeg: PathBuf,
    pub(super) ffprobe: PathBuf,
}
impl MediaProcessor {
    pub(super) fn with_pair(ffmpeg: PathBuf, ffprobe: PathBuf) -> Self {
        Self { ffmpeg, ffprobe }
    }
    /// Executes the request once and returns its verified output or diagnostic.
    pub async fn execute<R: LocalRequest>(&self, request: R) -> Result<R::Output, RathError>
    where
        Self: ExecuteLocal<R>,
    {
        ExecuteLocal::execute(self, request).await
    }
}
impl Tool {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Ffmpeg => "ffmpeg",
            Self::Ffprobe => "ffprobe",
        }
    }
}
/// Resolves paths once so later PATH changes cannot redirect an established client.
pub(super) async fn resolve(tool: Tool, explicit: Option<PathBuf>) -> Result<PathBuf, RathError> {
    let system = explicit.is_none();
    let candidates = match explicit {
        Some(path) => vec![path],
        None => std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(format!("{}{}", tool.name(), std::env::consts::EXE_SUFFIX)))
            .collect(),
    };
    tokio::task::spawn_blocking(move || find_tool(tool, candidates, system))
        .await
        .map_err(|error| {
            io_error(
                "create",
                LocalStage::Discovery,
                std::io::Error::other(error),
            )
        })?
}

/// Search PATH in order using the caller's execute permissions. Explicit paths remain authoritative.
fn find_tool(tool: Tool, candidates: Vec<PathBuf>, system: bool) -> Result<PathBuf, RathError> {
    use std::io::ErrorKind;
    for path in candidates {
        match executable_candidate(&path, system) {
            Ok(Some(path)) => return Ok(path),
            Ok(None) => continue,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e)
                if system
                    && matches!(
                        e.kind(),
                        ErrorKind::NotADirectory | ErrorKind::PermissionDenied
                    ) =>
            {
                continue;
            }
            Err(e) => return Err(io_error("create", LocalStage::Discovery, e)),
        }
    }
    let mut d = LocalMediaDiagnostic::new(LocalStage::Discovery, LocalIssue::MissingTool);
    d.tool = Some(tool);
    Err(d.error(
        "create",
        format!(
            "Install {} or select its executable with with_tools",
            tool.name()
        ),
    ))
}
/// Follow symlinks and check executable access for system candidates before selecting the path.
fn executable_candidate(path: &Path, system: bool) -> std::io::Result<Option<PathBuf>> {
    if !std::fs::metadata(path)?.is_file() {
        return Ok(None);
    }
    #[cfg(unix)]
    if system {
        use rustix::fs::{Access, AtFlags, CWD, accessat};
        accessat(CWD, path, Access::EXEC_OK, AtFlags::EACCESS)?;
    }
    #[cfg(not(unix))]
    let _ = system;
    std::fs::canonicalize(path).map(Some)
}

/// Absolute spelling prevents relative names from being interpreted as options or URL schemes.
pub(super) fn file(path: &Path) -> Result<PathBuf, std::io::Error> {
    std::path::absolute(path)
}

#[cfg(all(test, unix))]
#[path = "tests/client.rs"]
mod tests;
