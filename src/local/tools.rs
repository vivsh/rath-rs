use super::{MediaProcessor, diagnostic::*};
use crate::{ErrorBody, RathError, core::error::sanitized_text};
use std::{
    future::Future,
    io,
    path::Path,
    process::{Command, Stdio},
};
use tokio::io::{AsyncRead, AsyncReadExt};

pub(super) const VIDEO: &str = "mov,matroska,webm";
pub(super) const IMAGE: &str = "png_pipe,jpeg_pipe,webp_pipe";

pub(super) trait Runner: Sync {
    /// Execute a command and return its bounded stdout or structured tool evidence.
    fn run(
        &self,
        op: &'static str,
        stage: LocalStage,
        tool: Tool,
        cmd: Command,
        limit: usize,
    ) -> impl Future<Output = Result<Vec<u8>, RathError>> + Send;
}

pub(super) fn command(tool: Tool) -> Command {
    let mut cmd = Command::new(tool.name());
    cmd.args(["-hide_banner", "-v", "error"]);
    if tool == Tool::Ffmpeg {
        cmd.args(["-nostdin", "-xerror", "-abort_on", "empty_output", "-n"]);
    }
    cmd
}
/// Append a local standalone input with explicit demuxer and protocol restrictions.
pub(super) fn input(
    cmd: &mut Command,
    formats: &str,
    path: &Path,
    op: &'static str,
) -> Result<(), RathError> {
    let path = super::client::file(path).map_err(|e| io_error(op, LocalStage::Validation, e))?;
    cmd.args([
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        formats,
        "-i",
    ])
    .arg(path);
    Ok(())
}

/// Drain the pipe through EOF even when the excerpt budget is exhausted.
async fn capture(mut pipe: impl AsyncRead + Unpin, limit: usize) -> io::Result<(Vec<u8>, bool)> {
    let mut data = Vec::new();
    let mut truncated = false;
    let mut buffer = [0u8; 8192];
    loop {
        let n = pipe.read(&mut buffer).await?;
        if n == 0 {
            return Ok((data, truncated));
        }
        let keep = n.min(limit - data.len());
        data.extend_from_slice(&buffer[..keep]);
        truncated |= keep < n;
    }
}
impl Runner for MediaProcessor {
    /// Captures both pipes concurrently, preserving the exit cause and bounded private evidence.
    async fn run(
        &self,
        op: &'static str,
        stage: LocalStage,
        tool: Tool,
        cmd: Command,
        limit: usize,
    ) -> Result<Vec<u8>, RathError> {
        let exe = match tool {
            Tool::Ffmpeg => &self.ffmpeg,
            Tool::Ffprobe => &self.ffprobe,
        };
        let mut command = tokio::process::Command::new(exe);
        command
            .args(cmd.get_args())
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let io = |e: io::Error| {
            let mut d =
                LocalMediaDiagnostic::new(stage, LocalIssue::Io(e.kind(), e.raw_os_error()));
            d.tool = Some(tool);
            d.error(op, format!("{} I/O failed: {e}", tool.name()))
        };
        let mut child = command.spawn().map_err(io)?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io(io::Error::other("missing stdout pipe")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| io(io::Error::other("missing stderr pipe")))?;
        let (status, (data, overflow), (errors, cut)) = tokio::try_join!(
            child.wait(),
            capture(stdout, limit),
            capture(stderr, 16 * 1024)
        )
        .map_err(io)?;
        if !status.success() || !errors.is_empty() {
            let mut d = LocalMediaDiagnostic::new(stage, LocalIssue::ProcessFailure);
            d.tool = Some(tool);
            d.exit_code = status.code();
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                d.signal = status.signal();
            }
            let diagnostic = String::from_utf8_lossy(&errors);
            let args: Vec<_> = cmd.get_args().collect();
            d.input_index = args
                .windows(2)
                .filter(|pair| pair[0] == "-i")
                .position(|pair| diagnostic.contains(pair[1].to_string_lossy().as_ref()));
            let paths: Vec<_> = args
                .iter()
                .filter(|p| Path::new(p).is_absolute())
                .map(|p| p.to_string_lossy())
                .collect();
            let paths: Vec<_> = paths.iter().map(AsRef::as_ref).collect();
            let mut evidence = sanitized_text(&diagnostic, &paths).into_bytes();
            let truncated = cut || evidence.len() > 16 * 1024;
            evidence.truncate(16 * 1024);
            d.stderr = Some(if truncated {
                ErrorBody::Incomplete(evidence)
            } else {
                ErrorBody::Complete(evidence)
            });
            let subject = d
                .input_index
                .map(|i| format!(" on input {i}"))
                .unwrap_or_default();
            let tool = tool.name();
            let message = format!(
                "{tool} failed during {stage:?}{subject} ({status}). Inspect the local diagnostic for tool output."
            );
            return Err(d.error(op, message));
        }
        if overflow {
            let mut diagnostic = LocalMediaDiagnostic::new(stage, LocalIssue::OutputLimit);
            diagnostic.tool = Some(tool);
            return Err(diagnostic.error(op, "Required tool output exceeded the capture budget"));
        }
        Ok(data)
    }
}

pub(super) const REQUIREMENTS: &[(&str, &[&str])] = &[
    (
        "-encoders",
        &[
            "png",
            "libx264",
            "aac",
            "pcm_s24le",
            "pcm_s16le",
            "wrapped_avframe",
        ],
    ),
    (
        "-demuxers",
        &[
            "mov",
            "matroska",
            "png_pipe",
            "jpeg_pipe",
            "webp_pipe",
            "wav",
            "mp3",
            "flac",
            "ogg",
            "aac",
            "aiff",
        ],
    ),
    (
        "-muxers",
        &["image2", "null", "wav", "mp4", "s16le", "framecrc"],
    ),
    (
        "-decoders",
        &["png", "mjpeg", "webp", "h264", "aac", "pcm_s24le"],
    ),
    (
        "-filters",
        &[
            "scale",
            "pad",
            "crop",
            "format",
            "setsar",
            "overlay",
            "colorchannelmixer",
            "trim",
            "setpts",
            "fps",
            "concat",
            "tpad",
            "aresample",
            "aformat",
            "atrim",
            "asetpts",
            "volume",
            "adelay",
            "amix",
            "alimiter",
            "apad",
            "aloop",
            "asetnsamples",
            "afade",
            "anullsrc",
        ],
    ),
];

/// Check actual capability listings instead of trusting a version string alone.
pub(super) async fn check(r: &impl Runner) -> Result<(), RathError> {
    for tool in [Tool::Ffmpeg, Tool::Ffprobe] {
        let mut c = Command::new(tool.name());
        c.arg("-version");
        let data = r
            .run("create", LocalStage::Discovery, tool, c, 128 * 1024)
            .await?;
        if !data.starts_with(format!("{} version ", tool.name()).as_bytes()) {
            let mut diagnostic =
                LocalMediaDiagnostic::new(LocalStage::Discovery, LocalIssue::IncompatibleBuild);
            diagnostic.tool = Some(tool);
            return Err(
                diagnostic.error("create", format!("Expected {} version banner", tool.name()))
            );
        }
        for &(flag, requirements) in REQUIREMENTS {
            if tool == Tool::Ffprobe && !matches!(flag, "-demuxers" | "-decoders") {
                continue;
            }
            check_list(r, tool, flag, requirements).await?;
        }
    }
    Ok(())
}

/// Read and check a capability list emitted by the selected executable.
async fn check_list(
    r: &impl Runner,
    tool: Tool,
    flag: &str,
    requirements: &[&str],
) -> Result<(), RathError> {
    let mut cmd = Command::new(tool.name());
    cmd.args(["-hide_banner", flag]);
    let data = r
        .run("create", LocalStage::Discovery, tool, cmd, 1024 * 1024)
        .await?;
    let table = String::from_utf8_lossy(&data);
    let names: Vec<_> = table
        .lines()
        .filter_map(|s| s.split_whitespace().nth(1))
        .flat_map(|s| s.split(','))
        .collect();
    if let Some(missing) = requirements.iter().find(|s| !names.contains(s)) {
        let mut diagnostic =
            LocalMediaDiagnostic::new(LocalStage::Discovery, LocalIssue::IncompatibleBuild);
        diagnostic.tool = Some(tool);
        return Err(diagnostic.error("create", format!("{} {flag} lacks {missing}", tool.name())));
    }
    Ok(())
}

/// Stage in a private sibling directory. Only link a verified, nonempty result at the destination.
pub(super) async fn render<F>(op: &'static str, output: &Path, produce: F) -> Result<(), RathError>
where
    F: AsyncFnOnce(&Path) -> Result<(), RathError>,
{
    let output =
        super::client::file(output).map_err(|e| io_error(op, LocalStage::Validation, e))?;
    let parent = output
        .parent()
        .ok_or_else(|| {
            LocalMediaDiagnostic::new(LocalStage::Validation, LocalIssue::InvalidRequest)
                .error(op, "Output requires a filename")
        })?
        .to_owned();
    staged(
        op,
        Some(parent),
        LocalStage::Render,
        "Output already committed",
        async |dir| {
            let path = dir.join("result");
            produce(&path).await?;
            let meta = tokio::fs::metadata(&path)
                .await
                .map_err(|e| io_error(op, LocalStage::Verification, e))?;
            if meta.len() == 0 {
                return Err(LocalMediaDiagnostic::new(
                    LocalStage::Verification,
                    LocalIssue::EmptyOutput,
                )
                .error(op, "Render produced an empty file"));
            }
            tokio::fs::hard_link(&path, output)
                .await
                .map_err(|e| io_error(op, LocalStage::Commit, e))
        },
    )
    .await
}

/// Run an operation in a private directory. Cancelled calls still report failed cleanup to the operator.
pub(super) async fn staged<T>(
    op: &'static str,
    parent: Option<std::path::PathBuf>,
    stage: LocalStage,
    completed: &'static str,
    work: impl AsyncFnOnce(&Path) -> Result<T, RathError>,
) -> Result<T, RathError> {
    let runtime = tokio::runtime::Handle::current();
    let dir = tokio::task::spawn_blocking(move || {
        let mut builder = tempfile::Builder::new();
        builder.prefix(".rath-");
        let dir = match parent {
            Some(parent) => builder.tempdir_in(parent),
            None => builder.tempdir(),
        }?;
        Ok::<_, io::Error>(scopeguard::guard(dir, move |dir| {
            runtime.spawn_blocking(move || {
                if let Err(error) = dir.close() {
                    tracing::error!(
                        operation = op,
                        kind = ?error.kind(),
                        "local staging cleanup failed after cancellation"
                    );
                }
            });
        }))
    })
    .await
    .map_err(io::Error::other)
    .and_then(|result| result)
    .map_err(|error| io_error(op, stage, error))?;
    let result = work(dir.path()).await;
    let cleanup = tokio::task::spawn_blocking(move || {
        let result = scopeguard::ScopeGuard::into_inner(dir).close();
        if let Err(e) = &result {
            tracing::error!(operation=op,kind=?e.kind(),"local staging cleanup failed");
        }
        result
    })
    .await
    .map_err(io::Error::other)
    .and_then(|r| r);
    match (result, cleanup) {
        (result, Ok(())) => result,
        (Err(error), Err(e)) => Err(error.with_source(io_error(op, LocalStage::Cleanup, e))),
        (Ok(_), Err(e)) => Err(LocalMediaDiagnostic::new(
            LocalStage::Cleanup,
            LocalIssue::Io(e.kind(), e.raw_os_error()),
        )
        .error(
            op,
            format!("{completed}; removing the staging directory failed"),
        )),
    }
}
