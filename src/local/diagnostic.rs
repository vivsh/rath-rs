use crate::{ErrorBody, ErrorKind, RathError};
use std::io;

/// Executable responsible for local diagnostic evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    /// FFmpeg media processor.
    Ffmpeg,
    /// FFprobe stream inspector.
    Ffprobe,
}

/// Boundary at which a local operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LocalStage {
    /// Executable discovery and capability checks.
    Discovery,
    /// Managed tool installation.
    Provisioning,
    /// Request and input checks.
    Validation,
    /// Measurement of an input.
    Probe,
    /// Transformation of media.
    Render,
    /// Verification before output publication.
    Verification,
    /// Create-new publication of the verified file.
    Commit,
    /// Removal of staging files.
    Cleanup,
}

/// Machine-readable explanation independent of a tool's translated stderr.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LocalIssue {
    /// No qualified managed distribution for this target.
    UnsupportedPlatform,
    /// Fetching a pinned executable failed.
    DownloadFailure,
    /// Unexpected executable file, size or digest.
    IntegrityFailure,
    /// Required executable is absent.
    MissingTool,
    /// The executable lacks a required capability.
    IncompatibleBuild,
    /// Caller supplied invalid options.
    InvalidRequest,
    /// Native I/O kind and OS code when available.
    Io(io::ErrorKind, Option<i32>),
    /// Tool exited unsuccessfully or reported an error on stderr.
    ProcessFailure,
    /// Required probe evidence is missing or malformed.
    MalformedProbe,
    /// Media violates the requested format.
    InvalidMedia,
    /// An operation produced no usable output.
    EmptyOutput,
    /// Output path is already occupied.
    TargetExists,
    /// Tool output exceeded the operation's evidence budget.
    OutputLimit,
    /// Expected and observed picture frame counts.
    FrameCountMismatch { expected: u64, actual: u64 },
    /// Replacement audio extends beyond the picture.
    AudioOverrun {
        picture: std::time::Duration,
        audio: std::time::Duration,
    },
    /// Expected and observed raster dimensions.
    SizeMismatch {
        expected: crate::images::Canvas,
        actual: crate::images::Canvas,
    },
}

/// Structured evidence. Stderr is bounded and available only by explicit access.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LocalMediaDiagnostic {
    /// Boundary that detected the issue.
    pub stage: LocalStage,
    /// Stable reason for the failure.
    pub issue: LocalIssue,
    /// Executable involved, when applicable.
    pub tool: Option<Tool>,
    /// Index of the offending input if known.
    pub input_index: Option<usize>,
    /// Native exit code when the child exited normally.
    pub exit_code: Option<i32>,
    /// Terminating Unix signal when available.
    pub signal: Option<i32>,
    pub(super) stderr: Option<ErrorBody>,
}
impl LocalMediaDiagnostic {
    /// Constructs evidence for an adapter or typed mock.
    pub fn new(stage: LocalStage, issue: LocalIssue) -> Self {
        Self {
            stage,
            issue,
            tool: None,
            input_index: None,
            exit_code: None,
            signal: None,
            stderr: None,
        }
    }
    /// Explicit access to sanitized stderr, which may still describe private media.
    pub fn stderr(&self) -> Option<&ErrorBody> {
        self.stderr.as_ref()
    }

    /// Classify this local issue and attach it to a provider-independent Rath error.
    pub(super) fn error(self, op: &'static str, msg: impl Into<String>) -> RathError {
        let kind = match self.issue {
            LocalIssue::InvalidRequest
            | LocalIssue::TargetExists
            | LocalIssue::AudioOverrun { .. } => ErrorKind::Validation,
            LocalIssue::UnsupportedPlatform
            | LocalIssue::MissingTool
            | LocalIssue::IncompatibleBuild => ErrorKind::UnsupportedCapability,
            LocalIssue::MalformedProbe => ErrorKind::Deserialize,
            LocalIssue::DownloadFailure => ErrorKind::Transport,
            LocalIssue::OutputLimit => ErrorKind::OutputLimitReached,
            LocalIssue::Io(..) => ErrorKind::Other,
            _ => ErrorKind::InvalidResponse,
        };
        RathError::new(kind, msg).with_local_media(op, self)
    }
}

pub(super) fn io_error(op: &'static str, stage: LocalStage, e: io::Error) -> RathError {
    let issue = if stage == LocalStage::Commit && e.kind() == io::ErrorKind::AlreadyExists {
        LocalIssue::TargetExists
    } else {
        LocalIssue::Io(e.kind(), e.raw_os_error())
    };
    LocalMediaDiagnostic::new(stage, issue).error(op, format!("{stage:?} I/O failed: {e}"))
}
