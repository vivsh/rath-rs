use crate::audio::generation::AudioData;

use crate::images::{Canvas, ImageData};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Explicit operation inputs; typed variants require compatible endpoints.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoInput {
    /// Generate a shot from the required request prompt.
    #[default]
    TextToVideo,
    /// Animate a starting composition, optionally ending at a specified frame.
    ImageToVideo {
        /// Opening frame, not merely a character identity reference.
        start_image: ImageData,
        /// Closing frame when supported by the endpoint.
        end_image: Option<ImageData>,
    },
    /// Guides generation with ordered visual references. These are independent of boundary frames.
    ReferenceToVideo {
        /// Guidance assets in prompt order; mixed media types require a compatible route.
        references: Vec<VideoReference>,
    },
    /// Transfer a driving performance to a character image.
    MotionTransfer {
        /// Character appearance and composition.
        character_image: ImageData,
        /// Recording supplying movement/performance.
        driving_video: VideoData,
    },
    /// Synchronize an existing video's visible speech with an audio track.
    LipSync {
        /// Source video; Rath does not inspect its duration.
        video: VideoData,
        /// Encoded audio or a URL; Rath does not inspect its duration.
        audio: AudioData,
        /// Explicit model selection; provider pricing may differ.
        model: LipSyncModel,
        /// Explicit provider policy for mismatched durations.
        sync_mode: LipSyncMode,
    },
    /// Native input without portable model validation or field mapping.
    Native {
        /// Object payload overriding client defaults and request configuration.
        payload: Value,
    },
}

/// One ordered visual guidance asset, with no implicit timing or frame role.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoReference {
    /// Appearance or composition guidance.
    Image(ImageData),
    /// Video guidance, distinct from a motion-transfer driver or an extension source.
    Video(VideoData),
}

/// Model used by the Fal Sync Lipsync v2 endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LipSyncModel {
    /// Fal's lipsync-2 model.
    Standard,
    /// Fal's lipsync-2-pro model.
    Pro,
}

/// Fal's policy for input durations that do not match.
/// The provider determines exact timing; Rath does not inspect input duration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LipSyncMode {
    /// Provider cut_off policy.
    CutOff,
    /// Provider loop policy.
    Loop,
    /// Provider bounce policy.
    Bounce,
    /// Provider silence policy.
    Silence,
    /// Provider remap policy.
    Remap,
}

/// Caller-owned generation request; Rath does not upload files or retain inputs.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct VideoRequest {
    /// Required for typed T2V/I2V, optional for motion, and empty for LipSync and Native.
    pub(crate) prompt: String,
    /// Generation operation and its media.
    pub(crate) input: VideoInput,
    /// Optional HTTPS completion callback, transported outside model input.
    pub(crate) webhook_url: Option<String>,
    /// Object-shaped native controls overriding client defaults.
    pub(crate) provider_config: Option<Value>,
    /// Portable output controls, absent in older saved requests.
    #[serde(default, skip_serializing_if = "VideoSettings::is_empty")]
    pub(crate) settings: VideoSettings,
}

/// Per-request output requirements. Omitted settings use the model defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration_seconds: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    canvas: Option<Canvas>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
}

impl VideoSettings {
    /// Requests a positive duration in whole seconds.
    pub fn with_duration_seconds(mut self, seconds: u32) -> Self {
        self.duration_seconds = Some(seconds);
        self
    }
    /// Returns the requested duration, if set.
    pub fn duration_seconds(&self) -> Option<u32> {
        self.duration_seconds
    }
    /// Requests exact output dimensions or a width-to-height ratio.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.canvas = Some(canvas);
        self
    }
    /// Returns the requested output geometry, if set.
    pub fn canvas(&self) -> Option<Canvas> {
        self.canvas
    }
    /// Explicitly enables or disables provider-generated audio.
    pub fn with_generate_audio(mut self, generate: bool) -> Self {
        self.generate_audio = Some(generate);
        self
    }
    /// Returns the requested audio behavior, including explicit silence.
    pub fn generate_audio(&self) -> Option<bool> {
        self.generate_audio
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.duration_seconds.is_none() && self.canvas.is_none() && self.generate_audio.is_none()
    }
}

/// Encoded video or remote location, usable as input or caller-owned output.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoData {
    /// HTTP(S) location; input media is not downloaded by Rath.
    Url {
        /// Location of encoded video.
        url: String,
    },
    /// Complete encoded video in standard base64.
    Base64 {
        /// Parameter-free video MIME type.
        mime_type: String,
        /// Standard base64 without a data-URI prefix.
        data: String,
    },
}

/// Generated media; downloading and persistence belong to the caller.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct VideoResponse {
    /// Nonempty media for a successful adapter result.
    pub videos: Vec<VideoData>,
    /// Native result/envelope, potentially containing private data and signed URLs.
    pub raw_metadata: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider: Option<crate::Provider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<crate::TokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_cost: Option<crate::ProviderCost>,
}

/// Remote state snapshot; the caller owns transitions and reconciliation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum VideoJobStatus {
    /// Accepted but not executing.
    Queued {
        /// Provider-reported position when available.
        queue_position: Option<u64>,
        /// Native queue metadata.
        raw_metadata: Option<Value>,
    },
    /// Execution in progress.
    Running {
        /// Native execution metadata.
        raw_metadata: Option<Value>,
    },
    /// Generation completed with usable output.
    Succeeded {
        /// Generated media and provider evidence.
        response: VideoResponse,
    },
    /// Provider-reported failure, not a local polling/verification error.
    Failed {
        /// Failure message, potentially containing private user text.
        message: String,
        /// Native failure evidence.
        raw_metadata: Option<Value>,
    },
}

/// Authenticated notification; authorization and deduplication remain caller-owned.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VideoEvent {
    /// Stable ID to match against the caller's provider/model/account record.
    pub job_id: String,
    /// Serializable provider callback payload.
    pub status: VideoJobStatus,
}

impl VideoRequest {
    /// Checks common portable invariants before calling a backend.
    pub(crate) fn validate_settings(&self) -> Result<(), crate::RathError> {
        use crate::{ErrorKind::Validation, RathError};
        if matches!(&self.input, VideoInput::ReferenceToVideo{references} if references.is_empty())
        {
            return Err(RathError::new(
                Validation,
                "reference-to-video requires at least one visual reference",
            ));
        }
        if self.settings.duration_seconds() == Some(0) {
            return Err(RathError::new(
                Validation,
                "video duration must be positive",
            ));
        }
        if matches!(
            self.settings.canvas(),
            Some(
                Canvas::Exact { width: 0, .. }
                    | Canvas::Exact { height: 0, .. }
                    | Canvas::AspectRatio { width: 0, .. }
                    | Canvas::AspectRatio { height: 0, .. }
            )
        ) {
            return Err(RathError::new(
                Validation,
                "video canvas dimensions must be positive",
            ));
        }
        if matches!(self.input, VideoInput::Native { .. }) && !self.settings.is_empty() {
            return Err(RathError::new(
                Validation,
                "use native controls with a Native video input",
            ));
        }
        Ok(())
    }

    /// Constructs required values; optional controls start unset.
    pub fn new(prompt: String, input: VideoInput) -> Self {
        Self {
            prompt,
            input,
            ..Self::default()
        }
    }
    /// Borrows the prompt.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }
    /// Borrows the operation and its media roles.
    pub fn input(&self) -> &VideoInput {
        &self.input
    }
    /// Returns the optional per-submission callback.
    pub fn webhook_url(&self) -> Option<&str> {
        self.webhook_url.as_deref()
    }
    /// Borrows the native request overrides.
    pub fn provider_config(&self) -> Option<&Value> {
        self.provider_config.as_ref()
    }
    /// Replaces the portable output requirements.
    pub fn with_settings(mut self, settings: VideoSettings) -> Self {
        self.settings = settings;
        self
    }
    /// Borrows the portable output requirements.
    pub fn settings(&self) -> &VideoSettings {
        &self.settings
    }
    /// Requests a completion callback. Submission validates the URL and backend support.
    pub fn with_webhook_url(mut self, value: String) -> Self {
        self.webhook_url = Some(value);
        self
    }
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl VideoResponse {
    /// Constructs required values; optional controls start unset.
    pub fn new(videos: Vec<VideoData>) -> Self {
        Self {
            videos,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Sets `raw_metadata` for this value.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}

impl VideoEvent {
    /// Constructs required values; optional controls start unset.
    pub fn new(job_id: String, status: VideoJobStatus) -> Self {
        Self { job_id, status }
    }
}
