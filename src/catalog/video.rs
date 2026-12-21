//! Shared native video roles, output controls and conditional limits.
use crate::registry::{CanvasMapping, DurationField, InputFields};
use crate::video::{VideoInput, VideoReference, VideoRequest, VideoSettings};
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Whether an opening-frame request may include a closing frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosingFrame {
    /// Only an opening frame is accepted.
    #[default]
    Forbidden,
    /// A closing frame may be supplied.
    Optional,
    /// Both boundary frames are required.
    Required,
}

/// Model-specific roles and reference cardinalities, independent of wire layout.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VideoRoles {
    /// Allows generation from text alone.
    pub text: bool,
    /// Allows an opening frame with the declared closing-frame policy.
    pub frames: Option<ClosingFrame>,
    /// Allows a motion transfer request.
    pub motion: bool,
    /// Allows a lip-sync request.
    pub lip_sync: bool,
    /// Maximum number of ordered reference images.
    pub image_references: usize,
    /// Maximum number of ordered reference videos.
    pub video_references: usize,
    /// Allows references mixing image and video roles.
    pub mixed_references: bool,
}
impl VideoRoles {
    pub(crate) fn check(&self, request: &VideoRequest) -> Result<(), RathError> {
        let references = request.standalone_references()?;
        let supported = match request.input() {
            VideoInput::TextToVideo if references.is_empty() => self.text,
            VideoInput::ImageToVideo { end_image, .. } => {
                self.frames.is_some_and(|policy| match policy {
                    ClosingFrame::Forbidden => end_image.is_none(),
                    ClosingFrame::Optional => true,
                    ClosingFrame::Required => end_image.is_some(),
                })
            }
            VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => {
                !references.is_empty() && (self.image_references > 0 || self.video_references > 0)
            }
            VideoInput::MotionTransfer { .. } => self.motion,
            VideoInput::LipSync { .. } => self.lip_sync,
            VideoInput::Native { .. } => true,
            _ => false,
        };
        if !supported {
            return Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "typed video operation is unsupported for this mapping; use Native for explicit native input",
            ));
        }
        let mut images = 0;
        let mut videos = 0;
        for reference in references {
            match reference {
                VideoReference::Image(_) => images += 1,
                VideoReference::Video(_) => videos += 1,
                VideoReference::Audio(_) => {
                    return Err(unsupported("audio references on this video mapping"));
                }
            }
        }
        if images > self.image_references || videos > self.video_references {
            return Err(unsupported("video references exceed declared counts"));
        }
        if !self.mixed_references && images > 0 && videos > 0 {
            return Err(unsupported(
                "mixed reference order on a route with separate image and video lists",
            ));
        }
        Ok(())
    }
}

/// Whether explicit audio generation is selectable or fixed by the model.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoAudio {
    /// Explicit audio controls are unsupported.
    #[default]
    Unsupported,
    /// A boolean native field.
    Selectable(String),
    /// Always generates or always omits audio; a matching explicit setting emits no field.
    Fixed(bool),
}

/// A conditional duration bound evaluated against native or translated field values.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoDurationRule {
    /// Native control field whose presence or value triggers this rule.
    pub when_field: String,
    /// Triggers on any present value if empty, otherwise on an exact declared value.
    #[serde(default)]
    pub when_values: Vec<Value>,
    /// Name of the native duration control.
    pub duration_field: String,
    /// Minimum permitted duration in seconds.
    pub min_seconds: Option<u32>,
    /// Maximum permitted duration in seconds.
    pub max_seconds: Option<u32>,
}
impl VideoDurationRule {
    fn check(&self, fields: &Map<String, Value>) -> Result<(), RathError> {
        if fields
            .get(&self.when_field)
            .is_some_and(|v| self.when_values.is_empty() || self.when_values.contains(v))
        {
            let duration = fields.get(&self.duration_field).and_then(|v| {
                v.as_u64().or_else(|| {
                    v.as_str()
                        .and_then(|s| s.trim_end_matches('s').parse().ok())
                })
            });
            if duration.is_some_and(|d| {
                self.min_seconds.is_some_and(|n| d < u64::from(n))
                    || self.max_seconds.is_some_and(|n| d > u64::from(n))
            }) {
                return Err(unsupported(
                    "duration conflicts with a declared video output restriction",
                ));
            }
        }
        Ok(())
    }
}

/// Native frame cadence for APIs accepting inclusive frame counts rather than seconds.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameCountMapping {
    /// Native output frame-count field.
    pub field: String,
    /// Frame-rate override key.
    pub fps_field: String,
    /// Default frame rate.
    pub default_fps: u64,
    /// Supported rate range.
    pub fps_range: std::ops::RangeInclusive<u64>,
    /// Supported frame-count range.
    pub frame_range: std::ops::RangeInclusive<u64>,
    /// Extra boundary frames.
    pub boundary_frames: u64,
    /// Optional controls affecting playback duration when interpolating.
    #[serde(default)]
    pub interpolation: Option<FrameInterpolation>,
}
impl FrameCountMapping {
    pub(crate) fn write(&self, fields: &mut InputFields, seconds: u32) -> Result<(), RathError> {
        if let Some(rule) = &self.interpolation {
            rule.check(fields)?;
        }
        let fps = match fields.get_native(&self.fps_field) {
            Some(value) => value
                .as_u64()
                .filter(|n| self.fps_range.contains(n))
                .ok_or_else(|| {
                    RathError::new(
                        ErrorKind::Validation,
                        format!("native {} outside declared range", self.fps_field),
                    )
                })?,
            None => self.default_fps,
        };
        let frames = u64::from(seconds)
            .checked_mul(fps)
            .and_then(|v| v.checked_add(self.boundary_frames))
            .filter(|n| self.frame_range.contains(n))
            .ok_or_else(|| unsupported("requested duration exceeds declared frame count"))?;
        fields.insert(&self.field, json!(frames))
    }
}

/// Native controls that can extend playback when new frames are inserted.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameInterpolation {
    /// Boolean field selecting adjustment of the playback frame rate.
    pub adjust_fps: String,
    /// Interpolation algorithm selection field.
    pub algorithm: String,
    /// Explicit value for disabled interpolation.
    pub disabled: String,
    /// Number of inserted frames field.
    pub frames: String,
}
impl FrameInterpolation {
    fn check(&self, fields: &InputFields) -> Result<(), RathError> {
        if fields.get_native(&self.adjust_fps) == Some(&Value::Bool(false))
            && fields.get_native(&self.algorithm).and_then(Value::as_str)
                != Some(self.disabled.as_str())
            && fields
                .get_native(&self.frames)
                .is_some_and(|v| v.as_u64() != Some(0))
        {
            return Err(unsupported(
                "portable duration with playback-extending interpolation",
            ));
        }
        Ok(())
    }
}

/// Shared mapping for portable video settings applied after native defaults.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VideoOutputMapping {
    /// Duration-to-native field mapping.
    pub duration: Option<DurationField>,
    /// Fixed clip duration, accepted without emitting a native field.
    pub fixed_duration: Option<u32>,
    /// Optional frame-count mapping for a frame-based endpoint.
    pub frame_count: Option<FrameCountMapping>,
    /// Audio generation policy.
    pub audio: VideoAudio,
    /// Aspect-ratio, exact-size and resolution-tier encodings.
    pub canvas: CanvasMapping,
    /// Native field/value combinations that conflict with an explicit resolution tier.
    pub resolution_conflicts: Vec<(String, Value)>,
    /// Additional restrictions triggered by native field combinations.
    pub duration_rules: Vec<VideoDurationRule>,
}
impl VideoOutputMapping {
    pub(crate) fn apply(
        &self,
        settings: &VideoSettings,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        if let Some(seconds) = settings.duration_seconds() {
            match (&self.duration, &self.frame_count) {
                (Some(duration), None) => duration.write(fields, f64::from(seconds), true)?,
                (None, Some(frames)) => frames.write(fields, seconds)?,
                (None, None) if self.fixed_duration == Some(seconds) => {}
                _ => return Err(unsupported("requested duration on this video mapping")),
            }
        }
        if let Some(generate) = settings.generate_audio() {
            match &self.audio {
                VideoAudio::Selectable(key) => fields.insert(key, json!(generate))?,
                VideoAudio::Fixed(enabled) if *enabled == generate => {}
                _ => {
                    return Err(unsupported(
                        "explicit generated audio on this video mapping",
                    ));
                }
            }
        }
        if let Some(canvas) = settings.canvas() {
            self.canvas.write(fields, canvas)?;
        }
        if let Some(resolution) = settings.resolution() {
            for (key, value) in &self.resolution_conflicts {
                if fields.get_native(key) == Some(value) {
                    return Err(RathError::new(
                        ErrorKind::Validation,
                        format!("resolution tier conflicts with native {key}"),
                    ));
                }
            }
            self.canvas.write_resolution(fields, resolution)?;
        }
        Ok(())
    }
    pub(crate) fn check_rules(&self, fields: &Map<String, Value>) -> Result<(), RathError> {
        for rule in &self.duration_rules {
            rule.check(fields)?;
        }
        Ok(())
    }
}
/// Native flat opening and closing frame field names.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoFrameFields {
    /// Opening frame key.
    pub start: String,
    /// Closing frame key.
    pub end: String,
}
/// Flat reference fields for providers accepting separate lists of image and video URIs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoReferenceFields {
    /// Field containing image references, if supported.
    pub images: Option<String>,
    /// Field containing video references, if supported.
    pub videos: Option<String>,
    /// Optional explicit operation selector and value.
    pub task: Option<(String, Value)>,
}

/// Flat media fields and required native controls for a motion-transfer operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotionTransferFields {
    /// Character image field.
    pub image: String,
    /// Driving video field.
    pub video: String,
    /// Native values accepted for each required input control.
    #[serde(default)]
    pub required_controls: Vec<(String, Vec<Value>)>,
}

/// Composable model configuration for a native video transport.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeVideoMapping {
    /// Optional required duration for requests containing references.
    pub reference_duration: Option<u32>,
    /// Requires hosted frame URLs.
    pub hosted_frames: bool,
    /// Optional encoded frame URI size limit.
    pub max_frame_uri_bytes: Option<usize>,
    /// Accepted inline image MIME types, if the protocol embeds image bytes.
    pub inline_frame_mime_types: Vec<String>,
    /// Maximum length of an inline base64 image string.
    pub max_frame_base64_bytes: Option<usize>,
    /// Capability roles and reference limits.
    pub roles: VideoRoles,
    /// Output constraints and field encodings.
    pub output: VideoOutputMapping,
    /// Native flattened frame field names, where the provider uses such an envelope.
    pub frame_fields: Option<VideoFrameFields>,
    /// Optional flat standalone reference mapping.
    pub reference_fields: Option<VideoReferenceFields>,
    /// Optional flat motion-transfer mapping.
    pub motion_fields: Option<MotionTransferFields>,
}
impl NativeVideoMapping {
    pub(super) fn validate_for(&self, preset: super::ProtocolPreset) -> Result<(), RathError> {
        use super::ProtocolPreset::*;
        let invalid = |detail| super::presets::invalid_profile(preset, detail);
        let roles = &self.roles;
        let has_references = roles.image_references > 0 || roles.video_references > 0;
        let queued = matches!(preset, WaveSpeedVideo | KreaVideo | ReplicateVideo);
        if roles.mixed_references
            && (preset != OpenRouterVideo
                || roles.image_references == 0
                || roles.video_references == 0)
        {
            return Err(invalid(
                "mixed ordered references are unsupported by this video protocol",
            ));
        }
        if (roles.motion || roles.lip_sync) && preset != FalVideo
            || queued && (roles.text || has_references)
            || preset == GeminiVideo && roles.video_references > 0
        {
            return Err(invalid(
                "declared video roles are unsupported by this protocol",
            ));
        }
        if (self.hosted_frames || self.max_frame_uri_bytes.is_some())
            && (!queued || self.max_frame_uri_bytes == Some(0))
        {
            return Err(invalid(
                "invalid hosted or URI frame limit for this video protocol",
            ));
        }
        if preset == GeminiVideo {
            if self
                .inline_frame_mime_types
                .iter()
                .any(|mime| !mime.starts_with("image/") || mime.len() == 6)
                || self.max_frame_base64_bytes == Some(0)
                || (roles.frames.is_some() || has_references)
                    && self.inline_frame_mime_types.is_empty()
            {
                return Err(invalid(
                    "inline image inputs require declared MIME types and a positive size limit if supplied",
                ));
            }
        } else if !self.inline_frame_mime_types.is_empty() || self.max_frame_base64_bytes.is_some()
        {
            return Err(invalid(
                "inline frame limits belong to the inline-image protocol",
            ));
        }
        if self.reference_duration.is_some()
            && (preset != GeminiVideo || !has_references || self.reference_duration == Some(0))
        {
            return Err(invalid(
                "reference duration requires a supported reference video protocol",
            ));
        }
        if let Some(fields) = &self.frame_fields {
            if !(queued || preset == FalVideo)
                || roles.frames.is_none()
                || fields.start.trim().is_empty()
                || (roles.frames != Some(ClosingFrame::Forbidden) && fields.end.trim().is_empty())
                || fields.start == fields.end
            {
                return Err(invalid("invalid native boundary frame fields"));
            }
        } else if (queued || preset == FalVideo) && roles.frames.is_some() {
            return Err(invalid("typed boundary frames require native frame fields"));
        }
        self.validate_flat_roles(preset, has_references)?;
        self.output.validate_for(preset)
    }

    fn validate_flat_roles(
        &self,
        preset: super::ProtocolPreset,
        has_references: bool,
    ) -> Result<(), RathError> {
        let invalid = |detail| super::presets::invalid_profile(preset, detail);
        if let Some(fields) = &self.reference_fields {
            let keys = fields
                .images
                .iter()
                .chain(fields.videos.iter())
                .chain(fields.task.iter().map(|(key, _)| key));
            if preset != super::ProtocolPreset::FalVideo
                || !has_references
                || (self.roles.image_references > 0) != fields.images.is_some()
                || (self.roles.video_references > 0) != fields.videos.is_some()
                || !distinct_fields(keys)
            {
                return Err(invalid("invalid flat reference fields"));
            }
        } else if preset == super::ProtocolPreset::FalVideo && has_references {
            return Err(invalid(
                "typed standalone references require native reference fields",
            ));
        }
        if let Some(fields) = &self.motion_fields {
            let keys = std::iter::once(&fields.image)
                .chain(std::iter::once(&fields.video))
                .chain(fields.required_controls.iter().map(|(key, _)| key));
            if preset != super::ProtocolPreset::FalVideo
                || !self.roles.motion
                || !distinct_fields(keys)
                || fields
                    .required_controls
                    .iter()
                    .any(|(_, allowed)| allowed.is_empty())
            {
                return Err(invalid("invalid motion-transfer fields or controls"));
            }
        } else if self.roles.motion {
            return Err(invalid(
                "typed motion transfer requires native motion fields",
            ));
        }
        Ok(())
    }
}

impl VideoOutputMapping {
    fn validate_for(&self, preset: super::ProtocolPreset) -> Result<(), RathError> {
        let invalid = |detail| super::presets::invalid_profile(preset, detail);
        if usize::from(self.duration.is_some())
            + usize::from(self.fixed_duration.is_some())
            + usize::from(self.frame_count.is_some())
            > 1
            || self.fixed_duration == Some(0)
        {
            return Err(invalid("conflicting or invalid output duration mappings"));
        }
        if let Some(frames) = &self.frame_count
            && (!frames.fps_range.contains(&frames.default_fps)
                || *frames.fps_range.start() == 0
                || frames.frame_range.is_empty()
                || *frames.frame_range.start() == 0
                || !distinct_fields([&frames.field, &frames.fps_field])
                || frames.interpolation.as_ref().is_some_and(|rule| {
                    !distinct_fields([&rule.adjust_fps, &rule.algorithm, &rule.frames])
                        || rule.disabled.trim().is_empty()
                }))
        {
            return Err(invalid(
                "invalid native frame count or interpolation mapping",
            ));
        }
        if self.duration_rules.iter().any(|rule| rule.when_field.trim().is_empty() || rule.duration_field.trim().is_empty()
            || matches!((rule.min_seconds, rule.max_seconds), (Some(min), Some(max)) if min > max))
            || self.resolution_conflicts.iter().any(|(key, _)| key.trim().is_empty())
        {
            return Err(invalid("invalid conditional video output restriction"));
        }
        Ok(())
    }
}

fn distinct_fields<'a>(fields: impl IntoIterator<Item = &'a String>) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    fields
        .into_iter()
        .all(|field| !field.trim().is_empty() && seen.insert(field))
}

fn unsupported(detail: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, detail)
}
