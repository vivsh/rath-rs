//! Explicit endpoint mappings; native mode deliberately bypasses model-input translation.
use super::{merged_config, video_media};
use crate::core::{ErrorKind, Provider, RathError};
use crate::video::{LipSyncMode, LipSyncModel, VideoInput, VideoRequest};
use serde_json::{Map, Value};
mod settings;
use crate::video::VideoReference;

pub(super) const KLING_T2V: &str = "fal-ai/kling-video/v3/pro/text-to-video";
pub(super) const KLING_I2V: &str = "fal-ai/kling-video/v3/pro/image-to-video";
pub(super) const KLING_MOTION: &str = "fal-ai/kling-video/v3/pro/motion-control";
pub(super) const LIP_SYNC: &str = "fal-ai/sync-lipsync/v2";
pub(super) const WAN_T2V: &str = "fal-ai/wan/v2.2-a14b/text-to-video";

pub(super) const WAN_I2V: &str = "fal-ai/wan/v2.2-5b/image-to-video";
const VEO_START: &str = "fal-ai/veo3.1/fast/image-to-video";
const VEO_FRAMES: &str = "fal-ai/veo3.1/fast/first-last-frame-to-video";
const H3: &str = "minimax/h3-max-turbo/image-to-video";
const LTX: &str = "lightricks/ltx-2.5/image-to-video/fast";
const SEED_FRAMES: &str = "bytedance/seedance-2.5/us/image-to-video";
const SEED_REFS: &str = "bytedance/seedance-2.5/us/reference-to-video";
const MOTION_26: &str = "fal-ai/kling-video/v2.6/standard/motion-control";
const MOTION_STD: &str = "fal-ai/kling-video/v3/standard/motion-control";

fn media_error(error: RathError) -> RathError {
    error.with_context(Provider::Fal, "video input")
}

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::Fal, detail)
}

/// A compatibility declaration can reuse any supported typed video contract.
pub(super) fn validate_reference_model(model: &str) -> Result<(), RathError> {
    if matches!(
        model,
        KLING_T2V
            | KLING_I2V
            | KLING_MOTION
            | LIP_SYNC
            | WAN_T2V
            | WAN_I2V
            | VEO_START
            | VEO_FRAMES
            | H3
            | LTX
            | SEED_FRAMES
            | SEED_REFS
            | MOTION_26
            | MOTION_STD
    ) {
        Ok(())
    } else {
        Err(RathError::unsupported(
            Provider::Fal,
            "video reference model",
        ))
    }
}

pub(super) fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::Fal, "video input")
}

pub(super) fn validate_config(config: &Option<Value>) -> Result<(), RathError> {
    crate::registry::prepare::native(config.as_ref())?;
    if config.as_ref().is_some_and(|value| !value.is_object()) {
        return Err(invalid("provider_config must be an object"));
    }
    Ok(())
}

/// Encodes Wan image-to-video inputs. The typed frame replaces every previous media alias.
pub(super) fn wan(
    _: &str,
    request: &VideoRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    validate_operation(WAN_I2V, request, fields.native())?;
    settings::wan(request.settings(), fields)?;
    for key in TYPED_MEDIA {
        fields.take_native(key);
    }
    let VideoInput::ImageToVideo { start_image, .. } = request.input() else {
        return Err(unsupported("Wan requires an opening frame"));
    };
    if fields.validation_only() {
        return video_media::validate_image(start_image).map_err(media_error);
    }
    fields.insert("prompt", Value::String(request.prompt().to_owned()))?;
    fields.insert(
        "image_url",
        Value::String(video_media::image(start_image).map_err(media_error)?),
    )
}

const TYPED_MEDIA: [&str; 5] = [
    "prompt",
    "image_url",
    "start_image_url",
    "end_image_url",
    "video_url",
];

/// Preserves native precedence without invoking the selected typed mapper.
pub(super) fn native(
    defaults: &Option<Value>,
    request: &VideoRequest,
    payload: &Value,
    validation_only: bool,
) -> Result<Map<String, Value>, RathError> {
    validate_config(defaults)?;
    validate_config(&request.provider_config)?;
    let Some(native) = payload.as_object().filter(|_| request.prompt.is_empty()) else {
        return Err(invalid(
            "Native requires an object and an empty top-level prompt",
        ));
    };
    if validation_only {
        return Ok(Map::new());
    }
    let mut fields = merged_config(defaults, &request.provider_config);
    fields.extend(native.clone());
    Ok(fields)
}

/// Validates the selected fal contract before writing any typed media.
pub(super) fn translate(
    model: &str,
    request: &VideoRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    validate_operation(model, request, fields.native())?;
    let mut payload = fields.take_inputs();
    settings::apply(model, request.settings(), &mut payload)?;
    for key in TYPED_MEDIA {
        payload.remove(key);
    }
    if model == VEO_FRAMES {
        payload.remove("first_frame_url");
        payload.remove("last_frame_url");
    }
    if !fields.validation_only() {
        if !request.prompt.trim().is_empty() {
            payload.insert("prompt".into(), Value::String(request.prompt.clone()));
        }
        apply_media(model, &mut payload, request).map_err(media_error)?;
    }
    fields.extend(payload)
}

/// The lip-sync algorithm selector is a fal-owned model field, reserved for all other mappings.
pub(super) fn bind_lip_sync(input: &VideoInput, payload: &mut Map<String, Value>) {
    if let VideoInput::LipSync { model, .. } = input {
        let name = match model {
            LipSyncModel::Standard => "lipsync-2",
            LipSyncModel::Pro => "lipsync-2-pro",
        };
        payload.insert("model".into(), Value::String(name.into()));
    }
}

/// Rejects unsupported operations and semantic conflicts before any network request.
fn validate_operation(
    model: &str,
    request: &VideoRequest,
    payload: &Map<String, Value>,
) -> Result<(), RathError> {
    let references = request.standalone_references().map_err(media_error)?;
    let compatible = match &request.input {
        VideoInput::SpeechToVideo { .. }
        | VideoInput::VideoToVideo { .. }
        | VideoInput::ExtendVideo { .. }
        | VideoInput::DialogueToVideo { .. } => false,
        VideoInput::TextToVideo if !references.is_empty() => model == SEED_REFS,
        VideoInput::TextToVideo => matches!(model, KLING_T2V | WAN_T2V | H3),
        VideoInput::ImageToVideo { end_image, .. } => match model {
            WAN_I2V | VEO_START => end_image.is_none(),
            VEO_FRAMES => end_image.is_some(),
            KLING_I2V | H3 | SEED_FRAMES | LTX => true,
            _ => false,
        },
        VideoInput::ReferenceToVideo { .. } => model == SEED_REFS,
        VideoInput::MotionTransfer { .. } => matches!(model, KLING_MOTION | MOTION_26 | MOTION_STD),
        VideoInput::LipSync { .. } => model == LIP_SYNC,
        VideoInput::Native { .. } => true,
    };
    if !compatible {
        return Err(RathError::new(ErrorKind::UnsupportedCapability,
            "typed video operation is unsupported for this endpoint; use Native for explicit native input")
            .with_context(Provider::Fal, "video input"));
    }
    if matches!(
        request.input,
        VideoInput::TextToVideo
            | VideoInput::ImageToVideo { .. }
            | VideoInput::ReferenceToVideo { .. }
    ) {
        if request.prompt.trim().is_empty() {
            return Err(invalid("typed T2V/I2V requires a nonblank prompt"));
        }
        if payload.contains_key("multi_prompt") {
            return Err(invalid("multi_prompt requires Native input"));
        }
    }
    if matches!(request.input, VideoInput::LipSync { .. }) && !request.prompt.is_empty() {
        return Err(invalid("lip sync requires an empty top-level prompt"));
    }
    if matches!(request.input, VideoInput::MotionTransfer { .. })
        && !matches!(
            payload.get("character_orientation").and_then(Value::as_str),
            Some("image" | "video")
        )
    {
        return Err(invalid(
            "motion transfer requires character_orientation: image or video",
        ));
    }
    if !references.is_empty() {
        if references
            .iter()
            .any(|r| matches!(r, VideoReference::Audio(_)))
        {
            return Err(unsupported("audio references on this video route"));
        }
        if ["image_urls", "video_urls", "audio_urls", "task"]
            .iter()
            .any(|key| payload.contains_key(*key))
        {
            return Err(invalid(
                "typed references conflict with native reference or task fields",
            ));
        }
        let images = references
            .iter()
            .filter(|r| matches!(r, VideoReference::Image(_)))
            .count();
        let videos = references.len() - images;
        if images > 0 && videos > 0 {
            return Err(unsupported(
                "mixed reference order on a route with separate image and video lists",
            ));
        }
        if images > 30 || videos > 10 {
            return Err(unsupported("Seedance reference count"));
        }
    }
    Ok(())
}

/// Translates input roles into endpoint-specific field names without retaining media.
fn apply_media(
    model: &str,
    payload: &mut Map<String, Value>,
    request: &VideoRequest,
) -> Result<(), RathError> {
    match request.input() {
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            let (start_key, end_key) = match model {
                KLING_I2V => ("start_image_url", "end_image_url"),
                VEO_FRAMES => ("first_frame_url", "last_frame_url"),
                _ => ("image_url", "end_image_url"),
            };
            crate::video::translator::write_frames(
                payload,
                (Some(start_key), Some(end_key)),
                start_image,
                end_image.as_ref(),
                video_media::image,
            )?;
        }
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. }
            if !request.references().is_empty() =>
        {
            let references = request.references();
            let mut urls = Vec::with_capacity(references.len());
            for reference in references {
                urls.push(match reference {
                    VideoReference::Image(image) => video_media::image(image)?,
                    VideoReference::Video(video) => video_media::video(video, false)?,
                    VideoReference::Audio(_) => {
                        return Err(unsupported("audio references on this video route"));
                    }
                });
            }
            let key = if matches!(references.first(), Some(VideoReference::Video(_))) {
                "video_urls"
            } else {
                "image_urls"
            };
            payload.insert(key.into(), Value::from(urls));
            payload.insert("task".into(), Value::from("reference"));
        }
        VideoInput::MotionTransfer {
            character_image,
            driving_video,
        } => {
            payload.insert(
                "image_url".into(),
                Value::String(video_media::image(character_image)?),
            );
            payload.insert(
                "video_url".into(),
                Value::String(video_media::video(driving_video, false)?),
            );
        }
        VideoInput::LipSync {
            video,
            audio,
            sync_mode,
            ..
        } => {
            apply_lip_sync(payload, video, audio, sync_mode)?;
        }
        _ => {}
    }
    Ok(())
}

/// Maps the typed lip-sync media and explicit provider controls.
fn apply_lip_sync(
    payload: &mut Map<String, Value>,
    video: &crate::video::VideoData,
    audio: &crate::audio::generation::AudioData,
    sync_mode: &LipSyncMode,
) -> Result<(), RathError> {
    payload.insert(
        "video_url".into(),
        Value::String(video_media::video(video, false)?),
    );
    payload.insert(
        "audio_url".into(),
        Value::String(video_media::audio(audio, false)?),
    );
    let mode = match sync_mode {
        LipSyncMode::CutOff => "cut_off",
        LipSyncMode::Loop => "loop",
        LipSyncMode::Bounce => "bounce",
        LipSyncMode::Silence => "silence",
        LipSyncMode::Remap => "remap",
    };
    payload.insert("sync_mode".into(), Value::String(mode.into()));
    Ok(())
}

#[cfg(test)]
#[path = "tests/video_input.rs"]
mod tests;
