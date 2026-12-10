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

const WAN_I2V: &str = "fal-ai/wan/v2.2-5b/image-to-video";
const VEO_START: &str = "fal-ai/veo3.1/fast/image-to-video";
const VEO_FRAMES: &str = "fal-ai/veo3.1/fast/first-last-frame-to-video";
const H3: &str = "minimax/h3-max-turbo/image-to-video";
const LTX: &str = "lightricks/ltx-2.5/image-to-video/fast";
const SEED_FRAMES: &str = "bytedance/seedance-2.5/us/image-to-video";
const SEED_REFS: &str = "bytedance/seedance-2.5/us/reference-to-video";
const MOTION_26: &str = "fal-ai/kling-video/v2.6/standard/motion-control";
const MOTION_STD: &str = "fal-ai/kling-video/v3/standard/motion-control";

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

/// Merges operation-local settings, with explicit native or typed inputs taking precedence.
pub(super) fn payload(
    model: &str,
    defaults: &Option<Value>,
    request: &VideoRequest,
) -> Result<Map<String, Value>, RathError> {
    validate_config(defaults)?;
    validate_config(&request.provider_config)?;
    let mut payload = merged_config(defaults, &request.provider_config);
    if let VideoInput::Native { payload: native } = &request.input {
        if !request.prompt.is_empty() {
            return Err(invalid("Native input requires an empty top-level prompt"));
        }
        let native = native
            .as_object()
            .ok_or_else(|| invalid("Native payload must be an object"))?;
        payload.extend(native.clone());
        return Ok(payload);
    }
    validate_operation(model, request, &payload)?;
    settings::apply(model, request.settings(), &mut payload)?;
    for key in [
        "prompt",
        "image_url",
        "start_image_url",
        "end_image_url",
        "video_url",
    ] {
        payload.remove(key);
    }
    if model == VEO_FRAMES {
        payload.remove("first_frame_url");
        payload.remove("last_frame_url");
    }
    if !request.prompt.trim().is_empty() {
        payload.insert("prompt".into(), Value::String(request.prompt.clone()));
    }
    apply_media(model, &mut payload, &request.input)?;
    Ok(payload)
}

/// Preflights semantic roles and portable controls without copying or encoding media assets.
pub(super) fn validate(
    model: &str,
    defaults: &Option<Value>,
    request: &VideoRequest,
) -> Result<(), RathError> {
    validate_config(defaults)?;
    validate_config(&request.provider_config)?;
    if let VideoInput::Native { payload } = &request.input {
        return if request.prompt.is_empty() && payload.is_object() {
            Ok(())
        } else {
            Err(invalid(
                "Native requires an object and an empty top-level prompt",
            ))
        };
    }
    let mut controls = merged_config(defaults, &request.provider_config);
    validate_operation(model, request, &controls)?;
    settings::apply(model, request.settings(), &mut controls)
}

/// Rejects unsupported operations and semantic conflicts before any network request.
fn validate_operation(
    model: &str,
    request: &VideoRequest,
    payload: &Map<String, Value>,
) -> Result<(), RathError> {
    let compatible = match &request.input {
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
    if let VideoInput::ReferenceToVideo { references } = &request.input {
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
    input: &VideoInput,
) -> Result<(), RathError> {
    match input {
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            let (start_key, end_key) = match model {
                KLING_I2V => ("start_image_url", "end_image_url"),
                VEO_FRAMES => ("first_frame_url", "last_frame_url"),
                _ => ("image_url", "end_image_url"),
            };
            payload.insert(
                start_key.into(),
                Value::String(video_media::image(start_image)?),
            );
            if let Some(image) = end_image {
                payload.insert(end_key.into(), Value::String(video_media::image(image)?));
            }
        }
        VideoInput::ReferenceToVideo { references } => {
            let mut urls = Vec::with_capacity(references.len());
            for reference in references {
                urls.push(match reference {
                    VideoReference::Image(image) => video_media::image(image)?,
                    VideoReference::Video(video) => video_media::video(video)?,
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
                Value::String(video_media::video(driving_video)?),
            );
        }
        VideoInput::LipSync {
            video,
            audio,
            model,
            sync_mode,
        } => {
            apply_lip_sync(payload, video, audio, model, sync_mode)?;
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
    model: &LipSyncModel,
    sync_mode: &LipSyncMode,
) -> Result<(), RathError> {
    payload.insert(
        "video_url".into(),
        Value::String(video_media::video(video)?),
    );
    payload.insert(
        "audio_url".into(),
        Value::String(video_media::audio(audio)?),
    );
    let model = match model {
        LipSyncModel::Standard => "lipsync-2",
        LipSyncModel::Pro => "lipsync-2-pro",
    };
    let mode = match sync_mode {
        LipSyncMode::CutOff => "cut_off",
        LipSyncMode::Loop => "loop",
        LipSyncMode::Bounce => "bounce",
        LipSyncMode::Silence => "silence",
        LipSyncMode::Remap => "remap",
    };
    payload.insert("model".into(), Value::String(model.into()));
    payload.insert("sync_mode".into(), Value::String(mode.into()));
    Ok(())
}

#[cfg(test)]
#[path = "tests/video_input.rs"]
mod tests;
