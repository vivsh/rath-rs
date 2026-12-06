//! Explicit endpoint mappings; native mode deliberately bypasses model-input translation.
use super::{merged_config, video_media};
use crate::core::{ErrorKind, Provider, RathError};
use crate::video::{LipSyncMode, LipSyncModel, VideoInput, VideoRequest};
use serde_json::{Map, Value};

pub(super) const KLING_T2V: &str = "fal-ai/kling-video/v3/pro/text-to-video";
pub(super) const KLING_I2V: &str = "fal-ai/kling-video/v3/pro/image-to-video";
pub(super) const KLING_MOTION: &str = "fal-ai/kling-video/v3/pro/motion-control";
pub(super) const LIP_SYNC: &str = "fal-ai/sync-lipsync/v2";
pub(super) const WAN_T2V: &str = "fal-ai/wan/v2.2-a14b/text-to-video";

/// A compatibility declaration can reuse any supported typed video contract.
pub(super) fn validate_reference_model(model: &str) -> Result<(), RathError> {
    if matches!(
        model,
        KLING_T2V | KLING_I2V | KLING_MOTION | LIP_SYNC | WAN_T2V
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
    for key in [
        "prompt",
        "image_url",
        "start_image_url",
        "end_image_url",
        "video_url",
    ] {
        payload.remove(key);
    }
    if !request.prompt.trim().is_empty() {
        payload.insert("prompt".into(), Value::String(request.prompt.clone()));
    }
    apply_media(&mut payload, &request.input)?;
    Ok(payload)
}

/// Rejects unsupported operations and semantic conflicts before any network request.
fn validate_operation(
    model: &str,
    request: &VideoRequest,
    payload: &Map<String, Value>,
) -> Result<(), RathError> {
    let compatible = match request.input {
        VideoInput::TextToVideo => matches!(model, KLING_T2V | WAN_T2V),
        VideoInput::ImageToVideo { .. } => model == KLING_I2V,
        VideoInput::MotionTransfer { .. } => model == KLING_MOTION,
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
        VideoInput::TextToVideo | VideoInput::ImageToVideo { .. }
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
    Ok(())
}

/// Translates input roles into endpoint-specific field names without retaining media.
fn apply_media(payload: &mut Map<String, Value>, input: &VideoInput) -> Result<(), RathError> {
    match input {
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            payload.insert(
                "start_image_url".into(),
                Value::String(video_media::image(start_image)?),
            );
            if let Some(image) = end_image {
                payload.insert(
                    "end_image_url".into(),
                    Value::String(video_media::image(image)?),
                );
            }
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
