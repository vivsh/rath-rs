//! Explicit endpoint mappings; native mode deliberately bypasses model-input translation.
use super::{merged_config, video_media};
use crate::core::{ErrorKind, Provider, RathError};
use crate::video::{LipSyncMode, LipSyncModel, VideoInput, VideoRequest};
use serde_json::{Map, Value};
mod settings;
use crate::video::VideoReference;

use crate::catalog::NativeVideoMapping;

fn media_error(error: RathError) -> RathError {
    error.with_context(Provider::Fal, "video input")
}

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::Fal, detail)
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
    profile: Option<&NativeVideoMapping>,
    request: &VideoRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    let profile =
        profile.ok_or_else(|| unsupported("typed video operation requires a declared mapping"))?;
    validate_operation(profile, request, fields.native())?;
    let mut payload = fields.take_inputs();
    settings::apply(&profile.output, request.settings(), &mut payload)?;
    for key in TYPED_MEDIA {
        payload.remove(key);
    }
    if let Some(frame_fields) = &profile.frame_fields {
        payload.remove(&frame_fields.start);
        payload.remove(&frame_fields.end);
    }
    if let Some(motion) = &profile.motion_fields {
        payload.remove(&motion.image);
        payload.remove(&motion.video);
    }
    if !fields.validation_only() {
        if !request.prompt.trim().is_empty() {
            payload.insert("prompt".into(), Value::String(request.prompt.clone()));
        }
        apply_media(profile, &mut payload, request).map_err(media_error)?;
    } else if profile.output.frame_count.is_some()
        && let VideoInput::ImageToVideo { start_image, .. } = request.input()
    {
        video_media::validate_image(start_image).map_err(media_error)?;
    }
    fields.extend(payload)
}

/// The lip-sync algorithm selector is a fal-owned model field, reserved for all other mappings.
pub(super) fn bind_lip_sync(
    input: &VideoInput,
    selectors: Option<&crate::catalog::LipSyncSelectors>,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    if let VideoInput::LipSync { model, .. } = input {
        let selectors = selectors
            .ok_or_else(|| invalid("lip-sync profile requires catalogue model selectors"))?;
        let name = match model {
            LipSyncModel::Standard => &selectors.standard,
            LipSyncModel::Pro => &selectors.pro,
        };
        if name.trim().is_empty() {
            return Err(invalid("lip-sync model selector must not be empty"));
        }
        payload.insert("model".into(), Value::String(name.clone()));
    }
    Ok(())
}

/// Rejects unsupported operations and semantic conflicts before any network request.
fn validate_operation(
    profile: &NativeVideoMapping,
    request: &VideoRequest,
    payload: &Map<String, Value>,
) -> Result<(), RathError> {
    profile.roles.check(request).map_err(media_error)?;
    let references = request.standalone_references().map_err(media_error)?;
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
    if matches!(request.input, VideoInput::MotionTransfer { .. }) {
        let motion = profile
            .motion_fields
            .as_ref()
            .ok_or_else(|| unsupported("missing motion-transfer mapping"))?;
        for (key, allowed) in &motion.required_controls {
            if !payload
                .get(key)
                .is_some_and(|value| allowed.contains(value))
            {
                return Err(invalid(&format!(
                    "motion transfer requires {key} with a declared allowed value"
                )));
            }
        }
    }
    if !references.is_empty() {
        let mapping = profile
            .reference_fields
            .as_ref()
            .ok_or_else(|| unsupported("missing reference mapping"))?;
        if references
            .iter()
            .any(|r| matches!(r, VideoReference::Audio(_)))
        {
            return Err(unsupported("audio references on this video route"));
        }
        if mapping
            .images
            .iter()
            .chain(mapping.videos.iter())
            .chain(mapping.task.iter().map(|(key, _)| key))
            .any(|key| payload.contains_key(key))
            || payload.contains_key("audio_urls")
        {
            return Err(invalid(
                "typed references conflict with native reference or task fields",
            ));
        }
    }
    Ok(())
}

/// Translates input roles into endpoint-specific field names without retaining media.
fn apply_media(
    profile: &NativeVideoMapping,
    payload: &mut Map<String, Value>,
    request: &VideoRequest,
) -> Result<(), RathError> {
    match request.input() {
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            let mapping = profile
                .frame_fields
                .as_ref()
                .ok_or_else(|| unsupported("missing native frame field mapping"))?;
            let (start_key, end_key) = (mapping.start.as_str(), mapping.end.as_str());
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
            let mapping = profile
                .reference_fields
                .as_ref()
                .ok_or_else(|| unsupported("missing reference mapping"))?;
            let references = request.references();
            let mut urls = Vec::with_capacity(references.len());
            let videos = matches!(references.first(), Some(VideoReference::Video(_)));
            for reference in references {
                urls.push(match reference {
                    VideoReference::Image(image) if !videos => video_media::image(image)?,
                    VideoReference::Video(video) if videos => video_media::video(video, false)?,
                    _ => return Err(unsupported("mixed or audio references on this video route")),
                });
            }
            let field = if videos {
                &mapping.videos
            } else {
                &mapping.images
            };
            let field = field
                .as_ref()
                .ok_or_else(|| unsupported("missing reference field mapping"))?;
            payload.insert(field.clone(), Value::from(urls));
            if let Some((key, value)) = &mapping.task {
                payload.insert(key.clone(), value.clone());
            }
        }
        VideoInput::MotionTransfer {
            character_image,
            driving_video,
        } => {
            let mapping = profile
                .motion_fields
                .as_ref()
                .ok_or_else(|| unsupported("missing motion-transfer mapping"))?;
            payload.insert(
                mapping.image.clone(),
                Value::String(video_media::image(character_image)?),
            );
            payload.insert(
                mapping.video.clone(),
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
