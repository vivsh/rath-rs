//! OpenRouter's normalized typed video requests and native escape hatch.

use crate::images::ImageData;
use crate::video::{VideoData, VideoInput, VideoReference, VideoRequest};
use crate::{ErrorKind, Provider, RathError};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};

pub(super) fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

/// Rejects reserved model and transport overrides in a generation payload.
pub(super) fn validate_config(config: Option<&Value>) -> Result<(), RathError> {
    crate::registry::prepare::native(config)?;
    if config.is_some_and(|config| config.get("callback_url").is_some()) {
        return Err(invalid("callback_url must be set with with_webhook_url"));
    }
    if config.is_some_and(|config| config.get(super::webhook::SECRET_ENV_SETTING).is_some()) {
        return Err(invalid("webhook_signing_secret_env is a client option"));
    }
    Ok(())
}

/// Combines the explicit native object with the client and request layers, without translation.
pub(super) fn native(
    defaults: Option<&Value>,
    request: &VideoRequest,
    native: &Value,
) -> Result<Value, RathError> {
    validate_config(request.provider_config())?;
    if !request.prompt.is_empty() {
        return Err(invalid(
            "Native video input requires an empty top-level prompt",
        ));
    }
    let object = native
        .as_object()
        .ok_or_else(|| invalid("Native video payload must be an object"))?;
    validate_config(Some(native))?;
    let mut fields = crate::registry::InputFields::new(defaults, request.provider_config())?;
    let mut input = fields.take_inputs();
    input.extend(object.clone());
    Ok(Value::Object(input))
}

/// Applies verified role and setting limits before encoding nested frames or guidance.
pub(super) fn translate(
    contract: &str,
    request: &VideoRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    validate_config(request.provider_config())?;
    let mut payload = Value::Object(fields.take_inputs());
    super::settings::apply(contract, request, &mut payload)?;
    if request.prompt().trim().is_empty() {
        return Err(invalid("typed video requires a nonblank prompt"));
    }
    if [
        "frame_images",
        "input_references",
        "task",
        "previous_job_id",
    ]
    .iter()
    .any(|key| payload.get(key).is_some())
    {
        return Err(invalid(
            "native media or task fields require Native video input",
        ));
    }
    let Value::Object(mut inputs) = payload else {
        return Err(invalid("expected a video payload object"));
    };
    if !fields.validation_only() {
        typed_inputs(request, &mut inputs)?;
    }
    fields.extend(inputs)
}

impl crate::video::VideoTranslator {
    /// Uses OpenRouter's nested frames and visual references, with optional duration, audio,
    /// aspect ratio or exact size. Register only for models that accept the supplied controls.
    /// The application's pattern determines which models share this contract.
    pub fn openrouter() -> impl crate::registry::Translator<VideoRequest> {
        |_: &str, request: &VideoRequest, output: &mut crate::registry::InputFields| {
            request.validate_settings()?;
            let mut fields = Map::new();
            typed_inputs(request, &mut fields)?;
            let settings = request.settings();
            if let Some(seconds) = settings.duration_seconds() {
                fields.insert("duration".into(), json!(seconds));
            }
            if let Some(audio) = settings.generate_audio() {
                fields.insert("generate_audio".into(), json!(audio));
            }
            if let Some(canvas) = settings.canvas() {
                use crate::images::Canvas;
                let (name, value) = match canvas {
                    Canvas::Exact { width, height } => ("size", format!("{width}x{height}")),
                    Canvas::AspectRatio { width, height } => {
                        ("aspect_ratio", format!("{width}:{height}"))
                    }
                };
                fields.insert(name.into(), Value::String(value));
            }
            output.extend(fields)
        }
    }
}

/// Shares OpenRouter's role encoding between the verified contracts and application mappings.
fn typed_inputs(request: &VideoRequest, fields: &mut Map<String, Value>) -> Result<(), RathError> {
    if request.prompt().trim().is_empty() {
        return Err(invalid("typed video requires a nonblank prompt"));
    }
    fields.insert("prompt".into(), json!(request.prompt()));
    match request.input() {
        VideoInput::TextToVideo => {}
        VideoInput::ReferenceToVideo { references } => {
            let assets = references
                .iter()
                .map(reference)
                .collect::<Result<Vec<_>, _>>()?;
            fields.insert("input_references".into(), Value::Array(assets));
            fields.insert("task".into(), json!("generate"));
        }
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            let mut frames = vec![frame(start_image, "first_frame")?];
            if let Some(end) = end_image {
                frames.push(frame(end, "last_frame")?);
            }
            fields.insert("frame_images".into(), Value::Array(frames));
        }
        _ => {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "typed video operation",
            ));
        }
    }
    Ok(())
}

/// Attaches the client's immutable model ID and the validated per-call callback.
pub(super) fn envelope(
    model: &str,
    request: &VideoRequest,
    mut payload: Value,
) -> Result<Value, RathError> {
    payload["model"] = json!(model);
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, true)?;
        payload["callback_url"] = json!(url);
    }
    Ok(payload)
}

/// Converts typed image data into a documented first- or last-frame reference.
fn frame(image: &ImageData, role: &str) -> Result<Value, RathError> {
    Ok(json!({"type":"image_url","image_url":{"url":image_location(image)?},"frame_type":role}))
}

/// Keeps visual references in caller order and never substitutes a frame or edit source.
fn reference(asset: &VideoReference) -> Result<Value, RathError> {
    match asset {
        VideoReference::Image(image) => {
            Ok(json!({"type":"image_url","image_url":{"url":image_location(image)?}}))
        }
        VideoReference::Video(VideoData::Url { url }) => {
            crate::jobs::webhook_url(url)
                .map_err(|_| invalid("video guidance requires an absolute HTTPS URL"))?;
            Ok(json!({"type":"video_url","video_url":{"url":url}}))
        }
        _ => Err(RathError::unsupported(
            Provider::OpenRouter,
            "inline video reference",
        )),
    }
}

/// Encodes a validated frame or image reference without fetching it.
fn image_location(image: &ImageData) -> Result<String, RathError> {
    let location = match image {
        ImageData::Url { url } => {
            crate::jobs::webhook_url(url).map_err(|_| invalid(
                "video frame URL must be absolute HTTPS without credentials, whitespace or a fragment",
            ))?;
            url.clone()
        }
        ImageData::Base64 { mime_type, data } => {
            let valid_mime = mime_type.strip_prefix("image/").is_some_and(|suffix| {
                !suffix.is_empty()
                    && suffix
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
            });
            if !valid_mime || data.is_empty() || STANDARD.decode(data).is_err() {
                return Err(invalid(
                    "inline video frame requires a nonempty base64 image and MIME type",
                ));
            }
            format!("data:{mime_type};base64,{data}")
        }
    };
    Ok(location)
}
