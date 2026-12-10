//! OpenRouter's normalized typed video requests and native escape hatch.

use crate::images::ImageData;
use crate::video::{VideoData, VideoInput, VideoReference, VideoRequest};
use crate::{ErrorKind, Provider, RathError};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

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

/// Merges native controls while keeping model, callback and typed media bound by Rath.
pub(super) fn prepare(
    contract: &str,
    defaults: Option<&Value>,
    request: &VideoRequest,
) -> Result<Value, RathError> {
    validate_config(request.provider_config.as_ref())?;
    let mut payload = crate::llm::native_defaults(
        request.provider_config.clone().unwrap_or_else(|| json!({})),
        defaults,
    );
    super::settings::apply(contract, request, &mut payload)?;
    if let VideoInput::Native { payload: native } = request.input() {
        if !request.prompt.is_empty() {
            return Err(invalid(
                "Native video input requires an empty top-level prompt",
            ));
        }
        if !native.is_object() {
            return Err(invalid("Native video payload must be an object"));
        }
        validate_config(Some(native))?;
    } else {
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
    }
    Ok(payload)
}

/// Encodes typed inputs on the target model after applying its selected compatibility contract.
pub(super) fn payload(
    model: &str,
    contract: &str,
    defaults: Option<&Value>,
    request: &VideoRequest,
) -> Result<Value, RathError> {
    let mut payload = prepare(contract, defaults, request)?;
    match &request.input {
        VideoInput::Native { payload: native } => {
            payload = crate::llm::native_defaults(native.clone(), Some(&payload));
        }
        VideoInput::TextToVideo
        | VideoInput::ImageToVideo { .. }
        | VideoInput::ReferenceToVideo { .. } => {
            payload["prompt"] = json!(request.prompt);
            if let VideoInput::ReferenceToVideo { references } = request.input() {
                let assets = references
                    .iter()
                    .map(reference)
                    .collect::<Result<Vec<_>, _>>()?;
                payload["input_references"] = json!(assets);
                payload["task"] = json!("generate");
            }
            if let VideoInput::ImageToVideo {
                start_image,
                end_image,
            } = &request.input
            {
                let mut frames = vec![frame(start_image, "first_frame")?];
                if let Some(end) = end_image {
                    frames.push(frame(end, "last_frame")?);
                }
                payload["frame_images"] = json!(frames);
            }
        }
        _ => {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "typed video operation",
            ));
        }
    }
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
