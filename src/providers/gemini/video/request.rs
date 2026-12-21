//! Validated Veo inputs and native parameter controls; no input URLs are fetched.
use super::super::media;
use crate::video::{Canvas, VideoInput, VideoOptions, VideoReference, VideoRequest};
use crate::{ModelUrl, Provider, RathError, images::ImageData};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};
mod controls;

/// The declared native video transport contract.
pub(super) fn model(url: &ModelUrl) -> Result<&crate::catalog::NativeVideoMapping, RathError> {
    url.protocol_binding()
        .and_then(|b| b.parameters.video.as_ref())
        .ok_or_else(|| unsupported("video mapping"))
}
/// Uses the bound API root and model; requests cannot override routing.
pub(super) fn submit_url(url: &ModelUrl) -> String {
    format!(
        "{}/models/{}:predictLongRunning",
        api_root(url),
        target_model(url)
    )
}

/// Returns the actual model in the provider's operation and receipt paths.
pub(super) fn target_model(url: &ModelUrl) -> &str {
    url.model.strip_prefix("models/").unwrap_or(&url.model)
}

pub(super) fn api_root(url: &ModelUrl) -> &str {
    url.base_url
        .as_deref()
        .unwrap_or("https://generativelanguage.googleapis.com/v1beta")
        .trim_end_matches('/')
}

/// Merges immutable defaults with generation controls while excluding verification configuration.
pub(super) fn config(
    defaults: Option<&Value>,
    request: Option<&Value>,
) -> Result<Map<String, Value>, RathError> {
    let mut config = media::config(
        defaults,
        None,
        &["parameters", "webhook_signing_secret_env"],
    )?;
    config.remove("webhook_signing_secret_env");
    config.extend(media::config(None, request, &["parameters"])?);
    if config
        .get("parameters")
        .is_some_and(|value| !value.is_object())
    {
        return Err(media::invalid("Veo parameters must be an object"));
    }
    Ok(config)
}

/// Builds exactly one typed instance, rejecting every input/control absent from this adapter.
pub(super) fn payload(
    url: &ModelUrl,
    options: &VideoOptions,
    request: &VideoRequest,
) -> Result<Value, RathError> {
    let mut config = prepare(url, options, request)?;
    let mapping = model(url)?;
    let mut instance = Map::from_iter([("prompt".into(), json!(request.prompt))]);
    match &request.input {
        VideoInput::TextToVideo if request.references().is_empty() => {}
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            instance.insert("image".into(), image(mapping, start_image)?);
            if let Some(image_data) = end_image {
                instance.insert("lastFrame".into(), image(mapping, image_data)?);
            }
        }
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => {
            let references = request.references();
            let mut assets = Vec::with_capacity(references.len());
            for reference in references {
                let VideoReference::Image(asset) = reference else {
                    return Err(unsupported("Veo video guidance"));
                };
                let (mime, data) = checked_image(mapping, asset)?;
                assets.push(json!({"image":{"inlineData":{"mimeType":mime,"data":data}},"referenceType":"asset"}));
            }
            instance.insert("referenceImages".into(), Value::Array(assets));
        }
        _ => return Err(RathError::unsupported(Provider::Gemini, "video input")),
    }
    config.insert("instances".into(), json!([instance]));
    Ok(Value::Object(config))
}

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::Gemini, detail)
}

/// Checks media roles and composes the actual Veo parameters without copying any media.
pub(super) fn prepare(
    url: &ModelUrl,
    options: &VideoOptions,
    request: &VideoRequest,
) -> Result<Map<String, Value>, RathError> {
    if request.webhook_url().is_some() {
        return Err(unsupported(
            "dynamic video webhooks; register a project webhook",
        ));
    }
    if request.prompt().trim().is_empty() {
        return Err(media::invalid("Veo requires a nonblank prompt"));
    }
    let mapping = model(url)?;
    validate_roles(mapping, request)?;
    let mut config = config(options.provider_config.as_ref(), request.provider_config())?;
    let parameters = config.entry("parameters").or_insert_with(|| json!({}));
    let settings = request.settings();
    for (used, key) in [
        (settings.duration_seconds().is_some(), "durationSeconds"),
        (settings.canvas().is_some(), "aspectRatio"),
        (
            matches!(settings.canvas(), Some(Canvas::Exact { .. }))
                || settings.resolution().is_some(),
            "resolution",
        ),
        (settings.generate_audio().is_some(), "generateAudio"),
    ] {
        if used
            && [options.provider_config.as_ref(), request.provider_config()]
                .into_iter()
                .flatten()
                .any(|v| v.get("parameters").and_then(|p| p.get(key)).is_some())
        {
            return Err(media::invalid(format!(
                "portable video setting conflicts with native {key}"
            )));
        }
    }
    let mut inputs = crate::registry::InputFields::new(Some(parameters), None)?;
    mapping.output.apply(settings, &mut inputs)?;
    let mapped = inputs.finish()?;
    if !settings.is_empty() {
        mapping.output.check_rules(&mapped)?;
    }
    if !request.references().is_empty()
        && let Some(required) = mapping.reference_duration
        && mapped
            .get("durationSeconds")
            .and_then(Value::as_u64)
            .is_some_and(|d| d != u64::from(required))
    {
        return Err(unsupported("reference guidance requires declared duration"));
    }
    *parameters = Value::Object(mapped);
    controls::validate(mapping, parameters, request)?;
    Ok(config)
}

/// Preflights the media kinds and reference count for the selected Veo variant.
fn validate_roles(
    mapping: &crate::catalog::NativeVideoMapping,
    request: &VideoRequest,
) -> Result<(), RathError> {
    mapping.roles.check(request)?;
    let references = request.standalone_references()?;
    match request.input() {
        VideoInput::TextToVideo if references.is_empty() => {}
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            inline(mapping, start_image)?;
            if let Some(end) = end_image {
                inline(mapping, end)?;
            }
        }
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => {
            for r in references {
                let VideoReference::Image(asset) = r else {
                    return Err(unsupported("Veo video guidance"));
                };
                inline(mapping, asset)?;
            }
        }
        _ => return Err(unsupported("video input")),
    }
    Ok(())
}

/// Checks the inline media representation and declared limits without decoding or fetching it.
fn inline<'a>(
    mapping: &crate::catalog::NativeVideoMapping,
    value: &'a ImageData,
) -> Result<(&'a str, &'a str), RathError> {
    let ImageData::Base64 { mime_type, data } = value else {
        return Err(unsupported("Veo requires inline base64 images"));
    };
    if !mapping.inline_frame_mime_types.contains(mime_type) {
        return Err(media::invalid(
            "video input image MIME type outside declared formats",
        ));
    }
    if data.is_empty()
        || mapping
            .max_frame_base64_bytes
            .is_some_and(|max| data.len() > max)
    {
        return Err(media::invalid(
            "video input image must be nonempty and within the declared encoded size limit",
        ));
    }
    Ok((mime_type, data))
}

/// Validates the caller's encoded image for use in either Gemini wire representation.
fn checked_image<'a>(
    mapping: &crate::catalog::NativeVideoMapping,
    value: &'a ImageData,
) -> Result<(&'a str, &'a str), RathError> {
    let (mime_type, data) = inline(mapping, value)?;
    STANDARD
        .decode(data)
        .map_err(|_| media::invalid("invalid Veo image base64"))?;
    Ok((mime_type, data))
}

/// Encodes a boundary frame in the existing Veo image representation.
fn image(
    mapping: &crate::catalog::NativeVideoMapping,
    value: &ImageData,
) -> Result<Value, RathError> {
    let (mime_type, data) = checked_image(mapping, value)?;
    Ok(json!({"bytesBase64Encoded":data, "mimeType":mime_type}))
}
