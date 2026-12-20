//! Validated Veo inputs and native parameter controls; no input URLs are fetched.
use super::super::media;
use crate::video::{Canvas, VideoInput, VideoOptions, VideoReference, VideoRequest};
use crate::{ModelUrl, Provider, RathError, images::ImageData};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};
mod controls;

/// Restricts typed generation to the documented Veo 3.1 variants.
pub(super) fn model(value: &str) -> Result<&str, RathError> {
    let value = value.strip_prefix("models/").unwrap_or(value);
    match value {
        "veo-3.1-generate-preview"
        | "veo-3.1-fast-generate-preview"
        | "veo-3.1-lite-generate-preview" => Ok(value),
        _ => Err(RathError::unsupported(Provider::Gemini, "video model")),
    }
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
    let mut instance = Map::from_iter([("prompt".into(), json!(request.prompt))]);
    match &request.input {
        VideoInput::TextToVideo if request.references().is_empty() => {}
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            instance.insert("image".into(), image(start_image)?);
            if let Some(image_data) = end_image {
                instance.insert("lastFrame".into(), image(image_data)?);
            }
        }
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => {
            let references = request.references();
            let mut assets = Vec::with_capacity(references.len());
            for reference in references {
                let VideoReference::Image(asset) = reference else {
                    return Err(unsupported("Veo video guidance"));
                };
                let (mime, data) = checked_image(asset)?;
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
    let model = model(url.contract_model())?;
    validate_roles(model, request)?;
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
    if let Some(s) = settings.duration_seconds() {
        if !matches!(s, 4 | 6 | 8) {
            return Err(unsupported("requested Veo duration"));
        }
        parameters["durationSeconds"] = json!(s);
    }
    if settings.generate_audio() == Some(false) {
        return Err(unsupported("silent output on Veo with native audio"));
    }
    if let Some(canvas) = settings.canvas() {
        let ratio = if let Canvas::Exact { width, height } = canvas {
            let resolution = match (width.max(height), width.min(height)) {
                (1280, 720) => "720p",
                (1920, 1080) => "1080p",
                (3840, 2160) if model != "veo-3.1-lite-generate-preview" => "4k",
                _ => return Err(unsupported("requested Veo dimensions")),
            };
            parameters["resolution"] = json!(resolution);
            if width > height { "16:9" } else { "9:16" }
        } else {
            canvas
                .ratio_label(&["16:9", "9:16"])
                .ok_or_else(|| unsupported("requested Veo aspect ratio"))?
        };
        parameters["aspectRatio"] = json!(ratio);
    }
    if let Some(resolution) = settings.resolution() {
        let labels: &[&str] = if model == "veo-3.1-lite-generate-preview" {
            &["720p", "1080p"]
        } else {
            &["720p", "1080p", "4k"]
        };
        parameters["resolution"] = json!(resolution.label(labels)?);
    }
    if parameters["durationSeconds"]
        .as_u64()
        .is_some_and(|d| d != 8)
        && (!request.references().is_empty()
            || (!settings.is_empty()
                && matches!(parameters["resolution"].as_str(), Some("1080p" | "4k"))))
    {
        return Err(unsupported("this Veo configuration requires eight seconds"));
    }
    controls::validate(model, parameters, request)?;
    Ok(config)
}

/// Preflights the media kinds and reference count for the selected Veo variant.
fn validate_roles(model: &str, request: &VideoRequest) -> Result<(), RathError> {
    let references = request.standalone_references()?;
    match request.input() {
        VideoInput::TextToVideo if references.is_empty() => {}
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            inline(start_image)?;
            if let Some(end) = end_image {
                inline(end)?;
            }
        }
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => {
            if model == "veo-3.1-lite-generate-preview" || references.len() > 3 {
                return Err(unsupported("Veo reference images for this model or count"));
            }
            for r in references {
                let VideoReference::Image(asset) = r else {
                    return Err(unsupported("Veo video guidance"));
                };
                inline(asset)?;
            }
        }
        _ => return Err(unsupported("video input")),
    }
    Ok(())
}

/// Checks the media representation without decoding or fetching it.
fn inline(value: &ImageData) -> Result<(), RathError> {
    match value {
        ImageData::Base64 { .. } => Ok(()),
        _ => Err(unsupported("Veo requires inline base64 images")),
    }
}

/// Validates the caller's encoded image for use in either Gemini wire representation.
fn checked_image(value: &ImageData) -> Result<(&str, &str), RathError> {
    let ImageData::Base64 { mime_type, data } = value else {
        return Err(RathError::unsupported(
            Provider::Gemini,
            "Veo requires inline base64 images",
        ));
    };
    if !matches!(mime_type.as_str(), "image/png" | "image/jpeg") {
        return Err(media::invalid(
            "Veo input images must be image/png or image/jpeg",
        ));
    }
    if data.is_empty() || data.len() > 28_000_000 {
        return Err(media::invalid(
            "Veo input images must be nonempty and at most 28 MB encoded",
        ));
    }
    STANDARD
        .decode(data)
        .map_err(|_| media::invalid("invalid Veo image base64"))?;
    Ok((mime_type, data))
}

/// Encodes a boundary frame in the existing Veo image representation.
fn image(value: &ImageData) -> Result<Value, RathError> {
    let (mime_type, data) = checked_image(value)?;
    Ok(json!({"bytesBase64Encoded":data, "mimeType":mime_type}))
}
