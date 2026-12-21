//! Model-specific Gemini text-to-image size and aspect ratio validation.
use super::media;
use crate::images::{Canvas, ImageData, ImageOptions, ImageRequest};
use crate::{ModelUrl, Provider, RathError};
use serde_json::{Map, Value, json};

/// The configured native image mapping, selected without model discovery.
pub(super) fn model(url: &ModelUrl) -> Result<&crate::catalog::NativeImageMapping, RathError> {
    url.protocol_binding()
        .and_then(|binding| binding.parameters.image.as_ref())
        .ok_or_else(|| RathError::unsupported(Provider::Gemini, "image generation mapping"))
}

/// Rejects native schema extensions that cannot be represented faithfully by this adapter.
pub(super) fn config(
    model: &crate::catalog::NativeImageMapping,
    defaults: Option<&Value>,
    request: Option<&Value>,
) -> Result<Map<String, Value>, RathError> {
    for value in [defaults, request].into_iter().flatten() {
        let config = media::config(Some(value), None, &["generationConfig", "safetySettings"])?;
        if let Some(generation) = config.get("generationConfig") {
            let fields = media::config(Some(generation), None, &["imageConfig"])?;
            if let Some(image) = fields.get("imageConfig") {
                image_config(model, image)?;
            }
        }
        if let Some(value) = config.get("safetySettings") {
            serde_json::from_value::<Vec<gemini_rust::SafetySetting>>(value.clone())
                .map_err(|_| media::invalid("invalid Gemini image safetySettings"))?;
        }
    }
    media::config(defaults, request, &["generationConfig", "safetySettings"])
}

/// Validates recognized native dimensions, including model-specific aspect ratio restrictions.
fn image_config(
    model: &crate::catalog::NativeImageMapping,
    image: &Value,
) -> Result<(), RathError> {
    let fields = media::config(Some(image), None, &["aspectRatio", "imageSize"])?;
    if let Some(size) = fields.get("imageSize") {
        validate_size(model, size.as_str())?;
    }
    if let Some(ratio) = fields.get("aspectRatio") {
        let ratio = ratio
            .as_str()
            .ok_or_else(|| media::invalid("Gemini aspectRatio must be a string"))?;
        if !model.canvas.accepts_ratio_label(ratio) {
            return Err(media::invalid(
                "unsupported Gemini image aspectRatio for this model",
            ));
        }
    }
    Ok(())
}

/// Checks portable requirements against Gemini's generateContent transport without reading assets.
pub(super) fn validate_portable(
    model: &crate::catalog::NativeImageMapping,
    options: &ImageOptions,
    request: &ImageRequest,
    count: usize,
) -> Result<(), RathError> {
    let settings = request.settings();
    let unsupported = |message| RathError::unsupported(Provider::Gemini, message);
    if request.masked_edit().is_some() {
        return Err(unsupported("masked editing through generateContent"));
    }
    if settings.count().is_some_and(|n| n > 1) {
        return Err(unsupported("multiple requested image outputs"));
    }
    if settings.format().is_some() {
        return Err(unsupported(
            "selecting the output image format through generateContent",
        ));
    }
    if let Some(resolution) = settings.resolution() {
        if [options.provider_config.as_ref(), request.provider_config()]
            .into_iter()
            .flatten()
            .any(|v| {
                v.pointer("/generationConfig/imageConfig/imageSize")
                    .is_some()
            })
        {
            return Err(media::invalid(
                "resolution tier conflicts with native imageSize",
            ));
        }
        model.canvas.resolution_label(resolution)?;
    }
    if let Some(canvas) = settings.canvas() {
        if !matches!(canvas, Canvas::AspectRatio { .. }) {
            return Err(unsupported("requested image canvas"));
        }
        model.canvas.ratio_value(canvas)?;
        if [options.provider_config.as_ref(), request.provider_config()]
            .into_iter()
            .flatten()
            .any(|v| {
                v.pointer("/generationConfig/imageConfig/aspectRatio")
                    .is_some()
            })
        {
            return Err(media::invalid("canvas conflicts with native aspectRatio"));
        }
    }
    model.limits.check(request, count)?;
    for reference in request.references() {
        match reference {
            ImageData::Base64 { mime_type, .. }
                if matches!(
                    mime_type.as_str(),
                    "image/jpeg" | "image/png" | "image/webp"
                ) => {}
            _ => {
                return Err(unsupported(
                    "image references other than inline PNG, JPEG or WebP on this adapter",
                ));
            }
        }
    }
    Ok(())
}

/// Size is a Gemini resolution label, never guessed from arbitrary pixel dimensions.
fn validate_size(
    model: &crate::catalog::NativeImageMapping,
    size: Option<&str>,
) -> Result<(), RathError> {
    if size.is_some_and(|size| model.canvas.accepts_resolution_label(size)) {
        Ok(())
    } else {
        Err(media::invalid(
            "unsupported Gemini imageSize for this model",
        ))
    }
}

/// Encodes the prompt, ordered inline images and requested geometry for generateContent.
pub(super) fn payload(
    url: &ModelUrl,
    options: &ImageOptions,
    request: &ImageRequest,
) -> Result<Value, RathError> {
    if request.prompt().trim().is_empty() {
        return Err(media::invalid("Gemini image prompt must not be blank"));
    }
    let mapping = model(url)?;
    let mut payload = Value::Object(config(
        mapping,
        options.provider_config.as_ref(),
        request.provider_config(),
    )?);
    let mut generation = payload
        .get("generationConfig")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(size) = request.size() {
        validate_size(mapping, Some(size))?;
        let mut image = generation
            .get("imageConfig")
            .cloned()
            .unwrap_or_else(|| json!({}));
        image["imageSize"] = json!(size);
        generation["imageConfig"] = image;
    }
    if let Some(resolution) = request.settings().resolution() {
        generation["imageConfig"]["imageSize"] =
            json!(mapping.canvas.resolution_label(resolution)?);
    }
    generation["responseModalities"] = json!(["TEXT", "IMAGE"]);
    if let Some(canvas @ Canvas::AspectRatio { .. }) = request.settings().canvas() {
        generation["imageConfig"]["aspectRatio"] = json!(mapping.canvas.ratio_value(canvas)?);
    }
    payload["generationConfig"] = generation;
    let mut parts = vec![json!({"text":request.prompt()})];
    for reference in request.references() {
        let ImageData::Base64 { mime_type, data } = reference else {
            return Err(media::invalid("expected inline Gemini image reference"));
        };
        parts.push(json!({"inlineData":{"mimeType":mime_type,"data":data}}));
    }
    payload["contents"] = json!([{"role":"user", "parts":parts}]);
    Ok(payload)
}
