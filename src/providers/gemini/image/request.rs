//! Model-specific Gemini text-to-image size and aspect ratio validation.
use super::media;
use crate::images::{Canvas, ImageData, ImageOptions, ImageRequest};
use crate::{ModelUrl, Provider, RathError};
use serde_json::{Map, Value, json};

/// Restricts construction to documented native image models, without runtime model discovery.
pub(super) fn model(model: &str) -> Result<(), RathError> {
    match model.trim_start_matches("models/") {
        "gemini-2.5-flash-image"
        | "gemini-3.1-flash-image"
        | "gemini-3.1-flash-lite-image"
        | "gemini-3-pro-image"
        | "gemini-nano-banana-2.1" => Ok(()),
        _ => Err(RathError::unsupported(
            Provider::Gemini,
            "image generation for this model",
        )),
    }
}

/// Rejects native schema extensions that cannot be represented faithfully by this adapter.
pub(super) fn config(
    model: &str,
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
fn image_config(model: &str, image: &Value) -> Result<(), RathError> {
    let fields = media::config(Some(image), None, &["aspectRatio", "imageSize"])?;
    if let Some(size) = fields.get("imageSize") {
        validate_size(model, size.as_str())?;
    }
    if let Some(ratio) = fields.get("aspectRatio") {
        let ratio = ratio
            .as_str()
            .ok_or_else(|| media::invalid("Gemini aspectRatio must be a string"))?;
        if !ratios(model).contains(&ratio) {
            return Err(media::invalid(
                "unsupported Gemini image aspectRatio for this model",
            ));
        }
    }
    Ok(())
}

/// Returns the exact aspect-ratio labels accepted by the bound generateContent model.
fn ratios(model: &str) -> &'static [&'static str] {
    const RATIOS: &[&str] = &[
        "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9", "1:4", "4:1",
        "1:8", "8:1",
    ];
    if matches!(
        model.trim_start_matches("models/"),
        "gemini-3.1-flash-image" | "gemini-nano-banana-2.1"
    ) {
        RATIOS
    } else {
        &RATIOS[..10]
    }
}

/// Checks portable requirements against Gemini's generateContent transport without reading assets.
pub(super) fn validate_portable(
    model: &str,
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
        resolution.label(size_labels(model))?;
    }
    if let Some(canvas) = settings.canvas() {
        if canvas.ratio_label(ratios(model)).is_none() {
            return Err(unsupported("requested image canvas"));
        }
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
    let max_refs = match model.trim_start_matches("models/") {
        "gemini-2.5-flash-image" => 3,
        "gemini-3.1-flash-image" | "gemini-3-pro-image" | "gemini-nano-banana-2.1" => 14,
        _ => 0,
    };
    if count > max_refs {
        return Err(unsupported(
            "requested image reference count for this model",
        ));
    }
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
fn validate_size(model: &str, size: Option<&str>) -> Result<(), RathError> {
    if size.is_some_and(|size| size_labels(model).contains(&size)) {
        Ok(())
    } else {
        Err(media::invalid(
            "unsupported Gemini imageSize for this model",
        ))
    }
}

fn size_labels(model: &str) -> &'static [&'static str] {
    match model.trim_start_matches("models/") {
        "gemini-3.1-flash-lite-image" => &["1K"],
        "gemini-3.1-flash-image" => &["512", "1K", "2K", "4K"],
        "gemini-3-pro-image" | "gemini-nano-banana-2.1" => &["1K", "2K", "4K"],
        _ => &[],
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
    let mut payload = Value::Object(config(
        url.contract_model(),
        options.provider_config.as_ref(),
        request.provider_config(),
    )?);
    let mut generation = payload
        .get("generationConfig")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(size) = request.size() {
        validate_size(url.contract_model(), Some(size))?;
        let mut image = generation
            .get("imageConfig")
            .cloned()
            .unwrap_or_else(|| json!({}));
        image["imageSize"] = json!(size);
        generation["imageConfig"] = image;
    }
    if let Some(resolution) = request.settings().resolution() {
        generation["imageConfig"]["imageSize"] =
            json!(resolution.label(size_labels(url.contract_model()))?);
    }
    generation["responseModalities"] = json!(["TEXT", "IMAGE"]);
    if let Some(canvas @ Canvas::AspectRatio { .. }) = request.settings().canvas() {
        generation["imageConfig"]["aspectRatio"] = json!(
            canvas
                .ratio_label(ratios(url.contract_model()))
                .ok_or_else(|| media::invalid("unsupported Gemini image aspect ratio"))?
        );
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
