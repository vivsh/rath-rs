//! Portable Image mappings for the built-in fal routes.
use crate::images::{Canvas, ImageFormat, ImageRequest, ResolutionTier};
use crate::{ErrorKind, Provider, RathError};
use crate::{images::ImagePlan, registry::InputFields};
use serde_json::{Map, Value, json};

const FLUX3: &str = "blackforestlabs/flux-3/klein";
const FLUX2: &str = "fal-ai/flux-2/klein/9b";
const SEEDREAM: &str = "bytedance/seedream/v5/pro";
const GPT: &str = "openai/gpt-image-2";
const BANANA2: &str = "fal-ai/nano-banana-2";
const BANANA_PRO: &str = "fal-ai/nano-banana-pro";

fn unsupported(detail: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, detail)
        .with_context(Provider::Fal, "image generation")
}

/// Returns the schema family, maximum references and maximum output count for an exact endpoint.
fn contract(model: &str) -> Result<(&str, usize, u32), RathError> {
    let (family, edit) = match model.rsplit_once('/') {
        Some((family, "edit"))
            if matches!(family, GPT | FLUX2 | BANANA2 | BANANA_PRO | SEEDREAM) =>
        {
            (family, true)
        }
        Some((FLUX3, "edit-image")) => (FLUX3, true),
        Some((family, "text-to-image")) if matches!(family, FLUX3 | SEEDREAM) => (family, false),
        _ if matches!(model, GPT | FLUX2 | BANANA2 | BANANA_PRO) => (model, false),
        _ => return Err(unsupported("no portable image contract for this model")),
    };
    let (max_refs, max_count) = match family {
        GPT => (16, 10),
        SEEDREAM => (10, 6),
        FLUX3 => (10, 4),
        FLUX2 => (4, 4),
        _ => (14, 4),
    };
    Ok((family, if edit { max_refs } else { 0 }, max_count))
}

/// Maps only geometry the chosen route can express without rounding an exact canvas.
fn geometry(family: &str, canvas: Canvas) -> Result<(&'static str, Value), RathError> {
    if let Canvas::Exact { width, height } = canvas {
        let (long, short) = (u64::from(width.max(height)), u64::from(width.min(height)));
        let pixels = long * short;
        let supported = match family {
            FLUX3 => short >= 256 && long <= 4096,
            SEEDREAM => (921_600..=4_624_220).contains(&pixels) && long <= 16 * short,
            GPT => {
                width.is_multiple_of(16)
                    && height.is_multiple_of(16)
                    && long <= 3840
                    && long <= 3 * short
                    && (655_360..=8_294_400).contains(&pixels)
            }
            FLUX2 => {
                width.is_multiple_of(16)
                    && height.is_multiple_of(16)
                    && long <= 14_142
                    && pixels <= 4_194_304
            }
            _ => false,
        };
        if !supported {
            return Err(unsupported(
                "requested exact canvas is unsupported on this image route",
            ));
        }
        return Ok(("image_size", json!({"width":width,"height":height})));
    }
    if matches!(family, BANANA2 | BANANA_PRO) {
        let ratio = canvas
            .ratio_label(&[
                "21:9", "16:9", "3:2", "4:3", "5:4", "1:1", "4:5", "3:4", "2:3", "9:16", "4:1",
                "1:4", "8:1", "1:8",
            ])
            .ok_or_else(|| unsupported("unsupported image aspect ratio"))?;
        return Ok(("aspect_ratio", json!(ratio)));
    }
    let preset = match canvas.ratio_label(&["1:1", "4:3", "3:4", "16:9", "9:16"]) {
        Some("1:1") => "square_hd",
        Some("4:3") => "landscape_4_3",
        Some("3:4") => "portrait_4_3",
        Some("16:9") => "landscape_16_9",
        Some("9:16") => "portrait_16_9",
        _ => return Err(unsupported("unsupported image_size aspect-ratio preset")),
    };
    Ok(("image_size", json!(preset)))
}

fn resolution_label(family: &str, resolution: &ResolutionTier) -> Result<&'static str, RathError> {
    let labels: &[&str] = match family {
        BANANA2 => &["0.5K", "1K", "2K", "4K"],
        BANANA_PRO => &["1K", "2K", "4K"],
        _ => return Err(unsupported("resolution tier on this image route")),
    };
    resolution.label(labels)
}

/// Checks prospective references without fabricating or encoding missing media.
pub(super) fn translate(
    model: &str,
    plan: &ImagePlan<'_>,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let (request, count) = plan.parts();
    validate(model, request, count, fields.native())?;
    if fields.validation_only() || matches!(plan, ImagePlan::Pending { .. }) {
        return Ok(());
    }
    if !request.prompt().is_empty() {
        fields.take_native("prompt");
        fields.insert("prompt", Value::String(request.prompt().to_owned()))?;
    }
    if let Some(size) = request.size() {
        fields.take_native("image_size");
        fields.insert("image_size", Value::String(size.to_owned()))?;
    }
    let mut payload = Map::new();
    apply(model, request, &mut payload)?;
    fields.extend(payload)
}

/// Checks the verified provider contract and rejects collisions at either native configuration level.
fn validate(
    model: &str,
    request: &ImageRequest,
    refs: usize,
    inputs: &Map<String, Value>,
) -> Result<(), RathError> {
    let settings = request.settings();
    let masked = request.masked_edit().is_some();
    if refs == 0 && settings.is_empty() && !masked {
        return Ok(());
    }
    let (family, max_refs, max_count) = contract(model)?;
    if request.prompt().trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "portable image requests require a prompt",
        ));
    }
    let native = |key: &str| inputs.contains_key(key);
    for (specified, key) in [
        (refs > 0 || masked, "image_urls"),
        (masked, "mask_url"),
        (settings.count().is_some(), "num_images"),
        (settings.format().is_some(), "output_format"),
        (settings.resolution().is_some(), "resolution"),
        (settings.resolution().is_some(), "image_size"),
    ] {
        if specified && native(key) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("portable image input conflicts with native {key}"),
            ));
        }
    }
    if masked && (family != GPT || max_refs == 0 || refs != 0) {
        return Err(unsupported(
            "masked editing requires the GPT Image 2 edit route and a single edit source",
        ));
    }
    if refs > max_refs {
        return Err(unsupported(&format!(
            "this image route accepts at most {max_refs} reference images"
        )));
    }
    if max_refs > 0 && refs == 0 && !masked && !native("image_urls") {
        return Err(RathError::new(
            ErrorKind::Validation,
            "this edit route requires reference images",
        ));
    }
    if settings.count().is_some_and(|count| count > max_count) {
        return Err(unsupported(&format!(
            "this image route accepts at most {max_count} outputs"
        )));
    }
    if family == SEEDREAM && settings.format() == Some(ImageFormat::WebP) {
        return Err(unsupported("Seedream 5 Pro accepts PNG and JPEG output"));
    }
    if let Some(canvas) = settings.canvas() {
        let (key, _) = geometry(family, canvas)?;
        if native(key) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("canvas conflicts with native {key}"),
            ));
        }
    }
    if let Some(resolution) = settings.resolution() {
        resolution_label(family, resolution)?;
    }
    Ok(())
}

/// Writes the portable fields into the native payload in the caller's reference order.
fn apply(
    model: &str,
    request: &ImageRequest,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    if let Some(canvas) = request.settings().canvas() {
        let (family, _, _) = contract(model)?;
        let (key, value) = geometry(family, canvas)?;
        payload.insert(key.into(), value);
    }
    if let Some(resolution) = request.settings().resolution() {
        let (family, _, _) = contract(model)?;
        payload.insert(
            "resolution".into(),
            json!(resolution_label(family, resolution)?),
        );
    }
    if let Some(count) = request.settings().count() {
        payload.insert("num_images".into(), json!(count));
    }
    if let Some(format) = request.settings().format() {
        payload.insert("output_format".into(), json!(format));
    }
    if let Some((source, mask)) = request.masked_edit() {
        payload.insert("image_urls".into(), json!([source.reference_uri()]));
        payload.insert("mask_url".into(), json!(mask.reference_uri()));
    } else if !request.references().is_empty() {
        payload.insert(
            "image_urls".into(),
            crate::images::translator::reference_list(request.references()),
        );
    }
    Ok(())
}
