//! Input mapping for provider routes whose image and video contracts Rath validates.
use super::{IMAGE, SUBMIT};
use crate::images::{Canvas, ImageData, ImagePlan};
use crate::registry::InputFields;
use crate::video::{VideoInput, VideoRequest};
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use serde_json::{Map, Value, json};

const FLUX: &str = "black-forest-labs/flux-schnell";
const FLUX_VERSION: &str = "53d5d1586a229bd033e060941789bfb0c177cefd5ef638f34b3099658343a897";
const HAILUO: &str = "minimax/video-01";
const HAILUO_VERSION: &str = "c8bcc4751328608bb75043b3af7bed4eabcf1a6c0a478d50a4cf57fa04bd5101";

pub(super) fn replicate_model(model: &str) -> (&str, Option<&str>) {
    model
        .split_once(':')
        .map_or((model, None), |(name, version)| (name, Some(version)))
}

/// Enforces exact built-in endpoint and version support before resolving credentials.
pub(super) fn supported(url: &ModelUrl, operation: &'static str) -> Result<(), RathError> {
    require_exact_binding(url)?;
    let supported = matches!(
        (&url.provider, operation, url.model.as_str()),
        (Provider::WaveSpeed, IMAGE, "wavespeed-ai/z-image/turbo")
            | (
                Provider::WaveSpeed,
                SUBMIT,
                "wavespeed-ai/wan-2.2/image-to-video"
            )
            | (Provider::Krea, IMAGE, "image/krea/krea-3")
            | (Provider::Krea, SUBMIT, "video/minimax/hailuo-02")
    ) || url.provider == Provider::Replicate
        && matches!(
            (operation, replicate_model(&url.model)),
            (IMAGE, (FLUX, None | Some(FLUX_VERSION)))
                | (SUBMIT, (HAILUO, None | Some(HAILUO_VERSION)))
        );
    if !supported {
        return Err(unsupported(
            "no portable contract for this media model and capability",
        ));
    }
    Ok(())
}

pub(super) fn require_exact_binding(url: &ModelUrl) -> Result<(), RathError> {
    if url
        .compatibility_model
        .as_ref()
        .is_some_and(|m| m != &url.model)
    {
        return Err(unsupported(
            "this queued media provider requires an exact model binding. Remove with_compatible_model and use a supported route, register a translator where supported, or use a custom factory",
        ));
    }
    Ok(())
}

pub(super) fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

fn unsupported(message: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, message)
}

/// Provider-native defaults can set model inputs. Transport and typed input roles are reserved.
pub(super) fn config(value: Option<&Value>) -> Result<(), RathError> {
    let Some(value) = value else { return Ok(()) };
    let fields = value
        .as_object()
        .ok_or_else(|| invalid("provider_config must be a JSON object"))?;
    check_keys(fields)
}

/// Reserves the typed roles and transport envelope on built-in queue contracts.
fn check_keys(fields: &Map<String, Value>) -> Result<(), RathError> {
    if fields.keys().any(|key| {
        matches!(
            key.to_ascii_lowercase().as_str(),
            "prompt"
                | "image"
                | "images"
                | "image_url"
                | "image_urls"
                | "last_image"
                | "start_image"
                | "end_image"
                | "first_frame_image"
                | "subject_reference"
                | "model"
                | "input"
                | "version"
                | "webhook"
                | "webhook_url"
                | "standard_webhook"
                | "webhook_events_filter"
                | "generate_audio"
                | "enable_base64_output"
                | "enable_sync_mode"
                | "headers"
                | "api_key"
                | "api_key_env"
                | "authorization"
                | "base_url"
                | "endpoint"
                | "url"
        )
    }) {
        return Err(invalid(
            "provider_config contains a field owned by the typed request or transport",
        ));
    }
    Ok(())
}

fn fields(inputs: &mut InputFields, prompt: &str) -> Result<Map<String, Value>, RathError> {
    if prompt.trim().is_empty() {
        return Err(invalid("media prompt must not be empty"));
    }
    check_keys(inputs.native())?;
    let mut fields = inputs.take_inputs();
    fields.insert("prompt".into(), json!(prompt));
    Ok(fields)
}

fn portable(fields: &mut Map<String, Value>, key: &str, value: Value) -> Result<(), RathError> {
    if fields.contains_key(key) {
        return Err(RathError::new(
            ErrorKind::Validation,
            format!("portable setting conflicts with native {key}"),
        ));
    }
    fields.insert(key.into(), value);
    Ok(())
}

/// Rejects unsupported image roles before mapping provider-specific geometry.
fn image_fields(
    plan: &ImagePlan<'_>,
    inputs: &mut InputFields,
    max_count: u32,
) -> Result<Map<String, Value>, RathError> {
    let (request, reference_count) = plan.parts();
    if request.masked_edit().is_some() || reference_count != 0 {
        return Err(unsupported("this image route supports text-to-image only"));
    }
    let fields = fields(inputs, request.prompt())?;
    if request
        .settings()
        .count()
        .is_some_and(|n| !(1..=max_count).contains(&n))
    {
        return Err(unsupported(
            "requested image count is unsupported on this route",
        ));
    }
    Ok(fields)
}

/// Maps WaveSpeed pixel dimensions, legacy size and format to the Z-Image schema.
pub(super) fn wavespeed_image(
    _: &str,
    plan: &ImagePlan<'_>,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let mut fields = image_fields(plan, inputs, 1)?;
    let request = plan.complete()?;
    let settings = request.settings();

    if settings.resolution().is_some() {
        return Err(unsupported("WaveSpeed Z-Image Turbo uses exact dimensions"));
    }

    if let Some(canvas) = settings.canvas() {
        match canvas {
            Canvas::Exact { width, height }
                if (256..=1536).contains(&width) && (256..=1536).contains(&height) =>
            {
                portable(&mut fields, "size", json!(format!("{width}*{height}")))?;
            }
            _ => {
                return Err(unsupported(
                    "WaveSpeed Z-Image Turbo requires an exact canvas of 256–1536 pixels per axis",
                ));
            }
        }
    }
    if let Some(size) = request.size() {
        portable(&mut fields, "size", json!(size))?;
    }
    if let Some(format) = settings.format() {
        portable(&mut fields, "output_format", json!(format))?;
    }

    inputs.extend(fields)
}

/// Maps FLUX geometry, output count and Replicate's JPEG spelling.
pub(super) fn replicate_image(
    _: &str,
    plan: &ImagePlan<'_>,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let mut fields = image_fields(plan, inputs, 4)?;
    let request = plan.complete()?;
    let settings = request.settings();

    if settings.resolution().is_some() {
        return Err(unsupported(
            "Replicate FLUX Schnell does not support resolution tiers",
        ));
    }

    if request.size().is_some() {
        return Err(unsupported(
            "Replicate FLUX uses aspect_ratio for image geometry",
        ));
    }
    if let Some(canvas) = settings.canvas() {
        let label = ratio(
            canvas,
            &[
                "1:1", "16:9", "21:9", "3:2", "2:3", "4:5", "5:4", "3:4", "4:3", "9:16", "9:21",
            ],
        )?;
        portable(&mut fields, "aspect_ratio", json!(label))?;
    }
    if let Some(count) = settings.count() {
        portable(&mut fields, "num_outputs", json!(count))?;
    }
    if let Some(format) = settings.format() {
        use crate::images::ImageFormat;
        let label = match format {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpg",
            ImageFormat::WebP => "webp",
        };
        portable(&mut fields, "output_format", json!(label))?;
    }

    inputs.extend(fields)
}

/// Maps Krea's aspect ratio and requires a complete native dimension or resolution selection.
pub(super) fn krea_image(
    _: &str,
    plan: &ImagePlan<'_>,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let mut fields = image_fields(plan, inputs, 1)?;
    let request = plan.complete()?;
    let settings = request.settings();
    if fields.contains_key("regions") || fields.get("regional_edit") == Some(&Value::Bool(true)) {
        return Err(unsupported("this Krea route supports text-to-image only"));
    }
    if request.size().is_some() || settings.format().is_some() {
        return Err(unsupported(
            "this Krea route does not select image size presets or encoding through Rath",
        ));
    }
    if let Some(canvas) = settings.canvas() {
        if fields.contains_key("width") || fields.contains_key("height") {
            return Err(invalid(
                "Krea aspect ratio conflicts with native width or height",
            ));
        }
        let label = ratio(
            canvas,
            &[
                "1:1", "4:5", "3:4", "2:3", "9:16", "5:4", "4:3", "3:2", "16:9", "21:9",
            ],
        )?;
        portable(&mut fields, "aspect_ratio", json!(label))?;
    }
    if let Some(resolution) = settings.resolution() {
        portable(
            &mut fields,
            "resolution",
            json!(resolution.label(&["1K", "2K", "4K"])?),
        )?;
    }
    if fields.contains_key("width") != fields.contains_key("height")
        || fields.contains_key("width") && fields.contains_key("resolution")
    {
        return Err(invalid(
            "supply either Krea resolution or a native width and height pair",
        ));
    }
    if !fields.contains_key("width") {
        fields.entry("resolution").or_insert(json!("1K"));
    }
    inputs.extend(fields)
}

/// Converts only supported aspect-ratio inputs without approximating exact dimensions.
fn ratio(canvas: Canvas, supported: &[&'static str]) -> Result<&'static str, RathError> {
    match canvas {
        Canvas::Exact { .. } => Err(unsupported(
            "this model cannot guarantee exact output dimensions",
        )),
        _ => canvas
            .ratio_label(supported)
            .ok_or_else(|| unsupported("unsupported aspect ratio")),
    }
}

/// Validates and encodes a pair of frames only for routes that support both roles.
fn video_fields(
    request: &VideoRequest,
    inputs: &mut InputFields,
    keys: (&str, Option<&str>),
    controls: impl FnOnce(
        &mut Map<String, Value>,
        &ImageData,
        Option<&ImageData>,
    ) -> Result<(), RathError>,
) -> Result<(), RathError> {
    request.standalone_references()?;
    let VideoInput::ImageToVideo {
        start_image,
        end_image,
    } = request.input()
    else {
        return Err(unsupported(
            "this video route requires image-to-video input",
        ));
    };
    let mut fields = fields(inputs, request.prompt())?;
    let settings = request.settings();
    if settings.generate_audio() == Some(true) {
        return Err(unsupported("this video route cannot generate audio"));
    }

    controls(&mut fields, start_image, end_image.as_ref())?;
    for frame in std::iter::once(start_image).chain(end_image.as_ref()) {
        frame.validate_reference()?;
    }
    if !inputs.validation_only() {
        crate::video::translator::write_frames(
            &mut fields,
            (Some(keys.0), keys.1),
            start_image,
            end_image.as_ref(),
            |image| Ok(image.reference_uri()),
        )?;
    }
    inputs.extend(fields)
}

/// Applies WaveSpeed video limits before serializing frame URIs.
pub(super) fn wavespeed_video(
    _: &str,
    request: &VideoRequest,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let settings = request.settings();
    video_fields(
        request,
        inputs,
        ("image", Some("last_image")),
        |fields, start_image, end_image| {
            if let Some(duration) = settings.duration_seconds() {
                if !matches!(duration, 5 | 8) {
                    return Err(unsupported("WaveSpeed Wan supports 5 or 8 second duration"));
                }
                portable(fields, "duration", json!(duration))?;
            }
            if settings.canvas().is_some() {
                return Err(unsupported(
                    "WaveSpeed Wan derives geometry from the frame; use a resolution tier",
                ));
            }
            if let Some(resolution) = settings.resolution() {
                portable(
                    fields,
                    "resolution",
                    json!(resolution.label(&["480p", "720p"])?),
                )?;
            }
            if !matches!(start_image, ImageData::Url { .. })
                || end_image.is_some_and(|data| !matches!(data, ImageData::Url { .. }))
            {
                return Err(unsupported("WaveSpeed Wan requires hosted frame URLs"));
            }
            Ok(())
        },
    )
}

/// Applies Krea video limits before serializing frame URIs.
pub(super) fn krea_video(
    _: &str,
    request: &VideoRequest,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let settings = request.settings();
    video_fields(
        request,
        inputs,
        ("start_image", Some("end_image")),
        |fields, start_image, end_image| {
            if settings.canvas().is_some() {
                return Err(unsupported(
                    "Krea Hailuo derives aspect ratio from the frame; use a resolution tier",
                ));
            }
            if let Some(resolution) = settings.resolution() {
                portable(
                    fields,
                    "resolution",
                    json!(resolution.label(&["768p", "1080p"])?),
                )?;
            }
            if let Some(duration) = settings.duration_seconds() {
                if !matches!(duration, 6 | 10) {
                    return Err(unsupported("Krea Hailuo supports 6 or 10 second duration"));
                }
                portable(fields, "duration", json!(duration))?;
            }
            if fields.get("resolution").and_then(Value::as_str) == Some("1080p")
                && fields.get("duration").and_then(Value::as_u64) == Some(10)
            {
                return Err(unsupported(
                    "Krea Hailuo supports only six seconds at 1080p",
                ));
            }
            if std::iter::once(start_image)
                .chain(end_image)
                .any(|frame| frame_uri_len(frame) > 1024)
            {
                return Err(invalid(
                    "Krea frame URIs can contain at most 1024 bytes; use a hosted image URL",
                ));
            }
            Ok(())
        },
    )
}

/// Applies Replicate video limits before serializing frame URIs.
pub(super) fn replicate_video(
    _: &str,
    request: &VideoRequest,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let settings = request.settings();
    video_fields(
        request,
        inputs,
        ("first_frame_image", None),
        |fields, _, end_image| {
            if end_image.is_some()
                || settings.canvas().is_some()
                || settings.resolution().is_some()
                || settings
                    .duration_seconds()
                    .is_some_and(|duration| duration != 6)
            {
                return Err(unsupported(
                    "Replicate Hailuo takes one opening frame and generates a six-second video at its aspect ratio",
                ));
            }
            if fields.contains_key("duration") {
                return Err(invalid("Replicate Hailuo duration is fixed at six seconds"));
            }
            Ok(())
        },
    )
}

fn frame_uri_len(frame: &ImageData) -> usize {
    match frame {
        ImageData::Url { url } => url.len(),
        ImageData::Base64 { mime_type, data } => {
            "data:;base64,".len() + mime_type.len() + data.len()
        }
    }
}
