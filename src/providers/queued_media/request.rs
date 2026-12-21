//! Input mapping for provider routes whose image and video contracts Rath validates.
use super::{IMAGE, SUBMIT};
use crate::catalog::{NativeImageMapping, NativeVideoMapping};
use crate::images::{ImageData, ImagePlan};
use crate::registry::InputFields;
use crate::video::{VideoInput, VideoRequest};
use crate::{ErrorKind, ModelUrl, RathError};
use serde_json::{Map, Value, json};

pub(super) fn replicate_model(model: &str) -> (&str, Option<&str>) {
    model
        .split_once(':')
        .map_or((model, None), |(name, version)| (name, Some(version)))
}

/// Enforces exact built-in endpoint and version support before resolving credentials.
pub(super) fn supported(url: &ModelUrl, operation: &'static str) -> Result<(), RathError> {
    use crate::catalog::ProtocolPreset::*;
    let supported = matches!(
        (operation, url.protocol_preset()),
        (IMAGE, Some(WaveSpeedImage | KreaImage | ReplicateImage))
            | (SUBMIT, Some(WaveSpeedVideo | KreaVideo | ReplicateVideo))
    );
    if !supported {
        return Err(unsupported(
            "no portable contract for this media model and capability",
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

/// Applies a declared native image mapping, preserving validated transport precedence.
pub(super) fn image(
    profile: &NativeImageMapping,
    provider: &crate::Provider,
    plan: &ImagePlan<'_>,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let (request, count) = plan.parts();
    if request.masked_edit().is_some() || count != 0 {
        return Err(unsupported("this image route supports text-to-image only"));
    }
    profile.limits.check(request, count)?;
    let native = fields(inputs, request.prompt())?;
    let request = plan.complete()?;
    let settings = request.settings();
    let native_geometry = profile.default_resolution.is_some();
    if provider == &crate::Provider::Krea
        && (native.contains_key("regions")
            || native.get("regional_edit") == Some(&Value::Bool(true)))
    {
        return Err(unsupported("this Krea route supports text-to-image only"));
    }
    if native_geometry
        && settings.canvas().is_some()
        && (native.contains_key("width") || native.contains_key("height"))
    {
        return Err(invalid(
            "aspect ratio conflicts with native width or height",
        ));
    }
    let native = Value::Object(native);
    let mut mapped = InputFields::new(Some(&native), None)?;
    profile.apply(settings, &mut mapped)?;
    if let Some(size) = request.size() {
        let key = profile
            .legacy_size_field
            .as_ref()
            .ok_or_else(|| unsupported("legacy image size on this route"))?;
        mapped.insert(key, json!(size))?;
    }
    let mut fields = mapped.finish()?;
    if let Some(default) = &profile.default_resolution {
        if fields.contains_key("width") != fields.contains_key("height")
            || fields.contains_key("width") && fields.contains_key("resolution")
        {
            return Err(invalid(
                "supply either resolution or a native width and height pair",
            ));
        }
        if !fields.contains_key("width") {
            fields.entry("resolution").or_insert(json!(default));
        }
    }
    inputs.extend(fields)
}

/// Maps a native queued frame envelope from the declared roles and control settings.
pub(super) fn video(
    profile: &NativeVideoMapping,
    request: &VideoRequest,
    inputs: &mut InputFields,
) -> Result<(), RathError> {
    let VideoInput::ImageToVideo {
        start_image,
        end_image,
    } = request.input()
    else {
        return Err(unsupported(
            "this video route requires image-to-video input",
        ));
    };
    profile.roles.check(request)?;
    let native = fields(inputs, request.prompt())?;
    if profile.output.fixed_duration.is_some() && native.contains_key("duration") {
        return Err(invalid("duration is fixed on this route"));
    }
    let native = Value::Object(native);
    let mut mapped = InputFields::new(Some(&native), None)?;
    profile.output.apply(request.settings(), &mut mapped)?;
    let mut fields = mapped.finish()?;
    profile.output.check_rules(&fields)?;
    for frame in std::iter::once(start_image).chain(end_image.as_ref()) {
        frame.validate_reference()?;
        if profile.hosted_frames && !matches!(frame, ImageData::Url { .. }) {
            return Err(unsupported("this route requires hosted frame URLs"));
        }
        if profile
            .max_frame_uri_bytes
            .is_some_and(|max| frame_uri_len(frame) > max)
        {
            return Err(invalid(
                "frame URI exceeds declared length; use a hosted image URL",
            ));
        }
    }
    let keys = profile
        .frame_fields
        .as_ref()
        .ok_or_else(|| invalid("missing native video frame fields"))?;
    if !inputs.validation_only() {
        crate::video::translator::write_frames(
            &mut fields,
            (
                Some(keys.start.as_str()),
                (!keys.end.is_empty()).then_some(keys.end.as_str()),
            ),
            start_image,
            end_image.as_ref(),
            |image| Ok(image.reference_uri()),
        )?;
    }
    inputs.extend(fields)
}

fn frame_uri_len(frame: &ImageData) -> usize {
    match frame {
        ImageData::Url { url } => url.len(),
        ImageData::Base64 { mime_type, data } => {
            "data:;base64,".len() + mime_type.len() + data.len()
        }
    }
}
