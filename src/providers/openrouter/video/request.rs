//! OpenRouter's normalized typed video requests and native escape hatch.

use crate::images::ImageData;
use crate::video::{VideoData, VideoInput, VideoReference, VideoRequest};
use crate::{ErrorKind, Provider, RathError};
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
    contract: Option<&crate::catalog::NativeVideoMapping>,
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
    typed_inputs(request, &mut inputs, fields.validation_only())?;
    fields.extend(inputs)
}

impl crate::video::VideoTranslator {
    /// Uses OpenRouter's nested frames and visual references, with optional duration, audio,
    /// aspect ratio or exact size. Register only for models that accept the supplied controls.
    /// The application's pattern determines which models share this contract.
    pub fn openrouter() -> impl crate::registry::Translator<VideoRequest> {
        normalized(true)
    }

    /// Maps the same typed media roles for endpoints whose operation is implicit in the model.
    /// Register only for routes documented to infer the intended operation, such as a dedicated
    /// video editor that rejects an explicit task field.
    pub fn openrouter_implicit_task() -> impl crate::registry::Translator<VideoRequest> {
        normalized(false)
    }
}

fn normalized(explicit_task: bool) -> impl crate::registry::Translator<VideoRequest> {
    let geometry = crate::registry::CanvasMapping::default()
        .with_aspect_ratio("aspect_ratio")
        .with_exact_size("size", crate::registry::SizeEncoding::XSeparated)
        .with_resolution_tiers(
            "resolution",
            ["360p", "480p", "720p", "768p", "1080p", "2K", "4K"],
        );
    move |_: &str, request: &VideoRequest, output: &mut crate::registry::InputFields| {
        request.validate_settings()?;
        let mut fields = Map::new();
        if [
            "frame_images",
            "input_references",
            "task",
            "previous_job_id",
        ]
        .iter()
        .any(|key| output.get_native(key).is_some())
        {
            return Err(invalid(
                "native media or task fields require Native video input",
            ));
        }
        typed_inputs(request, &mut fields, output.validation_only())?;
        if !explicit_task {
            fields.remove("task");
        }
        let settings = request.settings();
        if let Some(seconds) = settings.duration_seconds() {
            fields.insert("duration".into(), json!(seconds));
        }
        if let Some(audio) = settings.generate_audio() {
            fields.insert("generate_audio".into(), json!(audio));
        }
        if let Some(canvas) = settings.canvas() {
            geometry.write(output, canvas)?;
        }
        if let Some(resolution) = settings.resolution() {
            geometry.write_resolution(output, resolution)?;
        }
        output.extend(fields)
    }
}

/// Shares OpenRouter's role encoding between the verified contracts and application mappings.
fn typed_inputs(
    request: &VideoRequest,
    fields: &mut Map<String, Value>,
    validate: bool,
) -> Result<(), RathError> {
    let prompt = request.prompt();
    if !prompt.trim().is_empty() {
        fields.insert("prompt".into(), json!(prompt));
    } else if !matches!(
        request.input(),
        VideoInput::ImageToVideo { .. }
            | VideoInput::SpeechToVideo { .. }
            | VideoInput::VideoToVideo { audio: Some(_), .. }
    ) {
        return Err(invalid("typed video requires a nonblank prompt"));
    }

    let mut assets = Vec::new();
    let task = match request.input() {
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } => Some("generate"),
        VideoInput::ImageToVideo {
            start_image,
            end_image,
        } => {
            request.standalone_references()?;
            let mut frames = vec![frame(start_image, "first_frame", validate)?];
            if let Some(end) = end_image {
                frames.push(frame(end, "last_frame", validate)?);
            }
            fields.insert("frame_images".into(), Value::Array(frames));
            return Ok(());
        }
        VideoInput::SpeechToVideo { image, audio } => {
            if let Some(image) = image {
                assets.push(json!({"type":"image_url","image_url":{"url":image_location(image, validate)?}}));
            }
            assets.push(audio_reference(audio)?);
            None
        }
        VideoInput::VideoToVideo { video, audio } => {
            assets.push(video_reference(video)?);
            if let Some(audio) = audio {
                assets.push(audio_reference(audio)?);
            }
            Some("edit")
        }
        VideoInput::ExtendVideo { video } => {
            assets.push(video_reference(video)?);
            Some("extend")
        }
        _ => {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "typed video operation",
            ));
        }
    };
    for asset in request.references() {
        assets.push(reference(asset, validate)?);
    }
    if !assets.is_empty() {
        fields.insert("input_references".into(), Value::Array(assets));
        if let Some(task) = task {
            fields.insert("task".into(), json!(task));
        }
    }
    Ok(())
}

impl crate::video::VideoTranslator {
    /// Maps a promptless OpenRouter upscale operation. Register only for a verified upscale route.
    pub fn openrouter_upscale() -> impl crate::registry::Translator<VideoRequest> {
        |_: &str, request: &VideoRequest, fields: &mut crate::registry::InputFields| {
            request.validate_settings()?;
            let VideoInput::VideoToVideo { video, audio: None } = request.input() else {
                return Err(RathError::unsupported(
                    Provider::OpenRouter,
                    "upscale requires one source video",
                ));
            };
            if !request.prompt().trim().is_empty()
                || !request.references().is_empty()
                || !request.settings().is_empty()
                || [
                    "prompt",
                    "task",
                    "frame_images",
                    "previous_job_id",
                    "duration",
                    "generate_audio",
                    "size",
                    "aspect_ratio",
                    "resolution",
                ]
                .iter()
                .any(|key| fields.get_native(key).is_some())
            {
                return Err(RathError::unsupported(
                    Provider::OpenRouter,
                    "upscale accepts no prompt, generation controls or guidance",
                ));
            }
            fields.insert("input_references", json!([video_reference(video)?]))
        }
    }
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
fn frame(image: &ImageData, role: &str, validate: bool) -> Result<Value, RathError> {
    Ok(
        json!({"type":"image_url","image_url":{"url":image_location(image, validate)?},"frame_type":role}),
    )
}

/// Keeps references in caller order and distinguishes each media type.
fn reference(asset: &VideoReference, validate: bool) -> Result<Value, RathError> {
    match asset {
        VideoReference::Image(image) => {
            Ok(json!({"type":"image_url","image_url":{"url":image_location(image, validate)?}}))
        }
        VideoReference::Video(video) => video_reference(video),
        VideoReference::Audio(audio) => audio_reference(audio),
    }
}

fn video_reference(video: &VideoData) -> Result<Value, RathError> {
    let VideoData::Url { url } = video else {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "inline video reference",
        ));
    };
    crate::jobs::webhook_url(url)
        .map_err(|_| invalid("video guidance requires an absolute HTTPS URL"))?;
    Ok(json!({"type":"video_url","video_url":{"url":url}}))
}

fn audio_reference(audio: &crate::audio::generation::AudioData) -> Result<Value, RathError> {
    let crate::audio::generation::AudioData::Url { url } = audio else {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "inline audio reference",
        ));
    };
    crate::jobs::webhook_url(url)
        .map_err(|_| invalid("audio guidance requires an absolute HTTPS URL"))?;
    Ok(json!({"type":"audio_url","audio_url":{"url":url}}))
}

/// Encodes a validated frame or image reference without fetching it.
fn image_location(image: &ImageData, validate: bool) -> Result<String, RathError> {
    image.validate_reference()?;
    if let ImageData::Url { url } = image {
        crate::jobs::webhook_url(url).map_err(|_| invalid("video frame URL must be absolute HTTPS without credentials, whitespace or a fragment"))?;
    }
    Ok(if validate {
        String::new()
    } else {
        image.reference_uri()
    })
}
