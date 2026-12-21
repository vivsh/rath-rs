//! Shared JSON request and buffered audio decoding for OpenAI-compatible speech endpoints.

use crate::audio::tts::{TtsRequest, TtsResponse};
use crate::audio::voice::{VoiceData, invalid, valid_audio_mime, validate_config};
use crate::core::error::http;
use crate::llm::native_defaults;
use crate::{ErrorKind, Provider, RathError, Submission};
use serde_json::{Value, json};

pub(super) const OPERATION: &str = "speech synthesis";

/// Applies the typed text, voice and format above native request settings.
pub(super) fn payload(
    provider: Provider,
    model: &str,
    mapping: Option<&crate::catalog::NativeSpeechMapping>,
    scope: &str,
    defaults: Option<&Value>,
    request: &TtsRequest,
) -> Result<Value, RathError> {
    validate_config(defaults)?;
    validate_config(request.provider_config.as_ref())?;
    if let Some(voice) = &request.voice {
        voice.validate(scope)?;
    }
    let mut payload = native_defaults(
        native_defaults(json!({"model":model}), request.provider_config.as_ref()),
        defaults,
    );
    apply_inputs(provider, mapping, request, &mut payload)?;
    Ok(payload)
}

/// Applies the same typed speech fields after the provider has checked the target voice scope.
fn apply_inputs(
    provider: Provider,
    mapping: Option<&crate::catalog::NativeSpeechMapping>,
    request: &TtsRequest,
    payload: &mut Value,
) -> Result<(), RathError> {
    if request.text_input()?.trim().is_empty() {
        return Err(invalid("speech input must not be blank"));
    }
    if request.language().is_some()
        || (provider == Provider::OpenAi && request.instructions.is_some())
    {
        return Err(RathError::unsupported(
            provider,
            "typed TTS language/instructions",
        ));
    }
    apply_settings(&provider, mapping, request, payload)?;
    payload["input"] = json!(request.text_input()?);
    if let Some(voice) = &request.voice {
        let VoiceData::Id(id) = &voice.data else {
            return Err(RathError::unsupported(
                provider,
                "selected voice representation",
            ));
        };
        payload["voice"] = json!(id);
    }
    if let Some(format) = request.format.as_deref() {
        payload["response_format"] = json!(format);
    }
    if let Some(instructions) = &request.instructions {
        payload["instructions"] = json!(instructions);
    }
    Ok(())
}

/// Maps a buffered OpenRouter speech request. The backend supplies the target model.
pub(super) fn openrouter(
    mapping: Option<&crate::catalog::NativeSpeechMapping>,
    request: &TtsRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    let mut payload = Value::Object(fields.take_inputs());
    apply_inputs(Provider::OpenRouter, mapping, request, &mut payload)?;
    let Value::Object(inputs) = payload else {
        return Err(invalid("expected a speech input object"));
    };
    fields.extend(inputs)
}

/// Application mappings use a target-scoped voice because they do not declare a shared voice family.
pub(super) fn validate_translated_input(
    provider: Provider,
    model: &str,
    scope: Option<&str>,
    request: &TtsRequest,
) -> Result<(), RathError> {
    match request.input() {
        crate::audio::speech::SpeechInput::TextToSpeech { text } if text.trim().is_empty() => {
            return Err(invalid("speech input must not be blank"));
        }
        crate::audio::speech::SpeechInput::SpeechToSpeech { .. }
            if !matches!(provider, Provider::Fal | Provider::WaveSpeed) =>
        {
            return Err(RathError::unsupported(
                provider,
                "speech conversion on this transport",
            ));
        }
        _ => {}
    }
    if let Some(voice) = request.voice() {
        match scope {
            Some(scope) if scope.trim().is_empty() => {
                return Err(invalid("declared voice scope must not be blank"));
            }
            Some(scope) if voice.scope == scope => voice.validate(scope)?,
            _ => voice.validate(&format!("{}/{model}", provider.as_str()))?,
        }
    }
    Ok(())
}

/// The speech endpoint decoder requires buffered audio, including for translated requests.
pub(super) fn validate_buffered(payload: &Value) -> Result<(), RathError> {
    if payload
        .get("timestamp_granularities")
        .is_some_and(|v| !v.is_null())
        || payload
            .get("stream_format")
            .is_some_and(|v| !v.is_null() && v != "audio")
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "non-audio speech response",
        ));
    }
    Ok(())
}

/// Verifies portable controls against the selected OpenAI or OpenRouter model contract.
fn apply_settings(
    provider: &Provider,
    mapping: Option<&crate::catalog::NativeSpeechMapping>,
    request: &TtsRequest,
    payload: &mut Value,
) -> Result<(), RathError> {
    if request.settings().is_empty() {
        return Ok(());
    }
    let mapping = mapping.ok_or_else(|| {
        RathError::unsupported(
            provider.clone(),
            "portable settings for selected speech model",
        )
    })?;
    let body = payload
        .as_object_mut()
        .ok_or_else(|| invalid("expected a speech input object"))?;
    let model = body.remove("model");
    mapping.controls.apply(request, body)?;
    if let Some(model) = model {
        body.insert("model".into(), model);
    }
    Ok(())
}

/// Reads complete audio with the provider's MIME fallback and preserves failed wire responses.
pub(super) async fn read_audio(
    response: reqwest::Response,
    provider: Provider,
    api_key: &str,
    format: Option<&str>,
) -> Result<Submission<TtsResponse>, RathError> {
    let request_id = http::request_id(&response, &[api_key]);
    let (mime_type, bytes) =
        read_buffered_audio(response, provider.clone(), OPERATION, api_key, format).await?;
    let mut output = TtsResponse::new(mime_type, bytes).with_provider(provider);
    output.provider_request_id = request_id;
    Ok(Submission::Complete(output))
}

/// Reads a direct audio response with format-aware MIME fallback and operation-specific diagnostics.
pub(super) async fn read_buffered_audio(
    response: reqwest::Response,
    provider: Provider,
    operation: &'static str,
    api_key: &str,
    format: Option<&str>,
) -> Result<(String, Vec<u8>), RathError> {
    let openrouter = provider == Provider::OpenRouter;
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let mime_type = if openrouter || format.is_some() {
        let fallback = match format.unwrap_or("pcm") {
            "pcm" => "audio/pcm",
            "mp3" => "audio/mpeg",
            "wav" => "audio/wav",
            "opus" => "audio/opus",
            "aac" => "audio/aac",
            "flac" => "audio/flac",
            _ => "application/octet-stream",
        };
        content_type
            .filter(|value| !value.eq_ignore_ascii_case("application/octet-stream"))
            .unwrap_or(fallback)
    } else {
        content_type.unwrap_or("audio/mpeg")
    }
    .to_owned();
    let bytes = if openrouter {
        http::read_checked(response, provider.clone(), operation, &[api_key], |bytes| {
            let mime = mime_type
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if bytes.is_empty() || !valid_audio_mime(&mime) {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "OpenRouter response must contain audio",
                )
                .with_context(provider, operation));
            }
            Ok(())
        })
        .await?
    } else {
        http::read(response, provider, operation, &[api_key]).await?
    };
    Ok((mime_type, bytes))
}
