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
    scope: &str,
    defaults: Option<&Value>,
    request: &TtsRequest,
) -> Result<Value, RathError> {
    validate_config(defaults)?;
    validate_config(request.provider_config.as_ref())?;
    if request.input.trim().is_empty() {
        return Err(invalid("speech input must not be blank"));
    }
    if request.language.is_some()
        || (provider == Provider::OpenAi && request.instructions.is_some())
    {
        return Err(RathError::unsupported(
            provider,
            "typed TTS language/instructions",
        ));
    }
    let mut payload = native_defaults(
        native_defaults(
            json!({"model": model, "input": request.input}),
            request.provider_config.as_ref(),
        ),
        defaults,
    );
    if let Some(voice) = &request.voice {
        voice.validate(scope)?;
        let VoiceData::Id(id) = &voice.data else {
            return Err(RathError::unsupported(
                provider,
                "selected voice representation",
            ));
        };
        payload["voice"] = json!(id);
    }
    if let Some(format) = &request.format {
        payload["response_format"] = json!(format);
    }
    if let Some(instructions) = &request.instructions {
        payload["instructions"] = json!(instructions);
    }
    if provider == Provider::OpenRouter
        && (payload
            .get("timestamp_granularities")
            .is_some_and(|v| !v.is_null())
            || payload
                .get("stream_format")
                .is_some_and(|v| !v.is_null() && v != "audio"))
    {
        return Err(RathError::unsupported(
            provider,
            "non-audio speech response",
        ));
    }
    Ok(payload)
}

/// Reads complete audio with the provider's MIME fallback and preserves failed wire responses.
pub(super) async fn read_audio(
    response: reqwest::Response,
    provider: Provider,
    api_key: &str,
    format: Option<&str>,
) -> Result<Submission<TtsResponse>, RathError> {
    let openrouter = provider == Provider::OpenRouter;
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let mime_type = if openrouter {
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
        http::read_checked(response, provider.clone(), OPERATION, &[api_key], |bytes| {
            let mime = mime_type
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if bytes.is_empty() || !valid_audio_mime(&mime) {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "OpenRouter speech response must contain audio",
                )
                .with_context(provider, OPERATION));
            }
            Ok(())
        })
        .await?
    } else {
        http::read(response, provider, OPERATION, &[api_key]).await?
    };
    Ok(Submission::Complete(TtsResponse::new(mime_type, bytes)))
}
