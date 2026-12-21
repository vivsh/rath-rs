//! Direct OpenRouter audio transcription, sharing the buffered media transport.
use super::OpenRouterMediaClient;
use crate::audio::stt::{
    SttBackend, SttClient, SttOptions, SttRequest, SttResponse, SttTranslator,
};
use crate::core::error::http;
use crate::registry::{InputFields, Translator};
use crate::{ErrorKind, ModelUrl, Provider, RathError, Submission, TokenUsage};
use ::http::HeaderMap;
use serde_json::{Value, json};
use std::sync::Arc;

const STT: &str = "speech transcription";

pub(crate) fn new_stt_client(url: &ModelUrl, options: SttOptions) -> Result<SttClient, RathError> {
    OpenRouterMediaClient::new(
        url,
        "audio/transcriptions",
        options.provider_config,
        options
            .translator
            .unwrap_or_else(|| Arc::new(SttTranslator::openrouter())),
    )
    .map(SttClient::from_backend)
}

impl SttTranslator {
    /// Maps inline audio to OpenRouter's normalized base64 transcription input.
    /// Only documented audio encodings and two-letter language hints are accepted.
    pub fn openrouter() -> impl Translator<SttRequest> {
        translate
    }
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

fn format(mime: &str) -> Result<&'static str, RathError> {
    match mime.to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/x-wav" => Ok("wav"),
        "audio/mpeg" | "audio/mp3" => Ok("mp3"),
        "audio/flac" | "audio/x-flac" => Ok("flac"),
        "audio/m4a" | "audio/x-m4a" | "audio/mp4" => Ok("m4a"),
        "audio/ogg" => Ok("ogg"),
        "audio/webm" => Ok("webm"),
        "audio/aac" => Ok("aac"),
        _ => Err(RathError::unsupported(
            Provider::OpenRouter,
            "transcription input audio encoding",
        )),
    }
}

fn translate(_: &str, request: &SttRequest, fields: &mut InputFields) -> Result<(), RathError> {
    let (mime, data) = request.audio().inline_base64(fields.validation_only())?;
    fields.insert(
        "input_audio",
        json!({"data": data, "format": format(mime)?}),
    )?;
    if let Some(language) = request.settings().language() {
        if language.len() != 2 {
            return Err(invalid(
                "OpenRouter transcription requires a two-letter language code",
            ));
        }
        fields.insert("language", json!(language))?;
    }
    Ok(())
}

impl OpenRouterMediaClient<dyn Translator<SttRequest>> {
    fn stt_payload(&self, request: &SttRequest, validation_only: bool) -> Result<Value, RathError> {
        let payload = self.translated(
            request,
            request.provider_config.as_ref(),
            STT,
            validation_only,
        )?;
        let validate = || {
            let audio = &payload["input_audio"];
            if !audio["data"]
                .as_str()
                .is_some_and(|data| validation_only || !data.is_empty())
                || !audio["format"].as_str().is_some_and(|f| {
                    matches!(f, "wav" | "mp3" | "flac" | "m4a" | "ogg" | "webm" | "aac")
                })
            {
                return Err(invalid(
                    "OpenRouter requires input_audio with base64 data and a supported format",
                ));
            }
            if let Some(language) = payload.get("language")
                && !language
                    .as_str()
                    .is_some_and(|s| s.len() == 2 && s.bytes().all(|b| b.is_ascii_lowercase()))
            {
                return Err(invalid(
                    "OpenRouter transcription language must be a two-letter lowercase code",
                ));
            }
            if payload
                .get("response_format")
                .is_some_and(|v| v != "json" && v != "verbose_json")
            {
                return Err(invalid(
                    "OpenRouter transcription requires json or verbose_json response_format",
                ));
            }
            if let Some(granularities) = payload.get("timestamp_granularities")
                && (payload["response_format"] != "verbose_json"
                    || !granularities.as_array().is_some_and(|values| {
                        !values.is_empty() && values.iter().all(|v| v == "word" || v == "segment")
                    }))
            {
                return Err(invalid(
                    "word or segment timestamps require verbose_json response_format",
                ));
            }
            if payload.get("stream").is_some_and(|v| v != false) {
                return Err(RathError::unsupported(
                    Provider::OpenRouter,
                    "streaming transcription",
                ));
            }
            Ok(())
        };
        validate().map_err(|error| {
            error
                .with_context(Provider::OpenRouter, STT)
                .sanitized(&[&self.api_key])
        })?;
        Ok(payload)
    }
}

impl SttBackend for OpenRouterMediaClient<dyn Translator<SttRequest>> {
    fn validate(&self, request: &SttRequest) -> Result<(), RathError> {
        self.stt_payload(request, true).map(drop)
    }

    async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }

    async fn submit_with_headers(
        &self,
        request: &SttRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<SttResponse>, RathError> {
        let payload = self.stt_payload(request, false)?;
        let secrets = [&self.api_key[..]];
        let reply = http::send(
            self.post(&payload, headers, STT)?,
            Provider::OpenRouter,
            STT,
            &secrets,
        )
        .await?;
        let generation_id = reply
            .headers()
            .get("x-generation-id")
            .and_then(|v| v.to_str().ok())
            .filter(|id| !id.is_empty() && !id.contains(&self.api_key))
            .map(str::to_owned);
        http::mapped_response_raw(reply, Provider::OpenRouter, STT, &secrets, |raw, wire| {
            let projected = self
                .translator
                .text_result()
                .map(|mapping| mapping.project(&raw))
                .transpose()?
                .flatten();
            let text = projected.or_else(|| raw["text"].as_str()).ok_or_else(|| {
                RathError::new(
                    ErrorKind::InvalidResponse,
                    "OpenRouter transcription response is missing text",
                )
            })?;
            let usage = tokens(&raw)?;
            let mut result = SttResponse::new(text.into())
                .with_provider(Provider::OpenRouter)
                .with_provider_model(&self.model)
                .with_raw_metadata(raw);
            if let Some(id) = generation_id {
                result = result.with_provider_request_id(id);
            }
            if let Some(cost) = super::super::usage::cost(wire)? {
                result = result.with_provider_cost(cost);
            }
            if let Some(usage) = usage {
                result = result.with_usage(usage);
            }
            Ok(Submission::Complete(result))
        })
        .await
    }
}

fn tokens(raw: &Value) -> Result<Option<TokenUsage>, RathError> {
    fn count(value: Option<&Value>) -> Result<Option<u32>, RathError> {
        match value {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| {
                    RathError::new(
                        ErrorKind::InvalidResponse,
                        "invalid OpenRouter transcription token count",
                    )
                }),
        }
    }
    let usage = &raw["usage"];
    let input = count(usage.get("input_tokens"))?;
    let output = count(usage.get("output_tokens"))?;
    Ok((input.is_some() || output.is_some()).then_some(TokenUsage { input, output }))
}
