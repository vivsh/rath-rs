//! Model-specific Fal speech synthesis and transcription mappings.
use crate::audio::stt::SttBackend;
use crate::audio::tts::TtsBackend;

use base64::Engine;
use serde_json::{Map, Value};

use super::{FalClient, merged_config, queue};
use crate::audio::stt::{SttClient, SttOptions, SttRequest, SttResponse};
use crate::audio::tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::core::error::http;
use crate::core::{ErrorKind, ModelUrl, Provider, RathError};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};

const KOKORO: &str = "fal-ai/kokoro/american-english";
const ELEVENLABS: &str = "fal-ai/elevenlabs/tts/turbo-v2.5";
const ELEVENLABS_V3: &str = "fal-ai/elevenlabs/tts/eleven-v3";
pub(super) const MINIMAX_SPEECH: &str = "fal-ai/minimax/speech-2.8-hd";
const WIZPER: &str = "fal-ai/wizper";
const SCRIBE: &str = "fal-ai/elevenlabs/speech-to-text/scribe-v2";

/// Constructs a speech client with immutable options and credential-safe redirect behavior.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    tts_input_field(url.contract_model())?;
    Ok(TtsClient::from_backend(audio_client(
        url,
        options.provider_config,
    )?))
}

/// Constructs a transcription client for an explicitly supported Fal endpoint.
pub(crate) fn new_stt_client(url: &ModelUrl, options: SttOptions) -> Result<SttClient, RathError> {
    validate_stt_model(url.contract_model())?;
    Ok(SttClient::from_backend(audio_client(
        url,
        options.provider_config,
    )?))
}

/// Reuses the Fal client without changing redirect behavior for existing image/video clients.
pub(super) fn audio_client(url: &ModelUrl, config: Option<Value>) -> Result<FalClient, RathError> {
    validate_config(&config)?;
    let mut client = FalClient::new(url, config, "audio")?;
    if queue::parse_url(&client.queue_base_url, "queue configuration")?
        .query()
        .is_some()
    {
        return Err(RathError::new(
            ErrorKind::Validation,
            "queue base URL cannot contain a query",
        ));
    }
    client.http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|error| {
            http::transport(
                Provider::Fal,
                "HTTP client construction",
                error,
                &[&client.api_key],
            )
        })?;
    Ok(client)
}

impl TtsBackend for FalClient {
    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<TtsResponse>, RathError> {
        let payload = tts_payload(self.contract_model(), &self.provider_config, request)?;
        queue::submit(
            self,
            headers,
            JobOperation::Speech,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        TtsBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<TtsResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Speech, |raw| {
            audio_url(&raw)?;
            Ok(raw)
        })
        .await?
        .finish(|raw| async move {
            let (mime_type, data) = download(self, &raw).await?;
            Ok(TtsResponse {
                mime_type,
                data,
                raw_metadata: Some(raw),
            })
        })
        .await
    }
}

impl SttBackend for FalClient {
    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        SttBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &SttRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<SttResponse>, RathError> {
        let payload = stt_payload(self.contract_model(), &self.provider_config, request)?;
        queue::submit(
            self,
            headers,
            JobOperation::Transcription,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<SttResponse>, RathError> {
        SttBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<SttResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Transcription, |raw| {
            let text = raw["text"]
                .as_str()
                .ok_or_else(|| RathError::invalid("missing text (transcript decoding)", &raw))?
                .to_owned();
            Ok(SttResponse {
                text,
                raw_metadata: Some(raw),
            })
        })
        .await
    }
}

/// Builds a verified endpoint payload; typed fields override provider configuration.
fn tts_payload(
    model: &str,
    config: &Option<Value>,
    request: &TtsRequest,
) -> Result<Map<String, Value>, RathError> {
    let input_field = tts_input_field(model)?;
    validate_config(config)?;
    validate_config(&request.provider_config)?;
    if request.input.trim().is_empty() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "Fal speech input must not be empty",
        ));
    }
    if request.format.is_some() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "this Fal endpoint does not support selecting an audio format",
        ));
    }
    let mut payload = merged_config(config, &request.provider_config);
    payload.insert(input_field.into(), Value::String(request.input.clone()));
    if model == MINIMAX_SPEECH {
        payload.insert("output_format".into(), Value::String("url".into()));
    }
    super::voice::condition(model, request, &mut payload)?;
    Ok(payload)
}

/// Maps text only for endpoints with verified synthesis input/output contracts.
fn tts_input_field(model: &str) -> Result<&'static str, RathError> {
    match model {
        KOKORO | MINIMAX_SPEECH => Ok("prompt"),
        ELEVENLABS | ELEVENLABS_V3 | super::voice::SPEECH => Ok("text"),
        _ => Err(unsupported("text-to-speech")),
    }
}

/// Accepts only endpoints with verified transcription input/output contracts.
fn validate_stt_model(model: &str) -> Result<(), RathError> {
    match model {
        WIZPER | SCRIBE => Ok(()),
        _ => Err(unsupported("speech-to-text")),
    }
}

/// Reports unsupported endpoint selection without echoing caller-controlled text.
fn unsupported(capability: &str) -> RathError {
    RathError::unsupported(Provider::Fal, format!("{capability} for selected endpoint"))
}

/// Encodes bytes in operation-local storage and retains native model configuration.
fn stt_payload(
    model: &str,
    config: &Option<Value>,
    request: &SttRequest,
) -> Result<Map<String, Value>, RathError> {
    validate_stt_model(model)?;
    validate_config(config)?;
    validate_config(&request.provider_config)?;
    if request.data.is_empty() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "Fal transcription audio must not be empty",
        ));
    }
    let mime = audio_mime(&request.mime_type)
        .filter(|_| !request.mime_type.contains(';'))
        .ok_or_else(|| {
            RathError::new(
                crate::core::ErrorKind::Validation,
                "Fal transcription requires an audio MIME type without parameters",
            )
        })?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(&request.data);
    let mut payload = merged_config(config, &request.provider_config);
    payload.insert(
        "audio_url".into(),
        Value::String(format!("data:{mime};base64,{encoded}")),
    );
    Ok(payload)
}

/// Rejects non-object configuration rather than silently discarding it.
fn validate_config(config: &Option<Value>) -> Result<(), RathError> {
    crate::registry::prepare::native(config.as_ref())?;
    if config.as_ref().is_some_and(|value| !value.is_object()) {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "Fal audio provider_config must be an object",
        ));
    }
    Ok(())
}

/// Identifies missing output fields without losing the provider response.
pub(super) fn audio_url(raw: &Value) -> Result<&str, RathError> {
    let audio = raw
        .get("audio")
        .ok_or_else(|| RathError::invalid("missing audio", raw))?;
    audio
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| RathError::invalid("missing audio.url (audio URL)", raw))
}

/// Downloads output without authorization headers and requires an identifiable audio MIME type.
pub(super) async fn download(
    client: &FalClient,
    raw: &Value,
) -> Result<(String, Vec<u8>), RathError> {
    let url = audio_url(raw).map_err(|error| error.sanitized(&[&client.api_key]))?;
    let response = http::send(
        client.http.get(
            queue::parse_url(url, "audio URL")
                .map_err(|error| error.with_response(raw).sanitized(&[&client.api_key]))?,
        ),
        Provider::Fal,
        "audio download",
        &[&client.api_key],
    )
    .await?;

    let mime_type = response_mime(&response, &raw["audio"]);
    let mut normalized_mime = String::new();
    let data = http::read_checked(
        response,
        Provider::Fal,
        "audio download",
        &[&client.api_key],
        |data| {
            normalized_mime = mime_type.map_err(|error| {
                error.with_source(
                    RathError::new(ErrorKind::InvalidResponse, "audio result metadata")
                        .with_response(raw),
                )
            })?;
            if data.is_empty() {
                return Err(queue::failed("empty audio"));
            }
            Ok(())
        },
    )
    .await?;
    let mime_type = normalized_mime;
    Ok((mime_type, data))
}

/// Resolves MIME metadata while the original response headers are still available.
fn response_mime(response: &reqwest::Response, audio: &Value) -> Result<String, RathError> {
    let header = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    download_mime(header, audio.get("content_type").and_then(Value::as_str))
}

/// Uses metadata only for absent or generic download types, never to disguise non-audio content.
fn download_mime(header: Option<&str>, metadata: Option<&str>) -> Result<String, RathError> {
    if let Some(header) = header {
        if let Some(mime) = audio_mime(header) {
            return Ok(mime);
        }
        if !header
            .split(';')
            .next()
            .is_some_and(|h| h.trim().eq_ignore_ascii_case("application/octet-stream"))
        {
            return Err(RathError::new(
                ErrorKind::InvalidResponse,
                format!("invalid audio MIME type: {header}"),
            )
            .with_context(Provider::Fal, "audio download"));
        }
    }
    metadata
        .and_then(audio_mime)
        .ok_or_else(|| queue::failed("audio MIME type"))
}

/// Normalizes a syntactically valid audio MIME type without parameters.
fn audio_mime(value: &str) -> Option<String> {
    let mime = value.split(';').next()?.trim().to_ascii_lowercase();
    let subtype = mime.strip_prefix("audio/")?;
    if subtype.is_empty()
        || !subtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
    {
        return None;
    }
    Some(mime)
}

#[cfg(test)]
#[path = "audio/tests/mod.rs"]
mod tests;
