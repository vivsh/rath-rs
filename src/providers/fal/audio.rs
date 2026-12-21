//! Model-specific Fal speech synthesis and transcription mappings.
use crate::audio::stt::SttBackend;
use crate::audio::tts::TtsBackend;

#[cfg(test)]
use serde_json::Map;
use serde_json::Value;

use super::{FalClient, queue};
use crate::audio::stt::{SttClient, SttOptions, SttRequest, SttResponse};
use crate::audio::tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::core::error::http;
use crate::core::{ErrorKind, ModelUrl, Provider, RathError};
use crate::registry::{InputFields, Translator};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};

#[cfg(test)]
const KOKORO: &str = "fal-speech/kokoro";
#[cfg(test)]
const ELEVENLABS: &str = "fal-speech/elevenlabs";
#[cfg(test)]
const ELEVENLABS_V3: &str = "fal-speech/elevenlabs-v3";
#[cfg(test)]
pub(super) const MINIMAX_SPEECH: &str = "fal-speech/minimax-speech";
#[cfg(test)]
pub(super) const SEED_AUDIO: &str = "fal-speech/seed-audio";
#[cfg(test)]
const WIZPER: &str = "fal-stt/wizper";
#[cfg(test)]
const SCRIBE: &str = "fal-stt/scribe";

/// Constructs a speech client with immutable options and credential-safe redirect behavior.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    match options.translator {
        Some(mapper) => bind_tts::<true>(url, options.provider_config, mapper),
        None => bind_tts::<false>(url, options.provider_config, tts_mapper(url)?),
    }
}

fn tts_mapper(url: &ModelUrl) -> Result<std::sync::Arc<dyn Translator<TtsRequest>>, RathError> {
    let binding = url
        .protocol_binding
        .clone()
        .filter(|binding| {
            binding
                .parameters
                .speech
                .as_ref()
                .is_some_and(|mapping| mapping.fal.is_some())
        })
        .ok_or_else(|| RathError::unsupported(Provider::Fal, "speech profile"))?;
    Ok(std::sync::Arc::new(
        move |_: &str, request: &TtsRequest, fields: &mut InputFields| {
            let mapping = binding
                .parameters
                .speech
                .as_ref()
                .ok_or_else(|| unsupported("speech mapping"))?;
            tts(mapping, request, fields)
        },
    ))
}

fn bind_tts<const CUSTOM: bool>(
    url: &ModelUrl,
    defaults: Option<Value>,
    mapper: std::sync::Arc<dyn Translator<TtsRequest>>,
) -> Result<TtsClient, RathError> {
    let mut client = audio_client::<_, CUSTOM>(url, defaults)?;
    client.translator = Some(mapper);
    Ok(TtsClient::from_backend(client))
}

/// Constructs a transcription client for an explicitly supported Fal endpoint.
pub(crate) fn new_stt_client(url: &ModelUrl, options: SttOptions) -> Result<SttClient, RathError> {
    let defaults = options.provider_config;
    match options.translator {
        Some(selected) => bind_stt::<true>(url, defaults, selected),
        None => bind_stt::<false>(url, defaults, stt_mapper(url)?),
    }
}

fn bind_stt<const CUSTOM: bool>(
    url: &ModelUrl,
    defaults: Option<Value>,
    mapper: std::sync::Arc<dyn Translator<SttRequest>>,
) -> Result<SttClient, RathError> {
    let mut client = audio_client::<_, CUSTOM>(url, defaults)?;
    client.translator = Some(mapper);
    Ok(SttClient::from_backend(client))
}

/// Reuses the Fal client without changing redirect behavior for existing image/video clients.
pub(super) fn audio_client<R: ?Sized, const CUSTOM: bool>(
    url: &ModelUrl,
    config: Option<Value>,
) -> Result<FalClient<R, CUSTOM>, RathError> {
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

impl<const CUSTOM: bool> TtsBackend for FalClient<dyn Translator<TtsRequest>, CUSTOM> {
    /// Checks application voice scope or nested defaults before a request can shadow a sibling.
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        if CUSTOM {
            crate::providers::speech::validate_translated_input(
                Provider::Fal,
                &self.model,
                self.translator
                    .as_ref()
                    .and_then(|mapper| mapper.voice_scope()),
                request,
            )?;
        } else if let Some(mapping) = self
            .protocol_binding
            .as_ref()
            .and_then(|b| b.parameters.speech.as_ref())
        {
            mapping
                .controls
                .check_native(self.provider_config.as_ref(), request)?;
            if request.settings().language().is_some()
                && let Some(field) = mapping
                    .fal
                    .as_ref()
                    .and_then(|wire| wire.direction.language_field.as_ref())
            {
                request.check_native(self.provider_config.as_ref(), &format!("/{field}"))?;
            }
        }
        self.translate(request, request.provider_config(), "speech synthesis", true)
            .map(drop)
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    /// Queues a single speech request after encoding any reference or embedding.
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<TtsResponse>, RathError> {
        let payload = self.translate(
            request,
            request.provider_config(),
            "speech synthesis",
            false,
        )?;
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
    /// Validates the bound output family and downloads completed speech once.
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<TtsResponse>, RathError> {
        let projection = self
            .translator
            .as_ref()
            .and_then(|mapper| mapper.file_result());
        queue::poll(self, headers, job, &JobOperation::Speech, |raw| {
            if !projection.is_some_and(|result| {
                !matches!(result, crate::registry::FileResult::ProviderDefault)
            }) {
                speech_audio(
                    self.protocol_binding
                        .as_ref()
                        .and_then(|b| b.parameters.speech.as_ref())
                        .and_then(|s| s.fal.as_ref()),
                    &raw,
                    CUSTOM,
                )?;
            }
            Ok(raw)
        })
        .await?
        .finish(|raw| async move {
            let (mime_type, data) = if let Some(projection) = projection
                && let Some(files) =
                    projection.project(&raw, "audio/", "audio/mpeg", &self.api_key)?
            {
                let [file] = files.as_slice() else {
                    return Err(RathError::invalid("expected one speech output", &raw));
                };
                match file {
                    crate::core::media::File::Url(url) => {
                        download_url(
                            self,
                            url,
                            projection
                                .hosted_metadata(&raw, url)
                                .unwrap_or(&Value::Null),
                            &raw,
                        )
                        .await?
                    }
                    crate::core::media::File::Inline { mime, data } => {
                        use base64::{Engine, engine::general_purpose::STANDARD};
                        let bytes = STANDARD.decode(data).map_err(|cause| {
                            RathError::new(
                                ErrorKind::InvalidResponse,
                                "invalid projected speech base64",
                            )
                            .with_source(RathError::from_native_error(
                                ErrorKind::Deserialize,
                                &cause,
                            ))
                        })?;
                        (mime.to_string(), bytes)
                    }
                }
            } else {
                download(self, &raw).await?
            };
            Ok(TtsResponse::new(mime_type, data)
                .with_provider(crate::Provider::Fal)
                .with_provider_request_id(&job.id)
                .with_raw_metadata(raw))
        })
        .await
    }
}

impl<const CUSTOM: bool> SttBackend for FalClient<dyn Translator<SttRequest>, CUSTOM> {
    /// Checks the audio metadata even when the application controls the input mapping.
    fn validate(&self, request: &SttRequest) -> Result<(), RathError> {
        if CUSTOM {
            crate::core::media::audio(request.audio(), true)?;
        }
        self.translate(
            request,
            request.provider_config.as_ref(),
            "speech transcription",
            true,
        )
        .map(drop)
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        SttBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    /// Encodes the recording for a single queued transcription request.
    async fn submit_with_headers(
        &self,
        request: &SttRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<SttResponse>, RathError> {
        let payload = self.translate(
            request,
            request.provider_config.as_ref(),
            "speech transcription",
            false,
        )?;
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
    /// Decodes the transcript while preserving word timing and job identity.
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<SttResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Transcription, |raw| {
            let projected = self
                .translator
                .as_deref()
                .and_then(|mapper| mapper.text_result())
                .map(|mapping| mapping.project(&raw))
                .transpose()?
                .flatten();
            let text = projected
                .or_else(|| raw["text"].as_str())
                .ok_or_else(|| RathError::invalid("missing text (transcript decoding)", &raw))?
                .to_owned();
            Ok(SttResponse::new(text)
                .with_provider(crate::Provider::Fal)
                .with_provider_request_id(&job.id)
                .with_raw_metadata(raw))
        })
        .await
    }
}

/// Builds the declared native speech envelope, preserving legacy native precedence.
fn tts(
    mapping: &crate::catalog::NativeSpeechMapping,
    request: &TtsRequest,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let wire = mapping
        .fal
        .as_ref()
        .ok_or_else(|| unsupported("speech mapping"))?;
    if request.text_input()?.trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "Fal speech input must not be empty",
        ));
    }
    if request.format.is_some() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "legacy Fal format selector is unsupported; use portable settings on a compatible model",
        ));
    }
    let mut payload = fields.take_inputs();
    if wire
        .forbidden_nonnull
        .iter()
        .any(|key| payload.get(key).is_some_and(|value| !value.is_null()))
    {
        return Err(RathError::new(
            ErrorKind::Validation,
            "single-speaker speech mapping cannot send configured dialogue fields",
        ));
    }
    mapping.controls.apply(request, &mut payload)?;
    payload.insert(
        wire.text_field.clone(),
        Value::String(request.text_input()?.to_owned()),
    );
    for (key, value) in &wire.defaults {
        payload.entry(key.clone()).or_insert_with(|| value.clone());
    }
    for (key, value) in &wire.fixed {
        payload.insert(key.clone(), value.clone());
    }
    wire.condition(request, &mut payload, fields.validation_only())?;
    fields.extend(payload)
}

/// Reports unsupported endpoint selection without echoing caller-controlled text.
fn unsupported(capability: &str) -> RathError {
    RathError::unsupported(Provider::Fal, format!("{capability} for selected endpoint"))
}

/// Encodes bytes in operation-local storage and retains native model configuration.
fn stt(
    mapping: &crate::catalog::TranscriptionLanguage,
    request: &SttRequest,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let uri = match request.audio() {
        crate::audio::generation::AudioData::Url { .. } => {
            crate::core::media::audio(request.audio(), fields.validation_only())?
        }
        _ => {
            let (mime, base64) = request.audio().inline_base64(fields.validation_only())?;
            let mime = audio_mime(mime)
                .filter(|_| !mime.contains(';'))
                .ok_or_else(|| {
                    RathError::new(
                        ErrorKind::Validation,
                        "invalid transcription audio MIME type",
                    )
                })?;
            if fields.validation_only() {
                String::new()
            } else {
                format!("data:{mime};base64,{base64}")
            }
        }
    };
    if let Some(language) = request.settings().language() {
        let field = mapping.field.as_str();
        let code = mapping.code(language)?;
        if fields.get_native(field).is_some() {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("portable input language conflicts with native {field}"),
            ));
        }
        fields.insert(field, Value::String(code.into()))?;
    }
    fields.take_native("audio_url");
    if !fields.validation_only() {
        fields.insert("audio_url", Value::String(uri))?;
    }
    Ok(())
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

/// Resolves endpoint-specific result envelopes and retains metadata for MIME validation.
fn speech_audio<'a>(
    model: Option<&crate::catalog::FalSpeechMapping>,
    raw: &'a Value,
    custom: bool,
) -> Result<(&'a str, &'a Value), RathError> {
    if custom {
        let audio = super::media_result::audio_field(raw, true)?;
        let url = audio
            .as_str()
            .or_else(|| audio.get("url").and_then(Value::as_str))
            .ok_or_else(|| RathError::invalid("missing audio file URL", raw))?;
        return Ok((url, audio));
    }
    let (field, allow_string) = model.map_or(("audio", false), |mapping| {
        (mapping.result_field.as_str(), mapping.result_string)
    });
    if field == "audio" && !allow_string {
        return Ok((audio_url(raw)?, &raw["audio"]));
    }
    let audio = raw
        .get(field)
        .ok_or_else(|| RathError::invalid("missing audio result", raw))?;
    let url = if allow_string && audio.is_string() {
        audio.as_str()
    } else {
        audio.get("url").and_then(Value::as_str)
    }
    .ok_or_else(|| RathError::invalid("missing audio result URL", raw))?;
    Ok((url, audio))
}

/// Downloads output without authorization headers and requires an identifiable audio MIME type.
pub(super) async fn download<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    raw: &Value,
) -> Result<(String, Vec<u8>), RathError> {
    let (url, audio) = speech_audio(
        client
            .protocol_binding
            .as_ref()
            .and_then(|b| b.parameters.speech.as_ref())
            .and_then(|s| s.fal.as_ref()),
        raw,
        CUSTOM,
    )
    .map_err(|error| error.sanitized(&[&client.api_key]))?;
    if url.starts_with("data:") {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let (mime, data) = crate::core::media::data_uri_parts(url, "audio/").map_err(|cause| {
            RathError::new(ErrorKind::InvalidResponse, "invalid inline speech result")
                .with_source(cause)
        })?;
        if audio
            .get("content_type")
            .and_then(Value::as_str)
            .is_some_and(|declared| !declared.eq_ignore_ascii_case(mime))
        {
            return Err(
                RathError::invalid("inline speech MIME disagrees with content type", raw)
                    .sanitized(&[&client.api_key]),
            );
        }
        let bytes = STANDARD.decode(data).map_err(|cause| {
            RathError::new(ErrorKind::InvalidResponse, "invalid inline speech base64")
                .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
        })?;
        return Ok((mime.to_owned(), bytes));
    }
    download_url(client, url, audio, raw).await
}

pub(super) async fn download_url<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    url: &str,
    audio: &Value,
    raw: &Value,
) -> Result<(String, Vec<u8>), RathError> {
    if !client.api_key.is_empty() && url.contains(&client.api_key) {
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "audio URL contains a credential",
        ));
    }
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

    let mime_type = response_mime(&response, audio);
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

fn stt_mapper(url: &ModelUrl) -> Result<std::sync::Arc<dyn Translator<SttRequest>>, RathError> {
    let binding = url
        .protocol_binding
        .clone()
        .filter(|b| b.parameters.transcription.is_some())
        .ok_or_else(|| unsupported("speech-to-text"))?;
    Ok(std::sync::Arc::new(
        move |_: &str, request: &SttRequest, fields: &mut InputFields| {
            let mapping = binding
                .parameters
                .transcription
                .as_ref()
                .ok_or_else(|| unsupported("speech-to-text"))?;
            stt(mapping, request, fields)
        },
    ))
}
