//! Model-specific Fal speech synthesis and transcription mappings.
use crate::audio::stt::SttBackend;
use crate::audio::tts::TtsBackend;

use serde_json::{Map, Value};

use super::{FalClient, queue};
use crate::audio::stt::{SttClient, SttOptions, SttRequest, SttResponse};
use crate::audio::tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::core::error::http;
use crate::core::{ErrorKind, ModelUrl, Provider, RathError};
use crate::registry::{InputFields, Translator};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};

const KOKORO: &str = "fal-ai/kokoro/american-english";
const ELEVENLABS: &str = "fal-ai/elevenlabs/tts/turbo-v2.5";
const ELEVENLABS_V3: &str = "fal-ai/elevenlabs/tts/eleven-v3";
pub(super) const MINIMAX_SPEECH: &str = "fal-ai/minimax/speech-2.8-hd";
pub(super) const MINIMAX_TURBO: &str = "fal-ai/minimax/speech-2.8-turbo";
pub(super) const CHATTERBOX: &str = "fal-ai/chatterbox/text-to-speech";
pub(super) const CHATTERBOX_TURBO: &str = "fal-ai/chatterbox/text-to-speech/turbo";
pub(super) const F5_TTS: &str = "fal-ai/f5-tts";
pub(super) const GEMINI_SPEECH: &str = "google/gemini-3.8-flash-tts";
pub(super) const GEMINI_LITE: &str = "google/gemini-3.8-flash-lite-tts";
pub(super) const SEED_AUDIO: &str = "bytedance/seed-audio-1.5/text-to-audio";
const VOICE_CHANGER: &str = "fal-ai/elevenlabs/voice-changer";
const WIZPER: &str = "fal-ai/wizper";
const SCRIBE: &str = "fal-ai/elevenlabs/speech-to-text/scribe-v2";

/// Constructs a speech client with immutable options and credential-safe redirect behavior.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    match options.translator {
        Some(mapper) => bind_tts::<true>(url, options.provider_config, mapper),
        None => {
            if url.contract_model() != VOICE_CHANGER {
                tts_input_field(url.contract_model())?;
            }
            bind_tts::<false>(url, options.provider_config, std::sync::Arc::new(tts))
        }
    }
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
    if options.translator.is_none() {
        validate_stt_model(url.contract_model())?;
    }
    let defaults = options.provider_config;
    match options.translator {
        Some(selected) => bind_stt::<true>(url, defaults, selected),
        None => bind_stt::<false>(url, defaults, std::sync::Arc::new(stt)),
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
                request,
            )?;
        } else if matches!(self.contract_model(), MINIMAX_SPEECH | MINIMAX_TURBO) {
            if request.settings().speed().is_some() {
                request.check_native(self.provider_config.as_ref(), "/voice_setting/speed")?;
            }
            if request.settings().format().is_some() {
                request.check_native(self.provider_config.as_ref(), "/audio_setting/format")?;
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
        queue::poll(self, headers, job, &JobOperation::Speech, |raw| {
            speech_audio(self.contract_model(), &raw, CUSTOM)?;
            Ok(raw)
        })
        .await?
        .finish(|raw| async move {
            let (mime_type, data) = download(self, &raw).await?;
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
            let text = raw["text"]
                .as_str()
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

/// Builds a verified endpoint payload; typed fields override provider configuration.
fn tts(model: &str, request: &TtsRequest, fields: &mut InputFields) -> Result<(), RathError> {
    if model == VOICE_CHANGER {
        if let Some(voice) = request.voice() {
            voice.validate("fal/elevenlabs")?;
        }
        return crate::audio::speech::SpeechTranslator::convert("audio_url")
            .with_voice("voice")
            .translate(model, request, fields);
    }
    let input_field = tts_input_field(model)?;
    if request.text_input()?.trim().is_empty() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "Fal speech input must not be empty",
        ));
    }
    if request.format.is_some() {
        return Err(RathError::new(
            crate::core::ErrorKind::Validation,
            "legacy Fal format selector is unsupported; use portable settings on a compatible model",
        ));
    }
    let mut payload = fields.take_inputs();
    payload.insert(
        input_field.into(),
        Value::String(request.text_input()?.to_owned()),
    );
    if matches!(model, MINIMAX_SPEECH | MINIMAX_TURBO) {
        payload.insert("output_format".into(), Value::String("url".into()));
    }
    if matches!(model, GEMINI_SPEECH | GEMINI_LITE)
        && ["speakers", "turns"]
            .iter()
            .any(|key| payload.get(*key).is_some_and(|value| !value.is_null()))
    {
        return Err(RathError::new(
            ErrorKind::Validation,
            "single-speaker Gemini TTS cannot send dialogue fields",
        ));
    }
    apply_tts_settings(model, request, &mut payload)?;
    super::voice::condition(model, request, &mut payload)?;
    if !fields.validation_only()
        && let Some(voice) = request.voice()
    {
        super::voice::encode_speech_media(model, voice, &mut payload)?;
    }
    fields.extend(payload)
}

/// Maps verified portable controls into the provider payload while preserving native siblings.
fn apply_tts_settings(
    model: &str,
    request: &TtsRequest,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    use crate::audio::tts::TtsFormat;
    let settings = request.settings();
    let minimax = matches!(model, MINIMAX_SPEECH | MINIMAX_TURBO);
    let check = |fields: &Map<String, Value>, key: &str| {
        if fields.contains_key(key) {
            return Err(crate::audio::voice::invalid(&format!(
                "portable speech setting conflicts with native /{key}"
            )));
        }
        Ok(())
    };
    if settings.language().is_some() && model == super::voice::SPEECH {
        check(payload, "language")?;
    }
    if let Some(speed) = settings.speed() {
        let range = match model {
            MINIMAX_SPEECH | MINIMAX_TURBO | SEED_AUDIO => 0.5..=2.0,
            KOKORO => 0.1..=5.0,
            ELEVENLABS => 0.7..=1.2,
            _ => return Err(unsupported("portable speech speed")),
        };
        if !range.contains(&speed) {
            return Err(unsupported("requested speech speed"));
        }
        if minimax {
            super::super::speech::set_field(payload, "voice_setting", "speed", Value::from(speed))?;
        } else {
            check(payload, "speed")?;
            payload.insert("speed".into(), Value::from(speed));
        }
    }
    if let Some(format) = settings.format() {
        match (model, format) {
            (MINIMAX_SPEECH | MINIMAX_TURBO, TtsFormat::Mp3 | TtsFormat::Flac) => {
                super::super::speech::set_field(
                    payload,
                    "audio_setting",
                    "format",
                    Value::from(format.as_str()),
                )?;
            }
            (SEED_AUDIO, TtsFormat::Mp3 | TtsFormat::Wav) | (ELEVENLABS_V3, TtsFormat::Mp3) => {
                check(payload, "output_format")?;
                let preset = if model == ELEVENLABS_V3 {
                    "mp3_44100_128"
                } else {
                    format.as_str()
                };
                payload.insert("output_format".into(), Value::from(preset));
            }
            _ => return Err(unsupported("portable speech encoding")),
        }
    }
    Ok(())
}

/// Maps text only for endpoints with verified synthesis input/output contracts.
fn tts_input_field(model: &str) -> Result<&'static str, RathError> {
    match model {
        KOKORO | MINIMAX_SPEECH | MINIMAX_TURBO | GEMINI_SPEECH | GEMINI_LITE | SEED_AUDIO => {
            Ok("prompt")
        }
        ELEVENLABS | ELEVENLABS_V3 | super::voice::SPEECH | CHATTERBOX | CHATTERBOX_TURBO => {
            Ok("text")
        }
        F5_TTS => Ok("gen_text"),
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
fn stt(model: &str, request: &SttRequest, fields: &mut InputFields) -> Result<(), RathError> {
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
    validate_stt_model(model)?;
    if let Some(language) = request.settings().language() {
        let (field, code) = if model == WIZPER {
            (
                "language",
                crate::providers::transcription::whisper_language(language, Provider::Fal)?,
            )
        } else {
            (
                "language_code",
                crate::providers::transcription::scribe_language(language)?,
            )
        };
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
    model: &str,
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
    let (field, allow_string) = match model {
        F5_TTS => ("audio_url", false),
        CHATTERBOX_TURBO => ("audio", true),
        _ => return Ok((audio_url(raw)?, &raw["audio"])),
    };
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
    let (url, audio) = speech_audio(client.contract_model(), raw, CUSTOM)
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
