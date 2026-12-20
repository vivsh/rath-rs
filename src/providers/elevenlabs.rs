//! Native ElevenLabs voice operations; no local persistence or remote-resource cleanup.
use crate::audio::generation::AudioData;
use crate::audio::tts::{SpeechInput, TtsBackend};
use crate::audio::voice_clone::VoiceCloneBackend;
use crate::audio::voice_design::VoiceDesignBackend;
use crate::audio::{
    tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse},
    voice::{Voice, VoiceData, invalid, validate_config, validate_samples},
    voice_clone::{VoiceCloneClient, VoiceCloneOptions, VoiceCloneRequest},
    voice_design::{
        VoiceDesignClient, VoiceDesignOptions, VoiceDesignRequest, VoiceDesignResponse,
        VoicePreview,
    },
};
use crate::core::{ErrorKind, ModelUrl, Provider, RathError, error::http};
use crate::llm::{configured_base_url, required_api_key};
use reqwest::{
    Client,
    multipart::{Form, Part},
};
use serde_json::{Map, Value, json};
mod design;
#[cfg(test)]
#[path = "tests/elevenlabs.rs"]
mod tests;

const SCOPE: &str = "elevenlabs";
const PREVIEW_SCOPE: &str = "elevenlabs/voice-design";

/// Immutable provider connection and model selection; operation state stays local.
struct ElevenLabsClient {
    http: Client,
    url: ModelUrl,
    provider_config: Option<Value>,
}

/// Constructs a verified native voice-design model adapter.
pub(crate) fn new_design(
    url: &ModelUrl,
    options: VoiceDesignOptions,
) -> Result<VoiceDesignClient, RathError> {
    if !matches!(
        url.contract_model(),
        "eleven_multilingual_ttv_v2" | "eleven_ttv_v3"
    ) {
        return Err(unsupported("voice design model"));
    }
    Ok(VoiceDesignClient::from_backend(build(
        url,
        options.provider_config,
    )?))
}

/// Constructs instant voice cloning; training and verification workflows are not implicit.
pub(crate) fn new_clone(
    url: &ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    if url.model != "ivc" || url.compatibility_model.is_some() {
        return Err(unsupported("voice cloning model"));
    }
    Ok(VoiceCloneClient::from_backend(build(
        url,
        options.provider_config,
    )?))
}

/// Constructs a verified native speech model adapter.
pub(crate) fn new_tts(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    validate_tts_model(url.contract_model())?;
    Ok(TtsClient::from_backend(build(
        url,
        options.provider_config,
    )?))
}

/// Builds a redirect-denying bounded client, without performing any I/O or registration.
fn build(url: &ModelUrl, config: Option<Value>) -> Result<ElevenLabsClient, RathError> {
    validate_config(config.as_ref())?;
    let base_url = configured_base_url(url, "https://api.elevenlabs.io/v1");
    let base = reqwest::Url::parse(&base_url)
        .map_err(|error| RathError::from_native_error(ErrorKind::InvalidUrl, &error))?;
    if !matches!(base.scheme(), "https" | "http")
        || base.host_str().is_none()
        || !base.username().is_empty()
        || base.password().is_some()
        || base.query().is_some()
        || base.fragment().is_some()
    {
        return Err(invalid("invalid ElevenLabs API base URL"));
    }
    let mut resolved = url.clone();
    resolved.api_key = Some(required_api_key(url, "ELEVENLABS_API_KEY")?);
    resolved.base_url = Some(base_url);
    Ok(ElevenLabsClient {
        http: Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|error| {
                http::transport(Provider::ElevenLabs, "client construction", error, &[])
            })?,
        url: resolved,
        provider_config: config,
    })
}

impl ElevenLabsClient {
    fn api_key(&self) -> &str {
        self.url.api_key.as_deref().unwrap_or_default()
    }

    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.http
            .post(format!(
                "{}/{path}",
                self.url
                    .base_url
                    .as_deref()
                    .unwrap_or_default()
                    .trim_end_matches('/')
            ))
            .header("xi-api-key", self.api_key())
    }

    /// Merges request defaults without retaining a second mutable configuration.
    fn config(&self, config: Option<&Value>) -> Result<Map<String, Value>, RathError> {
        validate_config(config)?;
        let mut merged = self
            .provider_config
            .as_ref()
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if let Some(object) = config.and_then(Value::as_object) {
            merged.extend(object.clone());
        }
        Ok(merged)
    }
}

/// Native IVC needs an explicit name before it can create a remote resource.
fn clone_name(request: &VoiceCloneRequest) -> Result<&str, RathError> {
    request
        .name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid("ElevenLabs cloning requires a name"))
}

impl VoiceCloneBackend for ElevenLabsClient {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        validate_samples(&request.samples)?;
        for sample in &request.samples {
            sample.audio().inline_len()?;
        }
        clone_name(request)?;
        validate_config(request.provider_config.as_ref())?;
        if [
            self.provider_config.as_ref(),
            request.provider_config.as_ref(),
        ]
        .into_iter()
        .flatten()
        .any(|config| config.get("files").is_some() || config.get("files[]").is_some())
        {
            return Err(invalid("reference files must be supplied through samples"));
        }
        request.check_noise_reduction(self.provider_config.as_ref(), "remove_background_noise")
    }

    async fn submit(
        &self,
        request: &VoiceCloneRequest,
    ) -> Result<crate::Submission<Voice>, RathError> {
        VoiceCloneBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<Voice>, RathError> {
        let form = clone_form(self, request)?;
        http::mapped(
            crate::provider_call::attach(self.post("voices/add").multipart(form), headers)?, Provider::ElevenLabs,
            "voice cloning; remote resource may be created", &[self.api_key()], |raw| {
                match raw["requires_verification"].as_bool() {
                    Some(false) => decode_voice(&raw),
                    Some(true) => Err(RathError::new(ErrorKind::Provider,
                        "created voice requires verification; remote resource retained, do not blindly retry").with_response(&raw)),
                    None => Err(RathError::invalid("missing requires_verification", &raw)),
                }
            }).await
        .map(crate::Submission::Complete)
    }
}

/// Encodes reference samples in memory, with explicit names overriding native defaults.
fn clone_form(client: &ElevenLabsClient, request: &VoiceCloneRequest) -> Result<Form, RathError> {
    let name = clone_name(request)?;
    let mut config = client.config(request.provider_config.as_ref())?;
    config.remove("name");
    if let Some(enabled) = request.settings().noise_reduction() {
        config.insert("remove_background_noise".into(), Value::Bool(enabled));
    }
    let mut form = Form::new().text("name", name.to_owned());
    for (key, value) in config {
        if !value.is_null() {
            let text = value
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| value.to_string());
            form = form.text(key, text);
        }
    }
    for (index, sample) in request.samples.iter().enumerate() {
        let (mime, bytes) = sample.audio().inline_bytes()?;
        let file = Part::bytes(bytes.into_owned())
            .file_name(format!("sample-{index}"))
            .mime_str(mime)
            .map_err(|error| {
                http::transport(
                    Provider::ElevenLabs,
                    "clone audio",
                    error,
                    &[client.api_key()],
                )
            })?;
        form = form.part("files", file);
    }
    Ok(form)
}

impl VoiceDesignBackend for ElevenLabsClient {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        if !(20..=1000).contains(&request.description.chars().count())
            || !(100..=1000).contains(&request.text.chars().count())
            || request.description.trim().is_empty()
            || request.text.trim().is_empty()
        {
            return Err(invalid(
                "ElevenLabs requires a 20-1000 character description and 100-1000 character sample text",
            ));
        }
        if request.language.is_some() {
            return Err(unsupported("explicit design language"));
        }
        validate_config(request.provider_config.as_ref())
    }

    async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<crate::Submission<VoiceDesignResponse>, RathError> {
        VoiceDesignBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceDesignRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<VoiceDesignResponse>, RathError> {
        design::generate(self, request, headers)
            .await
            .map(crate::Submission::Complete)
    }

    async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        config: Option<&Value>,
    ) -> Result<Voice, RathError> {
        VoiceDesignBackend::register_voice_with_headers(
            self,
            preview,
            name,
            config,
            &::http::HeaderMap::new(),
        )
        .await
    }
    async fn register_voice_with_headers(
        &self,
        preview: &VoicePreview,
        name: &str,
        config: Option<&Value>,
        headers: &::http::HeaderMap,
    ) -> Result<Voice, RathError> {
        design::register(self, preview, name, config, headers).await
    }
}

impl ElevenLabsClient {
    /// Resolves the stored voice ID and verified output preset without making a request.
    fn speech_target<'a>(&self, request: &'a TtsRequest) -> Result<(&'a str, &'a str), RathError> {
        let voice = request
            .voice
            .as_ref()
            .ok_or_else(|| invalid("ElevenLabs requires a voice"))?;
        voice.validate(SCOPE)?;
        let VoiceData::Id(id) = &voice.data else {
            return Err(unsupported("selected voice representation"));
        };
        validate_id(id)?;

        if let Some(format) = request.settings().format() {
            request.check_native(self.provider_config.as_ref(), "/output_format")?;
            if format != crate::audio::tts::TtsFormat::Mp3 {
                return Err(unsupported("portable speech encoding"));
            }
        }
        let format = request.format.as_deref().unwrap_or("mp3_44100_128");
        if !matches!(format, "mp3_44100_128" | "mp3_22050_32") {
            return Err(unsupported("selected output format"));
        }
        Ok((id, format))
    }
}
impl TtsBackend for ElevenLabsClient {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.speech_target(request)?;
        if conversion_model(self.url.contract_model()) {
            conversion_config(self, request).map(drop)
        } else {
            speech_payload(self, request).map(drop)
        }
    }
    async fn submit(
        &self,
        request: &TtsRequest,
    ) -> Result<crate::Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<crate::Submission<TtsResponse>, RathError> {
        let (id, format) = self.speech_target(request)?;
        let (builder, operation) = if conversion_model(self.url.contract_model()) {
            let form = conversion_form(self, request)?;
            (
                self.post(&format!("voice-changer/{id}?output_format={format}"))
                    .multipart(form),
                "speech conversion",
            )
        } else {
            let payload = speech_payload(self, request)?;
            (
                self.post(&format!("text-to-speech/{id}?output_format={format}"))
                    .json(&payload),
                "speech synthesis",
            )
        };
        let response = http::send(
            crate::provider_call::attach(builder, headers)?,
            Provider::ElevenLabs,
            operation,
            &[self.api_key()],
        )
        .await?;
        read_audio(self, response, operation)
            .await
            .map(crate::Submission::Complete)
    }
}

/// Validates audio before dropping response metadata and returns only caller-owned bytes.
async fn read_audio(
    client: &ElevenLabsClient,
    response: reqwest::Response,
    operation: &'static str,
) -> Result<TtsResponse, RathError> {
    let request_id = http::request_id(&response, &[client.api_key()]);
    let mime_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("audio/mpeg")
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let data = http::read_checked(
        response,
        Provider::ElevenLabs,
        operation,
        &[client.api_key()],
        |bytes| {
            if bytes.is_empty() || !crate::audio::voice::valid_audio_mime(&mime_type) {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "invalid speech audio response",
                ));
            }
            Ok(())
        },
    )
    .await?;
    let mut result = TtsResponse::new(mime_type, data).with_provider(Provider::ElevenLabs);
    result.provider_request_id = request_id;
    Ok(result)
}

/// Applies supported typed synthesis controls; unsupported controls never disappear silently.
fn speech_payload(
    client: &ElevenLabsClient,
    request: &TtsRequest,
) -> Result<Map<String, Value>, RathError> {
    if request.text_input()?.trim().is_empty() {
        return Err(invalid("speech input must not be blank"));
    }
    if request.instructions.is_some() || request.language().is_some() {
        return Err(unsupported(
            "explicit language or instructions; use native text/audio tags where supported",
        ));
    }
    let mut payload = client.config(request.provider_config.as_ref())?;
    if let Some(speed) = request.settings().speed() {
        request.check_native(client.provider_config.as_ref(), "/voice_settings/speed")?;
        if client.url.contract_model() == "eleven_v3" || !(0.7..=1.2).contains(&speed) {
            return Err(unsupported("requested speech speed"));
        }
        super::speech::set_field(&mut payload, "voice_settings", "speed", json!(speed))?;
    }
    payload.insert("text".into(), json!(request.text_input()?));
    payload.insert("model_id".into(), json!(client.url.model()));
    Ok(payload)
}

fn conversion_model(model: &str) -> bool {
    matches!(
        model,
        "eleven_multilingual_sts_v2" | "eleven_english_sts_v2"
    )
}

/// Validate conversion-only media and native multipart fields without constructing the form.
fn conversion_config(
    client: &ElevenLabsClient,
    request: &TtsRequest,
) -> Result<Map<String, Value>, RathError> {
    let SpeechInput::SpeechToSpeech {
        audio: audio @ (AudioData::Base64 { .. } | AudioData::Bytes { .. }),
    } = request.input()
    else {
        return Err(unsupported(
            "ElevenLabs voice conversion requires inline audio",
        ));
    };
    if request.instructions().is_some()
        || request.language().is_some()
        || request.settings().speed().is_some()
    {
        return Err(unsupported(
            "explicit language, instructions or speed for voice conversion",
        ));
    }
    crate::core::media::audio(audio, true)?;
    let mut config = client.config(request.provider_config())?;
    for key in config.keys() {
        if !matches!(
            key.as_str(),
            "voice_settings"
                | "seed"
                | "remove_background_noise"
                | "file_format"
                | "voice_changer_mode"
        ) {
            return Err(invalid(&format!(
                "unsupported native ElevenLabs voice conversion field {key}",
            )));
        }
    }
    config.insert("model_id".into(), json!(client.url.model()));
    Ok(config)
}

/// Encode the checked source recording and operation-local native controls as multipart.
fn conversion_form(client: &ElevenLabsClient, request: &TtsRequest) -> Result<Form, RathError> {
    let config = conversion_config(client, request)?;
    let SpeechInput::SpeechToSpeech { audio } = request.input() else {
        return Err(unsupported(
            "ElevenLabs voice conversion requires inline audio",
        ));
    };
    let (mime_type, bytes) = audio.inline_bytes()?;
    let part = Part::bytes(bytes.into_owned())
        .file_name("source")
        .mime_str(mime_type)
        .map_err(|_| invalid("invalid source audio MIME type"))?;
    let mut form = Form::new().part("audio", part);
    for (key, value) in config {
        if !value.is_null() {
            form = form.text(
                key,
                value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string()),
            );
        }
    }
    Ok(form)
}

fn validate_tts_model(model: &str) -> Result<(), RathError> {
    match model {
        "eleven_multilingual_v2" | "eleven_v3" | "eleven_turbo_v2_5" => Ok(()),
        model if conversion_model(model) => Ok(()),
        _ => Err(unsupported("speech model")),
    }
}

/// Restricts path-bound IDs so they cannot alter the authenticated request destination.
fn validate_id(id: &str) -> Result<(), RathError> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    {
        return Err(invalid("invalid ElevenLabs voice identifier"));
    }
    Ok(())
}

/// Returns an identity only after validating its wire shape; preserves evidence on failure.
fn decode_voice(raw: &Value) -> Result<Voice, RathError> {
    let id = raw["voice_id"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| RathError::invalid("missing voice_id", raw))?;
    validate_id(id).map_err(|_| RathError::invalid("invalid voice_id", raw))?;
    Ok(Voice::id(SCOPE, id))
}

fn unsupported(capability: &str) -> RathError {
    RathError::unsupported(Provider::ElevenLabs, capability)
}
