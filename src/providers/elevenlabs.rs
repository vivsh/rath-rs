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
use crate::catalog::{
    VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping, VoiceDesignResult, VoiceSampleEncoding,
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
    let mapping = url
        .protocol_binding()
        .ok_or_else(|| unsupported("voice design mapping"))?
        .voice_design()?;
    if !matches!(mapping.result, VoiceDesignResult::Previews { .. }) {
        return Err(unsupported("voice design result protocol"));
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
    let mapping = url
        .protocol_binding()
        .ok_or_else(|| unsupported("voice cloning mapping"))?
        .voice_clone()?;
    if mapping.sample_encoding != VoiceSampleEncoding::Multipart
        || !matches!(mapping.result, VoiceCloneResult::Id { .. })
        || mapping.transcript_field.is_some()
        || mapping.preview.is_some()
    {
        return Err(unsupported("voice cloning transport contract"));
    }
    Ok(VoiceCloneClient::from_backend(build(
        url,
        options.provider_config,
    )?))
}

/// Constructs a verified native speech model adapter.
pub(crate) fn new_tts(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    speech_mapping(url)?;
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
    fn design_mapping(&self) -> Result<&VoiceDesignMapping, RathError> {
        self.url
            .protocol_binding()
            .ok_or_else(|| unsupported("voice design mapping"))?
            .voice_design()
    }
    fn clone_mapping(&self) -> Result<&VoiceCloneMapping, RathError> {
        self.url
            .protocol_binding()
            .ok_or_else(|| unsupported("voice cloning mapping"))?
            .voice_clone()
    }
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

impl VoiceCloneBackend for ElevenLabsClient {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        let mapping = self.clone_mapping()?;
        mapping.validate_request(self.provider_config.as_ref(), request)?;
        if [
            self.provider_config.as_ref(),
            request.provider_config.as_ref(),
        ]
        .into_iter()
        .flatten()
        .any(|config| {
            config.get(&mapping.sample_field).is_some()
                || config.get(format!("{}[]", mapping.sample_field)).is_some()
        }) {
            return Err(invalid("reference files must be supplied through samples"));
        }
        Ok(())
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
        let mapping = self.clone_mapping()?;
        let VoiceCloneResult::Id { field } = &mapping.result else {
            return Err(unsupported("clone result"));
        };
        let form = clone_form(self, request)?;
        http::mapped(
            crate::provider_call::attach(self.post("voices/add").multipart(form), headers)?, Provider::ElevenLabs,
            "voice cloning; remote resource may be created", &[self.api_key()], |raw| {
                match raw["requires_verification"].as_bool() {
                    Some(false) => decode_voice(&raw,field,&mapping.scope),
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
    let mapping = client.clone_mapping()?;
    let (config, _) = mapping.fields(client.provider_config.as_ref(), request)?;
    let mut form = Form::new();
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
        form = form.part(mapping.sample_field.clone(), file);
    }
    Ok(form)
}

impl VoiceDesignBackend for ElevenLabsClient {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        self.design_mapping()?.validate_request(request)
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
    fn speech_target<'a>(
        &'a self,
        request: &'a TtsRequest,
    ) -> Result<(&'a str, &'a str), RathError> {
        let voice = request
            .voice
            .as_ref()
            .ok_or_else(|| invalid("ElevenLabs requires a voice"))?;
        let mapping = speech_mapping(&self.url)?;
        voice.validate(mapping.voice_scope.as_deref().unwrap_or(SCOPE))?;
        let VoiceData::Id(id) = &voice.data else {
            return Err(unsupported("selected voice representation"));
        };
        validate_id(id)?;

        let format = if let Some(format) = request.settings().format() {
            request.check_native(self.provider_config.as_ref(), "/output_format")?;
            mapping
                .query_formats
                .iter()
                .find(|(encoding, _)| *encoding == format)
                .map(|(_, label)| label.as_str())
                .ok_or_else(|| unsupported("portable speech encoding"))?
        } else {
            request
                .format
                .as_deref()
                .or(mapping.default_format.as_deref())
                .ok_or_else(|| unsupported("missing output format"))?
        };
        if !mapping.legacy_formats.iter().any(|label| label == format)
            || !format
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            || format.is_empty()
        {
            return Err(unsupported("selected output format"));
        }
        Ok((id, format))
    }
}
impl TtsBackend for ElevenLabsClient {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.speech_target(request)?;
        if speech_mapping(&self.url)?.conversion {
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
        let (builder, operation) = if speech_mapping(&self.url)?.conversion {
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
    let mapping = speech_mapping(&client.url)?;
    mapping
        .controls
        .check_native(client.provider_config.as_ref(), request)?;
    if let Some(speed) = request.settings().speed() {
        let speed_mapping = mapping
            .controls
            .speed
            .as_ref()
            .filter(|mapping| mapping.range.contains(&speed))
            .ok_or_else(|| unsupported("requested speech speed"))?;
        let native = Value::Object(std::mem::take(&mut payload));
        let mut fields = crate::registry::InputFields::new(Some(&native), None)?;
        fields.insert_path(&speed_mapping.field, json!(speed))?;
        payload = fields.finish()?;
    }
    payload.insert("text".into(), json!(request.text_input()?));
    payload.insert("model_id".into(), json!(client.url.model()));
    Ok(payload)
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
fn decode_voice(
    raw: &Value,
    field: &crate::registry::FieldPath,
    scope: &str,
) -> Result<Voice, RathError> {
    let id = field
        .read(raw)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| RathError::invalid("missing voice_id", raw))?;
    validate_id(id).map_err(|_| RathError::invalid("invalid voice_id", raw))?;
    Ok(Voice::id(scope, id))
}

fn unsupported(capability: &str) -> RathError {
    RathError::unsupported(Provider::ElevenLabs, capability)
}

fn speech_mapping(url: &ModelUrl) -> Result<&crate::catalog::NativeSpeechMapping, RathError> {
    url.protocol_binding()
        .and_then(|b| b.parameters.speech.as_ref())
        .ok_or_else(|| unsupported("speech model"))
}
