//! OpenRouter's buffered media endpoints and model-bound request settings.

mod stt;
pub(crate) use stt::new_stt_client;

use super::{DEFAULT_API_KEY_ENV, DEFAULT_BASE_URL};
use crate::audio::generation::{AudioData, AudioResponse};
use crate::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use crate::audio::tts::{TtsBackend, TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::core::error::http;
use crate::images::{
    ImageBackend, ImageClient, ImageData, ImageOptions, ImageRequest, ImageResponse,
};
use crate::llm::{configured_base_url, required_api_key};
use crate::{ErrorKind, ModelUrl, Provider, RathError, Submission, providers::speech};
use crate::{images::ImagePlan, registry::InputFields};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

const IMAGE: &str = "image generation";

struct OpenRouterMediaClient<M: ?Sized> {
    translator: Arc<M>,
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    model: String,
    provider_config: Option<Value>,
}

/// Builds a model-bound image client without looking up or invoking the model.
pub(crate) fn new_image_client(
    url: &ModelUrl,
    options: ImageOptions,
) -> Result<ImageClient, RathError> {
    let binding = url.protocol_binding.clone();
    OpenRouterMediaClient::new(
        url,
        "images",
        options.provider_config,
        options.translator.unwrap_or_else(|| {
            Arc::new(
                move |_: &str, plan: &ImagePlan<'_>, fields: &mut InputFields| {
                    translate_image(
                        binding.as_ref().and_then(|b| b.parameters.image.as_ref()),
                        plan,
                        fields,
                    )
                },
            )
        }),
    )
    .map(ImageClient::from_backend)
}

/// Builds a model-bound client for the buffered OpenRouter speech endpoint.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    reject_binary_projection(options.translator.as_deref())?;
    OpenRouterMediaClient::new(
        url,
        "audio/speech",
        options.provider_config,
        options.translator.unwrap_or_else(|| {
            Arc::new(NativeSpeech {
                binding: url.protocol_binding.clone(),
            })
        }),
    )
    .map(TtsClient::from_backend)
}

/// Retains the native speech policy with the selected translator, including its voice identity scope.
struct NativeSpeech {
    binding: Option<Arc<crate::catalog::ProtocolBinding>>,
}
impl crate::registry::Translator<TtsRequest> for NativeSpeech {
    fn translate(
        &self,
        _model: &str,
        request: &TtsRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        speech::openrouter(
            self.binding
                .as_ref()
                .and_then(|binding| binding.parameters.speech.as_ref()),
            request,
            fields,
        )
    }
    fn voice_scope(&self) -> Option<&str> {
        self.binding
            .as_ref()?
            .parameters
            .speech
            .as_ref()?
            .voice_scope
            .as_deref()
    }
}

/// Binds a Seed Audio sound-effect model to the buffered speech endpoint.
pub(crate) fn new_sound_client(
    url: &ModelUrl,
    options: SoundOptions,
) -> Result<SoundClient, RathError> {
    reject_binary_projection(options.translator.as_deref())?;
    let binding = url.protocol_binding.clone();
    if options.translator.is_none()
        && binding
            .as_ref()
            .and_then(|b| b.parameters.sound.as_ref())
            .is_none()
    {
        return Err(RathError::unsupported(Provider::OpenRouter, "sound model"));
    }
    OpenRouterMediaClient::new(
        url,
        "audio/speech",
        options.provider_config,
        options.translator.unwrap_or_else(|| {
            Arc::new(
                move |_: &str, request: &SoundRequest, fields: &mut InputFields| {
                    let mapping = binding
                        .as_ref()
                        .and_then(|b| b.parameters.sound.as_ref())
                        .ok_or_else(|| {
                            RathError::unsupported(Provider::OpenRouter, "sound mapping")
                        })?;
                    mapped_sound(mapping, request, fields)
                },
            )
        }),
    )
    .map(SoundClient::from_backend)
}

/// Buffered audio is a binary HTTP response and cannot supply a JSON field projection.
fn reject_binary_projection<R>(
    translator: Option<&dyn crate::registry::Translator<R>>,
) -> Result<(), RathError> {
    if translator
        .and_then(|mapper| mapper.file_result())
        .is_some_and(|result| !matches!(result, crate::registry::FileResult::ProviderDefault))
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "JSON file projection for buffered audio",
        ));
    }
    Ok(())
}

impl<M: ?Sized> OpenRouterMediaClient<M> {
    /// Binds an immutable media endpoint and denies redirects and automatic retry.
    fn new(
        url: &ModelUrl,
        path: &str,
        provider_config: Option<Value>,
        translator: Arc<M>,
    ) -> Result<Self, RathError> {
        crate::registry::prepare::native(provider_config.as_ref())?;
        let base_url = configured_base_url(url, DEFAULT_BASE_URL);
        if base_url.contains('?') {
            return Err(RathError::new(
                ErrorKind::InvalidUrl,
                "OpenRouter media base_url must not contain a query",
            ));
        }
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|error| {
                http::transport(Provider::OpenRouter, "media construction", error, &[])
            })?;
        Ok(Self {
            translator,
            http,
            api_key: required_api_key(url, DEFAULT_API_KEY_ENV)?,
            endpoint: format!("{}/{path}", base_url.trim_end_matches('/')),
            model: url.model.clone(),
            provider_config,
        })
    }

    /// Merges translated arguments before binding the model to the request envelope.
    fn translated<R>(
        &self,
        request: &R,
        overrides: Option<&Value>,
        operation: &'static str,
        validation_only: bool,
    ) -> Result<Value, RathError>
    where
        M: crate::registry::Translator<R>,
    {
        let mut fields = crate::registry::translation::fields_with_mode(
            self.translator.as_ref(),
            &self.model,
            request,
            self.provider_config.as_ref(),
            overrides,
            validation_only,
        )
        .map_err(|e| {
            let error = if e.provider() == Some(&Provider::OpenRouter) && e.operation().is_some() {
                e
            } else {
                e.with_context(Provider::OpenRouter, operation)
            };
            error.sanitized(&[&self.api_key])
        })?;
        fields.insert("model".into(), json!(self.model));
        Ok(Value::Object(fields))
    }

    /// Applies the credential and any per-call headers to the bound media endpoint.
    fn post(
        &self,
        payload: &Value,
        headers: &::http::HeaderMap,
        operation: &'static str,
    ) -> Result<reqwest::RequestBuilder, RathError> {
        crate::provider_call::attach(
            self.http
                .post(&self.endpoint)
                .bearer_auth(&self.api_key)
                .json(payload),
            headers,
        )
        .map_err(|error| {
            error
                .with_context(Provider::OpenRouter, operation)
                .sanitized(&[&self.api_key])
        })
    }
}

/// Checks the declared limits and native conflicts before encoding image references.
fn validate_image_mapping(
    mapping: &crate::catalog::NativeImageMapping,
    fields: &InputFields,
    request: &ImageRequest,
    count: usize,
) -> Result<(), RathError> {
    mapping.limits.check(request, count)?;
    let native = |key: &str| fields.get_native(key).is_some();
    if count > 0 && native("input_references") {
        return Err(RathError::new(
            ErrorKind::Validation,
            "references conflict with native input_references",
        ));
    }
    let settings = request.settings();
    for (specified, key) in [
        (
            settings.count().is_some(),
            mapping.count_field.as_deref().unwrap_or("n"),
        ),
        (
            settings.format().is_some(),
            mapping.format_field.as_deref().unwrap_or("output_format"),
        ),
        (
            settings.canvas().is_some() || settings.resolution().is_some(),
            "size",
        ),
        (settings.canvas().is_some(), "aspect_ratio"),
        (
            matches!(settings.canvas(), Some(crate::images::Canvas::Exact { .. }))
                || settings.resolution().is_some(),
            "resolution",
        ),
    ] {
        if specified && native(key) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("portable image settings conflict with native {key}"),
            ));
        }
    }
    mapping.apply(settings, &mut InputFields::new(None, None)?)
}

impl ImageBackend for OpenRouterMediaClient<crate::registry::translation::ImageMapping> {
    fn validate_plan(&self, request: &ImageRequest, count: usize) -> Result<(), RathError> {
        self.translated(
            &ImagePlan::new(request, count),
            request.provider_config(),
            IMAGE,
            true,
        )
        .map(drop)
    }

    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.generate_image_with_headers(request, &::http::HeaderMap::new())
            .await
    }

    /// Encodes the complete image plan and reads the charge from the raw response.
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        let payload = self.translated(
            &ImagePlan::Complete(request),
            request.provider_config(),
            IMAGE,
            false,
        )?;
        http::mapped_generation_raw(
            self.post(&payload, headers, IMAGE)?,
            Provider::OpenRouter,
            IMAGE,
            &[&self.api_key],
            |raw, wire| {
                let mut output = decode_images(raw, &self.api_key, self.translator.file_result())?
                    .checked(request.settings())?;
                output.provider_cost = super::usage::cost(wire)?;
                Ok(output)
            },
        )
        .await
    }
}

impl OpenRouterMediaClient<dyn crate::registry::Translator<TtsRequest>> {
    /// Builds the model-bound speech payload for offline validation and submission.
    fn speech_payload(&self, request: &TtsRequest) -> Result<Value, RathError> {
        speech::validate_translated_input(
            Provider::OpenRouter,
            &self.model,
            self.translator.voice_scope(),
            request,
        )
        .map_err(|e| {
            e.with_context(Provider::OpenRouter, speech::OPERATION)
                .sanitized(&[&self.api_key])
        })?;
        let payload =
            self.translated(request, request.provider_config(), speech::OPERATION, false)?;
        speech::validate_buffered(&payload)?;
        Ok(payload)
    }
}

impl TtsBackend for OpenRouterMediaClient<dyn crate::registry::Translator<TtsRequest>> {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.speech_payload(request).map(drop)
    }
    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

    /// Sends the bound speech payload and reads one buffered audio result.
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<TtsResponse>, RathError> {
        let payload = self.speech_payload(request)?;
        let response = http::send(
            self.post(&payload, headers, speech::OPERATION)?,
            Provider::OpenRouter,
            speech::OPERATION,
            &[&self.api_key],
        )
        .await?;
        speech::read_audio(
            response,
            Provider::OpenRouter,
            &self.api_key,
            payload["response_format"].as_str(),
        )
        .await
    }
}

/// Encodes a sound-only cue for Seed. Bracketed text directs effects in the speech API.
fn mapped_sound(
    mapping: &crate::catalog::NativeSoundMapping,
    request: &SoundRequest,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let payload = mapping.fields(Provider::OpenRouter, request, fields)?;
    if payload.get("response_format").is_some_and(|v| {
        !v.as_str()
            .is_some_and(|label| mapping.encodings.iter().any(|encoding| encoding == label))
    }) {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "requested sound encoding",
        ));
    }
    if payload.get("stream_format").is_some_and(|v| v != "audio")
        || payload
            .get("separate_tracks")
            .is_some_and(|v| v != false && !v.is_null())
        || payload
            .get("timestamp_granularities")
            .is_some_and(|v| !v.is_null())
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "sound output other than one audio track",
        ));
    }
    fields.extend(payload)
}

impl OpenRouterMediaClient<dyn crate::registry::Translator<SoundRequest>> {
    /// Preserves buffered response decoding when an application maps sound inputs.
    fn sound_payload(&self, request: &SoundRequest) -> Result<Value, RathError> {
        let payload = self.translated(
            request,
            request.provider_config.as_ref(),
            "sound generation",
            false,
        )?;
        speech::validate_buffered(&payload)?;
        Ok(payload)
    }
}

impl SoundBackend for OpenRouterMediaClient<dyn crate::registry::Translator<SoundRequest>> {
    fn validate(&self, request: &SoundRequest) -> Result<(), RathError> {
        self.sound_payload(request).map(drop)
    }

    async fn submit(&self, request: &SoundRequest) -> Result<Submission<AudioResponse>, RathError> {
        SoundBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

    /// Decodes the buffered effect while retaining the provider request ID.
    async fn submit_with_headers(
        &self,
        request: &SoundRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, RathError> {
        let operation = "sound generation";
        let payload = self.sound_payload(request)?;
        let response = http::send(
            self.post(&payload, headers, operation)?,
            Provider::OpenRouter,
            operation,
            &[&self.api_key],
        )
        .await?;
        let request_id = http::request_id(&response, &[&self.api_key]);
        let (mime, bytes) = speech::read_buffered_audio(
            response,
            Provider::OpenRouter,
            operation,
            &self.api_key,
            payload["response_format"].as_str(),
        )
        .await?;
        let audio = AudioData::Base64 {
            mime_type: mime
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase(),
            data: STANDARD.encode(bytes),
        };
        let mut output = AudioResponse::new(audio).with_provider(Provider::OpenRouter);
        output.provider_request_id = request_id;
        Ok(Submission::Complete(output))
    }
}

/// Applies typed inputs above the caller's native image settings.
fn translate_image(
    mapping: Option<&crate::catalog::NativeImageMapping>,
    plan: &ImagePlan<'_>,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let (request, count) = plan.parts();
    if request.prompt().trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "image prompt must not be blank",
        ));
    }
    if request.masked_edit().is_some() {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "binary masked image editing",
        ));
    }
    if count > 0 || !request.settings().is_empty() {
        let mapping = mapping.ok_or_else(|| {
            RathError::unsupported(
                Provider::OpenRouter,
                "portable image controls for this model",
            )
        })?;
        validate_image_mapping(mapping, fields, request, count)?;
    }
    if fields.validation_only() || matches!(plan, ImagePlan::Pending { .. }) {
        return Ok(());
    }
    fields.take_native("prompt");
    fields.insert("prompt", json!(request.prompt()))?;
    if let Some(size) = request.size() {
        let key = mapping
            .and_then(|mapping| mapping.legacy_size_field.as_deref())
            .unwrap_or("size");
        fields.take_native(key);
        fields.insert(key, json!(size))?;
    }
    if let Some(mapping) = mapping {
        mapping.apply(request.settings(), fields)?;
    }
    if !request.references().is_empty() {
        fields.insert(
            "input_references",
            Value::Array(
                request
                    .references()
                    .iter()
                    .map(|reference| {
                        crate::images::translator::openrouter_reference(reference.reference_uri())
                    })
                    .collect(),
            ),
        )?;
    }
    Ok(())
}

/// Produces typed images and retains native metadata without a second copy of the encoded bytes.
fn decode_images(
    mut raw: Value,
    api_key: &str,
    projection: Option<&crate::registry::FileResult>,
) -> Result<ImageResponse, RathError> {
    if let Some(projection) = projection
        && let Some(files) = projection.project(&raw, "image/", "image/png", api_key)?
    {
        let images = files
            .into_iter()
            .map(|file| match file {
                crate::core::media::File::Url(url) => ImageData::Url {
                    url: url.to_owned(),
                },
                crate::core::media::File::Inline { mime, data } => ImageData::Base64 {
                    mime_type: mime.to_owned(),
                    data: data.to_owned(),
                },
            })
            .collect();
        let mut output = ImageResponse::new(images).with_provider(Provider::OpenRouter);
        output.usage = super::reported_tokens(&raw)?;
        output.provider_model = raw["model"].as_str().map(str::to_owned);
        return Ok(output.with_raw_metadata(raw));
    }
    let items = raw["data"]
        .as_array()
        .filter(|data| !data.is_empty())
        .ok_or_else(|| RathError::invalid("missing OpenRouter image data", &raw))?;
    let images = items
        .iter()
        .map(|item| {
            decode_image(item, api_key).map_err(|message| RathError::invalid(message, &raw))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(items) = raw["data"].as_array_mut() {
        for item in items.iter_mut().filter_map(Value::as_object_mut) {
            item.remove("b64_json");
        }
    }
    let mut output = ImageResponse::new(images).with_provider(Provider::OpenRouter);
    output.usage = super::reported_tokens(&raw)?;
    output.provider_model = raw["model"].as_str().map(str::to_owned);
    Ok(output.with_raw_metadata(raw))
}

/// Reads a signed location or a complete encoded file from a response entry.
fn decode_image(item: &Value, api_key: &str) -> Result<ImageData, &'static str> {
    if let Some(value) = item.get("url").filter(|value| !value.is_null()) {
        let url = value.as_str().ok_or("invalid OpenRouter image URL")?;
        let parsed = reqwest::Url::parse(url).map_err(|_| "invalid OpenRouter image URL")?;
        if !matches!(parsed.scheme(), "http" | "https")
            || parsed.host_str().is_none()
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.fragment().is_some()
            || url.chars().any(char::is_whitespace)
            || (!api_key.is_empty() && url.contains(api_key))
        {
            return Err("invalid OpenRouter image URL");
        }
        return Ok(ImageData::Url { url: url.into() });
    }
    let data = item["b64_json"]
        .as_str()
        .filter(|data| !data.is_empty())
        .ok_or("missing OpenRouter image URL or base64")?;
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| "invalid OpenRouter image base64")?;
    let mime_type = match item.get("media_type").filter(|value| !value.is_null()) {
        Some(value) => value.as_str().filter(|mime| {
            mime.strip_prefix("image/").is_some_and(|subtype| {
                !subtype.is_empty()
                    && subtype
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-+.".contains(&b))
            })
        }),
        None => image_mime(&bytes),
    }
    .ok_or("unknown OpenRouter image MIME type")?;
    if matches!(mime_type, "image/png" | "image/jpeg" | "image/webp")
        && image_mime(&bytes) != Some(mime_type)
    {
        return Err("OpenRouter image bytes do not match their MIME type");
    }
    Ok(ImageData::Base64 {
        mime_type: mime_type.into(),
        data: data.into(),
    })
}

/// Recovers the format of a PNG, JPEG or WebP file when the provider omits its MIME type.
fn image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some("image/webp")
    } else {
        None
    }
}

#[cfg(test)]
#[path = "tests/media.rs"]
mod tests;
