//! OpenRouter's buffered media endpoints and model-bound request settings.

use super::{DEFAULT_API_KEY_ENV, DEFAULT_BASE_URL};
use crate::audio::generation::{AudioData, AudioResponse};
use crate::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use crate::audio::tts::{TtsBackend, TtsClient, TtsOptions, TtsRequest, TtsResponse};
use crate::core::error::http;
use crate::images::{
    ImageBackend, ImageClient, ImageData, ImageOptions, ImageRequest, ImageResponse,
};
use crate::llm::{configured_base_url, native_defaults, required_api_key};
use crate::{ErrorKind, ModelUrl, Provider, RathError, Submission, providers::speech};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::time::Duration;

const IMAGE: &str = "image generation";
const QWEN_RATIOS: &[&str] = &[
    "1:1", "1:2", "1:4", "2:1", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "9:16", "16:9",
];

struct OpenRouterMediaClient {
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    model: String,
    compatibility_model: Option<String>,
    provider_config: Option<Value>,
}

/// Builds a model-bound image client without looking up or invoking the model.
pub(crate) fn new_image_client(
    url: &ModelUrl,
    options: ImageOptions,
) -> Result<ImageClient, RathError> {
    OpenRouterMediaClient::new(url, "images", options.provider_config)
        .map(ImageClient::from_backend)
}

/// Builds a model-bound client for the buffered OpenRouter speech endpoint.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    OpenRouterMediaClient::new(url, "audio/speech", options.provider_config)
        .map(TtsClient::from_backend)
}

/// Binds a Seed Audio sound-effect model to the buffered speech endpoint.
pub(crate) fn new_sound_client(
    url: &ModelUrl,
    options: SoundOptions,
) -> Result<SoundClient, RathError> {
    if url.contract_model() != "bytedance-seed/seed-audio-1-5" {
        return Err(RathError::unsupported(Provider::OpenRouter, "sound model"));
    }
    OpenRouterMediaClient::new(url, "audio/speech", options.provider_config)
        .map(SoundClient::from_backend)
}

impl OpenRouterMediaClient {
    /// Binds an immutable media endpoint and denies redirects and automatic retry.
    fn new(url: &ModelUrl, path: &str, provider_config: Option<Value>) -> Result<Self, RathError> {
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
            http,
            api_key: required_api_key(url, DEFAULT_API_KEY_ENV)?,
            endpoint: format!("{}/{path}", base_url.trim_end_matches('/')),
            model: url.model.clone(),
            compatibility_model: url.compatibility_model.clone(),
            provider_config,
        })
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

impl ImageBackend for OpenRouterMediaClient {
    fn validate_plan(&self, request: &ImageRequest, count: usize) -> Result<(), RathError> {
        crate::registry::prepare::native(request.provider_config()).map_err(|error| {
            error
                .with_context(Provider::OpenRouter, IMAGE)
                .sanitized(&[&self.api_key])
        })?;
        if request.prompt().trim().is_empty() {
            return Err(
                RathError::new(ErrorKind::Validation, "image prompt must not be blank")
                    .with_context(Provider::OpenRouter, IMAGE),
            );
        }
        if request.masked_edit().is_some() {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "binary masked image editing",
            ));
        }
        if count == 0 && request.settings().is_empty() {
            return Ok(());
        }
        let contract = self.compatibility_model.as_deref().unwrap_or(&self.model);
        if contract != "qwen/qwen-image-3-pro" {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "portable image controls for this model",
            ));
        }
        let native = |key: &str| {
            [self.provider_config.as_ref(), request.provider_config()]
                .into_iter()
                .flatten()
                .any(|config| config.get(key).is_some())
        };
        if count > 3 {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "more than three Qwen Image 3 Pro references",
            ));
        }
        if count > 0 && native("input_references") {
            return Err(RathError::new(
                ErrorKind::Validation,
                "references conflict with native input_references",
            ));
        }
        let settings = request.settings();
        if settings.count().is_some_and(|n| n > 6) {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "more than six Qwen Image 3 Pro outputs",
            ));
        }
        if settings
            .format()
            .is_some_and(|f| f != crate::images::ImageFormat::Png)
        {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "Qwen Image 3 Pro output other than PNG",
            ));
        }
        for (specified, key) in [
            (settings.count().is_some(), "n"),
            (settings.format().is_some(), "output_format"),
            (settings.canvas().is_some(), "size"),
            (settings.canvas().is_some(), "aspect_ratio"),
            (
                matches!(settings.canvas(), Some(crate::images::Canvas::Exact { .. })),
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
        if let Some(canvas @ crate::images::Canvas::AspectRatio { .. }) = settings.canvas()
            && canvas.ratio_label(QWEN_RATIOS).is_none()
        {
            return Err(RathError::unsupported(
                Provider::OpenRouter,
                "requested Qwen Image 3 Pro aspect ratio",
            ));
        }
        if let Some(crate::images::Canvas::Exact { width, height }) = settings.canvas() {
            let pixels = u64::from(width) * u64::from(height);
            if !(262_144..=4_194_304).contains(&pixels)
                || u64::from(width.max(height)) > 8 * u64::from(width.min(height))
            {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "Qwen Image 3 Pro requires 262144 to 4194304 pixels and an aspect ratio within 8:1",
                ));
            }
        }
        Ok(())
    }
    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.generate_image_with_headers(request, &::http::HeaderMap::new())
            .await
    }

    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        let payload = image_payload(&self.model, self.provider_config.as_ref(), request).map_err(
            |error| {
                error
                    .with_context(Provider::OpenRouter, IMAGE)
                    .sanitized(&[&self.api_key])
            },
        )?;
        http::mapped_generation_raw(
            self.post(&payload, headers, IMAGE)?,
            Provider::OpenRouter,
            IMAGE,
            &[&self.api_key],
            |raw, wire| {
                let mut output = decode_images(raw, &self.api_key)?.checked(request.settings())?;
                output.provider_cost = super::usage::cost(wire)?;
                Ok(output)
            },
        )
        .await
    }
}

impl OpenRouterMediaClient {
    /// Builds the model-bound speech payload for offline validation and submission.
    fn speech_payload(&self, request: &TtsRequest) -> Result<Value, RathError> {
        speech::payload(
            Provider::OpenRouter,
            &self.model,
            self.compatibility_model.as_deref().unwrap_or(&self.model),
            &format!("openrouter/{}", self.model),
            self.provider_config.as_ref(),
            request,
        )
        .map_err(|error| {
            error
                .with_context(Provider::OpenRouter, speech::OPERATION)
                .sanitized(&[&self.api_key])
        })
    }
}

impl TtsBackend for OpenRouterMediaClient {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.speech_payload(request).map(drop)
    }
    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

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
fn seed_sound_payload(
    model: &str,
    defaults: Option<&Value>,
    request: &SoundRequest,
) -> Result<Value, RathError> {
    crate::registry::prepare::native(request.provider_config.as_ref())?;
    let brief = request.prompt.trim();
    if brief.is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "sound prompt must not be blank",
        ));
    }
    if request
        .settings()
        .duration_seconds()
        .or(request.duration_seconds)
        .is_some()
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "Seed Audio target duration",
        ));
    }
    if request.settings().looped().or(request.looped) == Some(true) {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "seamless Seed Audio loops",
        ));
    }
    let cue = if brief.starts_with('[') && brief.ends_with(']') {
        brief.to_owned()
    } else {
        format!("[{brief}]")
    };
    let payload = native_defaults(
        native_defaults(
            json!({"model":model,"input":cue}),
            request.provider_config.as_ref(),
        ),
        defaults,
    );
    if payload
        .get("response_format")
        .is_some_and(|v| !matches!(v.as_str(), Some("mp3" | "pcm")))
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "Seed Audio encoding other than MP3 or PCM",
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
            "Seed Audio output other than one audio track",
        ));
    }
    Ok(payload)
}

impl SoundBackend for OpenRouterMediaClient {
    fn validate(&self, request: &SoundRequest) -> Result<(), RathError> {
        seed_sound_payload(&self.model, self.provider_config.as_ref(), request).map(drop)
    }

    async fn submit(&self, request: &SoundRequest) -> Result<Submission<AudioResponse>, RathError> {
        SoundBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }

    async fn submit_with_headers(
        &self,
        request: &SoundRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, RathError> {
        let operation = "sound generation";
        let payload = seed_sound_payload(&self.model, self.provider_config.as_ref(), request)?;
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
fn image_payload(
    model: &str,
    defaults: Option<&Value>,
    request: &ImageRequest,
) -> Result<Value, RathError> {
    crate::registry::prepare::native(request.provider_config())?;
    if request.prompt().trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "image prompt must not be blank",
        ));
    }
    let mut payload = native_defaults(
        native_defaults(
            json!({"model": model, "prompt": request.prompt()}),
            request.provider_config(),
        ),
        defaults,
    );
    if let Some(size) = request.size() {
        payload["size"] = json!(size);
    }
    if let Some(crate::images::Canvas::Exact { width, height }) = request.settings().canvas() {
        payload["size"] = json!(format!("{width}x{height}"));
    }
    if let Some(ratio) = request
        .settings()
        .canvas()
        .and_then(|c| c.ratio_label(QWEN_RATIOS))
    {
        payload["aspect_ratio"] = json!(ratio);
    }
    if let Some(count) = request.settings().count() {
        payload["n"] = json!(count);
    }
    if !request.references().is_empty() {
        payload["input_references"] = Value::Array(request.references().iter().map(|reference|
            json!({"type":"image_url","image_url":{"url":reference.reference_uri()}})
        ).collect());
    }
    Ok(payload)
}

/// Produces typed images and retains native metadata without a second copy of the encoded bytes.
fn decode_images(mut raw: Value, api_key: &str) -> Result<ImageResponse, RathError> {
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
