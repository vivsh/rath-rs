//! OpenRouter's buffered media endpoints and model-bound request settings.

use super::{DEFAULT_API_KEY_ENV, DEFAULT_BASE_URL};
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

struct OpenRouterMediaClient {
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
    OpenRouterMediaClient::new(url, "images", options.provider_config)
        .map(ImageClient::from_backend)
}

/// Builds a model-bound client for the buffered OpenRouter speech endpoint.
pub(crate) fn new_tts_client(url: &ModelUrl, options: TtsOptions) -> Result<TtsClient, RathError> {
    OpenRouterMediaClient::new(url, "audio/speech", options.provider_config)
        .map(TtsClient::from_backend)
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
        http::mapped(
            self.post(&payload, headers, IMAGE)?,
            Provider::OpenRouter,
            IMAGE,
            &[&self.api_key],
            |raw| decode_images(raw, &self.api_key),
        )
        .await
    }
}

impl TtsBackend for OpenRouterMediaClient {
    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        self.submit_with_headers(request, &::http::HeaderMap::new())
            .await
    }

    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<TtsResponse>, RathError> {
        let payload = speech::payload(
            Provider::OpenRouter,
            &self.model,
            &format!("openrouter/{}", self.model),
            self.provider_config.as_ref(),
            request,
        )
        .map_err(|error| {
            error
                .with_context(Provider::OpenRouter, speech::OPERATION)
                .sanitized(&[&self.api_key])
        })?;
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

/// Applies typed inputs above the caller's native image settings.
fn image_payload(
    model: &str,
    defaults: Option<&Value>,
    request: &ImageRequest,
) -> Result<Value, RathError> {
    crate::registry::prepare::native(request.provider_config.as_ref())?;
    if request.prompt.trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "image prompt must not be blank",
        ));
    }
    let mut payload = native_defaults(
        native_defaults(
            json!({"model": model, "prompt": request.prompt}),
            request.provider_config.as_ref(),
        ),
        defaults,
    );
    if let Some(size) = &request.size {
        payload["size"] = json!(size);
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
    Ok(ImageResponse::new(images).with_raw_metadata(raw))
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
