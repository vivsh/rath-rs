use crate::core::error::http;
use crate::images::ImageBackend;
mod audio;
pub(crate) mod billing;
pub(super) mod generation;
mod image;
mod queue;
mod video;
mod video_input;
mod video_media;
mod webhook;
pub use webhook::verify_webhook;
mod voice;
pub(crate) use video::new_client as new_video_client;
#[cfg(test)]
use video::{extract_videos, video_status_from_pending};

pub(crate) use audio::{new_stt_client, new_tts_client};
pub(crate) use voice::{
    new_clone as new_voice_clone_client, new_design as new_voice_design_client,
};

use serde_json::{Map, Value};

use crate::core::RathError;
use crate::core::{ModelUrl, Provider};
use crate::images::{ImageClient, ImageData, ImageOptions, ImageRequest, ImageResponse};
#[cfg(test)]
use crate::video::{VideoData, VideoJobStatus};

const DEFAULT_BASE_URL: &str = "https://fal.run";
const DEFAULT_QUEUE_BASE_URL: &str = "https://queue.fal.run";
const DEFAULT_API_KEY_ENV: &str = "FAL_KEY";

pub(crate) fn new_image_client(
    url: &ModelUrl,
    options: ImageOptions,
) -> Result<ImageClient, RathError> {
    Ok(ImageClient::from_backend(FalClient::new(
        url,
        options.provider_config,
        "image",
    )?))
}

struct FalClient {
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    queue_base_url: String,
    model: String,
    compatibility_model: Option<String>,
    provider_config: Option<Value>,
}

impl FalClient {
    fn new(
        url: &ModelUrl,
        provider_config: Option<Value>,
        capability: &str,
    ) -> Result<Self, RathError> {
        let api_key =
            match &url.api_key {
                Some(key) => key.clone(),
                None => std::env::var(DEFAULT_API_KEY_ENV).map_err(|error| {
                    RathError::new(crate::core::ErrorKind::Validation, format!(
                    "set {DEFAULT_API_KEY_ENV} or pass api_key_env for Fal {capability} calls"
                )).with_source(crate::core::error::credential_cause(&error))
                })?,
            };
        let base_url = url
            .base_url
            .clone()
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        let endpoint = build_endpoint(&base_url, &url.model);
        let queue_base_url = queue_base_url(&base_url);
        Ok(Self {
            http: reqwest::Client::new(),
            api_key,
            endpoint,
            queue_base_url,
            model: url.model.clone(),
            compatibility_model: url.compatibility_model.clone(),
            provider_config,
        })
    }

    fn contract_model(&self) -> &str {
        self.compatibility_model.as_deref().unwrap_or(&self.model)
    }

    async fn post<T: crate::core::HttpGeneration>(
        &self,
        headers: &::http::HeaderMap,
        endpoint: &str,
        payload: Value,
        operation: &'static str,
        decode: impl FnOnce(Value) -> Result<T, RathError>,
    ) -> Result<T, RathError> {
        http::mapped_generation(
            crate::provider_call::without_redirects(
                self.http
                    .post(endpoint)
                    .header("Authorization", format!("Key {}", self.api_key))
                    .json(&payload),
                headers,
            )?,
            Provider::Fal,
            operation,
            &[&self.api_key],
            decode,
        )
        .await
    }
}

impl ImageBackend for FalClient {
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        image::validate(self, request, reference_count)
    }
    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        ImageBackend::generate_image_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        crate::registry::prepare::native(self.provider_config.as_ref())?;
        crate::registry::prepare::native(request.provider_config())?;
        let mut payload = image_payload(&self.model, &self.provider_config, request);
        image::apply(self.contract_model(), request, &mut payload)?;
        self.post(
            headers,
            &self.endpoint,
            Value::Object(payload),
            "image generation",
            |raw| {
                let images = extract_images(&raw);
                if images.is_empty() {
                    return Err(RathError::invalid(
                        "missing image(s), image_url or image data",
                        &raw,
                    ));
                }
                ImageResponse::new(images)
                    .with_provider(crate::Provider::Fal)
                    .with_raw_metadata(raw)
                    .checked(request.settings())
            },
        )
        .await
    }
}

fn build_endpoint(base_url: &str, model: &str) -> String {
    format!(
        "{}/{}",
        base_url.trim_end_matches('/'),
        model.trim_start_matches('/')
    )
}

fn queue_base_url(base_url: &str) -> String {
    match base_url.trim_end_matches('/') {
        DEFAULT_BASE_URL => DEFAULT_QUEUE_BASE_URL.to_string(),
        DEFAULT_QUEUE_BASE_URL => DEFAULT_QUEUE_BASE_URL.to_string(),
        other => other.to_string(),
    }
}

fn image_payload(
    model: &str,
    options_config: &Option<Value>,
    request: &ImageRequest,
) -> Map<String, Value> {
    let mut payload = merged_config(options_config, request.provider_config());
    if !request.prompt().is_empty() {
        payload.insert(
            "prompt".to_string(),
            Value::String(request.prompt().to_owned()),
        );
    }
    if let Some(size) = request.size() {
        payload.insert("image_size".to_string(), Value::String(size.to_owned()));
    }
    payload.insert("model".into(), Value::String(model.into()));
    payload
}

/// Merges native defaults and overrides, copying only their object fields into the payload.
fn merged_config<'a>(
    options_config: &Option<Value>,
    request_config: impl Into<Option<&'a Value>>,
) -> Map<String, Value> {
    let mut payload = Map::new();
    for object in [options_config.as_ref(), request_config.into()]
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        for (key, value) in object {
            payload.insert(key.clone(), value.clone());
        }
    }
    payload
}

fn extract_images(raw: &Value) -> Vec<ImageData> {
    let mut images = Vec::new();
    if let Some(items) = raw.get("images").and_then(Value::as_array) {
        images.extend(items.iter().filter_map(extract_image));
    }
    if let Some(image) = raw.get("image").and_then(extract_image) {
        images.push(image);
    }
    images
}

fn extract_image(value: &Value) -> Option<ImageData> {
    let url = value.get("url").and_then(Value::as_str);
    if let Some(url) = url {
        return Some(ImageData::Url {
            url: url.to_string(),
        });
    }
    let data = value
        .get("base64")
        .or_else(|| value.get("data"))
        .and_then(Value::as_str)?;
    let mime_type = value
        .get("content_type")
        .or_else(|| value.get("mime_type"))
        .and_then(Value::as_str)
        .unwrap_or("image/png");
    Some(ImageData::Base64 {
        mime_type: mime_type.to_string(),
        data: data.to_string(),
    })
}

#[cfg(test)]
pub(super) mod tests;
