use crate::core::error::http;
use crate::images::ImageBackend;
mod audio;
pub(crate) mod billing;
pub(super) mod generation;
mod image;
mod media_result;
mod queue;
mod video;
mod video_input;
use crate::core::media as video_media;
mod webhook;
pub use webhook::verify_webhook;
mod voice;
pub(crate) use video::Fal;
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

/// Binds fal's standard model envelope only for built-in image contracts.
pub(crate) fn new_image_client(
    url: &ModelUrl,
    options: ImageOptions,
) -> Result<ImageClient, RathError> {
    match options.translator {
        Some(mapper) => bind_image::<true>(url, options.provider_config, mapper),
        None => {
            let binding = url.protocol_binding.clone();
            let mapper = move |_: &str,
                               plan: &crate::images::ImagePlan<'_>,
                               fields: &mut crate::registry::InputFields| {
                image::translate(
                    binding.as_ref().and_then(|b| b.parameters.image.as_ref()),
                    plan,
                    fields,
                )
            };
            bind_image::<false>(url, options.provider_config, std::sync::Arc::new(mapper))
        }
    }
}

fn bind_image<const CUSTOM: bool>(
    url: &ModelUrl,
    defaults: Option<Value>,
    mapper: std::sync::Arc<crate::registry::translation::ImageMapping>,
) -> Result<ImageClient, RathError> {
    let mut client = FalClient::<_, CUSTOM>::new(url, defaults, "image")?;
    client.translator = Some(mapper);
    Ok(ImageClient::from_backend(client))
}

/// The factory specializes wire-envelope and voice-scope rules at construction.
/// CUSTOM adds no stored state and never selects a second mapper at execution.
struct FalClient<
    M: ?Sized = dyn crate::registry::Translator<crate::video::VideoRequest>,
    const CUSTOM: bool = false,
> {
    translator: Option<std::sync::Arc<M>>,
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
    queue_base_url: String,
    model: String,
    protocol_binding: Option<std::sync::Arc<crate::catalog::ProtocolBinding>>,
    provider_config: Option<Value>,
}

impl<M: ?Sized, const CUSTOM: bool> FalClient<M, CUSTOM> {
    /// Resolves the credential and immutable target endpoints without making a request.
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
            translator: None,
            http: reqwest::Client::new(),
            api_key,
            endpoint,
            queue_base_url,
            model: url.model.clone(),
            protocol_binding: url.protocol_binding.clone(),
            provider_config,
        })
    }

    /// Runs the bound input contract once, preserving specific errors and redacting credentials.
    fn translate<R>(
        &self,
        request: &R,
        overrides: Option<&Value>,
        operation: &'static str,
        validation_only: bool,
    ) -> Result<Map<String, Value>, RathError>
    where
        M: crate::registry::Translator<R>,
    {
        let translator = self
            .translator
            .as_deref()
            .ok_or_else(|| RathError::unsupported(Provider::Fal, operation))?;
        crate::registry::translation::fields_with_mode(
            translator,
            self.contract_model(),
            request,
            self.provider_config.as_ref(),
            overrides,
            validation_only,
        )
        .map_err(|e| {
            let error =
                if !CUSTOM || (e.provider() == Some(&Provider::Fal) && e.operation().is_some()) {
                    e
                } else {
                    e.with_context(Provider::Fal, operation)
                };
            error.sanitized(&[&self.api_key])
        })
    }

    fn contract_model(&self) -> &str {
        if CUSTOM {
            &self.model
        } else {
            self.protocol_binding
                .as_ref()
                .map_or("", |binding| binding.preset.key())
        }
    }

    /// Attaches per-call headers and decodes a synchronous response with credential redaction.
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

impl<const CUSTOM: bool> ImageBackend
    for FalClient<crate::registry::translation::ImageMapping, CUSTOM>
{
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        let plan = crate::images::ImagePlan::new(request, reference_count);
        self.translate(&plan, request.provider_config(), "image generation", true)
            .map(drop)
    }
    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        ImageBackend::generate_image_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    /// Binds the target model on standard image requests and checks the decoded output.
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        let mut payload = self.translate(
            &crate::images::ImagePlan::Complete(request),
            request.provider_config(),
            "image generation",
            false,
        )?;
        if !CUSTOM {
            payload.insert("model".into(), Value::String(self.model.clone()));
        }
        self.post(
            headers,
            &self.endpoint,
            Value::Object(payload),
            "image generation",
            |raw| {
                let projection = self
                    .translator
                    .as_deref()
                    .and_then(|mapping| mapping.file_result());
                let images = decode_images(&raw, &self.api_key, projection)
                    .map_err(|error| error.with_response(&raw).sanitized(&[&self.api_key]))?;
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

#[cfg(test)]
fn extract_images(raw: &Value, api_key: &str) -> Result<Vec<ImageData>, RathError> {
    decode_images(raw, api_key, None)
}
fn decode_images(
    raw: &Value,
    api_key: &str,
    projection: Option<&crate::registry::FileResult>,
) -> Result<Vec<ImageData>, RathError> {
    fn image(value: crate::core::media::File<'_>) -> ImageData {
        match value {
            media_result::File::Url(url) => ImageData::Url {
                url: url.to_owned(),
            },
            media_result::File::Inline { mime, data } => ImageData::Base64 {
                mime_type: mime.to_owned(),
                data: data.to_owned(),
            },
        }
    }
    if let Some(projection) = projection
        && let Some(files) = projection.project(raw, "image/", "image/png", api_key)?
    {
        return Ok(files.into_iter().map(image).collect());
    }
    media_result::files(raw, "images", &["image"], |value| {
        Ok(image(media_result::file(
            value,
            "image/png",
            "image/",
            api_key,
        )?))
    })
}

#[cfg(test)]
pub(super) mod tests;
