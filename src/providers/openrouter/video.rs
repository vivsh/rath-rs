//! Model-bound OpenRouter video jobs with caller-owned receipts.

use super::{DEFAULT_API_KEY_ENV, DEFAULT_BASE_URL};
use crate::core::error::http;
use crate::llm::{configured_base_url, required_api_key};
use crate::video::{
    VideoBackend, VideoClient, VideoEvent, VideoOptions, VideoRequest, VideoResponse,
};
use crate::{ErrorKind, JobReceipt, JobStatus, ModelUrl, Provider, RathError};
use ::http::HeaderMap;
use reqwest::Url;
use serde_json::Value;
use std::time::Duration;

mod request;
mod response;
mod settings;
mod webhook;
pub(crate) use webhook::verify_openrouter_video_webhook;

const SUBMIT: &str = "video submit";
const POLL: &str = "video status";

struct OpenRouterVideoBackend {
    translator: std::sync::Arc<dyn crate::registry::Translator<VideoRequest>>,
    http: reqwest::Client,
    api_key: String,
    videos_endpoint: Url,
    model: String,
    provider_config: Option<Value>,
    signing_secret_env: Option<String>,
}

/// Creates a video client for a catalog model without network discovery or generation.
pub(crate) fn new_video_client(
    url: &ModelUrl,
    mut options: VideoOptions,
) -> Result<VideoClient, RathError> {
    if options
        .translator
        .as_ref()
        .and_then(|mapper| mapper.file_result())
        .is_some_and(|result| !matches!(result, crate::registry::FileResult::ProviderDefault))
    {
        return Err(RathError::unsupported(
            Provider::OpenRouter,
            "custom video result fields; the transport requires signed or authenticated output URLs",
        ));
    }
    let signing_secret_env = options
        .provider_config
        .as_mut()
        .and_then(Value::as_object_mut)
        .and_then(|config| config.remove(webhook::SECRET_ENV_SETTING))
        .map(webhook::env_setting)
        .transpose()?;
    request::validate_config(options.provider_config.as_ref())?;
    let mut endpoint =
        Url::parse(&configured_base_url(url, DEFAULT_BASE_URL)).map_err(|_| invalid_base())?;
    if endpoint.query().is_some() {
        return Err(invalid_base());
    }
    endpoint
        .path_segments_mut()
        .map_err(|_| invalid_base())?
        .pop_if_empty()
        .push("videos");
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|error| http::transport(Provider::OpenRouter, "video construction", error, &[]))?;
    let binding = url.protocol_binding.clone();
    Ok(VideoClient::from_backend(OpenRouterVideoBackend {
        translator: options.translator.unwrap_or_else(|| {
            std::sync::Arc::new(
                move |_: &str, input: &VideoRequest, fields: &mut crate::registry::InputFields| {
                    request::translate(
                        binding.as_ref().and_then(|b| b.parameters.video.as_ref()),
                        input,
                        fields,
                    )
                },
            )
        }),
        http,
        api_key: required_api_key(url, DEFAULT_API_KEY_ENV)?,
        videos_endpoint: endpoint,
        model: url.model.clone(),
        provider_config: options.provider_config,
        signing_secret_env,
    }))
}

fn invalid_base() -> RathError {
    RathError::new(ErrorKind::InvalidUrl, "invalid OpenRouter video base_url")
}

impl OpenRouterVideoBackend {
    /// Uses the selected mapper only for typed requests. The provider owns the envelope.
    fn translated(
        &self,
        request: &VideoRequest,
        validation_only: bool,
    ) -> Result<Value, RathError> {
        let result = if let crate::video::VideoInput::Native { payload } = request.input() {
            request::native(self.provider_config.as_ref(), request, payload)
        } else {
            crate::registry::translation::fields_with_mode(
                self.translator.as_ref(),
                &self.model,
                request,
                self.provider_config.as_ref(),
                request.provider_config(),
                validation_only,
            )
            .map(Value::Object)
        };
        result.map_err(|e| {
            e.with_context(Provider::OpenRouter, SUBMIT)
                .sanitized(&[&self.api_key, request.webhook_url().unwrap_or_default()])
        })
    }
}

impl VideoBackend for OpenRouterVideoBackend {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        self.translated(request, true).map(drop)
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }

    /// Attaches the target model and callback before submitting a single video request.
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let secrets = [
            self.api_key.as_str(),
            request.webhook_url.as_deref().unwrap_or_default(),
        ];
        let payload = request::envelope(&self.model, request, self.translated(request, false)?)?;
        let post = crate::provider_call::attach(
            self.http
                .post(self.videos_endpoint.clone())
                .bearer_auth(&self.api_key)
                .json(&payload),
            headers,
        )?;
        let reply = http::send(post, Provider::OpenRouter, SUBMIT, &secrets)
            .await
            .map_err(crate::jobs::submit_error)?;
        http::mapped_response(reply, Provider::OpenRouter, SUBMIT, &secrets, |raw| {
            response::receipt(&self.videos_endpoint, &self.model, raw, &secrets)
        })
        .await
        .map_err(|error| match error.http_status() {
            Some(300..=399 | 499) => error.classified(ErrorKind::AcceptanceUnknown),
            _ => crate::jobs::submit_error(error),
        })
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.poll_with_headers(receipt, &HeaderMap::new()).await
    }

    /// Verifies the saved route and reads its status without translating or resubmitting.
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        let secrets = [self.api_key.as_str()];
        let endpoint = response::polling_url(&self.videos_endpoint, &self.model, receipt, &secrets)
            .map_err(|error| error.with_context(Provider::OpenRouter, POLL))?;
        let get = crate::provider_call::attach(
            self.http.get(endpoint.clone()).bearer_auth(&self.api_key),
            headers,
        )?;
        let reply = http::send(get, Provider::OpenRouter, POLL, &secrets).await?;
        let retry_after = http::retry_hint(&reply, &secrets);
        let result =
            http::mapped_response_raw(reply, Provider::OpenRouter, POLL, &secrets, |raw, wire| {
                let mut status =
                    response::poll_status(&endpoint, &receipt.id, raw, retry_after, &secrets)?;
                if let JobStatus::Succeeded(output) = &mut status {
                    output.provider_cost = super::usage::cost(wire)?;
                }
                Ok(status)
            })
            .await;
        match result {
            Err(error) if error.kind() == ErrorKind::Provider => Ok(JobStatus::Failed(error)),
            other => other,
        }
    }

    /// Verifies a signed callback for this backend before decoding the job event.
    async fn parse_webhook(
        &self,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        let name = self.signing_secret_env.as_deref().ok_or_else(|| {
            RathError::unsupported(
                Provider::OpenRouter,
                "video webhook verification is not configured",
            )
        })?;
        webhook::parse(self, name, headers, body)
    }
}
