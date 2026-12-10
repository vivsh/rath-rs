//! Veo long-running operations with immutable client configuration and optional verified callbacks.
use super::media;
use crate::core::error::{http, provider_failure_message};
use crate::video::{
    VideoBackend, VideoClient, VideoEvent, VideoJobStatus, VideoOptions, VideoRequest,
    VideoResponse,
};
use crate::{JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError};
mod request;
mod response;
mod webhook;
pub(crate) use webhook::verify_gemini_video_webhook;

struct GeminiVideoBackend {
    http: reqwest::Client,
    url: ModelUrl,
    options: VideoOptions,
}

/// Prepares an immutable Veo adapter without generating video or registering callbacks.
pub(crate) fn new_video_client(
    url: &ModelUrl,
    options: VideoOptions,
) -> Result<VideoClient, RathError> {
    request::model(url.contract_model())?;
    request::config(options.provider_config.as_ref(), None)?;
    webhook::configured_env(&options)?;
    Ok(VideoClient::from_backend(GeminiVideoBackend {
        http: media::transport()?,
        url: media::resolved_url(url)?,
        options,
    }))
}

impl VideoBackend for GeminiVideoBackend {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        request::prepare(&self.url, &self.options, request)
            .map(|_| ())
            .map_err(|e| {
                e.with_context(Provider::Gemini, "video submit")
                    .sanitized(&[self.url.api_key.as_deref().unwrap_or_default()])
            })
    }
    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        VideoBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let key = self.url.api_key.as_deref().unwrap_or_default();
        let payload = request::payload(&self.url, &self.options, request).map_err(|error| {
            error
                .with_context(Provider::Gemini, "video submit")
                .sanitized(&[key])
        })?;
        http::mapped(
            crate::provider_call::attach(
                self.http
                    .post(request::submit_url(&self.url))
                    .header("x-goog-api-key", key)
                    .json(&payload),
                headers,
            )?,
            Provider::Gemini,
            "video submit",
            &[key],
            |raw| response::job(&self.url, raw),
        )
        .await
        .map_err(crate::jobs::submit_error)
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        VideoBackend::poll_with_headers(self, receipt, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        receipt.validate(
            Provider::Gemini,
            request::target_model(&self.url),
            &JobOperation::Video,
        )?;
        let job_id = &receipt.id;
        let key = self.url.api_key.as_deref().unwrap_or_default();
        let endpoint = response::operation_url(&self.url, job_id).map_err(|error| {
            error
                .with_context(Provider::Gemini, "video status")
                .sanitized(&[key])
        })?;
        if receipt
            .status_url
            .as_ref()
            .is_some_and(|saved| saved != &endpoint)
            || receipt.response_url.is_some()
            || receipt.cancel_url.is_some()
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                "receipt routes differ from the bound Veo operation",
            ));
        }
        let reply = http::send(
            crate::provider_call::attach(
                self.http.get(endpoint).header("x-goog-api-key", key),
                headers,
            )?,
            Provider::Gemini,
            "video status",
            &[key],
        )
        .await?;
        let retry_after = http::retry_hint(&reply, &[key]);
        let result =
            http::mapped_response(reply, Provider::Gemini, "video status", &[key], |raw| {
                match response::status(&self.url, job_id, raw)? {
                    VideoJobStatus::Running { .. } => Ok(JobStatus::Running { retry_after }),
                    VideoJobStatus::Queued { queue_position, .. } => Ok(JobStatus::Queued {
                        queue_position,
                        retry_after,
                    }),
                    VideoJobStatus::Succeeded { response } => Ok(JobStatus::Succeeded(response)),
                    VideoJobStatus::Failed {
                        message,
                        raw_metadata,
                    } => Err(provider_failure_message(
                        Provider::Gemini,
                        "video status",
                        raw_metadata.as_ref().unwrap_or(&serde_json::Value::Null),
                        &[key],
                        &message,
                    )),
                }
            })
            .await;
        match result {
            Err(error) if error.kind() == crate::ErrorKind::Provider => {
                Ok(JobStatus::Failed(error))
            }
            other => other,
        }
    }
    async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        webhook::parse(&self.url, &self.options, headers, body).map_err(|error| {
            error
                .with_context(Provider::Gemini, "video webhook")
                .sanitized(&[self.url.api_key.as_deref().unwrap_or_default()])
        })
    }
}

#[cfg(test)]
#[path = "tests/video.rs"]
mod tests;
