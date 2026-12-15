//! Fal video jobs; transport configuration is immutable and lifecycle state is caller-owned.
use super::queue;
use super::{FalClient, video_input, video_media, webhook};
use crate::core::error::{http, provider_failure};
use crate::core::{ModelUrl, Provider, RathError};
use crate::registry::Translator;
use crate::video::VideoBackend;
use crate::video::{
    VideoClient, VideoData, VideoEvent, VideoJobStatus, VideoOptions, VideoRequest, VideoResponse,
};
use crate::{JobOperation, JobReceipt, JobStatus};
use serde_json::Value;
use std::time::Duration;

/// Stateless constructor for the fal queue protocol.
pub(crate) struct Fal;

impl crate::registry::ProviderFactory<VideoOptions> for Fal {
    type Client = VideoClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    /// Resolves an application rule, Wan or the general fal video contract once.
    async fn create(
        &self,
        url: &ModelUrl,
        options: VideoOptions,
    ) -> Result<VideoClient, RathError> {
        if let Some(reference) = url.compatibility_model.as_deref() {
            video_input::validate_reference_model(reference)?;
        }
        video_input::validate_config(&options.provider_config)?;
        let defaults = options.provider_config;
        match options.translator {
            Some(mapper) => bind::<true>(url, defaults, mapper),
            None if url.contract_model() == video_input::WAN_I2V => {
                bind::<false>(url, defaults, std::sync::Arc::new(video_input::wan))
            }
            None => bind::<false>(url, defaults, std::sync::Arc::new(video_input::translate)),
        }
    }
}

/// The built-in queue envelope owns the lip-sync selector. Custom mappings own only their inputs.
fn bind<const CUSTOM: bool>(
    url: &ModelUrl,
    defaults: Option<Value>,
    mapper: std::sync::Arc<dyn Translator<VideoRequest>>,
) -> Result<VideoClient, RathError> {
    let mut client = FalClient::<_, CUSTOM>::new(url, defaults, "video")?;
    client.translator = Some(mapper);
    if video_media::url(&client.queue_base_url)?.query().is_some() {
        return Err(video_input::invalid(
            "video base_url must not contain a query",
        ));
    }
    client.http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|error| {
            http::transport(
                Provider::Fal,
                "video configuration",
                error,
                &[&client.api_key],
            )
        })?;

    Ok(VideoClient::from_backend(client))
}

impl<const CUSTOM: bool> FalClient<dyn Translator<VideoRequest>, CUSTOM> {
    /// Keeps native submissions outside typed mapping and attaches only provider-owned fields.
    fn video_fields(
        &self,
        request: &VideoRequest,
        validation_only: bool,
    ) -> Result<serde_json::Map<String, Value>, RathError> {
        if let crate::video::VideoInput::Native { payload } = request.input() {
            return video_input::native(&self.provider_config, request, payload, validation_only);
        }
        let mut fields = self.translate(
            request,
            request.provider_config(),
            "video input",
            validation_only,
        )?;
        if !CUSTOM && !validation_only {
            video_input::bind_lip_sync(request.input(), &mut fields);
        }
        Ok(fields)
    }
}

impl<const CUSTOM: bool> VideoBackend for FalClient<dyn Translator<VideoRequest>, CUSTOM> {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        self.video_fields(request, true).map(drop)
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        VideoBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    /// Constructs one video payload and sends it with the caller’s validated headers.
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let payload = self.video_fields(request, false)?;
        queue::submit(
            self,
            headers,
            JobOperation::Video,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        VideoBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Video, |raw| {
            decode_video(raw, self).map(|result| result.with_provider_request_id(&job.id))
        })
        .await
    }

    async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        webhook::parse(self, headers, body).await
    }
}

/// Fal queue reads use owner/app, excluding the submitted endpoint suffix.
pub(super) fn queue_model(model: &str) -> &str {
    let model = model.trim_start_matches('/');
    match model.match_indices('/').nth(1) {
        Some((index, _)) => &model[..index],
        None => model,
    }
}

/// Extracts existing supported result shapes without following media URLs.
pub(super) fn extract_videos(raw: &Value) -> Vec<VideoData> {
    let mut videos = Vec::new();
    if let Some(items) = raw.get("videos").and_then(Value::as_array) {
        videos.extend(items.iter().filter_map(extract_video));
    }
    if let Some(video) = raw.get("video").and_then(extract_video) {
        videos.push(video);
    }
    if let Some(url) = raw.get("video_url").and_then(Value::as_str) {
        videos.push(VideoData::Url {
            url: url.to_string(),
        });
    }
    videos
}

/// Validates required video output fields and preserves the full result on failure.
fn decode_video<const CUSTOM: bool>(
    response_raw: Value,
    client: &FalClient<impl ?Sized, CUSTOM>,
) -> Result<VideoResponse, RathError> {
    let videos = extract_videos(&response_raw);
    if videos.is_empty() {
        return Err(
            RathError::invalid("missing video(s), video_url or video data", &response_raw)
                .with_context(Provider::Fal, "video result")
                .sanitized(&[&client.api_key]),
        );
    }
    for video in &videos {
        video_media::video(video).map_err(|_| {
            RathError::invalid("invalid video media", &response_raw)
                .with_context(Provider::Fal, "video result")
                .sanitized(&[&client.api_key])
        })?;
    }
    Ok(VideoResponse::new(videos)
        .with_provider(crate::Provider::Fal)
        .with_raw_metadata(response_raw))
}

/// Decodes a successful authenticated webhook into its serializable event payload.
pub(super) fn completed_video<const CUSTOM: bool>(
    raw: Value,
    client: &FalClient<impl ?Sized, CUSTOM>,
) -> Result<VideoJobStatus, RathError> {
    Ok(VideoJobStatus::Succeeded {
        response: decode_video(raw, client)?,
    })
}

/// Recognizes failed-job envelopes without treating partial job output as a successful video.
pub(super) fn video_failure<const CUSTOM: bool>(
    raw: &Value,
    client: &FalClient<impl ?Sized, CUSTOM>,
) -> Option<VideoJobStatus> {
    raw.get("error").filter(|error| !error.is_null())?;
    let error = provider_failure(Provider::Fal, "video result", raw, &[&client.api_key]);
    Some(VideoJobStatus::Failed {
        message: error.message().to_owned(),
        raw_metadata: error
            .response_body()
            .and_then(|body| serde_json::from_slice(body.bytes()).ok()),
    })
}

#[cfg(test)]
/// Maps pending fixtures using the existing public state representation.
pub(super) fn video_status_from_pending(raw: Value) -> VideoJobStatus {
    let status = raw["status"].as_str().unwrap_or("UNKNOWN");
    match status {
        "IN_QUEUE" => VideoJobStatus::Queued {
            queue_position: raw.get("queue_position").and_then(Value::as_u64),
            raw_metadata: Some(raw),
        },
        "IN_PROGRESS" => VideoJobStatus::Running {
            raw_metadata: Some(raw),
        },
        other => VideoJobStatus::Failed {
            message: format!("Fal video job returned unknown status '{other}'"),
            raw_metadata: Some(raw),
        },
    }
}

/// Recognizes a remote video or encoded media in native Fal result objects.
fn extract_video(value: &Value) -> Option<VideoData> {
    let url = value.get("url").and_then(Value::as_str);
    if let Some(url) = url {
        return Some(VideoData::Url {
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
        .unwrap_or("video/mp4");
    Some(VideoData::Base64 {
        mime_type: mime_type.to_string(),
        data: data.to_string(),
    })
}

#[cfg(test)]
#[path = "tests/video.rs"]
mod tests;
