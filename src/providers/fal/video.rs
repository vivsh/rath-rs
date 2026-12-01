//! Fal video jobs; transport configuration is immutable and lifecycle state is caller-owned.
use super::queue;
use super::{FalClient, build_endpoint, video_input, video_media, video_webhook};
use crate::core::error::{http, provider_failure};
use crate::core::{ModelUrl, Provider, RathError};
use crate::video::VideoBackend;
use crate::video::{
    VideoClient, VideoData, VideoEvent, VideoJobStatus, VideoOptions, VideoRequest, VideoResponse,
};
use crate::{JobOperation, JobReceipt, JobStatus};
use serde_json::Value;
use std::time::Duration;

/// Constructs a video-only transport without changing other Fal clients.
pub(crate) fn new_client(url: &ModelUrl, options: VideoOptions) -> Result<VideoClient, RathError> {
    video_input::validate_config(&options.provider_config)?;
    let mut client = FalClient::new(url, options.provider_config, "video")?;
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

impl VideoBackend for FalClient {
    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        VideoBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let payload = video_input::payload(&self.model, &self.provider_config, request)?;
        queue::submit(
            self,
            headers,
            JobOperation::Video,
            payload,
            Some(submission_url(self, request)?),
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
            decode_video(raw, self)
        })
        .await
    }

    async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        video_webhook::parse(self, headers, body).await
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
fn decode_video(response_raw: Value, client: &FalClient) -> Result<VideoResponse, RathError> {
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
    Ok(VideoResponse {
        videos,
        raw_metadata: Some(response_raw),
    })
}

/// Decodes a successful authenticated webhook into its serializable event payload.
pub(super) fn completed_video(raw: Value, client: &FalClient) -> Result<VideoJobStatus, RathError> {
    Ok(VideoJobStatus::Succeeded {
        response: decode_video(raw, client)?,
    })
}

/// Recognizes failed-job envelopes without treating partial job output as a successful video.
pub(super) fn video_failure(raw: &Value, client: &FalClient) -> Option<VideoJobStatus> {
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

/// Adds callbacks as transport query parameters, never model input.
fn submission_url(client: &FalClient, request: &VideoRequest) -> Result<reqwest::Url, RathError> {
    let mut url = video_media::url(&build_endpoint(&client.queue_base_url, &client.model))?;
    if let Some(callback) = &request.webhook_url {
        let callback = video_media::url(callback)?;
        if callback.scheme() != "https" {
            return Err(video_input::invalid("webhook_url must use HTTPS"));
        }
        url.query_pairs_mut()
            .append_pair("fal_webhook", callback.as_str());
    }
    Ok(url)
}

#[cfg(test)]
#[path = "tests/video.rs"]
mod tests;
