//! OpenRouter video status, receipt and output routing.

use super::POLL;
use crate::core::error::{provider_failure_message, sanitized_bytes};
use crate::video::{VideoData, VideoResponse};
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, Provider, RathError};
use reqwest::Url;
use serde_json::Value;

/// Restricts job IDs to a single safe path segment without leaking credentials into correlation.
pub(super) fn valid_id(id: &str, secrets: &[&str]) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
        && !contains_secret(id, secrets)
}

fn contains_secret(value: &str, secrets: &[&str]) -> bool {
    secrets
        .iter()
        .any(|key| !key.is_empty() && value.contains(key))
}

/// Rejects URL syntax that would silently normalize userinfo, whitespace, or path separators.
fn location(value: &str, endpoint: Option<&Url>) -> Option<Url> {
    if value
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return None;
    }
    let url = if value.starts_with('/') && !value.starts_with("//") {
        endpoint?.join(value).ok()?
    } else {
        let (_, rest) = value.split_once("://")?;
        let authority = rest.split(['/', '?', '#']).next()?;
        if authority.is_empty() || authority.contains('@') {
            return None;
        }
        Url::parse(value).ok()?
    };
    (matches!(url.scheme(), "http" | "https")
        && url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none())
    .then_some(url)
}

/// Parses an acknowledgement and validates its relative or absolute polling location.
pub(super) fn receipt(
    endpoint: &Url,
    model: &str,
    raw: Value,
    secrets: &[&str],
) -> Result<JobReceipt, RathError> {
    let id = raw["id"]
        .as_str()
        .filter(|id| valid_id(id, secrets))
        .ok_or_else(|| RathError::invalid("invalid OpenRouter video job ID", &raw))?;
    let status_url = raw["polling_url"]
        .as_str()
        .filter(|value| !contains_secret(value, secrets))
        .and_then(|value| location(value, Some(endpoint)))
        .filter(|url| is_job_url(url, endpoint, id))
        .ok_or_else(|| RathError::invalid("invalid OpenRouter video polling URL", &raw))?;
    let mut receipt = JobReceipt::new(
        id.into(),
        Provider::OpenRouter,
        model.into(),
        JobOperation::Video,
    );
    receipt.status_url = Some(status_url.into());
    Ok(receipt)
}

/// Validates a restored receipt against the bound model, operation, endpoint, and job ID.
pub(super) fn polling_url(
    endpoint: &Url,
    model: &str,
    receipt: &JobReceipt,
    secrets: &[&str],
) -> Result<Url, RathError> {
    receipt.validate(Provider::OpenRouter, model, &JobOperation::Video)?;
    if valid_id(&receipt.id, secrets)
        && receipt.response_url.is_none()
        && receipt.cancel_url.is_none()
        && let Some(url) = receipt
            .status_url
            .as_deref()
            .filter(|value| !contains_secret(value, secrets))
            .and_then(|value| location(value, None))
            .filter(|url| is_job_url(url, endpoint, &receipt.id))
    {
        return Ok(url);
    }
    Err(RathError::new(
        ErrorKind::Validation,
        "OpenRouter video receipt routes differ from the bound job",
    ))
}

fn is_job_url(url: &Url, endpoint: &Url, id: &str) -> bool {
    url.origin() == endpoint.origin()
        && url.path() == format!("{}/{id}", endpoint.path())
        && url.query().is_none()
}

/// Maps a status observation; confirmed failures remain errors until HTTP evidence is attached.
pub(super) fn poll_status(
    endpoint: &Url,
    id: &str,
    raw: Value,
    retry_after: Option<String>,
    secrets: &[&str],
) -> Result<JobStatus<VideoResponse>, RathError> {
    if raw["id"].as_str() != Some(id) {
        return Err(RathError::invalid("OpenRouter video job ID mismatch", &raw));
    }
    match raw["status"].as_str() {
        Some("pending") => Ok(JobStatus::Queued {
            queue_position: None,
            retry_after,
        }),
        Some("in_progress") => Ok(JobStatus::Running { retry_after }),
        Some("completed") => completed(endpoint, &raw, &raw, secrets).map(JobStatus::Succeeded),
        Some(state @ ("failed" | "cancelled" | "expired")) => {
            Err(failure(POLL, state, &raw, &raw, secrets))
        }
        _ => Err(RathError::invalid(
            "unknown OpenRouter video job status",
            &raw,
        )),
    }
}

/// Selects signed outputs when present, or validates the authenticated per-output locations.
pub(super) fn completed(
    endpoint: &Url,
    data: &Value,
    envelope: &Value,
    secrets: &[&str],
) -> Result<VideoResponse, RathError> {
    let content_path = format!("{}/content", endpoint.path());
    let signed = output_urls(data, "urls", secrets, |url| url.scheme() == "https")?;
    let unsigned = output_urls(data, "unsigned_urls", secrets, |url| {
        url.origin() == endpoint.origin() && url.path() == content_path
    })?;
    if !signed.is_empty() && !unsigned.is_empty() && signed.len() != unsigned.len() {
        return Err(RathError::invalid(
            "OpenRouter video output counts differ",
            envelope,
        ));
    }
    let outputs = if signed.is_empty() { unsigned } else { signed };
    if outputs.is_empty() {
        return Err(RathError::invalid(
            "missing OpenRouter video output URLs",
            envelope,
        ));
    }
    let videos = outputs
        .into_iter()
        .map(|url| VideoData::Url { url })
        .collect();
    let mut output = VideoResponse::new(videos).with_provider(Provider::OpenRouter);
    output.usage = super::super::reported_tokens(data)?;
    output.provider_model = data["model"]
        .as_str()
        .filter(|model| !contains_secret(model, secrets))
        .map(str::to_owned);
    output.raw_metadata = metadata(envelope, secrets);
    Ok(output)
}

/// Preserves returned URLs exactly so downloaded outputs retain indices and signing parameters.
fn output_urls(
    data: &Value,
    field: &str,
    secrets: &[&str],
    validate: impl Fn(&Url) -> bool,
) -> Result<Vec<String>, RathError> {
    let Some(value) = data.get(field).filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let invalid = || RathError::invalid(format!("invalid OpenRouter video {field}"), data);
    value
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .map(|entry| {
            let url = entry
                .as_str()
                .filter(|value| !contains_secret(value, secrets))
                .ok_or_else(invalid)?;
            let parsed = location(url, None).filter(&validate).ok_or_else(invalid)?;
            if parsed.query_pairs().any(|(key, value)| {
                contains_secret(&key, secrets) || contains_secret(&value, secrets)
            }) {
                return Err(invalid());
            }
            Ok(url.into())
        })
        .collect()
}

/// Keeps terminal provider evidence, including a diagnostic when no error message was supplied.
pub(super) fn failure(
    operation: &'static str,
    state: &str,
    data: &Value,
    envelope: &Value,
    secrets: &[&str],
) -> RathError {
    let fallback = format!("OpenRouter video job {state}");
    let message = data["error"]
        .as_str()
        .filter(|message| !message.trim().is_empty())
        .unwrap_or(&fallback);
    provider_failure_message(Provider::OpenRouter, operation, envelope, secrets, message)
}

pub(super) fn metadata(raw: &Value, secrets: &[&str]) -> Option<Value> {
    serde_json::from_slice(&sanitized_bytes(raw.to_string().as_bytes(), secrets)).ok()
}
