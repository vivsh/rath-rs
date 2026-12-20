//! Single submission and single observation for fal's model-bound queue.
use super::{FalClient, build_endpoint, video::queue_model};
use crate::core::error::{http, provider_failure};
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, Provider, RathError};
use serde_json::{Map, Value};

/// Sends one paid POST and classifies missing or unusable acknowledgements.
pub(super) async fn submit<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    headers: &::http::HeaderMap,
    op: JobOperation,
    payload: Map<String, Value>,
    webhook_url: Option<&str>,
) -> Result<JobReceipt, RathError> {
    let stage = if op == JobOperation::Video {
        "video submit"
    } else {
        "audio submit"
    };
    let mut endpoint =
        super::video_media::url(&build_endpoint(&client.queue_base_url, &client.model))
            .map_err(|e| e.with_context(Provider::Fal, "video input"))?;
    if let Some(value) = webhook_url {
        let url = crate::jobs::webhook_url(value)?;
        endpoint
            .query_pairs_mut()
            .append_pair("fal_webhook", url.as_str());
    }
    http::mapped(
        crate::provider_call::attach(
            client
                .http
                .post(endpoint)
                .header("Authorization", format!("Key {}", client.api_key))
                .json(&payload),
            headers,
        )?,
        Provider::Fal,
        stage,
        &[&client.api_key],
        |raw| receipt(client, op, raw),
    )
    .await
    .map_err(crate::jobs::submit_error)
}

/// Reads and validates provider acknowledgement before returning a persistable receipt.
fn receipt<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    op: JobOperation,
    raw: Value,
) -> Result<JobReceipt, RathError> {
    let id = raw["request_id"]
        .as_str()
        .ok_or_else(|| RathError::invalid("missing request_id", &raw))?;
    let video = op == JobOperation::Video;
    let mut job = JobReceipt::new(id.into(), Provider::Fal, client.model.clone(), op);
    for (field, slot) in [
        ("status_url", &mut job.status_url),
        ("response_url", &mut job.response_url),
        ("cancel_url", &mut job.cancel_url),
    ] {
        if let Some(value) = raw.get(field) {
            *slot = Some(
                value
                    .as_str()
                    .ok_or_else(|| RathError::invalid(format!("invalid {field}"), &raw))?
                    .into(),
            );
        }
    }
    validate_routes(client, &job)?;
    if video {
        job.raw_metadata = serde_json::from_slice(&crate::core::error::sanitized_bytes(
            raw.to_string().as_bytes(),
            &[&client.api_key],
        ))
        .ok();
    }
    Ok(job)
}

/// Verifies the exact job route before attaching authorization to any request.
fn validate_routes<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    job: &JobReceipt,
) -> Result<(), RathError> {
    let invalid = |reason| RathError::new(ErrorKind::Validation, reason);
    if job.id.is_empty()
        || !job
            .id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        || (!client.api_key.is_empty() && job.id.contains(&client.api_key))
    {
        return Err(invalid("invalid job ID"));
    }
    for (field, suffix) in [
        (&job.status_url, "/status"),
        (&job.response_url, ""),
        (&job.cancel_url, "/cancel"),
    ] {
        let Some(value) = field else {
            if suffix != "/cancel" && job.operation != JobOperation::Video {
                return Err(invalid("missing job route"));
            }
            continue;
        };
        let url = parse_url(value, "queue URL")?;
        let expected = parse_url(&route(client, &job.id, suffix), "queue configuration")?;
        if url != expected || (!client.api_key.is_empty() && value.contains(&client.api_key)) {
            return Err(invalid("queue URL must match job ID, model and origin"));
        }
    }
    Ok(())
}

/// Derives the exact queue resource from the target model and validated job ID.
fn route<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    id: &str,
    suffix: &str,
) -> String {
    format!(
        "{}/{}/requests/{id}{suffix}",
        client.queue_base_url.trim_end_matches('/'),
        queue_model(&client.model)
    )
}

/// Reads one status and, only when complete, the result. The caller owns all further checks.
pub(super) async fn poll<T, const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    headers: &::http::HeaderMap,
    job: &JobReceipt,
    op: &JobOperation,
    decode: impl FnOnce(Value) -> Result<T, RathError>,
) -> Result<JobStatus<T>, RathError> {
    job.validate(Provider::Fal, &client.model, op)?;
    validate_routes(client, job)?;
    let video = op == &JobOperation::Video;
    let status = if video {
        "video status"
    } else {
        "audio status"
    };
    let result = if video {
        "video result"
    } else {
        "audio result"
    };
    let reply = get(client, &route(client, &job.id, "/status"), status, headers).await?;
    let retry_after = http::retry_hint(&reply, &[&client.api_key]);
    let observation =
        http::mapped_response(reply, Provider::Fal, status, &[&client.api_key], |raw| {
            check_identity(&raw, job)?;
            // A live Video status can supply an endpoint-specific result path.
            let mut result_url = route(client, &job.id, "");
            if video && let Some(value) = raw.get("response_url") {
                let url = parse_url(
                    value
                        .as_str()
                        .ok_or_else(|| RathError::invalid("invalid video result URL", &raw))?,
                    "video result URL",
                )?;
                if url.origin()
                    != parse_url(&client.queue_base_url, "queue configuration")?.origin()
                {
                    return Err(RathError::invalid("video result URL origin mismatch", &raw));
                }
                result_url = url.into();
            }
            match raw["status"].as_str() {
                Some("IN_QUEUE") if raw["error"].is_null() => Ok(JobStatus::Queued {
                    queue_position: raw["queue_position"].as_u64(),
                    retry_after,
                }),
                Some("IN_PROGRESS") if raw["error"].is_null() => {
                    Ok(JobStatus::Running { retry_after })
                }
                Some("COMPLETED") if raw["error"].is_null() => Ok(JobStatus::Succeeded(result_url)),
                Some("COMPLETED") => Err(failure(client, status, &raw)),
                _ => Err(RathError::invalid("invalid job status", &raw)),
            }
        })
        .await;
    let status = match observation {
        Ok(status) => status,
        Err(error) => return classify(client, status, &job.id, error),
    };
    let output = status
        .finish(|result_url| async move {
            let reply = get(client, &result_url, result, &::http::HeaderMap::new()).await?;
            http::mapped_response(reply, Provider::Fal, result, &[&client.api_key], |raw| {
                check_identity(&raw, job)?;
                if !raw["error"].is_null() {
                    return Err(failure(client, result, &raw));
                }
                decode(raw)
            })
            .await
        })
        .await;
    match output {
        Ok(output) => Ok(output),
        Err(error) => classify(client, result, &job.id, error),
    }
}

fn check_identity(raw: &Value, job: &JobReceipt) -> Result<(), RathError> {
    if raw
        .get("request_id")
        .is_some_and(|id| id.as_str() != Some(&job.id))
    {
        return Err(RathError::invalid("job response ID mismatch", raw));
    }
    Ok(())
}

/// Sends a single authenticated read after the queue URL has been validated.
async fn get<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    url: &str,
    stage: &'static str,
    headers: &::http::HeaderMap,
) -> Result<reqwest::Response, RathError> {
    http::send(
        crate::provider_call::attach(
            client
                .http
                .get(url)
                .header("Authorization", format!("Key {}", client.api_key)),
            headers,
        )?,
        Provider::Fal,
        stage,
        &[&client.api_key],
    )
    .await
}

/// Keeps the native error code when the common provider envelope omits one.
fn failure<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    stage: &'static str,
    raw: &Value,
) -> RathError {
    let mut error = provider_failure(Provider::Fal, stage, raw, &[&client.api_key]);
    if error.provider_code().is_none()
        && let Some(code) = raw["error_type"].as_str()
    {
        error = error.with_provider_code(code, &[&client.api_key]);
    }
    error
}

/// Requires a matching completed-job envelope before promoting an HTTP error to terminal failure.
fn classify<T, const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    stage: &'static str,
    id: &str,
    error: RathError,
) -> Result<JobStatus<T>, RathError> {
    if error.kind() == ErrorKind::Provider {
        return Ok(JobStatus::Failed(error));
    }
    if error.kind() == ErrorKind::Http
        && !matches!(error.http_status(), Some(401 | 403 | 404 | 429))
        && let Some(raw) = error
            .response_body()
            .filter(|b| b.is_complete())
            .and_then(|b| serde_json::from_slice::<Value>(b.bytes()).ok())
        && raw["request_id"].as_str() == Some(id)
        && raw["status"] == "COMPLETED"
        && !raw["error"].is_null()
    {
        let cause = failure(client, stage, &raw);
        let mut error = error.classified(ErrorKind::Provider);
        if let Some(code) = cause.provider_code() {
            error = error.with_provider_code(code, &[&client.api_key]);
        }
        return Ok(JobStatus::Failed(error.with_source(cause)));
    }
    Err(error)
}

/// Allows HTTP(S) only, excluding embedded credentials and URL fragments.
pub(super) fn parse_url(value: &str, stage: &'static str) -> Result<reqwest::Url, RathError> {
    let url = reqwest::Url::parse(value).map_err(|error| {
        RathError::from_native_error(ErrorKind::InvalidResponse, &error)
            .with_context(Provider::Fal, stage)
    })?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(failed(stage));
    }
    Ok(url)
}

/// Produces a diagnostic containing only a static operation stage.
pub(super) fn failed(stage: &'static str) -> RathError {
    RathError::new(
        ErrorKind::InvalidResponse,
        format!("invalid or missing {stage}"),
    )
    .with_context(Provider::Fal, stage)
}
