//! Decodes queue acknowledgements, terminal evidence, and safe media output locations.
use super::request::replicate_model;
use crate::{ErrorKind, JobStatus, Provider, RathError};
use serde_json::Value;

pub(super) fn valid_id(id: &str, secrets: &[&str]) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
        && !contains_secret(id, secrets)
}

fn contains_secret(value: &str, secrets: &[&str]) -> bool {
    secrets
        .iter()
        .any(|key| !key.is_empty() && value.contains(key))
}

pub(super) fn job(provider: &Provider, mut value: Value) -> Result<Value, RathError> {
    if *provider == Provider::WaveSpeed {
        match value["code"].as_u64() {
            Some(200..=299) if value["data"].is_object() => return Ok(value["data"].take()),
            Some(408 | 500..=599) => {
                return Err(RathError::new(
                    ErrorKind::Transport,
                    "WaveSpeed reported a temporary API error",
                ));
            }
            Some(code) if !(200..=299).contains(&code) => {
                return Err(RathError::new(
                    ErrorKind::Provider,
                    "WaveSpeed rejected the API request",
                ));
            }
            _ => {}
        }
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "expected a WaveSpeed prediction envelope",
        ));
    }
    if value.is_object() {
        Ok(value)
    } else {
        Err(RathError::new(
            ErrorKind::InvalidResponse,
            "expected a provider job object",
        ))
    }
}

pub(super) fn id_field(provider: &Provider) -> &'static str {
    match provider {
        Provider::Krea => "job_id",
        _ => "id",
    }
}

/// Validates the ID and any echoed route information the provider guarantees.
pub(super) fn check_job<'a>(
    provider: &Provider,
    model: &str,
    job: &'a Value,
    expected: Option<&str>,
    secrets: &[&str],
) -> Result<&'a str, RathError> {
    let id = job[id_field(provider)]
        .as_str()
        .filter(|id| valid_id(id, secrets))
        .ok_or_else(|| RathError::new(ErrorKind::InvalidResponse, "missing or invalid job ID"))?;
    if expected.is_some_and(|expected| expected != id) {
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "provider returned a different job ID",
        ));
    }
    if matches!(provider, Provider::WaveSpeed | Provider::Replicate)
        && job
            .get("model")
            .is_some_and(|value| value.as_str() != Some(replicate_model(model).0))
    {
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "provider returned a different model for the job",
        ));
    }
    if *provider == Provider::Replicate
        && let Some(version) = replicate_model(model).1
        && job["version"].as_str() != Some(version)
    {
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "provider did not confirm the pinned model version",
        ));
    }
    Ok(id)
}

/// Separates terminal generation failures from transport and malformed status responses.
pub(super) fn status_decoded<T>(
    provider: &Provider,
    operation: &'static str,
    job: &Value,
    retry_after: Option<String>,
    secrets: &[&str],
    decode: impl FnOnce(&Value) -> Result<T, RathError>,
) -> Result<JobStatus<T>, RathError> {
    let status = job["status"]
        .as_str()
        .ok_or_else(|| RathError::invalid("missing job status", job))?;
    match (provider, status) {
        (Provider::WaveSpeed, "created" | "queued")
        | (Provider::Krea, "backlogged" | "queued" | "scheduled")
        | (Provider::Replicate, "starting") => Ok(JobStatus::Queued {
            queue_position: None,
            retry_after,
        }),
        (Provider::WaveSpeed | Provider::Replicate, "processing")
        | (Provider::Krea, "processing" | "sampling" | "intermediate-complete" | "finalizing") => {
            Ok(JobStatus::Running { retry_after })
        }
        (Provider::WaveSpeed | Provider::Krea, "completed")
        | (Provider::Replicate, "succeeded") => Ok(JobStatus::Succeeded(decode(job)?)),
        (Provider::WaveSpeed, "failed" | "cancelled" | "timeout" | "deleted")
        | (Provider::Krea, "failed" | "cancelled")
        | (Provider::Replicate, "failed" | "canceled" | "aborted") => Ok(JobStatus::Failed(
            crate::core::error::provider_failure(provider.clone(), operation, job, secrets),
        )),
        (Provider::WaveSpeed, status) if !status.trim().is_empty() => {
            Ok(JobStatus::Running { retry_after })
        }
        _ => Err(RathError::invalid("unrecognized provider job status", job)),
    }
}

pub(super) fn media_outputs(
    provider: &Provider,
    job: &Value,
    secrets: &[&str],
) -> Result<Vec<String>, RathError> {
    let media = match provider {
        Provider::WaveSpeed => &job["outputs"],
        Provider::Krea => job["result"].get("urls").unwrap_or(&job["result"]),
        _ => &job["output"],
    };
    outputs(media, secrets)
}

/// Accepts an ordered URL array or a single URL and rejects incomplete or invalid outputs.
pub(super) fn outputs(value: &Value, secrets: &[&str]) -> Result<Vec<String>, RathError> {
    let values = match value {
        Value::String(_) => std::slice::from_ref(value),
        Value::Array(values) if !values.is_empty() => values,
        _ => {
            return Err(RathError::new(
                ErrorKind::InvalidResponse,
                "completed job has no media output",
            ));
        }
    };
    values
        .iter()
        .map(|value| {
            let url = value.as_str().ok_or_else(|| {
                RathError::new(
                    ErrorKind::InvalidResponse,
                    "media output is not a URL string",
                )
            })?;
            if contains_secret(url, secrets)
                || (crate::images::ImageData::Url { url: url.into() })
                    .validate_reference()
                    .is_err()
            {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "invalid media output URL",
                ));
            }
            Ok(url.into())
        })
        .collect()
}

/// Resolves a declared hosted result layout or the provider's standard output shape.
pub(super) fn projected_urls(
    provider: &Provider,
    job: &Value,
    key: &str,
    projection: Option<&crate::registry::FileResult>,
    prefix: &str,
    mime: &str,
) -> Result<Vec<String>, RathError> {
    if let Some(projection) = projection
        && let Some(files) = projection.project(job, prefix, mime, key)?
    {
        return files
            .into_iter()
            .map(|file| match file {
                crate::core::media::File::Url(url) => Ok(url.to_owned()),
                crate::core::media::File::Inline { .. } => Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "queued media transport expects hosted file results",
                )),
            })
            .collect();
    }
    media_outputs(provider, job, &[key])
}
