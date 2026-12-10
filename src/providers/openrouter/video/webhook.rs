//! Authentication and decoding of OpenRouter video terminal notifications.

use super::{OpenRouterVideoBackend, response};
use crate::video::{VideoEvent, VideoJobStatus};
use crate::{ErrorBody, ErrorKind, Provider, RathError};
use hmac::{Hmac, Mac};
use http::HeaderMap;
use serde_json::Value;
use sha2::Sha256;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const SECRET_ENV_SETTING: &str = "webhook_signing_secret_env";
const OPERATION: &str = "video webhook";

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::OpenRouter, OPERATION)
}

/// Checks the option without resolving the signing secret during video client construction.
pub(super) fn env_setting(value: Value) -> Result<String, RathError> {
    let Value::String(name) = value else {
        return Err(invalid(
            "webhook_signing_secret_env must name an environment variable",
        ));
    };
    validate_env_name(&name)?;
    Ok(name)
}

fn validate_env_name(name: &str) -> Result<(), RathError> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(invalid(
            "webhook_signing_secret_env must name an environment variable",
        ));
    }
    Ok(())
}

fn secret(name: &str) -> Result<String, RathError> {
    validate_env_name(name)?;
    let secret = std::env::var(name).map_err(|error| {
        invalid("OpenRouter webhook signing secret is unavailable")
            .with_source(crate::core::error::credential_cause(&error))
    })?;
    if secret.is_empty() {
        return Err(invalid(
            "OpenRouter webhook signing secret must not be empty",
        ));
    }
    Ok(secret)
}

fn now() -> Result<u64, RathError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_secs())
        .map_err(|_| invalid("system clock is before the Unix epoch"))
}

/// Returns the signed video job ID even when a terminal notification has no media.
pub(crate) fn verify_openrouter_video_webhook(
    signing_secret_env: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<String, RathError> {
    let secret = secret(signing_secret_env)?;
    let raw = authenticate(headers, body, &secret, now()?)?;
    event_fields(&raw, &[&secret])
        .map(|(id, _)| id.to_owned())
        .map_err(|error| event_error(error, body, &[&secret]))
}

/// Shares the identity verifier and decodes media only for a valid model-bound event.
pub(super) fn parse(
    backend: &OpenRouterVideoBackend,
    signing_secret_env: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<VideoEvent, RathError> {
    let secret = secret(signing_secret_env)?;
    let secrets = [secret.as_str(), backend.api_key.as_str()];
    let raw =
        authenticate(headers, body, &secret, now()?).map_err(|error| error.sanitized(&secrets))?;
    decode(backend, &raw, body, &secrets).map_err(|error| event_error(error, body, &secrets))
}

/// Verifies the MAC before reading the event from the original bytes.
fn authenticate(
    headers: &HeaderMap,
    body: &[u8],
    secret: &str,
    now: u64,
) -> Result<Value, RathError> {
    verify(headers, body, secret, now)?;
    serde_json::from_slice(body).map_err(|cause| {
        event_error(
            RathError::new(ErrorKind::Deserialize, "invalid OpenRouter webhook JSON")
                .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause)),
            body,
            &[secret],
        )
    })
}

/// Authenticates the exact raw body with one timestamp and one constant-time MAC comparison.
fn verify(headers: &HeaderMap, body: &[u8], secret: &str, now: u64) -> Result<(), RathError> {
    let mut values = headers.get_all("x-openrouter-signature").iter();
    let header = values
        .next()
        .filter(|_| values.next().is_none())
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| invalid("expected one OpenRouter webhook signature header"))?;
    let mut timestamp = None;
    let mut signature = None;
    for field in header.split(',').map(str::trim) {
        match field.split_once('=') {
            Some(("t", value)) if timestamp.is_none() => timestamp = Some(value),
            Some(("v1", value)) if signature.is_none() => signature = Some(value),
            _ => return Err(invalid("invalid OpenRouter webhook signature header")),
        }
    }
    let timestamp = timestamp
        .filter(|timestamp| timestamp.bytes().all(|byte| byte.is_ascii_digit()))
        .ok_or_else(|| invalid("invalid OpenRouter webhook timestamp"))?;
    let time: u64 = timestamp
        .parse()
        .map_err(|_| invalid("invalid OpenRouter webhook timestamp"))?;
    if time.abs_diff(now) > 300 {
        return Err(invalid(
            "OpenRouter webhook timestamp is outside the accepted window",
        ));
    }
    let mut digest = [0_u8; 32];
    let signature = signature
        .filter(|signature| {
            signature.len() == 64 && signature.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
        .ok_or_else(|| invalid("invalid OpenRouter webhook signature encoding"))?;
    for (offset, byte) in digest.iter_mut().enumerate() {
        let index = offset * 2;
        *byte = u8::from_str_radix(&signature[index..index + 2], 16)
            .map_err(|_| invalid("invalid OpenRouter webhook signature encoding"))?;
    }
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
        .map_err(|_| invalid("invalid OpenRouter webhook signing secret"))?;
    mac.update(timestamp.as_bytes());
    mac.update(b",");
    mac.update(body);
    mac.verify_slice(&digest)
        .map_err(|_| invalid("OpenRouter webhook signature verification failed"))
}

/// Links a known terminal notification to its authenticated video job identifier.
fn event_fields<'a>(raw: &'a Value, secrets: &[&str]) -> Result<(&'a str, &'a str), RathError> {
    let id = raw["data"]["id"]
        .as_str()
        .filter(|id| response::valid_id(id, secrets))
        .ok_or_else(|| RathError::invalid("invalid OpenRouter webhook job ID", raw))?;
    let status = raw["data"]["status"].as_str();
    let event_type = raw["type"]
        .as_str()
        .and_then(|kind| kind.strip_prefix("video.generation."));
    match (event_type, status) {
        (Some(kind @ ("completed" | "failed" | "cancelled" | "expired")), Some(status))
            if kind == status =>
        {
            Ok((id, status))
        }
        _ => Err(RathError::invalid(
            "invalid OpenRouter terminal video event",
            raw,
        )),
    }
}

/// Uses the same output rules as polling after signature and model validation.
fn decode(
    backend: &OpenRouterVideoBackend,
    raw: &Value,
    body: &[u8],
    secrets: &[&str],
) -> Result<VideoEvent, RathError> {
    let (id, state) = event_fields(raw, secrets)?;
    let data = &raw["data"];
    if let Some(model) = data.get("model").filter(|model| !model.is_null())
        && model.as_str() != Some(backend.model.as_str())
    {
        return Err(RathError::invalid("OpenRouter webhook model mismatch", raw));
    }
    let status = if state == "completed" {
        let mut endpoint = backend.videos_endpoint.clone();
        endpoint
            .path_segments_mut()
            .map_err(|_| super::invalid_base())?
            .push(id);
        let mut response = response::completed(&endpoint, data, raw, secrets)?;
        response.provider_cost = super::super::usage::webhook_cost(body)?;
        VideoJobStatus::Succeeded { response }
    } else {
        let failure = response::failure(OPERATION, state, data, raw, secrets);
        VideoJobStatus::Failed {
            message: failure.message().into(),
            raw_metadata: response::metadata(raw, secrets),
        }
    };
    Ok(VideoEvent::new(id.to_owned(), status))
}

/// Adds diagnostic evidence only after the body was authenticated.
fn event_error(error: RathError, body: &[u8], secrets: &[&str]) -> RathError {
    error
        .with_context(Provider::OpenRouter, OPERATION)
        .with_raw_body(ErrorBody::Complete(body.to_vec()))
        .sanitized(secrets)
}
