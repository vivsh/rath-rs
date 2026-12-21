//! Verifies Fal completion notifications without retaining keys or job state.
use super::{FalClient, video};
use crate::core::error::http as transport;
use crate::core::{ErrorBody, ErrorKind, Provider, RathError};
use crate::providers::webhook_keys::{decode_keys, hex_signature};
use crate::video::{VideoEvent, VideoJobStatus};
use ed25519_dalek::{Signature, VerifyingKey};
use http::HeaderMap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const JWKS_URL: &str = "https://rest.fal.ai/.well-known/jwks.json";
const OPERATION: &str = "queue webhook";

/// Authenticates the original fal callback bytes and returns the stable queue `request_id`.
/// Success, failure and unavailable result payloads can all identify the receipt. The caller
/// matches it to an owned job and handles duplicate deliveries. Verification rejects missing,
/// duplicate or stale signed headers and invalid signatures; fetching fal's trusted keys can fail.
pub async fn verify_webhook(headers: &HeaderMap, raw_body: &[u8]) -> Result<String, RathError> {
    verified_envelope(headers, raw_body, JWKS_URL, now()?)
        .await
        .map(|(id, _)| id)
}

fn now() -> Result<u64, RathError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_secs())
        .map_err(|_| invalid("system clock is before the Unix epoch"))
}

/// Verifies the same queue envelope as the public ID verifier, then decodes typed video output.
pub(super) async fn parse<const CUSTOM: bool>(
    client: &FalClient<
        impl crate::registry::Translator<crate::video::VideoRequest> + ?Sized,
        CUSTOM,
    >,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<VideoEvent, RathError> {
    parse_at(client, headers, body, JWKS_URL, now()?).await
}

/// Private clock and key-service injection keeps signed callback tests offline.
async fn parse_at<const CUSTOM: bool>(
    client: &FalClient<
        impl crate::registry::Translator<crate::video::VideoRequest> + ?Sized,
        CUSTOM,
    >,
    headers: &HeaderMap,
    body: &[u8],
    jwks_url: &str,
    now: u64,
) -> Result<VideoEvent, RathError> {
    let (job_id, raw) = verified_envelope(headers, body, jwks_url, now)
        .await
        .map_err(|error| error.sanitized(&[&client.api_key]))?;
    decode(client, job_id, raw).map_err(|error| {
        error
            .with_context(Provider::Fal, "video webhook")
            .with_raw_body(ErrorBody::Complete(body.to_vec()))
            .sanitized(&[&client.api_key])
    })
}

/// Only authenticated bytes can supply the queue ID or be retained as diagnostic evidence.
async fn verified_envelope(
    headers: &HeaderMap,
    body: &[u8],
    jwks_url: &str,
    now: u64,
) -> Result<(String, Value), RathError> {
    let (message, signature) = signed_message(headers, body, now)?;
    let keys = fetch_keys(jwks_url).await?;
    verify(&keys, &message, &signature)?;
    envelope(body).map_err(|error| {
        error
            .with_context(Provider::Fal, OPERATION)
            .with_raw_body(ErrorBody::Complete(body.to_vec()))
    })
}

/// Parses each signed header once and constructs the exact provider-defined signed message.
fn signed_message(
    headers: &HeaderMap,
    body: &[u8],
    now: u64,
) -> Result<(Vec<u8>, Signature), RathError> {
    let request_id = header(headers, "x-fal-webhook-request-id")?;
    let user_id = header(headers, "x-fal-webhook-user-id")?;
    let timestamp = header(headers, "x-fal-webhook-timestamp")?;
    if !timestamp.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid("invalid webhook timestamp"));
    }
    let seconds: u64 = timestamp
        .parse()
        .map_err(|_| invalid("invalid webhook timestamp"))?;
    if now.abs_diff(seconds) > 300 {
        return Err(invalid("webhook timestamp is outside the accepted window"));
    }
    let encoded = header(headers, "x-fal-webhook-signature")?;
    let signature = signature(encoded)?;
    let hash = Sha256::digest(body);
    Ok((
        format!("{request_id}\n{user_id}\n{timestamp}\n{hash:x}").into_bytes(),
        signature,
    ))
}

/// HeaderMap preserves duplicates, which are rejected instead of selecting an ambiguous value.
fn header<'a>(headers: &'a HeaderMap, name: &str) -> Result<&'a str, RathError> {
    let mut values = headers.get_all(name).iter();
    let value = values
        .next()
        .ok_or_else(|| invalid("missing signed webhook header"))?;
    if values.next().is_some() {
        return Err(invalid("duplicate signed webhook header"));
    }
    let value = value
        .to_str()
        .map_err(|_| invalid("invalid signed webhook header"))?;
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(invalid("invalid signed webhook header"));
    }
    Ok(value)
}

/// Decodes exactly 64 signature bytes without adding a separate hex dependency.
fn signature(encoded: &str) -> Result<Signature, RathError> {
    hex_signature(encoded).ok_or_else(|| invalid("invalid webhook signature encoding"))
}

/// Fetches only trusted public keys; no Fal API key, redirects, retries, or cache.
async fn fetch_keys(url: &str) -> Result<Vec<VerifyingKey>, RathError> {
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|error| transport::transport(Provider::Fal, OPERATION, error, &[]))?;
    transport::mapped(
        http.get(url),
        Provider::Fal,
        "queue webhook keys",
        &[],
        decode_keys,
    )
    .await
}

/// Accepts a strict signature from any current signing key, including during rotation.
fn verify(keys: &[VerifyingKey], message: &[u8], signature: &Signature) -> Result<(), RathError> {
    if keys
        .iter()
        .any(|key| key.verify_strict(message, signature).is_ok())
    {
        Ok(())
    } else {
        Err(invalid("webhook signature verification failed"))
    }
}

/// Reads the queue ID from the signed JSON body; the gateway can assign a different ID per attempt.
fn envelope(body: &[u8]) -> Result<(String, Value), RathError> {
    let raw: Value = serde_json::from_slice(body).map_err(|cause| {
        RathError::new(ErrorKind::Deserialize, "invalid authenticated webhook JSON")
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
    })?;
    let job_id = raw
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|id| {
            !id.is_empty()
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        })
        .ok_or_else(|| RathError::invalid("missing or invalid webhook request_id", &raw))?
        .to_owned();
    Ok((job_id, raw))
}

/// Decodes typed video output after authentication, preserving incomplete-output diagnostics.
fn decode<const CUSTOM: bool>(
    client: &FalClient<
        impl crate::registry::Translator<crate::video::VideoRequest> + ?Sized,
        CUSTOM,
    >,
    job_id: String,
    raw: Value,
) -> Result<VideoEvent, RathError> {
    if raw
        .get("payload_error")
        .is_some_and(|value| !value.is_null())
    {
        return Err(RathError::invalid(
            "webhook payload unavailable; reconcile the submitted job",
            &raw,
        ));
    }
    let status = match raw.get("status").and_then(Value::as_str) {
        Some("OK") => success(client, &job_id, raw)?,
        Some("ERROR") => video::video_failure(&raw, client)
            .ok_or_else(|| RathError::invalid("webhook ERROR is missing error details", &raw))?,
        _ => return Err(RathError::invalid("unknown webhook status", &raw)),
    };
    Ok(VideoEvent { job_id, status })
}

/// Shares polling's media decoder but retains the complete authenticated notification as metadata.
fn success<const CUSTOM: bool>(
    client: &FalClient<
        impl crate::registry::Translator<crate::video::VideoRequest> + ?Sized,
        CUSTOM,
    >,
    request_id: &str,
    raw: Value,
) -> Result<VideoJobStatus, RathError> {
    if raw.get("error").is_some_and(|value| !value.is_null()) {
        return Err(RathError::invalid(
            "webhook OK contains contradictory error details",
            &raw,
        ));
    }
    let payload = raw
        .get("payload")
        .filter(|value| value.is_object())
        .ok_or_else(|| RathError::invalid("webhook OK is missing its output payload", &raw))?;
    if payload.get("error").is_some_and(|value| !value.is_null()) {
        return Err(RathError::invalid(
            "webhook OK contains a failed output payload",
            &raw,
        ));
    }
    let mut status = video::completed_video(payload.clone(), client)?;
    if let VideoJobStatus::Succeeded { response } = &mut status {
        response.provider_request_id = Some(request_id.to_owned());
        response.raw_metadata = Some(raw);
    }
    Ok(status)
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::Fal, OPERATION)
}

#[cfg(test)]
#[path = "tests/webhook.rs"]
mod tests;
