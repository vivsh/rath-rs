//! Authenticates provider notifications before extracting a job ID.
use super::response::{id_field, valid_id};
use crate::core::error::http as transport;
use crate::providers::webhook_keys::{decode_keys, hex_signature};
use crate::{ErrorKind, Provider, RathError};
use base64::{Engine, engine::general_purpose::STANDARD};
use ed25519_dalek::{Signature, VerifyingKey};
use hmac::{Hmac, Mac};
use http::HeaderMap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const OPERATION: &str = "generation webhook";

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

/// Resolves a caller-selected signing secret at verification time and authenticates a delivery.
pub(crate) fn verify_standard(
    provider: Provider,
    name: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<String, RathError> {
    let verify = || {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(invalid(
                "webhook signing secret must name an environment variable",
            ));
        }
        let secret = std::env::var(name).map_err(|cause| {
            invalid("webhook signing secret is unavailable")
                .with_source(crate::core::error::credential_cause(&cause))
        })?;
        standard_at(headers, body, &secret, now()?)?;
        job_id(body, id_field(&provider), &[&secret])
    };
    verify().map_err(|error| error.with_context(provider, OPERATION))
}

/// Verifies a Krea callback against the caller's destination and the provider's public keys.
pub(crate) async fn verify_krea(
    expected_url: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<String, RathError> {
    let result = verify_krea_at(
        "https://api.krea.ai/.well-known/jwks.json",
        expected_url,
        headers,
        body,
    );
    result
        .await
        .map_err(|error| error.with_context(Provider::Krea, OPERATION))
}

/// Fetches the Ed25519 keys after validating the signed headers and destination.
async fn verify_krea_at(
    keys_url: &str,
    expected_url: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<String, RathError> {
    let (message, signature) = krea_message(expected_url, headers, body, now()?)?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(10))
        .build()
        .map_err(|cause| transport::transport(Provider::Krea, OPERATION, cause, &[]))?;
    let keys = transport::mapped(
        client.get(keys_url),
        Provider::Krea,
        "Krea webhook keys",
        &[],
        decode_keys,
    )
    .await?;
    krea_id(&keys, &message, &signature, body, expected_url)
}

/// Validates the destination before constructing the exact Ed25519 signed message.
fn krea_message(
    expected_url: &str,
    headers: &HeaderMap,
    body: &[u8],
    now: u64,
) -> Result<(String, Signature), RathError> {
    crate::jobs::webhook_url(expected_url)?;
    let destination = required(headers, "x-krea-webhook-url")?;
    if destination != expected_url {
        return Err(invalid(
            "Krea callback destination differs from the registered URL",
        ));
    }
    let timestamp = required(headers, "x-krea-webhook-timestamp")?;
    check_timestamp(timestamp, now)?;
    let metadata = header(headers, "x-krea-webhook-metadata")?.unwrap_or_default();
    let signature = hex_signature(required(headers, "x-krea-webhook-signature")?)
        .ok_or_else(|| invalid("invalid Krea webhook signature encoding"))?;
    let mut hash = Sha256::new();
    hash.update(timestamp);
    hash.update(b"\n");
    hash.update(destination);
    hash.update(b"\n");
    hash.update(metadata);
    hash.update(b"\n");
    hash.update(body);
    Ok((format!("{:x}", hash.finalize()), signature))
}

fn krea_id(
    keys: &[VerifyingKey],
    message: &str,
    signature: &Signature,
    body: &[u8],
    expected_url: &str,
) -> Result<String, RathError> {
    if !keys
        .iter()
        .any(|key| key.verify_strict(message.as_bytes(), signature).is_ok())
    {
        return Err(invalid("Krea webhook signature verification failed"));
    }
    job_id(body, "job_id", &[expected_url])
}

fn now() -> Result<u64, RathError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_secs())
        .map_err(|_| invalid("system clock is before the Unix epoch"))
}

/// Rejects duplicate and invalid signed headers without retaining their contents.
fn header<'a>(headers: &'a HeaderMap, name: &str) -> Result<Option<&'a str>, RathError> {
    let mut values = headers.get_all(name).iter();
    values
        .next()
        .map(|value| {
            if values.next().is_some() || value.as_bytes().len() > 4096 {
                return Err(invalid("duplicate or oversized signed webhook header"));
            }
            value
                .to_str()
                .map_err(|_| invalid("invalid signed webhook header"))
        })
        .transpose()
}

fn required<'a>(headers: &'a HeaderMap, name: &str) -> Result<&'a str, RathError> {
    header(headers, name)?
        .filter(|value| !value.is_empty())
        .ok_or_else(|| invalid("missing signed webhook header"))
}

fn check_timestamp(timestamp: &str, now: u64) -> Result<(), RathError> {
    let valid = timestamp.bytes().all(|b| b.is_ascii_digit())
        && timestamp
            .parse::<u64>()
            .is_ok_and(|time| time.abs_diff(now) <= 300);
    if !valid {
        return Err(invalid(
            "webhook timestamp is invalid or outside the accepted window",
        ));
    }
    Ok(())
}

/// Verifies the Standard Webhooks bytes with any valid v1 signature during key rotation.
fn standard_at(headers: &HeaderMap, body: &[u8], secret: &str, now: u64) -> Result<(), RathError> {
    let id = required(headers, "webhook-id")?;
    let timestamp = required(headers, "webhook-timestamp")?;
    let signatures = required(headers, "webhook-signature")?;
    check_timestamp(timestamp, now)?;
    if !id
        .bytes()
        .all(|byte| byte.is_ascii_graphic() && byte != b'.')
    {
        return Err(invalid("invalid webhook delivery ID"));
    }
    let key = secret
        .strip_prefix("whsec_")
        .and_then(|value| STANDARD.decode(value).ok())
        .filter(|key| !key.is_empty())
        .ok_or_else(|| invalid("invalid Standard Webhooks signing secret"))?;
    let mut mac =
        Hmac::<Sha256>::new_from_slice(&key).map_err(|_| invalid("invalid webhook MAC key"))?;
    mac.update(id.as_bytes());
    mac.update(b".");
    mac.update(timestamp.as_bytes());
    mac.update(b".");
    mac.update(body);
    let valid = signatures
        .split_ascii_whitespace()
        .filter_map(|entry| entry.strip_prefix("v1,"))
        .filter_map(|value| STANDARD.decode(value).ok())
        .any(|value| mac.clone().verify_slice(&value).is_ok());
    if !valid {
        return Err(invalid("webhook signature verification failed"));
    }
    Ok(())
}

fn job_id(body: &[u8], field: &str, secrets: &[&str]) -> Result<String, RathError> {
    let raw: Value = serde_json::from_slice(body).map_err(|cause| {
        RathError::new(ErrorKind::Deserialize, "invalid authenticated webhook JSON")
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
    })?;
    raw[field]
        .as_str()
        .filter(|id| valid_id(id, secrets))
        .map(str::to_owned)
        .ok_or_else(|| invalid("missing or invalid authenticated webhook job ID"))
}

#[cfg(test)]
#[path = "tests/webhook.rs"]
mod tests;
