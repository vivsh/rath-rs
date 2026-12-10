//! Optional Standard Webhooks verification for project-registered Gemini video callbacks.
use super::{super::media, response};
use crate::video::{VideoData, VideoEvent, VideoJobStatus, VideoOptions, VideoResponse};
use crate::{ErrorBody, ErrorKind, ModelUrl, Provider, RathError};
use base64::{Engine, engine::general_purpose::STANDARD};
use hmac::{Hmac, Mac};
use http::HeaderMap;
use serde_json::{Value, json};
use sha2::Sha256;
use std::time::{SystemTime, UNIX_EPOCH};

const ENV_SETTING: &str = "webhook_signing_secret_env";
const OPERATION: &str = "video webhook";

/// Reads only the configured variable name; generation never transports this local setting.
pub(super) fn configured_env(options: &VideoOptions) -> Result<Option<&str>, RathError> {
    let Some(value) = options
        .provider_config
        .as_ref()
        .and_then(|value| value.get(ENV_SETTING))
    else {
        return Ok(None);
    };
    let name = value
        .as_str()
        .filter(|name| valid_env_name(name))
        .ok_or_else(|| {
            media::invalid("webhook_signing_secret_env must name an environment variable")
        })?;
    Ok(Some(name))
}

fn valid_env_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn signing_secret(name: &str) -> Result<String, RathError> {
    if !valid_env_name(name) {
        return Err(media::invalid(
            "webhook_signing_secret_env must name an environment variable",
        ));
    }
    std::env::var(name).map_err(|error| {
        media::invalid("Gemini webhook signing-secret environment variable is unavailable")
            .with_source(crate::core::error::credential_cause(&error))
    })
}

fn now() -> Result<u64, RathError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_secs())
        .map_err(|_| media::invalid("system clock is before the Unix epoch"))
}

/// Returns the authenticated operation name for a project-registered callback.
pub(crate) fn verify_gemini_video_webhook(
    signing_secret_env: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<String, RathError> {
    let secret = signing_secret(signing_secret_env)?;
    let credentials = &[
        secret.as_str(),
        secret.strip_prefix("whsec_").unwrap_or(&secret),
    ];
    (|| {
        verify(headers, body, &secret, now()?)?;
        let raw = event_body(body)?;
        event_id(&raw).map(str::to_owned)
    })()
    .map_err(|error: RathError| {
        error
            .with_context(Provider::Gemini, OPERATION)
            .sanitized(credentials)
    })
}

/// Resolves the caller-owned secret only for this parse; no callback/key state is retained.
pub(super) fn parse(
    url: &ModelUrl,
    options: &VideoOptions,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<VideoEvent, RathError> {
    let name = configured_env(options)?.ok_or_else(|| {
        RathError::unsupported(
            Provider::Gemini,
            "video webhook verification is not configured",
        )
    })?;
    parse_at(url, headers, body, &signing_secret(name)?, now()?)
}

/// Provides deterministic verification without exposing caller-chosen clocks as public API.
fn parse_at(
    url: &ModelUrl,
    headers: &HeaderMap,
    body: &[u8],
    secret: &str,
    now: u64,
) -> Result<VideoEvent, RathError> {
    let credentials = &[
        url.api_key.as_deref().unwrap_or_default(),
        secret,
        secret.strip_prefix("whsec_").unwrap_or(secret),
    ];
    verify(headers, body, secret, now).map_err(|error| {
        error
            .with_context(Provider::Gemini, OPERATION)
            .sanitized(credentials)
    })?;
    decode(url, body, header(headers, "webhook-id")?).map_err(|error| {
        error
            .with_context(Provider::Gemini, OPERATION)
            .with_raw_body(ErrorBody::Complete(body.to_vec()))
            .sanitized(credentials)
    })
}

/// Authenticates the exact bytes with constant-time MAC comparison before interpreting JSON.
fn verify(headers: &HeaderMap, body: &[u8], secret: &str, now: u64) -> Result<(), RathError> {
    let id = header(headers, "webhook-id")?;
    let timestamp = header(headers, "webhook-timestamp")?;
    let signatures = header(headers, "webhook-signature")?;
    if !timestamp.bytes().all(|b| b.is_ascii_digit()) {
        return Err(media::invalid("invalid webhook timestamp"));
    }
    let seconds = timestamp
        .parse::<u64>()
        .map_err(|_| media::invalid("invalid webhook timestamp"))?;
    if now.abs_diff(seconds) > 300 {
        return Err(media::invalid(
            "webhook timestamp is outside the accepted window",
        ));
    }
    let key = STANDARD
        .decode(secret.strip_prefix("whsec_").unwrap_or(secret))
        .map_err(|_| media::invalid("invalid webhook signing-secret encoding"))?;
    if key.is_empty() {
        return Err(media::invalid("empty webhook signing secret"));
    }
    let mut mac = Hmac::<Sha256>::new_from_slice(&key)
        .map_err(|_| media::invalid("invalid webhook signing secret"))?;
    mac.update(id.as_bytes());
    mac.update(b".");
    mac.update(timestamp.as_bytes());
    mac.update(b".");
    mac.update(body);
    for candidate in signatures.split_ascii_whitespace() {
        if let Some(encoded) = candidate.strip_prefix("v1,")
            && let Ok(signature) = STANDARD.decode(encoded)
            && mac.clone().verify_slice(&signature).is_ok()
        {
            return Ok(());
        }
    }
    Err(media::invalid("webhook signature verification failed"))
}

/// Rejects ambiguous duplicate headers while permitting signature lists in one signed header.
fn header<'a>(headers: &'a HeaderMap, name: &str) -> Result<&'a str, RathError> {
    let mut values = headers.get_all(name).iter();
    let value = values
        .next()
        .ok_or_else(|| media::invalid("missing signed webhook header"))?;
    if values.next().is_some() {
        return Err(media::invalid("duplicate signed webhook header"));
    }
    let value = value
        .to_str()
        .map_err(|_| media::invalid("invalid signed webhook header"))?;
    if value.is_empty()
        || !value
            .bytes()
            .all(|b| b.is_ascii_graphic() || (name == "webhook-signature" && b == b' '))
    {
        return Err(media::invalid("invalid signed webhook header"));
    }
    Ok(value)
}

/// Converts only an authenticated video completion into the existing event/status contract.
fn decode(url: &ModelUrl, body: &[u8], delivery_id: &str) -> Result<VideoEvent, RathError> {
    let raw = event_body(body)?;
    let id = event_id(&raw)?;
    response::operation_url(url, id)?;
    let uri = raw
        .pointer("/data/output_file_uri")
        .and_then(Value::as_str)
        .ok_or_else(|| RathError::invalid("missing video webhook output URI", &raw))?;
    response::video_uri(uri)?;
    Ok(VideoEvent::new(
        id.into(),
        VideoJobStatus::Succeeded {
            response: VideoResponse::new(vec![VideoData::Url { url: uri.into() }])
                .with_provider(crate::Provider::Gemini)
                .with_raw_metadata(json!({"event":raw, "webhook_id":delivery_id})),
        },
    ))
}

/// Accepts the supported completion envelope after signature verification.
fn event_body(body: &[u8]) -> Result<Value, RathError> {
    let raw: Value = serde_json::from_slice(body).map_err(|_| {
        RathError::new(ErrorKind::Deserialize, "invalid authenticated webhook JSON")
    })?;
    if raw["type"].as_str() != Some("video.generated") {
        return Err(RathError::invalid(
            "unsupported Gemini webhook event type",
            &raw,
        ));
    }
    if raw["version"].as_str() != Some("v1") {
        return Err(RathError::invalid(
            "unsupported Gemini webhook envelope version",
            &raw,
        ));
    }
    Ok(raw)
}

fn event_id(raw: &Value) -> Result<&str, RathError> {
    raw.pointer("/data/id")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| RathError::invalid("missing video webhook operation ID", raw))
}

#[cfg(test)]
#[path = "tests/webhook.rs"]
mod tests;
