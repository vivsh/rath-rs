//! Explicit two-step upload; temporary storage credentials never enter generation requests.
use super::Backend;
use crate::core::error::http;
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use reqwest::{
    Url,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use serde_json::{Value, json};
use std::sync::Arc;

const OPERATION: &str = "media upload";
const LIMIT: usize = 200 * 1024 * 1024;

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::WaveSpeed, OPERATION)
}

fn malformed(message: &str) -> RathError {
    RathError::new(ErrorKind::InvalidResponse, message).with_context(Provider::WaveSpeed, OPERATION)
}

/// Uploads encoded media using a short-lived WaveSpeed upload ticket.
/// The model locator supplies credentials and the API origin. The caller owns the returned URL.
/// Requests with unsupported MIME types, empty media, or more than 200 MiB fail before I/O.
/// No generation is submitted.
pub async fn upload(model_url: &str, mime_type: &str, bytes: &[u8]) -> Result<String, RathError> {
    let url = ModelUrl::parse(model_url)?;
    upload_resolved(&url, mime_type, bytes).await
}

pub(crate) fn validate_upload(
    url: &ModelUrl,
    mime_type: &str,
    bytes: &[u8],
) -> Result<&'static str, RathError> {
    if url.provider() != &Provider::WaveSpeed {
        return Err(invalid("upload requires a WaveSpeed model locator"));
    }
    if bytes.is_empty() || bytes.len() > LIMIT {
        return Err(invalid("WaveSpeed upload requires 1 byte to 200 MiB"));
    }
    let extension = match mime_type {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/flac" => "flac",
        "audio/ogg" => "ogg",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a",
        "audio/aac" => "aac",
        "audio/webm" => "webm",
        "image/jpeg" => "jpg",
        "image/png" => "png",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "video/quicktime" => "mov",
        _ => return Err(invalid("unsupported WaveSpeed media upload MIME type")),
    };
    Ok(extension)
}

pub(crate) async fn upload_resolved(
    url: &ModelUrl,
    mime_type: &str,
    bytes: &[u8],
) -> Result<String, RathError> {
    let extension = validate_upload(url, mime_type, bytes)?;
    let backend = Backend::new(url, None, Arc::new(()), OPERATION)?;
    let request = backend.http.post(backend.url(["media", "uploads"])?).bearer_auth(&backend.key)
        .json(&json!({"filename":format!("media.{extension}"), "size":bytes.len(), "content_type":mime_type}));
    let reply = http::send(request, Provider::WaveSpeed, OPERATION, &[&backend.key]).await?;
    // The ticket response contains short-lived credentials. Never retain its body as error evidence.
    if !reply.status().is_success() {
        return Err(status_error(
            reply.status(),
            "WaveSpeed upload ticket request failed",
        ));
    }
    let ticket = reply.json::<Value>().await.map_err(|cause| {
        malformed("invalid WaveSpeed upload ticket JSON").with_source(RathError::from_native_error(
            ErrorKind::Deserialize,
            &cause.without_url(),
        ))
    })?;
    if !ticket["code"]
        .as_u64()
        .is_some_and(|code| (200..300).contains(&code))
        || ticket["data"]["size"].as_u64() != Some(bytes.len() as u64)
    {
        return Err(malformed(
            "WaveSpeed upload ticket did not confirm the requested size",
        ));
    }
    let data = &ticket["data"];
    let instructions = &data["upload"];
    if instructions["method"] != "PUT" {
        return Err(malformed("WaveSpeed upload ticket requires PUT"));
    }
    let download = ticket_url(&data["download_url"], &backend)?;
    let target = ticket_url(&instructions["url"], &backend)?;
    let headers = ticket_headers(&instructions["headers"], mime_type, &backend.key)?;
    let result = backend
        .http
        .put(target)
        .headers(headers)
        .body(bytes.to_vec())
        .send()
        .await
        .map_err(|cause| {
            http::transport(
                Provider::WaveSpeed,
                OPERATION,
                cause.without_url(),
                &[&backend.key],
            )
        })?;
    if !result.status().is_success() {
        return Err(status_error(
            result.status(),
            "WaveSpeed media storage PUT failed",
        ));
    }
    Ok(download.into())
}

fn status_error(status: reqwest::StatusCode, message: &str) -> RathError {
    // Avoid response bodies or headers that may echo signing credentials.
    RathError::new(
        ErrorKind::Http,
        format!("{message} (HTTP {})", status.as_u16()),
    )
    .with_context(Provider::WaveSpeed, OPERATION)
    .with_http_status(status.as_u16())
}

fn ticket_url(value: &Value, backend: &Backend<()>) -> Result<Url, RathError> {
    let url = value
        .as_str()
        .filter(|value| !value.contains(&backend.key))
        .and_then(|value| crate::core::media::url(value).ok())
        .ok_or_else(|| malformed("invalid upload ticket URL"))?;
    if url.scheme() != "https"
        && !(url.origin() == backend.base.origin()
            && url
                .host_str()
                .is_some_and(|host| matches!(host, "localhost" | "127.0.0.1" | "[::1]")))
    {
        return Err(malformed("upload ticket URL must use HTTPS"));
    }
    Ok(url)
}

fn ticket_headers(value: &Value, mime_type: &str, key: &str) -> Result<HeaderMap, RathError> {
    let object = value
        .as_object()
        .ok_or_else(|| malformed("missing upload ticket headers"))?;
    let mut headers = HeaderMap::new();
    for (name, value) in object {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| malformed("invalid ticket header name"))?;
        if matches!(
            name.as_str(),
            "authorization"
                | "proxy-authorization"
                | "cookie"
                | "host"
                | "content-length"
                | "transfer-encoding"
                | "connection"
        ) {
            return Err(malformed("unsafe upload ticket header"));
        }
        let value = value
            .as_str()
            .filter(|v| !v.contains(key))
            .and_then(|v| HeaderValue::from_str(v).ok())
            .ok_or_else(|| malformed("invalid upload ticket header value"))?;
        if headers.insert(name, value).is_some() {
            return Err(malformed("duplicate upload ticket header"));
        }
    }
    if headers.get("content-type").and_then(|v| v.to_str().ok()) != Some(mime_type) {
        return Err(malformed(
            "upload ticket content type differs from supplied MIME type",
        ));
    }
    Ok(headers)
}
