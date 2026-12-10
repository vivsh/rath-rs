//! Shared stateless request/response diagnostics using the adapter's existing HTTP client.
use super::{ErrorBody, ErrorKind, RathError, normalize::details};
use crate::core::Provider;
use reqwest::{RequestBuilder, Response, header::HeaderValue};
use serde_json::Value;

/// Normalizes transport errors without flattening their source chain.
pub(crate) fn transport(
    provider: Provider,
    operation: &'static str,
    error: reqwest::Error,
    secrets: &[&str],
) -> RathError {
    let kind = if error.is_timeout() {
        ErrorKind::Timeout
    } else {
        ErrorKind::Transport
    };
    RathError::from_native_error(kind, &error)
        .with_context(provider, operation)
        .sanitized(secrets)
}

/// Sends once. Existing adapter authentication, endpoint selection and retry policy are preserved.
pub(crate) async fn send(
    request: RequestBuilder,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
) -> Result<Response, RathError> {
    request
        .send()
        .await
        .map_err(|error| transport(provider, operation, error, secrets))
}

/// Reads bytes incrementally, retaining status, identifiers and partial bytes when transfer fails.
pub(crate) async fn read(
    mut response: Response,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
) -> Result<Vec<u8>, RathError> {
    let mut bytes = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => bytes.extend_from_slice(&chunk),
            Ok(None) => break,
            Err(cause) => {
                let error = RathError::new(
                    error_kind(&cause),
                    "response transfer failed; incomplete response details available",
                )
                .with_context(provider, operation)
                .with_source(RathError::from_native_error(error_kind(&cause), &cause));
                return Err(enrich(
                    error,
                    metadata(&response),
                    ErrorBody::Incomplete(bytes),
                    secrets,
                ));
            }
        }
    }
    if !response.status().is_success() {
        let mut error = RathError::new(
            ErrorKind::Http,
            "request failed; response details available",
        )
        .with_context(provider, operation);
        let meta = metadata(&response);
        error.inner.request_id = meta.1.as_ref().map(header_text);
        attach_details(&mut error, &bytes);
        return Err(enrich(error, meta, ErrorBody::Complete(bytes), secrets));
    }
    Ok(bytes)
}

/// Validates binary response content before returning bytes, preserving the response on failure.
pub(crate) async fn read_checked(
    response: Response,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    validate: impl FnOnce(&[u8]) -> Result<(), RathError>,
) -> Result<Vec<u8>, RathError> {
    let meta = metadata(&response);
    let bytes = read(response, provider, operation, secrets).await?;
    if let Err(error) = validate(&bytes) {
        return Err(enrich(error, meta, ErrorBody::Complete(bytes), secrets));
    }
    Ok(bytes)
}

/// Borrows/clones only selected headers; no error snapshot is allocated on successful responses.
pub(crate) fn metadata(response: &Response) -> (u16, Option<HeaderValue>, Option<HeaderValue>) {
    let request_id = request_id_header(response).cloned();
    (
        response.status().as_u16(),
        request_id,
        response.headers().get("retry-after").cloned(),
    )
}

fn request_id_header(response: &Response) -> Option<&HeaderValue> {
    [
        "request-id",
        "x-request-id",
        "x-goog-request-id",
        "x-fal-request-id",
    ]
    .into_iter()
    .find_map(|name| response.headers().get(name))
}

/// Copies only the selected correlation header and redacts bound credentials.
pub(crate) fn request_id(response: &Response, secrets: &[&str]) -> Option<String> {
    request_id_header(response).map(|v| super::redact::text(&header_text(v), secrets))
}

/// Keeps non-text metadata losslessly inspectable using byte escapes rather than dropping it.
fn header_text(value: &reqwest::header::HeaderValue) -> String {
    value
        .to_str()
        .map(str::to_owned)
        .unwrap_or_else(|_| value.as_bytes().escape_ascii().to_string())
}

/// Extracts useful provider messages; malformed error bodies retain the decoding cause.
fn attach_details(error: &mut RathError, bytes: &[u8]) {
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => details(error, &value),
        Err(cause) => {
            error.inner.source = Some(RathError::from_native_error(ErrorKind::Deserialize, &cause))
        }
    }
}

fn error_kind(error: &reqwest::Error) -> ErrorKind {
    if error.is_timeout() {
        ErrorKind::Timeout
    } else {
        ErrorKind::Transport
    }
}

/// Decodes and maps a response while preserving original bytes and headers on semantic failure.
pub(crate) async fn mapped<T>(
    request: RequestBuilder,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value) -> Result<T, RathError>,
) -> Result<T, RathError> {
    let response = send(request, provider.clone(), operation, secrets).await?;
    decode_success(response, provider, operation, secrets, |value, _| {
        decode(value)
    })
    .await
}

/// Attaches a successful generation's request ID while preserving the normal error path.
pub(crate) async fn mapped_generation<T: crate::core::HttpGeneration>(
    request: RequestBuilder,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value) -> Result<T, RathError>,
) -> Result<T, RathError> {
    mapped_generation_raw(request, provider, operation, secrets, |value, _| {
        decode(value)
    })
    .await
}

/// Makes original wire bytes available to adapters that report exact decimal charges.
pub(crate) async fn mapped_generation_raw<T: crate::core::HttpGeneration>(
    request: RequestBuilder,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value, &[u8]) -> Result<T, RathError>,
) -> Result<T, RathError> {
    let response = send(request, provider.clone(), operation, secrets).await?;
    let id = if provider == Provider::Fal {
        response
            .headers()
            .get("x-fal-request-id")
            .map(|v| super::redact::text(&header_text(v), secrets))
    } else {
        request_id(&response, secrets)
    };
    decode_success(response, provider, operation, secrets, |body, wire| {
        let id = id.or_else(|| {
            body.get("request_id")
                .and_then(Value::as_str)
                .map(|value| super::redact::text(value, secrets))
        });
        let mut result = decode(body, wire).map_err(|error| match id.as_deref() {
            Some(id) => error.with_request_id(id, secrets),
            None => error,
        })?;
        if let Some(id) = id {
            result.set_request_id(id);
        }
        Ok(result)
    })
    .await
}

/// Rejects provider failures inside an otherwise successful HTTP response.
pub(crate) async fn decode_success<T>(
    response: Response,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value, &[u8]) -> Result<T, RathError>,
) -> Result<T, RathError> {
    mapped_response_raw(
        response,
        provider.clone(),
        operation,
        secrets,
        |value, wire| {
            if value.get("error").is_some_and(|e| !e.is_null()) {
                Err(super::provider_failure(
                    provider, operation, &value, secrets,
                ))
            } else {
                decode(value, wire)
            }
        },
    )
    .await
}

/// Shares error enrichment for JSON decoding and provider-specific response interpretation.
pub(crate) async fn mapped_response<T>(
    response: Response,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value) -> Result<T, RathError>,
) -> Result<T, RathError> {
    mapped_response_raw(response, provider, operation, secrets, |value, _| {
        decode(value)
    })
    .await
}

/// Keeps the received bytes alive through semantic validation and diagnostic enrichment.
pub(crate) async fn mapped_response_raw<T>(
    response: Response,
    provider: Provider,
    operation: &'static str,
    secrets: &[&str],
    decode: impl FnOnce(Value, &[u8]) -> Result<T, RathError>,
) -> Result<T, RathError> {
    let meta = metadata(&response);
    let bytes = read(response, provider.clone(), operation, secrets).await?;
    let result = serde_json::from_slice::<Value>(&bytes)
        .map_err(|cause| {
            RathError::new(
                ErrorKind::Deserialize,
                "invalid JSON response; response details available",
            )
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
        })
        .and_then(|value| decode(value, &bytes));
    result.map_err(|error| {
        enrich(
            error.with_context(provider, operation),
            meta,
            ErrorBody::Complete(bytes),
            secrets,
        )
    })
}

/// Attaches original wire bytes and selected response headers to a decoding/validation error.
pub(crate) fn enrich(
    mut error: RathError,
    (status, request_id, retry_after): (u16, Option<HeaderValue>, Option<HeaderValue>),
    body: ErrorBody,
    secrets: &[&str],
) -> RathError {
    error.inner.http_status = Some(status);
    if error.inner.request_id.is_none() {
        error.inner.request_id = request_id.as_ref().map(header_text);
    }
    error.inner.retry_after = retry_after.as_ref().map(header_text);
    error.with_raw_body(body).sanitized(secrets)
}

/// Returns the provider's unparsed retry hint with the same redaction as HTTP errors.
pub(crate) fn retry_hint(response: &Response, secrets: &[&str]) -> Option<String> {
    response
        .headers()
        .get("retry-after")
        .map(|v| super::redact::text(&header_text(v), secrets))
}
