//! One-use, client-borrowing handles for provider HTTP metadata.
use crate::{ErrorKind, JobStatus, RathError};
use http::{HeaderMap, HeaderName, HeaderValue};
use std::{borrow::Cow, fmt};

/// A single operation on a borrowed client. Add headers before choosing the operation.
/// Dropping a handle sends nothing. Each dispatch consumes the handle.
///
/// ```compile_fail
/// use rath::{audio::music::{MusicClient, MusicRequest}, RathError};
/// async fn submit_twice(music: &MusicClient, input: &MusicRequest) -> Result<(), RathError> {
///     let call = music.with_provider_header("X-Work", "42")?;
///     call.submit(input).await?;
///     call.submit(input).await?; // The first submission consumed the handle.
///     Ok(())
/// }
/// ```
#[must_use]
pub struct ProviderCall<'a, C> {
    pub(crate) client: &'a C,
    pub(crate) headers: HeaderMap,
}

impl<C> fmt::Debug for ProviderCall<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderCall")
            .field("header_count", &self.headers.len())
            .finish()
    }
}

impl<'a, C> ProviderCall<'a, C> {
    pub(crate) fn new(client: &'a C) -> Self {
        Self {
            client,
            headers: HeaderMap::new(),
        }
    }

    /// Adds a unique, unmanaged HTTP header. Invalid names or values fail before dispatch.
    pub fn with_provider_header(
        mut self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<Self, RathError> {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| invalid("invalid HTTP header name"))?;
        if managed(name.as_str()) {
            return Err(invalid("provider header is managed by the transport"));
        }
        if self.headers.contains_key(&name) {
            return Err(invalid("duplicate provider header"));
        }
        let mut value = HeaderValue::from_bytes(value.as_ref())
            .map_err(|_| invalid("invalid HTTP header value"))?;
        value.set_sensitive(true);
        self.headers
            .try_insert(name, value)
            .map_err(|_| invalid("too many provider headers"))?;
        Ok(self)
    }

    pub(crate) fn from_headers(client: &'a C, headers: &HeaderMap) -> Result<Self, RathError> {
        headers
            .iter()
            .try_fold(Self::new(client), |call, (name, value)| {
                call.with_provider_header(name.as_str(), value.as_bytes())
            })
    }
}

fn invalid(reason: &'static str) -> RathError {
    RathError::new(ErrorKind::Validation, reason)
}

/// Reserves credentials, protocol framing, routing overrides and provider-managed fields.
fn managed(name: &str) -> bool {
    matches!(
        name,
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "x-api-key"
            | "api-key"
            | "xi-api-key"
            | "x-goog-api-key"
            | "anthropic-version"
            | "host"
            | "forwarded"
            | "via"
            | "origin"
            | "referer"
            | "x-real-ip"
            | "x-original-url"
            | "x-rewrite-url"
            | "x-http-method-override"
            | "x-method-override"
            | "x-http-method"
            | "content-type"
            | "content-length"
            | "content-encoding"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "upgrade"
            | "expect"
            | "trailer"
            | "te"
            | "accept"
            | "accept-encoding"
            | "user-agent"
            | "proxy-connection"
            | "proxy-authenticate"
    ) || name.starts_with("x-forwarded-")
        || name.starts_with("sec-")
}

/// Redacts echoes in provider errors, including binary bodies and nested causes.
pub(crate) fn sanitize(error: RathError, headers: &HeaderMap) -> RathError {
    let values = diagnostic_values(headers);
    let secrets: Vec<_> = values.iter().map(|value| value.as_ref()).collect();
    let mut error = error.sanitized(&secrets);
    if headers
        .values()
        .any(|value| std::str::from_utf8(value.as_bytes()).is_err())
    {
        error.redact_opaque_headers(headers);
    }
    error
}

/// HTTP metadata can appear in diagnostics either as text or as escaped opaque bytes.
fn diagnostic_values(headers: &HeaderMap) -> Vec<Cow<'_, str>> {
    let mut values = Vec::with_capacity(headers.len());
    for value in headers.values() {
        values.push(String::from_utf8_lossy(value.as_bytes()));
        if value.to_str().is_err() {
            values.push(Cow::Owned(value.as_bytes().escape_ascii().to_string()));
        }
    }
    values
}

pub(crate) fn status<T>(mut result: JobStatus<T>, headers: &HeaderMap) -> JobStatus<T> {
    if let JobStatus::Failed(error) = result {
        return JobStatus::Failed(sanitize(error, headers));
    }
    match &mut result {
        JobStatus::Queued {
            retry_after: Some(hint),
            ..
        }
        | JobStatus::Running {
            retry_after: Some(hint),
        } => {
            let values = diagnostic_values(headers);
            let secrets: Vec<_> = values.iter().map(|v| v.as_ref()).collect();
            *hint = crate::core::error::sanitized_text(hint, &secrets);
        }
        _ => {}
    }
    result
}

pub(crate) fn unsupported() -> RathError {
    RathError::new(
        ErrorKind::UnsupportedCapability,
        "backend does not support headers for this operation",
    )
}

/// Adds metadata after all operation-owned fields, including multipart content type, are known.
/// The existing transport must already disable redirects.
pub(crate) fn attach(
    builder: reqwest::RequestBuilder,
    headers: &HeaderMap,
) -> Result<reqwest::RequestBuilder, RathError> {
    prepare(builder, headers, false)
}

/// Uses an operation-local redirect-denying transport for annotated calls on default-following clients.
pub(crate) fn without_redirects(
    builder: reqwest::RequestBuilder,
    headers: &HeaderMap,
) -> Result<reqwest::RequestBuilder, RathError> {
    prepare(builder, headers, true)
}

/// Leaves plain requests untouched and rejects any collision before sending the annotated request.
fn prepare(
    builder: reqwest::RequestBuilder,
    headers: &HeaderMap,
    replace_transport: bool,
) -> Result<reqwest::RequestBuilder, RathError> {
    if headers.is_empty() {
        return Ok(builder);
    }
    let (client, request) = builder.build_split();
    let mut request = request
        .map_err(|e| RathError::from_native_error(ErrorKind::Validation, &e.without_url()))?;
    for (name, value) in headers {
        if request.headers().contains_key(name) {
            return Err(invalid(
                "provider header conflicts with an operation header",
            ));
        }
        request
            .headers_mut()
            .try_insert(name, value.clone())
            .map_err(|_| invalid("too many HTTP headers"))?;
    }
    let client = if replace_transport {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| RathError::from_native_error(ErrorKind::Transport, &e))?
    } else {
        client
    };
    Ok(reqwest::RequestBuilder::from_parts(client, request))
}

#[cfg(test)]
#[path = "tests/provider_call.rs"]
mod tests;
