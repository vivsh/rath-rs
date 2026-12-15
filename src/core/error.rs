//! Structured diagnostics owned by the returned error, never by a client.

mod body;
mod format;
pub(crate) mod http;
mod metadata;
mod normalize;
pub(crate) use normalize::{
    credential_cause, provider_failure, provider_failure_message, sdk_http,
};
mod redact;
pub(crate) use redact::{bytes as sanitized_bytes, text as sanitized_text};

use super::Provider;
pub use body::ErrorBody;

/// Stable, provider-independent classification of a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Caller input or configuration is invalid.
    Validation,
    /// A model locator cannot be parsed.
    InvalidUrl,
    /// A provider or deployment does not support the requested operation.
    UnsupportedCapability,
    /// A submission may have been accepted without a usable acknowledgement.
    AcceptanceUnknown,
    /// A request or response transfer failed.
    Transport,
    /// An operation exceeded its deadline.
    Timeout,
    /// A provider returned a failing HTTP status.
    Http,
    /// A provider reported a failed operation inside a successful response.
    Provider,
    /// Input could not be encoded.
    Serialize,
    /// Output could not be decoded.
    Deserialize,
    /// Output is missing required fields or has an invalid shape.
    InvalidResponse,
    /// Generation stopped at the configured output budget.
    OutputLimitReached,
    /// Local or remote token measurement failed.
    TokenCounting,
    /// An underlying cause has no more specific Rath classification.
    Other,
}

/// An owned diagnostic snapshot with pointer-sized storage and explicit body access.
/// Known credentials must be supplied to adapter normalization before return.
#[derive(Clone, thiserror::Error)]
#[error(transparent)]
pub struct RathError {
    inner: Box<ErrorDetails>,
}

/// Owns one diagnostic level; causes carry their own boxed details without another wrapper.
#[derive(Clone, Debug, thiserror::Error)]
struct ErrorDetails {
    kind: ErrorKind,
    provider: Option<Provider>,
    operation: Option<&'static str>,
    message: String,
    http_status: Option<u16>,
    provider_code: Option<String>,
    request_id: Option<String>,
    retry_after: Option<String>,
    response_body: Option<ErrorBody>,
    #[cfg(feature = "local-media")]
    local: Option<Box<crate::processing::LocalMediaDiagnostic>>,
    #[source]
    source: Option<RathError>,
}

impl RathError {
    /// Creates a local failure, sanitizing credential fields and URL components.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            inner: Box::new(ErrorDetails {
                kind,
                provider: None,
                operation: None,
                message: redact::text(&message.into(), &[]),
                http_status: None,
                provider_code: None,
                request_id: None,
                retry_after: None,
                response_body: None,
                #[cfg(feature = "local-media")]
                local: None,
                source: None,
            }),
        }
    }

    /// Names an operation that has no remote provider.
    #[cfg(feature = "downloads")]
    pub(crate) fn with_operation(mut self, operation: &'static str) -> Self {
        self.inner.operation = Some(operation);
        self
    }

    /// Adds operation context. Existing distinct context remains in the cause chain.
    pub fn with_context(mut self, provider: Provider, operation: &'static str) -> Self {
        let provider = match provider {
            Provider::External(name) => Provider::External(redact::text(&name, &[])),
            provider => provider,
        };
        if self.inner.operation.is_some()
            && (self.inner.operation != Some(operation)
                || self.inner.provider.as_ref() != Some(&provider))
        {
            return Self::new(self.inner.kind, "operation failed")
                .with_context(provider, operation)
                .with_source(self);
        }
        self.inner.provider = Some(provider);
        self.inner.operation = Some(operation);
        self
    }

    /// Appends a cause without discarding any existing cause chain.
    pub fn with_source(mut self, source: RathError) -> Self {
        let mut tail = &mut self.inner.source;
        while let Some(node) = tail {
            tail = &mut node.inner.source;
        }
        *tail = Some(source);
        self
    }

    /// Attaches local tool evidence, preserving any previous operation and its causes.
    #[cfg(feature = "local-media")]
    pub fn with_local_media(
        mut self,
        operation: &'static str,
        diagnostic: crate::processing::LocalMediaDiagnostic,
    ) -> Self {
        if self.inner.operation.is_some() || self.inner.provider.is_some() {
            self = Self::new(self.kind(), "local media operation failed").with_source(self);
        }
        self.inner.operation = Some(operation);
        self.inner.local = Some(Box::new(diagnostic));
        self
    }

    /// Identifies the caller's input when a tool processes one source of a multi-input operation.
    #[cfg(feature = "local-media")]
    pub(crate) fn with_local_input_index(mut self, index: usize) -> Self {
        if let Some(diagnostic) = self.inner.local.as_mut() {
            diagnostic.input_index = Some(index);
        }
        self
    }

    /// Borrows local media evidence for this level of the error chain.
    #[cfg(feature = "local-media")]
    pub fn local_media(&self) -> Option<&crate::processing::LocalMediaDiagnostic> {
        self.inner.local.as_deref()
    }

    /// Returns the stable failure classification.
    pub fn kind(&self) -> ErrorKind {
        self.inner.kind
    }
    /// Returns the provider when the failure occurred at a provider boundary.
    pub fn provider(&self) -> Option<&Provider> {
        self.inner.provider.as_ref()
    }
    /// Returns the static operation name, excluding caller data.
    pub fn operation(&self) -> Option<&'static str> {
        self.inner.operation
    }
    /// Returns this level's useful message, without flattening its causes.
    pub fn message(&self) -> &str {
        &self.inner.message
    }
    /// Returns the response status when available.
    pub fn http_status(&self) -> Option<u16> {
        self.inner.http_status
    }
    /// Returns the native provider error code when available.
    pub fn provider_code(&self) -> Option<&str> {
        self.inner.provider_code.as_deref()
    }
    /// Returns the request identifier when available.
    pub fn request_id(&self) -> Option<&str> {
        self.inner.request_id.as_deref()
    }
    /// Returns the native Retry-After header without interpreting its units.
    pub fn retry_after(&self) -> Option<&str> {
        self.inner.retry_after.as_deref()
    }
    /// Explicitly accesses response or partial-output bytes, which may contain private content.
    pub fn response_body(&self) -> Option<&ErrorBody> {
        self.inner.response_body.as_ref()
    }
    /// Returns the next normalized cause; also exposed through std::error::Error::source.
    pub fn source(&self) -> Option<&RathError> {
        self.inner.source.as_ref()
    }
}

#[cfg(test)]
mod tests;
