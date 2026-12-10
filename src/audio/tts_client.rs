use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait TtsBackend: Send + Sync {
    /// Checks a model's local synthesis contract. Custom backends opt into portable settings here.
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        if !request.settings().is_empty() {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this speech backend",
            ));
        }
        Ok(())
    }
    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &TtsRequest,
    ) -> impl Future<Output = Result<Submission<TtsResponse>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<TtsResponse>, RathError>> + Send {
        async {
            Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "direct provider has no queued jobs",
            ))
        }
    }
    /// Performs `submit` with validated headers on its selected HTTP request. Unsupported by default.
    fn submit_with_headers(
        &self,
        _request: &TtsRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<TtsResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<TtsResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedTtsBackend: Send + Sync {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a TtsRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<TtsResponse>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<TtsResponse>, RathError>>;
}
impl<B: TtsBackend> ErasedTtsBackend for B {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        if let Some(url) = request.webhook_url() {
            crate::jobs::check_webhook_url(url, TtsBackend::supports_webhook_url(self))?;
        }
        request.validate_settings()?;
        TtsBackend::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        TtsBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a TtsRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<TtsResponse>, RathError>> {
        if let Err(error) = ErasedTtsBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        match headers {
            Some(headers) => Box::pin(TtsBackend::submit_with_headers(self, request, headers)),
            None => Box::pin(TtsBackend::submit(self, request)),
        }
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<TtsResponse>, RathError>> {
        match headers {
            Some(headers) => Box::pin(TtsBackend::poll_with_headers(self, receipt, headers)),
            None => Box::pin(TtsBackend::poll(self, receipt)),
        }
    }
}
/// Owned model-bound capability handle.
pub struct TtsClient {
    inner: Box<dyn ErasedTtsBackend>,
}
impl TtsClient {
    /// Checks the bound model and request locally. Submission applies the same checks before dispatch.
    pub fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        self.inner.validate(request)
    }

    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, RathError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: TtsBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        self.inner.submit(request, None).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        self.inner.poll(receipt, None).await
    }
}
impl<'a> crate::ProviderCall<'a, TtsClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        self.client
            .inner
            .submit(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        self.client
            .inner
            .poll(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
}
impl TtsBackend for TtsClient {
    fn validate(&self, request: &TtsRequest) -> Result<(), RathError> {
        TtsClient::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    async fn submit_with_headers(
        &self,
        request: &TtsRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<TtsResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .submit(request)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<TtsResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .poll(receipt)
            .await
    }

    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        TtsClient::poll(self, receipt).await
    }
}
