use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VoiceCloneBackend: Send + Sync {
    /// Checks optional processing locally. Custom backends opt in to noise reduction here.
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        if request.settings().noise_reduction().is_some() {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "noise reduction is unsupported by this voice cloning backend",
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
        request: &VoiceCloneRequest,
    ) -> impl Future<Output = Result<Submission<Voice>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<Voice>, RathError>> + Send {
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
        _request: &VoiceCloneRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<Voice>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<Voice>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVoiceCloneBackend: Send + Sync {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a VoiceCloneRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<Voice>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<Voice>, RathError>>;
}
impl<B: VoiceCloneBackend> ErasedVoiceCloneBackend for B {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        if let Some(url) = &request.webhook_url {
            crate::jobs::check_webhook_url(url, VoiceCloneBackend::supports_webhook_url(self))?;
        }
        VoiceCloneBackend::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        VoiceCloneBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a VoiceCloneRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<Voice>, RathError>> {
        if let Err(error) = ErasedVoiceCloneBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        match headers {
            Some(headers) => Box::pin(VoiceCloneBackend::submit_with_headers(
                self, request, headers,
            )),
            None => Box::pin(VoiceCloneBackend::submit(self, request)),
        }
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<Voice>, RathError>> {
        match headers {
            Some(headers) => Box::pin(VoiceCloneBackend::poll_with_headers(self, receipt, headers)),
            None => Box::pin(VoiceCloneBackend::poll(self, receipt)),
        }
    }
}
/// Owned model-bound capability handle.
pub struct VoiceCloneClient {
    inner: Box<dyn ErasedVoiceCloneBackend>,
}
impl VoiceCloneClient {
    /// Checks the model's request and callback requirements locally. Submission performs the same checks.
    pub fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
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
    pub fn from_backend<B: VoiceCloneBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(
        &self,
        request: &VoiceCloneRequest,
    ) -> Result<Submission<Voice>, RathError> {
        self.inner.submit(request, None).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        self.inner.poll(receipt, None).await
    }
}
impl<'a> crate::ProviderCall<'a, VoiceCloneClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        self.client
            .inner
            .submit(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        self.client
            .inner
            .poll(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
}
impl VoiceCloneBackend for VoiceCloneClient {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        VoiceCloneClient::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<Voice>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .submit(request)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<Voice>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .poll(receipt)
            .await
    }

    async fn submit(&self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        VoiceCloneClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        VoiceCloneClient::poll(self, receipt).await
    }
}
