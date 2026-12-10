use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VoiceDesignBackend: Send + Sync {
    /// Checks provider-specific design constraints without performing I/O.
    fn validate(&self, _request: &VoiceDesignRequest) -> Result<(), RathError> {
        Ok(())
    }
    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> impl Future<Output = Result<Submission<VoiceDesignResponse>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<VoiceDesignResponse>, RathError>> + Send {
        async {
            Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "direct provider has no queued jobs",
            ))
        }
    }
    /// Explicitly registers a preview with providers that support registration.
    fn register_voice(
        &self,
        _preview: &VoicePreview,
        _name: &str,
        _provider_config: Option<&Value>,
    ) -> impl Future<Output = Result<Voice, RathError>> + Send {
        async {
            Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "native voice registration is unsupported",
            ))
        }
    }
    /// Performs `submit` with validated headers on its selected HTTP request. Unsupported by default.
    fn submit_with_headers(
        &self,
        _request: &VoiceDesignRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<VoiceDesignResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<VoiceDesignResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `register_voice` with validated headers on its selected HTTP request. Unsupported by default.
    fn register_voice_with_headers(
        &self,
        _preview: &VoicePreview,
        _name: &str,
        _provider_config: Option<&Value>,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Voice, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVoiceDesignBackend: Send + Sync {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, RathError>>;
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Voice, RathError>>;
}
impl<B: VoiceDesignBackend> ErasedVoiceDesignBackend for B {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        if let Some(url) = &request.webhook_url {
            crate::jobs::check_webhook_url(url, VoiceDesignBackend::supports_webhook_url(self))?;
        }
        VoiceDesignBackend::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        VoiceDesignBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, RathError>> {
        if let Err(error) = ErasedVoiceDesignBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        match headers {
            Some(headers) => Box::pin(VoiceDesignBackend::submit_with_headers(
                self, request, headers,
            )),
            None => Box::pin(VoiceDesignBackend::submit(self, request)),
        }
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, RathError>> {
        match headers {
            Some(headers) => Box::pin(VoiceDesignBackend::poll_with_headers(
                self, receipt, headers,
            )),
            None => Box::pin(VoiceDesignBackend::poll(self, receipt)),
        }
    }
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<Voice, RathError>> {
        match headers {
            Some(headers) => Box::pin(VoiceDesignBackend::register_voice_with_headers(
                self,
                preview,
                name,
                provider_config,
                headers,
            )),
            None => Box::pin(VoiceDesignBackend::register_voice(
                self,
                preview,
                name,
                provider_config,
            )),
        }
    }
}
/// Owned model-bound capability handle.
pub struct VoiceDesignClient {
    inner: Box<dyn ErasedVoiceDesignBackend>,
}
impl VoiceDesignClient {
    /// Checks the model's request and callback requirements locally. Submission performs the same checks.
    pub fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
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
    pub fn from_backend<B: VoiceDesignBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        self.inner.submit(request, None).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        self.inner.poll(receipt, None).await
    }
    /// Explicitly registers a preview with providers that support registration.
    pub async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, RathError> {
        self.inner
            .register_voice(preview, name, provider_config, None)
            .await
    }
}
impl<'a> crate::ProviderCall<'a, VoiceDesignClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(
        self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        self.client
            .inner
            .submit(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(
        self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        self.client
            .inner
            .poll(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `register_voice` request.
    pub async fn register_voice(
        self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, RathError> {
        self.client
            .inner
            .register_voice(preview, name, provider_config, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl VoiceDesignBackend for VoiceDesignClient {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        VoiceDesignClient::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceDesignRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .submit(request)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .poll(receipt)
            .await
    }
    async fn register_voice_with_headers(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
        headers: &::http::HeaderMap,
    ) -> Result<Voice, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .register_voice(preview, name, provider_config)
            .await
    }

    async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        VoiceDesignClient::submit(self, request).await
    }
    async fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        VoiceDesignClient::poll(self, receipt).await
    }
    async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, RathError> {
        VoiceDesignClient::register_voice(self, preview, name, provider_config).await
    }
}
