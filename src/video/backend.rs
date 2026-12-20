use super::*;
use crate::RathError;
use crate::{JobReceipt, JobStatus};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VideoBackend: Send + Sync {
    /// Checks the input role and portable settings without I/O. Custom backends opt into portable controls here.
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        if !request.settings().is_empty()
            || !request.references().is_empty()
            || matches!(
                request.input(),
                VideoInput::VideoToVideo { .. } | VideoInput::SpeechToVideo { .. }
            )
        {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this video backend has no portable settings or media role contract",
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
        request: &VideoRequest,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<VideoResponse>, RathError>> + Send;
    /// Authenticates and decodes a provider callback.
    fn parse_webhook(
        &self,
        _headers: &::http::HeaderMap,
        _body: &[u8],
    ) -> impl Future<Output = Result<VideoEvent, RathError>> + Send {
        async {
            Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "video webhooks are unsupported",
            ))
        }
    }
    /// Performs `submit` with validated headers on its selected HTTP request. Unsupported by default.
    fn submit_with_headers(
        &self,
        _request: &VideoRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<VideoResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVideoBackend: Send + Sync {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError>;
    fn supports_webhook_url(&self) -> bool;
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, RathError>>;
    fn parse_webhook<'a>(
        &'a self,
        headers: &'a ::http::HeaderMap,
        body: &'a [u8],
    ) -> ErasedFuture<'a, Result<VideoEvent, RathError>>;
}
impl<B: VideoBackend> ErasedVideoBackend for B {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        if let Some(url) = request.webhook_url() {
            crate::jobs::check_webhook_url(url, VideoBackend::supports_webhook_url(self))?;
        }
        request.validate_settings()?;
        VideoBackend::validate(self, request)
    }

    fn supports_webhook_url(&self) -> bool {
        VideoBackend::supports_webhook_url(self)
    }
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>> {
        if let Err(error) = ErasedVideoBackend::validate(self, request) {
            return Box::pin(async move { Err(error) });
        }
        match headers {
            Some(headers) => Box::pin(VideoBackend::submit_with_headers(self, request, headers)),
            None => Box::pin(VideoBackend::submit(self, request)),
        }
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, RathError>> {
        match headers {
            Some(headers) => Box::pin(VideoBackend::poll_with_headers(self, receipt, headers)),
            None => Box::pin(VideoBackend::poll(self, receipt)),
        }
    }
    fn parse_webhook<'a>(
        &'a self,
        headers: &'a ::http::HeaderMap,
        body: &'a [u8],
    ) -> ErasedFuture<'a, Result<VideoEvent, RathError>> {
        Box::pin(VideoBackend::parse_webhook(self, headers, body))
    }
}
/// Owned model-bound capability handle.
pub struct VideoClient {
    inner: Box<dyn ErasedVideoBackend>,
}
impl VideoClient {
    /// Checks portable controls, input roles and callback support locally. Media is encoded at submission.
    pub fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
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
    pub fn from_backend<B: VideoBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        self.inner.submit(request, None).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.inner.poll(receipt, None).await
    }
    /// Authenticates and decodes a provider callback.
    pub async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        self.inner.parse_webhook(headers, body).await
    }
}
impl<'a> crate::ProviderCall<'a, VideoClient> {
    /// Consumes this handle and applies its headers only to the selected `submit` request.
    pub async fn submit(self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        self.client
            .inner
            .submit(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
    /// Consumes this handle and applies its headers only to the selected `poll` request.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.client
            .inner
            .poll(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }
}
impl VideoBackend for VideoClient {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        VideoClient::validate(self, request)
    }
    fn supports_webhook_url(&self) -> bool {
        self.inner.supports_webhook_url()
    }
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .submit(request)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .poll(receipt)
            .await
    }

    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        VideoClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        VideoClient::poll(self, receipt).await
    }
    async fn parse_webhook(
        &self,
        headers: &::http::HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        VideoClient::parse_webhook(self, headers, body).await
    }
}
