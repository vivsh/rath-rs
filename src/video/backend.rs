use super::*;
use crate::RathError;
use crate::{JobReceipt, JobStatus};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VideoBackend: Send + Sync {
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
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVideoBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, RathError>>;
    fn parse_webhook<'a>(
        &'a self,
        headers: &'a ::http::HeaderMap,
        body: &'a [u8],
    ) -> ErasedFuture<'a, Result<VideoEvent, RathError>>;
}
impl<B: VideoBackend> ErasedVideoBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a VideoRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>> {
        Box::pin(VideoBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<VideoResponse>, RathError>> {
        Box::pin(VideoBackend::poll(self, receipt))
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
    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: VideoBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.inner.poll(receipt).await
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
impl VideoBackend for VideoClient {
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
