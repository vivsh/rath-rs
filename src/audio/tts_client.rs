use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait TtsBackend: Send + Sync {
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
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedTtsBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a TtsRequest,
    ) -> ErasedFuture<'a, Result<Submission<TtsResponse>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<TtsResponse>, RathError>>;
}
impl<B: TtsBackend> ErasedTtsBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a TtsRequest,
    ) -> ErasedFuture<'a, Result<Submission<TtsResponse>, RathError>> {
        Box::pin(TtsBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<TtsResponse>, RathError>> {
        Box::pin(TtsBackend::poll(self, receipt))
    }
}
/// Owned model-bound capability handle.
pub struct TtsClient {
    inner: Box<dyn ErasedTtsBackend>,
}
impl TtsClient {
    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: TtsBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        self.inner.poll(receipt).await
    }
}
impl TtsBackend for TtsClient {
    async fn submit(&self, request: &TtsRequest) -> Result<Submission<TtsResponse>, RathError> {
        TtsClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<TtsResponse>, RathError> {
        TtsClient::poll(self, receipt).await
    }
}
