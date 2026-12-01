use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait SttBackend: Send + Sync {
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &SttRequest,
    ) -> impl Future<Output = Result<Submission<SttResponse>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<SttResponse>, RathError>> + Send {
        async {
            Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "direct provider has no queued jobs",
            ))
        }
    }
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedSttBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a SttRequest,
    ) -> ErasedFuture<'a, Result<Submission<SttResponse>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<SttResponse>, RathError>>;
}
impl<B: SttBackend> ErasedSttBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a SttRequest,
    ) -> ErasedFuture<'a, Result<Submission<SttResponse>, RathError>> {
        Box::pin(SttBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<SttResponse>, RathError>> {
        Box::pin(SttBackend::poll(self, receipt))
    }
}
/// Owned model-bound capability handle.
pub struct SttClient {
    inner: Box<dyn ErasedSttBackend>,
}
impl SttClient {
    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: SttBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<SttResponse>, RathError> {
        self.inner.poll(receipt).await
    }
}
impl SttBackend for SttClient {
    async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        SttClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<SttResponse>, RathError> {
        SttClient::poll(self, receipt).await
    }
}
