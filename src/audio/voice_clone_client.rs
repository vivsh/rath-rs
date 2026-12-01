use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VoiceCloneBackend: Send + Sync {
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
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVoiceCloneBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a VoiceCloneRequest,
    ) -> ErasedFuture<'a, Result<Submission<Voice>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<Voice>, RathError>>;
}
impl<B: VoiceCloneBackend> ErasedVoiceCloneBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a VoiceCloneRequest,
    ) -> ErasedFuture<'a, Result<Submission<Voice>, RathError>> {
        Box::pin(VoiceCloneBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<Voice>, RathError>> {
        Box::pin(VoiceCloneBackend::poll(self, receipt))
    }
}
/// Owned model-bound capability handle.
pub struct VoiceCloneClient {
    inner: Box<dyn ErasedVoiceCloneBackend>,
}
impl VoiceCloneClient {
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
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        self.inner.poll(receipt).await
    }
}
impl VoiceCloneBackend for VoiceCloneClient {
    async fn submit(&self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        VoiceCloneClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        VoiceCloneClient::poll(self, receipt).await
    }
}
