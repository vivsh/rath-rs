use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait SoundBackend: Send + Sync {
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &SoundRequest,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, RathError>> + Send;
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedSoundBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a SoundRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<AudioResponse>, RathError>>;
}
impl<B: SoundBackend> ErasedSoundBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a SoundRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>> {
        Box::pin(SoundBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<AudioResponse>, RathError>> {
        Box::pin(SoundBackend::poll(self, receipt))
    }
}
/// Owned model-bound capability handle.
pub struct SoundClient {
    inner: Box<dyn ErasedSoundBackend>,
}
impl SoundClient {
    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: SoundBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &SoundRequest) -> Result<JobReceipt, RathError> {
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        self.inner.poll(receipt).await
    }
}
impl SoundBackend for SoundClient {
    async fn submit(&self, request: &SoundRequest) -> Result<JobReceipt, RathError> {
        SoundClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        SoundClient::poll(self, receipt).await
    }
}
