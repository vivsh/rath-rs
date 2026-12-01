use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait MusicBackend: Send + Sync {
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &MusicRequest,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, RathError>> + Send;
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedMusicBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a MusicRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<AudioResponse>, RathError>>;
}
impl<B: MusicBackend> ErasedMusicBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a MusicRequest,
    ) -> ErasedFuture<'a, Result<JobReceipt, RathError>> {
        Box::pin(MusicBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<AudioResponse>, RathError>> {
        Box::pin(MusicBackend::poll(self, receipt))
    }
}
/// Owned model-bound capability handle.
pub struct MusicClient {
    inner: Box<dyn ErasedMusicBackend>,
}
impl MusicClient {
    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: MusicBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    pub async fn submit(&self, request: &MusicRequest) -> Result<JobReceipt, RathError> {
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        self.inner.poll(receipt).await
    }
}
impl MusicBackend for MusicClient {
    async fn submit(&self, request: &MusicRequest) -> Result<JobReceipt, RathError> {
        MusicClient::submit(self, request).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        MusicClient::poll(self, receipt).await
    }
}
