use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::{future::Future, pin::Pin};
/// Model-bound provider operations with borrowing, Send futures.
pub trait VoiceDesignBackend: Send + Sync {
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
}
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedVoiceDesignBackend: Send + Sync {
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, RathError>>;
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, RathError>>;
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
    ) -> ErasedFuture<'a, Result<Voice, RathError>>;
}
impl<B: VoiceDesignBackend> ErasedVoiceDesignBackend for B {
    fn submit<'a>(
        &'a self,
        request: &'a VoiceDesignRequest,
    ) -> ErasedFuture<'a, Result<Submission<VoiceDesignResponse>, RathError>> {
        Box::pin(VoiceDesignBackend::submit(self, request))
    }
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
    ) -> ErasedFuture<'a, Result<JobStatus<VoiceDesignResponse>, RathError>> {
        Box::pin(VoiceDesignBackend::poll(self, receipt))
    }
    fn register_voice<'a>(
        &'a self,
        preview: &'a VoicePreview,
        name: &'a str,
        provider_config: Option<&'a Value>,
    ) -> ErasedFuture<'a, Result<Voice, RathError>> {
        Box::pin(VoiceDesignBackend::register_voice(
            self,
            preview,
            name,
            provider_config,
        ))
    }
}
/// Owned model-bound capability handle.
pub struct VoiceDesignClient {
    inner: Box<dyn ErasedVoiceDesignBackend>,
}
impl VoiceDesignClient {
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
        self.inner.submit(request).await
    }
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    pub async fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        self.inner.poll(receipt).await
    }
    /// Explicitly registers a preview with providers that support registration.
    pub async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        provider_config: Option<&Value>,
    ) -> Result<Voice, RathError> {
        self.inner
            .register_voice(preview, name, provider_config)
            .await
    }
}
impl VoiceDesignBackend for VoiceDesignClient {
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
