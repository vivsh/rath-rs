use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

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

/// Owned model-bound capability handle.
pub struct VoiceCloneClient {
    inner: Box<dyn ErasedVoiceCloneBackend>,
}

/// Check the callback before the backend validates samples and optional processing.
fn validate_request<B: VoiceCloneBackend>(
    backend: &B,
    request: &VoiceCloneRequest,
) -> Result<(), RathError> {
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, VoiceCloneBackend::supports_webhook_url(backend))?;
    }
    VoiceCloneBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: VoiceCloneClient, backend: VoiceCloneBackend, erased: ErasedVoiceCloneBackend,
    request: VoiceCloneRequest, submitted: Submission<Voice>, output: Voice,
    /// Checks the model's request and callback requirements locally. Submission performs the same checks.
    validate: validate_request,
}
