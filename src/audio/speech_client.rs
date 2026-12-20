use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait SpeechBackend: Send + Sync {
    /// Checks a model's local synthesis contract. Custom backends opt into portable settings here.
    fn validate(&self, request: &SpeechRequest) -> Result<(), RathError> {
        if !request.settings().is_empty()
            || matches!(request.input(), SpeechInput::SpeechToSpeech { .. })
        {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings or supplied speech are unsupported by this speech backend",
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
        request: &SpeechRequest,
    ) -> impl Future<Output = Result<Submission<SpeechResponse>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<SpeechResponse>, RathError>> + Send {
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
        _request: &SpeechRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<SpeechResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<SpeechResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}

/// Owned model-bound capability handle.
pub struct SpeechClient {
    inner: Box<dyn ErasedSpeechBackend>,
}

/// Check callback support and portable settings before consulting the selected backend.
fn validate_request<B: SpeechBackend>(
    backend: &B,
    request: &SpeechRequest,
) -> Result<(), RathError> {
    if let Some(url) = request.webhook_url() {
        crate::jobs::check_webhook_url(url, SpeechBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    SpeechBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: SpeechClient, backend: SpeechBackend, erased: ErasedSpeechBackend,
    request: SpeechRequest, submitted: Submission<SpeechResponse>, output: SpeechResponse,
    /// Checks the bound model and request locally. Submission applies the same checks before dispatch.
    validate: validate_request,
}
