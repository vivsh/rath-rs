use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait SoundBackend: Send + Sync {
    /// Checks model compatibility locally. Custom backends opt into portable controls here.
    fn validate(&self, request: &SoundRequest) -> Result<(), RathError> {
        if !request.settings().is_empty() {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this sound backend",
            ));
        }
        request.input().validate_prompt_only(request.references())
    }
    /// Whether submissions honor the request's completion webhook URL. Opt in only when supported.
    fn supports_webhook_url(&self) -> bool {
        false
    }
    /// Submits once. Returns the typed output or acknowledged receipt according to provider delivery.
    fn submit(
        &self,
        request: &SoundRequest,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, RathError>> + Send {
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
        _request: &SoundRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}

/// Owned model-bound capability handle.
pub struct SoundClient {
    inner: Box<dyn ErasedSoundBackend>,
}

/// Check callback support and portable sound controls before the backend validates the request.
fn validate_request<B: SoundBackend>(backend: &B, request: &SoundRequest) -> Result<(), RathError> {
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, SoundBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    SoundBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: SoundClient, backend: SoundBackend, erased: ErasedSoundBackend,
    request: SoundRequest, submitted: Submission<AudioResponse>, output: AudioResponse,
    /// Checks the bound model, portable controls and callback locally. Submission enforces the same checks.
    validate: validate_request,
}
