use super::*;
use crate::audio::generation::AudioResponse;
use crate::{JobReceipt, JobStatus};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait MusicBackend: Send + Sync {
    /// Checks model compatibility locally. Custom backends opt into portable controls here.
    fn validate(&self, request: &MusicRequest) -> Result<(), RathError> {
        if !request.settings().is_empty() {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this music backend",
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
        request: &MusicRequest,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send;
    /// Checks the receipt once. A failed check leaves the receipt available for another attempt.
    fn poll(
        &self,
        receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<AudioResponse>, RathError>> + Send;
    /// Performs `submit` with validated headers on its selected HTTP request. Unsupported by default.
    fn submit_with_headers(
        &self,
        _request: &MusicRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobReceipt, RathError>> + Send {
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
pub struct MusicClient {
    inner: Box<dyn ErasedMusicBackend>,
}

/// Check callback support, duration and conflicting controls before backend validation.
fn validate_request<B: MusicBackend>(backend: &B, request: &MusicRequest) -> Result<(), RathError> {
    if let Some(url) = &request.webhook_url {
        crate::jobs::check_webhook_url(url, MusicBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    MusicBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: MusicClient, backend: MusicBackend, erased: ErasedMusicBackend,
    request: MusicRequest, submitted: JobReceipt, output: AudioResponse,
    /// Checks the bound model, portable controls and callback locally. Submission enforces the same checks.
    validate: validate_request,
}
