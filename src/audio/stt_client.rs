use super::*;
use crate::{JobReceipt, JobStatus, Submission};
use std::future::Future;

/// Model-bound provider operations with borrowing, Send futures.
pub trait SttBackend: Send + Sync {
    /// Checks a model's local transcription contract. Custom backends opt into portable settings here.
    fn validate(&self, request: &SttRequest) -> Result<(), RathError> {
        if !request.settings().is_empty() {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "portable settings are unsupported by this transcription backend",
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
    /// Performs `submit` with validated headers on its selected HTTP request. Unsupported by default.
    fn submit_with_headers(
        &self,
        _request: &SttRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<Submission<SttResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
    /// Performs `poll` with validated headers on its selected HTTP request. Unsupported by default.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<SttResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}

/// Owned model-bound capability handle.
pub struct SttClient {
    inner: Box<dyn ErasedSttBackend>,
}

/// Check callback support and language syntax before consulting the selected backend.
fn validate_request<B: SttBackend>(backend: &B, request: &SttRequest) -> Result<(), RathError> {
    if let Some(url) = request.webhook_url.as_deref() {
        crate::jobs::check_webhook_url(url, SttBackend::supports_webhook_url(backend))?;
    }
    request.validate_settings()?;
    SttBackend::validate(backend, request)
}

crate::audio::dispatch::audio_job_client! {
    client: SttClient, backend: SttBackend, erased: ErasedSttBackend,
    request: SttRequest, submitted: Submission<SttResponse>, output: SttResponse,
    /// Checks portable settings and webhook compatibility locally. Submission enforces these checks automatically.
    validate: validate_request,
}
