use super::api::*;
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, RathError, Submission};
use ::http::HeaderMap;
use std::{future::Future, pin::Pin};

/// Adapter contract with borrowing, Send futures.
pub trait ImageBackend: Send + Sync {
    /// Checks request requirements without I/O. The total reference count can include pending
    /// artifacts during planning. Implementations must opt in to each portable control.
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        if !request.settings().is_empty() || reference_count != 0 || request.masked_edit().is_some()
        {
            return Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this image backend does not support the requested portable image controls",
            ));
        }
        Ok(())
    }
    /// Submits once. Direct backends return the completed result. Queued backends override
    /// this method and its header variant to return a receipt without waiting for completion.
    fn submit(
        &self,
        request: &ImageRequest,
    ) -> impl Future<Output = Result<Submission<ImageResponse>, RathError>> + Send {
        async { self.generate_image(request).await.map(Submission::Complete) }
    }

    /// Submits with one-use headers. Direct backends must support annotated generation.
    fn submit_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<ImageResponse>, RathError>> + Send {
        async {
            self.generate_image_with_headers(request, headers)
                .await
                .map(Submission::Complete)
        }
    }

    /// Checks one job. Queued backends must validate the binding before performing I/O.
    fn poll(
        &self,
        _receipt: &JobReceipt,
    ) -> impl Future<Output = Result<JobStatus<ImageResponse>, RathError>> + Send {
        async {
            Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "direct image provider has no queued jobs",
            ))
        }
    }

    /// Checks one job with one-use headers. Unsupported unless the backend opts in.
    fn poll_with_headers(
        &self,
        _receipt: &JobReceipt,
        _headers: &HeaderMap,
    ) -> impl Future<Output = Result<JobStatus<ImageResponse>, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }

    /// Generates once using the model-bound request; errors retain provider diagnostics.
    fn generate_image(
        &self,
        request: &ImageRequest,
    ) -> impl std::future::Future<Output = Result<ImageResponse, RathError>> + Send;
    /// Performs `generate_image` with validated headers on its selected HTTP request. Unsupported by default.
    fn generate_image_with_headers(
        &self,
        _request: &ImageRequest,
        _headers: &HeaderMap,
    ) -> impl Future<Output = Result<ImageResponse, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}

type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedImageBackend: Send + Sync {
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<ImageResponse>, RathError>>;
    fn submit<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<ImageResponse>, RathError>>;
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError>;
    fn generate_image<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, RathError>>;
}
impl<B: ImageBackend> ErasedImageBackend for B {
    fn poll<'a>(
        &'a self,
        receipt: &'a JobReceipt,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<JobStatus<ImageResponse>, RathError>> {
        match headers {
            Some(headers) => Box::pin(ImageBackend::poll_with_headers(self, receipt, headers)),
            None => Box::pin(ImageBackend::poll(self, receipt)),
        }
    }
    fn submit<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<Submission<ImageResponse>, RathError>> {
        match headers {
            Some(headers) => Box::pin(ImageBackend::submit_with_headers(self, request, headers)),
            None => Box::pin(ImageBackend::submit(self, request)),
        }
    }
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        ImageBackend::validate_plan(self, request, reference_count)
    }
    fn generate_image<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, RathError>> {
        match headers {
            Some(headers) => Box::pin(ImageBackend::generate_image_with_headers(
                self, request, headers,
            )),
            None => Box::pin(ImageBackend::generate_image(self, request)),
        }
    }
}
/// Owned model-bound capability handle; share explicitly using `Arc`.
pub struct ImageClient {
    inner: Box<dyn ErasedImageBackend>,
}
impl ImageClient {
    /// Checks portable controls and reference syntax locally. Generation runs this automatically.
    pub fn validate(&self, request: &ImageRequest) -> Result<(), RathError> {
        self.validate_plan(request, request.references().len())
    }

    /// Checks known controls and the expected total references before all artifacts exist.
    /// Only supplied reference values can be checked. Provider acceptance still depends on the service.
    pub fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        use crate::ErrorKind::Validation;
        if reference_count < request.references().len() {
            return Err(RathError::new(
                Validation,
                "planned reference count is below supplied count",
            ));
        }
        if request.settings().count() == Some(0) {
            return Err(RathError::new(Validation, "image count must be positive"));
        }
        if let Some(Canvas::Exact { width, height } | Canvas::AspectRatio { width, height }) =
            request.settings().canvas()
        {
            if width == 0 || height == 0 {
                return Err(RathError::new(
                    Validation,
                    "canvas dimensions must be positive",
                ));
            }
            if request.size().is_some() {
                return Err(RathError::new(
                    Validation,
                    "canvas conflicts with legacy size",
                ));
            }
        }
        self.inner.validate_plan(request, reference_count)?;
        if let Some((source, mask)) = request.masked_edit() {
            source.validate_reference()?;
            mask.validate_reference()?;
        }
        for reference in request.references() {
            reference.validate_reference()?;
        }
        Ok(())
    }
    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, RathError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps a prepared backend without I/O.
    pub fn from_backend<B: ImageBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Submits once and returns either an immediate result or a receipt to save before polling.
    /// Reconcile uncertain acceptance before attempting another submission.
    pub async fn submit(
        &self,
        request: &ImageRequest,
    ) -> Result<Submission<ImageResponse>, RathError> {
        self.submit_image(request, None).await
    }

    /// Validates before dispatch and applies output checks immediately for direct backends.
    async fn submit_image(
        &self,
        request: &ImageRequest,
        headers: Option<&HeaderMap>,
    ) -> Result<Submission<ImageResponse>, RathError> {
        self.validate(request)?;
        match self.inner.submit(request, headers).await? {
            Submission::Complete(output) => {
                Ok(Submission::Complete(output.checked(request.settings())?))
            }
            Submission::Queued(receipt) => Ok(Submission::Queued(receipt)),
        }
    }

    /// Reads one status with the original model, API origin and account. A failed read leaves
    /// the receipt reusable. Direct providers do not support polling.
    pub async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
        self.poll_image(receipt, None).await
    }

    /// Rejects invalid output checks before dispatch and verifies completed results after restore.
    async fn poll_image(
        &self,
        receipt: &JobReceipt,
        headers: Option<&HeaderMap>,
    ) -> Result<JobStatus<ImageResponse>, RathError> {
        let JobOperation::Image { count, format } = receipt.operation else {
            return Err(RathError::new(
                ErrorKind::Validation,
                "expected an image job receipt",
            ));
        };
        if count == Some(0) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "image receipt count must be positive",
            ));
        }
        self.inner
            .poll(receipt, headers)
            .await?
            .finish(|output| async move { output.checked_output(count, format) })
            .await
    }

    /// Generates and waits for the result. Use [`Self::submit`] to persist a queued job first.
    pub async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.generate(request, None).await
    }

    /// Checks requested count and any available inline MIME types after a single dispatch.
    async fn generate(
        &self,
        request: &ImageRequest,
        headers: Option<&HeaderMap>,
    ) -> Result<ImageResponse, RathError> {
        self.validate(request)?;
        let response = self.inner.generate_image(request, headers).await?;
        response.checked(request.settings())
    }
}
impl<'a> crate::ProviderCall<'a, ImageClient> {
    /// Applies these headers only to the submission. Save any returned receipt before polling.
    pub async fn submit(
        self,
        request: &ImageRequest,
    ) -> Result<Submission<ImageResponse>, RathError> {
        self.client
            .submit_image(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }

    /// Applies these headers only to this status read. Poll failures leave the receipt reusable.
    pub async fn poll(self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
        self.client
            .poll_image(receipt, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
            .map(|result| crate::provider_call::status(result, &self.headers))
    }

    /// Consumes this handle and applies its headers only to the selected `generate_image` request.
    pub async fn generate_image(self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.client
            .generate(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl ImageBackend for ImageClient {
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
        ImageClient::poll(self, receipt).await
    }

    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<ImageResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .poll(receipt)
            .await
    }

    async fn submit(&self, request: &ImageRequest) -> Result<Submission<ImageResponse>, RathError> {
        ImageClient::submit(self, request).await
    }

    async fn submit_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<ImageResponse>, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .submit(request)
            .await
    }

    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        ImageClient::validate_plan(self, request, reference_count)
    }
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .generate_image(request)
            .await
    }

    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        ImageClient::generate_image(self, request).await
    }
}
