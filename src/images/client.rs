use super::api::*;
use crate::RathError;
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
    /// Generates once using the model-bound request; errors retain provider diagnostics.
    fn generate_image(
        &self,
        request: &ImageRequest,
    ) -> impl std::future::Future<Output = Result<ImageResponse, RathError>> + Send;
    /// Performs `generate_image` with validated headers on its selected HTTP request. Unsupported by default.
    fn generate_image_with_headers(
        &self,
        _request: &ImageRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<ImageResponse, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}

type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
trait ErasedImageBackend: Send + Sync {
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError>;
    fn generate_image<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, RathError>>;
}
impl<B: ImageBackend> ErasedImageBackend for B {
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
        headers: Option<&'a ::http::HeaderMap>,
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
    /// Forwards `generate_image` to the owned backend.
    pub async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.generate(request, None).await
    }

    /// Checks requested count and any available inline MIME types after a single dispatch.
    async fn generate(
        &self,
        request: &ImageRequest,
        headers: Option<&::http::HeaderMap>,
    ) -> Result<ImageResponse, RathError> {
        self.validate(request)?;
        let response = self.inner.generate_image(request, headers).await?;
        response.checked(request.settings())
    }
}
impl<'a> crate::ProviderCall<'a, ImageClient> {
    /// Consumes this handle and applies its headers only to the selected `generate_image` request.
    pub async fn generate_image(self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.client
            .generate(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl ImageBackend for ImageClient {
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
        headers: &::http::HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .generate_image(request)
            .await
    }

    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        ImageClient::generate_image(self, request).await
    }
}
