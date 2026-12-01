use super::api::*;
use crate::RathError;
use std::{future::Future, pin::Pin};

/// Adapter contract with borrowing, Send futures.
pub trait ImageBackend: Send + Sync {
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
    fn generate_image<'a>(
        &'a self,
        request: &'a ImageRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> ErasedFuture<'a, Result<ImageResponse, RathError>>;
}
impl<B: ImageBackend> ErasedImageBackend for B {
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
        self.inner.generate_image(request, None).await
    }
}
impl<'a> crate::ProviderCall<'a, ImageClient> {
    /// Consumes this handle and applies its headers only to the selected `generate_image` request.
    pub async fn generate_image(self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.client
            .inner
            .generate_image(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl ImageBackend for ImageClient {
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
