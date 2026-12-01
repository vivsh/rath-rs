use super::{EmbedRequest, EmbedResponse};
use crate::RathError;
use std::{future::Future, pin::Pin};

/// Implement dense embeddings without runtime erasure or procedural macros.
pub trait EmbeddingBackend: Send + Sync {
    /// Returns one vector per input, or an error without partial success.
    fn embed(
        &self,
        request: &EmbedRequest,
    ) -> impl Future<Output = Result<EmbedResponse, RathError>> + Send;
    /// Performs `embed` with validated headers on its selected HTTP request. Unsupported by default.
    fn embed_with_headers(
        &self,
        _request: &EmbedRequest,
        _headers: &::http::HeaderMap,
    ) -> impl Future<Output = Result<EmbedResponse, RathError>> + Send {
        async { Err(crate::provider_call::unsupported()) }
    }
}
trait ErasedEmbeddingBackend: Send + Sync {
    fn embed<'a>(
        &'a self,
        request: &'a EmbedRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> Pin<Box<dyn Future<Output = Result<EmbedResponse, RathError>> + Send + 'a>>;
}
impl<B: EmbeddingBackend> ErasedEmbeddingBackend for B {
    fn embed<'a>(
        &'a self,
        request: &'a EmbedRequest,
        headers: Option<&'a ::http::HeaderMap>,
    ) -> Pin<Box<dyn Future<Output = Result<EmbedResponse, RathError>> + Send + 'a>> {
        match headers {
            Some(headers) => Box::pin(EmbeddingBackend::embed_with_headers(self, request, headers)),
            None => Box::pin(EmbeddingBackend::embed(self, request)),
        }
    }
}
/// An owned model-bound embedding backend, with private runtime erasure.
pub struct EmbeddingClient {
    inner: Box<dyn ErasedEmbeddingBackend>,
}
impl EmbeddingClient {
    /// Prepares a one-use call. Invalid, duplicate and transport-managed headers are rejected.
    pub fn with_provider_header(
        &self,
        name: &str,
        value: impl AsRef<[u8]>,
    ) -> Result<crate::ProviderCall<'_, Self>, RathError> {
        crate::ProviderCall::new(self).with_provider_header(name, value)
    }

    /// Wraps an initialized backend without I/O or additional state.
    pub fn from_backend<B: EmbeddingBackend + 'static>(backend: B) -> Self {
        Self {
            inner: Box::new(backend),
        }
    }
    /// Embeds a homogeneous ordered batch.
    pub async fn embed(&self, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
        self.inner.embed(request, None).await
    }
}
impl<'a> crate::ProviderCall<'a, EmbeddingClient> {
    /// Consumes this handle and applies its headers only to the selected `embed` request.
    pub async fn embed(self, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
        self.client
            .inner
            .embed(request, Some(&self.headers))
            .await
            .map_err(|error| crate::provider_call::sanitize(error, &self.headers))
    }
}
impl EmbeddingBackend for EmbeddingClient {
    async fn embed_with_headers(
        &self,
        request: &EmbedRequest,
        headers: &::http::HeaderMap,
    ) -> Result<EmbedResponse, RathError> {
        crate::ProviderCall::from_headers(self, headers)?
            .embed(request)
            .await
    }

    async fn embed(&self, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
        self.inner.embed(request, None).await
    }
}
