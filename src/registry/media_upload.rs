//! Explicit, provider-bound upload of caller-owned encoded media.
use super::ProviderRegistry;
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use std::{future::Future, pin::Pin};

/// Uploads encoded media without submitting a generation.
pub trait MediaUploadBackend: Send + Sync {
    /// Returns a hosted media URL suitable for subsequent requests.
    fn upload(
        &self,
        url: &ModelUrl,
        mime_type: &str,
        bytes: &[u8],
    ) -> impl Future<Output = Result<String, RathError>> + Send;
}

type Upload<'a> = Pin<Box<dyn Future<Output = Result<String, RathError>> + Send + 'a>>;
pub(super) trait ErasedMediaUpload: Send + Sync {
    fn upload<'a>(&'a self, url: &'a ModelUrl, mime_type: &'a str, bytes: &'a [u8]) -> Upload<'a>;
}
impl<B: MediaUploadBackend> ErasedMediaUpload for B {
    fn upload<'a>(&'a self, url: &'a ModelUrl, mime_type: &'a str, bytes: &'a [u8]) -> Upload<'a> {
        Box::pin(MediaUploadBackend::upload(self, url, mime_type, bytes))
    }
}

impl ProviderRegistry {
    /// Registers one explicit media upload backend for a provider. Duplicates fail.
    pub fn with_media_upload_backend(
        mut self,
        provider: Provider,
        backend: impl MediaUploadBackend + 'static,
    ) -> Result<Self, RathError> {
        let scheme = provider.as_str();
        if !super::url::valid_registration_provider(&provider) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "invalid or reserved external upload provider",
            ));
        }
        if self.media_uploads.contains_key(scheme) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("duplicate media upload backend for {scheme}"),
            ));
        }
        self.media_uploads.insert(scheme.into(), Box::new(backend));
        Ok(self)
    }

    /// Uploads caller-owned media using the selected provider and model locator.
    /// An empty registry never performs built-in uploads. The caller owns the resulting URL.
    pub async fn upload_media(
        &self,
        model_url: &str,
        mime_type: &str,
        bytes: &[u8],
    ) -> Result<String, RathError> {
        let url = super::url::parse_for(model_url, false)?;
        if let Some(backend) = self.media_uploads.get(url.provider().as_str()) {
            return backend.upload(&url, mime_type, bytes).await;
        }
        if self.builtins && url.provider() == &Provider::WaveSpeed {
            return crate::providers::queued_media::upload::upload_resolved(&url, mime_type, bytes)
                .await;
        }
        Err(RathError::unsupported(
            url.provider().clone(),
            "media upload in this registry",
        ))
    }
}
