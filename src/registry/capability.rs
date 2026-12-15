//! The public capability-specific construction contract.
use crate::{ModelUrl, RathError};
use std::{future::Future, sync::Arc};

/// Constructs one client type from validated options. Construction must never submit a job.
///
/// Register only the capabilities implemented by your provider. The registry requires the
/// matching client type and never retries another factory after a construction failure.
///
/// ```compile_fail
/// use rath::{ModelUrl, Provider, RathError, images::ImageClient, video::VideoOptions};
/// use rath::registry::{ProviderRegistry, ProviderFactory};
/// struct Wrong;
/// impl ProviderFactory<VideoOptions> for Wrong {
///     type Client = ImageClient;
///     async fn create(&self, _: &ModelUrl, _: VideoOptions) -> Result<ImageClient,RathError> {
///         Err(RathError::new(rath::ErrorKind::Validation, "wrong client"))
///     }
/// }
/// let _ = ProviderRegistry::new().with_video_factory(Provider::Fal, Wrong);
/// ```
pub trait ProviderFactory<O>: Send + Sync {
    /// Model-bound client that can outlive the registry.
    type Client: Send + Sync + 'static;
    /// Opt in only if the factory consumes or forwards the selected translator.
    const ACCEPTS_TRANSLATORS: bool = false;
    /// Creates a client or reports a configuration or unsupported-capability error.
    fn create(
        &self,
        url: &ModelUrl,
        options: O,
    ) -> impl Future<Output = Result<Self::Client, RathError>> + Send;
}

impl<O, F: ProviderFactory<O>> ProviderFactory<O> for Arc<F> {
    type Client = F::Client;
    const ACCEPTS_TRANSLATORS: bool = F::ACCEPTS_TRANSLATORS;
    fn create(
        &self,
        url: &ModelUrl,
        options: O,
    ) -> impl Future<Output = Result<Self::Client, RathError>> + Send {
        (**self).create(url, options)
    }
}
