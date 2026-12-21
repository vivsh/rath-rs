use crate::core::RathError;
use serde_json::Value;

/// Immutable provider configuration; no jobs or callback state are retained.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct VideoOptions {
    pub(crate) translator: crate::registry::translation::Selection<super::VideoRequest>,
    /// Object-shaped native defaults, overridden by request settings and explicit inputs.
    pub provider_config: Option<Value>,
}
impl VideoOptions {
    /// Moves native defaults and the registry-selected mapping into a custom video backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<super::VideoRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Selects provider and endpoint from a URL without generation.
    /// Invalid URLs/configuration or unsupported providers return an error.
    ///
    /// ```no_run
    /// use rath::images::ImageData;
    /// use rath::video::{VideoInput, VideoOptions, VideoRequest};
    /// # async fn example() -> Result<(), rath::RathError> {
    /// let client = VideoOptions::default()
    ///     .create("fal:///fal-ai/kling-video/v3/pro/image-to-video").await?;
    /// let request = VideoRequest::new("The character waves.".into(), VideoInput::ImageToVideo {
    ///     start_image: ImageData::Url { url: "https://example.com/shot.png".into() },
    ///     end_image: None,
    /// });
    /// let job = client.submit(&request).await?;
    /// let output = client.poll(&job).await?;
    /// # Ok(()) }
    /// ```
    pub async fn create(self, model_url: &str) -> Result<VideoClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .video(model_url, self)
            .await
    }
}

#[cfg(test)]
#[path = "tests/client.rs"]
mod tests;
/// Video submission, polling, and verified callbacks without caller-state ownership.
use super::VideoClient;

impl VideoOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}
