//! Authentication of job callbacks selected by an application-owned binding.
use super::{ProviderRegistry, url};
use crate::{ErrorKind, RathError};
use http::HeaderMap;
use std::{future::Future, pin::Pin};

/// Authenticates a callback and extracts the provider ID used in its polling receipt.
pub trait WebhookVerifier: Send + Sync {
    /// Verifies the original headers and body. Return an error if authentication or identity fails.
    fn verify(
        &self,
        headers: &HeaderMap,
        raw_body: &[u8],
    ) -> impl Future<Output = Result<String, RathError>> + Send;
}

/// Built-in choices for authenticating callbacks.
#[non_exhaustive]
pub enum WebhookBinding {
    /// Verifies fal queue callbacks with fal's signing keys.
    Fal,
    /// Verifies WaveSpeed callbacks requested through the Standard Webhooks transport.
    WaveSpeed {
        /// Environment variable containing the provider's `whsec_` signing secret.
        signing_secret_env: String,
    },
    /// Verifies callbacks for a Krea integration's exact destination URL.
    Krea {
        /// The exact URL supplied with the job, including any query string.
        webhook_url: String,
    },
    /// Verifies Replicate callbacks with the provider's signing secret.
    Replicate {
        /// Environment variable containing the provider's `whsec_` signing secret.
        signing_secret_env: String,
    },
    /// Verifies callbacks sent by a registered Gemini project for Veo jobs.
    GeminiVideo {
        /// Name of the environment variable that holds this project's webhook signing secret.
        signing_secret_env: String,
    },
    /// Verifies video callbacks signed by an OpenRouter workspace.
    OpenRouterVideo {
        /// Name of the environment variable that holds the workspace's webhook signing secret.
        signing_secret_env: String,
    },
}

impl WebhookVerifier for WebhookBinding {
    async fn verify(&self, headers: &HeaderMap, raw_body: &[u8]) -> Result<String, RathError> {
        match self {
            Self::Fal => crate::fal::verify_webhook(headers, raw_body).await,
            Self::WaveSpeed { signing_secret_env } => {
                crate::providers::queued_media::webhook::verify_standard(
                    crate::Provider::WaveSpeed,
                    signing_secret_env,
                    headers,
                    raw_body,
                )
            }
            Self::Krea { webhook_url } => {
                crate::providers::queued_media::webhook::verify_krea(webhook_url, headers, raw_body)
                    .await
            }
            Self::Replicate { signing_secret_env } => {
                crate::providers::queued_media::webhook::verify_standard(
                    crate::Provider::Replicate,
                    signing_secret_env,
                    headers,
                    raw_body,
                )
            }
            Self::GeminiVideo { signing_secret_env } => {
                crate::providers::verify_gemini_video_webhook(signing_secret_env, headers, raw_body)
            }
            Self::OpenRouterVideo { signing_secret_env } => {
                crate::providers::verify_openrouter_video_webhook(
                    signing_secret_env,
                    headers,
                    raw_body,
                )
            }
        }
    }
}

type Verification<'a> = Pin<Box<dyn Future<Output = Result<String, RathError>> + Send + 'a>>;

pub(super) trait ErasedWebhookVerifier: Send + Sync {
    fn verify<'a>(&'a self, headers: &'a HeaderMap, raw_body: &'a [u8]) -> Verification<'a>;
}

impl<V: WebhookVerifier> ErasedWebhookVerifier for V {
    fn verify<'a>(&'a self, headers: &'a HeaderMap, raw_body: &'a [u8]) -> Verification<'a> {
        Box::pin(WebhookVerifier::verify(self, headers, raw_body))
    }
}

impl ProviderRegistry {
    /// Registers a verifier under an application-owned name without contacting the provider.
    ///
    /// Names match `[a-z][a-z0-9.-]*`. Invalid names and duplicates return a validation error.
    pub fn with_webhook_binding<V: WebhookVerifier + 'static>(
        mut self,
        name: &str,
        verifier: V,
    ) -> Result<Self, RathError> {
        if !url::valid_scheme(name) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "webhook binding name must match [a-z][a-z0-9.-]*",
            ));
        }
        if self.webhook_bindings.contains_key(name) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "webhook binding is already registered",
            ));
        }
        self.webhook_bindings
            .insert(name.into(), Box::new(verifier));
        Ok(self)
    }

    /// Uses the verifier selected by the application's HTTP route and returns the authenticated
    /// job ID. An unknown binding returns `UnsupportedCapability`. The caller looks up a receipt
    /// in the binding's scope and polls with the original model-bound client.
    pub async fn verify_webhook(
        &self,
        binding: &str,
        headers: &HeaderMap,
        raw_body: &[u8],
    ) -> Result<String, RathError> {
        let verifier = self.webhook_bindings.get(binding).ok_or_else(|| {
            RathError::new(
                ErrorKind::UnsupportedCapability,
                "webhook binding is not registered",
            )
        })?;
        verifier.verify(headers, raw_body).await
    }
}

#[cfg(test)]
#[path = "tests/webhook.rs"]
mod tests;
