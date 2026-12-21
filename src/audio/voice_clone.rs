//! Stateless creation of reusable voice identities from reference audio.
use super::voice::{Voice, VoiceSample};
use crate::core::RathError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Immutable native defaults for a cloning client.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct VoiceCloneOptions {
    /// Provider settings; typed input takes precedence.
    pub provider_config: Option<Value>,
}

impl VoiceCloneOptions {
    /// Constructs an adapter or reports an unsupported cloning capability.
    pub async fn create(self, model_url: &str) -> Result<VoiceCloneClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .voice_clone(model_url, self)
            .await
    }
}

/// Optional processing for the reference audio of a single clone request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceCloneSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    noise_reduction: Option<bool>,
}

impl VoiceCloneSettings {
    /// Explicitly enables or disables background noise removal on supporting models.
    pub fn with_noise_reduction(mut self, enabled: bool) -> Self {
        self.noise_reduction = Some(enabled);
        self
    }

    /// Returns the requested choice. Omission leaves processing to the provider.
    pub fn noise_reduction(&self) -> Option<bool> {
        self.noise_reduction
    }

    fn is_empty(&self) -> bool {
        self.noise_reduction.is_none()
    }
}

/// Caller-owned reference recordings used to create a voice.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VoiceCloneRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Nonempty reference recordings; native count/transcript requirements are validated.
    pub samples: Vec<VoiceSample>,
    /// Name for providers that create a remote resource; never generated implicitly.
    pub name: Option<String>,
    /// Native per-request overrides. An explicit noise-reduction setting must have a single source.
    pub provider_config: Option<Value>,
    #[serde(default, skip_serializing_if = "VoiceCloneSettings::is_empty")]
    settings: VoiceCloneSettings,
}

/// Independent cloning capability; callers are responsible for rights to reference recordings.
#[path = "voice_clone_client.rs"]
mod client;
pub use client::{VoiceCloneBackend, VoiceCloneClient};

impl VoiceCloneOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl VoiceCloneRequest {
    /// Constructs required values; optional controls start unset.
    pub fn new(samples: Vec<VoiceSample>) -> Self {
        Self {
            samples,
            name: None,
            provider_config: None,
            webhook_url: None,
            settings: VoiceCloneSettings::default(),
        }
    }
    /// Replaces the portable processing settings on this request.
    pub fn with_settings(mut self, settings: VoiceCloneSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Borrows the portable settings, including for requests restored from storage.
    pub fn settings(&self) -> &VoiceCloneSettings {
        &self.settings
    }

    /// Rejects a native duplicate in either layer, even when it is null or agrees.
    pub(crate) fn check_noise_reduction(
        &self,
        defaults: Option<&Value>,
        field: &str,
    ) -> Result<(), RathError> {
        if self.settings.noise_reduction.is_some()
            && [defaults, self.provider_config.as_ref()]
                .into_iter()
                .flatten()
                .any(|config| config.get(field).is_some())
        {
            return Err(super::voice::invalid(&format!(
                "portable noise reduction conflicts with native {field}"
            )));
        }
        Ok(())
    }

    /// Sets `name` for this value.
    pub fn with_name(mut self, value: String) -> Self {
        self.name = Some(value);
        self
    }
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
    /// Requests a completion callback. Submission validates the URL and backend support.
    pub fn with_webhook_url(mut self, value: String) -> Self {
        self.webhook_url = Some(value);
        self
    }
}
