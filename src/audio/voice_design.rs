//! Stateless voice-preview generation and explicit provider-side registration.
use super::voice::{Voice, VoiceSample};
use crate::core::RathError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Immutable native defaults for a voice design client.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct VoiceDesignOptions {
    /// Native provider settings, overridden by request settings and typed inputs.
    pub provider_config: Option<Value>,
}

impl VoiceDesignOptions {
    /// Constructs an adapter or fails if the selected provider/model cannot design voices.
    pub async fn create(self, model_url: &str) -> Result<VoiceDesignClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .voice_design(model_url, self)
            .await
    }
}

/// Describes a voice and the exact words to use when auditioning it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VoiceDesignRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Vocal identity, such as timbre and accent; must not be blank.
    pub description: String,
    /// Exact sample words; adapters validate native length limits.
    pub text: String,
    /// Optional BCP-47 language tag; unsupported explicit selections fail.
    pub language: Option<String>,
    /// Native controls; typed fields take precedence.
    pub provider_config: Option<Value>,
}

/// Auditionable recording, not implicitly a registered or synthesis-ready voice.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VoicePreview {
    /// Generated recording and transcript.
    pub sample: VoiceSample,
    /// Adapter-defined namespace for validating native registration.
    pub scope: String,
    /// Opaque native preview identifier; may expire and is not a TTS voice ID.
    pub registration_token: Option<String>,
}

/// Generated previews in provider order, owned entirely by the caller.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VoiceDesignResponse {
    /// Nonempty list of auditionable candidates.
    pub previews: Vec<VoicePreview>,
    /// Original provider output; may contain private text and audio.
    pub raw_metadata: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider: Option<crate::Provider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<crate::TokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) provider_cost: Option<crate::ProviderCost>,
}

/// Voice design capability, independent of cloning and speech synthesis.
#[path = "voice_design_client.rs"]
mod client;
pub use client::{VoiceDesignBackend, VoiceDesignClient};

impl VoiceDesignOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl VoiceDesignRequest {
    /// Constructs required values; optional controls start unset.
    pub fn new(description: String, text: String) -> Self {
        Self {
            description,
            text,
            language: None,
            provider_config: None,
            webhook_url: None,
        }
    }
    /// Sets `language` for this value.
    pub fn with_language(mut self, value: String) -> Self {
        self.language = Some(value);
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

impl VoicePreview {
    /// Constructs required values; optional controls start unset.
    pub fn new(sample: VoiceSample, scope: String) -> Self {
        Self {
            sample,
            scope,
            registration_token: None,
        }
    }
    /// Sets `registration_token` for this value.
    pub fn with_registration_token(mut self, value: String) -> Self {
        self.registration_token = Some(value);
        self
    }
}

impl VoiceDesignResponse {
    /// Constructs required values; optional controls start unset.
    pub fn new(previews: Vec<VoicePreview>) -> Self {
        Self {
            previews,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Sets `raw_metadata` for this value.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}
