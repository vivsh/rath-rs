pub use super::translator::SttTranslator;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::generation::AudioData;
use crate::core::RathError;

/// Options used when constructing a speech-to-text client.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SttOptions {
    pub(crate) translator: crate::registry::translation::Selection<SttRequest>,
    /// Native provider defaults; Fal requires a JSON object and request settings take precedence.
    pub provider_config: Option<Value>,
    /// Directory containing an installed local speech model package. Remote providers do not use it.
    pub model_dir: Option<std::path::PathBuf>,
}

impl SttOptions {
    /// Selects caller-owned, separately installed local model assets.
    pub fn with_model_dir(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.model_dir = Some(path.into());
        self
    }

    /// Moves the native defaults and selected input mapping into a custom stt backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<SttRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Builds a provider client for the given model URL.
    pub async fn create(self, model_url: &str) -> Result<SttClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .stt(model_url, self)
            .await
    }
}

/// Portable requirements for one recording. Omission preserves the selected model's defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    language: Option<String>,
}

impl SttSettings {
    /// Sets the expected spoken language using a lowercase language code, such as `hi`.
    /// The model-bound client checks which codes it supports before submission.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Returns the expected input language, if supplied.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    fn is_empty(&self) -> bool {
        self.language.is_none()
    }
}

/// Speech-to-text request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SttRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    #[serde(flatten, with = "super::generation::source_wire")]
    audio: AudioData,
    /// Native request settings, such as language or diarization, overriding client defaults.
    pub provider_config: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "SttSettings::is_empty")]
    settings: SttSettings,
}

/// Speech-to-text response.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct SttResponse {
    /// Transcription text; an empty transcript can be a valid provider result.
    pub text: String,
    /// Original provider result, including timestamps and speakers when supplied.
    pub raw_metadata: Option<serde_json::Value>,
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

/// Provider-agnostic speech-to-text client.
#[path = "stt_client.rs"]
mod client;
pub use client::{SttBackend, SttClient};

impl SttOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl SttRequest {
    /// Constructs required values; optional controls start unset.
    pub fn new(mime_type: String, data: Vec<u8>) -> Self {
        Self::from_audio(AudioData::Bytes { mime_type, data })
    }

    /// Constructs a request from a hosted or inline recording.
    pub fn from_audio(audio: AudioData) -> Self {
        Self {
            audio,
            provider_config: None,
            webhook_url: None,
            settings: SttSettings::default(),
        }
    }
    /// Borrows the recording without downloading or encoding it.
    pub fn audio(&self) -> &AudioData {
        &self.audio
    }

    /// Replaces this recording's portable transcription settings.
    pub fn with_settings(mut self, settings: SttSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Borrows the portable settings, empty for recordings saved before settings were added.
    pub fn settings(&self) -> &SttSettings {
        &self.settings
    }

    /// Checks the syntax independently of the bound model, including for restored requests.
    pub(crate) fn validate_settings(&self) -> Result<(), RathError> {
        if let Some(code) = self.settings.language()
            && (!(2..=3).contains(&code.len()) || !code.bytes().all(|b| b.is_ascii_lowercase()))
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                "input language must be a lowercase two- or three-letter language code",
            ));
        }
        Ok(())
    }

    /// Rejects a duplicate native selector even when its value is null or matches the portable input.
    pub(crate) fn check_language_field(
        &self,
        defaults: Option<&Value>,
        field: &str,
    ) -> Result<(), RathError> {
        if [defaults, self.provider_config.as_ref()]
            .into_iter()
            .flatten()
            .any(|v| v.get(field).is_some())
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                format!("portable input language conflicts with native {field}"),
            ));
        }
        Ok(())
    }
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: serde_json::Value) -> Self {
        self.provider_config = Some(value);
        self
    }
    /// Requests a completion callback. Submission validates the URL and backend support.
    pub fn with_webhook_url(mut self, value: String) -> Self {
        self.webhook_url = Some(value);
        self
    }
}

impl SttResponse {
    /// Constructs required values; optional controls start unset.
    pub fn new(text: String) -> Self {
        Self {
            text,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Sets `raw_metadata` for this value.
    pub fn with_raw_metadata(mut self, value: serde_json::Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}
