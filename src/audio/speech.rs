use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::RathError;

/// Options used when constructing a speech synthesis or conversion client.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SpeechOptions {
    pub(crate) translator: crate::registry::translation::Selection<SpeechRequest>,
    /// Native provider defaults; must be an object and request settings take precedence.
    pub provider_config: Option<Value>,
    /// Directory containing an installed local speech model package. Remote providers do not use it.
    pub model_dir: Option<std::path::PathBuf>,
}

impl SpeechOptions {
    /// Selects caller-owned, separately installed local model assets.
    pub fn with_model_dir(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.model_dir = Some(path.into());
        self
    }

    /// Moves the native defaults and selected input mapping into a custom speech backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<SpeechRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Builds a provider client for the given model URL.
    pub async fn create(self, model_url: &str) -> Result<SpeechClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .speech(model_url, self)
            .await
    }
}

/// Compatibility name for the common audio encoding.
pub use super::generation::AudioFormat as SpeechFormat;

/// Optional output and language requirements for one utterance.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechSettings {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_speed"
    )]
    speed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<SpeechFormat>,
}

// JSON encodes non-finite floats as null, which would silently drop a requirement on restore.
fn serialize_speed<S: serde::Serializer>(
    value: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if value.is_some_and(|s| !s.is_finite()) {
        return Err(serde::ser::Error::custom("speech speed must be finite"));
    }
    value.serialize(serializer)
}

impl SpeechSettings {
    /// Requests a positive, finite speaking-rate multiplier. Each model has its own range.
    pub fn with_speed(mut self, speed: f64) -> Self {
        self.speed = Some(speed);
        self
    }
    /// Returns the requested speaking-rate multiplier.
    pub fn speed(&self) -> Option<f64> {
        self.speed
    }
    /// Requires the model to synthesize speech in the given language.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }
    /// Borrows the requested language tag.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }
    /// Requests the specified audio encoding.
    pub fn with_format(mut self, format: SpeechFormat) -> Self {
        self.format = Some(format);
        self
    }
    /// Returns the requested encoding.
    pub fn format(&self) -> Option<SpeechFormat> {
        self.format
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.speed.is_none() && self.language.is_none() && self.format.is_none()
    }
}

/// Primary input for speech generation or performance-preserving voice conversion.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SpeechInput {
    /// Exact words to synthesize.
    TextToSpeech {
        /// Spoken text.
        text: String,
    },
    /// Recording whose delivery drives the resulting speech.
    SpeechToSpeech {
        /// Source recording.
        audio: super::generation::AudioData,
    },
}

impl Default for SpeechInput {
    fn default() -> Self {
        Self::TextToSpeech {
            text: String::new(),
        }
    }
}

impl From<String> for SpeechInput {
    fn from(text: String) -> Self {
        Self::TextToSpeech { text }
    }
}

impl From<&str> for SpeechInput {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

/// Preserve the earlier string wire format for text requests.
mod input_wire {
    use super::*;
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Wire {
        Text(String),
        Typed(SpeechInput),
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<SpeechInput, D::Error> {
        Ok(match Wire::deserialize(d)? {
            Wire::Text(text) => text.into(),
            Wire::Typed(input) => input,
        })
    }
    pub(super) fn serialize<S: serde::Serializer>(
        input: &SpeechInput,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match input {
            SpeechInput::TextToSpeech { text } => text.serialize(s),
            other => other.serialize(s),
        }
    }
}

/// Speech generation request.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct SpeechRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) webhook_url: Option<String>,
    /// Primary speech input; empty or whitespace-only text is invalid.
    #[serde(with = "input_wire")]
    pub(crate) input: SpeechInput,
    /// Scoped voice identity; omission uses a provider default only where supported.
    pub(crate) voice: Option<super::voice::Voice>,
    /// Original string format selector, retained for existing saved requests and native presets.
    pub(crate) format: Option<String>,
    /// Original top-level language selector with its existing provider-specific precedence.
    pub(crate) language: Option<String>,
    /// Per-utterance delivery instructions; unsupported explicit controls fail.
    pub(crate) instructions: Option<String>,
    /// Native request settings, overriding client defaults; supplied typed fields take precedence.
    pub(crate) provider_config: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "SpeechSettings::is_empty")]
    pub(crate) settings: SpeechSettings,
}

/// Completed synthesized or converted speech.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeechResponse {
    /// MIME type describing the returned audio bytes.
    pub mime_type: String,
    /// Complete audio bytes; Fal downloads its generated file before returning.
    pub data: Vec<u8>,
    /// Original provider result when available, including model-specific metadata.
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

/// Provider-agnostic speech client.
#[path = "speech_client.rs"]
mod client;
pub use client::{SpeechBackend, SpeechClient};

impl SpeechOptions {
    /// Sets `provider_config` for this value.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

impl SpeechRequest {
    /// Constructs required values; optional controls start unset.
    pub fn new(input: SpeechInput) -> Self {
        Self {
            input,
            voice: None,
            format: None,
            language: None,
            instructions: None,
            provider_config: None,
            webhook_url: None,
            settings: SpeechSettings::default(),
        }
    }
    /// Replaces the request's portable settings. Legacy format and language may coexist only for distinct controls.
    pub fn with_settings(mut self, settings: SpeechSettings) -> Self {
        self.settings = settings;
        self
    }
    /// Borrows this utterance's portable settings.
    pub fn settings(&self) -> &SpeechSettings {
        &self.settings
    }
    /// Borrows the primary speech input.
    pub fn input(&self) -> &SpeechInput {
        &self.input
    }

    /// Borrows text for a synthesis-only route, rejecting a supplied recording.
    pub fn text_input(&self) -> Result<&str, RathError> {
        match &self.input {
            SpeechInput::TextToSpeech { text } => Ok(text),
            _ => Err(RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this speech operation requires text",
            )),
        }
    }
    /// Borrows the scoped speaker identity.
    pub fn voice(&self) -> Option<&super::voice::Voice> {
        self.voice.as_ref()
    }
    /// Returns the portable or legacy output format name.
    pub fn format(&self) -> Option<&str> {
        self.settings
            .format
            .map(SpeechFormat::as_str)
            .or(self.format.as_deref())
    }
    /// Returns the portable or legacy spoken-language tag.
    pub fn language(&self) -> Option<&str> {
        self.settings.language().or(self.language.as_deref())
    }
    /// Borrows the per-utterance delivery instructions.
    pub fn instructions(&self) -> Option<&str> {
        self.instructions.as_deref()
    }
    /// Borrows the optional submission callback URL.
    pub fn webhook_url(&self) -> Option<&str> {
        self.webhook_url.as_deref()
    }
    /// Borrows the native request options.
    pub fn provider_config(&self) -> Option<&Value> {
        self.provider_config.as_ref()
    }

    /// Checks portable values and ambiguous combinations with pre-settings request fields.
    pub(crate) fn validate_settings(&self) -> Result<(), RathError> {
        use super::voice::invalid;
        if self
            .settings
            .speed
            .is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(invalid("speech speed must be positive and finite"));
        }
        if self
            .settings
            .language()
            .is_some_and(|l| l.trim().is_empty())
        {
            return Err(invalid("speech language cannot be blank"));
        }
        if (self.settings.format.is_some() && self.format.is_some())
            || (self.settings.language.is_some() && self.language.is_some())
        {
            return Err(invalid(
                "portable speech setting conflicts with legacy request field",
            ));
        }
        Ok(())
    }
    /// Checks both native layers before an adapter writes a portable control.
    pub(crate) fn check_native(
        &self,
        defaults: Option<&Value>,
        path: &str,
    ) -> Result<(), RathError> {
        if [defaults, self.provider_config()]
            .into_iter()
            .flatten()
            .any(|v| v.pointer(path).is_some())
        {
            return Err(super::voice::invalid(&format!(
                "portable speech setting conflicts with native {path}"
            )));
        }
        Ok(())
    }
    /// Sets `voice` for this value.
    pub fn with_voice(mut self, value: super::voice::Voice) -> Self {
        self.voice = Some(value);
        self
    }
    /// Requests a legacy format or native preset. Use SpeechSettings for portable encodings.
    pub fn with_format(mut self, value: String) -> Self {
        self.format = Some(value);
        self
    }
    /// Sets the legacy top-level language selector, retaining its native override behavior.
    pub fn with_language(mut self, value: String) -> Self {
        self.language = Some(value);
        self
    }
    /// Sets `instructions` for this value.
    pub fn with_instructions(mut self, value: String) -> Self {
        self.instructions = Some(value);
        self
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

impl SpeechResponse {
    /// Constructs required values; optional controls start unset.
    pub fn new(mime_type: String, data: Vec<u8>) -> Self {
        Self {
            mime_type,
            data,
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

pub use super::speech_translator::SpeechTranslator;
