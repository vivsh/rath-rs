//! Model-bound sound generation.

use super::generation::{AudioData, AudioFormat, AudioInput};
pub use super::translator::SoundTranslator;
use crate::RathError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Immutable native defaults for a sound client.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SoundOptions {
    pub(crate) translator: crate::registry::translation::Selection<SoundRequest>,
    /// Object-shaped provider defaults.
    pub provider_config: Option<Value>,
}
impl SoundOptions {
    /// Moves the native defaults and selected input mapping into a custom sound backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<SoundRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Constructs a model-bound client without submitting generation.
    pub async fn create(self, model_url: &str) -> Result<SoundClient, RathError> {
        crate::registry::ProviderRegistry::standalone_for(model_url)?
            .sound(model_url, self)
            .await
    }
    /// Sets native provider defaults.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}

/// Portable controls for one sound effect. Unset controls defer to native options or model defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SoundSettings {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_duration"
    )]
    duration_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    looped: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<AudioFormat>,
}

impl SoundSettings {
    /// Requests a target duration in seconds. The model must support the positive finite value.
    pub fn with_duration_seconds(mut self, seconds: f64) -> Self {
        self.duration_seconds = Some(seconds);
        self
    }

    /// Returns the requested target duration.
    pub fn duration_seconds(&self) -> Option<f64> {
        self.duration_seconds
    }

    /// Requires a seamless loop when true. False allows an ordinary effect.
    pub fn with_looped(mut self, looped: bool) -> Self {
        self.looped = Some(looped);
        self
    }

    /// Returns the explicit looping preference, if supplied.
    pub fn looped(&self) -> Option<bool> {
        self.looped
    }

    /// Requests a supported output audio encoding.
    pub fn with_format(mut self, format: AudioFormat) -> Self {
        self.format = Some(format);
        self
    }
    /// Returns the requested output encoding.
    pub fn format(&self) -> Option<AudioFormat> {
        self.format
    }
    fn is_empty(&self) -> bool {
        self.duration_seconds.is_none() && self.looped.is_none() && self.format.is_none()
    }
}

// A nonfinite float in JSON would restore as an omitted duration.
fn serialize_duration<S: serde::Serializer>(
    seconds: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if seconds.is_some_and(|seconds| !seconds.is_finite()) {
        return Err(serde::ser::Error::custom("sound duration must be finite"));
    }
    seconds.serialize(serializer)
}

/// Caller-owned sound description, portable controls and native overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SoundRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Nonblank description.
    pub prompt: String,
    #[serde(default, skip_serializing_if = "AudioInput::is_text")]
    input: AudioInput,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    references: Vec<AudioData>,
    /// Legacy target duration in seconds, taking precedence over native options.
    pub duration_seconds: Option<f64>,
    /// Legacy looping preference, taking precedence over native options.
    pub looped: Option<bool>,
    /// Object-shaped native request overrides.
    pub provider_config: Option<Value>,
    #[serde(default, skip_serializing_if = "SoundSettings::is_empty")]
    settings: SoundSettings,
}
impl SoundRequest {
    /// Creates a request with all optional controls unset.
    pub fn new(prompt: String) -> Self {
        Self {
            prompt,
            ..Self::default()
        }
    }
    /// Selects the primary recording or prompt-driven generation.
    pub fn with_input(mut self, input: AudioInput) -> Self {
        self.input = input;
        self
    }
    /// Borrows the primary input.
    pub fn input(&self) -> &AudioInput {
        &self.input
    }
    /// Appends supplemental audio guidance in caller order.
    pub fn with_reference(mut self, audio: AudioData) -> Self {
        self.references.push(audio);
        self
    }
    /// Borrows the ordered guidance recordings.
    pub fn references(&self) -> &[AudioData] {
        &self.references
    }
    /// Replaces the portable controls for this request.
    pub fn with_settings(mut self, settings: SoundSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Borrows the portable controls. Pre-settings saved requests have empty settings.
    pub fn settings(&self) -> &SoundSettings {
        &self.settings
    }

    /// Rejects invalid portable durations and overlapping legacy controls before dispatch.
    pub(crate) fn validate_settings(&self) -> Result<(), RathError> {
        if self
            .settings
            .duration_seconds
            .is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                "sound duration must be positive and finite",
            ));
        }
        for (duplicate, field) in [
            (
                self.duration_seconds.is_some() && self.settings.duration_seconds.is_some(),
                "duration_seconds",
            ),
            (
                self.looped.is_some() && self.settings.looped.is_some(),
                "looped",
            ),
        ] {
            if duplicate {
                return Err(RathError::new(
                    crate::ErrorKind::Validation,
                    format!("portable sound setting conflicts with legacy {field}"),
                ));
            }
        }
        Ok(())
    }

    /// Sets the legacy duration in seconds.
    pub fn with_duration_seconds(mut self, value: f64) -> Self {
        self.duration_seconds = Some(value);
        self
    }
    /// Sets the looped control.
    pub fn with_looped(mut self, value: bool) -> Self {
        self.looped = Some(value);
        self
    }
    /// Sets native request overrides.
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
#[path = "sound_client.rs"]
mod client;
pub use client::{SoundBackend, SoundClient};

#[cfg(test)]
#[path = "tests/sound.rs"]
mod tests;
