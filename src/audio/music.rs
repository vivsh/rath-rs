//! Model-bound music generation.

use crate::RathError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Immutable native defaults for a music client.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MusicOptions {
    pub(crate) translator: crate::registry::translation::Selection<MusicRequest>,
    /// Object-shaped provider defaults.
    pub provider_config: Option<Value>,
}
impl MusicOptions {
    /// Moves the native defaults and selected input mapping into a custom music backend.
    pub fn into_parts(
        self,
    ) -> (
        Option<Value>,
        Option<std::sync::Arc<dyn crate::registry::Translator<MusicRequest>>>,
    ) {
        (self.provider_config, self.translator)
    }

    /// Constructs a model-bound client without submitting generation.
    pub async fn create(self, model_url: &str) -> Result<MusicClient, RathError> {
        crate::registry::ProviderRegistry::with_builtins()
            .music(model_url, self)
            .await
    }
    /// Sets native provider defaults.
    pub fn with_provider_config(mut self, value: Value) -> Self {
        self.provider_config = Some(value);
        self
    }
}
/// Specifies how the bound music model must interpret a duration in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MusicDuration {
    /// Request a track length using a native generation control.
    TargetSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
    /// Set a native upper bound. The generated track can end earlier.
    MaxSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
    /// Express timing as a direction in the prompt, with no enforced length.
    PromptHintSeconds(#[serde(serialize_with = "serialize_seconds")] f64),
}

impl MusicDuration {
    /// Returns the requested seconds, independent of the timing contract.
    pub fn seconds(self) -> f64 {
        match self {
            Self::TargetSeconds(s) | Self::MaxSeconds(s) | Self::PromptHintSeconds(s) => s,
        }
    }
}

fn serialize_seconds<S: serde::Serializer>(
    seconds: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !seconds.is_finite() {
        return Err(serde::ser::Error::custom("music duration must be finite"));
    }
    serializer.serialize_f64(*seconds)
}

/// Per-request music controls. Omitted controls defer to native options or model defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MusicSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration: Option<MusicDuration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instrumental: Option<bool>,
}

impl MusicSettings {
    /// Replaces the timing requirement. Seconds must be positive, finite and supported by the model.
    pub fn with_duration(mut self, duration: MusicDuration) -> Self {
        self.duration = Some(duration);
        self
    }
    /// Returns the requested timing contract.
    pub fn duration(&self) -> Option<MusicDuration> {
        self.duration
    }
    /// Requires instrumental generation when true. False permits vocals.
    pub fn with_instrumental(mut self, instrumental: bool) -> Self {
        self.instrumental = Some(instrumental);
        self
    }
    /// Returns the instrumental requirement, including an explicit permission to use vocals.
    pub fn instrumental(&self) -> Option<bool> {
        self.instrumental
    }
    fn is_empty(&self) -> bool {
        self.duration.is_none() && self.instrumental.is_none()
    }
}

/// Caller-owned musical brief, portable controls and native overrides.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MusicRequest {
    /// Per-request HTTPS completion callback for supported queued providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webhook_url: Option<String>,
    /// Nonblank description.
    pub prompt: String,
    /// Legacy duration in seconds, interpreted according to the selected endpoint.
    pub duration_seconds: Option<f64>,
    /// Legacy instrumental control, including prompt direction on Lyria.
    pub instrumental: Option<bool>,
    /// Object-shaped native request overrides.
    pub provider_config: Option<Value>,
    #[serde(default, skip_serializing_if = "MusicSettings::is_empty")]
    settings: MusicSettings,
}
impl MusicRequest {
    /// Creates a request with all optional controls unset.
    pub fn new(prompt: String) -> Self {
        Self {
            prompt,
            ..Self::default()
        }
    }
    /// Replaces portable controls. A legacy and portable value for the same control is ambiguous.
    pub fn with_settings(mut self, settings: MusicSettings) -> Self {
        self.settings = settings;
        self
    }
    /// Borrows the portable controls, which are empty for pre-settings saved requests.
    pub fn settings(&self) -> &MusicSettings {
        &self.settings
    }

    /// Rejects malformed portable values and duplicate legacy controls before backend dispatch.
    fn validate_settings(&self) -> Result<(), RathError> {
        if self
            .settings
            .duration
            .is_some_and(|d| !d.seconds().is_finite() || d.seconds() <= 0.0)
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                "music duration must be positive and finite",
            ));
        }
        if (self.duration_seconds.is_some() && self.settings.duration.is_some())
            || (self.instrumental.is_some() && self.settings.instrumental.is_some())
        {
            return Err(RathError::new(
                crate::ErrorKind::Validation,
                "portable music setting conflicts with legacy request field",
            ));
        }
        Ok(())
    }
    /// Sets duration in seconds.
    pub fn with_duration_seconds(mut self, value: f64) -> Self {
        self.duration_seconds = Some(value);
        self
    }
    /// Sets the instrumental control.
    pub fn with_instrumental(mut self, value: bool) -> Self {
        self.instrumental = Some(value);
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
#[path = "music_client.rs"]
mod client;
pub use client::{MusicBackend, MusicClient};

#[cfg(test)]
#[path = "tests/music.rs"]
mod tests;
