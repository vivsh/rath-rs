//! Reusable controls and result compatibility for native audio generation.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::ops::RangeInclusive;

/// Native duration control with a range in seconds.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioDurationMapping {
    /// Native field.
    pub field: String,
    /// Inclusive allowed durations in seconds.
    pub seconds: RangeInclusive<f64>,
    /// Encodes integer milliseconds instead of numeric seconds.
    #[serde(default)]
    pub milliseconds: bool,
}

/// Additional audio result representations permitted by the binding.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeAudioResult {
    /// Accepts a URL string in place of the hosted file object.
    pub url_string: bool,
    /// Accepts a MIME-labelled base64 data URI.
    pub data_uri: bool,
    /// Accepts generic binary content metadata for a hosted file.
    pub octet_stream: bool,
}

/// Settings for a native sound generation endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeSoundMapping {
    /// Field containing the prompt.
    pub prompt_field: String,
    /// Optional duration control.
    pub duration: Option<AudioDurationMapping>,
    /// Optional seamless-loop flag.
    pub loop_field: Option<String>,
    /// Fixed native fields required by the endpoint.
    #[serde(default)]
    pub fixed: Map<String, Value>,
    /// Optional brackets enclosing the prompt (existing enclosing brackets are preserved).
    pub cue: bool,
    /// Native encodings allowed by a buffered audio response.
    #[serde(default)]
    pub encodings: Vec<String>,
    /// Extra result representations.
    #[serde(default)]
    pub result: NativeAudioResult,
}

/// Duration semantics supported by a music endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeMusicDuration {
    /// Native target length in seconds or milliseconds.
    Target {
        /// Numeric duration control.
        mapping: AudioDurationMapping,
    },
    /// Native maximum duration.
    Max {
        /// Numeric duration control.
        mapping: AudioDurationMapping,
    },
    /// Prompt direction with a prefix and suffix surrounding the duration.
    Prompt {
        /// Text before the numeric duration.
        prefix: String,
        /// Text after the numeric duration.
        suffix: String,
    },
}

/// Native instrumental control.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeInstrumental {
    /// Native boolean flag.
    Flag {
        /// Field holding the flag.
        field: String,
    },
    /// Native lyrics value for an instrumental piece.
    Lyrics {
        /// Lyrics field.
        field: String,
        /// Instrumental marker.
        value: String,
    },
    /// Prompt-only direction. Cannot guarantee instrumental generation.
    Prompt {
        /// Instruction to prepend when legacy input requests instrumental music.
        instruction: String,
    },
}

/// Composable settings for a native music generation endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeMusicMapping {
    /// Native prompt field.
    pub prompt_field: String,
    /// Supported duration semantics.
    pub duration: NativeMusicDuration,
    /// Instrumental control.
    pub instrumental: NativeInstrumental,
    /// Optional typed lyrics field.
    pub lyrics_field: Option<String>,
    /// Requires nonblank lyrics, including the instrumental marker where applicable.
    #[serde(default)]
    pub lyrics_required: bool,
    /// Maximum rendered prompt length.
    pub prompt_max_chars: Option<usize>,
    /// Nonnull native fields rejected on this route.
    #[serde(default)]
    pub forbidden_nonnull: Vec<String>,
    /// Fixed native fields required by the endpoint.
    #[serde(default)]
    pub fixed: Map<String, Value>,
    /// Extra result representations.
    #[serde(default)]
    pub result: NativeAudioResult,
}

use crate::audio::sound::SoundRequest;
use crate::registry::InputFields;
use crate::{ErrorKind, Provider, RathError};
impl NativeSoundMapping {
    pub(crate) fn fields(
        &self,
        provider: Provider,
        request: &SoundRequest,
        fields: &mut InputFields,
    ) -> Result<Map<String, Value>, RathError> {
        request.input().validate_prompt_only(request.references())?;
        if request.prompt.trim().is_empty() {
            return Err(invalid("sound prompt must not be blank"));
        }
        let mut payload = fields.take_inputs();
        let settings = request.settings();
        if settings.format().is_some() {
            return Err(RathError::unsupported(
                provider.clone(),
                "portable sound output format",
            ));
        }
        let seconds = settings.duration_seconds().or(request.duration_seconds);
        if let Some(duration) = &self.duration {
            if let Some(seconds) = settings.duration_seconds() {
                if payload.contains_key(&duration.field) {
                    return Err(invalid(&format!(
                        "portable sound setting conflicts with native {}",
                        duration.field
                    )));
                }
                if !duration.seconds.contains(&seconds) {
                    return Err(RathError::unsupported(
                        provider.clone(),
                        "requested sound duration",
                    ));
                }
            }
            duration.apply(&mut payload, seconds)?;
        } else if seconds.is_some() {
            return Err(RathError::unsupported(
                provider.clone(),
                "requested sound duration",
            ));
        }
        let looped = settings.looped().or(request.looped);
        if let Some(field) = &self.loop_field {
            if settings.looped().is_some() && payload.contains_key(field) {
                return Err(invalid("portable sound setting conflicts with native loop"));
            }
            if let Some(looped) = looped {
                payload.insert(field.clone(), Value::Bool(looped));
            }
            boolean(&payload, field)?;
        } else if looped == Some(true) {
            return Err(RathError::unsupported(
                provider.clone(),
                "seamless sound loops",
            ));
        }
        payload.extend(self.fixed.clone());
        payload.insert(
            self.prompt_field.clone(),
            Value::String(if self.cue {
                let prompt = request.prompt.trim();
                if prompt.starts_with('[') && prompt.ends_with(']') {
                    prompt.into()
                } else {
                    format!("[{prompt}]")
                }
            } else {
                request.prompt.clone()
            }),
        );
        Ok(payload)
    }
}
impl AudioDurationMapping {
    pub(crate) fn apply(
        &self,
        payload: &mut Map<String, Value>,
        seconds: Option<f64>,
    ) -> Result<(), RathError> {
        if let Some(seconds) = seconds {
            if !self.seconds.contains(&seconds) {
                return Err(invalid("duration is out of range"));
            }
            let value = if self.milliseconds {
                let millis = (seconds * 1000.0).round();
                if !(1.0..(u64::MAX as f64)).contains(&millis) {
                    return Err(invalid("duration cannot be represented in milliseconds"));
                }
                Value::from(millis as u64)
            } else {
                Value::from(seconds)
            };
            payload.insert(self.field.clone(), value);
        }
        if let Some(native) = payload.get(&self.field) {
            let seconds = if self.milliseconds {
                native.as_u64().map(|ms| ms as f64 / 1000.0)
            } else {
                native.as_f64()
            };
            if !seconds.is_some_and(|seconds| self.seconds.contains(&seconds)) {
                return Err(invalid("duration is out of range"));
            }
        }
        Ok(())
    }
}
fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}
pub(crate) fn boolean(map: &Map<String, Value>, key: &str) -> Result<(), RathError> {
    if map.get(key).is_some_and(|v| !v.is_boolean()) {
        return Err(invalid("invalid boolean control"));
    }
    Ok(())
}
