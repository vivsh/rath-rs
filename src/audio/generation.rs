//! Caller-owned audio job receipts and result snapshots.

use crate::{ErrorKind, RathError};
use base64::{Engine, engine::general_purpose::STANDARD, read::DecoderReader};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;

/// Encoded audio or a location usable as input or caller-owned output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AudioData {
    /// HTTP(S) URL; downloads must not use provider credentials.
    Url {
        /// Media location, possibly temporary or private.
        url: String,
    },
    /// Complete raw encoded file bytes.
    Bytes {
        /// Audio MIME type.
        mime_type: String,
        /// Encoded file bytes.
        data: Vec<u8>,
    },
    /// Complete standard-base64 encoded audio.
    Base64 {
        /// Parameter-free audio MIME type.
        mime_type: String,
        /// Standard base64 without a data URI.
        data: String,
    },
}
impl AudioData {
    /// Borrows or decodes inline audio. Hosted audio requires an explicit download.
    pub fn inline_bytes(&self) -> Result<(&str, Cow<'_, [u8]>), RathError> {
        let (mime, bytes) = match self {
            Self::Bytes { mime_type, data } => (mime_type.as_str(), Cow::Borrowed(data.as_slice())),
            Self::Base64 { mime_type, data } => (
                mime_type.as_str(),
                Cow::Owned(STANDARD.decode(data).map_err(|e| {
                    RathError::new(ErrorKind::Validation, "invalid audio base64")
                        .with_source(RathError::from_native_error(ErrorKind::Deserialize, &e))
                })?),
            ),
            Self::Url { .. } => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "this route requires inline audio bytes",
                ));
            }
        };
        if bytes.is_empty() {
            return Err(RathError::new(
                ErrorKind::Validation,
                "inline audio must not be empty",
            ));
        }
        if mime.trim().is_empty() {
            return Err(RathError::new(
                ErrorKind::Validation,
                "inline audio requires a MIME type",
            ));
        }
        Ok((mime, bytes))
    }

    /// Checks inline audio and obtains the decoded byte count without allocating decoded audio.
    pub(crate) fn inline_len(&self) -> Result<(&str, u64), RathError> {
        let (mime, count) = match self {
            Self::Bytes { mime_type, data } => (mime_type.as_str(), data.len() as u64),
            Self::Base64 { mime_type, data } => {
                let mut decoder = DecoderReader::new(data.as_bytes(), &STANDARD);
                let count = std::io::copy(&mut decoder, &mut std::io::sink()).map_err(|e| {
                    RathError::new(ErrorKind::Validation, "invalid audio base64")
                        .with_source(RathError::from_native_error(ErrorKind::Deserialize, &e))
                })?;
                (mime_type.as_str(), count)
            }
            Self::Url { .. } => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "this route requires inline audio bytes",
                ));
            }
        };
        if count == 0 {
            return Err(RathError::new(
                ErrorKind::Validation,
                "inline audio must not be empty",
            ));
        }
        if mime.trim().is_empty() {
            return Err(RathError::new(
                ErrorKind::Validation,
                "inline audio requires a MIME type",
            ));
        }
        Ok((mime, count))
    }

    /// Borrows base64 or encodes raw bytes only when needed by the transport.
    pub(crate) fn inline_base64(
        &self,
        validation_only: bool,
    ) -> Result<(&str, Cow<'_, str>), RathError> {
        let (mime, _) = self.inline_len()?;
        if validation_only {
            return Ok((mime, Cow::Borrowed("")));
        }
        match self {
            Self::Bytes { data, .. } => Ok((mime, Cow::Owned(STANDARD.encode(data)))),
            Self::Base64 { data, .. } => Ok((mime, Cow::Borrowed(data))),
            Self::Url { .. } => Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "this route requires inline audio bytes",
            )),
        }
    }
}

/// Legacy inline recording fields shared by saved transcription requests and voice samples.
pub(crate) mod source_wire {
    use super::*;
    use serde::{Deserializer, Serializer, ser::SerializeMap};

    pub fn serialize<S: Serializer>(audio: &AudioData, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match audio {
            AudioData::Bytes { mime_type, data } => {
                map.serialize_entry("mime_type", mime_type)?;
                map.serialize_entry("data", data)?;
            }
            _ => map.serialize_entry("audio", audio)?,
        }
        map.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<AudioData, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            audio: Option<AudioData>,
            mime_type: Option<String>,
            data: Option<Vec<u8>>,
        }
        match Wire::deserialize(deserializer)? {
            Wire {
                audio: Some(audio),
                mime_type: None,
                data: None,
            } => Ok(audio),
            Wire {
                audio: None,
                mime_type: Some(mime_type),
                data: Some(data),
            } => Ok(AudioData::Bytes { mime_type, data }),
            _ => Err(serde::de::Error::custom(
                "expected one audio source or the legacy mime_type and data",
            )),
        }
    }
}

/// Primary input for sound or music generation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AudioInput {
    /// Generate from the request's prompt.
    #[default]
    TextToAudio,
    /// Generate audio conditioned on an image.
    ImageToAudio {
        /// Visual source.
        image: crate::images::ImageData,
    },
    /// Generate audio conditioned on a video.
    VideoToAudio {
        /// Visual source and temporal guidance.
        video: crate::video::VideoData,
    },
    /// Transform a supplied recording, independently of supplemental references.
    AudioToAudio {
        /// Source recording.
        audio: AudioData,
    },
}

impl AudioInput {
    pub(crate) fn is_text(&self) -> bool {
        matches!(self, Self::TextToAudio)
    }

    /// Reject unsupported source or guidance on a prompt-only route.
    pub(crate) fn validate_prompt_only(
        &self,
        references: &[AudioData],
    ) -> Result<(), crate::RathError> {
        if !self.is_text() || !references.is_empty() {
            return Err(crate::RathError::new(
                crate::ErrorKind::UnsupportedCapability,
                "this audio route does not support source audio or references",
            ));
        }
        Ok(())
    }
}

/// One or more generated audio results and optional private provider evidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AudioResponse {
    #[serde(flatten, with = "output_wire")]
    audios: Vec<AudioData>,
    /// Native response, potentially private.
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
impl AudioResponse {
    /// Constructs an audio response without provider metadata.
    pub fn new(audio: AudioData) -> Self {
        Self {
            audios: vec![audio],
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Constructs a nonempty set of generated recordings in provider order.
    pub fn from_audios(audios: Vec<AudioData>) -> Result<Self, RathError> {
        if audios.is_empty() {
            return Err(RathError::new(
                ErrorKind::InvalidResponse,
                "audio result is empty",
            ));
        }
        Ok(Self {
            audios,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        })
    }
    /// Returns all generated recordings in provider order.
    pub fn audios(&self) -> &[AudioData] {
        &self.audios
    }
    /// Returns the only recording, or fails if the result has multiple outputs.
    pub fn single_audio(&self) -> Result<&AudioData, RathError> {
        match self.audios.as_slice() {
            [audio] => Ok(audio),
            _ => Err(RathError::new(
                ErrorKind::Validation,
                "expected exactly one audio result",
            )),
        }
    }
    /// Checks a provider-reported output count.
    pub(crate) fn check_count(&self, count: Option<u32>) -> Result<(), RathError> {
        if count.is_some_and(|count| self.audios.len() != count as usize) {
            return Err(RathError::new(
                ErrorKind::InvalidResponse,
                "audio output count differs from the requested count",
            ));
        }
        Ok(())
    }
    /// Adds private native result metadata.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}

mod output_wire {
    use super::*;
    use serde::{Deserializer, Serializer, ser::SerializeMap};
    pub fn serialize<S: Serializer>(
        audios: &[AudioData],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(1))?;
        match audios {
            [audio] => map.serialize_entry("audio", audio)?,
            _ => map.serialize_entry("audios", audios)?,
        }
        map.end()
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<AudioData>, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            audio: Option<AudioData>,
            audios: Option<Vec<AudioData>>,
        }
        match Wire::deserialize(deserializer)? {
            Wire {
                audio: Some(audio),
                audios: None,
            } => Ok(vec![audio]),
            Wire {
                audio: None,
                audios: Some(audios),
            } if !audios.is_empty() => Ok(audios),
            _ => Err(serde::de::Error::custom(
                "expected exactly one nonempty audio or audios field",
            )),
        }
    }
}

/// Encoded output requested from a compatible audio model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum AudioFormat {
    /// MPEG Layer III audio.
    Mp3,
    /// Audio in a WAV container.
    Wav,
    /// Lossless FLAC audio.
    Flac,
}

impl AudioFormat {
    /// Returns the lowercase audio format name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Wav => "wav",
            Self::Flac => "flac",
        }
    }
}

/// Wraps nonempty little-endian mono PCM16 samples in a checked WAV container.
pub(crate) fn pcm16_wav(data: Vec<u8>, sample_rate: u32) -> Result<Vec<u8>, RathError> {
    let length = u32::try_from(data.len())
        .ok()
        .filter(|n| *n > 0 && n % 2 == 0 && *n <= u32::MAX - 36)
        .ok_or_else(|| {
            RathError::new(ErrorKind::Validation, "invalid PCM16 length for RIFF/WAVE")
        })?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .filter(|n| *n > 0)
        .ok_or_else(|| RathError::new(ErrorKind::Validation, "invalid WAV sample rate"))?;
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(length + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&length.to_le_bytes());
    wav.extend_from_slice(&data);
    Ok(wav)
}
