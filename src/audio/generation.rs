//! Caller-owned audio job receipts and result snapshots.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Encoded audio or a location usable as input or caller-owned output.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AudioData {
    /// HTTP(S) URL; downloads must not use provider credentials.
    Url {
        /// Media location, possibly temporary or private.
        url: String,
    },
    /// Complete standard-base64 encoded audio.
    Base64 {
        /// Parameter-free audio MIME type.
        mime_type: String,
        /// Standard base64 without a data URI.
        data: String,
    },
}
/// One usable generated audio result and optional private provider evidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AudioResponse {
    /// Generated audio.
    pub audio: AudioData,
    /// Native response, potentially private.
    pub raw_metadata: Option<Value>,
}
impl AudioResponse {
    /// Constructs an audio response without provider metadata.
    pub fn new(audio: AudioData) -> Self {
        Self {
            audio,
            raw_metadata: None,
        }
    }
    /// Adds private native result metadata.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}
