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
            audio,
            provider: None,
            provider_model: None,
            usage: None,
            provider_request_id: None,
            provider_cost: None,
            raw_metadata: None,
        }
    }
    /// Adds private native result metadata.
    pub fn with_raw_metadata(mut self, value: Value) -> Self {
        self.raw_metadata = Some(value);
        self
    }
}
