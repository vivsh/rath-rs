//! Provider-agnostic AI APIs for Rust.
//!
//! Rath exposes capability-focused modules for LLM calls, embeddings, images,
//! video, and audio. Provider-specific adapters are selected through model URLs and
//! kept behind stable capability traits.

//! Compile-time examples of the intended pre-SemVer extension boundary.
//!
//! Extensible requests must use constructors rather than external literals:
//! ```compile_fail
//! let request = rath::embeddings::EmbedRequest {
//!     input: vec!["hello".into()], ..Default::default()
//! };
//! ```
//! Extensible identities require a fallback match arm:
//! ```compile_fail
//! fn classify(provider: rath::Provider) {
//!     match provider {
//!         rath::Provider::Gemini | rath::Provider::Ollama | rath::Provider::OpenAi |
//!         rath::Provider::OpenRouter | rath::Provider::Fal | rath::Provider::Anthropic |
//!         rath::Provider::WaveSpeed | rath::Provider::Krea | rath::Provider::Replicate |
//!         rath::Provider::ElevenLabs | rath::Provider::FastEmbed | rath::Provider::Onnx | rath::Provider::External(_) => ()
//!     }
//! }
//! ```
//! Closed token provenance remains exhaustively matchable:
//! ```
//! fn estimated(source: rath::llm::TokenCountSource) -> bool {
//!     match source {
//!         rath::llm::TokenCountSource::Estimated => true,
//!         rath::llm::TokenCountSource::ProviderReported => false,
//!     }
//! }
//! let count = rath::llm::TokenCount { input_tokens: 1, source: rath::llm::TokenCountSource::Estimated };
//! assert!(estimated(count.source));
//! ```

/// Speech synthesis, transcription and caller-owned voices.
pub mod audio;
pub mod catalog;
/// Shared errors, locators, provider identity and token usage.
pub mod core;
/// Explicit provisioning for checksum-pinned Rath packages.
#[cfg(feature = "downloads")]
pub mod downloads;
pub mod embeddings;
/// fal-specific APIs for handling provider callbacks.
pub mod fal {
    pub use crate::providers::fal::verify_webhook;
}
/// WaveSpeed-specific media utilities.
pub mod wavespeed {
    pub use crate::providers::queued_media::upload::upload;
}
pub mod images;
pub mod llm;
pub mod local_models;
/// Single-step native still-image processing and FFmpeg-backed audio and video processing.
#[cfg(feature = "local-media")]
pub mod processing;
mod providers;
pub mod registry;
#[cfg(any(feature = "downloads", feature = "local-media"))]
mod staging;
/// Scripted backends for application orchestration tests.
#[cfg(feature = "testing")]
pub mod testing;
pub mod video;
/// Local face and object detection, pose estimation, and object tracking.
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
pub mod vision;

pub use core::{
    ErrorBody, ErrorKind, GenerationMetadata, ModelUrl, Provider, ProviderCost, RathError,
    TokenUsage,
};

pub mod jobs;
pub use jobs::{JobOperation, JobReceipt, JobStatus, Submission};

#[cfg(test)]
use crate as rath;
#[cfg(test)]
#[path = "tests/media_jobs.rs"]
mod media_jobs;

mod provider_call;
pub use provider_call::ProviderCall;
