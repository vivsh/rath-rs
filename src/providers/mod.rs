mod anthropic;
mod elevenlabs;
pub(super) mod fal;
mod gemini;
pub(crate) use gemini::verify_gemini_video_webhook;
mod ollama;
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
pub(crate) mod onnx;
mod openai;
mod openrouter;
pub(crate) mod queued_media;
pub(crate) use openrouter::verify_openrouter_video_webhook;
#[cfg(feature = "local-speech")]
mod local_speech;
mod speech;
mod streaming;
pub(crate) mod webhook_keys;

mod factory;
pub(crate) use factory::*;

#[cfg(test)]
mod tests;

mod local_embeddings;
pub(crate) use local_embeddings::create as local_embeddings;
