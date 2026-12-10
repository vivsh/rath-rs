mod anthropic;
mod elevenlabs;
pub(super) mod fal;
mod gemini;
pub(crate) use gemini::verify_gemini_video_webhook;
mod ollama;
mod openai;
mod openrouter;
pub(crate) use openrouter::verify_openrouter_video_webhook;
mod speech;
mod streaming;
mod transcription;

mod factory;
pub(crate) use factory::*;

#[cfg(test)]
mod tests;

mod local_embeddings;
pub(crate) use local_embeddings::create as local_embeddings;
