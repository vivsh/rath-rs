mod dispatch;
mod speech_translator;
mod translator;

/// Speech synthesis and conversion. The legacy tts names alias these same types.
pub mod speech;
/// Speech transcription capability.
pub mod stt;
/// Speech synthesis capability.
pub mod tts;
/// Caller-owned voice identities and recordings.
pub mod voice;
/// Independent voice cloning.
pub mod voice_clone;
/// Independent voice design and explicit registration.
pub mod voice_design;

/// Durable audio generation results and receipts.
pub mod generation;
/// Sound-effects generation.
pub mod sound;

/// Music generation.
pub mod music;
