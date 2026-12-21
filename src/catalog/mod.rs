//! Caller-owned, versioned model catalogues. Registration never contacts a provider.
pub(crate) mod audio;
#[cfg(feature = "builtin-catalog")]
mod builtin;
pub use audio::{
    AudioDurationMapping, NativeAudioResult, NativeInstrumental, NativeMusicDuration,
    NativeMusicMapping, NativeSoundMapping,
};
mod image;
mod presets;
pub use image::NativeImageMapping;
mod schema;
mod speech;
mod video;
mod voice;
pub use presets::{LipSyncSelectors, ProtocolBinding, ProtocolParameters, ProtocolPreset};
pub use speech::{
    FalSpeechMapping, NativeSpeechMapping, SpeechControls, SpeechDirection, SpeechEmbeddingMapping,
    SpeechFormats, SpeechReferenceMapping, SpeechSpeed, TranscriptionLanguage,
};
pub use video::{
    ClosingFrame, FrameCountMapping, FrameInterpolation, MotionTransferFields, NativeVideoMapping,
    VideoAudio, VideoDurationRule, VideoFrameFields, VideoOutputMapping, VideoReferenceFields,
    VideoRoles,
};
pub use voice::{
    ClonePreview, VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping, VoiceDesignResult,
    VoiceNameMapping, VoiceSampleEncoding,
};

pub use schema::{
    Capability, CatalogRule, ModelCatalog, ModelEntry, ModelGuard, TranslatorDefinition,
};

mod selection;
pub(crate) use selection::canonical_model;
#[cfg(test)]
#[path = "tests/fixtures.rs"]
mod fixtures;
#[cfg(test)]
pub(crate) use fixtures::{fixture_contract, fixture_llm_policy, fixture_url};
