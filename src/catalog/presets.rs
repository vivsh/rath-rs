//! Reusable protocol profiles for historical wire contracts. No provider model locators.
use super::Capability;
use crate::Provider;

/// Remote model selectors used by a provider's lip-sync operation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LipSyncSelectors {
    /// Provider value for the standard algorithm.
    pub standard: String,
    /// Provider value for the pro algorithm.
    pub pro: String,
}

/// Model-specific parameters for a reusable protocol profile.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProtocolParameters {
    /// Native sound configuration.
    pub sound: Option<super::NativeSoundMapping>,
    /// Native music configuration.
    pub music: Option<super::NativeMusicMapping>,
    /// Speech transport configuration.
    pub speech: Option<super::NativeSpeechMapping>,
    /// Native transcription language mapping.
    pub transcription: Option<super::TranscriptionLanguage>,
    /// Video roles, output controls and native geometry.
    pub video: Option<super::NativeVideoMapping>,
    /// Geometry and limits for a native image transport.
    pub image: Option<super::NativeImageMapping>,
    /// Values for the optional standard and pro lip-sync selectors.
    pub lip_sync: Option<LipSyncSelectors>,
    /// Native voice design translation.
    pub voice_design: Option<super::VoiceDesignMapping>,
    /// Native voice cloning translation.
    pub voice_clone: Option<super::VoiceCloneMapping>,
}

/// Immutable selection of a native wire profile and its catalogue parameters.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolBinding {
    /// Provider protocol profile.
    pub preset: ProtocolPreset,
    /// Model-specific configuration.
    #[serde(default)]
    pub parameters: ProtocolParameters,
}

impl ProtocolBinding {
    /// Selects a profile without optional model-specific parameters.
    pub fn new(preset: ProtocolPreset) -> Self {
        Self {
            preset,
            parameters: ProtocolParameters::default(),
        }
    }
    pub(crate) fn voice_design(&self) -> Result<&super::VoiceDesignMapping, crate::RathError> {
        self.parameters.voice_design.as_ref().ok_or_else(|| {
            crate::RathError::new(crate::ErrorKind::Validation, "missing voice design mapping")
        })
    }
    pub(crate) fn voice_clone(&self) -> Result<&super::VoiceCloneMapping, crate::RathError> {
        self.parameters.voice_clone.as_ref().ok_or_else(|| {
            crate::RathError::new(crate::ErrorKind::Validation, "missing voice clone mapping")
        })
    }
    pub(super) fn validate(&self) -> Result<(), crate::RathError> {
        let missing = |field| {
            crate::RathError::new(
                crate::ErrorKind::Validation,
                format!(
                    "protocol profile {} requires catalogue {field}",
                    self.preset.key()
                ),
            )
        };
        let capability = self.preset.capability();
        let parameters = &self.parameters;
        for (field, present, owner) in [
            (
                "video mapping",
                parameters.video.is_some(),
                Capability::Video,
            ),
            (
                "image mapping",
                parameters.image.is_some(),
                Capability::Image,
            ),
            (
                "speech mapping",
                parameters.speech.is_some(),
                Capability::Speech,
            ),
            (
                "transcription mapping",
                parameters.transcription.is_some(),
                Capability::Transcription,
            ),
            (
                "sound mapping",
                parameters.sound.is_some(),
                Capability::Sound,
            ),
            (
                "music mapping",
                parameters.music.is_some(),
                Capability::Music,
            ),
            (
                "voice design mapping",
                parameters.voice_design.is_some(),
                Capability::VoiceDesign,
            ),
            (
                "voice cloning mapping",
                parameters.voice_clone.is_some(),
                Capability::VoiceClone,
            ),
        ] {
            if owner == capability && !present {
                return Err(missing(field));
            }
            if owner != capability && present {
                return Err(self.invalid(&format!("unexpected {field}")));
            }
        }
        if let Some(video) = &parameters.video {
            video.validate_for(self.preset)?;
        }
        if let Some(image) = &parameters.image {
            image.validate_for(self.preset)?;
        }
        let lip_sync = parameters
            .video
            .as_ref()
            .is_some_and(|video| video.roles.lip_sync);
        if lip_sync
            && parameters.lip_sync.as_ref().is_none_or(|selectors| {
                selectors.standard.trim().is_empty() || selectors.pro.trim().is_empty()
            })
        {
            return Err(missing("lip-sync selectors"));
        }
        if !lip_sync && parameters.lip_sync.is_some() {
            return Err(self.invalid("unexpected lip-sync selectors"));
        }
        if self.preset.capability() == Capability::VoiceDesign {
            self.parameters
                .voice_design
                .as_ref()
                .ok_or_else(|| missing("voice design mapping"))?
                .validate_definition()?;
        }
        if self.preset.capability() == Capability::VoiceClone {
            self.parameters
                .voice_clone
                .as_ref()
                .ok_or_else(|| missing("voice cloning mapping"))?
                .validate_definition()?;
        }
        self.validate_speech()
    }

    fn validate_speech(&self) -> Result<(), crate::RathError> {
        use ProtocolPreset::*;
        let missing = |field| self.invalid(&format!("requires catalogue {field}"));
        if self.preset == FalSpeech
            && self
                .parameters
                .speech
                .as_ref()
                .and_then(|b| b.fal.as_ref())
                .is_none()
        {
            return Err(missing("Fal speech mapping"));
        }
        if let Some(speech) = &self.parameters.speech {
            if self.preset != FalSpeech && speech.fal.is_some()
                || self.preset != GeminiSpeech && speech.gemini_structured_style
                || self.preset != ElevenLabsSpeech
                    && (speech.conversion
                        || !speech.query_formats.is_empty()
                        || speech.default_format.is_some())
            {
                return Err(self.invalid("speech mapping contains controls from another protocol"));
            }
            if speech
                .voice_scope
                .as_ref()
                .is_some_and(|scope| scope.trim().is_empty())
            {
                return Err(missing("nonblank voice scope"));
            }
            if self.preset == GeminiSpeech
                && speech
                    .output_formats
                    .iter()
                    .any(|format| *format != crate::audio::tts::TtsFormat::Wav)
            {
                return Err(crate::RathError::new(
                    crate::ErrorKind::Validation,
                    "Gemini speech transport delivers WAV or PCM",
                ));
            }
            if self.preset == ElevenLabsSpeech
                && (speech
                    .default_format
                    .as_ref()
                    .is_none_or(|label| !speech.legacy_formats.contains(label))
                    || speech
                        .query_formats
                        .iter()
                        .any(|(_, label)| !speech.legacy_formats.contains(label))
                    || speech.legacy_formats.iter().any(|label| {
                        label.is_empty()
                            || !label
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    }))
            {
                return Err(crate::RathError::new(
                    crate::ErrorKind::Validation,
                    "invalid ElevenLabs speech query format mapping",
                ));
            }
        }

        Ok(())
    }

    fn invalid(&self, detail: &str) -> crate::RathError {
        invalid_profile(self.preset, detail)
    }
}

pub(super) fn invalid_profile(preset: ProtocolPreset, detail: &str) -> crate::RathError {
    crate::RathError::new(
        crate::ErrorKind::Validation,
        format!("protocol profile {}: {detail}", preset.key()),
    )
}

macro_rules! profiles {
    ($($variant:ident => ($provider:ident, $capability:ident, $key:literal)),+ $(,)?) => {
        /// Named protocol profiles reusable with a declared compatible model.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
        #[serde(rename_all = "snake_case")]
        #[non_exhaustive]
        pub enum ProtocolPreset { $(#[doc = concat!("Reusable ", $key, " wire profile.")] $variant),+ }
        impl ProtocolPreset {
            /// The capability whose request and result contract this profile describes.
            pub fn capability(self) -> Capability { match self { $(Self::$variant => Capability::$capability),+ } }
            /// The provider protocol implemented by this profile.
            pub fn provider(self) -> Provider { match self { $(Self::$variant => Provider::$provider),+ } }
            /// A model-independent key for dispatch within the provider protocol.
            pub(crate) const fn key(self) -> &'static str { match self { $(Self::$variant => $key),+ } }
        }
    };
}
profiles! {
    FalTranscription => (Fal,Transcription,"fal/transcription"),
    OpenAiTranscription => (OpenAi,Transcription,"openai/transcription"),
    OpenAiSpeech => (OpenAi,Speech,"openai/speech"),
    OpenRouterSpeech => (OpenRouter,Speech,"openrouter/speech"),
    GeminiSpeech => (Gemini,Speech,"gemini/speech"),
    ElevenLabsSpeech => (ElevenLabs,Speech,"elevenlabs/speech"),
    FalSpeech => (Fal,Speech,"fal/speech"),
    FalVideo => (Fal,Video,"fal/video"),
    OpenRouterVideo => (OpenRouter,Video,"openrouter/video"),
    GeminiVideo => (Gemini,Video,"gemini/video"),
    GeminiImage => (Gemini, Image, "gemini/image"),
    FalImage => (Fal, Image, "fal/image"),
    FalVoiceDesign => (Fal, VoiceDesign, "fal-voice/design"),
    FalVoiceClone => (Fal, VoiceClone, "fal-voice/clone"),
    WaveSpeedImage => (WaveSpeed, Image, "wavespeed/image-exact"),
    WaveSpeedVideo => (WaveSpeed, Video, "wavespeed/frame-video"),
    WaveSpeedVoiceClone => (WaveSpeed, VoiceClone, "wavespeed/preview-clone"),
    OpenRouterImage => (OpenRouter, Image, "openrouter/image"),
    OpenRouterSound => (OpenRouter,Sound,"openrouter/sound"),
    FalSound => (Fal,Sound,"fal/sound"),
    FalMusic => (Fal,Music,"fal/music"),
    ElevenLabsVoiceDesign => (ElevenLabs, VoiceDesign, "elevenlabs/design"),
    ElevenLabsVoiceClone => (ElevenLabs, VoiceClone, "elevenlabs/clone"),
    KreaImage => (Krea, Image, "krea/image"),
    KreaVideo => (Krea, Video, "krea/video"),
    ReplicateImage => (Replicate, Image, "replicate/image"),
    ReplicateVideo => (Replicate, Video, "replicate/video"),
}
