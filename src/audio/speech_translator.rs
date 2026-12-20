//! Flat JSON mappings for speech synthesis and voice conversion.
use super::speech::{SpeechInput, SpeechRequest};
use super::voice::VoiceData;
use crate::core::media;
use crate::{
    ErrorKind, RathError,
    registry::{
        FieldPath, InputFields, Translator,
        mapping::{LanguageField, put, unsupported},
    },
};
use serde_json::json;

/// Immutable field names for a single speech operation. Configure only supported controls.
#[derive(Debug, Clone)]
pub struct SpeechTranslator {
    input: FieldPath,
    conversion: bool,
    voice: Option<FieldPath>,
    voice_reference: Option<FieldPath>,
    reference_text: Option<FieldPath>,
    speed: Option<FieldPath>,
    language: Option<LanguageField>,
    format: Option<FieldPath>,
    instructions: Option<FieldPath>,
}

impl SpeechTranslator {
    /// Maps the exact spoken text to a provider field.
    pub fn synthesize(text: impl Into<FieldPath>) -> Self {
        Self {
            input: text.into(),
            conversion: false,
            voice: None,
            voice_reference: None,
            reference_text: None,
            speed: None,
            language: None,
            format: None,
            instructions: None,
        }
    }
    /// Maps the source recording as an HTTP(S) URL or MIME-labelled data URI.
    pub fn convert(audio: impl Into<FieldPath>) -> Self {
        Self {
            conversion: true,
            ..Self::synthesize(audio)
        }
    }
    /// Enables a target-scoped voice ID field.
    pub fn with_voice(mut self, name: impl Into<FieldPath>) -> Self {
        self.voice = Some(name.into());
        self
    }
    /// Enables one scoped target voice reference recording.
    pub fn with_voice_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.voice_reference = Some(name.into());
        self
    }
    /// Requires and maps the reference recording's exact transcript.
    pub fn with_reference_text(mut self, name: impl Into<FieldPath>) -> Self {
        self.reference_text = Some(name.into());
        self
    }
    /// Maps source language codes explicitly into the provider's vocabulary.
    pub fn with_language_map(
        mut self,
        name: impl Into<FieldPath>,
        values: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        self.language = Some(LanguageField::mapped(name.into(), values));
        self
    }
    /// Enables a numeric speaking-rate multiplier.
    pub fn with_speed(mut self, name: impl Into<FieldPath>) -> Self {
        self.speed = Some(name.into());
        self
    }
    /// Enables an unchanged language tag.
    pub fn with_language(mut self, name: impl Into<FieldPath>) -> Self {
        self.language = Some(LanguageField::new(name.into()));
        self
    }
    /// Enables lowercase portable encodings or an explicit legacy format name.
    pub fn with_format(mut self, name: impl Into<FieldPath>) -> Self {
        self.format = Some(name.into());
        self
    }
    /// Enables per-utterance instructions.
    pub fn with_instructions(mut self, name: impl Into<FieldPath>) -> Self {
        self.instructions = Some(name.into());
        self
    }
}

impl Translator<SpeechRequest> for SpeechTranslator {
    fn translate(
        &self,
        _: &str,
        request: &SpeechRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        let input = match request.input() {
            SpeechInput::TextToSpeech { text } if !self.conversion && !text.trim().is_empty() => {
                text.clone()
            }
            SpeechInput::TextToSpeech { text } if !self.conversion && text.trim().is_empty() => {
                return Err(RathError::new(
                    ErrorKind::Validation,
                    "speech text must not be blank",
                ));
            }
            SpeechInput::SpeechToSpeech { audio } if self.conversion => {
                media::audio(audio, fields.validation_only())?
            }
            _ => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "unsupported speech input role",
                ));
            }
        };
        fields.insert_path(&self.input, json!(input))?;
        if let Some(voice) = request.voice() {
            voice.validate(&voice.scope)?;
            match &voice.data {
                VoiceData::Id(id) => put(fields, self.voice.as_ref(), "voice", json!(id))?,
                VoiceData::ReferenceAudio { samples } => {
                    let [sample] = samples.as_slice() else {
                        return Err(unsupported(
                            "speech translator accepts exactly one voice reference",
                        ));
                    };
                    let uri = media::audio(sample.audio(), fields.validation_only())?;
                    put(
                        fields,
                        self.voice_reference.as_ref(),
                        "voice reference",
                        json!(uri),
                    )?;
                    if let Some(path) = &self.reference_text {
                        let text = sample
                            .transcript
                            .as_ref()
                            .ok_or_else(|| unsupported("voice reference transcript is required"))?;
                        fields.insert_path(path, json!(text))?;
                    }
                }
                _ => {
                    return Err(unsupported(
                        "speech translator does not support this voice representation",
                    ));
                }
            }
        }
        if let Some(speed) = request.settings().speed() {
            put(fields, self.speed.as_ref(), "speed", json!(speed))?;
        }
        if let Some(language) = request.language() {
            self.language
                .as_ref()
                .ok_or_else(|| unsupported("translator does not support language"))?
                .write(fields, language)?;
        }
        if let Some(format) = request.format() {
            put(fields, self.format.as_ref(), "format", json!(format))?;
        }
        if let Some(instructions) = request.instructions() {
            put(
                fields,
                self.instructions.as_ref(),
                "instructions",
                json!(instructions),
            )?;
        }
        Ok(())
    }
}
