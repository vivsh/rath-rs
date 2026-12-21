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
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SpeechTranslator {
    #[serde(default)]
    result: crate::registry::FileResult,
    #[serde(default)]
    required_voice: bool,
    #[serde(default)]
    voice_scope: Option<String>,
    #[serde(default)]
    speed_range: Option<(f64, f64)>,
    #[serde(default)]
    allowed_formats: Vec<String>,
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
    /// Declares an explicit output shape for the compatible provider result.
    pub fn with_result(mut self, result: crate::registry::FileResult) -> Self {
        self.result = result;
        self
    }
    /// Requires an explicitly supplied typed or native voice ID.
    pub fn with_required_voice(mut self, required: bool) -> Self {
        self.required_voice = required;
        self
    }
    /// Declares an inclusive supported speaking-rate range.
    pub fn with_speed_range(mut self, min: f64, max: f64) -> Self {
        self.speed_range = Some((min, max));
        self
    }
    /// Restricts explicitly requested audio encodings to the declared wire names.
    pub fn with_allowed_formats(
        mut self,
        formats: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.allowed_formats = formats.into_iter().map(Into::into).collect();
        self
    }
    /// Maps the exact spoken text to a provider field.
    pub fn synthesize(text: impl Into<FieldPath>) -> Self {
        Self {
            result: crate::registry::FileResult::ProviderDefault,
            required_voice: false,
            voice_scope: None,
            speed_range: None,
            allowed_formats: vec![],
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
    /// Declares a shared voice identity namespace supported by this model.
    pub fn with_voice_scope(mut self, scope: impl Into<String>) -> Self {
        self.voice_scope = Some(scope.into());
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
    fn voice_scope(&self) -> Option<&str> {
        self.voice_scope.as_deref()
    }
    fn file_result(&self) -> Option<&crate::registry::FileResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        request: &SpeechRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        if self.required_voice
            && request.voice().is_none()
            && !self
                .voice
                .as_ref()
                .and_then(|path| fields.native_path(path))
                .and_then(serde_json::Value::as_str)
                .is_some_and(|voice| !voice.trim().is_empty())
        {
            return Err(RathError::new(
                ErrorKind::Validation,
                "speech requires a voice ID",
            ));
        }
        if let Some((min, max)) = self.speed_range
            && (!min.is_finite()
                || !max.is_finite()
                || min <= 0.0
                || min > max
                || request
                    .settings()
                    .speed()
                    .is_some_and(|speed| !(min..=max).contains(&speed)))
        {
            return Err(RathError::new(
                ErrorKind::Validation,
                "speech speed is outside the declared range",
            ));
        }
        if !self.allowed_formats.is_empty()
            && request
                .format()
                .is_some_and(|format| !self.allowed_formats.iter().any(|allowed| allowed == format))
        {
            return Err(unsupported("requested speech encoding"));
        }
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
