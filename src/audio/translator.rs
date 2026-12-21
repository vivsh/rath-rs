//! Flat JSON mappings for sound, music and transcription.
use super::{
    generation::{AudioData, AudioInput},
    music::{MusicDuration, MusicRequest},
    sound::SoundRequest,
    stt::SttRequest,
};
use crate::{
    ErrorKind, RathError,
    registry::{
        DurationEncoding, DurationField, FieldPath, InputFields, PromptField, Translator,
        mapping::{LanguageField, ReferenceField, put},
    },
};
use serde_json::{Value, json};

fn unsupported(role: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, role)
}
fn invalid(role: &str) -> RathError {
    RathError::new(ErrorKind::Validation, role)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Audio(FieldPath),
    Image(FieldPath),
    Video(FieldPath),
}

/// The primary and supplemental URI fields shared by flat sound and music mappings.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct AudioFields {
    prompt: PromptField,
    source: Option<Source>,
    references: Option<ReferenceField>,
}
impl AudioFields {
    fn generate(prompt: impl Into<PromptField>) -> Self {
        Self {
            prompt: prompt.into(),
            source: None,
            references: None,
        }
    }

    fn write(
        &self,
        fields: &mut InputFields,
        prompt: &str,
        input: &AudioInput,
        references: &[AudioData],
    ) -> Result<(), RathError> {
        self.prompt.write(fields, prompt)?;
        let validate = fields.validation_only();
        match (input, &self.source) {
            (AudioInput::TextToAudio, None) => {}
            (AudioInput::AudioToAudio { audio }, Some(Source::Audio(path))) => {
                fields.insert_path(path, json!(crate::core::media::audio(audio, validate)?))?;
            }
            (AudioInput::ImageToAudio { image }, Some(Source::Image(path))) => {
                image.validate_reference()?;
                fields.insert_path(
                    path,
                    json!(if validate {
                        String::new()
                    } else {
                        image.reference_uri()
                    }),
                )?;
            }
            (AudioInput::VideoToAudio { video }, Some(Source::Video(path))) => {
                fields.insert_path(path, json!(crate::core::media::video(video, validate)?))?;
            }
            _ => {
                return Err(unsupported(
                    "audio translator cannot represent the primary input",
                ));
            }
        }
        if !references.is_empty() {
            let binding = self
                .references
                .as_ref()
                .ok_or_else(|| unsupported("audio references are unsupported"))?;
            if matches!(binding, ReferenceField::Single(_)) && references.len() != 1 {
                return Err(unsupported("this mapping accepts only one audio reference"));
            }
            let uris = references
                .iter()
                .map(|audio| crate::core::media::audio(audio, validate))
                .collect::<Result<Vec<_>, _>>()?;
            binding.write(fields, uris)?;
        }
        Ok(())
    }
}

/// Flat model input mapping for sound generation or transformation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SoundTranslator {
    #[serde(default)]
    result: crate::registry::FileResult,
    input: AudioFields,
    duration: Option<DurationField>,
    looped: Option<FieldPath>,
    format: Option<FieldPath>,
}
impl SoundTranslator {
    /// Declares an explicit output shape for the compatible provider result.
    pub fn with_result(mut self, result: crate::registry::FileResult) -> Self {
        self.result = result;
        self
    }
    /// Maps prompt-driven sound generation.
    pub fn generate(prompt: impl Into<PromptField>) -> Self {
        Self {
            result: crate::registry::FileResult::ProviderDefault,
            input: AudioFields::generate(prompt),
            duration: None,
            looped: None,
            format: None,
        }
    }
    /// Maps a sound edit requiring a source recording.
    pub fn edit(prompt: impl Into<PromptField>, audio: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Audio(audio.into()));
        mapper
    }
    /// Selects an image-conditioned audio source.
    pub fn from_image(prompt: impl Into<PromptField>, image: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Image(image.into()));
        mapper
    }
    /// Selects a video-conditioned audio source.
    pub fn from_video(prompt: impl Into<PromptField>, video: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Video(video.into()));
        mapper
    }
    /// Declares whether a provider consumes a prompt.
    pub fn with_prompt(mut self, prompt: PromptField) -> Self {
        self.input.prompt = prompt;
        self
    }
    /// Enables a numeric target duration in seconds.
    pub fn with_duration(mut self, name: impl Into<DurationField>) -> Self {
        self.duration = Some(name.into());
        self
    }
    /// Enables the seamless-loop boolean.
    pub fn with_looped(mut self, name: impl Into<FieldPath>) -> Self {
        self.looped = Some(name.into());
        self
    }
    /// Binds the requested output format.
    pub fn with_format(mut self, name: impl Into<FieldPath>) -> Self {
        self.format = Some(name.into());
        self
    }
    /// Enables a single optional audio guidance URI. Multiple references fail validation.
    pub fn with_audio_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.input.references = Some(ReferenceField::Single(name.into()));
        self
    }
    /// Enables an ordered array of audio references.
    pub fn with_audio_references(mut self, name: impl Into<FieldPath>) -> Self {
        self.input.references = Some(ReferenceField::Ordered(name.into()));
        self
    }
}
impl Translator<SoundRequest> for SoundTranslator {
    fn file_result(&self) -> Option<&crate::registry::FileResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        request: &SoundRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        self.input.write(
            fields,
            &request.prompt,
            request.input(),
            request.references(),
        )?;
        if let Some(seconds) = request
            .settings()
            .duration_seconds()
            .or(request.duration_seconds)
        {
            self.duration
                .as_ref()
                .ok_or_else(|| unsupported("translator does not support sound duration"))?
                .write(fields, seconds, false)?;
        }
        if let Some(format) = request.settings().format() {
            put(fields, self.format.as_ref(), "audio format", json!(format))?;
        }
        if let Some(looped) = request.settings().looped().or(request.looped) {
            put(fields, self.looped.as_ref(), "looping", json!(looped))?;
        }
        Ok(())
    }
}

/// A field's units and duration semantics are fixed by the model contract.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum MusicTiming {
    Target(DurationField),
    Max(DurationField),
    PromptHint,
}

/// Flat model input mapping for music generation or transformation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct MusicTranslator {
    #[serde(default)]
    result: crate::registry::FileResult,
    input: AudioFields,
    timing: Option<MusicTiming>,
    instrumental: Option<FieldPath>,
    lyrics: Option<FieldPath>,
    format: Option<FieldPath>,
    count: Option<FieldPath>,
    #[serde(default)]
    max_count: Option<u32>,
    #[serde(default)]
    required_lyrics: bool,
    #[serde(default)]
    allowed_formats: Vec<String>,
}
impl MusicTranslator {
    /// Declares an explicit output shape for the compatible provider result.
    pub fn with_result(mut self, result: crate::registry::FileResult) -> Self {
        self.result = result;
        self
    }
    /// Restricts the number of requested tracks.
    pub fn with_max_count(mut self, count: u32) -> Self {
        self.max_count = Some(count);
        self
    }
    /// Requires lyrics in the typed request or declared native lyrics field.
    pub fn with_required_lyrics(mut self, required: bool) -> Self {
        self.required_lyrics = required;
        self
    }
    /// Restricts requested audio encodings.
    pub fn with_allowed_formats(
        mut self,
        formats: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.allowed_formats = formats.into_iter().map(Into::into).collect();
        self
    }
    /// Maps prompt-driven music generation.
    pub fn generate(prompt: impl Into<PromptField>) -> Self {
        Self {
            result: crate::registry::FileResult::ProviderDefault,
            input: AudioFields::generate(prompt),
            timing: None,
            instrumental: None,
            lyrics: None,
            format: None,
            count: None,
            max_count: None,
            required_lyrics: false,
            allowed_formats: vec![],
        }
    }
    /// Maps an edit requiring a source recording.
    pub fn edit(prompt: impl Into<PromptField>, audio: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Audio(audio.into()));
        mapper
    }
    /// Selects an image-conditioned audio source.
    pub fn from_image(prompt: impl Into<PromptField>, image: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Image(image.into()));
        mapper
    }
    /// Selects a video-conditioned audio source.
    pub fn from_video(prompt: impl Into<PromptField>, video: impl Into<FieldPath>) -> Self {
        let mut mapper = Self::generate(prompt);
        mapper.input.source = Some(Source::Video(video.into()));
        mapper
    }
    /// Declares whether a provider consumes a prompt.
    pub fn with_prompt(mut self, prompt: PromptField) -> Self {
        self.input.prompt = prompt;
        self
    }
    /// Enables a numeric target duration in seconds.
    pub fn with_duration(mut self, name: impl Into<DurationField>) -> Self {
        self.timing = Some(MusicTiming::Target(name.into()));
        self
    }
    /// Enables an integer target duration in milliseconds, rounded to the nearest millisecond.
    pub fn with_duration_milliseconds(mut self, name: impl Into<FieldPath>) -> Self {
        self.timing = Some(MusicTiming::Target(
            DurationField::new(name).with_encoding(DurationEncoding::Milliseconds),
        ));
        self
    }
    /// Enables a numeric upper bound in seconds.
    pub fn with_max_duration(mut self, name: impl Into<DurationField>) -> Self {
        self.timing = Some(MusicTiming::Max(name.into()));
        self
    }
    /// Allows a soft duration direction to be appended to the prompt.
    pub fn with_prompt_duration(mut self) -> Self {
        self.timing = Some(MusicTiming::PromptHint);
        self
    }
    /// Enables the instrumental-only boolean.
    pub fn with_instrumental(mut self, name: impl Into<FieldPath>) -> Self {
        self.instrumental = Some(name.into());
        self
    }
    /// Enables an exact lyrics field.
    pub fn with_lyrics(mut self, name: impl Into<FieldPath>) -> Self {
        self.lyrics = Some(name.into());
        self
    }
    /// Binds the requested number of output tracks.
    pub fn with_count(mut self, name: impl Into<FieldPath>) -> Self {
        self.count = Some(name.into());
        self
    }
    /// Binds the requested output format.
    pub fn with_format(mut self, name: impl Into<FieldPath>) -> Self {
        self.format = Some(name.into());
        self
    }
    /// Enables a single optional audio guidance URI. Multiple references fail validation.
    pub fn with_audio_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.input.references = Some(ReferenceField::Single(name.into()));
        self
    }
    /// Enables an ordered array of audio references.
    pub fn with_audio_references(mut self, name: impl Into<FieldPath>) -> Self {
        self.input.references = Some(ReferenceField::Ordered(name.into()));
        self
    }
}
impl MusicTranslator {
    /// Preserves timing semantics and checks numeric conversion before adding the field.
    fn timing(
        &self,
        request: &MusicRequest,
        fields: &mut InputFields,
    ) -> Result<Option<String>, RathError> {
        let duration = request.settings().duration().or_else(|| {
            request.duration_seconds.map(|seconds| match self.timing {
                Some(MusicTiming::Max(_)) => MusicDuration::MaxSeconds(seconds),
                Some(MusicTiming::PromptHint) => MusicDuration::PromptHintSeconds(seconds),
                _ => MusicDuration::TargetSeconds(seconds),
            })
        });
        let Some(duration) = duration else {
            return Ok(None);
        };
        let seconds = duration.seconds();
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(invalid("music duration must be positive and finite"));
        }
        match (&self.timing, duration) {
            (Some(MusicTiming::Target(field)), MusicDuration::TargetSeconds(_))
            | (Some(MusicTiming::Max(field)), MusicDuration::MaxSeconds(_)) => {
                field.write(fields, seconds, false)?
            }
            (Some(MusicTiming::PromptHint), MusicDuration::PromptHintSeconds(_)) => {
                if request.prompt.trim().is_empty() {
                    return Err(invalid(
                        "a duration prompt hint requires a nonblank music prompt",
                    ));
                }
                return Ok(Some(format!(
                    "{}
Aim for {seconds} seconds.",
                    request.prompt
                )));
            }
            _ => return Err(unsupported("requested music duration semantics")),
        }
        Ok(None)
    }
}
impl Translator<MusicRequest> for MusicTranslator {
    fn file_result(&self) -> Option<&crate::registry::FileResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        request: &MusicRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        if let Some(max) = self.max_count
            && (max == 0 || request.settings().count().is_some_and(|count| count > max))
        {
            return Err(invalid("music count is outside the declared range"));
        }
        if self.required_lyrics
            && request.lyrics().is_none()
            && !self
                .lyrics
                .as_ref()
                .and_then(|path| fields.native_path(path))
                .and_then(Value::as_str)
                .is_some_and(|lyrics| !lyrics.trim().is_empty())
        {
            return Err(invalid("music requires lyrics"));
        }
        if !self.allowed_formats.is_empty()
            && request.settings().format().is_some_and(|format| {
                !self
                    .allowed_formats
                    .iter()
                    .any(|allowed| allowed == format.as_str())
            })
        {
            return Err(unsupported("requested music encoding"));
        }
        let prompt = self.timing(request, fields)?;
        self.input.write(
            fields,
            prompt.as_deref().unwrap_or(&request.prompt),
            request.input(),
            request.references(),
        )?;
        if let Some(format) = request.settings().format() {
            put(fields, self.format.as_ref(), "audio format", json!(format))?;
        }
        if let Some(count) = request.settings().count() {
            put(
                fields,
                self.count.as_ref(),
                "music output count",
                json!(count),
            )?;
        }
        if let Some(instrumental) = request.settings().instrumental().or(request.instrumental) {
            put(
                fields,
                self.instrumental.as_ref(),
                "instrumental generation",
                json!(instrumental),
            )?;
        }
        if let Some(lyrics) = request.lyrics() {
            if self
                .instrumental
                .as_ref()
                .and_then(|key| fields.native_path(key))
                .and_then(Value::as_bool)
                == Some(true)
            {
                return Err(invalid(
                    "lyrics conflict with native instrumental-only generation",
                ));
            }
            put(fields, self.lyrics.as_ref(), "lyrics", json!(lyrics))?;
        }
        Ok(())
    }
}

/// Flat transcription mapping using MIME-labelled base64 input and optional language tag.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SttTranslator {
    audio: FieldPath,
    language: Option<LanguageField>,
    #[serde(default)]
    result: crate::registry::TextResult,
    #[serde(default)]
    https_only: bool,
}
impl SttTranslator {
    /// Maps the supplied encoded recording to a data URI field.
    pub fn transcribe(audio: impl Into<FieldPath>) -> Self {
        Self {
            audio: audio.into(),
            language: None,
            result: crate::registry::TextResult::ProviderDefault,
            https_only: false,
        }
    }
    /// Selects the result text field or the provider's standard projection.
    pub fn with_result(mut self, result: crate::registry::TextResult) -> Self {
        self.result = result;
        self
    }
    /// Requires HTTPS for hosted recording inputs.
    pub fn with_https_only(mut self, enabled: bool) -> Self {
        self.https_only = enabled;
        self
    }
    /// Enables a lowercase language tag with no language conversion.
    pub fn with_language(mut self, name: impl Into<FieldPath>) -> Self {
        self.language = Some(LanguageField::new(name.into()));
        self
    }
    /// Maps language codes to a provider's explicit vocabulary.
    pub fn with_language_map(
        mut self,
        name: impl Into<FieldPath>,
        values: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        self.language = Some(LanguageField::mapped(name.into(), values));
        self
    }
}
impl Translator<SttRequest> for SttTranslator {
    fn text_result(&self) -> Option<&crate::registry::TextResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        request: &SttRequest,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        if self.https_only
            && let AudioData::Url { url } = request.audio()
            && crate::core::media::url(url)?.scheme() != "https"
        {
            return Err(invalid("translator requires an HTTPS recording URL"));
        }
        let uri = crate::core::media::audio(request.audio(), fields.validation_only())?;
        fields.insert_path(&self.audio, Value::String(uri))?;
        if let Some(language) = request.settings().language() {
            self.language
                .as_ref()
                .ok_or_else(|| unsupported("translator does not support language"))?
                .write(fields, language)?;
        }
        Ok(())
    }
}
