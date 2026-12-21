//! Declarative voice input and completion contracts for native provider transports.
use crate::audio::{
    generation::AudioData,
    voice::{invalid, validate_samples},
    voice_clone::VoiceCloneRequest,
    voice_design::VoiceDesignRequest,
};
use crate::registry::{FieldPath, FileResult};
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, ops::RangeInclusive};

/// How an audio sample reaches the native cloning endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSampleEncoding {
    /// A hosted URL or a MIME-labelled data URI.
    #[default]
    Uri,
    /// A hosted HTTPS URL; upload inline media first.
    Https,
    /// An inline recording carried as a multipart attachment.
    Multipart,
}

/// An optional named identifier required by a clone operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceNameMapping {
    /// Native field to receive the typed name or identifier.
    pub field: String,
    /// Whether the operation requires a name.
    pub required: bool,
    /// Whether an explicit native identifier can supply an omitted typed name.
    #[serde(default)]
    pub native_allowed: bool,
    /// Minimum character count.
    #[serde(default = "one")]
    pub min_length: usize,
    /// Require an ASCII letter followed by letters, digits or hyphens, including a digit.
    #[serde(default)]
    pub alphanumeric_id: bool,
}
fn one() -> usize {
    1
}
impl VoiceNameMapping {
    /// A required nonblank name carried by the named native field.
    pub fn required(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            required: true,
            native_allowed: false,
            min_length: 1,
            alphanumeric_id: false,
        }
    }
    pub(crate) fn accepts(&self, value: &str) -> bool {
        !value.trim().is_empty()
            && value.chars().count() >= self.min_length
            && (!self.alphanumeric_id
                || (value
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphabetic)
                    && value.bytes().any(|b| b.is_ascii_digit())
                    && value
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')))
    }
}

/// An optional preview of a newly cloned voice.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClonePreview {
    /// Text field for the preview request.
    pub text_field: String,
    /// Text sent when native settings omit it.
    pub default_text: String,
    /// Maximum characters for explicit text, if declared.
    pub max_length: Option<usize>,
    /// Optional provider-owned preview renderer value (the transport owns its model field).
    pub renderer: Option<String>,
}

/// The voice identity returned after a successful clone.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VoiceCloneResult {
    /// A returned string identifier.
    Id {
        /// Path to the identifier in the result.
        field: FieldPath,
    },
    /// A hosted embedding with an explicit representation.
    Embedding {
        /// URL field in the result.
        url: FieldPath,
        /// Stable embedding representation.
        format: String,
    },
    /// The supplied name is the identifier; the result must confirm a preview.
    CallerId {
        /// Completion must contain this file result.
        preview: FileResult,
        /// Optional echoed identifier to verify if present.
        echo: Option<FieldPath>,
    },
}

/// Immutable input, validation and identity mapping shared by compatible cloning endpoints.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceCloneMapping {
    /// Voice identity namespace.
    pub scope: String,
    /// Native audio input field (repeated for multipart samples).
    pub sample_field: String,
    /// Recording representation accepted by the endpoint.
    pub sample_encoding: VoiceSampleEncoding,
    /// Maximum sample count, absent for unrestricted multipart or ordered URI lists.
    pub max_samples: Option<usize>,
    /// Encode a single URI in an array as well as multiple recordings.
    #[serde(default)]
    pub sample_array: bool,
    /// Explicitly allowed MIME types; an empty list accepts any valid audio MIME.
    #[serde(default)]
    pub mime_types: Vec<String>,
    /// Required reference text field (one recording only).
    pub transcript_field: Option<String>,
    /// Optional name for registering the voice.
    pub name: Option<VoiceNameMapping>,
    /// Optional noise reduction setting.
    pub noise_reduction: Option<String>,
    /// Optional clone audition input.
    pub preview: Option<ClonePreview>,
    /// Result identity layout.
    pub result: VoiceCloneResult,
}
impl VoiceCloneMapping {
    /// A single recording with a returned voice identifier or embedding.
    pub fn single(
        scope: impl Into<String>,
        sample_field: impl Into<String>,
        result: VoiceCloneResult,
    ) -> Self {
        Self {
            scope: scope.into(),
            sample_field: sample_field.into(),
            sample_encoding: VoiceSampleEncoding::Uri,
            max_samples: Some(1),
            sample_array: false,
            mime_types: vec![],
            transcript_field: None,
            name: None,
            noise_reduction: None,
            preview: None,
            result,
        }
    }
    pub(crate) fn validate_definition(&self) -> Result<(), RathError> {
        let fields = [
            Some(self.sample_field.as_str()),
            self.transcript_field.as_deref(),
            self.name.as_ref().map(|n| n.field.as_str()),
            self.noise_reduction.as_deref(),
            self.preview.as_ref().map(|p| p.text_field.as_str()),
        ];
        let mut unique = std::collections::BTreeSet::new();
        if !fields
            .into_iter()
            .flatten()
            .all(|field| !field.trim().is_empty() && unique.insert(field))
            || (self.sample_encoding == VoiceSampleEncoding::Https && !self.mime_types.is_empty())
            || !self
                .mime_types
                .iter()
                .all(|mime| crate::audio::voice::valid_audio_mime(mime))
            || self.scope.trim().is_empty()
            || self.sample_field.trim().is_empty()
            || self.max_samples == Some(0)
            || self
                .transcript_field
                .as_ref()
                .is_some_and(|field| field.trim().is_empty() || self.max_samples != Some(1))
            || self
                .name
                .as_ref()
                .is_some_and(|name| name.field.trim().is_empty() || name.min_length == 0)
            || self
                .noise_reduction
                .as_ref()
                .is_some_and(|field| field.trim().is_empty())
            || self.preview.as_ref().is_some_and(|p| {
                p.text_field.trim().is_empty()
                    || p.default_text.trim().is_empty()
                    || p.max_length
                        .is_some_and(|n| n < p.default_text.chars().count())
                    || p.renderer.as_ref().is_some_and(|s| s.trim().is_empty())
            })
            || matches!(&self.result, VoiceCloneResult::CallerId { .. })
                && self.name.as_ref().is_none_or(|n| !n.required)
            || match &self.result {
                VoiceCloneResult::Id { field } => !valid_path(field),
                VoiceCloneResult::Embedding { url, format } => {
                    !valid_path(url) || format.trim().is_empty()
                }
                VoiceCloneResult::CallerId { preview, echo } => {
                    !valid_file_projection(preview)
                        || echo.as_ref().is_some_and(|path| !valid_path(path))
                }
            }
        {
            return Err(invalid("invalid voice cloning mapping"));
        }
        Ok(())
    }
    /// Validates typed reference inputs and configured limits without downloading or encoding media.
    pub(crate) fn validate_request(
        &self,
        defaults: Option<&Value>,
        request: &VoiceCloneRequest,
    ) -> Result<(), RathError> {
        self.validate_definition()?;
        validate_samples(&request.samples)?;
        crate::audio::voice::validate_config(request.provider_config.as_ref())?;
        if self
            .max_samples
            .is_some_and(|max| request.samples.len() > max)
        {
            return Err(invalid("too many clone reference samples"));
        }
        for sample in &request.samples {
            match self.sample_encoding {
                VoiceSampleEncoding::Uri => {
                    crate::core::media::audio(sample.audio(), true)?;
                }
                VoiceSampleEncoding::Https => {
                    let AudioData::Url { url } = sample.audio() else {
                        return Err(RathError::new(
                            ErrorKind::UnsupportedCapability,
                            "clone requires hosted HTTPS recordings",
                        ));
                    };
                    if crate::core::media::url(url)?.scheme() != "https" {
                        return Err(invalid("clone requires HTTPS recordings"));
                    }
                }
                VoiceSampleEncoding::Multipart => {
                    sample.audio().inline_len()?;
                }
            }
            if !self.mime_types.is_empty() {
                let (mime, _) = sample.audio().inline_len()?;
                if !self.mime_types.iter().any(|allowed| allowed == mime) {
                    return Err(invalid("unsupported reference audio MIME type"));
                }
            }
            if self.transcript_field.is_some() && sample.transcript.is_none() {
                return Err(invalid("clone requires a reference transcript"));
            }
        }
        if let Some(key) = self.noise_reduction.as_deref() {
            request.check_noise_reduction(defaults, key)?;
        } else if request.settings().noise_reduction().is_some() {
            return Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "clone does not accept noise reduction",
            ));
        }
        let native = native(defaults, request.provider_config.as_ref());
        self.identity(&native, request)?;
        if let Some(preview) = &self.preview
            && let Some(text) = native.get(&preview.text_field)
            && !text.as_str().is_some_and(|s| {
                !s.trim().is_empty() && preview.max_length.is_none_or(|n| s.chars().count() <= n)
            })
        {
            return Err(invalid("invalid configured clone preview text"));
        }
        Ok(())
    }
    pub(crate) fn identity(
        &self,
        native: &Map<String, Value>,
        request: &VoiceCloneRequest,
    ) -> Result<Option<String>, RathError> {
        let Some(mapping) = &self.name else {
            return if request.name.is_some() {
                Err(invalid("clone does not accept a name"))
            } else {
                Ok(None)
            };
        };
        if mapping.native_allowed && request.name.is_some() && native.contains_key(&mapping.field) {
            return Err(invalid("typed clone name conflicts with native identifier"));
        }
        let name = request.name.as_deref().or_else(|| {
            mapping
                .native_allowed
                .then(|| native.get(&mapping.field).and_then(Value::as_str))
                .flatten()
        });
        if name.is_none() && !mapping.required {
            return Ok(None);
        }
        let name = name
            .filter(|name| mapping.accepts(name))
            .ok_or_else(|| invalid("clone requires a valid name or voice identifier"))?;
        Ok(Some(name.to_owned()))
    }
    pub(crate) fn fields(
        &self,
        defaults: Option<&Value>,
        request: &VoiceCloneRequest,
    ) -> Result<(Map<String, Value>, Option<String>), RathError> {
        self.validate_request(defaults, request)?;
        let mut payload = native(defaults, request.provider_config.as_ref());
        let name = self.identity(&payload, request)?;
        if let (Some(mapping), Some(name)) = (&self.name, &name) {
            payload.insert(mapping.field.clone(), json!(name));
        }
        if self.sample_encoding != VoiceSampleEncoding::Multipart {
            let samples = request
                .samples
                .iter()
                .map(|s| crate::core::media::audio(s.audio(), false))
                .collect::<Result<Vec<_>, _>>()?;
            let value = if self.max_samples == Some(1) && !self.sample_array {
                json!(samples[0])
            } else {
                json!(samples)
            };
            payload.insert(self.sample_field.clone(), value);
        }
        if let Some(field) = &self.transcript_field {
            payload.insert(field.clone(), json!(request.samples[0].transcript));
        }
        if let (Some(field), Some(enabled)) =
            (&self.noise_reduction, request.settings().noise_reduction())
        {
            payload.insert(field.clone(), json!(enabled));
        }
        if let Some(preview) = &self.preview {
            let text = payload
                .entry(preview.text_field.clone())
                .or_insert_with(|| json!(preview.default_text));
            if !text.as_str().is_some_and(|s| {
                !s.trim().is_empty() && preview.max_length.is_none_or(|n| s.chars().count() <= n)
            }) {
                return Err(invalid("invalid configured clone preview text"));
            }
        }
        Ok((payload, name))
    }
}

/// Native voice design result layout.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VoiceDesignResult {
    /// A file result and a caller-supplied transcript.
    File {
        /// File projection for the completed audio.
        file: FileResult,
    },
    /// An array of preview audio, tokens and provider transcript.
    Previews {
        /// Candidate array path.
        array: FieldPath,
        /// Transcript in the outer response.
        transcript: FieldPath,
        /// Preview token field relative to each candidate.
        token: FieldPath,
        /// Encoded audio field relative to each candidate.
        audio: FieldPath,
        /// MIME field relative to each candidate.
        mime: FieldPath,
        /// Registered voice namespace, distinct from preview scope.
        registered_scope: String,
        /// Field holding the registered voice identifier.
        registered_id: FieldPath,
    },
}

/// Voice-design prompt, language, limits and output settings.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceDesignMapping {
    /// Preview identity namespace.
    pub scope: String,
    /// Description field in the native request.
    pub description_field: String,
    /// Sample text field.
    pub text_field: String,
    /// Optional description length bounds in characters.
    pub description_length: Option<RangeInclusive<usize>>,
    /// Optional sample text length bounds in characters.
    pub text_length: Option<RangeInclusive<usize>>,
    /// Native language field and supported tag-to-value mapping.
    pub languages: Option<(String, BTreeMap<String, String>)>,
    /// Defaults applied only when native controls omit the field.
    #[serde(default)]
    pub defaults: Map<String, Value>,
    /// Completion layout.
    pub result: VoiceDesignResult,
}
impl VoiceDesignMapping {
    /// Voice design with a description, sample text and declared result layout.
    pub fn new(
        scope: impl Into<String>,
        description: impl Into<String>,
        text: impl Into<String>,
        result: VoiceDesignResult,
    ) -> Self {
        Self {
            scope: scope.into(),
            description_field: description.into(),
            text_field: text.into(),
            description_length: None,
            text_length: None,
            languages: None,
            defaults: Map::new(),
            result,
        }
    }
    pub(crate) fn validate_definition(&self) -> Result<(), RathError> {
        if [&self.scope, &self.description_field, &self.text_field]
            .iter()
            .any(|v| v.trim().is_empty())
            || self.description_field == self.text_field
            || [&self.description_length, &self.text_length]
                .iter()
                .any(|r| r.as_ref().is_some_and(|r| r.is_empty() || *r.start() == 0))
            || self.languages.as_ref().is_some_and(|(field, values)| {
                field.trim().is_empty()
                    || field == &self.description_field
                    || field == &self.text_field
                    || values.is_empty()
                    || values
                        .iter()
                        .any(|(key, value)| key.trim().is_empty() || value.trim().is_empty())
            })
            || match &self.result {
                VoiceDesignResult::File { file } => !valid_file_projection(file),
                VoiceDesignResult::Previews {
                    array,
                    transcript,
                    token,
                    audio,
                    mime,
                    registered_scope,
                    registered_id,
                } => {
                    registered_scope.trim().is_empty()
                        || [array, transcript, token, audio, mime, registered_id]
                            .into_iter()
                            .any(|path| !valid_path(path))
                }
            }
        {
            return Err(invalid("invalid voice design mapping"));
        }
        Ok(())
    }
    pub(crate) fn validate_request(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        self.validate_definition()?;
        crate::audio::voice::validate_config(request.provider_config.as_ref())?;
        for (text, limit) in [
            (&request.description, &self.description_length),
            (&request.text, &self.text_length),
        ] {
            if text.trim().is_empty()
                || limit
                    .as_ref()
                    .is_some_and(|limit| !limit.contains(&text.chars().count()))
            {
                return Err(invalid(
                    "voice design text is blank or outside declared character bounds",
                ));
            }
        }
        if let Some(lang) = &request.language {
            let (_, values) = self.languages.as_ref().ok_or_else(|| {
                RathError::new(ErrorKind::UnsupportedCapability, "explicit design language")
            })?;
            if !values.contains_key(lang) {
                return Err(invalid("unsupported voice design language tag"));
            }
        }
        Ok(())
    }
    pub(crate) fn fields(
        &self,
        defaults: Option<&Value>,
        request: &VoiceDesignRequest,
    ) -> Result<Map<String, Value>, RathError> {
        self.validate_request(request)?;
        let mut payload = native(defaults, request.provider_config.as_ref());
        for (key, value) in &self.defaults {
            payload.entry(key.clone()).or_insert_with(|| value.clone());
        }
        payload.insert(self.description_field.clone(), json!(request.description));
        payload.insert(self.text_field.clone(), json!(request.text));
        if let (Some(lang), Some((field, values))) = (&request.language, &self.languages) {
            payload.insert(field.clone(), json!(values[lang]));
        }
        Ok(payload)
    }
}

fn native(defaults: Option<&Value>, overrides: Option<&Value>) -> Map<String, Value> {
    let mut values = Map::new();
    for object in [defaults, overrides]
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        values.extend(object.clone());
    }
    values
}

fn valid_path(path: &FieldPath) -> bool {
    !path.parts().is_empty() && path.parts().iter().all(|part| !part.trim().is_empty())
}
fn valid_file_projection(projection: &FileResult) -> bool {
    match projection {
        FileResult::ProviderDefault => false,
        FileResult::Fields {
            arrays,
            singles,
            encodings,
            ..
        } => {
            !encodings.is_empty()
                && (!arrays.is_empty() || !singles.is_empty())
                && arrays.iter().chain(singles).all(valid_path)
        }
    }
}
