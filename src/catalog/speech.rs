//! Composable speech validation and native request mappings.
use crate::audio::{
    tts::{TtsFormat, TtsRequest},
    voice::VoiceData,
};
use crate::registry::{FieldPath, InputFields};
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, ops::RangeInclusive};

/// Numeric speech speed field with a declared inclusive range.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechSpeed {
    /// Native speed field.
    pub field: FieldPath,
    /// Inclusive speed multiplier bounds.
    pub range: RangeInclusive<f64>,
}
/// Native encoding field and allowed corresponding values.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechFormats {
    /// Native encoding field.
    pub field: FieldPath,
    /// Portable encodings and their exact native values.
    pub values: Vec<(TtsFormat, String)>,
}
/// Reusable speech output controls.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpeechControls {
    /// Optional speaking rate mapping.
    pub speed: Option<SpeechSpeed>,
    /// Optional encoding mapping.
    pub formats: Option<SpeechFormats>,
}
impl SpeechControls {
    pub(crate) fn check_native(
        &self,
        defaults: Option<&Value>,
        request: &TtsRequest,
    ) -> Result<(), RathError> {
        if let Some(speed) = &self.speed
            && request.settings().speed().is_some()
        {
            request.check_native(defaults, &pointer(&speed.field))?;
        }
        if let Some(format) = &self.formats
            && request.settings().format().is_some()
        {
            request.check_native(defaults, &pointer(&format.field))?;
        }
        Ok(())
    }
    pub(crate) fn apply(
        &self,
        request: &TtsRequest,
        payload: &mut Map<String, Value>,
    ) -> Result<(), RathError> {
        let settings = request.settings();
        if settings.speed().is_none() && settings.format().is_none() {
            return Ok(());
        }
        let native = Value::Object(std::mem::take(payload));
        let mut fields = InputFields::new(Some(&native), None)?;
        if let Some(speed) = settings.speed() {
            let map = self
                .speed
                .as_ref()
                .filter(|map| map.range.contains(&speed))
                .ok_or_else(|| unsupported("requested speech speed"))?;
            fields.insert_path(&map.field, json!(speed))?;
        }
        if let Some(format) = settings.format() {
            let mapping = self
                .formats
                .as_ref()
                .ok_or_else(|| unsupported("requested speech encoding"))?;
            let (_, wire) = mapping
                .values
                .iter()
                .find(|(f, _)| *f == format)
                .ok_or_else(|| unsupported("requested speech encoding"))?;
            fields.insert_path(&mapping.field, json!(wire))?;
        }
        *payload = fields.finish()?;
        Ok(())
    }
}
/// Reference voice conditioning accepted by a speech endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechReferenceMapping {
    /// Native recording field.
    pub field: String,
    /// Wraps the recording in a single-item array.
    pub array: bool,
    /// Optional transcript field.
    pub transcript: Option<String>,
    /// Permitted MIME values; empty accepts all validated audio.
    #[serde(default)]
    pub mime_types: Vec<String>,
    /// Maximum decoded recording bytes, if declared.
    pub max_bytes: Option<u64>,
    /// Native fields replaced by a typed recording.
    #[serde(default)]
    pub clear: Vec<String>,
}
/// Reusable embedding input representation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeechEmbeddingMapping {
    /// Native inline embedding field.
    pub field: String,
    /// Voice embedding representation.
    pub format: String,
    /// Optional reference transcript field.
    pub transcript: Option<String>,
}
/// Typed language and delivery direction settings.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpeechDirection {
    /// Optional language field; if absent with prefix mode, only the prompt prefix is written.
    pub language_field: Option<String>,
    /// Supported input tag to native language mapping.
    pub languages: BTreeMap<String, String>,
    /// Optional separate delivery instructions field.
    pub instructions_field: Option<String>,
    /// Optional literal language prefix and suffix around the mapped language.
    pub language_prefix: Option<(String, String)>,
    /// Prepend delivery instructions to the spoken message.
    pub prepend_instructions: bool,
    /// Reject instructions with an embedding or native embedding field.
    pub embedding_excludes_instructions: bool,
}
/// JSON speech envelope using configurable input, voice conditioning and delivery fields.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FalSpeechMapping {
    /// Spoken text field.
    pub text_field: String,
    /// Identity namespace.
    pub scope: String,
    /// Native voice ID field, when accepted.
    pub voice_id: Option<FieldPath>,
    /// Optional conditioning recording.
    pub reference: Option<SpeechReferenceMapping>,
    /// Optional conditioning embedding.
    pub embedding: Option<SpeechEmbeddingMapping>,
    /// Language and delivery mapping.
    #[serde(default)]
    pub direction: SpeechDirection,
    /// Native fields cleared by an explicit typed voice.
    #[serde(default)]
    pub clear_voice: Vec<String>,
    /// Values applied if a native field is absent.
    #[serde(default)]
    pub defaults: Map<String, Value>,
    /// Provider-required values written regardless of native defaults.
    #[serde(default)]
    pub fixed: Map<String, Value>,
    /// Nonnull native fields prohibited by this single-speaker contract.
    #[serde(default)]
    pub forbidden_nonnull: Vec<String>,
    /// Primary audio result field.
    pub result_field: String,
    /// Allows a direct URL string in the result field.
    pub result_string: bool,
}
impl FalSpeechMapping {
    /// Constructs a single-speaker text mapping with a conventional URL result.
    pub fn new(scope: impl Into<String>, text_field: impl Into<String>) -> Self {
        Self {
            text_field: text_field.into(),
            scope: scope.into(),
            voice_id: Some("voice".into()),
            reference: None,
            embedding: None,
            direction: SpeechDirection::default(),
            clear_voice: vec![
                "voice".into(),
                "speaker_voice_embedding_file_url".into(),
                "reference_text".into(),
            ],
            defaults: Map::new(),
            fixed: Map::new(),
            forbidden_nonnull: vec![],
            result_field: "audio".into(),
            result_string: false,
        }
    }
    pub(crate) fn condition(
        &self,
        request: &TtsRequest,
        payload: &mut Map<String, Value>,
        validation_only: bool,
    ) -> Result<(), RathError> {
        if let Some(voice) = request.voice() {
            voice.validate(&self.scope)?;
            for key in &self.clear_voice {
                payload.remove(key);
            }
            match &voice.data {
                VoiceData::Id(id) => {
                    let field = self
                        .voice_id
                        .as_ref()
                        .ok_or_else(|| unsupported("selected voice identity"))?;
                    overwrite(payload, field, json!(id))?;
                }
                VoiceData::ReferenceAudio { samples } => {
                    let mapping = self
                        .reference
                        .as_ref()
                        .ok_or_else(|| unsupported("selected voice reference"))?;
                    let [sample] = samples.as_slice() else {
                        return Err(invalid(
                            "speech conditioning requires one reference recording",
                        ));
                    };
                    if !mapping.mime_types.is_empty() || mapping.max_bytes.is_some() {
                        let (mime, count) = sample.audio().inline_len()?;
                        if (!mapping.mime_types.is_empty()
                            && !mapping.mime_types.iter().any(|v| v == mime))
                            || mapping.max_bytes.is_some_and(|max| count > max)
                        {
                            return Err(invalid(
                                "reference recording outside declared MIME or size limits",
                            ));
                        }
                    }
                    for field in &mapping.clear {
                        payload.remove(field);
                    }
                    if let Some(field) = &mapping.transcript {
                        payload.remove(field);
                        if let Some(text) = &sample.transcript {
                            payload.insert(field.clone(), json!(text));
                        }
                    }
                    if !validation_only {
                        let uri = crate::core::media::audio(sample.audio(), false)?;
                        payload.insert(
                            mapping.field.clone(),
                            if mapping.array {
                                json!([uri])
                            } else {
                                json!(uri)
                            },
                        );
                    }
                }
                VoiceData::Embedding {
                    format,
                    data,
                    reference_text,
                } => {
                    let mapping = self
                        .embedding
                        .as_ref()
                        .filter(|m| &m.format == format)
                        .ok_or_else(|| unsupported("selected voice embedding"))?;
                    if let (Some(field), Some(text)) = (&mapping.transcript, reference_text) {
                        payload.insert(field.clone(), json!(text));
                    }
                    if !validation_only {
                        use base64::{Engine, engine::general_purpose::STANDARD};
                        payload.insert(
                            mapping.field.clone(),
                            json!(format!(
                                "data:application/octet-stream;base64,{}",
                                STANDARD.encode(data)
                            )),
                        );
                    }
                }
            }
        }
        self.apply_direction(request, payload)
    }
    fn apply_direction(
        &self,
        request: &TtsRequest,
        payload: &mut Map<String, Value>,
    ) -> Result<(), RathError> {
        let direction = &self.direction;
        let mut prefix = String::new();
        if let Some(tag) = request.language() {
            let language = direction.languages.get(tag).ok_or_else(|| {
                if request.settings().language().is_some() {
                    unsupported("requested speech language")
                } else {
                    invalid("unsupported speech language tag")
                }
            })?;
            if let Some(field) = &direction.language_field {
                payload.insert(field.clone(), json!(language));
            }
            if let Some((start, end)) = &direction.language_prefix {
                prefix.push_str(start);
                prefix.push_str(language);
                prefix.push_str(end);
            }
        }
        if let Some(style) = &request.instructions {
            if style.trim().is_empty() {
                return Err(invalid("instructions must not be blank"));
            }
            if direction.embedding_excludes_instructions
                && (self
                    .embedding
                    .as_ref()
                    .is_some_and(|m| payload.contains_key(&m.field))
                    || request
                        .voice()
                        .is_some_and(|v| matches!(v.data, VoiceData::Embedding { .. })))
            {
                return Err(unsupported("delivery instructions for selected voice"));
            }
            if let Some(field) = &direction.instructions_field {
                payload.insert(field.clone(), json!(style));
            } else if direction.prepend_instructions {
                prefix.push_str(style);
                prefix.push('\n');
            } else {
                return Err(unsupported("delivery instructions for selected voice"));
            }
        }
        if !prefix.is_empty() {
            prefix.push_str(request.text_input()?);
            payload.insert(self.text_field.clone(), json!(prefix));
        }
        Ok(())
    }
}
/// Native speech capability settings, including optional provider-specific JSON or PCM envelope.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeSpeechMapping {
    /// Portable speed and encoding controls.
    pub controls: SpeechControls,
    /// Voice conversion rather than text synthesis.
    pub conversion: bool,
    /// Native JSON text and voice fields for a queued speech endpoint.
    pub fal: Option<FalSpeechMapping>,
    /// Gemini structured style and raw PCM response format.
    pub gemini_structured_style: bool,
    /// Optional shared namespace for native direct voice IDs.
    pub voice_scope: Option<String>,
    /// Default preset voice, if supported.
    pub default_voice: Option<String>,
    /// Portable formats delivered by the fixed provider envelope.
    pub output_formats: Vec<TtsFormat>,
    /// Portable encodings selected by a provider query parameter.
    pub query_formats: Vec<(TtsFormat, String)>,
    /// Native output encoding labels accepted by that envelope.
    pub legacy_formats: Vec<String>,
    /// Default native output encoding.
    pub default_format: Option<String>,
    /// Native preset voice labels.
    pub voice_names: Vec<String>,
    /// Native language tags for transports accepting explicit languages.
    pub language_tags: Vec<String>,
}
/// A native transcription language field and its declared vocabulary.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptionLanguage {
    /// Field used by the transport.
    pub field: String,
    /// Input tags mapped to their exact provider value.
    pub values: BTreeMap<String, String>,
}
impl TranscriptionLanguage {
    pub(crate) fn code(&self, tag: &str) -> Result<&str, RathError> {
        self.values
            .get(tag)
            .map(String::as_str)
            .ok_or_else(|| unsupported("input language for selected transcription mapping"))
    }
}
fn pointer(path: &FieldPath) -> String {
    path.parts()
        .iter()
        .fold(String::new(), |mut pointer, segment| {
            pointer.push('/');
            pointer.push_str(&segment.replace('~', "~0").replace('/', "~1"));
            pointer
        })
}
fn overwrite(
    payload: &mut Map<String, Value>,
    path: &FieldPath,
    value: Value,
) -> Result<(), RathError> {
    let Some((key, parents)) = path.parts().split_last() else {
        return Err(invalid("empty voice ID field"));
    };
    let mut current = payload;
    for parent in parents {
        current = current
            .entry(parent.clone())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| invalid("voice native settings must be an object"))?;
    }
    current.insert(key.clone(), value);
    Ok(())
}
fn invalid(s: &str) -> RathError {
    RathError::new(ErrorKind::Validation, s)
}
fn unsupported(s: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, s)
}
