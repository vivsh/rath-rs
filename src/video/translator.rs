//! Reusable mappings for flat video input schemas.
use super::{
    DialogueOrder, DialogueSource, ReferenceOrder, VideoInput, VideoReference, VideoRequest,
};
use crate::RathError;
use crate::core::media;
use crate::registry::{
    CanvasMapping, DurationField, FieldPath, InputFields, PromptField, Translator,
    mapping::{ReferenceField, put, unsupported},
};
use serde_json::{Map, Value, json};

#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    #[default]
    Prompt,
    Frames {
        start: FieldPath,
        end: Option<FieldPath>,
    },
    Portrait(FieldPath),
    Edit(FieldPath),
    Extend(FieldPath),
    Motion {
        image: FieldPath,
        video: FieldPath,
    },
    Dialogue {
        visual: FieldPath,
        image: bool,
        tracks: Vec<FieldPath>,
    },
    References,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct DialogueOrderField {
    path: FieldPath,
    values: Vec<(DialogueOrder, String)>,
}

/// Maps typed video roles and explicitly enabled settings to JSON model fields.
/// Mixed references keep caller order, unless the request permits grouping by kind.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "snake_case", deny_unknown_fields)]
pub struct VideoTranslator {
    #[serde(default)]
    result: crate::registry::FileResult,
    source: Source,
    prompt: Option<PromptField>,
    audio: Option<FieldPath>,
    image_references: Option<ReferenceField>,
    video_references: Option<ReferenceField>,
    audio_references: Option<ReferenceField>,
    duration: Option<DurationField>,
    canvas: CanvasMapping,
    generate_audio: Option<FieldPath>,
    dialogue_order: Option<DialogueOrderField>,
}

impl VideoTranslator {
    /// Declares an explicit output shape for the compatible provider result.
    pub fn with_result(mut self, result: crate::registry::FileResult) -> Self {
        self.result = result;
        self
    }
    /// Accepts a text-to-video prompt.
    pub fn generate() -> Self {
        Self::default()
    }
    /// Accepts one opening image and rejects a closing frame.
    pub fn animate(image: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Frames {
                start: image.into(),
                end: None,
            },
            ..Self::default()
        }
    }
    /// Accepts an opening frame with an optional closing frame.
    pub fn frames(start: impl Into<FieldPath>, end: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Frames {
                start: start.into(),
                end: Some(end.into()),
            },
            ..Self::default()
        }
    }
    /// Maps a portrait and a driving recording.
    pub fn speech(image: impl Into<FieldPath>, audio: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Portrait(image.into()),
            audio: Some(audio.into()),
            ..Self::default()
        }
    }
    /// Maps a source video for transformation.
    pub fn edit(video: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Edit(video.into()),
            ..Self::default()
        }
    }
    /// Maps a source video to extend.
    pub fn extend(video: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Extend(video.into()),
            ..Self::default()
        }
    }
    /// Maps a character image and a motion-driving video.
    pub fn motion_transfer(image: impl Into<FieldPath>, video: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Motion {
                image: image.into(),
                video: video.into(),
            },
            ..Self::default()
        }
    }
    /// Maps a multi-speaker portrait and its positional tracks.
    pub fn dialogue_image(
        image: impl Into<FieldPath>,
        tracks: impl IntoIterator<Item = impl Into<FieldPath>>,
    ) -> Self {
        Self {
            source: Source::Dialogue {
                visual: image.into(),
                image: true,
                tracks: tracks.into_iter().map(Into::into).collect(),
            },
            ..Self::default()
        }
    }
    /// Maps a multi-speaker video and its positional tracks.
    pub fn dialogue_video(
        video: impl Into<FieldPath>,
        tracks: impl IntoIterator<Item = impl Into<FieldPath>>,
    ) -> Self {
        Self {
            source: Source::Dialogue {
                visual: video.into(),
                image: false,
                tracks: tracks.into_iter().map(Into::into).collect(),
            },
            ..Self::default()
        }
    }
    /// Declares the provider's dialogue playback labels.
    pub fn with_dialogue_order(
        mut self,
        path: impl Into<FieldPath>,
        values: impl IntoIterator<Item = (DialogueOrder, impl Into<String>)>,
    ) -> Self {
        self.dialogue_order = Some(DialogueOrderField {
            path: path.into(),
            values: values
                .into_iter()
                .map(|(order, label)| (order, label.into()))
                .collect(),
        });
        self
    }
    /// Requires guidance for a prompt and binds image references to an array.
    pub fn references(images: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::References,
            ..Self::default()
        }
        .with_image_references(images)
    }
    /// Declares the prompt field and its presence requirements.
    pub fn with_prompt(mut self, prompt: PromptField) -> Self {
        self.prompt = Some(prompt);
        self
    }
    /// Enables an input recording independent of generated audio.
    pub fn with_audio(mut self, name: impl Into<FieldPath>) -> Self {
        self.audio = Some(name.into());
        self
    }
    /// Binds one image reference.
    pub fn with_image_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.image_references = Some(ReferenceField::Single(name.into()));
        self
    }
    /// Binds an array of image references.
    pub fn with_image_references(mut self, name: impl Into<FieldPath>) -> Self {
        self.image_references = Some(ReferenceField::Ordered(name.into()));
        self
    }
    /// Binds one video reference.
    pub fn with_video_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.video_references = Some(ReferenceField::Single(name.into()));
        self
    }
    /// Binds an array of video references.
    pub fn with_video_references(mut self, name: impl Into<FieldPath>) -> Self {
        self.video_references = Some(ReferenceField::Ordered(name.into()));
        self
    }
    /// Binds one audio reference.
    pub fn with_audio_reference(mut self, name: impl Into<FieldPath>) -> Self {
        self.audio_references = Some(ReferenceField::Single(name.into()));
        self
    }
    /// Binds an array of audio references.
    pub fn with_audio_references(mut self, name: impl Into<FieldPath>) -> Self {
        self.audio_references = Some(ReferenceField::Ordered(name.into()));
        self
    }
    /// Enables the model's duration encoding.
    pub fn with_duration(mut self, field: impl Into<DurationField>) -> Self {
        self.duration = Some(field.into());
        self
    }
    /// Enables a width-to-height label such as 16:9.
    pub fn with_aspect_ratio(mut self, name: impl Into<FieldPath>) -> Self {
        self.canvas = self.canvas.with_aspect_ratio(name);
        self
    }
    /// Binds the model's ratio, exact-dimension and resolution-tier encodings.
    pub fn with_canvas(mut self, canvas: CanvasMapping) -> Self {
        self.canvas = canvas;
        self
    }
    /// Enables provider-generated audio selection.
    pub fn with_generate_audio(mut self, name: impl Into<FieldPath>) -> Self {
        self.generate_audio = Some(name.into());
        self
    }
}

impl VideoTranslator {
    fn write_source(
        &self,
        fields: &mut InputFields,
        request: &VideoRequest,
    ) -> Result<(), RathError> {
        let validate = fields.validation_only();
        match (&self.source, request.input()) {
            (Source::Prompt, VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. }) => {
                Ok(())
            }
            (Source::References, VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. })
                if !request.references().is_empty() =>
            {
                Ok(())
            }
            (
                Source::Frames { start, end },
                VideoInput::ImageToVideo {
                    start_image,
                    end_image,
                },
            ) => {
                fields.insert_path(start, json!(image_uri(start_image, validate)?))?;
                if let Some(image) = end_image {
                    put(
                        fields,
                        end.as_ref(),
                        "closing image",
                        json!(image_uri(image, validate)?),
                    )?;
                }
                Ok(())
            }
            (
                Source::Portrait(path),
                VideoInput::SpeechToVideo {
                    image: Some(image),
                    audio,
                },
            ) => {
                fields.insert_path(path, json!(image_uri(image, validate)?))?;
                self.write_audio(fields, audio)
            }
            (Source::Prompt, VideoInput::SpeechToVideo { image: None, audio }) => {
                self.write_audio(fields, audio)
            }
            (Source::Edit(path), VideoInput::VideoToVideo { video, audio }) => {
                fields.insert_path(path, json!(media::video(video, validate)?))?;
                if let Some(audio) = audio {
                    self.write_audio(fields, audio)?;
                }
                Ok(())
            }
            (Source::Extend(path), VideoInput::ExtendVideo { video }) => {
                fields.insert_path(path, json!(media::video(video, validate)?))
            }
            (
                Source::Motion { image, video },
                VideoInput::MotionTransfer {
                    character_image,
                    driving_video,
                },
            ) => {
                fields.insert_path(image, json!(image_uri(character_image, validate)?))?;
                fields.insert_path(video, json!(media::video(driving_video, validate)?))
            }
            (
                Source::Dialogue {
                    visual,
                    image,
                    tracks,
                },
                VideoInput::DialogueToVideo {
                    source,
                    tracks: audio,
                    order,
                },
            ) => {
                let uri = match (image, source) {
                    (true, DialogueSource::Image(image)) => image_uri(image, validate)?,
                    (false, DialogueSource::Video(video)) => media::video(video, validate)?,
                    _ => return Err(unsupported("dialogue visual does not match the translator")),
                };
                if tracks.len() < 2 || tracks.len() != audio.len() {
                    return Err(unsupported(
                        "dialogue track count does not match the translator",
                    ));
                }
                let mapping = self
                    .dialogue_order
                    .as_ref()
                    .ok_or_else(|| unsupported("dialogue order mapping is required"))?;
                let mut labels = mapping.values.iter().filter(|(value, _)| value == order);
                let (_, label) = labels
                    .next()
                    .ok_or_else(|| unsupported("unsupported dialogue order"))?;
                if labels.next().is_some() || label.trim().is_empty() {
                    return Err(crate::registry::mapping::invalid(
                        "invalid or ambiguous dialogue order mapping",
                    ));
                }
                fields.insert_path(visual, json!(uri))?;
                for (path, track) in tracks.iter().zip(audio) {
                    fields.insert_path(path, json!(media::audio(track, validate)?))?;
                }
                fields.insert_path(&mapping.path, json!(label))
            }
            _ => Err(unsupported(
                "video translator cannot represent these input roles",
            )),
        }
    }

    fn write_audio(
        &self,
        fields: &mut InputFields,
        audio: &crate::audio::generation::AudioData,
    ) -> Result<(), RathError> {
        put(
            fields,
            self.audio.as_ref(),
            "input audio",
            json!(media::audio(audio, fields.validation_only())?),
        )
    }

    fn reference_field(&self, reference: &VideoReference) -> Result<&ReferenceField, RathError> {
        match reference {
            VideoReference::Image(_) => self.image_references.as_ref(),
            VideoReference::Video(_) => self.video_references.as_ref(),
            VideoReference::Audio(_) => self.audio_references.as_ref(),
        }
        .ok_or_else(|| unsupported("video reference role is unsupported"))
    }

    fn write_references(
        &self,
        fields: &mut InputFields,
        request: &VideoRequest,
    ) -> Result<(), RathError> {
        let mut groups: Vec<(&ReferenceField, Vec<&VideoReference>)> = Vec::new();
        for reference in request.references() {
            let binding = self.reference_field(reference)?;
            if let Some((_, group)) = groups.iter_mut().find(|(existing, _)| *existing == binding) {
                group.push(reference);
            } else {
                if groups
                    .iter()
                    .any(|(existing, _)| existing.path() == binding.path())
                {
                    return Err(crate::registry::mapping::invalid(
                        "reference field has conflicting cardinalities",
                    ));
                }
                if !groups.is_empty() && request.reference_order() == ReferenceOrder::Ordered {
                    return Err(unsupported(
                        "mixed references require a single ordered field",
                    ));
                }
                groups.push((binding, vec![reference]));
            }
        }
        let validate = fields.validation_only();
        for (binding, group) in groups {
            if matches!(binding, ReferenceField::Single(_)) && group.len() != 1 {
                return Err(unsupported("this mapping accepts only one reference"));
            }
            let urls = group
                .into_iter()
                .map(|reference| match reference {
                    VideoReference::Image(image) => image_uri(image, validate),
                    VideoReference::Video(video) => media::video(video, validate),
                    VideoReference::Audio(audio) => media::audio(audio, validate),
                })
                .collect::<Result<Vec<_>, _>>()?;
            binding.write(fields, urls)?;
        }
        Ok(())
    }
}

fn image_uri(image: &crate::images::ImageData, validation_only: bool) -> Result<String, RathError> {
    image.validate_reference()?;
    Ok(if validation_only {
        String::new()
    } else {
        image.reference_uri()
    })
}

/// Preserves first and last frame roles across flat schemas and provider-specific encodings.
pub(crate) fn write_frames(
    fields: &mut Map<String, Value>,
    names: (Option<&str>, Option<&str>),
    start: &crate::images::ImageData,
    end: Option<&crate::images::ImageData>,
    encode: impl Fn(&crate::images::ImageData) -> Result<String, RathError>,
) -> Result<(), RathError> {
    crate::registry::translation::put(
        fields,
        names.0,
        "opening image",
        Value::String(encode(start)?),
    )?;
    if let Some(image) = end {
        crate::registry::translation::put(
            fields,
            names.1,
            "closing image",
            Value::String(encode(image)?),
        )?;
    }
    Ok(())
}

impl Translator<VideoRequest> for VideoTranslator {
    fn file_result(&self) -> Option<&crate::registry::FileResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        request: &VideoRequest,
        output: &mut InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        let default_prompt = if matches!(
            request.input(),
            VideoInput::SpeechToVideo { .. }
                | VideoInput::VideoToVideo { audio: Some(_), .. }
                | VideoInput::MotionTransfer { .. }
                | VideoInput::DialogueToVideo { .. }
        ) {
            PromptField::Optional("prompt".into())
        } else {
            PromptField::default()
        };
        self.prompt
            .as_ref()
            .unwrap_or(&default_prompt)
            .write(output, request.prompt())?;
        self.write_source(output, request)?;
        self.write_references(output, request)?;
        let settings = request.settings();
        if let Some(seconds) = settings.duration_seconds() {
            self.duration
                .as_ref()
                .ok_or_else(|| unsupported("translator does not support duration"))?
                .write(output, f64::from(seconds), true)?;
        }
        if let Some(canvas) = settings.canvas() {
            self.canvas.write(output, canvas)?;
        }
        if let Some(resolution) = settings.resolution() {
            self.canvas.write_resolution(output, resolution)?;
        }
        if let Some(audio) = settings.generate_audio() {
            put(
                output,
                self.generate_audio.as_ref(),
                "generated audio",
                json!(audio),
            )?;
        }
        Ok(())
    }
}
