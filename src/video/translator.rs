//! Reusable mappings for flat video input schemas.
use super::{Canvas, VideoInput, VideoRequest};
use crate::registry::{Translator, translation::put};
use crate::{ErrorKind, RathError};
use serde_json::{Map, Value, json};

/// Maps frame or text inputs and explicitly enabled settings to flat JSON fields.
/// Frame arguments accept HTTP(S) locations and MIME-labelled base64 data URIs.
/// Use a custom [Translator] for nested objects, special units or conditional controls.
#[derive(Default, Clone, Debug)]
pub struct VideoTranslator {
    start_image: Option<String>,
    end_image: Option<String>,
    duration: Option<String>,
    aspect_ratio: Option<String>,
    generate_audio: Option<String>,
}

impl VideoTranslator {
    /// Accepts a text-to-video prompt without frame inputs.
    pub fn generate() -> Self {
        Self::default()
    }

    /// Accepts one opening image and rejects a closing frame.
    pub fn animate(image: impl Into<String>) -> Self {
        Self {
            start_image: Some(image.into()),
            ..Self::default()
        }
    }

    /// Accepts an opening frame with an optional closing frame.
    pub fn frames(start: impl Into<String>, end: impl Into<String>) -> Self {
        Self {
            end_image: Some(end.into()),
            ..Self::animate(start)
        }
    }

    /// Enables an integer duration field in whole seconds.
    pub fn with_duration(mut self, name: impl Into<String>) -> Self {
        self.duration = Some(name.into());
        self
    }

    /// Enables a width-to-height ratio field such as `16:9`. Exact pixels require a custom mapper.
    pub fn with_aspect_ratio(mut self, name: impl Into<String>) -> Self {
        self.aspect_ratio = Some(name.into());
        self
    }

    /// Enables a boolean control for generated audio, preserving an explicit false.
    pub fn with_generate_audio(mut self, name: impl Into<String>) -> Self {
        self.generate_audio = Some(name.into());
        self
    }
}

fn unsupported(detail: &str) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, detail)
}

/// Preserves first and last frame roles across flat schemas and provider-specific encodings.
pub(crate) fn write_frames(
    fields: &mut Map<String, Value>,
    names: (Option<&str>, Option<&str>),
    start: &crate::images::ImageData,
    end: Option<&crate::images::ImageData>,
    encode: impl Fn(&crate::images::ImageData) -> Result<String, RathError>,
) -> Result<(), RathError> {
    put(
        fields,
        names.0,
        "opening image",
        Value::String(encode(start)?),
    )?;
    if let Some(image) = end {
        put(
            fields,
            names.1,
            "closing image",
            Value::String(encode(image)?),
        )?;
    }
    Ok(())
}

impl Translator<VideoRequest> for VideoTranslator {
    /// Encodes each supplied role once or returns an error when the mapping cannot represent it.
    fn translate(
        &self,
        _: &str,
        request: &VideoRequest,
        output: &mut crate::registry::InputFields,
    ) -> Result<(), RathError> {
        request.validate_settings()?;
        if request.prompt().trim().is_empty() {
            return Err(RathError::new(
                ErrorKind::Validation,
                "expected a video prompt",
            ));
        }
        let mut fields = Map::new();
        fields.insert("prompt".into(), json!(request.prompt()));
        match request.input() {
            VideoInput::TextToVideo if self.start_image.is_none() => {}
            VideoInput::ImageToVideo {
                start_image,
                end_image,
            } => {
                write_frames(
                    &mut fields,
                    (self.start_image.as_deref(), self.end_image.as_deref()),
                    start_image,
                    end_image.as_ref(),
                    |image| {
                        image.validate_reference()?;
                        Ok(image.reference_uri())
                    },
                )?;
            }
            _ => {
                return Err(unsupported(
                    "video translator cannot represent these input roles",
                ));
            }
        }
        let settings = request.settings();
        if let Some(seconds) = settings.duration_seconds() {
            put(
                &mut fields,
                self.duration.as_deref(),
                "duration",
                json!(seconds),
            )?;
        }
        if let Some(canvas) = settings.canvas() {
            let Canvas::AspectRatio { width, height } = canvas else {
                return Err(unsupported(
                    "video translator cannot guarantee an exact canvas",
                ));
            };
            put(
                &mut fields,
                self.aspect_ratio.as_deref(),
                "aspect ratio",
                json!(format!("{width}:{height}")),
            )?;
        }
        if let Some(audio) = settings.generate_audio() {
            put(
                &mut fields,
                self.generate_audio.as_deref(),
                "generated audio",
                json!(audio),
            )?;
        }
        output.extend(fields)
    }
}
