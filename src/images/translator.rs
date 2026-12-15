//! Reusable mappings for flat image input schemas.
use super::Canvas;
use crate::registry::{Translator, translation::put};
use crate::{ErrorKind, RathError};
use serde_json::{Map, Value, json};

/// Maps a prompt and optionally one image or an ordered list of image URIs.
/// Only explicitly enabled settings are accepted. Use a custom [Translator] for masks,
/// exact dimensions, nested references or provider-specific encodings.
#[derive(Clone, Debug, Default)]
pub struct ImageTranslator {
    image: Option<String>,
    images: Option<String>,
    count: Option<String>,
    format: Option<String>,
    aspect_ratio: Option<String>,
}

impl ImageTranslator {
    /// Accepts a prompt without reference images.
    pub fn generate() -> Self {
        Self::default()
    }

    /// Requires exactly one reference, encoded as a URI string.
    pub fn edit(image: impl Into<String>) -> Self {
        Self {
            image: Some(image.into()),
            ..Self::default()
        }
    }

    /// Requires one or more references, encoded as an ordered URI array.
    pub fn compose(images: impl Into<String>) -> Self {
        Self {
            images: Some(images.into()),
            ..Self::default()
        }
    }

    /// Enables an integer output count.
    pub fn with_count(mut self, name: impl Into<String>) -> Self {
        self.count = Some(name.into());
        self
    }

    /// Enables the lowercase output format values `png`, `jpeg` and `webp`.
    pub fn with_format(mut self, name: impl Into<String>) -> Self {
        self.format = Some(name.into());
        self
    }

    /// Enables a width-to-height ratio string such as `16:9`.
    pub fn with_aspect_ratio(mut self, name: impl Into<String>) -> Self {
        self.aspect_ratio = Some(name.into());
        self
    }
}

/// Encodes a flat reference list in caller order after the client validates each image.
pub(crate) fn reference_list(references: &[super::ImageData]) -> Value {
    Value::Array(
        references
            .iter()
            .map(|image| Value::String(image.reference_uri()))
            .collect(),
    )
}

impl Translator<super::ImagePlan<'_>> for ImageTranslator {
    /// Rejects unsupported roles and controls before generating any provider inputs.
    fn translate(
        &self,
        _: &str,
        plan: &super::ImagePlan<'_>,
        output: &mut crate::registry::InputFields,
    ) -> Result<(), RathError> {
        let request = plan.complete()?;
        if request.prompt().trim().is_empty() {
            return Err(RathError::new(
                ErrorKind::Validation,
                "expected an image prompt",
            ));
        }
        if request.masked_edit().is_some() || request.size().is_some() {
            return Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "flat image translator does not support masked editing or legacy size",
            ));
        }
        let mut fields = Map::new();
        fields.insert("prompt".into(), json!(request.prompt()));
        let references = request.references();
        for image in references {
            image.validate_reference()?;
        }
        match (self.image.as_deref(), self.images.as_deref(), references) {
            (None, None, []) => {}
            (Some(name), None, [image]) => {
                put(
                    &mut fields,
                    Some(name),
                    "image",
                    Value::String(image.reference_uri()),
                )?;
            }
            (None, Some(name), [_, ..]) => {
                put(
                    &mut fields,
                    Some(name),
                    "images",
                    reference_list(references),
                )?;
            }
            _ => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "reference count does not match the registered image translator",
                ));
            }
        }
        let settings = request.settings();
        if let Some(count) = settings.count() {
            put(
                &mut fields,
                self.count.as_deref(),
                "image count",
                json!(count),
            )?;
        }
        if let Some(format) = settings.format() {
            put(
                &mut fields,
                self.format.as_deref(),
                "image format",
                json!(format),
            )?;
        }
        if let Some(canvas) = settings.canvas() {
            let Canvas::AspectRatio { width, height } = canvas else {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "flat image translator cannot guarantee an exact canvas",
                ));
            };
            put(
                &mut fields,
                self.aspect_ratio.as_deref(),
                "aspect ratio",
                json!(format!("{width}:{height}")),
            )?;
        }
        output.extend(fields)
    }
}
