//! Reusable mappings for image input schemas.
use crate::RathError;
use crate::registry::{
    CanvasMapping, FieldPath, InputFields, PromptField, Translator,
    mapping::{invalid, put, unsupported},
};
use serde_json::{Value, json};

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    #[default]
    Prompt,
    Single(FieldPath),
    Multiple(FieldPath),
    Masked {
        source: FieldPath,
        mask: FieldPath,
    },
    OpenRouter,
}

/// Optional portable image reference and output restrictions.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImageLimits {
    /// Minimum number of standalone reference images for ordinary generation or editing.
    /// A masked edit supplies its source separately.
    pub min_references: usize,
    /// Maximum number of standalone reference images.
    pub max_references: Option<usize>,
    /// Maximum requested output count.
    pub max_count: Option<u32>,
    /// Accepted output formats. An empty list imposes no additional restriction.
    pub formats: Vec<super::ImageFormat>,
}
impl ImageLimits {
    pub(crate) fn check(
        &self,
        request: &super::ImageRequest,
        count: usize,
    ) -> Result<(), RathError> {
        if self
            .max_references
            .is_some_and(|max| self.min_references > max)
        {
            return Err(invalid("image reference limits are contradictory"));
        }
        if count < self.min_references && request.masked_edit().is_none() {
            return Err(invalid(format!(
                "image mapping requires reference images: minimum {}, got {count}",
                self.min_references
            )));
        }
        if self.max_references.is_some_and(|max| count > max) {
            return Err(unsupported("reference count exceeds declared image limit"));
        }
        if let Some(count) = request.settings().count()
            && self.max_count.is_some_and(|max| count > max)
        {
            return Err(unsupported("image output count exceeds declared limit"));
        }
        if let Some(format) = request.settings().format()
            && !self.formats.is_empty()
            && !self.formats.contains(&format)
        {
            return Err(unsupported("image output format outside declared formats"));
        }
        Ok(())
    }
}
/// Maps prompts and explicitly bound image roles and settings to JSON.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "snake_case", deny_unknown_fields)]
pub struct ImageTranslator {
    #[serde(default)]
    result: crate::registry::FileResult,
    source: Source,
    prompt: PromptField,
    count: Option<FieldPath>,
    format: Option<FieldPath>,
    canvas: CanvasMapping,
    limits: ImageLimits,
}

impl ImageTranslator {
    /// Restricts reference count, output count and image formats.
    pub fn with_limits(mut self, limits: ImageLimits) -> Self {
        self.limits = limits;
        self
    }
    /// Declares an explicit output shape for the compatible provider result.
    pub fn with_result(mut self, result: crate::registry::FileResult) -> Self {
        self.result = result;
        self
    }
    /// Accepts a prompt without reference images.
    pub fn generate() -> Self {
        Self::default()
    }

    /// Requires exactly one reference, encoded as a URI string.
    pub fn edit(image: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Single(image.into()),
            ..Self::default()
        }
    }

    /// Requires one or more references, encoded as an ordered URI array.
    pub fn compose(images: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Multiple(images.into()),
            ..Self::default()
        }
    }

    /// Requires a source and a white-means-edit mask. Additional references are rejected.
    pub fn masked_edit(source: impl Into<FieldPath>, mask: impl Into<FieldPath>) -> Self {
        Self {
            source: Source::Masked {
                source: source.into(),
                mask: mask.into(),
            },
            ..Self::default()
        }
    }

    /// Maps OpenRouter's normalized image input. Register only for routes supporting the controls supplied.
    pub fn openrouter() -> Self {
        Self {
            source: Source::OpenRouter,
            ..Self::default()
        }
        .with_count("n")
        .with_format("output_format")
        .with_canvas(
            CanvasMapping::default()
                .with_aspect_ratio("aspect_ratio")
                .with_exact_size("size", crate::registry::SizeEncoding::XSeparated)
                .with_resolution_tiers(
                    "resolution",
                    ["512", "768", "1K", "1.5K", "2K", "2.5K", "3.5K", "4K", "8K"],
                ),
        )
    }

    /// Declares whether the route requires, accepts or forbids a prompt.
    pub fn with_prompt(mut self, prompt: PromptField) -> Self {
        self.prompt = prompt;
        self
    }

    /// Enables an integer output count.
    pub fn with_count(mut self, name: impl Into<FieldPath>) -> Self {
        self.count = Some(name.into());
        self
    }

    /// Enables the lowercase output format values png, jpeg and webp.
    pub fn with_format(mut self, name: impl Into<FieldPath>) -> Self {
        self.format = Some(name.into());
        self
    }

    /// Enables a width-to-height ratio string such as 16:9.
    pub fn with_aspect_ratio(mut self, name: impl Into<FieldPath>) -> Self {
        self.canvas = self.canvas.with_aspect_ratio(name);
        self
    }

    /// Selects the model's ratio, exact-dimension and resolution-tier encodings.
    pub fn with_canvas(mut self, canvas: CanvasMapping) -> Self {
        self.canvas = canvas;
        self
    }

    fn write_sources(
        &self,
        plan: &super::ImagePlan<'_>,
        output: &mut InputFields,
    ) -> Result<(), RathError> {
        let (request, count) = plan.parts();
        let references = request.references();
        if count < references.len() {
            return Err(crate::registry::mapping::invalid(
                "planned reference count is below supplied count",
            ));
        }
        let discard = output.validation_only() || matches!(plan, super::ImagePlan::Pending { .. });
        let uri = |image: &super::ImageData| {
            image.validate_reference()?;
            Ok::<_, RathError>(if discard {
                String::new()
            } else {
                image.reference_uri()
            })
        };
        match (&self.source, count, request.masked_edit()) {
            (Source::Prompt, 0, None) => Ok(()),
            (Source::Single(path), 1, None) => output.insert_path(
                path,
                json!(references.first().map(uri).transpose()?.unwrap_or_default()),
            ),
            (Source::Multiple(path), 1.., None) => {
                let urls = references.iter().map(uri).collect::<Result<Vec<_>, _>>()?;
                output.insert_path(path, json!(urls))
            }
            (Source::Masked { source, mask }, 0, Some((image, binary_mask))) => {
                output.insert_path(source, json!(uri(image)?))?;
                output.insert_path(mask, json!(uri(binary_mask)?))
            }
            (Source::OpenRouter, _, None) => {
                if count != 0 {
                    let assets = references
                        .iter()
                        .map(|image| Ok::<_, RathError>(openrouter_reference(uri(image)?)))
                        .collect::<Result<Vec<_>, _>>()?;
                    output.insert("input_references", json!(assets))?;
                }
                Ok(())
            }
            _ => Err(unsupported(
                "image roles do not match the registered translator",
            )),
        }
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

/// OpenRouter's common image-reference object.
pub(crate) fn openrouter_reference(url: String) -> Value {
    json!({"type":"image_url","image_url":{"url":url}})
}

impl Translator<super::ImagePlan<'_>> for ImageTranslator {
    fn file_result(&self) -> Option<&crate::registry::FileResult> {
        Some(&self.result)
    }
    fn translate(
        &self,
        _: &str,
        plan: &super::ImagePlan<'_>,
        output: &mut InputFields,
    ) -> Result<(), RathError> {
        let (request, count) = plan.parts();
        request.validate_settings()?;
        self.limits.check(request, count)?;
        if request.size().is_some() {
            return Err(unsupported(
                "use the typed canvas with this image translator",
            ));
        }
        self.prompt.write(output, request.prompt())?;
        self.write_sources(plan, output)?;
        let settings = request.settings();
        if let Some(count) = settings.count() {
            put(output, self.count.as_ref(), "image count", json!(count))?;
        }
        if let Some(format) = settings.format() {
            put(output, self.format.as_ref(), "image format", json!(format))?;
        }
        if let Some(canvas) = settings.canvas() {
            self.canvas.write(output, canvas)?;
        }
        if let Some(resolution) = settings.resolution() {
            self.canvas.write_resolution(output, resolution)?;
        }
        Ok(())
    }
}
