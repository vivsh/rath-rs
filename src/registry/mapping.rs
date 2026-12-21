//! Reusable, checked encodings for model input fields.

use super::InputFields;
use crate::{
    ErrorKind, RathError,
    images::{Canvas, ResolutionTier},
};
use serde_json::{Value, json};

pub(crate) fn invalid(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

pub(crate) fn unsupported(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::UnsupportedCapability, message)
}

/// A location in a model's JSON input object. Strings identify literal fields.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "FieldPathWire", into = "FieldPathWire")]
pub struct FieldPath {
    pub(super) segments: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum FieldPathWire {
    Literal(String),
    Nested(Vec<String>),
}

impl TryFrom<FieldPathWire> for FieldPath {
    type Error = &'static str;
    fn try_from(wire: FieldPathWire) -> Result<Self, Self::Error> {
        let segments = match wire {
            FieldPathWire::Literal(key) => vec![key],
            FieldPathWire::Nested(keys) => keys,
        };
        if segments.is_empty() || segments.iter().any(|key| key.trim().is_empty()) {
            return Err("field path requires nonempty literal segments");
        }
        Ok(Self { segments })
    }
}

impl From<FieldPath> for FieldPathWire {
    fn from(path: FieldPath) -> Self {
        if let [key] = path.segments.as_slice() {
            Self::Literal(key.clone())
        } else {
            Self::Nested(path.segments)
        }
    }
}

impl FieldPath {
    pub(crate) fn parts(&self) -> &[String] {
        &self.segments
    }
    pub(crate) fn read<'a>(&self, mut value: &'a Value) -> Option<&'a Value> {
        for key in &self.segments {
            value = value.get(key)?;
        }
        Some(value)
    }
    /// Identifies a nested object field. Empty paths or segments fail translation.
    pub fn nested(segments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            segments: segments.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<String> for FieldPath {
    fn from(value: String) -> Self {
        Self::nested([value])
    }
}
impl From<&str> for FieldPath {
    fn from(value: &str) -> Self {
        value.to_owned().into()
    }
}

/// Specifies whether a model consumes descriptive text.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptField {
    /// Requires nonblank text in this field.
    Required(FieldPath),
    /// Omits blank text.
    Optional(FieldPath),
    /// Rejects nonblank text and emits no prompt.
    Forbidden,
}

impl Default for PromptField {
    fn default() -> Self {
        Self::Required("prompt".into())
    }
}
impl From<&str> for PromptField {
    fn from(value: &str) -> Self {
        Self::Required(value.into())
    }
}
impl From<String> for PromptField {
    fn from(value: String) -> Self {
        Self::Required(value.into())
    }
}

impl PromptField {
    pub(crate) fn write(&self, fields: &mut InputFields, prompt: &str) -> Result<(), RathError> {
        match self {
            Self::Required(_) if prompt.trim().is_empty() => {
                Err(invalid("expected a nonblank prompt"))
            }
            Self::Forbidden
                if !prompt.trim().is_empty() || fields.get_native("prompt").is_some() =>
            {
                Err(unsupported("this translator does not accept a prompt"))
            }
            Self::Optional(_) if prompt.trim().is_empty() => Ok(()),
            Self::Forbidden => Ok(()),
            Self::Required(path) | Self::Optional(path) => fields.insert_path(path, json!(prompt)),
        }
    }
}

/// The wire encoding of a duration. Requests always use seconds.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurationEncoding {
    /// JSON number.
    #[default]
    Seconds,
    /// Decimal string, such as "5".
    SecondsString,
    /// Decimal string with an s suffix, such as "5s".
    SecondsWithUnit,
    /// Integer milliseconds, rounded to the nearest millisecond.
    Milliseconds,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum DurationConstraint {
    Range { min: f64, max: f64 },
    Values(Vec<f64>),
}

/// A duration field and its optional model-specific bounds in seconds.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct DurationField {
    #[serde(rename = "field")]
    path: FieldPath,
    #[serde(default)]
    encoding: DurationEncoding,
    constraint: Option<DurationConstraint>,
}

impl DurationField {
    /// Maps a duration to numeric seconds by default.
    pub fn new(path: impl Into<FieldPath>) -> Self {
        Self {
            path: path.into(),
            encoding: DurationEncoding::Seconds,
            constraint: None,
        }
    }
    /// Selects the provider encoding.
    pub fn with_encoding(mut self, encoding: DurationEncoding) -> Self {
        self.encoding = encoding;
        self
    }
    /// Restricts the duration to the given supported seconds.
    pub fn with_allowed_values(mut self, values: impl IntoIterator<Item = f64>) -> Self {
        self.constraint = Some(DurationConstraint::Values(values.into_iter().collect()));
        self
    }
    /// Restricts the duration to inclusive bounds in seconds.
    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        self.constraint = Some(DurationConstraint::Range { min, max });
        self
    }

    pub(crate) fn write(
        &self,
        fields: &mut InputFields,
        seconds: f64,
        integer: bool,
    ) -> Result<(), RathError> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(seconds) {
            return Err(invalid("duration must be positive and finite"));
        }
        let allowed = match &self.constraint {
            None => true,
            Some(DurationConstraint::Values(values)) => {
                if values.is_empty() || values.iter().any(|value| !positive(*value)) {
                    return Err(invalid("duration mapping has invalid allowed values"));
                }
                values.contains(&seconds)
            }
            Some(DurationConstraint::Range { min, max }) => {
                if !positive(*min) || !positive(*max) || min > max {
                    return Err(invalid("duration mapping has invalid bounds"));
                }
                (*min..=*max).contains(&seconds)
            }
        };
        if !allowed {
            return Err(unsupported(format!(
                "duration {seconds} seconds is outside the selected mapping"
            )));
        }
        let value = match self.encoding {
            DurationEncoding::Seconds if integer => {
                if seconds.fract() != 0.0 || seconds > f64::from(u32::MAX) {
                    return Err(invalid("duration cannot be represented in whole seconds"));
                }
                json!(seconds as u32)
            }
            DurationEncoding::Seconds => json!(seconds),
            DurationEncoding::SecondsString => json!(seconds.to_string()),
            DurationEncoding::SecondsWithUnit => json!(format!("{seconds}s")),
            DurationEncoding::Milliseconds => {
                let millis = (seconds * 1000.0).round();
                if !(1.0..(u64::MAX as f64)).contains(&millis) {
                    return Err(invalid("duration cannot be represented in milliseconds"));
                }
                json!(millis as u64)
            }
        };
        fields.insert_path(&self.path, value)
    }
}
impl From<String> for DurationField {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}
impl From<&str> for DurationField {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

/// Provider encoding of exact pixel dimensions.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SizeEncoding {
    /// A string such as "1280*720".
    TimesSeparated,
    /// A string such as "1280x720".
    XSeparated,
    /// An object with numeric width and height properties.
    Object,
    /// An array of numeric width and height, in that order.
    Array,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum RatioField {
    Label(FieldPath),
    Presets {
        path: FieldPath,
        values: Vec<(u32, u32, String)>,
    },
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum ExactSizeField {
    Size {
        path: FieldPath,
        encoding: SizeEncoding,
    },
    Dimensions {
        width: FieldPath,
        height: FieldPath,
    },
    Presets {
        values: Vec<ExactSizePreset>,
    },
}

/// A discrete pixel canvas and the fields needed to express that exact size.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExactSizePreset {
    /// Exact width in pixels.
    pub width: u32,
    /// Exact height in pixels.
    pub height: u32,
    /// Native field values for this canvas.
    pub fields: Vec<(FieldPath, Value)>,
}
impl ExactSizePreset {
    /// Creates a canvas preset from a sequence of native field values.
    pub fn new(width: u32, height: u32, fields: Vec<(FieldPath, Value)>) -> Self {
        Self {
            width,
            height,
            fields,
        }
    }
}
/// Explicit constraints on exact pixel dimensions.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExactCanvasLimits {
    /// Inclusive minimum side length in pixels.
    pub min_side: Option<u32>,
    /// Inclusive maximum side length in pixels.
    pub max_side: Option<u32>,
    /// Inclusive minimum pixel area.
    pub min_pixels: Option<u64>,
    /// Inclusive maximum pixel area.
    pub max_pixels: Option<u64>,
    /// Both dimensions must be multiples of this value.
    pub multiple: Option<u32>,
    /// Maximum ratio of the longer to the shorter side.
    pub max_ratio: Option<u32>,
}
impl ExactCanvasLimits {
    /// Validates an exact canvas without changing the requested dimensions.
    pub(crate) fn check(&self, width: u32, height: u32) -> Result<(), RathError> {
        if width == 0
            || height == 0
            || self.multiple == Some(0)
            || self.max_ratio == Some(0)
            || self
                .min_side
                .zip(self.max_side)
                .is_some_and(|(min, max)| min > max)
            || self
                .min_pixels
                .zip(self.max_pixels)
                .is_some_and(|(min, max)| min > max)
        {
            return Err(invalid("invalid exact canvas limits or dimensions"));
        }
        let long = width.max(height);
        let short = width.min(height);
        let pixels = u64::from(long) * u64::from(short);
        if self.min_side.is_some_and(|min| short < min)
            || self.max_side.is_some_and(|max| long > max)
            || self.min_pixels.is_some_and(|min| pixels < min)
            || self.max_pixels.is_some_and(|max| pixels > max)
            || self
                .multiple
                .is_some_and(|step| !width.is_multiple_of(step) || !height.is_multiple_of(step))
            || self
                .max_ratio
                .is_some_and(|max| u64::from(long) > u64::from(max) * u64::from(short))
        {
            return Err(unsupported(
                "requested exact canvas is outside declared limits",
            ));
        }
        Ok(())
    }
}

/// Independent mappings of aspect ratios, exact pixel dimensions and named resolution tiers.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "snake_case", deny_unknown_fields)]
pub struct CanvasMapping {
    ratio: Option<RatioField>,
    exact: Option<ExactSizeField>,
    resolution: Option<(FieldPath, Vec<String>)>,
    exact_limits: Option<ExactCanvasLimits>,
}

impl CanvasMapping {
    /// Binds the model's declared resolution labels, preserving their wire spelling.
    pub fn with_resolution_tiers(
        mut self,
        path: impl Into<FieldPath>,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.resolution = Some((path.into(), labels.into_iter().map(Into::into).collect()));
        self
    }

    pub(crate) fn resolution_label<'a>(
        &'a self,
        resolution: &ResolutionTier,
    ) -> Result<&'a str, RathError> {
        let (_, labels) = self
            .resolution
            .as_ref()
            .ok_or_else(|| unsupported("translator does not support resolution tiers"))?;
        if labels.iter().any(|label| !ResolutionTier::valid(label)) {
            return Err(invalid("invalid resolution tier mapping"));
        }
        resolution.label(labels)
    }
    pub(crate) fn accepts_resolution_label(&self, label: &str) -> bool {
        self.resolution
            .as_ref()
            .is_some_and(|(_, labels)| labels.iter().any(|v| v == label))
    }
    pub(crate) fn accepts_ratio_label(&self, label: &str) -> bool {
        match &self.ratio {
            Some(RatioField::Presets { values, .. }) => values.iter().any(|(_, _, v)| v == label),
            Some(RatioField::Label(_)) => label.split_once(':').is_some_and(|(a, b)| {
                a.parse::<u32>().is_ok_and(|n| n > 0) && b.parse::<u32>().is_ok_and(|n| n > 0)
            }),
            None => false,
        }
    }
    pub(crate) fn ratio_value(&self, canvas: Canvas) -> Result<String, RathError> {
        let mut fields = InputFields::new(None, None)?;
        self.write(&mut fields, canvas)?;
        let path = match &self.ratio {
            Some(RatioField::Presets { path, .. } | RatioField::Label(path)) => path,
            None => return Err(unsupported("translator does not accept aspect ratio")),
        };
        path.read(&Value::Object(fields.finish()?))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| unsupported("translator does not accept aspect ratio"))
    }
    pub(crate) fn write_resolution(
        &self,
        fields: &mut InputFields,
        resolution: &ResolutionTier,
    ) -> Result<(), RathError> {
        let (path, labels) = self
            .resolution
            .as_ref()
            .ok_or_else(|| unsupported("translator does not support resolution tiers"))?;
        if labels.iter().any(|label| !ResolutionTier::valid(label)) {
            return Err(invalid("invalid resolution tier mapping"));
        }
        if self.native_exact(fields) {
            return Err(invalid(
                "resolution tier conflicts with native exact dimensions",
            ));
        }
        fields.insert_path(path, json!(resolution.label(labels)?))
    }

    fn native_exact(&self, fields: &InputFields) -> bool {
        match &self.exact {
            Some(ExactSizeField::Size { path, .. }) => fields.conflicts_with_native(path),
            Some(ExactSizeField::Dimensions { width, height }) => {
                fields.conflicts_with_native(width) || fields.conflicts_with_native(height)
            }
            Some(ExactSizeField::Presets { values }) => values.iter().any(|preset| {
                preset.fields.iter().any(|(path, _)| {
                    let ratio = self.ratio.as_ref().is_some_and(|ratio| match ratio {
                        RatioField::Label(ratio_path)
                        | RatioField::Presets {
                            path: ratio_path, ..
                        } => ratio_path == path,
                    });
                    let resolution = self
                        .resolution
                        .as_ref()
                        .is_some_and(|(resolution_path, _)| resolution_path == path);
                    !ratio && !resolution && fields.conflicts_with_native(path)
                })
            }),
            None => false,
        }
    }
    /// Restricts exact dimensions using reusable side, area, ratio and alignment constraints.
    pub fn with_exact_limits(mut self, limits: ExactCanvasLimits) -> Self {
        self.exact_limits = Some(limits);
        self
    }
    /// Accepts a width-to-height label.
    pub fn with_aspect_ratio(mut self, path: impl Into<FieldPath>) -> Self {
        self.ratio = Some(RatioField::Label(path.into()));
        self
    }
    /// Accepts explicitly mapped aspect-ratio presets.
    pub fn with_ratio_presets(
        mut self,
        path: impl Into<FieldPath>,
        values: impl IntoIterator<Item = (u32, u32, impl Into<String>)>,
    ) -> Self {
        self.ratio = Some(RatioField::Presets {
            path: path.into(),
            values: values
                .into_iter()
                .map(|(w, h, v)| (w, h, v.into()))
                .collect(),
        });
        self
    }
    /// Maps exact dimensions to a finite set of declared native field combinations.
    pub fn with_exact_presets(mut self, values: impl IntoIterator<Item = ExactSizePreset>) -> Self {
        self.exact = Some(ExactSizeField::Presets {
            values: values.into_iter().collect(),
        });
        self
    }
    /// Accepts exact dimensions in a single field.
    pub fn with_exact_size(mut self, path: impl Into<FieldPath>, encoding: SizeEncoding) -> Self {
        self.exact = Some(ExactSizeField::Size {
            path: path.into(),
            encoding,
        });
        self
    }
    /// Accepts separate numeric width and height fields.
    pub fn with_dimensions(
        mut self,
        width: impl Into<FieldPath>,
        height: impl Into<FieldPath>,
    ) -> Self {
        self.exact = Some(ExactSizeField::Dimensions {
            width: width.into(),
            height: height.into(),
        });
        self
    }

    pub(crate) fn write(&self, fields: &mut InputFields, canvas: Canvas) -> Result<(), RathError> {
        if let Canvas::Exact { width, height } = canvas {
            if let Some(limits) = &self.exact_limits {
                limits.check(width, height)?;
            }
            if self.ratio.as_ref().is_some_and(|ratio| match ratio {
                RatioField::Label(path) | RatioField::Presets { path, .. } => {
                    fields.conflicts_with_native(path)
                }
            }) {
                return Err(invalid("exact canvas conflicts with native aspect ratio"));
            }
            if self
                .resolution
                .as_ref()
                .is_some_and(|(path, _)| fields.conflicts_with_native(path))
            {
                return Err(invalid(
                    "exact canvas conflicts with native resolution tier",
                ));
            }
        } else if self.native_exact(fields) {
            return Err(invalid(
                "aspect ratio conflicts with native exact dimensions",
            ));
        }
        match canvas {
            Canvas::AspectRatio { width: 0, .. }
            | Canvas::AspectRatio { height: 0, .. }
            | Canvas::Exact { width: 0, .. }
            | Canvas::Exact { height: 0, .. } => Err(invalid("canvas dimensions must be positive")),
            Canvas::AspectRatio { width, height } => match &self.ratio {
                Some(RatioField::Label(path)) => {
                    let (mut divisor, mut remainder) = (width, height);
                    while remainder != 0 {
                        (divisor, remainder) = (remainder, divisor % remainder);
                    }
                    fields.insert_path(
                        path,
                        json!(format!("{}:{}", width / divisor, height / divisor)),
                    )
                }
                Some(RatioField::Presets { path, values }) => {
                    let equivalent =
                        |w, h| u64::from(width) * u64::from(h) == u64::from(height) * u64::from(w);
                    if values
                        .iter()
                        .any(|(w, h, v)| *w == 0 || *h == 0 || v.trim().is_empty())
                    {
                        return Err(invalid("invalid canvas ratio preset"));
                    }
                    let mut matches = values.iter().filter(|(w, h, _)| equivalent(*w, *h));
                    let (_, _, label) = matches
                        .next()
                        .ok_or_else(|| unsupported("unsupported canvas aspect ratio"))?;
                    if matches.next().is_some() {
                        return Err(invalid("ambiguous canvas ratio preset"));
                    }
                    fields.insert_path(path, json!(label))
                }
                None => Err(unsupported("translator does not support aspect ratio")),
            },
            Canvas::Exact { width, height } => match &self.exact {
                Some(ExactSizeField::Size { path, encoding }) => {
                    let value = match encoding {
                        SizeEncoding::TimesSeparated => json!(format!("{width}*{height}")),
                        SizeEncoding::XSeparated => json!(format!("{width}x{height}")),
                        SizeEncoding::Object => json!({"width":width,"height":height}),
                        SizeEncoding::Array => json!([width, height]),
                    };
                    fields.insert_path(path, value)
                }
                Some(ExactSizeField::Dimensions {
                    width: w,
                    height: h,
                }) => {
                    fields.insert_path(w, json!(width))?;
                    fields.insert_path(h, json!(height))
                }
                Some(ExactSizeField::Presets { values }) => {
                    let mut matches = values
                        .iter()
                        .filter(|v| v.width == width && v.height == height);
                    let selected = matches
                        .next()
                        .ok_or_else(|| unsupported("requested exact video dimensions"))?;
                    if matches.next().is_some() || selected.fields.is_empty() {
                        return Err(invalid("ambiguous or empty exact canvas preset"));
                    }
                    for (path, value) in &selected.fields {
                        fields.insert_path(path, value.clone())?;
                    }
                    Ok(())
                }
                None => Err(unsupported("translator cannot guarantee an exact canvas")),
            },
        }
    }
}

pub(crate) fn put(
    fields: &mut InputFields,
    path: Option<&FieldPath>,
    role: &str,
    value: Value,
) -> Result<(), RathError> {
    let path = path.ok_or_else(|| unsupported(format!("translator does not support {role}")))?;
    fields.insert_path(path, value)
}

/// Scalar or ordered URI-array representation shared by audio and video mappings.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReferenceField {
    Single(FieldPath),
    Ordered(FieldPath),
}

impl ReferenceField {
    pub(crate) fn path(&self) -> &FieldPath {
        match self {
            Self::Single(path) | Self::Ordered(path) => path,
        }
    }
    pub(crate) fn write(
        &self,
        fields: &mut InputFields,
        mut uris: Vec<String>,
    ) -> Result<(), RathError> {
        let value = match self {
            Self::Single(_) if uris.len() == 1 => json!(uris.remove(0)),
            Self::Single(_) => return Err(unsupported("this mapping accepts only one reference")),
            Self::Ordered(_) => json!(uris),
        };
        fields.insert_path(self.path(), value)
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) struct LanguageField {
    path: FieldPath,
    values: Option<Vec<(String, String)>>,
}
impl LanguageField {
    pub(crate) fn new(path: FieldPath) -> Self {
        Self { path, values: None }
    }
    pub(crate) fn mapped(
        path: FieldPath,
        values: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        Self {
            path,
            values: Some(
                values
                    .into_iter()
                    .map(|(a, b)| (a.into(), b.into()))
                    .collect(),
            ),
        }
    }
    pub(crate) fn write(&self, fields: &mut InputFields, language: &str) -> Result<(), RathError> {
        let value = if let Some(values) = &self.values {
            let mut matches = values.iter().filter(|(input, _)| input == language);
            let (_, value) = matches.next().ok_or_else(|| {
                unsupported(format!("language {language} is unsupported by the mapping"))
            })?;
            if matches.next().is_some() || value.trim().is_empty() {
                return Err(invalid("invalid or ambiguous language mapping"));
            }
            value
        } else {
            language
        };
        fields.insert_path(&self.path, json!(value))
    }
}

impl From<&String> for FieldPath {
    fn from(value: &String) -> Self {
        value.as_str().into()
    }
}

impl From<&String> for PromptField {
    fn from(value: &String) -> Self {
        value.as_str().into()
    }
}

impl From<&String> for DurationField {
    fn from(value: &String) -> Self {
        value.as_str().into()
    }
}
