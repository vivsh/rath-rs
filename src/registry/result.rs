//! Reusable output projections applied to validated provider response objects.
use super::FieldPath;
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Selects text from a structured result or delegates to the provider's native decoder.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextResult {
    /// The transport's normal response shape.
    #[default]
    ProviderDefault,
    /// Text at this object field path.
    Field { field: FieldPath },
    /// Exactly one result object in an array, containing the requested text.
    SingleItemField { array: FieldPath, field: FieldPath },
}
impl TextResult {
    /// Reads text from a result object's field.
    pub fn field(field: impl Into<FieldPath>) -> Self {
        Self::Field {
            field: field.into(),
        }
    }
    /// Reads one structured output from an array, rejecting missing or multiple items.
    pub fn single_item_field(array: impl Into<FieldPath>, field: impl Into<FieldPath>) -> Self {
        Self::SingleItemField {
            array: array.into(),
            field: field.into(),
        }
    }
    /// Projects a declared text result; absence only means ProviderDefault.
    pub(crate) fn project<'a>(&self, raw: &'a Value) -> Result<Option<&'a str>, RathError> {
        let value = match self {
            Self::ProviderDefault => return Ok(None),
            Self::Field { field } => field.read(raw),
            Self::SingleItemField { array, field } => array
                .read(raw)
                .and_then(Value::as_array)
                .and_then(|items| match items.as_slice() {
                    [item] => field.read(item),
                    _ => None,
                }),
        };
        value.and_then(Value::as_str).map(Some).ok_or_else(|| {
            RathError::new(
                ErrorKind::InvalidResponse,
                "response does not match the declared text result projection",
            )
        })
    }
}

/// Accepted file representations in an explicitly declared result field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileEncoding {
    /// A hosted URL string.
    HostedUrl,
    /// An object containing a hosted URL and optional MIME metadata.
    HostedFile,
    /// A MIME-labelled base64 data URI.
    DataUri,
    /// An object containing encoded bytes and MIME metadata.
    Base64Object,
}
/// How plural and singular declared fields relate.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileCombination {
    /// Preserve every populated field in declared order.
    #[default]
    All,
    /// Require exactly one output.
    OneDeclared,
    /// Require plural outputs and check each populated singular preview.
    PreviewOfFirst,
}
/// Describes the file locations and representation in a model result.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FileResult {
    /// Use the transport's standard validated output shape.
    #[default]
    ProviderDefault,
    /// Explicit arrays and singular aliases relative to the provider result object.
    Fields {
        #[serde(default)]
        arrays: Vec<FieldPath>,
        #[serde(default)]
        singles: Vec<FieldPath>,
        #[serde(default)]
        combination: FileCombination,
        encodings: Vec<FileEncoding>,
        #[serde(default)]
        default_mime: Option<String>,
    },
}
impl FileResult {
    /// Selects one ordered array of hosted URLs.
    pub fn array(path: impl Into<FieldPath>) -> Self {
        Self::Fields {
            arrays: vec![path.into()],
            singles: vec![],
            combination: FileCombination::All,
            encodings: vec![FileEncoding::HostedUrl],
            default_mime: None,
        }
    }
    /// Selects a single hosted URL.
    pub fn single(path: impl Into<FieldPath>) -> Self {
        Self::Fields {
            arrays: vec![],
            singles: vec![path.into()],
            combination: FileCombination::OneDeclared,
            encodings: vec![FileEncoding::HostedUrl],
            default_mime: None,
        }
    }
    /// Accepts the explicitly supplied result representations.
    pub fn with_encodings(mut self, encodings: impl IntoIterator<Item = FileEncoding>) -> Self {
        if let Self::Fields {
            encodings: target, ..
        } = &mut self
        {
            *target = encodings.into_iter().collect();
        }
        self
    }
    /// Adds a singular result or preview field.
    pub fn with_alias(mut self, path: impl Into<FieldPath>) -> Self {
        if let Self::Fields { singles, .. } = &mut self {
            singles.push(path.into());
        }
        self
    }
    /// Declares whether aliases are independent results, exclusive, or previews.
    pub fn with_combination(mut self, value: FileCombination) -> Self {
        if let Self::Fields { combination, .. } = &mut self {
            *combination = value;
        }
        self
    }
    pub(crate) fn hosted_metadata<'a>(&self, raw: &'a Value, url: &str) -> Option<&'a Value> {
        let Self::Fields {
            arrays, singles, ..
        } = self
        else {
            return None;
        };
        let matches = |value: &&Value| value.get("url").and_then(Value::as_str) == Some(url);
        arrays
            .iter()
            .filter_map(|path| path.read(raw).and_then(Value::as_array))
            .flatten()
            .chain(singles.iter().filter_map(|path| path.read(raw)))
            .find(matches)
    }
    pub(crate) fn project<'a>(
        &'a self,
        raw: &'a Value,
        prefix: &str,
        mime: &'a str,
        secret: &str,
    ) -> Result<Option<Vec<crate::core::media::File<'a>>>, RathError> {
        use crate::core::media::{File, file};
        let Self::Fields {
            arrays,
            singles,
            combination,
            encodings,
            default_mime,
        } = self
        else {
            return Ok(None);
        };
        let invalid = |message| RathError::new(ErrorKind::InvalidResponse, message);
        let decode = |value: &'a Value| {
            let output = file(
                value,
                default_mime.as_deref().unwrap_or(mime),
                prefix,
                secret,
            )?;
            let representation = match &output {
                File::Url(_) if value.is_string() => FileEncoding::HostedUrl,
                File::Url(_) => FileEncoding::HostedFile,
                File::Inline { .. }
                    if value.is_string() || value.get("url").is_some_and(Value::is_string) =>
                {
                    FileEncoding::DataUri
                }
                File::Inline { .. } => FileEncoding::Base64Object,
            };
            if !encodings.contains(&representation) {
                return Err(invalid("media output uses an undeclared representation"));
            }
            Ok(output)
        };
        let mut outputs = Vec::new();
        for path in arrays {
            if let Some(value) = path.read(raw).filter(|value| !value.is_null()) {
                let items = value
                    .as_array()
                    .filter(|items| !items.is_empty())
                    .ok_or_else(|| invalid("invalid or empty declared media array"))?;
                for item in items {
                    outputs.push(decode(item)?);
                }
            }
        }
        if matches!(combination, FileCombination::PreviewOfFirst) && outputs.is_empty() {
            return Err(invalid("missing primary media output array"));
        }
        for path in singles {
            if let Some(value) = path.read(raw).filter(|value| !value.is_null()) {
                let output = decode(value)?;
                if matches!(combination, FileCombination::PreviewOfFirst) {
                    if outputs.first() != Some(&output) {
                        return Err(invalid("media preview differs from first output"));
                    }
                } else {
                    outputs.push(output);
                }
            }
        }
        if outputs.is_empty()
            || (matches!(combination, FileCombination::OneDeclared) && outputs.len() != 1)
        {
            return Err(invalid("unexpected declared media output count"));
        }
        Ok(Some(outputs))
    }
}
