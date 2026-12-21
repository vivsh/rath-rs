//! Fal file results may carry a hosted URL, an inline data URI, or explicit base64 fields.
use crate::{ErrorKind, RathError};
use serde_json::Value;

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::InvalidResponse, message)
}

/// Reads every declared file without silently dropping malformed entries.
/// Null optional aliases are treated as absence; every populated field is checked.
pub(super) fn files<T>(
    raw: &Value,
    plural: &str,
    singular: &[&str],
    mut decode: impl FnMut(&Value) -> Result<T, RathError>,
) -> Result<Vec<T>, RathError> {
    let mut outputs = Vec::new();
    if let Some(value) = raw.get(plural).filter(|value| !value.is_null()) {
        let items = value
            .as_array()
            .ok_or_else(|| invalid("invalid media output array"))?;
        for item in items {
            outputs.push(decode(item)?);
        }
    }
    for field in singular {
        if let Some(value) = raw.get(field).filter(|value| !value.is_null()) {
            outputs.push(decode(value)?);
        }
    }
    if outputs.is_empty() {
        return Err(invalid("missing media output"));
    }
    Ok(outputs)
}

pub(super) use crate::core::media::{File, file};

pub(super) fn audio_fields(raw: &Value) -> impl Iterator<Item = (&'static str, &Value)> {
    ["audio", "audio_file", "audio_url"]
        .into_iter()
        .filter_map(|field| {
            raw.get(field)
                .filter(|value| !value.is_null())
                .map(|value| (field, value))
        })
}

/// Identifies the primary audio file for a registered model. These field names are documented
/// by standard Fal audio endpoints, Stable Audio Open, DeepFilterNet and F5.
pub(super) fn audio_field(raw: &Value, custom: bool) -> Result<&Value, RathError> {
    if !custom {
        return raw
            .get("audio")
            .ok_or_else(|| RathError::invalid("missing audio.url", raw));
    }
    let mut files = audio_fields(raw);
    let (_, file) = files
        .next()
        .ok_or_else(|| RathError::invalid("missing audio file", raw))?;
    if files.next().is_some() {
        return Err(RathError::invalid(
            "ambiguous primary audio file fields",
            raw,
        ));
    }
    Ok(file)
}
