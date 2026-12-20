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

/// Resolves a documented file field to an HTTP(S) URL or MIME-labelled inline recording.
pub(super) enum File<'a> {
    Url(&'a str),
    Inline { mime: &'a str, data: &'a str },
}

fn declared_mime(value: &Value) -> Result<Option<&str>, RathError> {
    let mut declared: Option<&str> = None;
    for name in ["content_type", "mime_type"] {
        if let Some(value) = value.get(name).filter(|value| !value.is_null()) {
            let mime = value
                .as_str()
                .ok_or_else(|| invalid("invalid media content type"))?;
            if declared.is_some_and(|previous| !previous.eq_ignore_ascii_case(mime)) {
                return Err(invalid("conflicting media content types"));
            }
            declared = Some(mime);
        }
    }
    Ok(declared)
}

pub(super) fn file<'a>(
    value: &'a Value,
    default_mime: &'static str,
    prefix: &str,
    api_key: &str,
) -> Result<File<'a>, RathError> {
    let mime = declared_mime(value)?;
    let location = match value {
        Value::String(url) => Some(url.as_str()),
        Value::Object(_) => value
            .get("url")
            .filter(|value| !value.is_null())
            .map(|value| value.as_str().ok_or_else(|| invalid("invalid media URL")))
            .transpose()?,
        _ => None,
    };
    if let Some(url) = location {
        if url.starts_with("data:") {
            let (detected, data) = crate::core::media::data_uri(url, prefix)
                .map_err(|cause| invalid("invalid inline media URL").with_source(cause))?;
            if mime.is_some_and(|mime| !mime.eq_ignore_ascii_case(detected)) {
                return Err(invalid("inline media URL disagrees with content type"));
            }
            return Ok(File::Inline {
                mime: detected,
                data,
            });
        }
        if (!api_key.is_empty() && url.contains(api_key)) || crate::core::media::url(url).is_err() {
            return Err(invalid("invalid or credential-bearing media URL"));
        }
        if let Some(mime) =
            mime.filter(|mime| !mime.eq_ignore_ascii_case("application/octet-stream"))
        {
            crate::core::media::validate_mime(mime, prefix).map_err(|cause| {
                invalid("incompatible hosted media content type").with_source(cause)
            })?;
        }
        return Ok(File::Url(url));
    }
    let data = value
        .get("base64")
        .or_else(|| value.get("data"))
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("missing media URL or encoded data"))?;
    let mime = mime.unwrap_or(default_mime);
    crate::core::media::validate_base64(mime, data, prefix)
        .map_err(|cause| invalid("invalid encoded media result").with_source(cause))?;
    Ok(File::Inline { mime, data })
}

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
