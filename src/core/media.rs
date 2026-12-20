//! Operation-local media validation and data-URI encoding.
use crate::ErrorKind;
use crate::audio::generation::AudioData;
use crate::core::RathError;
use crate::images::ImageData;
use crate::video::VideoData;
use base64::{Engine, engine::general_purpose::STANDARD, read::DecoderReader};

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

/// Validates a remote input without downloading it or revealing signed query values.
pub(crate) fn url(value: &str) -> Result<reqwest::Url, RathError> {
    let url = reqwest::Url::parse(value).map_err(|_| invalid("invalid media/transport URL"))?;
    if value.trim() != value
        || !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid(
            "URL must be HTTP(S), without credentials or fragments",
        ));
    }
    Ok(url)
}

/// Checks a hosted URL or inline metadata without decoding the frame or building a data URI.
pub(crate) fn validate_image(value: &ImageData) -> Result<(), RathError> {
    match value {
        ImageData::Url { url: value } => url(value).map(drop),
        ImageData::Base64 { mime_type, data } => validate_inline(mime_type, data, "image/"),
    }
}

pub(crate) fn image(value: &ImageData) -> Result<String, RathError> {
    match value {
        ImageData::Url { url: value } => Ok(url(value)?.to_string()),
        ImageData::Base64 { mime_type, data } => inline(mime_type, data, "image/", false),
    }
}

pub(crate) fn video(value: &VideoData, validation_only: bool) -> Result<String, RathError> {
    match value {
        VideoData::Url { url: value } => location(value, validation_only),
        VideoData::Base64 { mime_type, data } => inline(mime_type, data, "video/", validation_only),
    }
}

/// Validates an audio URL or encodes nonempty audio as a data URI.
pub(crate) fn audio(value: &AudioData, validation_only: bool) -> Result<String, RathError> {
    match value {
        AudioData::Url { url: value } => location(value, validation_only),
        AudioData::Base64 { mime_type, data } => inline(mime_type, data, "audio/", validation_only),
        AudioData::Bytes { mime_type, data } => {
            if !crate::audio::voice::valid_audio_mime(mime_type) || data.is_empty() {
                return Err(invalid("invalid or empty inline audio"));
            }
            Ok(if validation_only {
                String::new()
            } else {
                format!("data:{mime_type};base64,{}", STANDARD.encode(data))
            })
        }
    }
}

fn location(value: &str, validation_only: bool) -> Result<String, RathError> {
    let parsed = url(value)?;
    Ok(if validation_only {
        String::new()
    } else {
        parsed.into()
    })
}

/// Checks the media category and parameter-free MIME syntax.
pub(crate) fn validate_mime(mime: &str, prefix: &str) -> Result<(), RathError> {
    let subtype = mime
        .get(..prefix.len())
        .filter(|category| category.eq_ignore_ascii_case(prefix))
        .map_or("", |_| &mime[prefix.len()..]);
    if subtype.is_empty()
        || !subtype
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
    {
        return Err(invalid("incompatible or malformed media MIME type"));
    }
    Ok(())
}

/// Checks the MIME category and presence of data without reading the encoded contents.
fn validate_inline(mime: &str, data: &str, prefix: &str) -> Result<(), RathError> {
    validate_mime(mime, prefix)?;
    if data.is_empty() {
        return Err(invalid("media must not be empty"));
    }
    Ok(())
}

/// Borrows and validates a MIME-labelled base64 data URI from a media result.
pub(crate) fn data_uri<'a>(value: &'a str, prefix: &str) -> Result<(&'a str, &'a str), RathError> {
    let (mime, data) = data_uri_parts(value, prefix)?;
    validate_base64(mime, data, prefix)?;
    Ok((mime, data))
}

/// Checks a data URI's MIME and nonempty payload before a caller decodes the bytes.
pub(crate) fn data_uri_parts<'a>(
    value: &'a str,
    prefix: &str,
) -> Result<(&'a str, &'a str), RathError> {
    let (mime, data) = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(";base64,"))
        .ok_or_else(|| invalid("expected a MIME-labelled base64 data URI"))?;
    validate_inline(mime, data, prefix)?;
    Ok((mime, data))
}

/// Validates the full base64 payload before building a data URI for submission.
fn inline(
    mime: &str,
    data: &str,
    prefix: &str,
    validation_only: bool,
) -> Result<String, RathError> {
    validate_base64(mime, data, prefix)?;
    Ok(if validation_only {
        String::new()
    } else {
        format!("data:{mime};base64,{data}")
    })
}

/// Validates MIME and complete base64 in bounded memory without constructing a data URI.
pub(crate) fn validate_base64(mime: &str, data: &str, prefix: &str) -> Result<(), RathError> {
    validate_inline(mime, data, prefix)?;
    let mut decoder = DecoderReader::new(data.as_bytes(), &STANDARD);
    std::io::copy(&mut decoder, &mut std::io::sink())
        .map_err(|_| invalid("invalid media base64"))?;
    Ok(())
}
