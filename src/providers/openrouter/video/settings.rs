//! Native OpenRouter video controls expressed by the selected catalogue mapping.
use crate::catalog::{ClosingFrame, NativeVideoMapping, VideoRoles};
use crate::images::Canvas;
use crate::registry::InputFields;
use crate::video::{VideoData, VideoReference, VideoRequest};
use crate::{Provider, RathError};
use serde_json::Value;

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::OpenRouter, detail)
}

/// Validates typed roles and writes requested output settings into the existing envelope.
pub(super) fn apply(
    profile: Option<&NativeVideoMapping>,
    request: &VideoRequest,
    fields: &mut Value,
) -> Result<(), RathError> {
    let default_roles = VideoRoles {
        text: true,
        frames: Some(ClosingFrame::Optional),
        ..Default::default()
    };
    let roles = profile.map_or(&default_roles, |p| &p.roles);
    roles.check(request)?;
    if request
        .standalone_references()?
        .iter()
        .any(|r| matches!(r, VideoReference::Video(VideoData::Base64 { .. })))
    {
        return Err(unsupported(
            "inline video guidance on this adapter; supply an HTTPS reference",
        ));
    }
    let settings = request.settings();
    if settings.is_empty() {
        return Ok(());
    }
    let profile = profile.ok_or_else(|| unsupported("portable video settings for this model"))?;
    for (used, key) in [
        (settings.duration_seconds().is_some(), "duration"),
        (settings.generate_audio().is_some(), "generate_audio"),
        (settings.canvas().is_some(), "aspect_ratio"),
        (
            settings.canvas().is_some() || settings.resolution().is_some(),
            "size",
        ),
        (
            matches!(settings.canvas(), Some(Canvas::Exact { .. }))
                || settings.resolution().is_some(),
            "resolution",
        ),
    ] {
        if used && fields.get(key).is_some() {
            return Err(super::request::invalid(&format!(
                "portable video setting conflicts with native {key}"
            )));
        }
    }
    let mut inputs = InputFields::new(Some(fields), None)?;
    profile.output.apply(settings, &mut inputs)?;
    let result = inputs.finish()?;
    profile.output.check_rules(&result)?;
    *fields = Value::Object(result);
    Ok(())
}
