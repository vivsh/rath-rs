//! Native collision checks for fal video settings; output controls are catalogue data.
use super::*;
use crate::catalog::VideoOutputMapping;
use crate::images::Canvas;
use crate::registry::InputFields;
use crate::video::VideoSettings;

pub(super) fn apply(
    output: &VideoOutputMapping,
    settings: &VideoSettings,
    fields: &mut Map<String, Value>,
) -> Result<(), RathError> {
    if settings.is_empty() {
        return Ok(());
    }
    for (used, key) in [
        (settings.duration_seconds().is_some(), "duration"),
        (settings.generate_audio().is_some(), "generate_audio"),
        (settings.canvas().is_some(), "aspect_ratio"),
        (
            matches!(settings.canvas(), Some(Canvas::Exact { .. }))
                || settings.resolution().is_some(),
            "resolution",
        ),
    ] {
        if used && fields.contains_key(key) {
            return Err(invalid(&format!(
                "portable video setting conflicts with native {key}"
            )));
        }
    }
    let native = Value::Object(std::mem::take(fields));
    let mut inputs = InputFields::new(Some(&native), None)?;
    output.apply(settings, &mut inputs)?;
    *fields = inputs.finish()?;
    output.check_rules(fields)
}
