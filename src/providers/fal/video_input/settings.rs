//! fal route-specific mappings for portable video output requirements.
use super::*;
use crate::images::{Canvas, ResolutionTier};
use crate::video::VideoSettings;
use serde_json::json;

/// Rejects collisions before adding portable controls to the selected payload.
pub(super) fn apply(
    model: &str,
    settings: &VideoSettings,
    fields: &mut Map<String, Value>,
) -> Result<(), RathError> {
    if settings.is_empty() {
        return Ok(());
    }
    validate_collisions(settings, fields)?;
    if let Some(seconds) = settings.duration_seconds() {
        let value = match model {
            KLING_I2V | KLING_T2V if (3..=15).contains(&seconds) => json!(seconds.to_string()),
            SEED_FRAMES | SEED_REFS if (4..=30).contains(&seconds) => json!(seconds.to_string()),
            VEO_FRAMES | VEO_START if matches!(seconds, 4 | 6 | 8) => json!(format!("{seconds}s")),
            H3 if (1..=15).contains(&seconds)
                && (seconds >= 2 || !fields.contains_key("target_audio_url")) =>
            {
                json!(seconds)
            }
            LTX if (6..=20).contains(&seconds) && seconds.is_multiple_of(2) => json!(seconds),
            _ => return Err(unsupported("requested video duration on this route")),
        };
        fields.insert("duration".into(), value);
    }
    if let Some(generate) = settings.generate_audio() {
        if !matches!(
            model,
            KLING_I2V | KLING_T2V | SEED_FRAMES | SEED_REFS | VEO_FRAMES | VEO_START | LTX
        ) {
            return Err(unsupported("explicit generated audio on this route"));
        }
        fields.insert("generate_audio".into(), json!(generate));
    }
    if let Some(canvas) = settings.canvas() {
        apply_canvas(model, canvas, fields)?;
    }
    if let Some(resolution) = settings.resolution() {
        if fields.get("draft") == Some(&Value::Bool(true)) {
            return Err(invalid("resolution tier conflicts with draft mode"));
        }
        fields.insert(
            "resolution".into(),
            json!(resolution_label(model, resolution)?),
        );
    }
    if matches!(model, VEO_FRAMES | VEO_START)
        && matches!(
            fields.get("resolution").and_then(Value::as_str),
            Some("1080p" | "4k")
        )
        && fields.get("duration").is_some_and(|d| d != "8s")
    {
        return Err(unsupported("high-resolution Veo requires eight seconds"));
    }
    if model == LTX
        && fields
            .get("duration")
            .and_then(Value::as_u64)
            .is_some_and(|s| s > 10)
        && (matches!(
            fields.get("resolution").and_then(Value::as_str),
            Some("1440p" | "2160p")
        ) || matches!(fields.get("fps").and_then(Value::as_u64), Some(48 | 50)))
    {
        return Err(unsupported(
            "this LTX resolution or frame rate limits duration to ten seconds",
        ));
    }
    Ok(())
}

/// Checks native fields before a route maps portable controls.
fn validate_collisions(
    settings: &VideoSettings,
    fields: &Map<String, Value>,
) -> Result<(), RathError> {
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
    Ok(())
}

/// Applies the Wan contract using the effective native frame rate and interpolation settings.
pub(super) fn wan(
    settings: &VideoSettings,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    validate_collisions(settings, fields.native())?;
    if let Some(seconds) = settings.duration_seconds() {
        let count = wan_duration(fields.native(), seconds)?;
        fields.insert("num_frames", json!(count))?;
    }
    if settings.generate_audio().is_some() {
        return Err(unsupported("explicit generated audio on this route"));
    }
    if let Some(canvas) = settings.canvas() {
        let mut geometry = Map::new();
        apply_canvas(WAN_I2V, canvas, &mut geometry)?;
        fields.extend(geometry)?;
    }
    if let Some(resolution) = settings.resolution() {
        fields.insert("resolution", json!(resolution_label(WAN_I2V, resolution)?))?;
    }
    Ok(())
}

fn resolution_label(model: &str, resolution: &ResolutionTier) -> Result<&'static str, RathError> {
    let labels: &[&str] = match model {
        VEO_FRAMES | VEO_START => &["720p", "1080p", "4k"],
        LTX => &["720p", "1080p", "1440p", "2160p"],
        SEED_FRAMES | SEED_REFS => &["480p", "720p", "1080p", "4k"],
        H3 => &["480P", "768P", "1080P"],
        WAN_I2V => &["580p", "720p"],
        WAN_T2V => &["480p", "580p", "720p"],
        _ => return Err(unsupported("resolution tier on this video route")),
    };
    resolution.label(labels)
}

/// Wan counts both boundary frames. Keep the caller's cadence and interpolation policy.
fn wan_duration(fields: &Map<String, Value>, seconds: u32) -> Result<u64, RathError> {
    if fields.contains_key("num_frames") {
        return Err(invalid(
            "portable duration conflicts with native num_frames",
        ));
    }
    let fps = match fields.get("frames_per_second") {
        Some(value) => value
            .as_u64()
            .filter(|n| (4..=60).contains(n))
            .ok_or_else(|| invalid("Wan frames_per_second must be an integer between 4 and 60"))?,
        None => 24,
    };
    if fields.get("adjust_fps_for_interpolation") == Some(&json!(false))
        && fields.get("interpolator_model").and_then(Value::as_str) != Some("none")
        && fields
            .get("num_interpolated_frames")
            .is_some_and(|value| value.as_u64() != Some(0))
    {
        return Err(unsupported(
            "portable duration with playback-extending Wan interpolation",
        ));
    }
    let frames = u64::from(seconds) * fps + 1;
    if !(17..=161).contains(&frames) {
        return Err(unsupported("requested Wan duration at this frame rate"));
    }
    Ok(frames)
}

/// Maps only explicitly supported ratios and exact resolution/ratio pairs.
fn apply_canvas(
    model: &str,
    canvas: Canvas,
    fields: &mut Map<String, Value>,
) -> Result<(), RathError> {
    let ratio = match canvas {
        Canvas::AspectRatio { .. } => {
            let ratios: &[&str] = match model {
                KLING_T2V | WAN_I2V | WAN_T2V => &["16:9", "9:16", "1:1"],
                VEO_FRAMES | VEO_START | LTX => &["16:9", "9:16"],
                SEED_REFS => &["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                _ => &[],
            };
            canvas
                .ratio_label(ratios)
                .ok_or_else(|| unsupported("requested video aspect ratio on this route"))?
        }
        Canvas::Exact { width, height } => {
            if !matches!(model, VEO_FRAMES | VEO_START | LTX) {
                return Err(unsupported("exact video canvas on this route"));
            }
            let resolution = match (width.max(height), width.min(height)) {
                (1280, 720) => "720p",
                (1920, 1080) => "1080p",
                (2560, 1440) if model == LTX => "1440p",
                (3840, 2160) if model == LTX => "2160p",
                (3840, 2160) => "4k",
                _ => return Err(unsupported("requested exact video dimensions")),
            };
            fields.insert("resolution".into(), json!(resolution));
            if width > height { "16:9" } else { "9:16" }
        }
    };
    fields.insert("aspect_ratio".into(), json!(ratio));
    Ok(())
}
