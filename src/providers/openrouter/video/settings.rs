//! Catalog-verified constraints for portable OpenRouter video generation.
use crate::images::Canvas;
use crate::video::{VideoData, VideoInput, VideoReference, VideoRequest};
use crate::{Provider, RathError};
use serde_json::{Value, json};

const VEO: &str = "google/veo-3.1";
const FAST: &str = "google/veo-3.1-fast";
const LITE: &str = "google/veo-3.1-lite";
const MISCHIEF: &str = "tbc/mischief-1";
const GROK: &str = "x-ai/grok-imagine-video-1.5-lite";
const SEED: &str = "bytedance/seedance-2.0";
const SEED25: &str = "bytedance/seedance-2.5";

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::OpenRouter, detail)
}

/// Validates the requested semantic role without reordering or downloading any media.
fn roles(model: &str, request: &VideoRequest) -> Result<(), RathError> {
    let references = request.standalone_references()?;
    match request.input() {
        VideoInput::ImageToVideo {
            end_image: Some(_), ..
        } if matches!(model, MISCHIEF | GROK) => Err(unsupported(
            "closing frame on this opening-frame-only model",
        )),
        VideoInput::TextToVideo if model == MISCHIEF => Err(unsupported(
            "text-only generation on a model requiring an opening frame",
        )),
        VideoInput::TextToVideo | VideoInput::ReferenceToVideo { .. } if !references.is_empty() => {
            if references
                .iter()
                .any(|r| matches!(r, VideoReference::Audio(_)))
            {
                return Err(unsupported("audio references for this model"));
            }
            if !matches!(model, SEED | SEED25) {
                return Err(unsupported("ordered visual references for this model"));
            }
            let images = references
                .iter()
                .filter(|r| matches!(r, VideoReference::Image(_)))
                .count();
            let (max_images, max_videos) = if model == SEED { (9, 3) } else { (30, 10) };
            if images > max_images || references.len() - images > max_videos {
                return Err(unsupported("requested visual reference count"));
            }
            if references
                .iter()
                .any(|r| matches!(r, VideoReference::Video(VideoData::Base64 { .. })))
            {
                return Err(unsupported(
                    "inline video guidance on this adapter; supply an HTTPS reference",
                ));
            }
            Ok(())
        }
        VideoInput::TextToVideo | VideoInput::ImageToVideo { .. } | VideoInput::Native { .. } => {
            Ok(())
        }
        _ => Err(unsupported("typed video operation")),
    }
}

/// Applies a verified output contract to an operation-local payload.
pub(super) fn apply(
    model: &str,
    request: &VideoRequest,
    fields: &mut Value,
) -> Result<(), RathError> {
    roles(model, request)?;
    let settings = request.settings();
    if settings.is_empty() {
        return Ok(());
    }
    if !matches!(model, VEO | FAST | LITE | MISCHIEF | GROK | SEED | SEED25) {
        return Err(unsupported("portable video settings for this model"));
    }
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
    if let Some(seconds) = settings.duration_seconds() {
        let valid = match model {
            MISCHIEF => matches!(seconds, 3 | 5),
            GROK => (1..=15).contains(&seconds),
            SEED => (4..=15).contains(&seconds),
            SEED25 => (4..=30).contains(&seconds),
            _ => matches!(seconds, 4 | 6 | 8),
        };
        if !valid {
            return Err(unsupported("requested video duration"));
        }
        fields["duration"] = json!(seconds);
    }
    if let Some(generate) = settings.generate_audio() {
        if model == MISCHIEF && generate {
            return Err(unsupported("generated audio on Mischief 1"));
        }
        if model != MISCHIEF {
            fields["generate_audio"] = json!(generate);
        }
    }
    if let Some(canvas) = settings.canvas() {
        apply_canvas(model, canvas, fields)?;
    }
    if let Some(resolution) = settings.resolution() {
        let labels: &[&str] = match model {
            MISCHIEF => &["480p", "720p"],
            GROK | SEED25 => &["480p", "720p", "1080p"],
            SEED => &["480p", "720p", "1080p", "4K"],
            LITE => &["720p", "1080p"],
            _ => &["720p", "1080p", "4K"],
        };
        fields["resolution"] = json!(resolution.label(labels)?);
    }
    if matches!(model, VEO | FAST | LITE)
        && fields
            .get("duration")
            .and_then(Value::as_u64)
            .is_some_and(|s| s != 8)
        && (matches!(
            fields.get("resolution").and_then(Value::as_str),
            Some("1080p" | "4K" | "4k")
        ) || matches!(
            fields.get("size").and_then(Value::as_str),
            Some("1920x1080" | "1080x1920" | "3840x2160" | "2160x3840")
        ))
    {
        return Err(unsupported("high-resolution Veo requires eight seconds"));
    }
    Ok(())
}

/// Uses only published size presets and aspect ratios instead of guessing from a resolution tier.
fn apply_canvas(model: &str, canvas: Canvas, fields: &mut Value) -> Result<(), RathError> {
    match canvas {
        Canvas::AspectRatio { .. } => {
            let ratios: &[&str] = match model {
                MISCHIEF => &["16:9"],
                GROK => &[
                    "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2",
                ],
                SEED => &["1:1", "3:4", "9:16", "4:3", "16:9", "21:9", "9:21"],
                SEED25 => &["16:9", "4:3", "1:1", "3:4", "9:16", "21:9"],
                _ => &["16:9", "9:16"],
            };
            fields["aspect_ratio"] = json!(
                canvas
                    .ratio_label(ratios)
                    .ok_or_else(|| unsupported("requested video aspect ratio"))?
            );
        }
        Canvas::Exact { width, height } => {
            let sizes: &[&str] = match model {
                MISCHIEF => &["854x480", "1280x720"],
                GROK => &[],
                SEED => &[
                    "480x480",
                    "480x640",
                    "480x854",
                    "640x480",
                    "854x480",
                    "1120x480",
                    "720x720",
                    "720x960",
                    "720x1280",
                    "720x1680",
                    "960x720",
                    "1280x720",
                    "1680x720",
                    "1080x1080",
                    "1080x1440",
                    "1080x1920",
                    "1440x1080",
                    "1920x1080",
                    "2520x1080",
                    "3840x2160",
                    "2160x3840",
                    "2160x2160",
                    "2880x2160",
                    "2160x2880",
                    "5040x2160",
                ],
                SEED25 => &[
                    "854x480",
                    "752x560",
                    "640x640",
                    "560x752",
                    "480x854",
                    "992x432",
                    "1280x720",
                    "1112x834",
                    "960x960",
                    "834x1112",
                    "720x1280",
                    "1470x630",
                    "1920x1080",
                    "1440x1080",
                    "1080x1080",
                    "1080x1440",
                    "1080x1920",
                    "2520x1080",
                ],
                LITE => &["1280x720", "720x1280", "1920x1080", "1080x1920"],
                _ => &[
                    "1280x720",
                    "720x1280",
                    "1920x1080",
                    "1080x1920",
                    "3840x2160",
                    "2160x3840",
                ],
            };
            let size = format!("{width}x{height}");
            if !sizes.contains(&size.as_str()) {
                return Err(unsupported("requested exact video dimensions"));
            }
            fields["size"] = json!(size);
        }
    }
    Ok(())
}
