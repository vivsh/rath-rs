//! Documented Veo generation controls and model/input constraints.
use super::{VideoInput, VideoRequest, media};
use crate::RathError;
use serde_json::Value;

/// Rejects unknown native fields instead of silently ignoring routing or generation controls.
pub(super) fn validate(
    mapping: &crate::catalog::NativeVideoMapping,
    value: &Value,
    request: &VideoRequest,
) -> Result<(), RathError> {
    let fields = value
        .as_object()
        .ok_or_else(|| media::invalid("Veo parameters must be an object"))?;
    for (key, value) in fields {
        let valid = match key.as_str() {
            "aspectRatio" => value
                .as_str()
                .is_some_and(|ratio| mapping.output.canvas.accepts_ratio_label(ratio)),
            "durationSeconds" => value.as_u64().is_some_and(|seconds| {
                mapping.output.duration.as_ref().is_some_and(|duration| {
                    let mut fields =
                        crate::registry::InputFields::new(None, None).expect("empty fields");
                    duration.write(&mut fields, seconds as f64, true).is_ok()
                })
            }),
            "sampleCount" => value.as_u64() == Some(1),
            "resolution" => value
                .as_str()
                .is_some_and(|label| mapping.output.canvas.accepts_resolution_label(label)),
            "personGeneration" => matches!(value.as_str(), Some("allow_all" | "allow_adult")),
            "negativePrompt" => value.is_string(),
            "enhancePrompt" => value.is_boolean(),
            _ => return Err(media::invalid(format!("unsupported Veo parameter {key}"))),
        };
        if !valid {
            return Err(media::invalid(format!("invalid Veo parameter {key}")));
        }
    }
    constraints(mapping, value, request)
}

/// Applies documented resolution/duration and image/person constraints without inferring region.
fn constraints(
    mapping: &crate::catalog::NativeVideoMapping,
    parameters: &Value,
    request: &VideoRequest,
) -> Result<(), RathError> {
    let fields = parameters
        .as_object()
        .ok_or_else(|| media::invalid("invalid Veo parameters"))?;
    mapping
        .output
        .check_rules(fields)
        .map_err(|error| media::invalid(error.message()))?;
    if (matches!(request.input(), VideoInput::ImageToVideo { .. })
        || !request.references().is_empty())
        && parameters["personGeneration"].as_str() == Some("allow_all")
    {
        return Err(media::invalid(
            "Veo image-to-video requires personGeneration allow_adult when specified",
        ));
    }
    Ok(())
}
