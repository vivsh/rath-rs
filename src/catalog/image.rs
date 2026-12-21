//! Compatibility profile for native image envelopes.
use crate::images::{ImageLimits, ImageSettings};
use crate::registry::{CanvasMapping, InputFields};
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Portable image controls expressed in the native image envelope.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeImageMapping {
    /// Allowed references, output counts and image formats.
    pub limits: ImageLimits,
    /// Geometry and resolution field mappings.
    pub canvas: CanvasMapping,
    /// Supports a binary mask with a single source image.
    pub masked_edit: bool,
    /// Native output count field; absent for endpoints with a fixed count.
    pub count_field: Option<String>,
    /// Native output encoding field.
    pub format_field: Option<String>,
    /// Custom wire spelling for output formats.
    pub format_aliases: Vec<(crate::images::ImageFormat, String)>,
    /// Native field for a legacy explicit size.
    pub legacy_size_field: Option<String>,
    /// Default native resolution when no other geometry has been supplied.
    pub default_resolution: Option<String>,
}

impl NativeImageMapping {
    // Flat native envelopes share geometry, count and encoding semantics.
    pub(crate) fn apply(
        &self,
        settings: &ImageSettings,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        if let Some(canvas) = settings.canvas() {
            self.canvas.write(fields, canvas)?;
        }
        if let Some(resolution) = settings.resolution() {
            self.canvas.write_resolution(fields, resolution)?;
        }
        if let Some(count) = settings.count() {
            if let Some(field) = &self.count_field {
                fields.insert(field, json!(count))?;
            } else if self.limits.max_count != Some(1) || count != 1 {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "image output count is not selectable in this mapping",
                ));
            }
        }
        if let Some(format) = settings.format() {
            if let Some(field) = &self.format_field {
                let encoded = self
                    .format_aliases
                    .iter()
                    .find(|(encoding, _)| *encoding == format)
                    .map(|(_, label)| json!(label))
                    .unwrap_or_else(|| json!(format));
                fields.insert(field, encoded)?;
            } else if self.limits.formats.as_slice() != [format] {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "image output format is not selectable in this mapping",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn validate_for(
        &self,
        preset: super::ProtocolPreset,
    ) -> Result<(), crate::RathError> {
        use super::ProtocolPreset::*;
        let invalid = |detail| super::presets::invalid_profile(preset, detail);
        if self.masked_edit && preset != FalImage {
            return Err(invalid(
                "masked editing is unsupported by this image protocol",
            ));
        }
        if self
            .limits
            .max_references
            .is_some_and(|max| self.limits.min_references > max)
        {
            return Err(invalid("image reference limits are contradictory"));
        }
        if self.limits.max_count == Some(0) {
            return Err(invalid("image output count must be positive"));
        }
        if self.count_field.is_none() && self.limits.max_count.is_some_and(|count| count > 1) {
            return Err(invalid(
                "multiple requested images require an output count field",
            ));
        }
        if self.format_field.is_none() && self.limits.formats.len() > 1 {
            return Err(invalid(
                "multiple output image formats require a format field",
            ));
        }
        for (index, (format, label)) in self.format_aliases.iter().enumerate() {
            if label.trim().is_empty()
                || self.format_aliases[..index]
                    .iter()
                    .any(|(previous, _)| previous == format)
            {
                return Err(invalid("image format aliases must be nonempty and unique"));
            }
        }
        if matches!(preset, WaveSpeedImage | KreaImage | ReplicateImage)
            && (self.limits.min_references > 0
                || self.limits.max_references.is_some_and(|count| count > 0))
        {
            return Err(invalid(
                "this image protocol does not support typed references",
            ));
        }
        if preset == GeminiImage
            && (self.limits.max_count.is_some_and(|count| count > 1)
                || self.count_field.is_some()
                || self.format_field.is_some()
                || !self.format_aliases.is_empty()
                || self.legacy_size_field.is_some()
                || self.default_resolution.is_some()
                || !self.limits.formats.is_empty())
        {
            return Err(invalid(
                "Gemini generateContent image protocol does not support selectable counts, encodings or legacy sizes",
            ));
        }
        for field in [
            &self.count_field,
            &self.format_field,
            &self.legacy_size_field,
            &self.default_resolution,
        ] {
            if field.as_ref().is_some_and(|field| field.trim().is_empty()) {
                return Err(invalid("image fields and defaults must not be empty"));
            }
        }
        if !self.format_aliases.is_empty() && self.format_field.is_none() {
            return Err(invalid("image format aliases require a format field"));
        }
        if matches!(preset, FalImage | OpenRouterImage) && self.default_resolution.is_some() {
            return Err(invalid(
                "default native resolution is unsupported by this image protocol",
            ));
        }
        Ok(())
    }
}
