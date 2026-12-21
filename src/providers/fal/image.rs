//! Native fal image envelope using catalogue-owned geometry and limits.
use crate::catalog::NativeImageMapping;
use crate::images::{ImagePlan, ImageRequest};
use crate::registry::InputFields;
use crate::{ErrorKind, Provider, RathError};
use serde_json::{Value, json};

fn unsupported(detail: &str) -> RathError {
    RathError::unsupported(Provider::Fal, detail)
}

/// Evaluates portable controls before encoding any image URI.
pub(super) fn translate(
    profile: Option<&NativeImageMapping>,
    plan: &ImagePlan<'_>,
    fields: &mut InputFields,
) -> Result<(), RathError> {
    let (request, count) = plan.parts();
    let settings = request.settings();
    let masked = request.masked_edit().is_some();
    let portable = count != 0 || !settings.is_empty() || masked;
    if let Some(profile) = profile {
        validate(profile, request, count, fields, portable)?;
        if portable {
            profile.apply(settings, fields)?;
        }
    } else if portable {
        return Err(unsupported("no declared portable image mapping"));
    }
    if fields.validation_only() || matches!(plan, ImagePlan::Pending { .. }) {
        return Ok(());
    }
    if !request.prompt().is_empty() {
        fields.take_native("prompt");
        fields.insert("prompt", json!(request.prompt()))?;
    }
    if let Some(size) = request.size() {
        let key = profile
            .and_then(|profile| profile.legacy_size_field.as_deref())
            .unwrap_or("image_size");
        fields.take_native(key);
        fields.insert(key, json!(size))?;
    }
    if let Some((source, mask)) = request.masked_edit() {
        fields.insert("image_urls", json!([source.reference_uri()]))?;
        fields.insert("mask_url", json!(mask.reference_uri()))?;
    } else if !request.references().is_empty() {
        fields.insert(
            "image_urls",
            crate::images::translator::reference_list(request.references()),
        )?;
    }
    Ok(())
}

fn validate(
    profile: &NativeImageMapping,
    request: &ImageRequest,
    refs: usize,
    fields: &InputFields,
    portable: bool,
) -> Result<(), RathError> {
    let settings = request.settings();
    let masked = request.masked_edit().is_some();
    if portable && request.prompt().trim().is_empty() {
        return Err(RathError::new(
            ErrorKind::Validation,
            "portable image requests require a prompt",
        ));
    }
    for (specified, key) in [
        (refs > 0 || masked, "image_urls"),
        (masked, "mask_url"),
        (
            settings.count().is_some(),
            profile.count_field.as_deref().unwrap_or("num_images"),
        ),
        (
            settings.format().is_some(),
            profile.format_field.as_deref().unwrap_or("output_format"),
        ),
        (settings.resolution().is_some(), "resolution"),
        (settings.resolution().is_some(), "image_size"),
    ] {
        if specified && fields.conflicts_with_native(&key.into()) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("portable image input conflicts with native {key}"),
            ));
        }
    }
    if masked && (!profile.masked_edit || refs != 0) {
        return Err(unsupported(
            "selected image mapping does not allow masked editing with these references",
        ));
    }
    // Native image_urls remains a supported input when the caller supplies no typed references.
    let reference_count = if refs == 0 && !masked {
        match fields.get_native("image_urls") {
            Some(Value::Array(images)) => images.len(),
            Some(_) => {
                return Err(RathError::new(
                    ErrorKind::Validation,
                    "native image_urls must be an array",
                ));
            }
            None => 0,
        }
    } else {
        refs
    };
    profile.limits.check(request, reference_count)
}
