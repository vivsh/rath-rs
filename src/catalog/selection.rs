pub(crate) fn canonical_model<'a>(provider: &crate::Provider, model: &'a str) -> &'a str {
    if *provider == crate::Provider::Gemini {
        model.strip_prefix("models/").unwrap_or(model)
    } else {
        model
    }
}
