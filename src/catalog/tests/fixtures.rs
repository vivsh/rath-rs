#[cfg(test)]
pub(crate) fn fixture_url(raw: &str) -> Result<crate::ModelUrl, crate::RathError> {
    let mut url = crate::ModelUrl::parse(raw)?;
    #[cfg(feature = "builtin-catalog")]
    {
        let model = super::canonical_model(url.provider(), url.model());
        let catalog = super::ModelCatalog::builtin_for(raw);
        url.protocol_binding = catalog
            .entries()
            .iter()
            .flat_map(|entry| entry.translators())
            .find_map(|name| match &catalog.definitions()[name] {
                super::TranslatorDefinition::Preset(binding) => {
                    Some(std::sync::Arc::from(binding.clone()))
                }
                _ => None,
            })
            .or_else(|| {
                if let Some(super::TranslatorDefinition::Preset(binding)) =
                    super::ModelCatalog::builtin().definitions().get(model)
                {
                    return Some(std::sync::Arc::from(binding.clone()));
                }
                super::builtin::BINDINGS
                    .iter()
                    .find_map(|(locator, preset)| {
                        let (scheme, path) = locator.split_once(":///")?;
                        (scheme == url.provider.as_str()
                            && (path == model || preset.key() == model))
                            .then(|| std::sync::Arc::new(super::builtin::binding(*preset)))
                    })
            });
    }
    Ok(url)
}

#[cfg(test)]
pub(crate) fn fixture_contract(model: &str) -> &str {
    #[cfg(feature = "builtin-catalog")]
    if let Some((_, preset)) = super::builtin::BINDINGS.iter().find(|(url, _)| {
        url.split_once(":///")
            .is_some_and(|(_, path)| path == model)
    }) {
        return preset.key();
    }
    model
}

#[cfg(test)]
pub(crate) fn fixture_llm_policy(model: &str) -> Option<std::sync::Arc<crate::llm::LlmTranslator>> {
    #[cfg(feature = "builtin-catalog")]
    {
        let catalog = super::ModelCatalog::builtin();
        let model = super::canonical_model(&crate::Provider::Gemini, model);
        for rule in catalog.rules() {
            if rule.pattern().starts_with("gemini:///")
                && rule.guard().is_some_and(|guard| guard.matches(model))
                && let Some(super::TranslatorDefinition::Llm(policy)) =
                    catalog.definitions().get(rule.translator())
            {
                return Some(std::sync::Arc::new(policy.clone()));
            }
        }
    }
    None
}
