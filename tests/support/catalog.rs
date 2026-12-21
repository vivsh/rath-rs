//! Explicit compatibility registration for frozen 0.4.2 provider fixtures.
pub fn registry() -> rath::registry::ProviderRegistry {
    let registry = rath::registry::ProviderRegistry::with_builtins();
    #[cfg(feature = "builtin-catalog")]
    let registry = registry
        .with_catalog(&rath::catalog::ModelCatalog::builtin())
        .unwrap();
    registry
}

/// Rebinds a frozen baseline definition to a synthetic test route through the public catalogue.
#[cfg(feature = "builtin-catalog")]
#[allow(dead_code)]
pub trait FixtureBindings {
    fn with_fixture_model(self, target: &str, source: &str) -> Result<Self, rath::RathError>
    where
        Self: Sized;
}

#[cfg(feature = "builtin-catalog")]
impl FixtureBindings for rath::registry::ProviderRegistry {
    fn with_fixture_model(self, target: &str, source: &str) -> Result<Self, rath::RathError> {
        let builtin = rath::catalog::ModelCatalog::builtin();
        let entry = builtin
            .entries()
            .iter()
            .find(|entry| entry.url() == source)
            .ok_or_else(|| {
                rath::RathError::new(rath::ErrorKind::Validation, "unknown fixture model")
            })?;
        let mut catalog = rath::catalog::ModelCatalog::new();
        let mut target = rath::catalog::ModelEntry::new(target);
        for name in entry.translators() {
            catalog = catalog.with_translator(name, builtin.definitions()[name].clone())?;
            target = target.with_translator(name);
        }
        self.with_catalog(&catalog.with_model(target)?)
    }
}
