//! Provider-bound cost lookup, independent of generation clients.
use super::ProviderRegistry;
use crate::{ErrorKind, GenerationMetadata, Provider, ProviderCost, RathError};
use std::{future::Future, pin::Pin};

/// Resolves a reported charge for one provider-owned request ID.
pub trait BillingBackend: Send + Sync {
    /// Returns the settled charge, or absence when the provider has not reported it.
    fn fetch(
        &self,
        request_id: &str,
    ) -> impl Future<Output = Result<Option<ProviderCost>, RathError>> + Send;
}

type Lookup<'a> =
    Pin<Box<dyn Future<Output = Result<Option<ProviderCost>, RathError>> + Send + 'a>>;
pub(super) trait ErasedBilling: Send + Sync {
    fn fetch<'a>(&'a self, id: &'a str) -> Lookup<'a>;
}
impl<B: BillingBackend> ErasedBilling for B {
    fn fetch<'a>(&'a self, id: &'a str) -> Lookup<'a> {
        Box::pin(BillingBackend::fetch(self, id))
    }
}

enum CostTarget<'a> {
    Reported(ProviderCost),
    Lookup(&'a Provider, &'a str),
    Missing,
}

fn target(metadata: &(impl GenerationMetadata + ?Sized)) -> CostTarget<'_> {
    if let Some(cost) = metadata.provider_cost() {
        return CostTarget::Reported(cost.clone());
    }
    match (metadata.provider(), metadata.provider_request_id()) {
        (Some(provider), Some(id)) => CostTarget::Lookup(provider, id),
        _ => CostTarget::Missing,
    }
}

fn builtin<'a>(provider: &Provider, id: &'a str) -> Lookup<'a> {
    match provider {
        Provider::Fal => Box::pin(crate::providers::fal::billing::lookup(id)),
        Provider::WaveSpeed => Box::pin(crate::providers::queued_media::billing::lookup(id)),
        _ => Box::pin(std::future::ready(Ok(None))),
    }
}

/// Existing standalone lookup uses the same normalized decision.
pub(crate) fn fetch_default(metadata: &(impl GenerationMetadata + ?Sized)) -> Lookup<'_> {
    match target(metadata) {
        CostTarget::Reported(cost) => Box::pin(std::future::ready(Ok(Some(cost)))),
        CostTarget::Lookup(provider, id) => builtin(provider, id),
        CostTarget::Missing => Box::pin(std::future::ready(Ok(None))),
    }
}

impl ProviderRegistry {
    /// Registers one explicit billing backend for a provider. Duplicate bindings fail.
    pub fn with_billing_backend(
        mut self,
        provider: Provider,
        backend: impl BillingBackend + 'static,
    ) -> Result<Self, RathError> {
        let scheme = provider.as_str();
        if !super::url::valid_registration_provider(&provider) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "invalid or reserved external billing provider",
            ));
        }
        if self.billing.contains_key(scheme) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("duplicate billing backend for {scheme}"),
            ));
        }
        self.billing.insert(scheme.into(), Box::new(backend));
        Ok(self)
    }

    /// Reads a reported charge or asks the selected billing backend to look it up.
    /// An empty registry never performs built-in billing requests.
    pub async fn fetch_provider_cost(
        &self,
        metadata: &(impl GenerationMetadata + ?Sized),
    ) -> Result<Option<ProviderCost>, RathError> {
        match target(metadata) {
            CostTarget::Reported(cost) => Ok(Some(cost)),
            CostTarget::Missing => Ok(None),
            CostTarget::Lookup(provider, id) => {
                if let Some(backend) = self.billing.get(provider.as_str()) {
                    return backend.fetch(id).await;
                }
                if self.builtins {
                    return builtin(provider, id).await;
                }
                if matches!(provider, Provider::Fal | Provider::WaveSpeed) {
                    return Err(RathError::unsupported(
                        provider.clone(),
                        "billing lookup in this registry",
                    ));
                }
                Ok(None)
            }
        }
    }
}
