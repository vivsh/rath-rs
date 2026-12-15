//! One dynamically dispatched constructor per explicitly bound capability.
use super::ProviderFactory;
use crate::{ModelUrl, RathError};
use std::future::Future;
use std::pin::Pin;
type ErasedFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub(super) type Factories<O, C> = std::collections::BTreeMap<String, Box<dyn ErasedFactory<O, C>>>;

pub(super) trait ErasedFactory<O, C>: Send + Sync {
    fn accepts_translators(&self) -> bool;
    fn create<'a>(
        &'a self,
        url: &'a ModelUrl,
        options: O,
    ) -> ErasedFuture<'a, Result<C, RathError>>;
}

impl<O: 'static, C, F: ProviderFactory<O, Client = C>> ErasedFactory<O, C> for F {
    fn accepts_translators(&self) -> bool {
        F::ACCEPTS_TRANSLATORS
    }
    /// Boxes the selected factory future once at the dynamic dispatch boundary.
    fn create<'a>(
        &'a self,
        url: &'a ModelUrl,
        options: O,
    ) -> ErasedFuture<'a, Result<C, RathError>> {
        Box::pin(ProviderFactory::create(self, url, options))
    }
}
