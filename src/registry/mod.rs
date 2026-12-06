//! Application-owned factories for every capability.
mod erased;
mod provider;
mod routing;
mod url;
mod webhook;
pub use provider::{BuiltinProviderFactory, ProviderFactory};
pub use routing::ProviderRegistry;
pub use webhook::{WebhookBinding, WebhookVerifier};

pub(crate) mod prepare;
