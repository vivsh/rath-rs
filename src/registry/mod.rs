//! Application-owned factories for every capability.
pub(crate) mod billing;
mod capability;
mod erased;
pub(crate) mod mapping;
mod media_upload;
pub(crate) mod prepare;
mod provider;
mod result;
mod routing;
pub use result::{FileCombination, FileEncoding, FileResult, TextResult};
pub(crate) mod translation;
mod url;
mod webhook;

pub use billing::BillingBackend;
pub use capability::ProviderFactory;
pub use mapping::{
    CanvasMapping, DurationEncoding, DurationField, ExactCanvasLimits, ExactSizePreset, FieldPath,
    PromptField, SizeEncoding,
};
pub use media_upload::MediaUploadBackend;
pub use provider::BuiltinProviderFactory;
pub use routing::ProviderRegistry;
pub use translation::{InputFields, Translator};
pub use webhook::{WebhookBinding, WebhookVerifier};

#[cfg(feature = "testing")]
pub(crate) use url::{parse_for as parse_mock_model, valid_registration_provider};

pub(crate) use url::pattern as catalogue_pattern;
