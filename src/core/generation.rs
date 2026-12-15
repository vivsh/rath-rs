//! Common evidence returned by a completed provider call.
use crate::{ErrorKind, Provider, RathError, TokenUsage};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};
use std::future::Future;
use std::pin::Pin;

/// Provider-reported charge for the entire generation, including all returned artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderCost {
    #[serde(serialize_with = "rust_decimal::serde::str::serialize")]
    amount: Decimal,
    currency: String,
}

impl ProviderCost {
    /// Parses a nonnegative exact decimal and an ASCII three-letter currency code.
    /// Returns a validation error for invalid or unrepresentable amounts.
    pub fn new(amount: &str, currency: &str) -> Result<Self, RathError> {
        if currency.len() != 3 || !currency.bytes().all(|c| c.is_ascii_alphabetic()) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "expected a three-letter currency code",
            ));
        }
        let invalid = || {
            RathError::new(
                ErrorKind::Validation,
                "expected an exact nonnegative decimal amount",
            )
        };
        let (base, exponent) = amount
            .split_once(['e', 'E'])
            .map_or((amount, None), |(base, exp)| (base, Some(exp)));
        if !base
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        {
            return Err(invalid());
        }
        let mut value = Decimal::from_str_exact(base).map_err(|_| invalid())?;
        if value < Decimal::ZERO {
            return Err(invalid());
        }
        if exponent.is_some() {
            // Validate the significand above because from_scientific alone permits rounding it.
            value = Decimal::from_scientific(amount).map_err(|_| invalid())?;
        }
        Ok(Self {
            amount: value,
            currency: currency.to_ascii_uppercase(),
        })
    }

    /// Returns the exact amount in the reported currency.
    pub fn amount(&self) -> Decimal {
        self.amount
    }

    /// Returns the uppercase currency code.
    pub fn currency(&self) -> &str {
        &self.currency
    }
}

impl<'de> Deserialize<'de> for ProviderCost {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            amount: String,
            currency: String,
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(&wire.amount, &wire.currency).map_err(serde::de::Error::custom)
    }
}

/// Read-only metadata shared by completed language, embedding, image, video and audio results.
pub trait GenerationMetadata {
    /// Rath provider that handled the call, when known.
    fn provider(&self) -> Option<&Provider>;
    /// Model identifier echoed by the provider.
    fn provider_model(&self) -> Option<&str>;
    /// Correlation identifier reported for the provider request.
    fn provider_request_id(&self) -> Option<&str>;
    /// Provider-reported input and output token counts, when available.
    fn token_usage(&self) -> Option<TokenUsage>;
    /// Total reported charge. An explicit zero is present and an unreported charge is absent.
    fn provider_cost(&self) -> Option<&ProviderCost>;

    /// Returns the reported cost, or fetches the charge for an identified fal or WaveSpeed generation.
    /// fal uses `FAL_BILLING_KEY` in the provider's default 24-hour window. WaveSpeed uses
    /// `WAVESPEED_BILLING_KEY` to look up settled billing records by prediction ID.
    /// No matching charge yields `Ok(None)`. Credential, HTTP, and invalid billing responses
    /// return errors. Each lookup leaves this response untouched.
    fn fetch_provider_cost(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Option<ProviderCost>, RathError>> + Send + '_>> {
        if let Some(cost) = self.provider_cost() {
            return Box::pin(std::future::ready(Ok(Some(cost.clone()))));
        }
        if self.provider() == Some(&Provider::Fal)
            && let Some(id) = self.provider_request_id()
        {
            return Box::pin(crate::providers::fal::billing::lookup(id));
        }
        if self.provider() == Some(&Provider::WaveSpeed)
            && let Some(id) = self.provider_request_id()
        {
            return Box::pin(crate::providers::queued_media::billing::lookup(id));
        }
        Box::pin(std::future::ready(Ok(None)))
    }
}

/// Internal HTTP completion hook for attaching a sanitized correlation ID.
pub(crate) trait HttpGeneration {
    fn set_request_id(&mut self, id: String);
}

macro_rules! generation_metadata {
    ($ty:ty, |$response:ident| $provider:expr) => {
        impl HttpGeneration for $ty {
            fn set_request_id(&mut self, id: String) {
                self.provider_request_id = Some(id);
            }
        }

        impl GenerationMetadata for $ty {
            fn provider(&self) -> Option<&Provider> {
                let $response = self;
                $provider
            }
            fn provider_model(&self) -> Option<&str> {
                self.provider_model.as_deref()
            }
            fn provider_request_id(&self) -> Option<&str> {
                self.provider_request_id.as_deref()
            }
            fn token_usage(&self) -> Option<TokenUsage> {
                self.usage
            }
            fn provider_cost(&self) -> Option<&ProviderCost> {
                self.provider_cost.as_ref()
            }
        }

        impl $ty {
            /// Records the correlation ID supplied by the provider.
            pub fn with_provider_request_id(mut self, id: impl Into<String>) -> Self {
                self.provider_request_id = Some(id.into());
                self
            }
            /// Records the charge supplied by the provider for the whole result.
            pub fn with_provider_cost(mut self, cost: ProviderCost) -> Self {
                self.provider_cost = Some(cost);
                self
            }
        }
    };
}

generation_metadata!(crate::llm::LlmResponse, |r| Some(&r.provider));
generation_metadata!(crate::embeddings::EmbedResponse, |r| Some(&r.provider));

macro_rules! media_metadata {
    ($($ty:ty),+) => {$(
        generation_metadata!($ty, |r| r.provider.as_ref());
        impl $ty {
            /// Records the Rath provider that handled the request.
            pub fn with_provider(mut self, provider: Provider) -> Self {
                self.provider = Some(provider);
                self
            }
            /// Records the model identifier echoed by the provider.
            pub fn with_provider_model(mut self, model: impl Into<String>) -> Self {
                self.provider_model = Some(model.into());
                self
            }
            /// Records token usage reported for the request.
            pub fn with_usage(mut self, usage: TokenUsage) -> Self {
                self.usage = Some(usage);
                self
            }
        }
    )+};
}

media_metadata!(
    crate::images::ImageResponse,
    crate::video::VideoResponse,
    crate::audio::generation::AudioResponse,
    crate::audio::stt::SttResponse,
    crate::audio::tts::TtsResponse,
    crate::audio::voice_design::VoiceDesignResponse
);
