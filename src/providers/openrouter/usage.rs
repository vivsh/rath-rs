//! Exact USD charges from the original JSON of an OpenRouter response or usage frame.
use crate::{ErrorKind, ProviderCost, RathError};
use serde::Deserialize;
use serde_json::value::RawValue;

#[derive(Deserialize)]
struct Report<'a> {
    #[serde(borrow)]
    usage: Option<Usage<'a>>,
}

#[derive(Deserialize)]
struct Usage<'a> {
    #[serde(borrow)]
    cost: Option<&'a RawValue>,
}

fn invalid(cause: serde_json::Error) -> RathError {
    RathError::new(
        ErrorKind::InvalidResponse,
        "invalid OpenRouter usage.cost envelope",
    )
    .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
}

impl Usage<'_> {
    fn cost(self) -> Result<Option<ProviderCost>, RathError> {
        self.cost
            .map(|number| {
                ProviderCost::new(number.get(), "USD").map_err(|cause| {
                    RathError::new(
                        ErrorKind::InvalidResponse,
                        "invalid OpenRouter usage.cost: expected an exact nonnegative USD amount",
                    )
                    .with_source(cause)
                })
            })
            .transpose()
    }
}

/// Each non-null usage object replaces the previous one, including an object with no charge.
pub(super) fn update_cost(wire: &[u8], cost: &mut Option<ProviderCost>) -> Result<(), RathError> {
    if let Some(usage) = serde_json::from_slice::<Report>(wire)
        .map_err(invalid)?
        .usage
    {
        *cost = usage.cost()?;
    }
    Ok(())
}

/// Reads a top-level usage report directly from the response body.
pub(super) fn cost(wire: &[u8]) -> Result<Option<ProviderCost>, RathError> {
    let mut cost = None;
    update_cost(wire, &mut cost)?;
    Ok(cost)
}

/// Reads the usage report inside the authenticated webhook's data object.
pub(super) fn webhook_cost(wire: &[u8]) -> Result<Option<ProviderCost>, RathError> {
    #[derive(Deserialize)]
    struct Event<'a> {
        #[serde(borrow)]
        data: Report<'a>,
    }
    serde_json::from_slice::<Event>(wire)
        .map_err(invalid)?
        .data
        .usage
        .map(Usage::cost)
        .transpose()
        .map(Option::flatten)
}
