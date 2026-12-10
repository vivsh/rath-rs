//! Explicit request-level charge lookup through fal's Billing Events API.
use crate::core::error::{credential_cause, http};
use crate::{ErrorKind, Provider, ProviderCost, RathError};
use serde_json::Value;
use std::time::Duration;

const ENDPOINT: &str = "https://api.fal.ai/v1/models/billing-events";
const OPERATION: &str = "generation billing lookup";

/// Resolves the caller's dedicated billing credential for one request, without retaining it.
pub(crate) async fn lookup(request_id: &str) -> Result<Option<ProviderCost>, RathError> {
    let key = std::env::var("FAL_BILLING_KEY").map_err(|error| {
        invalid("cannot read FAL_BILLING_KEY for fal Billing Events")
            .with_source(credential_cause(&error))
    })?;
    fetch(ENDPOINT, request_id, &key).await
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::Fal, OPERATION)
}

/// Restricts the query to one literal fal request ID. The production URL is independent
/// of the generation endpoint and the response, so neither can redirect billing credentials.
async fn fetch(
    endpoint: &str,
    request_id: &str,
    key: &str,
) -> Result<Option<ProviderCost>, RathError> {
    if key.trim().is_empty() {
        return Err(invalid("FAL_BILLING_KEY is empty"));
    }
    if request_id.is_empty()
        || !request_id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        return Err(invalid(
            "expected one fal request ID for the billing lookup",
        ));
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|error| http::transport(Provider::Fal, OPERATION, error, &[key]))?;
    let request = client
        .get(format!("{endpoint}?request_id={request_id}&limit=2"))
        .header("Authorization", format!("Key {key}"));
    let response = http::send(request, Provider::Fal, OPERATION, &[key]).await?;
    http::decode_success(response, Provider::Fal, OPERATION, &[key], |raw, wire| {
        charge(&raw, wire, request_id)
    })
    .await
}

/// Accepts a unique matching billing event. A partial or ambiguous page cannot prove the total.
fn charge(raw: &Value, wire: &[u8], request_id: &str) -> Result<Option<ProviderCost>, RathError> {
    if raw["has_more"].as_bool() != Some(false) || raw.get("next_cursor") != Some(&Value::Null) {
        return Err(RathError::invalid(
            "expected a complete fal billing page for one request ID",
            raw,
        ));
    }
    let events = raw["billing_events"]
        .as_array()
        .ok_or_else(|| RathError::invalid("missing fal billing_events array", raw))?;
    match events.as_slice() {
        [] => return Ok(None),
        [event] if event["request_id"].as_str() == Some(request_id) => {}
        _ => {
            return Err(RathError::invalid(
                "expected one matching fal billing event",
                raw,
            ));
        }
    };
    #[derive(serde::Deserialize)]
    struct Event<'a> {
        #[serde(borrow)]
        cost_total: &'a serde_json::value::RawValue,
    }
    #[derive(serde::Deserialize)]
    struct Page<'a> {
        #[serde(borrow)]
        billing_events: [Event<'a>; 1],
    }
    let page: Page = serde_json::from_slice(wire).map_err(|cause| {
        RathError::invalid("missing or invalid fal billing event cost_total", raw)
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
    })?;
    ProviderCost::new(page.billing_events[0].cost_total.get(), "USD")
        .map(Some)
        .map_err(|error| {
            RathError::invalid("invalid fal billing event cost_total in USD", raw)
                .with_source(error)
        })
}

#[cfg(test)]
#[path = "tests/billing.rs"]
mod tests;
