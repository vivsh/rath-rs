//! Explicit WaveSpeed charge lookup by prediction ID.
use super::response::{job, valid_id};
use crate::core::error::{credential_cause, http};
use crate::{ErrorKind, Provider, ProviderCost, RathError};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use std::time::Duration;

const ENDPOINT: &str = "https://api.wavespeed.ai/api/v3/billings/search";
const OPERATION: &str = "generation billing lookup";

/// Uses a billing-authorized credential for one lookup, independent of the generation client.
pub(crate) async fn lookup(id: &str) -> Result<Option<ProviderCost>, RathError> {
    let key = std::env::var("WAVESPEED_BILLING_KEY").map_err(|cause| {
        invalid("cannot read WAVESPEED_BILLING_KEY for WaveSpeed billing")
            .with_source(credential_cause(&cause))
    })?;
    fetch(ENDPOINT, id, &key).await
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message).with_context(Provider::WaveSpeed, OPERATION)
}

/// Queries a single identified prediction and preserves precision from the raw JSON number.
async fn fetch(endpoint: &str, id: &str, key: &str) -> Result<Option<ProviderCost>, RathError> {
    if key.trim().is_empty() || !valid_id(id, &[key]) {
        return Err(invalid(
            "expected a billing credential and a valid WaveSpeed prediction ID",
        ));
    }
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|cause| http::transport(Provider::WaveSpeed, OPERATION, cause, &[key]))?;
    let request = http
        .post(endpoint)
        .bearer_auth(key)
        .json(&json!({"prediction_uuids":[id],"page":1,"page_size":3}));
    let reply = http::send(request, Provider::WaveSpeed, OPERATION, &[key]).await?;
    http::mapped_response_raw(
        reply,
        Provider::WaveSpeed,
        OPERATION,
        &[key],
        |json, wire| charge(job(&Provider::WaveSpeed, json)?, wire, id),
    )
    .await
}

#[derive(Deserialize)]
struct Reply<'a> {
    #[serde(borrow)]
    data: Page<'a>,
}

#[derive(Deserialize)]
struct Page<'a> {
    #[serde(borrow)]
    items: Vec<Entry<'a>>,
}

#[derive(Deserialize)]
struct Entry<'a> {
    billing_type: &'a str,
    #[serde(borrow)]
    price: &'a RawValue,
    order: Order<'a>,
    prediction: Prediction<'a>,
}

#[derive(Deserialize)]
struct Order<'a> {
    uuid: &'a str,
    state: &'a str,
}

#[derive(Deserialize)]
struct Prediction<'a> {
    uuid: &'a str,
    status: &'a str,
}

/// Computes the net charge only from a complete, single-order ledger for the requested prediction.
fn charge(data: Value, wire: &[u8], id: &str) -> Result<Option<ProviderCost>, RathError> {
    if data["has_more"] != false || data["page"].as_u64() != Some(1) {
        return Err(RathError::invalid(
            "expected a complete WaveSpeed billing page for one prediction",
            &data,
        ));
    }
    let rows: Reply<'_> = serde_json::from_slice(wire).map_err(|cause| {
        RathError::invalid("invalid WaveSpeed billing records", &data)
            .with_source(RathError::from_native_error(ErrorKind::Deserialize, &cause))
    })?;
    let [first, rest @ ..] = rows.data.items.as_slice() else {
        return Ok(None);
    };
    let invalid = || RathError::invalid("unmatched or ambiguous WaveSpeed billing records", &data);
    if first.order.uuid.is_empty()
        || rest.len() > 1
        || rows.data.items.iter().any(|row| {
            row.prediction.uuid != id
                || row.order.uuid != first.order.uuid
                || row.order.state != first.order.state
                || row.prediction.status != first.prediction.status
        })
    {
        return Err(invalid());
    }
    let amount = |entry: &Entry<'_>| {
        let amount = ProviderCost::new(entry.price.get(), "USD")
            .map_err(|cause| {
                RathError::invalid("invalid WaveSpeed billing price in USD", &data)
                    .with_source(cause)
            })?
            .amount();
        if amount.normalize().scale() > 6 {
            return Err(RathError::invalid(
                "WaveSpeed billing price exceeds microdollar precision",
                &data,
            ));
        }
        Ok(amount)
    };
    if first.order.state == "pre"
        || !matches!(
            first.prediction.status,
            "completed" | "failed" | "cancelled" | "timeout" | "deleted"
        )
    {
        return Ok(None);
    }
    let (deduct, refund) = match (first.billing_type, rest) {
        ("deduct", [])
            if first.order.state == "refunded" || first.prediction.status == "failed" =>
        {
            return Ok(None);
        }
        ("deduct", []) => (amount(first)?, Decimal::ZERO),
        ("deduct", [other]) if other.billing_type == "refund" => (amount(first)?, amount(other)?),
        ("refund", [other]) if other.billing_type == "deduct" => (amount(other)?, amount(first)?),
        _ => return Err(invalid()),
    };
    let net = deduct
        .checked_sub(refund)
        .filter(|amount| *amount >= Decimal::ZERO)
        .ok_or_else(invalid)?;
    ProviderCost::new(&net.to_string(), "USD").map(Some)
}

#[cfg(test)]
#[path = "tests/billing.rs"]
mod tests;
