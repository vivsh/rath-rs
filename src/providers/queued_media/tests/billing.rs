use super::{Provider, ProviderCost, charge, fetch, job};
use crate::ErrorKind;
use crate::providers::fal::tests::http as http_fixture;
use serde_json::{Value, json};

const ID: &str = "this-prediction";

fn record(kind: &str, price: &str, state: &str, status: &str) -> String {
    format!(
        r#"{{"billing_type":"{kind}","price":{price},"order":{{"uuid":"order-1","state":"{state}"}},"prediction":{{"uuid":"{ID}","status":"{status}"}}}}"#
    )
}

fn page(records: &[String]) -> String {
    format!(
        r#"{{"code":200,"data":{{"page":1,"has_more":false,"items":[{}]}}}}"#,
        records.join(",")
    )
}

fn decode(wire: &str) -> Result<Option<ProviderCost>, crate::RathError> {
    let data = job(&Provider::WaveSpeed, serde_json::from_str(wire).unwrap()).unwrap();
    charge(data, wire.as_bytes(), ID)
}

/// Verifies request auth, exact filtering, and parsing USD from the raw numeric token.
#[tokio::test]
async fn exact_charge_through_billing_api() {
    let wire = page(&[record(
        "deduct",
        "123456789012345.123456",
        "paid",
        "completed",
    )]);
    let (base, requests) = http_fixture::serve(vec![(200, "application/json", wire)]);
    let cost = fetch(
        &format!("{base}/billings/search"),
        ID,
        "test-billing-credential",
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        cost,
        ProviderCost::new("123456789012345.123456", "USD").unwrap()
    );
    let request = requests.try_recv().unwrap();
    assert!(request.starts_with("POST /billings/search "));
    assert!(request.contains("authorization: Bearer test-billing-credential"));
    let body: Value = serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        body,
        json!({"prediction_uuids":[ID],"page":1,"page_size":3})
    );
}

/// Distinguishes an explicit zero or full refund from missing and unsettled charges.
#[test]
fn zero_missing_and_pending_cost() {
    assert_eq!(
        decode(&page(&[record("deduct", "0", "paid", "completed")])).unwrap(),
        Some(ProviderCost::new("0", "USD").unwrap())
    );
    assert_eq!(decode(&page(&[])).unwrap(), None);
    assert_eq!(
        decode(&page(&[record("deduct", "0.015006", "pre", "created")])).unwrap(),
        None
    );
    let deduct = record("deduct", "0.015006", "refunded", "failed");
    assert_eq!(decode(&page(std::slice::from_ref(&deduct))).unwrap(), None);
    assert_eq!(
        decode(&page(&[
            record("refund", "0.015006", "refunded", "failed"),
            deduct
        ]))
        .unwrap(),
        Some(ProviderCost::new("0", "USD").unwrap())
    );
}

/// Refuses unrelated or truncated ledgers and amounts beyond the documented precision.
#[test]
fn rejects_inexact_or_ambiguous_billing_evidence() {
    let charge = page(&[record("deduct", "0.123456", "paid", "completed")]);
    for wire in [
        charge.replace(ID, "different-prediction"),
        charge.replace("false", "true"),
        charge.replace("0.123456", "0.1234567"),
        page(&[
            record("deduct", "0.01", "refunded", "failed"),
            record("refund", "0.02", "refunded", "failed"),
        ]),
    ] {
        assert_eq!(
            decode(&wire).unwrap_err().kind(),
            ErrorKind::InvalidResponse
        );
    }
}
