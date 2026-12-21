use super::*;
use crate::providers::fal::tests::http::{json as reply, serve};
use serde_json::json;

fn page(events: Value) -> Value {
    json!({"billing_events":events,"next_cursor":null,"has_more":false})
}

/// Uses the discounted amount for the exact request and preserves zero and missing as distinct.
#[tokio::test]
async fn looks_up_actual_charge_zero_and_unreported() {
    let paid =
        json!({"request_id":"req-1","cost_subtotal":0.05,"cost_discount":0.005,"cost_total":0.045});
    let zero = json!({"request_id":"req-1","cost_total":0});
    let (base, calls) = serve(
        [json!([paid]), json!([zero]), json!([])]
            .map(|events| reply(page(events)))
            .into(),
    );
    let endpoint = format!("{base}/v1/models/billing-events");
    for amount in [Some("0.045"), Some("0"), None] {
        let cost = fetch(&endpoint, "req-1", "billing-secret").await.unwrap();
        assert_eq!(cost, amount.map(|s| ProviderCost::new(s, "USD").unwrap()));
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with("GET /v1/models/billing-events?request_id=req-1&limit=2 HTTP/"));
        assert!(wire.contains("authorization: Key billing-secret"));
    }
    assert!(calls.try_recv().is_err());
}

/// Mismatched IDs, duplicates, incomplete pages and malformed amounts cannot become successful costs.
#[tokio::test]
async fn rejects_unattributable_or_invalid_charges() {
    let event = json!({"request_id":"req-1","cost_total":1});
    let invalid = [
        page(json!([{"request_id":"other","cost_total":0}])),
        page(json!([event, event])),
        page(json!([{"request_id":"req-1","cost_subtotal":4}])),
        page(json!([{"request_id":"req-1","cost_total":-1}])),
        json!({"billing_events":[event],"next_cursor":"more","has_more":true}),
    ];
    let (base, calls) = serve(invalid.map(reply).into());
    for _ in 0..5 {
        let error = fetch(&base, "req-1", "billing-secret").await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidResponse);
        assert_eq!(error.provider(), Some(&Provider::Fal));
        assert_eq!(error.http_status(), Some(200));
        assert!(error.response_body().unwrap().is_complete());
    }
    assert_eq!(calls.try_iter().count(), 5);
}

/// Permission failures remain diagnostic and redact the billing credential even in echoed bodies.
#[tokio::test]
async fn reports_denied_billing_access() {
    let (base, calls) = serve(vec![(
        403,
        "application/json",
        json!({"error":{"message":"billing-secret denied"}}).to_string(),
    )]);
    let error = fetch(&base, "req-1", "billing-secret").await.unwrap_err();
    assert_eq!(error.http_status(), Some(403));
    assert_eq!(error.operation(), Some(OPERATION));
    assert!(
        !String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("billing-secret")
    );
    assert_eq!(calls.try_iter().count(), 1);
}

/// The request_id filter also accepts lists on fal. A single-generation lookup rejects list syntax.
#[tokio::test]
async fn rejects_broad_filters_before_dispatch() {
    let (base, calls) = serve(vec![]);
    for id in ["", "one,two", "one&request_id=two"] {
        assert_eq!(
            fetch(&base, id, "billing-key").await.unwrap_err().kind(),
            ErrorKind::Validation
        );
    }
    assert_eq!(
        fetch(&base, "req-1", "").await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    assert!(calls.try_recv().is_err());
}

/// Only a generation ID from fal can identify the billing event when a gateway adds its own ID.
#[tokio::test]
async fn queries_body_generation_id_behind_gateway() {
    use crate::{
        GenerationMetadata,
        images::{ImageOptions, ImageRequest},
    };
    let image = json!({"images":[{"url":"https://example.org/image.png"}]});
    let mut identified = image.clone();
    identified["request_id"] = json!("generation-42");
    let headers = "application/json\r\nX-Request-Id: gateway-99";
    let (base, calls) = serve(vec![
        (200, headers, identified.to_string()),
        reply(page(
            json!([{"request_id":"generation-42","cost_total":0.125}]),
        )),
        (200, headers, image.to_string()),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/flux/schnell").unwrap();
    url.base_url = Some(base.clone());
    url.api_key = Some("generation-key".into());
    let client = crate::providers::create_image_client(&url, ImageOptions::default()).unwrap();
    let request = ImageRequest::new("garden".into());
    let output = client.generate_image(&request).await.unwrap();
    let id = output.provider_request_id().unwrap();
    let cost = fetch(&format!("{base}/billing-events"), id, "billing-key")
        .await
        .unwrap();
    assert_eq!(cost, Some(ProviderCost::new("0.125", "USD").unwrap()));
    let unidentified = client.generate_image(&request).await.unwrap();
    assert_eq!(unidentified.provider_request_id(), None);
    assert_eq!(unidentified.fetch_provider_cost().await.unwrap(), None);
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 3);
    assert!(wires[1].starts_with("GET /billing-events?request_id=generation-42&limit=2 HTTP/"));
}

/// Billing uses the selected event's numeric cost token, including digits that f64 rounds away.
#[tokio::test]
async fn exact_fal_cost_comes_from_matching_event() {
    let raw = r#"{"has_more":false,"next_cursor":null,"cost_total":5,"billing_events":[{"request_id":"req-1","cost_subtotal":12,"cost_total":0.1234567890123456789012345678}]}"#;
    let (base, _calls) = serve(vec![(200, "application/json", raw.into())]);
    let cost = fetch(&base, "req-1", "billing-key").await.unwrap();
    assert_eq!(
        cost,
        Some(ProviderCost::new("0.1234567890123456789012345678", "USD").unwrap())
    );
}
