use super::*;

/// A missing binding cannot fall back, and invalid or duplicate keys cannot replace a verifier.
#[tokio::test]
async fn binding_registration_and_dispatch_are_explicit() {
    let registry = ProviderRegistry::new()
        .with_webhook_binding("fal-media", WebhookBinding::Fal)
        .unwrap();
    let headers = HeaderMap::new();
    let unknown = registry
        .verify_webhook("missing", &headers, b"{}")
        .await
        .unwrap_err();
    assert_eq!(unknown.kind(), ErrorKind::UnsupportedCapability);
    let unsigned = registry
        .verify_webhook("fal-media", &headers, b"{}")
        .await
        .unwrap_err();
    assert_eq!(unsigned.kind(), ErrorKind::Validation);
    assert!(
        ProviderRegistry::new()
            .with_webhook_binding("bad/name", WebhookBinding::Fal)
            .is_err()
    );
    assert!(
        registry
            .with_webhook_binding("fal-media", WebhookBinding::Fal)
            .is_err()
    );
}
