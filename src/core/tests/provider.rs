use super::*;

/// Existing variants retain their serialized names; external identities own and round-trip theirs.
#[test]
fn serialized_identities_remain_distinct() {
    for (provider, wire) in [
        (Provider::OpenAi, serde_json::json!("OpenAi")),
        (Provider::Onnx, serde_json::json!("Onnx")),
        (Provider::Fal, serde_json::json!("Fal")),
        (
            Provider::External("acme".into()),
            serde_json::json!({"External":"acme"}),
        ),
    ] {
        assert_eq!(serde_json::to_value(&provider).unwrap(), wire);
        assert_eq!(serde_json::from_value::<Provider>(wire).unwrap(), provider);
    }
    assert_eq!(Provider::External("acme".into()).as_str(), "acme");
    assert_eq!(builtin("claude"), Some(Provider::Anthropic));
    assert_eq!(builtin("acme"), None);
}

/// Every canonical provider has one unique spelling. Aliases must never create a second key.
#[test]
fn canonical_schemes_round_trip_once() {
    let mut schemes = std::collections::BTreeSet::new();
    for provider in Provider::builtins() {
        assert!(schemes.insert(provider.as_str().to_owned()));
        assert_eq!(builtin(provider.as_str()), Some(provider));
    }
    assert_eq!(schemes.len(), 14);
    assert!(schemes.contains("sherpa"));
    assert!(schemes.contains("whisper"));
    assert!(!schemes.contains("claude"));
    assert!(schemes.contains("fastembed"));
    assert!(schemes.contains("onnx"));
    assert_eq!(builtin("claude"), builtin("anthropic"));
}
