//! Public metadata contract for external adapters and previously stored results.
use rath::audio::{
    generation::AudioResponse, stt::SttResponse, tts::TtsResponse,
    voice_design::VoiceDesignResponse,
};
use rath::embeddings::EmbedResponse;
use rath::images::ImageResponse;
use rath::llm::{LlmOutput, LlmResponse};
use rath::video::VideoResponse;
use rath::{GenerationMetadata, Provider, ProviderCost, TokenUsage};
use serde_json::json;

/// All completed result types support the same generic reader.
#[test]
fn all_generation_results_implement_metadata() {
    fn response<T: GenerationMetadata>() {}
    response::<LlmResponse>();
    response::<EmbedResponse>();
    response::<ImageResponse>();
    response::<VideoResponse>();
    response::<AudioResponse>();
    response::<TtsResponse>();
    response::<SttResponse>();
    response::<VoiceDesignResponse>();
}

/// Mocks can attach metadata without retaining a raw response or creating a client.
#[test]
fn external_adapter_and_stored_result_roundtrip() {
    let cost = ProviderCost::new("1.23e-4", "usd").unwrap();
    let provider = Provider::External("studio".into());
    let image = ImageResponse::new(vec![])
        .with_provider(provider.clone())
        .with_provider_model("actual")
        .with_provider_request_id("request-1")
        .with_usage(TokenUsage::new().with_input(6).with_output(3))
        .with_provider_cost(cost.clone());
    let stored = serde_json::to_value(&image).unwrap();
    assert_eq!(
        stored["provider_cost"],
        json!({"amount":"0.000123","currency":"USD"})
    );
    let restored: ImageResponse = serde_json::from_value(stored).unwrap();
    assert_eq!(restored.provider_cost(), Some(&cost));
    assert_eq!(restored.provider(), Some(&provider));
    assert_eq!(restored.provider_model(), Some("actual"));
    assert_eq!(restored.provider_request_id(), Some("request-1"));
    assert_eq!(restored.token_usage().unwrap().total(), Some(9));
    let legacy = json!({"images":[], "raw_metadata":null});
    let image: ImageResponse = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(image.provider(), None);
    assert_eq!(image.provider_cost(), None);
    assert_eq!(serde_json::to_value(image).unwrap(), legacy);
}

/// Existing public LLM fields remain the authority for reported model and tokens.
#[test]
fn existing_fields_and_metadata_agree() {
    let mut llm = LlmResponse::new(Provider::OpenRouter, LlmOutput::Output(json!("hello")));
    llm.provider_model = Some("actual".into());
    llm.usage = Some(TokenUsage::new().with_input(1));
    assert_eq!(llm.provider_model(), Some("actual"));
    assert_eq!(llm.token_usage().unwrap().input, Some(1));
    assert!(llm.provider_cost().is_none());
}

/// Invalid persisted amounts and currency codes fail validation on restore.
#[test]
fn invalid_cost_cannot_be_restored() {
    for (amount, currency) in [("-1", "USD"), ("1e-29", "USD"), ("NaN", "USD"), ("1", "US")] {
        assert!(ProviderCost::new(amount, currency).is_err());
        assert!(
            serde_json::from_value::<ProviderCost>(json!({"amount":amount,"currency":currency}))
                .is_err()
        );
    }
}

/// The shared async API uses local evidence for every provider when available, including zero.
#[tokio::test]
async fn fetch_cost_uses_reported_values_first() {
    let zero = ProviderCost::new("0", "USD").unwrap();
    for provider in [
        Provider::OpenRouter,
        Provider::Fal,
        Provider::OpenAi,
        Provider::External("example".into()),
    ] {
        let response = ImageResponse::new(vec![])
            .with_provider(provider)
            .with_provider_request_id("req-1")
            .with_provider_cost(zero.clone());
        let result: &dyn GenerationMetadata = &response;
        assert_eq!(
            result.fetch_provider_cost().await.unwrap().as_ref(),
            Some(&zero)
        );
        assert_eq!(result.provider_cost(), Some(&zero));
    }
    let llm = LlmResponse::new(Provider::Anthropic, LlmOutput::Output(json!("ok")))
        .with_provider_request_id("req-1");
    assert!(llm.fetch_provider_cost().await.unwrap().is_none());
    let unidentified = ImageResponse::new(vec![]).with_provider(Provider::Fal);
    assert!(unidentified.fetch_provider_cost().await.unwrap().is_none());
}

/// A fal generation can succeed without billing credentials; only the explicit lookup needs one.
#[tokio::test]
async fn missing_fal_billing_key_is_a_lookup_error() {
    const CHILD: &str = "RATH_TEST_MISSING_FAL_BILLING_KEY";
    if std::env::var_os(CHILD).is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "missing_fal_billing_key_is_a_lookup_error"])
                .env(CHILD, "1")
                .env_remove("FAL_BILLING_KEY")
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    let image = ImageResponse::new(vec![])
        .with_provider(Provider::Fal)
        .with_provider_request_id("req-1");
    assert!(image.provider_cost().is_none());
    let error = image.fetch_provider_cost().await.unwrap_err();
    assert_eq!(error.kind(), rath::ErrorKind::Validation);
    assert_eq!(error.provider(), Some(&Provider::Fal));
    assert!(error.message().contains("FAL_BILLING_KEY"));
}

/// Downstream generic Serde visitors must receive ordinary numeric values in JSON payloads.
#[test]
fn consumers_deserialize_json_numbers_as_scalars() {
    #[derive(serde::Deserialize, Debug, PartialEq)]
    #[serde(untagged)]
    enum Scalar {
        Integer(u64),
        Float(f64),
    }
    let values: Vec<Scalar> = serde_json::from_str("[7,0.125,1e-3]").unwrap();
    assert_eq!(
        values,
        [
            Scalar::Integer(7),
            Scalar::Float(0.125),
            Scalar::Float(0.001)
        ]
    );
}
