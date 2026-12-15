//! Built-in factory injection through the public registry API, without provider calls.
use rath::llm::{
    LlmBackend, LlmClient, LlmOptions, LlmOutput, LlmResponse, Message, ThinkingLevel,
};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::{ErrorKind, ModelUrl, Provider, RathError};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Factory;
struct Backend {
    url: ModelUrl,
    options: LlmOptions,
}
impl ProviderFactory<LlmOptions> for Factory {
    type Client = LlmClient;
    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
        Ok(LlmClient::from_backend(Backend {
            url: url.clone(),
            options,
        }))
    }
}
impl LlmBackend for Backend {
    fn model_url(&self) -> &ModelUrl {
        &self.url
    }
    fn options(&self) -> &LlmOptions {
        &self.options
    }
    async fn execute(&self, messages: &[Message]) -> Result<LlmResponse, RathError> {
        Ok(LlmResponse::new(
            self.url.provider().clone(),
            LlmOutput::Output(serde_json::json!({"messages": messages.len()})),
        ))
    }
}

struct Reject(Arc<AtomicUsize>);
impl ProviderFactory<LlmOptions> for Reject {
    type Client = LlmClient;
    /// Return diagnostic evidence and a credential-bearing cause to exercise registry redaction.
    async fn create(&self, url: &ModelUrl, _: LlmOptions) -> Result<LlmClient, RathError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(
            RathError::new(ErrorKind::UnsupportedCapability, "custom factory refusal")
                .with_http_status(418)
                .with_provider_code("custom-code", &[])
                .with_source(RathError::new(
                    ErrorKind::Other,
                    format!("cause {}", url.api_key().unwrap_or("no credential")),
                )),
        )
    }
}

/// Built-in aliases retain identity, URL precedence and an executable client after registry disposal.
#[tokio::test]
async fn builtin_interception_precedence_and_lifetime() {
    let registry = ProviderRegistry::new()
        .with_llm_factory(Provider::Anthropic, Factory)
        .unwrap();
    let client = registry
        .llm(
            "claude:///nested/model?thinking=off&temperature=0.2&base_url=http://127.0.0.1:1",
            LlmOptions::default()
                .with_thinking(Some(ThinkingLevel::High))
                .with_temperature(0.9),
        )
        .await
        .unwrap();
    assert_eq!(client.model_url().provider(), &Provider::Anthropic);
    assert_eq!(client.model_url().model(), "nested/model");
    assert_eq!(client.model_url().base_url(), Some("http://127.0.0.1:1"));
    assert_eq!(client.options().temperature, Some(0.2));
    assert_eq!(client.options().thinking, Some(ThinkingLevel::Off));
    drop(registry);
    let messages = [Message::user("hello")];
    let response = client.execute(&messages).await.unwrap();
    assert!(matches!(response.output, LlmOutput::Output(value) if value["messages"] == 1));
}

/// External routes never reach the injected built-in factory, and reserved names stay reserved.
#[tokio::test]
async fn external_registrations_remain_independent() {
    let calls = Arc::new(AtomicUsize::new(0));
    let shared = Arc::new(Reject(calls.clone()));
    let mut isolated = ProviderRegistry::new();
    for provider in Provider::builtins() {
        isolated = isolated.with_llm_factory(provider, shared.clone()).unwrap();
    }
    let registry = isolated
        .with_llm_factory(Provider::External("acme".into()), Factory)
        .unwrap();
    for provider in Provider::builtins() {
        let raw = format!("{}:///model", provider.as_str());
        let error = registry
            .llm(&raw, LlmOptions::default())
            .await
            .err()
            .unwrap();
        assert_eq!(error.message(), "custom factory refusal");
        assert_eq!(error.provider(), Some(&provider));
    }
    assert_eq!(
        calls.swap(0, Ordering::SeqCst),
        Provider::builtins().count()
    );
    let client = registry
        .llm("acme:///model", LlmOptions::default())
        .await
        .unwrap();
    assert_eq!(
        client.model_url().provider(),
        &Provider::External("acme".into())
    );
    let error = registry
        .llm("unknown:///model", LlmOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        registry
            .with_llm_factory(Provider::External("ollama".into()), Factory)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Validation
    );
}

/// A custom refusal is returned once with metadata, sanitized causes and no default fallback.
#[tokio::test]
async fn custom_error_is_preserved_without_fallback() {
    let calls = Arc::new(AtomicUsize::new(0));
    let registry = ProviderRegistry::new()
        .with_llm_factory(Provider::Ollama, Reject(calls.clone()))
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let error = registry
        .llm("ollama:///model?api_key_env=PATH", LlmOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(error.provider(), Some(&Provider::Ollama));
    assert_eq!(error.http_status(), Some(418));
    assert_eq!(error.provider_code(), Some("custom-code"));
    assert_eq!(error.source().unwrap().message(), "cause [REDACTED]");
    assert!(!format!("{error} {error:?}").contains(&std::env::var("PATH").unwrap()));
    let error = registry
        .embeddings("ollama:///model", Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// Invalid locators and conflicting native settings fail before custom factory dispatch.
#[tokio::test]
async fn validation_precedes_custom_dispatch() {
    let calls = Arc::new(AtomicUsize::new(0));
    let registry = ProviderRegistry::new()
        .with_llm_factory(Provider::Ollama, Reject(calls.clone()))
        .unwrap();
    let error = registry
        .llm(
            "ollama:///model?base_url=ftp://example.com",
            Default::default(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidUrl);
    let error = registry
        .llm(
            "ollama:///model",
            LlmOptions::default().with_provider_config(serde_json::json!({"model":"other"})),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// An explicit rejection on an enabled provider is final and leaves sibling capabilities usable.
#[tokio::test]
async fn override_rejection_does_not_disable_other_defaults() {
    let calls = Arc::new(AtomicUsize::new(0));
    let registry = ProviderRegistry::with_builtins()
        .with_llm_factory(Provider::Ollama, Reject(calls.clone()))
        .unwrap();
    let error = registry
        .llm("ollama:///test", Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.message(), "custom factory refusal");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    registry
        .embeddings("ollama:///test", Default::default())
        .await
        .unwrap();
    assert_eq!(
        registry
            .with_llm_factory(Provider::Ollama, Factory)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Validation
    );
}

/// Aliases resolve to the same registration key and the original compatibility target survives dispatch.
#[tokio::test]
async fn aliases_retain_their_target_and_contract() {
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model("claude:///studio-next", "anthropic:///studio-base")
        .unwrap()
        .with_llm_factory(Provider::Anthropic, Factory)
        .unwrap();
    for scheme in ["anthropic", "claude"] {
        let client = registry
            .llm(&format!("{scheme}:///studio-next"), Default::default())
            .await
            .unwrap();
        assert_eq!(client.model_url().provider(), &Provider::Anthropic);
        assert_eq!(client.model_url().model(), "studio-next");
        assert_eq!(client.model_url().contract_model(), "studio-base");
    }
    assert!(
        registry
            .with_llm_factory(Provider::External("claude".into()), Factory)
            .is_err()
    );
}
