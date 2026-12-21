//! Public batch construction and execution contracts.
use rath::embeddings::{EmbedRequest, EmbeddingBackend, EmbeddingClient, EmbeddingOptions};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::{ModelUrl, RathError};

#[path = "media_provider_registry/http.rs"]
mod http;

/// Remote construction makes no request; execution preserves batch order using indices.
#[tokio::test]
async fn openai_batch_through_registry() {
    let (endpoint, requests) = http::serve(
        200,
        r#"{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}],"model":"echoed","usage":{"prompt_tokens":7}}"#,
    );
    let url = format!("openai:///test?api_key_env=USER&base_url={endpoint}");
    let registry = crate::catalog_fixture::registry();
    let client = registry
        .embeddings(&url, EmbeddingOptions::default())
        .await
        .unwrap();
    assert!(requests.try_recv().is_err());
    drop(registry);
    let request = EmbedRequest::batch(["first".into(), "second".into()]);
    fn assert_send<T: Send>(_: &T) {}
    let future = client.embed(&request);
    assert_send(&future);
    let response = future.await.unwrap();
    assert_eq!(response.embeddings, vec![vec![1., 2.], vec![3., 4.]]);
    assert_eq!(response.provider_model.as_deref(), Some("echoed"));
    let wire = requests.recv().unwrap();
    assert!(wire.starts_with("POST /embeddings "));
    let body: serde_json::Value =
        serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["input"], serde_json::json!(["first", "second"]));
}

struct Factory;
struct Backend;
impl EmbeddingBackend for Backend {
    async fn embed(
        &self,
        request: &EmbedRequest,
    ) -> Result<rath::embeddings::EmbedResponse, RathError> {
        Ok(rath::embeddings::EmbedResponse::new(
            rath::Provider::External("acme".into()),
            request.input.iter().map(|_| vec![1.]).collect(),
        ))
    }
}
impl ProviderFactory<EmbeddingOptions> for Factory {
    type Client = EmbeddingClient;
    /// Check local setup at the override boundary and supply a synthetic backend for external calls.
    async fn create(
        &self,
        url: &ModelUrl,
        options: EmbeddingOptions,
    ) -> Result<EmbeddingClient, RathError> {
        if url.provider() == &rath::Provider::FastEmbed {
            assert_eq!(url.model(), "fixture");
            let setup = options.fastembed.unwrap();
            assert_eq!(setup.cache_dir(), std::path::Path::new("unused"));
            assert_eq!(setup.revision(), "fixture-revision");
            assert_eq!(setup.batch_size(), 3);
            assert_eq!(setup.max_length(), 64);
            assert_eq!(setup.intra_threads(), 2);
            assert!(!setup.download());
            return Err(RathError::new(
                rath::ErrorKind::UnsupportedCapability,
                "fixture rejected",
            ));
        }
        Ok(EmbeddingClient::from_backend(Backend))
    }
}
/// External extension authors need no async macro or crate-private API.
#[tokio::test]
async fn external_backend_survives_registry() {
    let registry = ProviderRegistry::new()
        .with_embeddings_factory(rath::Provider::External("acme".into()), Factory)
        .unwrap();
    let client = registry
        .embeddings("acme:///model", EmbeddingOptions::default())
        .await
        .unwrap();
    drop(registry);
    assert_eq!(
        client
            .embed(&EmbedRequest::new("hello"))
            .await
            .unwrap()
            .embeddings,
        vec![vec![1.]]
    );
}

/// Native defaults merge shallowly and typed dimensions reach one OpenAI batch request.
#[tokio::test]
async fn openai_native_defaults_and_dimensions() {
    let (endpoint, requests) = http::serve(200, r#"{"data":[{"index":0,"embedding":[1,2]}]}"#);
    let client = EmbeddingOptions::default()
        .with_provider_config(serde_json::json!({"user":"default"}))
        .create(&format!(
            "openai:///bound?api_key_env=USER&base_url={endpoint}"
        ))
        .await
        .unwrap();
    let request = EmbedRequest::new("hello")
        .with_output_dimensionality(2)
        .with_provider_config(serde_json::json!({"user":"request"}));
    client.embed(&request).await.unwrap();
    let wire = requests.recv().unwrap();
    let payload: serde_json::Value =
        serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(payload["user"], "request");
    assert_eq!(payload["dimensions"], 2);
    assert_eq!(payload["model"], "bound");
}

/// A local override receives the original typed setup without native loading or a feature dependency.
#[tokio::test]
async fn fastembed_can_be_overridden_without_loading_a_session() {
    use rath::Provider;
    use rath::embeddings::FastEmbedOptions;

    let registry = crate::catalog_fixture::registry()
        .with_embeddings_factory(Provider::FastEmbed, Factory)
        .unwrap();
    let setup = FastEmbedOptions::new("unused")
        .with_revision("fixture-revision")
        .with_batch_size(3)
        .with_max_length(64)
        .with_intra_threads(2);
    let error = registry
        .embeddings(
            "fastembed:///fixture",
            EmbeddingOptions::default().with_fastembed(setup),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.message(), "fixture rejected");
    assert_eq!(error.provider(), Some(&Provider::FastEmbed));
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
