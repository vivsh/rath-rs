use super::http::serve;
use rath::audio::tts::TtsBackend;
use rath::audio::tts::{TtsClient, TtsOptions, TtsRequest, TtsResponse};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::{ErrorBody, ErrorKind, ModelUrl, Provider, RathError};
use serde_json::{Value, json};

struct SpeechProvider;
struct SpeechClient {
    http: reqwest::Client,
    url: ModelUrl,
}

impl ProviderFactory<TtsOptions> for SpeechProvider {
    type Client = TtsClient;
    async fn create(&self, url: &ModelUrl, _options: TtsOptions) -> Result<TtsClient, RathError> {
        Ok(TtsClient::from_backend(SpeechClient {
            http: reqwest::Client::new(),
            url: url.clone(),
        }))
    }
}

impl TtsBackend for SpeechClient {
    /// Performs one synthetic provider request and normalizes errors using only the public API.
    async fn submit(
        &self,
        request: &TtsRequest,
    ) -> Result<rath::Submission<TtsResponse>, RathError> {
        let secrets = self.url.api_key().into_iter().collect::<Vec<_>>();
        let response = self
            .http
            .post(self.url.base_url().unwrap())
            .json(&json!({"model":self.url.model(),"input":request.text_input()?}))
            .send()
            .await
            .map_err(|e| RathError::from_error(ErrorKind::Transport, &e, &secrets))?;
        let status = response.status().as_u16();
        let body = response.bytes().await.unwrap().to_vec();
        decode(status, &body, &secrets)
            .map(rath::Submission::Complete)
            .map_err(|error| {
                error
                    .with_context(self.url.provider().clone(), "speech synthesis")
                    .sanitized(&secrets)
            })
    }
}

/// Preserves original wire bytes for HTTP and JSON failures without logging private audio/text.
fn decode(status: u16, body: &[u8], secrets: &[&str]) -> Result<TtsResponse, RathError> {
    let result = if status != 200 {
        Err(RathError::new(ErrorKind::Http, "voice is unavailable")
            .with_provider_code("unsupported_voice", secrets)
            .with_request_id("speech-request", secrets)
            .with_retry_after("10", secrets))
    } else {
        serde_json::from_slice::<Value>(body)
            .map(|raw| {
                let mut value = TtsResponse::new("audio/wav".into(), vec![1, 2, 3]);
                value.raw_metadata = Some(raw);
                value
            })
            .map_err(|cause| RathError::from_error(ErrorKind::Deserialize, &cause, secrets))
    };
    result.map_err(|error| {
        error
            .with_http_status(status)
            .with_body(ErrorBody::Complete(body.to_vec()), secrets)
    })
}

/// Registration and construction make no requests; the client survives registry disposal.
#[tokio::test]
async fn external_tts_executes_after_registry_is_dropped() {
    let (base, requests) = serve(200, r#"{"audio":"synthetic"}"#);
    let registry = ProviderRegistry::new()
        .with_tts_factory(rath::Provider::External("acme".into()), SpeechProvider)
        .unwrap();
    let client = registry
        .tts(
            &format!("acme:///nested/speech?base_url={base}"),
            TtsOptions::default(),
        )
        .await
        .unwrap();
    assert!(requests.try_recv().is_err());
    drop(registry);
    let response = client
        .finish_speech(&TtsRequest::new("hello".into()))
        .await
        .unwrap();
    assert_eq!(response.data, [1, 2, 3]);
    let wire = requests.try_recv().unwrap();
    assert!(wire.contains("nested/speech"));
    assert!(wire.contains("hello"));
    assert!(requests.try_recv().is_err());
}

/// HTTP rejection and malformed output retain typed evidence, with no fallback execution.
#[tokio::test]
async fn external_tts_preserves_failures() {
    for (status, body, kind) in [
        (422, "PRIVATE-AUDIO-INPUT", ErrorKind::Http),
        (200, "{", ErrorKind::Deserialize),
    ] {
        let (base, requests) = serve(status, body);
        let registry = ProviderRegistry::new()
            .with_tts_factory(rath::Provider::External("acme".into()), SpeechProvider)
            .unwrap();
        let client = registry
            .tts(
                &format!("acme:///speech?base_url={base}"),
                TtsOptions::default(),
            )
            .await
            .unwrap();
        let error = client
            .finish_speech(&TtsRequest::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert_eq!(error.provider(), Some(&Provider::External("acme".into())));
        assert_eq!(error.http_status(), Some(status));
        assert_eq!(error.response_body().unwrap().bytes(), body.as_bytes());
        assert!(!format!("{error} {error:?}").contains("PRIVATE-AUDIO-INPUT"));
        if status == 422 {
            assert_eq!(error.provider_code(), Some("unsupported_voice"));
            assert_eq!(error.request_id(), Some("speech-request"));
            assert_eq!(error.retry_after(), Some("10"));
            assert!(error.to_string().contains("voice is unavailable"));
        }
        assert_eq!(requests.try_iter().count(), 1);
    }
}

/// A provider with no overridden constructors reports the unsupported capability and its identity.
#[tokio::test]
async fn unsupported_constructor_is_informative() {
    let registry = ProviderRegistry::default();
    let error = registry
        .tts("acme:///speech", TtsOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(error.provider(), Some(&Provider::External("acme".into())));
    assert!(error.to_string().contains("text-to-speech"));
    assert!(error.source().is_some());
}

use crate::media_jobs::SpeechFixture as _;

/// A third-party backend automatically rejects portable controls until it implements their contract.
#[tokio::test]
async fn external_tts_requires_portable_settings_support() {
    use rath::audio::tts::TtsSettings;
    let (base, requests) = serve(200, "{}");
    let client = ProviderRegistry::new()
        .with_tts_factory(rath::Provider::External("acme".into()), SpeechProvider)
        .unwrap()
        .tts(
            &format!("acme:///speech?base_url={base}"),
            TtsOptions::default(),
        )
        .await
        .unwrap();
    let request =
        TtsRequest::new("Hello".into()).with_settings(TtsSettings::default().with_speed(1.0));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client.submit(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(requests.try_recv().is_err());
}
