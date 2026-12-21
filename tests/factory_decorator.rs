//! Typed decorators and explicit overrides through the public registry API.
#[allow(dead_code)]
#[path = "../examples/factory_decorator.rs"]
mod decorator;
use rath::audio::stt::{SttClient, SttOptions};
use rath::audio::tts::{TtsClient, TtsOptions};
use rath::audio::voice_clone::{VoiceCloneClient, VoiceCloneOptions};
use rath::audio::voice_design::{VoiceDesignClient, VoiceDesignOptions};
use rath::audio::{
    music::{MusicClient, MusicOptions},
    sound::{SoundClient, SoundOptions},
};
use rath::embeddings::{EmbeddingClient, EmbeddingOptions};
use rath::images::{ImageClient, ImageOptions};
use rath::llm::{LlmClient, LlmOptions};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::video::{VideoClient, VideoOptions};
use rath::{ErrorKind, ModelUrl, Provider, RathError};
struct Probe;
/// The same factory may implement several contracts without coupling their registrations.
macro_rules! probe {
    ($options:ty, $client:ty, $kind:literal) => {
        impl ProviderFactory<$options> for Probe {
            type Client = $client;
            async fn create(&self, url: &ModelUrl, options: $options) -> Result<$client, RathError> {
                assert_eq!(url.model(), "model");
                assert_eq!(options.provider_config, Some(serde_json::json!({"custom":1})));
                Err(RathError::new(ErrorKind::UnsupportedCapability, concat!("forwarded ", $kind)))
            }
        }
    };
}

impl ProviderFactory<LlmOptions> for Probe {
    type Client = LlmClient;
    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
        assert_eq!(options.name.as_deref(), Some("decorated"));
        assert_eq!(url.model(), "model");
        assert_eq!(
            options.provider_config,
            Some(serde_json::json!({"custom":1}))
        );
        Err(RathError::new(
            ErrorKind::UnsupportedCapability,
            "forwarded llm",
        ))
    }
}

probe!(EmbeddingOptions, EmbeddingClient, "embeddings");
probe!(ImageOptions, ImageClient, "image");
probe!(VideoOptions, VideoClient, "video");
probe!(TtsOptions, TtsClient, "tts");
probe!(SttOptions, SttClient, "stt");
probe!(VoiceDesignOptions, VoiceDesignClient, "voice_design");
probe!(VoiceCloneOptions, VoiceCloneClient, "voice_clone");
probe!(SoundOptions, SoundClient, "sound");
probe!(MusicOptions, MusicClient, "music");

/// A shared factory receives all ten independent bindings, including unsupported built-in pairs.
#[tokio::test]
async fn forwards_all_capabilities() {
    let shared = std::sync::Arc::new(Probe);
    let factory = crate::catalog_fixture::registry()
        .with_llm_factory(
            Provider::Ollama,
            decorator::NamedFactory::new(shared.clone()),
        )
        .unwrap()
        .with_embeddings_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_image_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_video_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_tts_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_stt_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_voice_design_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_voice_clone_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_sound_factory(Provider::Ollama, shared.clone())
        .unwrap()
        .with_music_factory(Provider::Ollama, shared)
        .unwrap();
    let url = "ollama:///model";
    macro_rules! check {
        ($method:ident,$options:ty) => {{
            let mut options=<$options>::default();
            options.provider_config=Some(serde_json::json!({"custom":1}));
            let error=factory.$method(url,options).await.err().unwrap();
            assert_eq!(error.message(),concat!("forwarded ", stringify!($method)));
        }};
    }
    check!(llm, LlmOptions);
    check!(embeddings, EmbeddingOptions);
    check!(image, ImageOptions);
    check!(video, VideoOptions);
    check!(tts, TtsOptions);
    check!(stt, SttOptions);
    check!(voice_design, VoiceDesignOptions);
    check!(voice_clone, VoiceCloneOptions);
    check!(sound, SoundOptions);
    check!(music, MusicOptions);
}

/// An injected decorator forwards to real built-in construction without changing Options::create.
#[tokio::test]
async fn builtin_decorator_is_local_to_its_registry() {
    let registry = crate::catalog_fixture::registry()
        .with_llm_factory(
            Provider::Ollama,
            decorator::NamedFactory::new(rath::registry::BuiltinProviderFactory),
        )
        .unwrap();
    let raw = "ollama:///model?thinking=off&base_url=http://127.0.0.1:1";
    let client = registry.llm(raw, LlmOptions::default()).await.unwrap();
    assert_eq!(client.options().name.as_deref(), Some("decorated"));
    assert_eq!(
        client.options().thinking,
        Some(rath::llm::ThinkingLevel::Off)
    );
    let direct = LlmOptions::default().create(raw).await.unwrap();
    assert_eq!(direct.options().name, None);
    let _embeddings = registry
        .embeddings(
            "ollama:///model?base_url=http://127.0.0.1:1",
            EmbeddingOptions::default(),
        )
        .await
        .unwrap();
}

/// An empty registry can enable one built-in operation without activating its provider's other routes.
#[tokio::test]
async fn voice_factories_are_independent_and_reject_duplicate_bindings() {
    use rath::registry::BuiltinProviderFactory;
    let design = "elevenlabs:///eleven_ttv_v3?api_key_env=CARGO_PKG_VERSION";
    let clone = "elevenlabs:///ivc?api_key_env=CARGO_PKG_VERSION";
    let catalog = rath::catalog::ModelCatalog::new()
        .with_translator(
            "design",
            rath::catalog::ModelCatalog::builtin().definitions()["elevenlabs/design"].clone(),
        )
        .unwrap()
        .with_model(
            rath::catalog::ModelEntry::new("elevenlabs:///eleven_ttv_v3").with_translator("design"),
        )
        .unwrap();
    let registry = ProviderRegistry::new()
        .with_voice_design_factory(Provider::ElevenLabs, BuiltinProviderFactory)
        .unwrap()
        .with_catalog(&catalog)
        .unwrap();
    registry
        .voice_design(design, Default::default())
        .await
        .unwrap();
    let disabled = registry
        .voice_clone(clone, Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(disabled.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(disabled.provider(), Some(&Provider::ElevenLabs));
    let clone_catalog = rath::catalog::ModelCatalog::new()
        .with_translator(
            "clone",
            rath::catalog::ModelCatalog::builtin().definitions()["elevenlabs/clone"].clone(),
        )
        .unwrap()
        .with_model(rath::catalog::ModelEntry::new("elevenlabs:///ivc").with_translator("clone"))
        .unwrap();
    let registry = registry
        .with_voice_clone_factory(Provider::ElevenLabs, BuiltinProviderFactory)
        .unwrap()
        .with_catalog(&clone_catalog)
        .unwrap();
    registry
        .voice_clone(clone, Default::default())
        .await
        .unwrap();
    assert!(
        registry
            .with_voice_clone_factory(Provider::ElevenLabs, Probe)
            .is_err()
    );
}

/// A direct built-in decorator must apply URL controls again after modifying programmatic options.
#[tokio::test]
async fn direct_delegation_preserves_url_precedence() {
    use rath::registry::BuiltinProviderFactory;
    let url = ModelUrl::parse("ollama:///demo?temperature=0.25&thinking=off").unwrap();
    let options = LlmOptions::default()
        .with_temperature(0.9)
        .with_thinking(Some(rath::llm::ThinkingLevel::High));
    let client = BuiltinProviderFactory.create(&url, options).await.unwrap();
    assert_eq!(client.options().temperature, Some(0.25));
    assert_eq!(
        client.options().thinking,
        Some(rath::llm::ThinkingLevel::Off)
    );
    let error = BuiltinProviderFactory
        .create(&url, EmbeddingOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidUrl);
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
