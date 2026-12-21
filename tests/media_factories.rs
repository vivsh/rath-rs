//! Capability overrides use public APIs and synthetic credentials with no provider calls.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use rath::audio::{
    music::{MusicClient, MusicOptions, MusicRequest},
    sound::{SoundClient, SoundOptions, SoundRequest},
    stt::{SttClient, SttOptions, SttRequest},
    tts::{TtsClient, TtsOptions, TtsRequest},
};
use rath::images::{ImageClient, ImageOptions, ImageRequest, ImageTranslator};
use rath::registry::{BuiltinProviderFactory, InputFields, ProviderFactory, ProviderRegistry};
use rath::{ErrorKind, ModelUrl, Provider, RathError};
use serde_json::{Value, json};
use std::sync::Arc;

struct Inspect;

/// Records the selected pair in a deliberate construction error. Any fallback fails the test.
macro_rules! inspect {
    ($options:ty, $client:ty, $label:literal) => {
        impl ProviderFactory<$options> for Inspect {
            type Client = $client;
            const ACCEPTS_TRANSLATORS: bool = true;
            async fn create(&self, url: &ModelUrl, options: $options) -> Result<$client, RathError> {
                assert_eq!(url.model(), "family/v1");
                let (defaults, selected) = options.into_parts();
                assert_eq!(defaults, Some(json!({"seed": 9})));
                assert!(selected.is_some());
                Err(RathError::new(ErrorKind::Validation, $label))
            }
        }
    };
}

inspect!(ImageOptions, ImageClient, "image");
inspect!(TtsOptions, TtsClient, "tts");
inspect!(SttOptions, SttClient, "stt");
inspect!(SoundOptions, SoundClient, "sound");
inspect!(MusicOptions, MusicClient, "music");

fn reject<R>(_: &str, _: &R, _: &mut InputFields) -> Result<(), RathError> {
    Err(RathError::new(ErrorKind::Validation, "mock rejection"))
}

/// Multiple capabilities on one external scheme get independent selected mappings and defaults.
#[tokio::test]
async fn typed_factories_move_only_the_matching_options() {
    let studio = Provider::External("studio".into());
    let factory = Arc::new(Inspect);
    let pattern = "studio:///family/**";
    let registry = ProviderRegistry::new()
        .with_image_factory(studio.clone(), factory.clone())
        .unwrap()
        .with_tts_factory(studio.clone(), factory.clone())
        .unwrap()
        .with_stt_factory(studio.clone(), factory.clone())
        .unwrap()
        .with_sound_factory(studio.clone(), factory.clone())
        .unwrap()
        .with_music_factory(studio.clone(), factory)
        .unwrap()
        .with_image_translator(pattern, ImageTranslator::generate())
        .unwrap()
        .with_tts_translator(pattern, reject::<TtsRequest>)
        .unwrap()
        .with_stt_translator(pattern, reject::<SttRequest>)
        .unwrap()
        .with_sound_translator(pattern, reject::<SoundRequest>)
        .unwrap()
        .with_music_translator(pattern, reject::<MusicRequest>)
        .unwrap();
    let url = "studio:///family/v1";
    let config = json!({"seed":9});
    for (kind, error) in [
        (
            "image",
            registry
                .image(
                    url,
                    ImageOptions::default().with_provider_config(config.clone()),
                )
                .await
                .err(),
        ),
        (
            "tts",
            registry
                .tts(
                    url,
                    TtsOptions::default().with_provider_config(config.clone()),
                )
                .await
                .err(),
        ),
        (
            "stt",
            registry
                .stt(
                    url,
                    SttOptions::default().with_provider_config(config.clone()),
                )
                .await
                .err(),
        ),
        (
            "sound",
            registry
                .sound(
                    url,
                    SoundOptions::default().with_provider_config(config.clone()),
                )
                .await
                .err(),
        ),
        (
            "music",
            registry
                .music(url, MusicOptions::default().with_provider_config(config))
                .await
                .err(),
        ),
    ] {
        let error = error.unwrap();
        assert_eq!(error.message(), kind);
        assert_eq!(error.provider(), Some(&studio));
    }
    assert_eq!(
        registry
            .video(url, Default::default())
            .await
            .err()
            .unwrap()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(registry.with_music_factory(studio, Inspect).is_err());
}

struct Unaware;
impl ProviderFactory<ImageOptions> for Unaware {
    type Client = ImageClient;
    async fn create(&self, _: &ModelUrl, _: ImageOptions) -> Result<ImageClient, RathError> {
        panic!("unsupported mapper reached the factory")
    }
}

/// Opt-in is required before forwarding. Unsupported built-ins must never discard a mapping.
#[tokio::test]
async fn incompatible_factories_reject_mappings_before_dispatch() {
    for result in [
        crate::catalog_fixture::registry()
            .with_image_factory(Provider::Fal, Unaware)
            .unwrap()
            .with_image_translator("fal:///family/**", ImageTranslator::generate())
            .unwrap()
            .image("fal:///family/v1", ImageOptions::default())
            .await,
        ProviderRegistry::new()
            .with_image_factory(Provider::Ollama, BuiltinProviderFactory)
            .unwrap()
            .with_image_translator("ollama:///image/**", ImageTranslator::generate())
            .unwrap()
            .image("ollama:///image/model", ImageOptions::default())
            .await,
    ] {
        assert_eq!(
            result.err().unwrap().kind(),
            ErrorKind::UnsupportedCapability
        );
    }
    assert!(
        ProviderRegistry::new()
            .with_image_factory(Provider::External("claude".into()), Inspect)
            .is_err()
    );
}

/// A typed built-in override works with no default registry, including after the registry is dropped.
#[tokio::test]
async fn explicit_image_factory_preserves_the_application_mapping() {
    let (base, calls) = http::serve(vec![http::json(
        json!({"images":[{"url":"https://media.example/image.png"}]}),
    )]);
    let registry = ProviderRegistry::new()
        .with_image_factory(Provider::Fal, BuiltinProviderFactory)
        .unwrap()
        .with_image_translator(
            "fal:///openai/**",
            ImageTranslator::generate().with_count("outputs"),
        )
        .unwrap();
    let url = format!("fal:///openai/gpt-image-2?base_url={base}&api_key_env=CARGO_PKG_VERSION");
    let client = registry.image(&url, ImageOptions::default()).await.unwrap();
    drop(registry);
    let req = ImageRequest::new("Test".into())
        .with_settings(rath::images::ImageSettings::default().with_count(2));
    let error = client.generate_image(&req).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    let wire = calls.try_recv().unwrap();
    let body: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body, json!({"prompt":"Test","outputs":2}));
}

/// A matching application error on a supported binding is terminal and causes zero submissions.
#[tokio::test]
async fn application_rejection_stops_each_audio_binding() {
    let (base, calls) = http::serve(vec![http::json(json!({}))]);
    let registry = crate::catalog_fixture::registry()
        .with_tts_translator("fal:///**", reject::<TtsRequest>)
        .unwrap()
        .with_stt_translator("fal:///**", reject::<SttRequest>)
        .unwrap()
        .with_sound_translator("fal:///**", reject::<SoundRequest>)
        .unwrap()
        .with_music_translator("fal:///**", reject::<MusicRequest>)
        .unwrap();
    let url = |path: &str| format!("fal:///{path}?base_url={base}&api_key_env=CARGO_PKG_VERSION");
    let tts = registry
        .tts(&url("fal-ai/kokoro/american-english"), Default::default())
        .await
        .unwrap();
    let stt = registry
        .stt(&url("fal-ai/wizper"), Default::default())
        .await
        .unwrap();
    let sound = registry
        .sound(&url("elevenlabs/sound-effects/v3"), Default::default())
        .await
        .unwrap();
    let music = registry
        .music(&url("elevenlabs/music/v2"), Default::default())
        .await
        .unwrap();
    for error in [
        tts.submit(&TtsRequest::new("Hi".into())).await.unwrap_err(),
        stt.submit(&SttRequest::new("audio/wav".into(), vec![1]))
            .await
            .unwrap_err(),
        sound
            .submit(&SoundRequest::new("wind".into()))
            .await
            .unwrap_err(),
        music
            .submit(&MusicRequest::new("fixture".into()))
            .await
            .unwrap_err(),
    ] {
        assert_eq!(error.message(), "mock rejection");
        assert_eq!(error.provider(), Some(&Provider::Fal));
    }
    assert!(calls.try_recv().is_err());
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
