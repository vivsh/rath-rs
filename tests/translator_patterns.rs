//! Public registration, typed factory and pending-plan tests with synthetic models.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use http::{json as reply, serve};
use rath::images::{ImageData, ImageOptions, ImagePlan, ImageRequest, ImageTranslator};
use rath::registry::{
    BuiltinProviderFactory, InputFields, ProviderFactory, ProviderRegistry, Translator,
};
use rath::video::{
    VideoBackend, VideoClient, VideoInput, VideoOptions, VideoRequest, VideoResponse,
    VideoTranslator,
};
use rath::{ErrorKind, JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn url(base: &str, model: &str) -> String {
    format!("fal:///{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION")
}

fn request() -> VideoRequest {
    VideoRequest::new(
        "Pan".into(),
        VideoInput::ImageToVideo {
            start_image: ImageData::Url {
                url: "https://assets.example/start.png".into(),
            },
            end_image: None,
        },
    )
}

/// Reports both patterns and an actual shared path, independently of registration order.
#[test]
fn rejects_duplicate_exact_nested_and_crossing_patterns() {
    for (a, b, witness) in [
        ("vendor/a", "vendor/a", "vendor/a"),
        ("vendor/**", "vendor/a", "vendor/a"),
        ("vendor/**", "**/frames", "vendor/frames"),
        ("**", "vendor/**", "vendor"),
        ("a/**/x", "a/b/**/c/x", "a/b/c/x"),
        ("**", "**", "model"),
        ("a/**/a", "a/a", "a/a"),
    ] {
        for (first, second) in [(a, b), (b, a)] {
            let first = format!("wavespeed:///{first}");
            let second = format!("wavespeed:///{second}");
            let err = ProviderRegistry::with_builtins()
                .with_video_translator(&first, VideoTranslator::generate())
                .unwrap()
                .with_video_translator(&second, VideoTranslator::generate())
                .err()
                .unwrap();
            assert_eq!(err.kind(), ErrorKind::Validation);
            for expected in [&first, &second, &format!("wavespeed:///{witness}")] {
                assert!(err.message().contains(expected), "{err}");
            }
        }
    }
}

/// Disjoint paths, providers and capabilities have independent mapping scopes.
#[test]
fn accepts_independent_rules_in_both_orders() {
    for (a, b) in [
        ("fal:///a/**/x", "fal:///a/**/y"),
        ("fal:///a/**", "fal:///ab/**"),
        ("fal:///a/**", "fal:///A/**"),
        ("fal:///**", "wavespeed:///**"),
        ("fal:///a/**/a", "fal:///a"),
    ] {
        for (first, second) in [(a, b), (b, a)] {
            ProviderRegistry::with_builtins()
                .with_video_translator(first, VideoTranslator::generate())
                .unwrap()
                .with_video_translator(second, VideoTranslator::generate())
                .unwrap()
                .with_image_translator(first, ImageTranslator::generate())
                .unwrap();
        }
    }
}

/// Bare patterns do not resolve secrets or echo invalid locators in diagnostics.
#[test]
fn invalid_patterns_are_private_and_never_resolve_credentials() {
    for path in [
        "fal:///",
        "fal://host/model",
        "fal:///a/",
        "fal:////bad",
        "fal:///a//b",
        "fal:///a/../b",
        "fal:///./b",
        "fal:///a%20b",
        "fal:///a/*",
        "fal:///a**",
        "fal:///**/b/**",
        "fal:///a?api_key_env=SECRET_FIXTURE",
        "fal:///a#SECRET_FIXTURE",
        "fal://SECRET_FIXTURE@host/path",
        "*:///a",
        "fal:///a:b",
        "fal:///a\\b",
    ] {
        let err = ProviderRegistry::new()
            .with_video_translator(path, VideoTranslator::generate())
            .err()
            .unwrap();
        assert_eq!(err.kind(), ErrorKind::InvalidUrl, "{path}");
        assert!(!format!("{err:?}").contains("SECRET_FIXTURE"));
    }
}

#[derive(Default)]
struct Studio(AtomicUsize);

impl ProviderFactory<VideoOptions> for Studio {
    type Client = VideoClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    /// Creates an independent mock and transfers the options to its backend.
    async fn create(
        &self,
        url: &ModelUrl,
        options: VideoOptions,
    ) -> Result<VideoClient, RathError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        let (defaults, mapper) = options.into_parts();
        Ok(VideoClient::from_backend(MockVideo {
            model: url.model().to_owned(),
            provider: url.provider().clone(),
            defaults,
            mapper,
        }))
    }
}

struct MockVideo {
    provider: Provider,
    model: String,
    defaults: Option<Value>,
    mapper: Option<Arc<dyn Translator<VideoRequest>>>,
}

impl VideoBackend for MockVideo {
    /// Preserves actual target identity and echoes the checked input as mock receipt metadata.
    async fn submit(&self, req: &VideoRequest) -> Result<JobReceipt, RathError> {
        let mut receipt = JobReceipt::new(
            "mock-id".into(),
            self.provider.clone(),
            self.model.clone(),
            JobOperation::Video,
        );
        let mut fields = InputFields::new(self.defaults.as_ref(), req.provider_config())?;
        if let Some(mapper) = &self.mapper {
            mapper.translate(&self.model, req, &mut fields)?;
        }
        receipt.raw_metadata = Some(Value::Object(fields.finish()?));
        Ok(receipt)
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        assert_eq!(receipt.provider_model, self.model);
        Ok(JobStatus::Running { retry_after: None })
    }
}

/// A single-capability factory can be shared, accepts scoped rules and survives registry disposal.
#[tokio::test]
async fn external_video_only_factory_uses_selected_fields() {
    let factory = Arc::new(Studio::default());
    let registry = ProviderRegistry::new()
        .with_video_factory(Provider::External("studio".into()), factory.clone())
        .unwrap()
        .with_video_factory(Provider::External("other".into()), factory.clone())
        .unwrap()
        .with_video_translator(
            "studio:///vendor/**/animate",
            VideoTranslator::animate("first"),
        )
        .unwrap();
    let route = "studio:///vendor/animate";
    assert!(
        registry
            .image(route, ImageOptions::default())
            .await
            .is_err()
    );
    let client = registry
        .video(
            route,
            VideoOptions::default().with_provider_config(json!({"seed":3})),
        )
        .await
        .unwrap();
    drop(registry);
    let job = client.submit(&request()).await.unwrap();
    assert_eq!(job.provider, Provider::External("studio".into()));
    assert_eq!(
        job.raw_metadata,
        json!({"first":"https://assets.example/start.png","prompt":"Pan","seed":3}).into()
    );
    assert!(matches!(
        client.poll(&job).await.unwrap(),
        JobStatus::Running { .. }
    ));
    assert_eq!(factory.0.load(Ordering::Relaxed), 1);
}

/// Two guards, or a guard and a literal, fail before factory dispatch or translation.
#[tokio::test]
async fn ambiguous_guards_fail_before_construction() {
    for guarded in [true, false] {
        let factory = Arc::new(Studio::default());
        let registry = ProviderRegistry::new()
            .with_video_factory(Provider::Fal, factory.clone())
            .unwrap()
            .with_video_translator_if(
                "fal:///vendor/**",
                |_| true,
                |_: &str, _: &VideoRequest, _: &mut InputFields| -> Result<(), RathError> {
                    panic!("ambiguous mapping ran")
                },
            )
            .unwrap();
        let registry = if guarded {
            registry.with_video_translator_if(
                "fal:///vendor/**",
                |_| true,
                VideoTranslator::generate(),
            )
        } else {
            registry.with_video_translator("fal:///vendor/a", VideoTranslator::generate())
        }
        .unwrap();
        let error = registry
            .video("fal:///vendor/a", VideoOptions::default())
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("#1") && error.message().contains("#2"));
        assert_eq!(factory.0.load(Ordering::Relaxed), 0);
    }
}

/// Guards see only the canonical target ID and are skipped outside their own path.
#[tokio::test]
async fn guard_partition_and_provider_aliases() {
    let registry = ProviderRegistry::new()
        .with_video_factory(Provider::Anthropic, Studio::default())
        .unwrap()
        .with_video_translator_if(
            "claude:///vendor/**",
            |id| {
                assert!(!id.contains('?'));
                id != "vendor/special"
            },
            VideoTranslator::animate("regular"),
        )
        .unwrap()
        .with_video_translator(
            "anthropic:///vendor/special",
            VideoTranslator::animate("exception"),
        )
        .unwrap()
        .with_video_translator_if(
            "claude:///elsewhere/**",
            |_| panic!("out of scope"),
            VideoTranslator::generate(),
        )
        .unwrap();
    for (id, key) in [("special", "exception"), ("v2/other", "regular")] {
        let client = registry
            .video(
                &format!("claude:///vendor/{id}?base_url=https://example.test"),
                VideoOptions::default(),
            )
            .await
            .unwrap();
        let receipt = client.submit(&request()).await.unwrap();
        assert!(receipt.raw_metadata.unwrap().get(key).is_some());
    }
}

struct Decorator;
impl ProviderFactory<VideoOptions> for Decorator {
    type Client = VideoClient;
    const ACCEPTS_TRANSLATORS: bool = true;
    /// Forwards the selected translator after supplying a native frame rate.
    async fn create(
        &self,
        url: &ModelUrl,
        options: VideoOptions,
    ) -> Result<VideoClient, RathError> {
        BuiltinProviderFactory
            .create(
                url,
                options.with_provider_config(json!({"frames_per_second":30})),
            )
            .await
    }
}

/// A decorator forwards the original mapper. Native mode bypasses it and defaults stay independent.
#[tokio::test]
async fn decorator_forwards_checked_fields_and_native_bypass() {
    let (base, wires) = serve(vec![
        reply(http::ack("fal-ai/wan")),
        reply(http::ack("fal-ai/wan")),
    ]);
    let target = url(&base, "fal-ai/wan/v2.2-5b/image-to-video");
    let registry = ProviderRegistry::with_builtins()
        .with_video_factory(Provider::Fal, Decorator)
        .unwrap()
        .with_video_translator(
            "fal:///**/image-to-video",
            |_: &str, req: &VideoRequest, fields: &mut InputFields| {
                assert!(matches!(req.input(), VideoInput::ImageToVideo { .. }));
                assert_eq!(fields.get_native("frames_per_second"), Some(&json!(30)));
                let fps = fields.take_native("frames_per_second").unwrap();
                fields.insert("fps", fps)?;
                VideoTranslator::animate("opening").translate("test", req, fields)
            },
        )
        .unwrap();
    let client = registry
        .video(&target, VideoOptions::default())
        .await
        .unwrap();
    drop(registry);
    client.submit(&request()).await.unwrap();
    client
        .submit(&VideoRequest::new(
            String::new(),
            VideoInput::Native {
                payload: json!({"native":true}),
            },
        ))
        .await
        .unwrap();
    let bodies: Vec<Value> = wires
        .try_iter()
        .map(|w| serde_json::from_str(w.split_once("\r\n\r\n").unwrap().1).unwrap())
        .collect();
    assert_eq!(
        bodies,
        vec![
            json!({"prompt":"Pan","opening":"https://assets.example/start.png","fps":30}),
            json!({"native":true,"frames_per_second":30})
        ]
    );
}

struct Reject;
impl ProviderFactory<VideoOptions> for Reject {
    type Client = VideoClient;
    async fn create(&self, _: &ModelUrl, _: VideoOptions) -> Result<VideoClient, RathError> {
        Err(RathError::new(ErrorKind::Validation, "explicit rejection"))
    }
}

/// Replacement errors are final, and a factory cannot silently discard a mapped input.
#[tokio::test]
async fn factory_authority_and_registration_validation() {
    let registry = ProviderRegistry::with_builtins()
        .with_video_factory(Provider::Fal, Reject)
        .unwrap();
    let err = registry
        .video("fal:///vendor/a", VideoOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(err.message(), "explicit rejection");
    let registry = registry
        .with_video_translator("fal:///**", VideoTranslator::generate())
        .unwrap();
    let err = registry
        .video("fal:///vendor/a", VideoOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(err.kind(), ErrorKind::UnsupportedCapability);
    assert!(
        registry
            .with_video_factory(Provider::Fal, Studio::default())
            .is_err()
    );
    for name in ["fal", "claude", "bad+scheme", ""] {
        assert!(
            ProviderRegistry::new()
                .with_video_factory(Provider::External(name.into()), Reject)
                .is_err()
        );
    }
}

/// The same translator accepts a prospective plan and later maps only real, complete inputs.
#[tokio::test]
async fn borrowed_image_planner_checks_counts_without_fake_references() {
    let (base, wires) = serve(vec![reply(
        json!({"images":[{"url":"https://assets.example/result.png"}]}),
    )]);
    let registry = ProviderRegistry::with_builtins()
        .with_image_translator(
            "fal:///studio/edit",
            |model: &str, plan: &ImagePlan<'_>, fields: &mut InputFields| match plan {
                ImagePlan::Pending {
                    request,
                    reference_count,
                } => {
                    assert!(request.references().is_empty());
                    if *reference_count != 1 {
                        return Err(RathError::new(
                            ErrorKind::Validation,
                            "one planned reference required",
                        ));
                    }
                    Ok(())
                }
                ImagePlan::Complete(_) => {
                    ImageTranslator::edit("source").translate(model, plan, fields)
                }
            },
        )
        .unwrap();
    let client = registry
        .image(&url(&base, "studio/edit"), ImageOptions::default())
        .await
        .unwrap();
    drop(registry);
    let request = ImageRequest::new("Draw".into());
    client.validate_plan(&request, 1).unwrap();
    assert!(client.validate_plan(&request, 2).is_err());
    assert!(client.validate(&request).is_err());
    assert!(wires.try_recv().is_err());
    let ready = request.with_references(vec![ImageData::Url {
        url: "https://assets.example/start.png".into(),
    }]);
    client.generate_image(&ready).await.unwrap();
    let wire = wires.try_recv().unwrap();
    assert!(wire.contains("https://assets.example/start.png"));
}

/// Duplicate writes and transport keys cannot escape through the checked writer.
#[test]
fn field_ownership_is_explicit() {
    let mut fields = InputFields::new(Some(&json!({"x":1})), Some(&json!({"x":2}))).unwrap();
    assert!(fields.insert("x", json!(3)).is_err());
    assert_eq!(fields.take_native("x"), Some(json!(2)));
    fields.insert("x", json!(3)).unwrap();
    assert!(fields.insert("x", json!(4)).is_err());
    assert_eq!(fields.finish().unwrap()["x"], 3);
    let mut fields = InputFields::default();
    fields.insert("model", json!("redirect")).unwrap();
    assert!(fields.finish().is_err());
}

/// Every built-in scheme accepts a shared video override, including normally unsupported pairs.
#[tokio::test]
async fn canonical_provider_iteration_and_explicit_override_are_complete() {
    let mut registry = ProviderRegistry::new();
    let studio = Arc::new(Studio::default());
    for provider in Provider::builtins() {
        registry = registry
            .with_video_factory(provider, studio.clone())
            .unwrap();
    }
    for provider in Provider::builtins() {
        let url = format!("{}:///vendor/model", provider.as_str());
        let client = registry.video(&url, VideoOptions::default()).await.unwrap();
        assert_eq!(client.submit(&request()).await.unwrap().provider, provider);
    }
    assert_eq!(
        studio.0.load(Ordering::Relaxed),
        Provider::builtins().count()
    );
}

/// An application rule overriding a supported Wan model is authoritative even when it fails.
#[tokio::test]
async fn wan_never_retries_a_failed_application_translation() {
    let (base, wires) = serve(vec![reply(http::ack("fal-ai/wan"))]);
    let target = url(&base, "fal-ai/wan/v2.2-5b/image-to-video");
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "fal:///fal-ai/wan/**",
            |_: &str, _: &VideoRequest, _: &mut InputFields| {
                Err(RathError::new(
                    ErrorKind::Validation,
                    "application rejected frame",
                ))
            },
        )
        .unwrap();
    let client = registry
        .video(&target, VideoOptions::default())
        .await
        .unwrap();
    assert_eq!(
        client.submit(&request()).await.unwrap_err().message(),
        "application rejected frame"
    );
    assert!(wires.try_recv().is_err());
    VideoOptions::default()
        .create(&target)
        .await
        .unwrap()
        .submit(&request())
        .await
        .unwrap();
    assert_eq!(wires.try_iter().count(), 1);
}

/// Forwarding a translator into an unsupported built-in protocol cannot silently bypass it.
#[tokio::test]
async fn builtin_delegation_rejects_a_mapping_without_a_supported_transport() {
    let result = ProviderRegistry::with_builtins()
        .with_video_factory(Provider::Krea, Decorator)
        .unwrap()
        .with_video_translator("krea:///video/**", VideoTranslator::animate("opening"))
        .unwrap()
        .video("krea:///video/minimax/hailuo-02", VideoOptions::default())
        .await;
    assert_eq!(
        result.err().unwrap().kind(),
        ErrorKind::UnsupportedCapability
    );
}

/// An unrelated rule must leave escaped external locators to the selected factory.
#[tokio::test]
async fn only_matching_patterns_restrict_external_paths() {
    let factory = Arc::new(Studio::default());
    let registry = ProviderRegistry::new()
        .with_video_factory(Provider::External("studio".into()), factory.clone())
        .unwrap()
        .with_video_translator("studio:///other/**", VideoTranslator::generate())
        .unwrap()
        .with_video_translator_if(
            "studio:///guarded/**",
            |_| panic!("invalid or unrelated model reached guard"),
            VideoTranslator::generate(),
        )
        .unwrap();
    let client = registry
        .video("studio:///org/model%2Bv2", VideoOptions::default())
        .await
        .unwrap();
    let receipt = client.submit(&request()).await.unwrap();
    assert_eq!(receipt.provider_model, "org/model%2Bv2");
    assert_eq!(receipt.raw_metadata, Some(json!({})));
    for prefix in ["other", "guarded"] {
        let error = registry
            .video(
                &format!("studio:///{prefix}/model%2Bv2"),
                VideoOptions::default(),
            )
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("invalid translator model path"));
    }
    assert_eq!(factory.0.load(Ordering::Relaxed), 1);
}

/// Built-in Krea and Replicate routes work independently of application translator support.
#[tokio::test]
async fn exact_routes_distinguish_translation_from_provider_support() {
    for (scheme, image, video) in [
        ("krea", "image/krea/krea-3", "video/minimax/hailuo-02"),
        (
            "replicate",
            "black-forest-labs/flux-schnell",
            "minimax/video-01",
        ),
    ] {
        let registry = ProviderRegistry::with_builtins();
        let locator = |model: &str| format!("{scheme}:///{model}?api_key_env=CARGO_PKG_VERSION");
        registry
            .image(&locator(image), ImageOptions::default())
            .await
            .unwrap();
        registry
            .video(&locator(video), VideoOptions::default())
            .await
            .unwrap();
        let pattern = format!("{scheme}:///**");
        let video_error = registry
            .with_video_translator(&pattern, VideoTranslator::generate())
            .err()
            .unwrap();
        let image_error = ProviderRegistry::with_builtins()
            .with_image_translator(&pattern, ImageTranslator::generate())
            .err()
            .unwrap();
        for (error, method) in [
            (video_error, "with_video_factory"),
            (image_error, "with_image_factory"),
        ] {
            assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
            assert!(error.message().contains(method));
            assert!(error.message().contains("ACCEPTS_TRANSLATORS"));
        }
    }
}

/// A compatible model declaration cannot bypass exact queued routes and version pins.
#[tokio::test]
async fn queued_alias_rejection_names_the_unsupported_declaration() {
    for (scheme, model) in [
        ("krea", "image/krea/krea-3"),
        ("replicate", "black-forest-labs/flux-schnell"),
        ("wavespeed", "wavespeed-ai/z-image/turbo"),
    ] {
        let target = format!("{scheme}:///vendor/other");
        let registry = ProviderRegistry::with_builtins()
            .with_compatible_model(&target, &format!("{scheme}:///{model}"))
            .unwrap();
        let error = registry
            .image(&target, ImageOptions::default())
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert!(
            error.message().contains("with_compatible_model"),
            "{error:?}"
        );
    }
}

#[tokio::test]
async fn wavespeed_audio_and_voice_reject_different_compatibility_models() {
    use rath::audio::{
        music::MusicOptions, sound::SoundOptions, speech::SpeechOptions, stt::SttOptions,
        voice_clone::VoiceCloneOptions,
    };

    fn declared(model: &str) -> (ProviderRegistry, String) {
        let target = format!("wavespeed:///{model}");
        let registry = ProviderRegistry::with_builtins()
            .with_compatible_model(&target, "wavespeed:///vendor/incompatible")
            .unwrap();
        (registry, format!("{target}?api_key_env=CARGO_PKG_VERSION"))
    }
    fn check<T>(result: Result<T, RathError>) {
        let error = result
            .err()
            .expect("compatibility declaration must be rejected");
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert!(
            error.message().contains("with_compatible_model"),
            "{error:?}"
        );
    }

    let (registry, url) = declared("minimax/speech-2.8-hd");
    check(registry.speech(&url, SpeechOptions::default()).await);
    let (registry, url) = declared("elevenlabs/sound-effects-v3");
    check(registry.sound(&url, SoundOptions::default()).await);
    let (registry, url) = declared("minimax/music-3.0");
    check(registry.music(&url, MusicOptions::default()).await);
    let (registry, url) = declared("elevenlabs/scribe-v3");
    check(registry.stt(&url, SttOptions::default()).await);
    let (registry, url) = declared("minimax/voice-clone");
    check(
        registry
            .voice_clone(&url, VoiceCloneOptions::default())
            .await,
    );
}
