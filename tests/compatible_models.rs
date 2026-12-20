//! Compatibility declarations through the public registry and real adapter request builders.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;

use rath::audio::music::{MusicOptions, MusicRequest};
use rath::registry::ProviderRegistry;
use rath::{ErrorKind, JobReceipt, JobStatus};
use serde_json::{Value, json};
use wire::{ack, json as reply, serve};

/// Runs a fixture with a synthetic credential isolated from other tests.
fn fixture(name: &str) -> bool {
    if std::env::var("RATH_COMPATIBLE_MODEL_TEST_KEY").as_deref() == Ok("fixture-key") {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env("RATH_COMPATIBLE_MODEL_TEST_KEY", "fixture-key")
            .status()
            .unwrap()
            .success()
    );
    false
}

fn endpoint(model: &str, base: &str) -> String {
    format!("{model}?base_url={base}&api_key_env=RATH_COMPATIBLE_MODEL_TEST_KEY")
}

fn body(request: &str) -> Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// One request preserves its geometry, reference order and native overrides across two providers.
#[tokio::test]
async fn portable_images_switch_by_locator() {
    use rath::images::{Canvas, ImageData, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("portable_images_switch_by_locator") {
        return;
    }
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(
            "openrouter:///example/qwen-next",
            "openrouter:///qwen/qwen-image-3-pro",
        )
        .unwrap()
        .with_compatible_model(
            "fal:///example/klein-next",
            "fal:///blackforestlabs/flux-3/klein/edit-image",
        )
        .unwrap();
    let plan = ImageRequest::new("Place the subject in the setting".into())
        .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1536, 1024)));
    let url = "https://assets.example/subject.png";
    let refs = [
        ImageData::Url { url: url.into() },
        ImageData::Base64 {
            mime_type: "image/png".into(),
            data: "c2V0dGluZw==".into(),
        },
    ];
    let inline = "data:image/png;base64,c2V0dGluZw==";
    for (route, is_fal) in [
        ("fal:///blackforestlabs/flux-3/klein/edit-image", true),
        ("fal:///bytedance/seedream/v5/pro/edit", true),
        ("fal:///example/klein-next", true),
        ("openrouter:///qwen/qwen-image-3-pro", false),
        ("openrouter:///example/qwen-next", false),
    ] {
        let output = if is_fal {
            json!({"images":[{"url":url}]})
        } else {
            json!({"data":[{"url":url}]})
        };
        let (base, calls) = serve(vec![reply(output)]);
        let client = registry
            .image(
                &endpoint(route, &base),
                ImageOptions::default().with_provider_config(json!({"seed":8})),
            )
            .await
            .unwrap();
        client.validate_plan(&plan, 2).unwrap();
        let request = plan
            .clone()
            .with_references(refs.clone())
            .with_provider_config(json!({"seed":9}));
        client.validate(&request).unwrap();
        assert_eq!(
            client
                .with_provider_header("X-Work", "image")
                .unwrap()
                .generate_image(&request)
                .await
                .unwrap()
                .images
                .len(),
            1
        );
        let wire = calls.try_recv().unwrap();
        let payload = body(&wire);
        assert!(wire.to_ascii_lowercase().contains("x-work: image"));
        assert_eq!(payload["prompt"], request.prompt());
        assert_eq!(payload["seed"], 9);
        assert_eq!(payload["model"], route.split_once(":///").unwrap().1);
        if is_fal {
            assert_eq!(payload["image_size"], json!({"width":1536,"height":1024}));
            assert_eq!(payload["image_urls"], json!([url, inline]));
        } else {
            assert_eq!(payload["size"], "1536x1024");
            assert_eq!(
                payload["input_references"],
                json!([
                {"type":"image_url","image_url":{"url":url}},
                {"type":"image_url","image_url":{"url":inline}}])
            );
        }
    }
}

/// Unsupported inputs, bad references and conflicting defaults fail before a generation POST.
#[tokio::test]
async fn portable_images_fail_before_transport() {
    use rath::images::{Canvas, ImageData, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("portable_images_fail_before_transport") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    let registry = ProviderRegistry::with_builtins();
    let plan = ImageRequest::new("Paint a landscape".into())
        .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1536, 1024)));
    for (route, config, count, kind) in [
        (
            "fal:///bytedance/seedream/v5/pro/text-to-image",
            json!({}),
            1,
            ErrorKind::UnsupportedCapability,
        ),
        (
            "fal:///blackforestlabs/flux-3/klein/edit-image",
            json!({}),
            11,
            ErrorKind::UnsupportedCapability,
        ),
        (
            "fal:///blackforestlabs/flux-3/klein/edit-image",
            json!({"image_urls":[]}),
            1,
            ErrorKind::Validation,
        ),
        (
            "fal:///bytedance/seedream/v5/pro/text-to-image",
            json!({"image_size":"square"}),
            0,
            ErrorKind::Validation,
        ),
        (
            "openrouter:///qwen/qwen-image-3-pro",
            json!({"aspect_ratio":"1:1"}),
            0,
            ErrorKind::Validation,
        ),
        (
            "openrouter:///qwen/qwen-image-3-pro",
            json!({}),
            4,
            ErrorKind::UnsupportedCapability,
        ),
        (
            "gemini:///gemini-3.1-flash-image",
            json!({}),
            0,
            ErrorKind::UnsupportedCapability,
        ),
    ] {
        let client = registry
            .image(
                &endpoint(route, &base),
                ImageOptions::default().with_provider_config(config),
            )
            .await
            .unwrap();
        assert_eq!(client.validate_plan(&plan, count).unwrap_err().kind(), kind);
        let request = plan.clone().with_references(vec![
            ImageData::Url {
                url: "https://assets.example/ref".into()
            };
            count
        ]);
        assert_eq!(
            client.generate_image(&request).await.unwrap_err().kind(),
            kind
        );
    }
    let client = registry
        .image(
            &endpoint("openrouter:///qwen/qwen-image-3-pro", &base),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    client.validate_plan(&plan, 3).unwrap();
    let request = plan.clone().with_references([ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "?".into(),
    }]);
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::Validation
    );
    let request = plan.with_settings(ImageSettings::default().with_canvas(Canvas::exact(100, 100)));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(calls.try_recv().is_err());
}

/// A square-only custom backend rejects a wide request during planning and execution.
#[tokio::test]
async fn square_only_image_backend_checks_its_own_contract() {
    use rath::images::{
        Canvas, ImageBackend, ImageClient, ImageRequest, ImageResponse, ImageSettings,
    };
    struct Square;
    impl ImageBackend for Square {
        fn validate_plan(
            &self,
            request: &ImageRequest,
            count: usize,
        ) -> Result<(), rath::RathError> {
            if count != 0
                || matches!(request.settings().canvas(), Some(Canvas::Exact {width,height}) if width != height)
            {
                return Err(rath::RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "square text-to-image only",
                ));
            }
            Ok(())
        }
        async fn generate_image(&self, _: &ImageRequest) -> Result<ImageResponse, rath::RathError> {
            Ok(ImageResponse::default())
        }
    }
    let legacy = json!({"prompt":"landscape","size":null,"provider_config":null});
    let request: ImageRequest = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), legacy);
    let client = ImageClient::from_backend(Square);
    let request =
        request.with_settings(ImageSettings::default().with_canvas(Canvas::exact(1536, 1024)));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client.generate_image(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    let request =
        request.with_settings(ImageSettings::default().with_canvas(Canvas::exact(1024, 1024)));
    client.generate_image(&request).await.unwrap();
}

/// A declared Music endpoint submits once and resumes on its own routes after restoring a receipt.
#[tokio::test]
async fn music_uses_target_routes_and_reference_contract() {
    if !fixture("music_uses_target_routes_and_reference_contract") {
        return;
    }
    let target = "fal:///example/music/v3";
    let reference = "fal:///elevenlabs/music/v2";
    let (base, calls) = serve(vec![
        reply(ack("example/music")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"https://media.example/song.mp3"}})),
    ]);
    let locator = endpoint(target, &base);
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, reference)
        .unwrap();
    let client = registry
        .music(&locator, MusicOptions::default())
        .await
        .unwrap();
    drop(registry);
    let invalid = MusicRequest::new("jazz".into()).with_provider_config(json!({"seed": 42}));
    assert_eq!(
        client.submit(&invalid).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let request = MusicRequest::new("jazz".into())
        .with_duration_seconds(18.0)
        .with_webhook_url("https://hooks.example/finished".into());
    let rath::Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
        panic!("expected queued music")
    };
    drop(client);
    assert_eq!(receipt.provider_model, "example/music/v3");
    let receipt: JobReceipt =
        serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, reference)
        .unwrap();
    let reference_client = registry
        .music(&endpoint(reference, &base), MusicOptions::default())
        .await
        .unwrap();
    assert_eq!(
        reference_client.poll(&receipt).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let client = registry
        .music(&locator, MusicOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 3);
    assert!(wires[0].starts_with("POST /example/music/v3?fal_webhook="));
    assert_eq!(body(&wires[0])["music_length_ms"], 18000);
    assert!(wires[1].starts_with("GET /example/music/requests/job/status "));
    assert!(wires[2].starts_with("GET /example/music/requests/job "));
}

/// Registrations are unambiguous and carry no provider-specific transport controls.
#[test]
fn compatible_models_reject_invalid_declarations() {
    let target = "fal:///example/music/v3";
    let reference = "fal:///elevenlabs/music/v2";
    for (target, reference) in [
        (target, "openai:///tts-1"),
        (target, target),
        (
            target,
            "fal:///elevenlabs/music/v2?api_key_env=PRIVATE_SETTING",
        ),
        ("fal:///example/%2e%2e/v3", reference),
        ("external:///music-next", "external:///music"),
        ("gemini:///model", "gemini:///models/model"),
    ] {
        let error = ProviderRegistry::with_builtins()
            .with_compatible_model(target, reference)
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(!error.to_string().contains("PRIVATE_SETTING"));
    }
    let registry = || {
        ProviderRegistry::with_builtins()
            .with_compatible_model(target, reference)
            .unwrap()
    };
    for (target, reference) in [
        (target, "fal:///fal-ai/elevenlabs/music"),
        ("fal:///example/music/v4", target),
        (reference, "fal:///fal-ai/elevenlabs/music"),
    ] {
        assert_eq!(
            registry()
                .with_compatible_model(target, reference)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Validation
        );
    }
}

/// A reference is checked by the chosen capability, and registry declarations stay local.
#[tokio::test]
async fn incompatible_reference_fails_before_credentials_or_transport() {
    use rath::audio::tts::TtsOptions;

    let route = "fal:///example/music/v3";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(route, "fal:///elevenlabs/music/v2")
        .unwrap();
    let errors = [
        registry
            .tts(route, TtsOptions::default())
            .await
            .err()
            .unwrap(),
        MusicOptions::default().create(route).await.err().unwrap(),
    ];
    for error in errors {
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    }
}

/// The generic OpenAI speech contract writes the target model into the POST body.
#[tokio::test]
async fn openai_speech_sends_the_target_model() {
    use rath::Submission;
    use rath::audio::{
        tts::{TtsOptions, TtsRequest},
        voice::Voice,
    };

    if !fixture("openai_speech_sends_the_target_model") {
        return;
    }
    let target = "openai:///speech-next";
    let (base, calls) = serve(vec![(200, "audio/mpeg", "sample audio".into())]);
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, "openai:///tts-1")
        .unwrap();
    let client = registry
        .tts(&endpoint(target, &base), TtsOptions::default())
        .await
        .unwrap();
    let request = TtsRequest::new("hello".into()).with_voice(Voice::id("openai", "alloy"));
    let Submission::Complete(response) = client.submit(&request).await.unwrap() else {
        panic!("expected direct audio");
    };
    assert_eq!(response.data, b"sample audio");
    let request = calls.try_recv().unwrap();
    assert!(request.starts_with("POST /audio/speech "));
    assert_eq!(body(&request)["model"], "speech-next");
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer fixture-key")
    );
}

/// Media URLs use the target model, with typed image size rules from the reference model.
#[tokio::test]
async fn gemini_image_uses_reference_size_rules() {
    use rath::images::{ImageOptions, ImageRequest};

    if !fixture("gemini_image_uses_reference_size_rules") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({
        "candidates":[{"finishReason":"STOP","content":{"parts":[{"inlineData":{
            "mimeType":"image/png",
            "data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a9N8AAAAASUVORK5CYII="
        }}]}}]
    }))]);
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model("gemini:///image-next", "gemini:///gemini-3.1-flash-image")
        .unwrap();
    let locator = endpoint("gemini:///models/image-next", &base);
    let client = registry
        .image(&locator, ImageOptions::default())
        .await
        .unwrap();
    let request = ImageRequest::new("A quiet garden".into()).with_size("512".into());
    let image = client.generate_image(&request).await.unwrap();
    assert_eq!(image.images.len(), 1);
    let request = calls.try_recv().unwrap();
    assert!(request.starts_with("POST /models/image-next:generateContent "));
    assert_eq!(
        body(&request)["generationConfig"]["imageConfig"]["imageSize"],
        "512"
    );
}

/// The Veo adapter validates operation paths and persisted receipts against the target deployment.
#[tokio::test]
async fn gemini_video_binds_receipts_to_actual_model() {
    use rath::video::{VideoInput, VideoOptions, VideoRequest};

    if !fixture("gemini_video_binds_receipts_to_actual_model") {
        return;
    }
    let id = "models/video-next/operations/job_123";
    let (base, calls) = serve(vec![
        reply(json!({"name": id})),
        reply(
            json!({"name": id, "done": true, "response": {"generateVideoResponse":{
                "generatedSamples":[{"video":{"uri":"https://generativelanguage.googleapis.com/v1beta/files/video:download?alt=media"}}]
            }}}),
        ),
    ]);
    let target = "gemini:///models/video-next";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, "gemini:///veo-3.1-fast-generate-preview")
        .unwrap();
    let client = registry
        .video(&endpoint(target, &base), VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::new("A quiet garden".into(), VideoInput::TextToVideo);
    let job = client.submit(&request).await.unwrap();
    assert_eq!(job.id, id);
    assert_eq!(job.provider_model, "video-next");
    assert!(matches!(
        client.poll(&job).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 2);
    assert!(wires[0].starts_with("POST /models/video-next:predictLongRunning "));
    assert!(wires[1].starts_with(&format!("GET /{id} ")));
}

/// Gemini LLM construction and token estimation use the reference's structured-output rules.
#[tokio::test]
async fn gemini_llm_uses_reference_output_policy() {
    use rath::llm::{LlmOptions, Message, ResponseFormat, ToolDefinition};

    if !fixture("gemini_llm_uses_reference_output_policy") {
        return;
    }
    let target = "gemini:///gemini-9-fixture";
    let reference = "gemini:///gemini-2.5-flash";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(target, reference)
        .unwrap();
    let locator = format!("{target}?api_key_env=RATH_COMPATIBLE_MODEL_TEST_KEY");
    let options = LlmOptions::default().with_tools(vec![ToolDefinition::new(
        "lookup".into(),
        "Lookup".into(),
        json!({"type":"object"}),
    )]);
    let incompatible = options.clone().with_response_format(ResponseFormat::Json);
    let err = registry.llm(&locator, incompatible).await.err().unwrap();
    assert_eq!(err.kind(), ErrorKind::UnsupportedCapability);
    let options = options.with_output_schema(json!({"type":"string"}));
    let reference_client = registry
        .llm(
            &format!("{reference}?api_key_env=RATH_COMPATIBLE_MODEL_TEST_KEY"),
            options.clone(),
        )
        .await
        .unwrap();
    let client = registry.llm(&locator, options).await.unwrap();
    assert_eq!(client.model_url().model(), "gemini-9-fixture");
    let history = [Message::user("hello")];
    assert_eq!(
        client.estimate_tokens(&history).unwrap().input_tokens,
        reference_client
            .estimate_tokens(&history)
            .unwrap()
            .input_tokens
    );
}

/// The same portable settings select provider-native ratio and count fields without extra POSTs.
#[tokio::test]
async fn portable_output_controls_switch_by_locator() {
    use rath::images::{Canvas, ImageFormat, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("portable_output_controls_switch_by_locator") {
        return;
    }
    let request = ImageRequest::new("portrait".into()).with_settings(
        ImageSettings::default()
            .with_canvas(Canvas::aspect_ratio(8, 6))
            .with_count(2)
            .with_format(ImageFormat::Png),
    );
    for (model, key, ratio) in [
        (
            "fal:///blackforestlabs/flux-3/klein/text-to-image",
            "image_size",
            "landscape_4_3",
        ),
        (
            "fal:///bytedance/seedream/v5/pro/text-to-image",
            "image_size",
            "landscape_4_3",
        ),
        (
            "fal:///fal-ai/flux-2/klein/9b",
            "image_size",
            "landscape_4_3",
        ),
        ("fal:///openai/gpt-image-2", "image_size", "landscape_4_3"),
        ("fal:///fal-ai/nano-banana-2", "aspect_ratio", "4:3"),
        ("fal:///fal-ai/nano-banana-pro", "aspect_ratio", "4:3"),
        ("openrouter:///qwen/qwen-image-3-pro", "aspect_ratio", "4:3"),
    ] {
        let fal = model.starts_with("fal:");
        let item = json!({"url":"https://asset.example/file.png"});
        let results = vec![item; 2];
        let raw = if fal {
            json!({"images":results})
        } else {
            json!({"data":results})
        };
        let (base, calls) = serve(vec![reply(raw)]);
        let client = ImageOptions::default()
            .create(&endpoint(model, &base))
            .await
            .unwrap();
        client.validate(&request).unwrap();
        let response = client.generate_image(&request).await.unwrap();
        assert_eq!(response.images.len(), 2);
        let sent = body(&calls.try_recv().unwrap());
        assert_eq!(sent[key], ratio);
        assert_eq!(sent[if fal { "num_images" } else { "n" }], 2);
        if fal {
            assert_eq!(sent["output_format"], "png");
        } else {
            assert!(sent.get("output_format").is_none());
        }
        assert!(calls.try_recv().is_err());
    }
}

/// A serialized source and mask preserve roles on a registered compatible GPT Image edit route.
#[tokio::test]
async fn masked_image_roles_survive_restore() {
    use rath::images::{ImageData, ImageOptions, ImageRequest};
    if !fixture("masked_image_roles_survive_restore") {
        return;
    }
    let url = "https://asset.example/source.png";
    let mask = "https://asset.example/mask.png";
    let request = ImageRequest::new("replace the cup".into()).with_masked_edit(
        ImageData::Url { url: url.into() },
        ImageData::Url { url: mask.into() },
    );
    let request: ImageRequest =
        serde_json::from_value(serde_json::to_value(request).unwrap()).unwrap();
    let (base, calls) = serve(vec![reply(json!({"images":[{"url":url}]}))]);
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model("fal:///example/edit-next", "fal:///openai/gpt-image-2/edit")
        .unwrap();
    let client = registry
        .image(
            &endpoint("fal:///example/edit-next", &base),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    client
        .with_provider_header("x-work", "mask")
        .unwrap()
        .generate_image(&request)
        .await
        .unwrap();
    let wire = calls.try_recv().unwrap();
    assert!(wire.starts_with("POST /example/edit-next "));
    let sent = body(&wire);
    assert_eq!(sent["image_urls"], json!([url]));
    assert_eq!(sent["mask_url"], mask);
    assert!(sent.get("masked_edit").is_none());
}

/// Portable settings reject unsupported controls, invalid values and conflicting native inputs locally.
#[tokio::test]
async fn image_controls_fail_locally() {
    use rath::images::{Canvas, ImageData, ImageFormat, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("image_controls_fail_locally") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    let request = ImageRequest::new("paint".into());
    let settings = ImageSettings::default();
    let source = ImageData::Url {
        url: "https://asset.example/source.png".into(),
    };
    let masked = request
        .clone()
        .with_masked_edit(source.clone(), source.clone());
    let count = |n| {
        request
            .clone()
            .with_settings(settings.clone().with_count(n))
    };
    let format = |f| {
        request
            .clone()
            .with_settings(settings.clone().with_format(f))
    };
    let ratio = |w, h| {
        request
            .clone()
            .with_settings(settings.clone().with_canvas(Canvas::aspect_ratio(w, h)))
    };
    let gpt = "fal:///openai/gpt-image-2/edit";
    let flux = "fal:///blackforestlabs/flux-3/klein/text-to-image";
    let qwen = "openrouter:///qwen/qwen-image-3-pro";
    let gemini = "gemini:///gemini-3.1-flash-image";
    use ErrorKind::{UnsupportedCapability as Unsupported, Validation};
    for (model, req, defaults, kind) in [
        (flux, count(0), json!({}), Validation),
        (flux, count(5), json!({}), Unsupported),
        (flux, count(1), json!({"num_images":1}), Validation),
        (flux, ratio(0, 1), json!({}), Validation),
        (flux, ratio(17, 2), json!({}), Unsupported),
        (
            flux,
            ratio(1, 1).with_size("1K".into()),
            json!({}),
            Validation,
        ),
        (
            "fal:///bytedance/seedream/v5/pro/text-to-image",
            format(ImageFormat::WebP),
            json!({}),
            Unsupported,
        ),
        (
            gpt,
            masked.clone().with_provider_config(json!({"mask_url":"x"})),
            json!({}),
            Validation,
        ),
        (
            gpt,
            masked.clone().with_references([source.clone()]),
            json!({}),
            Unsupported,
        ),
        (flux, masked.clone(), json!({}), Unsupported),
        (qwen, masked, json!({}), Unsupported),
        (qwen, count(7), json!({}), Unsupported),
        (qwen, count(1), json!({"n":1}), Validation),
        (qwen, format(ImageFormat::WebP), json!({}), Unsupported),
        (
            gemini,
            ratio(16, 9),
            json!({"generationConfig":{"imageConfig":{"aspectRatio":"1:1"}}}),
            Validation,
        ),
        (gemini, count(2), json!({}), Unsupported),
        (
            gemini,
            request.with_references([source]),
            json!({}),
            Unsupported,
        ),
    ] {
        let client = ImageOptions::default()
            .with_provider_config(defaults)
            .create(&endpoint(model, &base))
            .await
            .unwrap();
        assert_eq!(client.validate(&req).unwrap_err().kind(), kind, "{model}");
        assert_eq!(
            client.generate_image(&req).await.unwrap_err().kind(),
            kind,
            "{model}"
        );
    }
    assert!(calls.try_recv().is_err());
}

/// Gemini keeps inline reference order and encodes a requested ratio next to native resolution.
#[tokio::test]
async fn gemini_inline_image_references_and_ratio() {
    use rath::images::{Canvas, ImageData, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("gemini_inline_image_references_and_ratio") {
        return;
    }
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a9N8AAAAASUVORK5CYII=";
    let reply_part = json!({"inlineData":{"mimeType":"image/png","data":png}});
    let (base, calls) = serve(vec![reply(
        json!({"candidates":[{"finishReason":"STOP","content":{"parts":[reply_part]}}]}),
    )]);
    let request = ImageRequest::new("compose".into())
        .with_references([
            ImageData::Base64 {
                mime_type: "image/png".into(),
                data: png.into(),
            },
            ImageData::Base64 {
                mime_type: "image/jpeg".into(),
                data: "/9j/".into(),
            },
        ])
        .with_settings(
            ImageSettings::default()
                .with_count(1)
                .with_canvas(Canvas::aspect_ratio(32, 18)),
        );
    let client = ImageOptions::default()
        .with_provider_config(json!({"generationConfig":{"imageConfig":{"imageSize":"2K"}}}))
        .create(&endpoint("gemini:///gemini-3.1-flash-image", &base))
        .await
        .unwrap();
    client.generate_image(&request).await.unwrap();
    let sent = body(&calls.try_recv().unwrap());
    assert_eq!(
        sent["generationConfig"]["imageConfig"],
        json!({"imageSize":"2K","aspectRatio":"16:9"})
    );
    assert_eq!(sent["contents"][0]["parts"][1]["inlineData"]["data"], png);
    assert_eq!(
        sent["contents"][0]["parts"][2]["inlineData"]["data"],
        "/9j/"
    );
}

/// An incomplete paid batch reports the response error without another generation attempt.
#[tokio::test]
async fn incomplete_image_batch_is_terminal() {
    use rath::images::{ImageOptions, ImageRequest, ImageSettings};
    if !fixture("incomplete_image_batch_is_terminal") {
        return;
    }
    let (base, calls) = serve(vec![reply(
        json!({"images":[{"url":"https://asset.example/1.png"}]}),
    )]);
    let model = "fal:///bytedance/seedream/v5/pro/text-to-image";
    let client = ImageOptions::default()
        .create(&endpoint(model, &base))
        .await
        .unwrap();
    let request =
        ImageRequest::new("two".into()).with_settings(ImageSettings::default().with_count(2));
    let error = client.generate_image(&request).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(calls.try_iter().count(), 1);
}

/// Native formats survive serialization and the header-bearing call rejects conflicting inline MIME.
#[tokio::test]
async fn portable_image_encoding_is_checked() {
    use rath::images::{ImageFormat, ImageOptions, ImageRequest, ImageSettings};
    if !fixture("portable_image_encoding_is_checked") {
        return;
    }
    let route = "fal:///blackforestlabs/flux-3/klein/text-to-image";
    for (format, wire_name) in [(ImageFormat::Jpeg, "jpeg"), (ImageFormat::WebP, "webp")] {
        let request = ImageRequest::new("fox".into())
            .with_settings(ImageSettings::default().with_format(format));
        let saved = serde_json::to_value(&request).unwrap();
        assert_eq!(saved["settings"]["format"], wire_name);
        let request = serde_json::from_value(saved).unwrap();
        let item = json!({"base64":"aW1hZ2U=","content_type":"image/png"});
        let (base, calls) = serve(vec![reply(json!({"images":[item]}))]);
        let client = ImageOptions::default()
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        let error = client
            .with_provider_header("x-work", "format")
            .unwrap()
            .generate_image(&request)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidResponse);
        let sent = body(&calls.try_recv().unwrap());
        assert_eq!(sent["output_format"], wire_name);
    }
}

/// The exact same restored frame request produces equivalent output controls on all three transports.
#[tokio::test]
async fn portable_video_switches_by_locator() {
    use rath::images::ImageData;
    use rath::video::{Canvas, VideoInput, VideoOptions, VideoRequest, VideoSettings};
    if !fixture("portable_video_switches_by_locator") {
        return;
    }
    let image = |data: &str| ImageData::Base64 {
        mime_type: "image/png".into(),
        data: data.into(),
    };
    let request = VideoRequest::new(
        "Follow the boat".into(),
        VideoInput::ImageToVideo {
            start_image: image("YQ=="),
            end_image: Some(image("Yg==")),
        },
    )
    .with_settings(
        VideoSettings::default()
            .with_canvas(Canvas::exact(1280, 720))
            .with_duration_seconds(8)
            .with_generate_audio(true),
    );
    let saved = serde_json::to_vec(&request).unwrap();
    let request: VideoRequest = serde_json::from_slice(&saved).unwrap();
    let fal = "fal:///fal-ai/veo3.1/fast/first-last-frame-to-video";
    let openrouter = "openrouter:///google/veo-3.1";
    let gemini = "gemini:///veo-3.1-generate-preview";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model("openrouter:///example/new-veo", openrouter)
        .unwrap();
    for route in [fal, gemini, openrouter, "openrouter:///example/new-veo"] {
        let model = route.split_once(":///").unwrap().1;
        let (acknowledged, options) = if route == fal {
            (ack("fal-ai/veo3.1"), json!({"seed":17}))
        } else if route == gemini {
            (
                json!({"name":format!("models/{model}/operations/job")}),
                json!({"parameters":{"negativePrompt":"rain"}}),
            )
        } else {
            (
                json!({"id":"job","polling_url":"/videos/job","status":"pending"}),
                json!({"seed":17}),
            )
        };
        let (base, calls) = serve(vec![reply(acknowledged)]);
        let client = registry
            .video(
                &endpoint(route, &base),
                VideoOptions::default().with_provider_config(options),
            )
            .await
            .unwrap();
        client.validate(&request).unwrap();
        let receipt = client
            .with_provider_header("X-Work", "portable-video")
            .unwrap()
            .submit(&request)
            .await
            .unwrap();
        assert_eq!(receipt.provider_model, model);
        let wire = calls.try_recv().unwrap();
        assert!(wire.to_ascii_lowercase().contains("x-work: portable-video"));
        let sent = body(&wire);
        assert!(sent.get("settings").is_none());
        assert_frame_request(route, &sent);
        assert!(calls.try_recv().is_err());
    }
}

/// Checks each provider's native representation of the same frame request.
fn assert_frame_request(route: &str, sent: &Value) {
    if route.starts_with("fal:") {
        assert_eq!(sent["first_frame_url"], "data:image/png;base64,YQ==");
        assert_eq!(sent["last_frame_url"], "data:image/png;base64,Yg==");
        assert_eq!(sent["duration"], "8s");
        assert_eq!(sent["resolution"], "720p");
        assert_eq!(sent["aspect_ratio"], "16:9");
        assert_eq!(sent["generate_audio"], true);
        assert_eq!(sent["seed"], 17);
    } else if route.starts_with("gemini:") {
        let instance = &sent["instances"][0];
        assert_eq!(instance["image"]["bytesBase64Encoded"], "YQ==");
        assert_eq!(instance["lastFrame"]["bytesBase64Encoded"], "Yg==");
        assert_eq!(
            sent["parameters"],
            json!({"negativePrompt":"rain","durationSeconds":8,"resolution":"720p","aspectRatio":"16:9"})
        );
    } else {
        assert_eq!(sent["model"], route.split_once(":///").unwrap().1);
        assert_eq!(sent["frame_images"][0]["frame_type"], "first_frame");
        assert_eq!(
            sent["frame_images"][0]["image_url"]["url"],
            "data:image/png;base64,YQ=="
        );
        assert_eq!(sent["frame_images"][1]["frame_type"], "last_frame");
        assert_eq!(
            sent["frame_images"][1]["image_url"]["url"],
            "data:image/png;base64,Yg=="
        );
        assert_eq!(sent["size"], "1280x720");
        assert_eq!(sent["duration"], 8);
        assert_eq!(sent["generate_audio"], true);
        assert_eq!(sent["seed"], 17);
    }
}

/// Mixed references survive serialization and reach OpenRouter in the supplied order.
#[tokio::test]
async fn portable_video_keeps_reference_order() {
    use rath::images::ImageData;
    use rath::video::{VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest};
    if !fixture("portable_video_keeps_reference_order") {
        return;
    }
    let (a, b, c) = (
        "https://asset.example/a.png",
        "https://asset.example/b.mp4",
        "https://asset.example/c.png",
    );
    let refs = vec![
        VideoReference::Image(ImageData::Url { url: a.into() }),
        VideoReference::Video(VideoData::Url { url: b.into() }),
        VideoReference::Image(ImageData::Url { url: c.into() }),
    ];
    let request = VideoRequest::new(
        "Use the references in order".into(),
        VideoInput::ReferenceToVideo { references: refs },
    )
    .with_provider_config(json!({"seed":47}));
    let restored = serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    for route in [
        "openrouter:///bytedance/seedance-2.0",
        "openrouter:///bytedance/seedance-2.5",
    ] {
        let (base, calls) = serve(vec![reply(
            json!({"id":"job","polling_url":"/videos/job","status":"pending"}),
        )]);
        let client = VideoOptions::default()
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        client.submit(&restored).await.unwrap();
        let sent = body(&calls.try_recv().unwrap());
        assert_eq!(
            sent["input_references"],
            json!([
                {"type":"image_url","image_url":{"url":a}},{"type":"video_url","video_url":{"url":b}},{"type":"image_url","image_url":{"url":c}}
            ])
        );
        assert_eq!(sent["task"], "generate");
        assert_eq!(sent["seed"], 47);
        assert!(sent.get("frame_images").is_none());
        assert!(sent.get("duration").is_none());
    }
}

/// Adapters with image-only guidance preserve the same asset order and never invent boundary frames.
#[tokio::test]
async fn portable_video_image_guidance() {
    use rath::images::ImageData;
    use rath::video::{VideoInput, VideoOptions, VideoReference, VideoRequest};
    if !fixture("portable_video_image_guidance") {
        return;
    }
    let images = ["YQ==", "Yg=="].map(|s| {
        VideoReference::Image(ImageData::Base64 {
            mime_type: "image/png".into(),
            data: s.into(),
        })
    });
    let request = VideoRequest::new(
        "Match the lighting".into(),
        VideoInput::ReferenceToVideo {
            references: images.into(),
        },
    );
    for (model, acknowledged, is_fal) in [
        (
            "fal:///bytedance/seedance-2.5/us/reference-to-video",
            ack("bytedance/seedance-2.5"),
            true,
        ),
        (
            "gemini:///veo-3.1-generate-preview",
            json!({"name":"models/veo-3.1-generate-preview/operations/job"}),
            false,
        ),
    ] {
        let (base, calls) = serve(vec![reply(acknowledged)]);
        let client = VideoOptions::default()
            .create(&endpoint(model, &base))
            .await
            .unwrap();
        client.submit(&request).await.unwrap();
        let sent = body(&calls.try_recv().unwrap());
        if is_fal {
            assert_eq!(
                sent["image_urls"],
                json!(["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="])
            );
            assert_eq!(sent["task"], "reference");
            assert!(sent.get("first_frame_url").is_none());
        } else {
            let input = &sent["instances"][0];
            assert_eq!(input["referenceImages"][0]["referenceType"], "asset");
            assert_eq!(
                input["referenceImages"][0]["image"]["inlineData"]["data"],
                "YQ=="
            );
            assert_eq!(
                input["referenceImages"][1]["image"]["inlineData"]["data"],
                "Yg=="
            );
            assert!(input.get("image").is_none());
        }
    }
}

/// Both submission paths must report the same local rejection as validation.
async fn assert_video_rejected(
    base: &str,
    route: &str,
    request: rath::video::VideoRequest,
    native: Value,
    kind: ErrorKind,
) {
    let client = rath::video::VideoOptions::default()
        .with_provider_config(native)
        .create(&endpoint(route, base))
        .await
        .unwrap();
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        kind,
        "{route}"
    );
    assert_eq!(
        client.submit(&request).await.unwrap_err().kind(),
        kind,
        "{route}"
    );
    let call = client.with_provider_header("x-work", "invalid").unwrap();
    assert_eq!(
        call.submit(&request).await.unwrap_err().kind(),
        kind,
        "{route}"
    );
}

/// Missing, unsupported and excessive media references fail before transport.
#[tokio::test]
async fn portable_video_rejects_incompatible_media() {
    use ErrorKind::{UnsupportedCapability as Unsupported, Validation};
    use rath::images::ImageData;
    use rath::video::{VideoData, VideoInput, VideoReference, VideoRequest};
    if !fixture("portable_video_rejects_incompatible_media") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    let image = ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "YQ==".into(),
    };
    let frames = |end| {
        VideoRequest::new(
            "Pan".into(),
            VideoInput::ImageToVideo {
                start_image: image.clone(),
                end_image: end,
            },
        )
    };
    let refs =
        |references| VideoRequest::new("Pan".into(), VideoInput::ReferenceToVideo { references });
    let mixed = refs(vec![
        VideoReference::Image(image.clone()),
        VideoReference::Video(VideoData::Url {
            url: "https://asset.example/b.mp4".into(),
        }),
    ]);
    for (route, request, kind) in [
        (
            "fal:///fal-ai/veo3.1/fast/first-last-frame-to-video",
            frames(None),
            Unsupported,
        ),
        (
            "fal:///fal-ai/wan/v2.2-5b/image-to-video",
            frames(Some(image.clone())),
            Unsupported,
        ),
        (
            "openrouter:///tbc/mischief-1",
            frames(Some(image.clone())),
            Unsupported,
        ),
        (
            "fal:///bytedance/seedance-2.5/us/reference-to-video",
            mixed,
            Unsupported,
        ),
        ("openrouter:///google/veo-3.1", refs(vec![]), Validation),
        (
            "gemini:///veo-3.1-generate-preview",
            refs(vec![VideoReference::Image(image); 4]),
            Unsupported,
        ),
    ] {
        assert_video_rejected(&base, route, request, json!({}), kind).await;
    }
    assert!(calls.try_recv().is_err());
}

/// Unsupported output controls and duplicate native fields fail without issuing a POST.
#[tokio::test]
async fn portable_video_fails_before_transport() {
    use ErrorKind::{UnsupportedCapability as Unsupported, Validation};
    use rath::video::{Canvas, VideoInput, VideoRequest, VideoSettings};
    if !fixture("portable_video_fails_before_transport") {
        return;
    }
    let text = VideoRequest::new("Pan slowly".into(), VideoInput::TextToVideo);
    let duration = |s| {
        text.clone()
            .with_settings(VideoSettings::default().with_duration_seconds(s))
    };
    let canvas = |c| {
        text.clone()
            .with_settings(VideoSettings::default().with_canvas(c))
    };
    let silent = text
        .clone()
        .with_settings(VideoSettings::default().with_generate_audio(false));
    let gemini = "gemini:///veo-3.1-generate-preview";
    let or = "openrouter:///google/veo-3.1";
    let (base, calls) = serve(vec![reply(json!({}))]);
    for (route, request, config, kind) in [
        (or, duration(0), json!({}), Validation),
        (or, duration(7), json!({}), Unsupported),
        (
            or,
            duration(8).with_provider_config(json!({"duration":8})),
            json!({}),
            Validation,
        ),
        (or, canvas(Canvas::exact(17, 17)), json!({}), Unsupported),
        (
            or,
            canvas(Canvas::aspect_ratio(0, 1)),
            json!({}),
            Validation,
        ),
        (
            "fal:///fal-ai/kling-video/v3/pro/text-to-video",
            duration(8),
            json!({"duration":"8"}),
            Validation,
        ),
        (gemini, silent, json!({}), Unsupported),
        (
            gemini,
            duration(6),
            json!({"parameters":{"durationSeconds":8}}),
            Validation,
        ),
    ] {
        assert_video_rejected(&base, route, request, config, kind).await;
    }
    assert!(calls.try_recv().is_err());
}

/// A saved utterance, including native voice controls, works unchanged on MiniMax HD and Turbo.
#[tokio::test]
async fn portable_tts_switches_by_locator() {
    use rath::audio::{
        tts::{TtsFormat, TtsOptions, TtsRequest, TtsSettings},
        voice::Voice,
    };
    if !fixture("portable_tts_switches_by_locator") {
        return;
    }
    let request = TtsRequest::new("The last train leaves at nine.".into())
        .with_voice(Voice::id("fal/minimax/speech-2.8-hd", "Wise_Woman"))
        .with_settings(
            TtsSettings::default()
                .with_speed(0.9)
                .with_format(TtsFormat::Mp3),
        )
        .with_provider_config(json!({"voice_setting":{"emotion":"sad"}}))
        .with_webhook_url("https://app.example/done".into());
    let restored: TtsRequest =
        serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
    let (base, calls) = serve(vec![reply(ack("fal-ai/minimax")); 2]);
    let options = TtsOptions::default().with_provider_config(
        json!({"audio_setting":{"sample_rate":32000},"language_boost":"English"}),
    );
    for name in ["speech-2.8-hd", "speech-2.8-turbo"] {
        let model = format!("fal-ai/minimax/{name}");
        let client = options
            .clone()
            .create(&endpoint(&format!("fal:///{model}"), &base))
            .await
            .unwrap();
        client.validate(&restored).unwrap();
        let rath::Submission::Queued(job) = client.submit(&restored).await.unwrap() else {
            panic!("expected a receipt");
        };
        assert_eq!(job.provider_model, model);
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with(&format!("POST /{model}?fal_webhook=")));
        assert_eq!(
            body(&wire),
            json!({
                "prompt":"The last train leaves at nine.",
                "voice_setting":{"voice_id":"Wise_Woman","speed":0.9,"emotion":"sad"},
                "language_boost":"English","audio_setting":{"sample_rate":32000,"format":"mp3"},"output_format":"url"
            })
        );
    }
    assert!(calls.try_recv().is_err());
}

/// Conflicting, malformed and unsupported settings fail identically on normal and header-bearing submissions.
#[tokio::test]
async fn portable_tts_rejects_before_submission() {
    use ErrorKind::{UnsupportedCapability as Unsupported, Validation};
    use rath::audio::tts::{TtsFormat, TtsOptions, TtsRequest, TtsSettings};
    if !fixture("portable_tts_rejects_before_submission") {
        return;
    }
    let model = "fal:///fal-ai/minimax/speech-2.8-hd";
    let (base, calls) = serve(vec![reply(json!({}))]);
    let request = || TtsRequest::new("Hello".into());
    let speed = |s| request().with_settings(TtsSettings::default().with_speed(s));
    let format = |f| request().with_settings(TtsSettings::default().with_format(f));
    let language = |l| request().with_settings(TtsSettings::default().with_language(l));
    for (route, request, config, kind) in [
        (model, speed(0.0), json!({}), Validation),
        (model, speed(f64::NAN), json!({}), Validation),
        (model, speed(2.1), json!({}), Unsupported),
        (
            model,
            speed(1.1).with_provider_config(json!({"voice_setting":{"speed":1.1}})),
            json!({}),
            Validation,
        ),
        (
            model,
            speed(1.1).with_provider_config(json!({"voice_setting":{"emotion":"happy"}})),
            json!({"voice_setting":{"speed":1.1}}),
            Validation,
        ),
        (
            model,
            format(TtsFormat::Mp3),
            json!({"audio_setting":{"format":"flac"}}),
            Validation,
        ),
        (model, format(TtsFormat::Wav), json!({}), Unsupported),
        (
            model,
            language("hi-IN"),
            json!({"language_boost":"Hindi"}),
            Unsupported,
        ),
        (
            model,
            speed(1.0),
            json!({"voice_setting":"oops"}),
            Validation,
        ),
        (
            model,
            format(TtsFormat::Mp3).with_format("flac".into()),
            json!({}),
            Validation,
        ),
        (
            "gemini:///gemini-3.8-flash-tts",
            language("hi-IN"),
            json!({"generationConfig":{"speechConfig":{"languageCode":"en-US"}}}),
            Validation,
        ),
        (
            "openrouter:///hexgrad/kokoro-82m",
            format(TtsFormat::Flac),
            json!({}),
            Unsupported,
        ),
        (
            "openai:///tts-1",
            speed(1.0),
            json!({"speed":1}),
            Validation,
        ),
    ] {
        let client = TtsOptions::default()
            .with_provider_config(config)
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        assert_eq!(
            client.validate(&request).unwrap_err().kind(),
            kind,
            "{route}"
        );
        assert_eq!(
            client.submit(&request).await.unwrap_err().kind(),
            kind,
            "{route}"
        );
        let call = client.with_provider_header("x-work", "check").unwrap();
        assert_eq!(
            call.submit(&request).await.unwrap_err().kind(),
            kind,
            "{route}"
        );
    }
    assert!(serde_json::to_vec(&speed(f64::NAN)).is_err());
    assert!(calls.try_recv().is_err());
}

/// Previously saved provider-specific presets and language/format overrides keep their original wire behavior.
#[tokio::test]
async fn saved_tts_requests_keep_native_formats() {
    use rath::audio::tts::{TtsOptions, TtsRequest};
    if !fixture("saved_tts_requests_keep_native_formats") {
        return;
    }
    let saved = json!({"input":"Hello","voice":{"scope":"elevenlabs","data":{"kind":"id","value":"voice123"}},
        "format":"mp3_22050_32","language":null,"instructions":null,"provider_config":{"voice_settings":{"stability":0.4}}});
    let request: TtsRequest = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), saved);
    assert_eq!(request.format(), Some("mp3_22050_32"));
    let (base, calls) = serve(vec![(200, "audio/mpeg", "audio".into())]);
    let client = TtsOptions::default()
        .create(&endpoint("elevenlabs:///eleven_multilingual_v2", &base))
        .await
        .unwrap();
    client.submit(&request).await.unwrap();
    let wire = calls.try_recv().unwrap();
    assert!(wire.contains("text-to-speech/voice123?output_format=mp3_22050_32 "));
    assert_eq!(body(&wire)["voice_settings"]["stability"], 0.4);

    let (base, calls) = serve(vec![reply(
        json!({"candidates":[{"finishReason":"STOP","content":{"parts":[{"inlineData":{"mimeType":"audio/L16;rate=24000","data":"AQI="}}]}}]}),
    )]);
    let saved = json!({"input":"Hello","language":"hi-IN","format":"pcm","instructions":"Speak softly.",
        "provider_config":{"generationConfig":{"speechConfig":{"languageCode":"en-US"}}}});
    let request: TtsRequest = serde_json::from_value(saved).unwrap();
    let client = TtsOptions::default()
        .create(&endpoint("gemini:///gemini-3.8-flash-tts", &base))
        .await
        .unwrap();
    let rath::Submission::Complete(audio) = client.submit(&request).await.unwrap() else {
        panic!("expected direct audio");
    };
    assert_eq!(audio.data, [1, 2]);
    let sent = body(&calls.try_recv().unwrap());
    assert_eq!(
        sent["generationConfig"]["speechConfig"]["languageCode"],
        "hi-IN"
    );
    assert_eq!(
        sent["contents"][0]["parts"][0]["speechMetadata"]["style"],
        "Speak softly."
    );
}

/// The shared direct speech adapters send only the native fields for the selected encoding and speed.
#[tokio::test]
async fn portable_tts_direct_models() {
    use rath::audio::tts::{TtsFormat, TtsOptions, TtsRequest, TtsSettings};
    use rath::audio::voice::Voice;
    if !fixture("portable_tts_direct_models") {
        return;
    }
    for (model, scope, voice) in [
        ("openai:///tts-1-hd", "openai", "alloy"),
        (
            "openrouter:///hexgrad/kokoro-82m",
            "openrouter/hexgrad/kokoro-82m",
            "af_alloy",
        ),
        (
            "elevenlabs:///eleven_multilingual_v2",
            "elevenlabs",
            "voice123",
        ),
    ] {
        let (base, calls) = serve(vec![(200, "audio/mpeg", "audio".into())]);
        let request = TtsRequest::new("Hello".into())
            .with_voice(Voice::id(scope, voice))
            .with_settings(
                TtsSettings::default()
                    .with_format(TtsFormat::Mp3)
                    .with_speed(0.9),
            );
        let client = TtsOptions::default()
            .create(&endpoint(model, &base))
            .await
            .unwrap();
        client.validate(&request).unwrap();
        client
            .with_provider_header("x-work", "tts")
            .unwrap()
            .submit(&request)
            .await
            .unwrap();
        let wire = calls.try_recv().unwrap();
        assert!(wire.to_ascii_lowercase().contains("x-work: tts"));
        let sent = body(&wire);
        assert!(sent.get("settings").is_none());
        if scope == "elevenlabs" {
            assert!(wire.contains("output_format=mp3_44100_128 "));
            assert_eq!(sent["voice_settings"]["speed"], 0.9);
        } else {
            assert_eq!(sent["response_format"], "mp3");
            assert_eq!(sent["speed"], 0.9);
        }
    }
}

/// New language settings reach Gemini and Qwen, with encoding and native delivery options kept distinct.
#[tokio::test]
async fn portable_tts_maps_language_and_encoding() {
    use rath::audio::tts::{TtsFormat, TtsOptions, TtsRequest, TtsSettings};
    if !fixture("portable_tts_maps_language_and_encoding") {
        return;
    }
    let (base, calls) = serve(vec![reply(
        json!({"candidates":[{"finishReason":"STOP","content":{"parts":[{"inlineData":{"mimeType":"audio/L16;rate=24000","data":"AQI="}}]}}]}),
    )]);
    let req = TtsRequest::new("नमस्ते".into())
        .with_settings(
            TtsSettings::default()
                .with_language("hi-IN")
                .with_format(TtsFormat::Wav),
        )
        .with_provider_config(json!({"generationConfig":{"temperature":0.5}}));
    let client = TtsOptions::default()
        .create(&endpoint("gemini:///gemini-3.8-flash-tts", &base))
        .await
        .unwrap();
    let rath::Submission::Complete(audio) = client.submit(&req).await.unwrap() else {
        panic!("expected direct audio");
    };
    assert!(audio.data.starts_with(b"RIFF"));
    let sent = body(&calls.try_recv().unwrap());
    assert_eq!(
        sent["generationConfig"]["speechConfig"]["languageCode"],
        "hi-IN"
    );
    assert_eq!(sent["generationConfig"]["temperature"], 0.5);

    let (base, calls) = serve(vec![reply(ack("fal-ai/qwen-3-tts"))]);
    let req =
        TtsRequest::new("bonjour".into()).with_settings(TtsSettings::default().with_language("fr"));
    let client = TtsOptions::default()
        .create(&endpoint(
            "fal:///fal-ai/qwen-3-tts/text-to-speech/1.7b",
            &base,
        ))
        .await
        .unwrap();
    client.submit(&req).await.unwrap();
    assert_eq!(body(&calls.try_recv().unwrap())["language"], "French");
}

/// One restored score and identical native options are submitted to both models by changing only the locator.
#[tokio::test]
async fn portable_music_switches_by_locator() {
    use rath::audio::music::{MusicDuration, MusicSettings};
    if !fixture("portable_music_switches_by_locator") {
        return;
    }
    let brief = "A quiet piano trio under the station farewell.";
    let request = MusicRequest::new(brief.into())
        .with_settings(
            MusicSettings::default()
                .with_duration(MusicDuration::TargetSeconds(30.0))
                .with_instrumental(true),
        )
        .with_provider_config(json!({"enable_safety_checker":true}))
        .with_webhook_url("https://app.example/done".into());
    let restored: MusicRequest =
        serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
    let options = MusicOptions::default();
    let (base, calls) = serve(vec![
        reply(ack("elevenlabs/music")),
        reply(json!({"status":"COMPLETED"})),
        reply(
            json!({"audio":{"url":"https://media.example/score.mp3","content_type":"audio/mpeg"}}),
        ),
        reply(ack("fal-ai/ace-step")),
        reply(json!({"status":"COMPLETED"})),
        reply(
            json!({"audio":{"url":"https://media.example/score.wav","content_type":"audio/wav"}}),
        ),
    ]);
    for (model, expected) in [
        (
            "elevenlabs/music/v2.5",
            json!({"prompt":brief,"music_length_ms":30000,"force_instrumental":true,"output_format":"mp3_44100_128","enable_safety_checker":true}),
        ),
        (
            "fal-ai/ace-step/prompt-to-audio",
            json!({"prompt":brief,"duration":30.0,"instrumental":true,"enable_safety_checker":true}),
        ),
    ] {
        let client = options
            .clone()
            .create(&endpoint(&format!("fal:///{model}"), &base))
            .await
            .unwrap();
        client.validate(&restored).unwrap();
        assert!(calls.try_recv().is_err());
        let rath::Submission::Queued(receipt) = client.submit(&restored).await.unwrap() else {
            panic!("expected queued music")
        };
        assert_eq!(receipt.provider_model, model);
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with(&format!("POST /{model}?fal_webhook=")));
        assert_eq!(body(&wire), expected);
        assert!(matches!(
            client.poll(&receipt).await.unwrap(),
            JobStatus::Succeeded(_)
        ));
        assert!(calls.try_recv().unwrap().starts_with("GET "));
        assert!(calls.try_recv().unwrap().starts_with("GET "));
    }
    assert!(calls.try_recv().is_err());
}

/// The cap and prompt hint map independently, and older saved requests preserve their endpoint-specific precedence.
#[tokio::test]
async fn music_timing_contracts_and_saved_requests() {
    use rath::audio::music::{MusicDuration, MusicSettings};
    if !fixture("music_timing_contracts_and_saved_requests") {
        return;
    }
    let legacy = json!({"prompt":"jazz", "duration_seconds":30.0, "instrumental":true, "provider_config":null});
    let saved: MusicRequest = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(&saved).unwrap(), legacy);
    let brief = MusicRequest::new("jazz".into());
    let cap = MusicSettings::default().with_duration(MusicDuration::MaxSeconds(30.0));
    let hint = MusicSettings::default().with_duration(MusicDuration::PromptHintSeconds(30.0));
    for (model, queue, request, expected) in [
        (
            "minimax/music-3",
            "minimax/music-3",
            brief.clone().with_settings(cap.with_instrumental(true)),
            json!({"prompt":"jazz","duration":30.0,"lyrics":"[instrumental]"}),
        ),
        (
            "minimax/music-3",
            "minimax/music-3",
            brief
                .clone()
                .with_settings(cap.with_instrumental(false))
                .with_provider_config(json!({"lyrics":"Walking home"})),
            json!({"prompt":"jazz","duration":30.0,"lyrics":"Walking home"}),
        ),
        (
            "google/lyria-3.5",
            "google/lyria-3.5",
            brief.with_settings(hint),
            json!({"prompt":"Target duration: 30 seconds.\njazz"}),
        ),
        (
            "google/lyria-3.5",
            "google/lyria-3.5",
            saved.clone(),
            json!({"prompt":"Target duration: 30 seconds.\nCreate instrumental music without vocals or spoken words.\njazz"}),
        ),
        (
            "elevenlabs/music/v2.5",
            "elevenlabs/music",
            saved.with_provider_config(json!({"music_length_ms":4000,"force_instrumental":false})),
            json!({"prompt":"jazz","music_length_ms":30000,"force_instrumental":true,"output_format":"mp3_44100_128"}),
        ),
    ] {
        let (base, calls) = serve(vec![reply(ack(queue))]);
        let client = MusicOptions::default()
            .create(&endpoint(&format!("fal:///{model}"), &base))
            .await
            .unwrap();
        client
            .with_provider_header("X-Work", "score")
            .unwrap()
            .submit(&request)
            .await
            .unwrap();
        let wire = calls.try_recv().unwrap();
        assert!(wire.to_ascii_lowercase().contains("x-work: score"));
        assert_eq!(body(&wire), expected);
    }
}

/// Both preflight and submission reject unsupported semantics, malformed values and ambiguous native or legacy controls locally.
#[tokio::test]
async fn music_rejects_incompatible_or_duplicate_controls() {
    use ErrorKind::{UnsupportedCapability, Validation};
    use rath::audio::music::{MusicDuration::*, MusicSettings};
    if !fixture("music_rejects_incompatible_or_duplicate_controls") {
        return;
    }
    let settings = MusicSettings::default();
    let brief = MusicRequest::new("jazz".into());
    let timed = |duration| {
        brief
            .clone()
            .with_settings(settings.with_duration(duration))
    };
    let instrumental = brief
        .clone()
        .with_settings(settings.with_instrumental(true));
    let eleven = "elevenlabs/music/v2.5";
    let ace = "fal-ai/ace-step/prompt-to-audio";
    let lyria = "google/lyria-3.5";
    let mini = "minimax/music-3";
    let (base, calls) = serve(vec![reply(ack("unexpected/submission"))]);
    for (model, request) in [
        (eleven, timed(MaxSeconds(20.0))),
        (ace, timed(TargetSeconds(4.0))),
        (mini, timed(TargetSeconds(20.0))),
        (lyria, timed(TargetSeconds(20.0))),
        (lyria, instrumental.clone()),
    ] {
        check_music_error(
            &endpoint(&format!("fal:///{model}"), &base),
            json!({}),
            &request,
            UnsupportedCapability,
        )
        .await;
    }
    for (model, request, defaults) in [
        (ace, timed(TargetSeconds(0.0)), json!({})),
        (mini, timed(MaxSeconds(30.0)), json!({})),
        (
            eleven,
            timed(TargetSeconds(30.0)),
            json!({"music_length_ms":30000}),
        ),
        (
            ace,
            instrumental
                .clone()
                .with_provider_config(json!({"instrumental":true})),
            json!({}),
        ),
        (mini, instrumental.clone(), json!({"lyrics":"Walking home"})),
        (
            lyria,
            timed(PromptHintSeconds(20.0)),
            json!({"prompt":"another brief"}),
        ),
        (
            eleven,
            timed(TargetSeconds(30.0)).with_duration_seconds(30.0),
            json!({}),
        ),
        (ace, instrumental.with_instrumental(true), json!({})),
    ] {
        check_music_error(
            &endpoint(&format!("fal:///{model}"), &base),
            defaults,
            &request,
            Validation,
        )
        .await;
    }
    assert!(calls.try_recv().is_err());
}

/// Checks that both ordinary preflight and a header-scoped submission report the expected local error.
async fn check_music_error(
    locator: &str,
    defaults: Value,
    request: &MusicRequest,
    kind: ErrorKind,
) {
    let client = MusicOptions::default()
        .with_provider_config(defaults)
        .create(locator)
        .await
        .unwrap();
    assert_eq!(client.validate(request).unwrap_err().kind(), kind);
    assert_eq!(
        client
            .with_provider_header("X-Work", "score")
            .unwrap()
            .submit(request)
            .await
            .unwrap_err()
            .kind(),
        kind
    );
}

/// A restored ambience request keeps its native options, callback and single-poll lifecycle across both built-in SFX routes.
#[tokio::test]
async fn portable_sound_switches_by_locator() {
    use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};

    if !fixture("portable_sound_switches_by_locator") {
        return;
    }
    let brief = "Quiet station air and distant ventilation.";
    let request = SoundRequest::new(brief.into())
        .with_settings(
            SoundSettings::default()
                .with_duration_seconds(8.0)
                .with_looped(true),
        )
        .with_provider_config(json!({"prompt_influence":0.45}))
        .with_webhook_url("https://app.example/done".into());
    let restored: SoundRequest =
        serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
    let options = SoundOptions::default()
        .with_provider_config(json!({"enable_safety_checker":true,"prompt_influence":0.2}));
    let done = reply(json!({"status":"COMPLETED"}));
    let audio = reply(
        json!({"audio":{"url":"https://media.example/station.mp3","content_type":"audio/mpeg"}}),
    );
    let (base, calls) = serve(vec![
        reply(ack("fal-ai/elevenlabs")),
        done.clone(),
        audio.clone(),
        reply(ack("elevenlabs/sound-effects")),
        done,
        audio,
    ]);
    for model in [
        "fal-ai/elevenlabs/sound-effects/v2",
        "elevenlabs/sound-effects/v3",
    ] {
        let locator = endpoint(&format!("fal:///{model}"), &base);
        let client = options.clone().create(&locator).await.unwrap();
        client.validate(&restored).unwrap();
        assert!(calls.try_recv().is_err());
        let rath::Submission::Queued(receipt) = client.submit(&restored).await.unwrap() else {
            panic!("expected queued sound")
        };
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with(&format!(
            "POST /{model}?fal_webhook=https%3A%2F%2Fapp.example%2Fdone "
        )));
        assert_eq!(
            body(&wire),
            json!({"text":brief,"duration_seconds":8.0,"loop":true,
            "output_format":"mp3_44100_128","enable_safety_checker":true,"prompt_influence":0.45})
        );
        assert_eq!(receipt.provider_model, model);
        assert!(matches!(
            client.poll(&receipt).await.unwrap(),
            JobStatus::Succeeded(_)
        ));
        assert!(calls.try_recv().unwrap().starts_with("GET "));
        assert!(calls.try_recv().unwrap().starts_with("GET "));
    }
    assert!(calls.try_recv().is_err());
}

/// A 25-second request reaches v3 only. Both models validate their inclusive ranges before sending.
#[tokio::test]
async fn sound_duration_uses_bound_model_limits() {
    use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};

    if !fixture("sound_duration_uses_bound_model_limits") {
        return;
    }
    let effect = |seconds| {
        SoundRequest::new("Rising wind".into())
            .with_settings(SoundSettings::default().with_duration_seconds(seconds))
    };
    let (base, calls) = serve(vec![reply(ack("elevenlabs/sound-effects"))]);
    let long = effect(25.0);
    let v2 = SoundOptions::default()
        .create(&endpoint(
            "fal:///fal-ai/elevenlabs/sound-effects/v2",
            &base,
        ))
        .await
        .unwrap();
    let v3 = SoundOptions::default()
        .create(&endpoint("fal:///elevenlabs/sound-effects/v3", &base))
        .await
        .unwrap();
    for (client, max) in [(&v2, 22.0), (&v3, 30.0)] {
        for seconds in [0.5, max] {
            client.validate(&effect(seconds)).unwrap();
        }
        for seconds in [0.49, max + 0.01] {
            assert_eq!(
                client.validate(&effect(seconds)).unwrap_err().kind(),
                ErrorKind::UnsupportedCapability
            );
        }
    }
    assert_eq!(
        v2.validate(&long).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        v2.submit(&long).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    v3.validate(&long).unwrap();
    assert!(calls.try_recv().is_err());
    v3.submit(&long).await.unwrap();
    let wire = calls.try_recv().unwrap();
    assert!(wire.starts_with("POST /elevenlabs/sound-effects/v3 "));
    assert_eq!(body(&wire)["duration_seconds"], 25.0);
    assert!(calls.try_recv().is_err());
}

/// Saved legacy fields still override native controls; omitted settings defer to native defaults.
#[tokio::test]
async fn saved_sound_requests_keep_native_options() {
    use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};

    if !fixture("saved_sound_requests_keep_native_options") {
        return;
    }
    let saved = json!({"prompt":"A latch clicks","duration_seconds":0.7,"looped":false,
                      "provider_config":{"duration_seconds":11.0,"prompt_influence":0.4}});
    let request: SoundRequest = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), saved);
    let (base, calls) = serve(vec![
        reply(ack("fal-ai/elevenlabs")),
        reply(ack("fal-ai/elevenlabs")),
    ]);
    let client = SoundOptions::default()
        .with_provider_config(json!({"duration_seconds":2.0,"loop":true,"prompt_influence":0.1}))
        .create(&endpoint(
            "fal:///fal-ai/elevenlabs/sound-effects/v2",
            &base,
        ))
        .await
        .unwrap();
    client.submit(&request).await.unwrap();
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"text":"A latch clicks","duration_seconds":0.7,
        "loop":false,"prompt_influence":0.4,"output_format":"mp3_44100_128"})
    );
    let request = SoundRequest::new("Rain".into()).with_settings(SoundSettings::default());
    client.submit(&request).await.unwrap();
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"text":"Rain","duration_seconds":2.0,
        "loop":true,"prompt_influence":0.1,"output_format":"mp3_44100_128"})
    );
}

/// A duplicate key in either native layer or the legacy record fails before an annotated POST.
#[tokio::test]
async fn portable_sound_rejects_ambiguous_controls() {
    use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};

    if !fixture("portable_sound_rejects_ambiguous_controls") {
        return;
    }
    let (base, calls) = serve(vec![reply(ack("elevenlabs/sound-effects"))]);
    let url = endpoint("fal:///elevenlabs/sound-effects/v3", &base);
    let request = SoundRequest::new("Rain".into()).with_settings(
        SoundSettings::default()
            .with_duration_seconds(8.0)
            .with_looped(false),
    );
    for (defaults, request) in [
        (json!({"duration_seconds":8.0}), request.clone()),
        (
            json!({}),
            request.clone().with_provider_config(json!({"loop":false})),
        ),
        (json!({}), request.clone().with_duration_seconds(8.0)),
        (json!({}), request.with_looped(false)),
    ] {
        let client = SoundOptions::default()
            .with_provider_config(defaults)
            .create(&url)
            .await
            .unwrap();
        assert_eq!(
            client.validate(&request).unwrap_err().kind(),
            ErrorKind::Validation
        );
        assert_eq!(
            client
                .with_provider_header("X-Work", "sound")
                .unwrap()
                .submit(&request)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Validation
        );
    }
    assert!(calls.try_recv().is_err());
}

/// A caller that explicitly binds v3 to v2 retains v2 limits even after v3 becomes a built-in.
#[tokio::test]
async fn sound_alias_preserves_reference_duration_contract() {
    use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};

    if !fixture("sound_alias_preserves_reference_duration_contract") {
        return;
    }
    let v2 = "fal:///fal-ai/elevenlabs/sound-effects/v2";
    let v3 = "fal:///elevenlabs/sound-effects/v3";
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model(v3, v2)
        .unwrap();
    let client = registry
        .sound(&endpoint(v3, "http://127.0.0.1:1"), SoundOptions::default())
        .await
        .unwrap();
    let request = SoundRequest::new("Rain".into())
        .with_settings(SoundSettings::default().with_duration_seconds(25.0));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
}

#[path = "compatible_models/sound_delivery.rs"]
mod sound_delivery;

#[path = "compatible_models/transcription.rs"]
mod transcription;

#[path = "compatible_models/voices.rs"]
mod voices;

#[path = "compatible_models/video.rs"]
mod video;
