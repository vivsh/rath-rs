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
    let receipt = client.submit(&request).await.unwrap();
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
