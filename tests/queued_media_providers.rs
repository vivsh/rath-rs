//! Queued media contracts exercised through the public provider routing.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;
#[path = "queued_media_providers/video.rs"]
mod video;

use http::{json as reply, serve};
use rath::images::ImagePlan;
use rath::images::{Canvas, ImageOptions, ImageRequest, ImageSettings};
use rath::registry::{InputFields, ProviderRegistry, Translator};
use rath::video::VideoTranslator;
use rath::video::{VideoInput, VideoOptions, VideoRequest, VideoSettings};
use rath::{ErrorKind, GenerationMetadata, JobReceipt, JobStatus, Provider};
use serde_json::{Value, json};

const KEY_ENV: &str = "RATH_QUEUED_MEDIA_TEST_KEY";
const KEY: &str = "fixture-queued-media-key";
const WEBHOOK_ENV: &str = "RATH_QUEUED_MEDIA_TEST_WEBHOOK";
const SECRET: &str = "whsec_dGVzdCBzaWduaW5nIGtleQ==";

/// Uses a separate test process for the synthetic credential.
fn isolated(name: &str) -> bool {
    if std::env::var(KEY_ENV).as_deref() == Ok(KEY) {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(KEY_ENV, KEY)
            .env(WEBHOOK_ENV, SECRET)
            .status()
            .unwrap()
            .success()
    );
    false
}

fn locator(scheme: &str, base: &str, model: &str) -> String {
    format!("{scheme}:///{model}?base_url={base}&api_key_env={KEY_ENV}")
}

fn body(request: &str) -> Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// A reusable opening-frame request with no optional controls.
fn video_request() -> VideoRequest {
    VideoRequest::new(
        "Show a paper boat on a lake.".into(),
        VideoInput::ImageToVideo {
            start_image: rath::images::ImageData::Url {
                url: "https://media.example/start.png".into(),
            },
            end_image: None,
        },
    )
}

/// WaveSpeed's image API submits once, performs a separate status read and returns the original prediction ID.
#[tokio::test]
async fn wavespeed_image_uses_the_existing_client() {
    if !isolated("wavespeed_image_uses_the_existing_client") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"code":200,"data":{"id":"img-1","status":"created"}})),
        reply(
            json!({"code":200,"data":{"id":"img-1","status":"completed","outputs":["https://media.example/image.png"]}}),
        ),
    ]);
    let client = ImageOptions::default()
        .create(&locator("wavespeed", &base, "wavespeed-ai/z-image/turbo"))
        .await
        .unwrap();
    let request = ImageRequest::new("An ink landscape.".into())
        .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1024, 768)));
    let output = client
        .with_provider_header("X-Work", "image-post")
        .unwrap()
        .generate_image(&request)
        .await
        .unwrap();
    assert_eq!(output.images.len(), 1);
    assert_eq!(output.provider(), Some(&Provider::WaveSpeed));
    assert_eq!(output.provider_request_id(), Some("img-1"));
    assert_eq!(output.provider_cost(), None);
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 2);
    assert!(wires[0].starts_with("POST /wavespeed-ai/z-image/turbo "));
    assert!(wires[0].contains("x-work: image-post"));
    assert_eq!(
        body(&wires[0]),
        json!({"prompt":"An ink landscape.","size":"1024*768"})
    );
    assert!(wires[1].starts_with("GET /predictions/img-1/result ") && !wires[1].contains("x-work"));
}

/// WaveSpeed video uses its signed callback transport and polls a serializable receipt.
#[tokio::test]
async fn wavespeed_video_uses_the_existing_client() {
    if !isolated("wavespeed_video_uses_the_existing_client") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"code":200,"data":{"id":"vid-1","status":"created"}})),
        reply(
            json!({"code":200,"data":{"id":"vid-1","status":"completed","outputs":["https://media.example/movie.mp4"]}}),
        ),
    ]);
    let url = locator("wavespeed", &base, "wavespeed-ai/wan-2.2/image-to-video");
    let request = video_request()
        .with_settings(VideoSettings::default().with_duration_seconds(5))
        .with_webhook_url("https://app.example/callback?scope=shot".into());
    let first = VideoOptions::default().create(&url).await.unwrap();
    let receipt = first.submit(&request).await.unwrap();
    let bytes = serde_json::to_vec(&receipt).unwrap();
    drop(first);
    let restored: JobReceipt = serde_json::from_slice(&bytes).unwrap();
    let same = VideoOptions::default().create(&url).await.unwrap();
    let JobStatus::Succeeded(output) = same.poll(&restored).await.unwrap() else {
        panic!("expected a completed video");
    };
    assert_eq!(output.provider_request_id(), Some("vid-1"));
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 2);
    assert!(wires[0].starts_with("POST /wavespeed-ai/wan-2.2/image-to-video?standard_webhook="));
    assert_eq!(
        body(&wires[0]),
        json!({
            "prompt":"Show a paper boat on a lake.","image":"https://media.example/start.png","duration":5
        })
    );
    assert!(wires[1].starts_with("GET /predictions/vid-1/result "));
}

/// Krea's image route preserves aspect ratio and returns media from result.urls. A transient read never repeats the POST.
#[tokio::test]
async fn krea_image_shape_and_result() {
    if !isolated("krea_image_shape_and_result") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"job_id":"krea-1","status":"backlogged"})),
        (
            429,
            "application/json\r\nRetry-After: 1",
            json!({"error":"check again"}).to_string(),
        ),
        reply(
            json!({"job_id":"krea-1","status":"completed","result":{"urls":["https://media.example/krea.png"]}}),
        ),
    ]);
    let client = ImageOptions::default()
        .create(&locator("krea", &base, "image/krea/krea-3"))
        .await
        .unwrap();
    let request = ImageRequest::new("Blue paper boats.".into());
    let invalid = request
        .clone()
        .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1280, 720)));
    assert_eq!(
        client.generate_image(&invalid).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    let request =
        request.with_settings(ImageSettings::default().with_canvas(Canvas::aspect_ratio(16, 9)));
    let output = client.generate_image(&request).await.unwrap();
    assert_eq!(output.provider(), Some(&Provider::Krea));
    assert_eq!(output.provider_request_id(), Some("krea-1"));
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 3);
    assert!(wires[0].starts_with("POST /generate/image/krea/krea-3 "));
    assert_eq!(
        body(&wires[0]),
        json!({"prompt":"Blue paper boats.","resolution":"1K","aspect_ratio":"16:9"})
    );
    assert!(
        wires[1..]
            .iter()
            .all(|wire| wire.starts_with("GET /jobs/krea-1 "))
    );
}

/// Krea transports the callback outside the model payload and retains terminal failure diagnostics.
#[tokio::test]
async fn krea_video_uses_typed_frames_and_callback_header() {
    if !isolated("krea_video_uses_typed_frames_and_callback_header") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"job_id":"krea-video","status":"scheduled"})),
        reply(json!({"job_id":"krea-video","status":"finalizing"})),
        reply(
            json!({"job_id":"krea-video","status":"failed","error":{"code":"content_policy","message":"blocked for moderation"}}),
        ),
    ]);
    let callback = "https://app.example/krea/callback";
    let client = VideoOptions::default()
        .create(&locator("krea", &base, "video/minimax/hailuo-02"))
        .await
        .unwrap();
    let request = video_request().with_webhook_url(callback.into());
    let receipt = client.submit(&request).await.unwrap();
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Running { .. }
    ));
    let JobStatus::Failed(error) = client.poll(&receipt).await.unwrap() else {
        panic!("expected terminal failure");
    };
    assert_eq!(error.kind(), ErrorKind::Provider);
    assert_eq!(error.request_id(), Some("krea-video"));
    assert_eq!(error.http_status(), Some(200));
    assert_eq!(error.provider_code(), Some("content_policy"));
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 3);
    assert!(wires[0].starts_with("POST /generate/video/minimax/hailuo-02 "));
    assert!(wires[0].contains(&format!("x-webhook-url: {callback}")));
    assert_eq!(
        body(&wires[0])["start_image"],
        "https://media.example/start.png"
    );
    assert!(wires[1].starts_with("GET /jobs/krea-video ") && !wires[1].contains("x-webhook-url"));
}

/// Replicate's official image route preserves output arrays and portable controls.
#[tokio::test]
async fn replicate_image_uses_official_route() {
    if !isolated("replicate_image_uses_official_route") {
        return;
    }
    let (base, wires) = serve(vec![reply(json!({
        "id":"r-image","model":"black-forest-labs/flux-schnell","status":"succeeded",
        "output":["https://media.example/a.webp","https://media.example/b.webp"]
    }))]);
    let client = ImageOptions::default()
        .create(&locator(
            "replicate",
            &base,
            "black-forest-labs/flux-schnell",
        ))
        .await
        .unwrap();
    let request = ImageRequest::new("Two versions of a drawing.".into()).with_settings(
        ImageSettings::default()
            .with_count(2)
            .with_format(rath::images::ImageFormat::WebP),
    );
    let output = client.generate_image(&request).await.unwrap();
    assert_eq!(output.images.len(), 2);
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 1);
    assert!(wires[0].starts_with("POST /models/black-forest-labs/flux-schnell/predictions "));
    assert_eq!(
        body(&wires[0])["input"],
        json!({"prompt":"Two versions of a drawing.","num_outputs":2,"output_format":"webp"})
    );
}

/// A Replicate pin uses the version route, with a terminal webhook and strict receipt binding.
#[tokio::test]
async fn replicate_video_pin_and_terminal_webhook() {
    if !isolated("replicate_video_pin_and_terminal_webhook") {
        return;
    }
    let pin = "c8bcc4751328608bb75043b3af7bed4eabcf1a6c0a478d50a4cf57fa04bd5101";
    let (base, wires) = serve(vec![
        reply(json!({"id":"r-video","model":"minimax/video-01","version":pin,"status":"starting"})),
        reply(
            json!({"id":"r-video","model":"minimax/video-01","version":pin,"status":"succeeded","output":"https://media.example/movie.mp4"}),
        ),
    ]);
    let url = locator("replicate", &base, &format!("minimax/video-01:{pin}"));
    let client = VideoOptions::default().create(&url).await.unwrap();
    let callback = "https://app.example/replicate";
    let receipt = client
        .submit(&video_request().with_webhook_url(callback.into()))
        .await
        .unwrap();
    let mut invalid = receipt.clone();
    invalid.status_url = Some("https://other.example/gather".into());
    assert_eq!(
        client.poll(&invalid).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let JobStatus::Succeeded(result) = client.poll(&receipt).await.unwrap() else {
        panic!("expected a completed Replicate video");
    };
    assert_eq!(result.provider(), Some(&Provider::Replicate));
    assert_eq!(result.provider_request_id(), Some("r-video"));
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 2);
    assert!(wires[0].starts_with("POST /predictions "));
    assert_eq!(
        body(&wires[0]),
        json!({
            "version":pin,"webhook":callback,"webhook_events_filter":["completed"],
            "input":{"prompt":"Show a paper boat on a lake.","first_frame_image":"https://media.example/start.png"}
        })
    );
    assert!(wires[1].starts_with("GET /predictions/r-video "));
}

/// A dropped acknowledgement preserves the diagnostic and never repeats a billed POST.
#[tokio::test]
async fn ambiguous_submission_is_never_retried() {
    if !isolated("ambiguous_submission_is_never_retried") {
        return;
    }
    let (base, wires) = serve(vec![(0, "application/json", String::new())]);
    let client = VideoOptions::default()
        .create(&locator("replicate", &base, "minimax/video-01"))
        .await
        .unwrap();
    let error = client.submit(&video_request()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
    assert_eq!(error.provider(), Some(&Provider::Replicate));
    assert_eq!(wires.try_iter().count(), 1);
}

/// A poll for the wrong job is a diagnostic and cannot replace the caller's receipt.
#[tokio::test]
async fn poll_rejects_mismatched_job_and_retains_receipt() {
    if !isolated("poll_rejects_mismatched_job_and_retains_receipt") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"id":"right-job","status":"starting"})),
        reply(
            json!({"id":"wrong-job","status":"succeeded","output":"https://media.example/wrong.mp4"}),
        ),
        reply(
            json!({"id":"right-job","status":"succeeded","output":"https://media.example/right.mp4"}),
        ),
    ]);
    let url = locator("replicate", &base, "minimax/video-01");
    let client = VideoOptions::default().create(&url).await.unwrap();
    let receipt = client.submit(&video_request()).await.unwrap();
    let error = client.poll(&receipt).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.request_id(), Some("right-job"));
    assert_eq!(error.http_status(), Some(200));
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    assert_eq!(wires.try_iter().count(), 3);
}

/// Authenticated WaveSpeed and Replicate deliveries use the payload job ID for receipt correlation.
#[tokio::test]
async fn standard_webhook_bindings_verify_raw_bytes() {
    if !isolated("standard_webhook_bindings_verify_raw_bytes") {
        return;
    }
    use base64::{Engine, engine::general_purpose::STANDARD};
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    use std::time::{SystemTime, UNIX_EPOCH};
    let registry = rath::registry::ProviderRegistry::with_builtins()
        .with_webhook_binding(
            "wave",
            rath::registry::WebhookBinding::WaveSpeed {
                signing_secret_env: WEBHOOK_ENV.into(),
            },
        )
        .unwrap()
        .with_webhook_binding(
            "replicate",
            rath::registry::WebhookBinding::Replicate {
                signing_secret_env: WEBHOOK_ENV.into(),
            },
        )
        .unwrap();
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .to_string();
    let raw = br#"{"id":"actual-job","status":"failed"}"#;
    let mut mac = Hmac::<Sha256>::new_from_slice(b"test signing key").unwrap();
    mac.update(format!("delivery.{time}.").as_bytes());
    mac.update(raw);
    let mut headers = ::http::HeaderMap::new();
    headers.insert("webhook-id", "delivery".parse().unwrap());
    headers.insert("webhook-timestamp", time.parse().unwrap());
    headers.insert(
        "webhook-signature",
        format!("v1,{}", STANDARD.encode(mac.finalize().into_bytes()))
            .parse()
            .unwrap(),
    );
    for binding in ["wave", "replicate"] {
        assert_eq!(
            registry
                .verify_webhook(binding, &headers, raw)
                .await
                .unwrap(),
            "actual-job"
        );
        assert!(
            registry
                .verify_webhook(binding, &headers, br#"{"id":"tampered"}"#)
                .await
                .is_err()
        );
    }
    headers.append("webhook-id", "another-delivery".parse().unwrap());
    assert!(
        registry
            .verify_webhook("wave", &headers, raw)
            .await
            .is_err()
    );
}

/// Two application mappings share one provider, survive registry drop and retain the target receipt.
#[tokio::test]
async fn additive_fal_video_translation_and_resume() {
    if !isolated("additive_fal_video_translation_and_resume") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(http::ack("vendor/new")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"video":{"url":"https://media.example/movie.mp4"}})),
    ]);
    let url = locator("fal", &base, "vendor/new/animate");
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator("fal:///**/generate", VideoTranslator::generate())
        .unwrap()
        .with_video_translator(
            "fal:///**/animate",
            VideoTranslator::frames("opening", "closing")
                .with_duration("seconds")
                .with_generate_audio("sound"),
        )
        .unwrap();
    let options = VideoOptions::default().with_provider_config(json!({"seed":5,"tier":"hd"}));
    let client = registry.video(&url, options).await.unwrap();
    drop(registry);
    let request = video_request()
        .with_settings(
            VideoSettings::default()
                .with_duration_seconds(5)
                .with_generate_audio(false),
        )
        .with_provider_config(json!({"seed":8}))
        .with_webhook_url("https://app.example/callback".into());
    client.validate(&request).unwrap();
    let receipt = client
        .with_provider_header("X-Scope", "once")
        .unwrap()
        .submit(&request)
        .await
        .unwrap();
    assert_eq!(receipt.provider_model, "vendor/new/animate");
    let restored = serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    let resumed = VideoOptions::default().create(&url).await.unwrap();
    assert!(matches!(
        resumed.poll(&restored).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].starts_with("POST /vendor/new/animate?fal_webhook="));
    assert_eq!(
        body(&calls[0]),
        json!({
            "prompt":"Show a paper boat on a lake.","opening":"https://media.example/start.png",
            "seconds":5,"sound":false,"seed":8,"tier":"hd"
        })
    );
    assert!(calls[0].contains("x-scope: once"));
    assert!(
        calls[1..]
            .iter()
            .all(|s| s.starts_with("GET /vendor/new/requests/job") && !s.contains("x-scope"))
    );
}

/// A selected callback supplies nested inputs, while OpenRouter owns the model and webhook.
/// The ordinary response decoder and billing metadata still run after polling.
#[tokio::test]
async fn translated_openrouter_video_retains_envelope() {
    if !isolated("translated_openrouter_video_retains_envelope") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"id":"job","polling_url":"/videos/job","status":"pending"})),
        reply(
            json!({"id":"job","status":"completed","usage":{"cost":0.025},"urls":["https://media.example/movie.mp4"]}),
        ),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "openrouter:///**",
            |model: &str, request: &VideoRequest, fields: &mut InputFields| {
                assert_eq!(model, "vendor/series/animate");
                let mut flat = InputFields::default();
                VideoTranslator::animate("first").translate(model, request, &mut flat)?;
                fields.insert("scene", Value::Object(flat.finish()?))
            },
        )
        .unwrap();
    let client = registry
        .video(
            &locator("openrouter", &base, "vendor/series/animate"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let receipt = client
        .submit(&video_request().with_webhook_url("https://app.example/done".into()))
        .await
        .unwrap();
    let JobStatus::Succeeded(result) = client.poll(&receipt).await.unwrap() else {
        panic!("expected completion")
    };
    assert!(result.provider_cost().is_some());
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].starts_with("POST /videos "));
    assert_eq!(
        body(&calls[0]),
        json!({"model":"vendor/series/animate","callback_url":"https://app.example/done",
        "scene":{"first":"https://media.example/start.png","prompt":"Show a paper boat on a lake."}})
    );
    assert!(calls[1].starts_with("GET /videos/job "));
}

/// A WaveSpeed family can be registered once. Native inputs bypass its typed preset.
#[tokio::test]
async fn translated_wavespeed_family_and_native_bypass() {
    if !isolated("translated_wavespeed_family_and_native_bypass") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(json!({"code":200,"data":{"id":"first","status":"created"}})),
        reply(
            json!({"code":200,"data":{"id":"first","status":"completed","outputs":["https://media.example/video.mp4"]}}),
        ),
        reply(json!({"code":200,"data":{"id":"second","status":"created"}})),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "wavespeed:///vendor/family/**",
            VideoTranslator::frames("start", "end").with_aspect_ratio("ratio"),
        )
        .unwrap();
    let open = |model| locator("wavespeed", &base, model);
    let client = registry
        .video(&open("vendor/family/a"), VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::new(
        "Drift".into(),
        VideoInput::ImageToVideo {
            start_image: rath::images::ImageData::Url {
                url: "https://media.example/open.png".into(),
            },
            end_image: Some(rath::images::ImageData::Url {
                url: "https://media.example/close.png".into(),
            }),
        },
    )
    .with_settings(VideoSettings::default().with_canvas(Canvas::aspect_ratio(16, 9)));
    let receipt = client.submit(&request).await.unwrap();
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let client = registry
        .video(&open("vendor/family/b"), VideoOptions::default())
        .await
        .unwrap();
    let native = VideoRequest::new(
        String::new(),
        VideoInput::Native {
            payload: json!({"custom":true}),
        },
    );
    client.submit(&native).await.unwrap();
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].starts_with("POST /vendor/family/a "));
    assert_eq!(
        body(&calls[0]),
        json!({"prompt":"Drift","start":"https://media.example/open.png","end":"https://media.example/close.png","ratio":"16:9"})
    );
    assert!(calls[1].starts_with("GET /predictions/first/result "));
    assert!(calls[2].starts_with("POST /vendor/family/b "));
    assert_eq!(body(&calls[2]), json!({"custom":true}));
}

/// Ambiguous and conflicting registrations fail at construction, independently of order.
#[tokio::test]
async fn conflicting_translator_bindings_are_diagnostic() {
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator("fal:///**", VideoTranslator::generate())
        .unwrap()
        .with_video_translator_if(
            "fal:///**",
            |id| id.starts_with("vendor/"),
            VideoTranslator::animate("frame"),
        )
        .unwrap();
    let error = registry
        .video("fal:///vendor/route", VideoOptions::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(
        error.message().contains("multiple video translators")
            && error.message().contains("vendor/route")
    );
    let registry = ProviderRegistry::with_builtins()
        .with_compatible_model("fal:///vendor/route", "fal:///vendor/base")
        .unwrap()
        .with_video_translator("fal:///**", VideoTranslator::generate())
        .unwrap();
    let error = registry
        .video("fal:///vendor/route", VideoOptions::default())
        .await
        .err()
        .unwrap();
    assert!(error.message().contains("compatibility"));
    for route in ["fal:///vendor/../route", "fal:///vendor/%2e%2e/route"] {
        assert!(
            registry
                .video(route, VideoOptions::default())
                .await
                .is_err()
        );
    }
    assert!(
        ProviderRegistry::with_builtins()
            .with_video_translator("krea:///**", VideoTranslator::generate())
            .is_err()
    );
}

/// A selected mapping cannot fall through to a known endpoint, hide conflicts or redirect requests.
#[tokio::test]
async fn translation_errors_never_submit_or_fallback() {
    if !isolated("translation_errors_never_submit_or_fallback") {
        return;
    }
    let (base, wires) = serve(vec![reply(json!({}))]);
    let route = locator("wavespeed", &base, "wavespeed-ai/wan-2.2/image-to-video");
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator("wavespeed:///other/**", VideoTranslator::generate())
        .unwrap();
    let builtin = registry
        .video(&route, VideoOptions::default())
        .await
        .unwrap();
    builtin.validate(&video_request()).unwrap();
    assert!(
        registry
            .video(
                &locator("wavespeed", &base, "unknown/route"),
                VideoOptions::default()
            )
            .await
            .is_err()
    );
    let registry = registry
        .with_video_translator("wavespeed:///wavespeed-ai/**", VideoTranslator::generate())
        .unwrap();
    let client = registry
        .video(&route, VideoOptions::default())
        .await
        .unwrap();
    assert_eq!(
        client.submit(&video_request()).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    for key in [
        "model",
        "webhook",
        "headers",
        "callback_url",
        "enable_sync_mode",
        "standard_webhook",
        "authorization",
    ] {
        let registry = ProviderRegistry::with_builtins()
            .with_video_translator("wavespeed:///**", VideoTranslator::animate(key))
            .unwrap();
        let client = registry
            .video(&route, VideoOptions::default())
            .await
            .unwrap();
        let error = client.submit(&video_request()).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains(key));
    }
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator("wavespeed:///**", VideoTranslator::animate("frame"))
        .unwrap();
    let client = registry
        .video(
            &route,
            VideoOptions::default().with_provider_config(json!({"frame":"native"})),
        )
        .await
        .unwrap();
    assert!(
        client
            .submit(&video_request())
            .await
            .unwrap_err()
            .message()
            .contains("frame")
    );
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "wavespeed:///**",
            |_: &str, _: &VideoRequest, _fields: &mut InputFields| {
                Err(rath::RathError::new(
                    ErrorKind::Validation,
                    format!("invalid frame {KEY}"),
                ))
            },
        )
        .unwrap();
    let client = registry
        .video(&route, VideoOptions::default())
        .await
        .unwrap();
    let error = client.submit(&video_request()).await.unwrap_err();
    assert!(error.message().contains("invalid frame"));
    assert!(!format!("{error:?}").contains(KEY));
    assert_eq!(wires.try_iter().count(), 0);
}

/// One registry selects independent image mappings and keeps the three response contracts.
#[tokio::test]
async fn image_presets_follow_provider_and_capability() {
    if !isolated("image_presets_follow_provider_and_capability") {
        return;
    }
    use rath::images::{ImageData, ImageFormat, ImageTranslator};
    let output = "https://media.example/out.png";
    let (base, wires) = serve(vec![
        reply(json!({"images":[{"url":output}]})),
        reply(json!({"data":[{"url":output}]})),
        reply(json!({"code":200,"data":{"id":"img","status":"completed","outputs":[output]}})),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator("fal:///**", VideoTranslator::generate())
        .unwrap()
        .with_image_translator(
            "fal:///**",
            ImageTranslator::compose("sources").with_format("encoding"),
        )
        .unwrap()
        .with_image_translator(
            "openrouter:///**",
            ImageTranslator::generate().with_count("n"),
        )
        .unwrap()
        .with_image_translator(
            "wavespeed:///**",
            ImageTranslator::edit("source").with_aspect_ratio("ratio"),
        )
        .unwrap();
    let first = ImageData::Url {
        url: "https://media.example/a.png".into(),
    };
    let last = ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "YWJj".into(),
    };
    let request = ImageRequest::new("Paint".into());
    let cases = [
        (
            Provider::Fal,
            request
                .clone()
                .with_references(vec![first.clone(), last])
                .with_settings(ImageSettings::default().with_format(ImageFormat::Png)),
        ),
        (
            Provider::OpenRouter,
            request
                .clone()
                .with_settings(ImageSettings::default().with_count(1)),
        ),
        (
            Provider::WaveSpeed,
            request
                .clone()
                .with_references(vec![first])
                .with_settings(ImageSettings::default().with_canvas(Canvas::aspect_ratio(3, 2))),
        ),
    ];
    for (provider, request) in cases {
        let url = locator(provider.as_str(), &base, "vendor/paint");
        let client = registry.image(&url, ImageOptions::default()).await.unwrap();
        let additional_reference = client.validate_plan(&request, request.references().len() + 1);
        assert_eq!(additional_reference.is_ok(), provider == Provider::Fal);
        let response = client.generate_image(&request).await.unwrap();
        assert_eq!(response.provider(), Some(&provider));
        assert!(matches!(&response.images[..],[ImageData::Url{url}] if url == output));
    }
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(
        body(&calls[0]),
        json!({"prompt":"Paint","sources":["https://media.example/a.png","data:image/png;base64,YWJj"],"encoding":"png"})
    );
    assert_eq!(
        body(&calls[1]),
        json!({"model":"vendor/paint","prompt":"Paint","n":1})
    );
    assert_eq!(
        body(&calls[2]),
        json!({"prompt":"Paint","source":"https://media.example/a.png","ratio":"3:2"})
    );
}

/// Presets fail closed on unsupported controls, missing roles and field collisions.
#[test]
fn presets_cannot_discard_portable_controls() {
    use rath::images::ImageTranslator;
    let request = ImageRequest::new("Paint".into());
    assert!(
        ImageTranslator::edit("source")
            .translate(
                "a",
                &ImagePlan::Complete(&request),
                &mut InputFields::default()
            )
            .is_err()
    );
    assert!(
        ImageTranslator::compose("refs")
            .translate(
                "a",
                &ImagePlan::Complete(&request),
                &mut InputFields::default()
            )
            .is_err()
    );
    let settings = ImageSettings::default().with_canvas(Canvas::exact(512, 512));
    assert!(
        ImageTranslator::generate()
            .with_aspect_ratio("ratio")
            .translate(
                "a",
                &ImagePlan::Complete(&request.with_settings(settings)),
                &mut InputFields::default()
            )
            .is_err()
    );
    let request = video_request().with_settings(VideoSettings::default().with_duration_seconds(3));
    assert!(
        VideoTranslator::animate("start")
            .translate("a", &request, &mut InputFields::default())
            .is_err()
    );
    assert!(
        VideoTranslator::animate("start")
            .with_duration("start")
            .translate("a", &request, &mut InputFields::default())
            .is_err()
    );
    assert!(
        VideoTranslator::animate("prompt")
            .translate("a", &video_request(), &mut InputFields::default())
            .is_err()
    );
}

/// Builds independent input mappings for the three tested audio capabilities.
fn audio_registry() -> ProviderRegistry {
    use rath::audio::{sound::SoundRequest, stt::SttRequest, tts::TtsRequest};
    ProviderRegistry::with_builtins()
        .with_tts_translator(
            "fal:///**",
            |_: &str, request: &TtsRequest, fields: &mut InputFields| {
                fields.insert("script", json!(request.text_input()?))
            },
        )
        .unwrap()
        .with_tts_translator(
            "openrouter:///**",
            |_: &str, request: &TtsRequest, fields: &mut InputFields| {
                fields.insert("input", json!(request.text_input()?))?;
                fields.insert("response_format", json!("mp3"))
            },
        )
        .unwrap()
        .with_stt_translator(
            "fal:///**",
            |_: &str, request: &SttRequest, fields: &mut InputFields| {
                fields.insert(
                    "bytes",
                    json!(request.audio().inline_bytes().unwrap().1.as_ref()),
                )
            },
        )
        .unwrap()
        .with_sound_translator(
            "fal:///**",
            |_: &str, request: &SoundRequest, fields: &mut InputFields| {
                fields.insert("effect", json!(request.prompt))
            },
        )
        .unwrap()
        .with_sound_translator(
            "openrouter:///**",
            |_: &str, request: &SoundRequest, fields: &mut InputFields| {
                fields.insert("input", json!(request.prompt))
            },
        )
        .unwrap()
}

/// The same caller type can target queued fal speech and direct OpenRouter speech.
#[tokio::test]
async fn audio_callbacks_preserve_submission_kind() {
    if !isolated("audio_callbacks_preserve_submission_kind") {
        return;
    }
    use rath::Submission;
    use rath::audio::sound::{SoundOptions, SoundRequest};
    use rath::audio::stt::{SttOptions, SttRequest};
    use rath::audio::tts::{TtsOptions, TtsRequest};
    let (base, wires) = serve(vec![
        reply(http::ack("vendor/speech")),
        (200, "audio/mpeg", "fixture".into()),
        reply(http::ack("vendor/transcribe")),
        reply(http::ack("vendor/effect")),
        (200, "audio/mpeg", "fixture".into()),
    ]);
    let registry = audio_registry();
    let request = TtsRequest::new("Hello".into());
    let fal = registry
        .tts(
            &locator("fal", &base, "vendor/speech"),
            TtsOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        fal.submit(&request).await.unwrap(),
        Submission::Queued(_)
    ));
    let router = registry
        .tts(
            &locator("openrouter", &base, "vendor/speech"),
            TtsOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        router.submit(&request).await.unwrap(),
        Submission::Complete(_)
    ));
    let stt = registry
        .stt(
            &locator("fal", &base, "vendor/transcribe"),
            SttOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        stt.submit(&SttRequest::new("audio/wav".into(), vec![1, 2]))
            .await
            .unwrap(),
        Submission::Queued(_)
    ));
    let effect = SoundRequest::new("Wind".into());
    let fal = registry
        .sound(
            &locator("fal", &base, "vendor/effect"),
            SoundOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        fal.submit(&effect).await.unwrap(),
        Submission::Queued(_)
    ));
    let router = registry
        .sound(
            &locator("openrouter", &base, "vendor/effect"),
            SoundOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        router.submit(&effect).await.unwrap(),
        Submission::Complete(_)
    ));
    let calls: Vec<_> = wires.try_iter().map(|s| body(&s)).collect();
    assert_eq!(
        calls,
        vec![
            json!({"script":"Hello"}),
            json!({"model":"vendor/speech","input":"Hello","response_format":"mp3"}),
            json!({"bytes":[1,2]}),
            json!({"effect":"Wind"}),
            json!({"model":"vendor/effect","input":"Wind"})
        ]
    );
}

/// The OpenRouter preset reuses nested frames, preserves exact dimensions and rejects non-HTTPS frames.
#[test]
fn openrouter_preset_keeps_nested_roles() {
    let preset = VideoTranslator::openrouter();
    let request = video_request().with_settings(
        VideoSettings::default()
            .with_generate_audio(false)
            .with_duration_seconds(5)
            .with_canvas(Canvas::exact(1280, 720)),
    );
    let mut inputs = InputFields::default();
    preset
        .translate("family/model", &request, &mut inputs)
        .unwrap();
    let fields = inputs.finish().unwrap();
    assert_eq!(
        Value::Object(fields),
        json!({
            "prompt":"Show a paper boat on a lake.", "duration":5,"size":"1280x720","generate_audio":false,
            "frame_images":[{"frame_type":"first_frame","type":"image_url","image_url":{"url":"https://media.example/start.png"}}]
        })
    );
    let invalid = VideoRequest::new(
        "Paint".into(),
        VideoInput::ImageToVideo {
            start_image: rath::images::ImageData::Url {
                url: "http://media.example/source".into(),
            },
            end_image: None,
        },
    );
    assert!(
        preset
            .translate("family/model", &invalid, &mut InputFields::default())
            .is_err()
    );
}

/// An application translator cannot bypass the target voice scope or switch the response to a stream.
#[tokio::test]
async fn audio_translation_checks_scope_and_response_contract() {
    if !isolated("audio_translation_checks_scope_and_response_contract") {
        return;
    }
    use rath::audio::tts::{TtsOptions, TtsRequest};
    use rath::audio::voice::Voice;
    let (base, wires) = serve(vec![reply(json!({}))]);
    let registry = audio_registry();
    for scheme in ["fal", "openrouter"] {
        let client = registry
            .tts(
                &locator(scheme, &base, "vendor/speech"),
                TtsOptions::default(),
            )
            .await
            .unwrap();
        let request =
            TtsRequest::new("Hello".into()).with_voice(Voice::id("another/target", "speaker"));
        assert!(
            client
                .submit(&request)
                .await
                .unwrap_err()
                .message()
                .contains("incompatible")
        );
        assert!(client.submit(&TtsRequest::new(" ".into())).await.is_err());
    }
    let client = registry
        .tts(
            &locator("openrouter", &base, "vendor/speech"),
            TtsOptions::default().with_provider_config(json!({"stream_format":"sse"})),
        )
        .await
        .unwrap();
    assert_eq!(
        client
            .submit(&TtsRequest::new("Hello".into()))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(wires.try_iter().count(), 0);
}

/// Selection is a construction-time decision. Repeated validation never calls the matcher again.
#[tokio::test]
async fn matcher_is_resolved_once_for_the_selected_provider() {
    if !isolated("matcher_is_resolved_once_for_the_selected_provider") {
        return;
    }
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let count = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&count);
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator_if(
            "fal:///**",
            move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                true
            },
            VideoTranslator::animate("frame"),
        )
        .unwrap()
        .with_video_translator_if(
            "openrouter:///**",
            |_| panic!("unrelated provider"),
            VideoTranslator::generate(),
        )
        .unwrap();
    let client = registry
        .video(
            &locator("fal", "http://127.0.0.1:1", "vendor/animate"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    client.validate(&video_request()).unwrap();
    client.validate(&video_request()).unwrap();
    assert_eq!(count.load(Ordering::Relaxed), 1);
}

/// A fal music mapping is validated locally, independently of any other audio mapping.
#[tokio::test]
async fn fal_music_translation_rejects_reserved_fields_in_preflight() {
    if !isolated("fal_music_translation_rejects_reserved_fields_in_preflight") {
        return;
    }
    use rath::audio::music::{MusicOptions, MusicRequest};
    let (base, wires) = serve(vec![reply(json!({}))]);
    let registry = audio_registry()
        .with_music_translator(
            "fal:///**",
            |model: &str, _: &MusicRequest, fields: &mut InputFields| {
                assert_eq!(model, "vendor/audio");
                fields.insert("webhook", Value::Null)
            },
        )
        .unwrap();
    let client = registry
        .music(
            &locator("fal", &base, "vendor/audio"),
            MusicOptions::default(),
        )
        .await
        .unwrap();
    let error = client
        .validate(&MusicRequest::new("fixture".into()))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("webhook"));
    assert_eq!(wires.try_iter().count(), 0);
}
