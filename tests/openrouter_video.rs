//! OpenRouter Video through the public API and a scripted local server.

#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use http::{json as reply, serve};
use rath::images::ImageData;
use rath::registry::WebhookBinding;
use rath::video::{VideoClient, VideoData, VideoInput, VideoJobStatus, VideoOptions, VideoRequest};
use rath::{ErrorKind, GenerationMetadata, JobReceipt, JobStatus, Provider, ProviderCost};
use serde_json::{Value, json};

const KEY_ENV: &str = "RATH_OPENROUTER_VIDEO_TEST_KEY";
const KEY: &str = "fixture-video-key";
const MODEL: &str = "google/veo-3.1";
const SECRET_ENV: &str = "RATH_OPENROUTER_VIDEO_TEST_WEBHOOK";
const SECRET: &str = "fixture signing secret";

/// Gives the test its credential without mutating the parent test process environment.
fn isolated(test: &str) -> bool {
    if std::env::var(KEY_ENV).as_deref() == Ok(KEY) {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env(KEY_ENV, KEY)
            .env(SECRET_ENV, SECRET)
            .status()
            .unwrap()
            .success()
    );
    false
}

fn locator(base: &str, model: &str) -> String {
    format!("openrouter:///{model}?base_url={base}/api/v1&api_key_env={KEY_ENV}")
}

async fn client(base: &str) -> VideoClient {
    VideoOptions::default()
        .create(&locator(base, MODEL))
        .await
        .unwrap()
}

fn ack() -> (u16, &'static str, String) {
    (
        202,
        "application/json",
        json!({
            "id":"job-1","polling_url":"/api/v1/videos/job-1","status":"pending"
        })
        .to_string(),
    )
}

fn body(request: &str) -> Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// A typed frame request survives a restart and completes in one POST and three explicit polls.
#[tokio::test]
async fn restores_openrouter_video_receipt() {
    if !isolated("restores_openrouter_video_receipt") {
        return;
    }
    let (base, wires) = serve(vec![
        ack(),
        (
            200,
            "application/json\r\nRetry-After: 7",
            json!({"id":"job-1","status":"pending"}).to_string(),
        ),
        reply(json!({"id":"job-1","status":"in_progress"})),
        (200, "application/json", r#"{
            "id":"job-1","status":"completed","usage":{"cost":0.4500000000000000000000000001},
            "urls":["https://media.example/video?sig=private","https://media.example/video-2?sig=private"],
            "unsigned_urls":["BASE/api/v1/videos/job-1/content?index=0","BASE/api/v1/videos/job-1/content?index=1"]
        }"#.to_owned()),
    ]);
    let first = crate::catalog_fixture::registry()
        .video(
            &locator(&base, MODEL),
            VideoOptions::default().with_provider_config(json!({"duration":4,"resolution":"720p"})),
        )
        .await
        .unwrap();
    let request = VideoRequest::new(
        "A paper boat floats downstream.".into(),
        VideoInput::ImageToVideo {
            start_image: ImageData::Url {
                url: "https://media.example/frame.png".into(),
            },
            end_image: Some(ImageData::Base64 {
                mime_type: "image/png".into(),
                data: "iVBORw0KGgo=".into(),
            }),
        },
    )
    .with_provider_config(json!({"duration":8,"aspect_ratio":"16:9"}))
    .with_webhook_url("https://app.example/video-callback?source=studio".into());
    let receipt = first
        .with_provider_header("X-Work", "submit-1")
        .unwrap()
        .submit(&request)
        .await
        .unwrap();
    let saved = serde_json::to_vec(&receipt).unwrap();
    drop(first);
    let receipt: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let restored = client(&base).await;
    assert!(
        matches!(restored.poll(&receipt).await.unwrap(), JobStatus::Queued { retry_after: Some(hint), .. } if hint == "7")
    );
    assert!(matches!(
        restored
            .with_provider_header("X-Work", "poll-2")
            .unwrap()
            .poll(&receipt)
            .await
            .unwrap(),
        JobStatus::Running { .. }
    ));
    let JobStatus::Succeeded(output) = restored.poll(&receipt).await.unwrap() else {
        panic!("expected a completed video");
    };
    assert_eq!(output.videos.len(), 2);
    assert!(
        matches!(&output.videos[0], VideoData::Url { url } if url == "https://media.example/video?sig=private")
    );
    assert!(
        matches!(&output.videos[1], VideoData::Url { url } if url == "https://media.example/video-2?sig=private")
    );
    assert_eq!(
        output.provider_cost(),
        Some(&ProviderCost::new("0.4500000000000000000000000001", "USD").unwrap())
    );
    assert_eq!(output.provider(), Some(&Provider::OpenRouter));
    assert_eq!(output.provider_request_id(), None);
    assert_eq!(output.raw_metadata.unwrap()["usage"]["cost"], 0.45);

    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 4);
    assert!(wires[0].starts_with("POST /api/v1/videos "));
    assert_eq!(
        body(&wires[0]),
        json!({
            "model":MODEL,"prompt":"A paper boat floats downstream.","duration":8,
            "resolution":"720p","aspect_ratio":"16:9",
            "frame_images":[
                {"type":"image_url","image_url":{"url":"https://media.example/frame.png"},"frame_type":"first_frame"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="},"frame_type":"last_frame"}
            ],
            "callback_url":"https://app.example/video-callback?source=studio"
        })
    );
    assert!(wires[0].contains("x-work: submit-1"));
    for wire in &wires[1..] {
        assert!(wire.starts_with("GET /api/v1/videos/job-1 "));
    }
    assert!(!wires[1].contains("x-work:"));
    assert!(wires[2].contains("x-work: poll-2"));
    assert!(!wires[3].contains("x-work:"));
    for wire in &wires {
        assert!(wire.contains("authorization: Bearer fixture-video-key"));
    }
}

/// Failed checks remain retryable on the same receipt, while terminal states keep HTTP evidence.
#[tokio::test]
async fn distinguishes_video_check_errors_and_remote_failures() {
    if !isolated("distinguishes_video_check_errors_and_remote_failures") {
        return;
    }
    let (base, wires) = serve(vec![
        ack(),
        (503, "application/json\r\nRetry-After: 4", "{}".into()),
        reply(json!({"id":"job-1","status":"invented"})),
        reply(json!({"id":"other","status":"failed"})),
        (
            200,
            "application/json\r\nX-Request-ID: fixture-failure",
            json!({
                "id":"job-1","status":"failed","error":"fixture-video-key refused"
            })
            .to_string(),
        ),
        reply(json!({"id":"job-1","status":"cancelled"})),
        reply(json!({"id":"job-1","status":"expired"})),
    ]);
    let client = client(&base).await;
    let receipt = client
        .submit(&VideoRequest::new("Ocean.".into(), VideoInput::TextToVideo))
        .await
        .unwrap();
    let error = client.poll(&receipt).await.unwrap_err();
    assert_eq!(error.http_status(), Some(503));
    assert_eq!(error.retry_after(), Some("4"));
    for _ in 0..2 {
        assert_eq!(
            client.poll(&receipt).await.unwrap_err().kind(),
            ErrorKind::InvalidResponse
        );
    }
    for state in ["failed", "cancelled", "expired"] {
        let JobStatus::Failed(error) = client.poll(&receipt).await.unwrap() else {
            panic!("expected confirmed {state}");
        };
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(error.http_status(), Some(200));
        let raw = error.response_body().unwrap().bytes();
        assert_eq!(
            serde_json::from_slice::<Value>(raw).unwrap()["status"],
            state
        );
        assert!(!String::from_utf8_lossy(raw).contains(KEY));
        if state == "failed" {
            assert_eq!(error.request_id(), Some("fixture-failure"));
            assert!(!error.message().contains(KEY));
        }
    }
    let wires: Vec<_> = wires.try_iter().collect();
    assert!(body(&wires[0]).get("callback_url").is_none());
    assert_eq!(
        wires
            .iter()
            .filter(|wire| wire.starts_with("POST "))
            .count(),
        1
    );
}

/// Native references preserve their request shape and fallback content URLs preserve output indices.
#[tokio::test]
async fn submits_native_video_and_returns_authenticated_content_url() {
    if !isolated("submits_native_video_and_returns_authenticated_content_url") {
        return;
    }
    let (base, wires) = serve(vec![
        ack(),
        reply(json!({
            "id":"job-1","status":"completed",
            "unsigned_urls":["BASE/api/v1/videos/job-1/content?index=0","BASE/api/v1/videos/job-1/content?index=1"]
        })),
    ]);
    let selected = "alibaba/wan-3.0";
    let client = VideoOptions::default()
        .with_provider_config(json!({
            "duration":8,"webhook_signing_secret_env":SECRET_ENV,
        }))
        .create(&locator(&base, selected))
        .await
        .unwrap();
    let input = json!({
        "prompt":"A moving shadow.", "duration":4,
        "input_references":[{"type":"image_url","image_url":{"url":"https://media.example/style.png"}}]
    });
    let request = VideoRequest::new(
        String::new(),
        VideoInput::Native {
            payload: input.clone(),
        },
    )
    .with_provider_config(json!({"duration":6}));
    let receipt = client.submit(&request).await.unwrap();
    assert_eq!(receipt.provider_model, selected);
    let JobStatus::Succeeded(video) = client.poll(&receipt).await.unwrap() else {
        panic!("expected completed video");
    };
    for (index, output) in video.videos.iter().enumerate() {
        assert!(
            matches!(output, VideoData::Url { url } if *url == format!("{base}/api/v1/videos/job-1/content?index={index}"))
        );
    }
    let mut expected = input;
    expected["model"] = json!(selected);
    assert_eq!(body(&wires.try_recv().unwrap()), expected);
    assert!(
        wires
            .try_recv()
            .unwrap()
            .starts_with("GET /api/v1/videos/job-1 ")
    );
    assert!(wires.try_recv().is_err());
}

/// A lost acknowledgement, a foreign route, and an HTTP redirect never replay a paid submission.
#[tokio::test]
async fn rejects_ambiguous_acknowledgements_without_retry() {
    if !isolated("rejects_ambiguous_acknowledgements_without_retry") {
        return;
    }
    let (foreign, foreign_wires) = serve(vec![ack()]);
    let (base, wires) = serve(vec![
        (0, "text/plain", String::new()),
        (202, "application/json", json!({
            "id":"job-1","status":"pending","polling_url":format!("{foreign}/api/v1/videos/job-1")
        }).to_string()),
        (307, &format!("application/json\r\nLocation: {foreign}/api/v1/videos"), "{}".into()),
    ]);
    let client = client(&base).await;
    let request = VideoRequest::new("Rain.".into(), VideoInput::TextToVideo);
    for expected in [None, Some(202), Some(307)] {
        let error = client.submit(&request).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
        assert_eq!(error.http_status(), expected);
    }
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 3);
    assert!(
        wires
            .iter()
            .all(|wire| wire.starts_with("POST /api/v1/videos "))
    );
    assert!(foreign_wires.try_recv().is_err());
}

/// Invalid inputs and mutated receipt routes are rejected locally, and foreign content is refused.
#[tokio::test]
async fn validates_video_requests_receipts_and_result_routes() {
    if !isolated("validates_video_requests_receipts_and_result_routes") {
        return;
    }
    let (foreign, foreign_wires) = serve(vec![ack()]);
    let (base, wires) = serve(vec![
        ack(),
        reply(json!({
            "id":"job-1","status":"completed",
            "unsigned_urls":[format!("{foreign}/api/v1/videos/job-1/content?index=0")]
        })),
        (
            302,
            &format!("application/json\r\nLocation: {foreign}/api/v1/videos/job-1"),
            "{}".into(),
        ),
    ]);
    let client = client(&base).await;
    let request = VideoRequest::new("Rain.".into(), VideoInput::TextToVideo);
    for bad in [
        request
            .clone()
            .with_webhook_url("http://app.example/insecure".into()),
        request
            .clone()
            .with_provider_config(json!({"callback_url":"https://app.example/callback"})),
        request
            .clone()
            .with_provider_config(json!({"frame_images":[]})),
        VideoRequest::new(
            String::new(),
            VideoInput::Native {
                payload: json!({"model":"different"}),
            },
        ),
    ] {
        assert_eq!(
            client.submit(&bad).await.unwrap_err().kind(),
            ErrorKind::Validation
        );
    }
    let receipt = client.submit(&request).await.unwrap();
    let mut altered = receipt.clone();
    altered.status_url = Some(format!("{foreign}/api/v1/videos/job-1"));
    assert_eq!(
        client.poll(&altered).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    altered = receipt.clone();
    altered.id = "../job-1".into();
    assert_eq!(
        client.poll(&altered).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let mismatched = VideoOptions::default()
        .create(&locator(&base, "alibaba/wan-3.0"))
        .await
        .unwrap();
    assert_eq!(
        mismatched.poll(&receipt).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    assert_eq!(
        client.poll(&receipt).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    assert_eq!(
        client.poll(&receipt).await.unwrap_err().http_status(),
        Some(302)
    );
    assert_eq!(wires.try_iter().count(), 3);
    assert!(foreign_wires.try_recv().is_err());
}

/// Signs a fixture using the provider's documented timestamp and raw body format.
fn signed_headers(body: &[u8], age: u64) -> ::http::HeaderMap {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    use std::time::{SystemTime, UNIX_EPOCH};
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        - age;
    let mut mac = Hmac::<Sha256>::new_from_slice(SECRET.as_bytes()).unwrap();
    mac.update(format!("{timestamp},").as_bytes());
    mac.update(body);
    let signature = format!("{:x}", mac.finalize().into_bytes());
    let mut headers = ::http::HeaderMap::new();
    headers.insert(
        "x-openrouter-signature",
        format!("t={timestamp},v1={signature}").parse().unwrap(),
    );
    headers
}

/// Named bindings authenticate terminal IDs without video output and the typed parser shares verification.
#[tokio::test]
async fn verifies_and_parses_signed_video_webhooks() {
    if !isolated("verifies_and_parses_signed_video_webhooks") {
        return;
    }
    let registry = crate::catalog_fixture::registry()
        .with_webhook_binding(
            "openrouter-video",
            WebhookBinding::OpenRouterVideo {
                signing_secret_env: SECRET_ENV.into(),
            },
        )
        .unwrap();
    let client = registry
        .video(
            &locator("https://openrouter.ai", MODEL),
            VideoOptions::default()
                .with_provider_config(json!({"webhook_signing_secret_env":SECRET_ENV})),
        )
        .await
        .unwrap();
    let route = "openrouter-video";
    let done = br#"{"type":"video.generation.completed","data":{"id":"job-1","status":"completed","model":"google/veo-3.1","usage":{"cost":2.50000000000000000000000001e-2},"urls":["https://media.example/clip?sig=opaque"]}}"#;
    let failed = br#"{"type":"video.generation.failed","data":{"id":"job-1","status":"failed","model":null,"error":"fixture-video-key refused"}}"#;
    let no_media =
        br#"{"type":"video.generation.completed","data":{"id":"job-1","status":"completed"}}"#;
    for body in [done.as_slice(), failed.as_slice(), no_media.as_slice()] {
        assert_eq!(
            registry
                .verify_webhook(route, &signed_headers(body, 0), body)
                .await
                .unwrap(),
            "job-1"
        );
    }
    let event = client
        .parse_webhook(&signed_headers(done, 0), done)
        .await
        .unwrap();
    assert_eq!(event.job_id, "job-1");
    let VideoJobStatus::Succeeded { response } = event.status else {
        panic!("expected completed webhook");
    };
    assert_eq!(response.videos.len(), 1);
    assert_eq!(response.provider_model(), Some(MODEL));
    assert_eq!(
        response.provider_cost(),
        Some(&ProviderCost::new("0.0250000000000000000000000001", "USD").unwrap())
    );
    let event = client
        .parse_webhook(&signed_headers(failed, 0), failed)
        .await
        .unwrap();
    assert!(
        matches!(event.status, VideoJobStatus::Failed { message, .. } if !message.contains(KEY))
    );
    assert_eq!(
        client
            .parse_webhook(&signed_headers(no_media, 0), no_media)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidResponse
    );
    let mut duplicate = signed_headers(done, 0);
    duplicate.append(
        "x-openrouter-signature",
        duplicate["x-openrouter-signature"].clone(),
    );
    for (headers, body) in [
        (::http::HeaderMap::new(), done.as_slice()),
        (duplicate, done.as_slice()),
        (signed_headers(done, 360), done.as_slice()),
        (signed_headers(done, 0), failed.as_slice()),
    ] {
        let error = registry
            .verify_webhook(route, &headers, body)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.response_body().is_none());
        assert!(client.parse_webhook(&headers, body).await.is_err());
    }
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
