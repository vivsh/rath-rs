//! The same black-box fixtures run against the frozen 0.3.13 tree and the video pilot.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use http::{json as reply, serve};
use rath::images::{Canvas, ImageData};
use rath::video::{VideoInput, VideoOptions, VideoRequest, VideoSettings};
use rath::{ErrorKind, JobReceipt, JobStatus};
use serde_json::{Value, json};

const WAN: &str = "fal-ai/wan/v2.2-5b/image-to-video";

fn route(base: &str, model: &str) -> String {
    format!("fal:///{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION")
}

/// Uses known media locations without fetching any source media.
fn request() -> VideoRequest {
    VideoRequest::new(
        "Boat".into(),
        VideoInput::ImageToVideo {
            start_image: ImageData::Url {
                url: "https://media.example/first.png".into(),
            },
            end_image: None,
        },
    )
    .with_settings(
        VideoSettings::default()
            .with_duration_seconds(5)
            .with_canvas(Canvas::aspect_ratio(16, 9)),
    )
}

fn body(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// The effective frame rate includes both boundary frames, and typed inputs own media aliases.
#[tokio::test]
async fn wan_wire_contract_and_restart() {
    let (base, wires) = serve(vec![
        reply(http::ack("fal-ai/wan")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"video":{"url":"https://media.example/movie.mp4"}})),
        reply(http::ack("fal-ai/wan")),
    ]);
    let url = route(&base, WAN);
    let options = VideoOptions::default().with_provider_config(json!({
        "frames_per_second":30, "prompt":"old", "image_url":"old", "end_image_url":"old",
        "start_image_url":"old", "video_url":"old", "seed":7
    }));
    let client = options.create(&url).await.unwrap();
    let req = request().with_webhook_url("https://app.example/done".into());
    let receipt = client
        .with_provider_header("X-Trace", "submit")
        .unwrap()
        .submit(&req)
        .await
        .unwrap();
    assert_eq!(receipt.provider_model, WAN);
    let saved = serde_json::to_vec(&receipt).unwrap();
    drop(client);
    let restored: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let client = VideoOptions::default().create(&url).await.unwrap();
    assert!(matches!(
        client.poll(&restored).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    client.submit(&request()).await.unwrap();
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 4);
    assert!(wires[0].starts_with(&format!("POST /{WAN}?fal_webhook=")));
    assert!(wires[0].contains("x-trace: submit"));
    assert_eq!(
        body(&wires[0]),
        json!({"prompt":"Boat","image_url":"https://media.example/first.png",
        "frames_per_second":30,"num_frames":151,"aspect_ratio":"16:9","seed":7})
    );
    assert!(
        wires[1..3]
            .iter()
            .all(|w| w.starts_with("GET /fal-ai/wan/requests/job") && !w.contains("x-trace"))
    );
    assert_eq!(body(&wires[3])["num_frames"], 121);
}

/// Compatibility borrows only the contract. Request overrides win, and native mode skips all conversions.
#[tokio::test]
async fn wan_alias_native_and_per_call_controls() {
    let (base, wires) = serve(vec![
        reply(http::ack("vendor/custom")),
        reply(http::ack("vendor/custom")),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_fixture_model("fal:///vendor/custom/video", &format!("fal:///{WAN}"))
        .unwrap();
    let client = registry
        .video(
            &route(&base, "vendor/custom/video"),
            VideoOptions::default().with_provider_config(json!({"frames_per_second":30})),
        )
        .await
        .unwrap();
    drop(registry);
    let req = request().with_provider_config(json!({"frames_per_second":12}));
    let restored = serde_json::from_value(serde_json::to_value(&req).unwrap()).unwrap();
    let receipt = client.submit(&restored).await.unwrap();
    assert_eq!(receipt.provider_model, "vendor/custom/video");
    let native = VideoRequest::new(
        String::new(),
        VideoInput::Native {
            payload: json!({"num_frames":11,"script":"custom"}),
        },
    );
    client.submit(&native).await.unwrap();
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 2);
    assert!(
        calls
            .iter()
            .all(|s| s.starts_with("POST /vendor/custom/video "))
    );
    assert_eq!(body(&calls[0])["num_frames"], 61);
    assert_eq!(
        body(&calls[1]),
        json!({"frames_per_second":30,"num_frames":11,"script":"custom"})
    );
}

/// Invalid native settings and unrepresentable output requests stop before submission.
#[tokio::test]
async fn wan_failures_are_local_and_typed() {
    let (base, wires) = serve(vec![reply(json!({}))]);
    let client = VideoOptions::default()
        .create(&route(&base, WAN))
        .await
        .unwrap();
    for (controls, kind, detail) in [
        (
            json!({"num_frames":121}),
            ErrorKind::Validation,
            "num_frames",
        ),
        (
            json!({"frames_per_second":0}),
            ErrorKind::Validation,
            "frames_per_second",
        ),
        (
            json!({"frames_per_second":60}),
            ErrorKind::UnsupportedCapability,
            "duration",
        ),
        (json!({"duration":5}), ErrorKind::Validation, "duration"),
        (
            json!({"multi_prompt":[]}),
            ErrorKind::Validation,
            "multi_prompt",
        ),
        (
            json!({"num_interpolated_frames":1,"adjust_fps_for_interpolation":false}),
            ErrorKind::UnsupportedCapability,
            "interpolation",
        ),
    ] {
        let req = request().with_provider_config(controls);
        let error = client.validate(&req).unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(error.message().contains(detail), "{error}");
        assert_eq!(client.submit(&req).await.unwrap_err().kind(), kind);
    }
    assert_eq!(wires.try_iter().count(), 0);
}

#[path = "support/catalog.rs"]
mod catalog_fixture;

use catalog_fixture::FixtureBindings;
