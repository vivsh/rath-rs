use serde_json::json;

use super::super::*;

/// Preserves endpoint construction for existing image and video clients.
#[test]
fn builds_fal_endpoint() {
    assert_eq!(
        build_endpoint("https://fal.run", "fal-ai/flux/schnell"),
        "https://fal.run/fal-ai/flux/schnell"
    );
    assert_eq!(
        build_endpoint("https://queue.fal.run", "fal-ai/wan/text-to-video"),
        "https://queue.fal.run/fal-ai/wan/text-to-video"
    );
    assert_eq!(queue_base_url("https://fal.run"), "https://queue.fal.run");
}

/// Preserves image options and typed-field precedence.
#[test]
fn builds_image_payload() {
    let options = Some(json!({"num_images": 2, "guidance_scale": 3.5}));
    let request = ImageRequest::new("a brass astrolabe".into())
        .with_size("landscape_4_3".into())
        .with_provider_config(json!({"num_images": 1}));
    let payload = crate::registry::translation::fields(
        &|_: &str,
          plan: &crate::images::ImagePlan<'_>,
          fields: &mut crate::registry::InputFields| image::translate(None, plan, fields),
        "fal-ai/flux/schnell",
        &crate::images::ImagePlan::Complete(&request),
        options.as_ref(),
        request.provider_config(),
    )
    .unwrap();
    assert_eq!(payload["prompt"], "a brass astrolabe");
    assert_eq!(payload["image_size"], "landscape_4_3");
    assert!(!payload.contains_key("model"));
    assert_eq!(payload["num_images"], 1);
    assert_eq!(payload["guidance_scale"], 3.5);
}

/// Preserves image URL extraction.
#[test]
fn extracts_image_urls() {
    let raw = json!({
        "images": [
            {"url": "https://example.com/one.png", "content_type": "image/png"}
        ]
    });
    let images = extract_images(&raw, "").unwrap();
    assert_eq!(images.len(), 1);
    assert!(matches!(&images[0], ImageData::Url { url } if url == "https://example.com/one.png"));
}

/// Preserves video URL extraction.
#[test]
fn extracts_video_url() {
    let raw = json!({
        "video": {"url": "https://example.com/out.mp4", "content_type": "video/mp4"}
    });
    let videos = extract_videos(&raw, "").unwrap();
    assert_eq!(videos.len(), 1);
    assert!(matches!(&videos[0], VideoData::Url { url } if url == "https://example.com/out.mp4"));
}

/// Preserves queued and running video status mapping.
#[test]
fn maps_pending_statuses() {
    let queued = video_status_from_pending(json!({
        "status": "IN_QUEUE",
        "queue_position": 7
    }));
    assert!(matches!(
        queued,
        VideoJobStatus::Queued {
            queue_position: Some(7),
            ..
        }
    ));

    let running = video_status_from_pending(json!({"status": "IN_PROGRESS"}));
    assert!(matches!(running, VideoJobStatus::Running { .. }));
}
