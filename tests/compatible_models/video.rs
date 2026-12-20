//! Compatibility of common video guidance with existing provider contracts.
use super::{ack, assert_video_rejected, body, endpoint, fixture, reply, serve};
use rath::ErrorKind;
use rath::images::ImageData;
use rath::video::{VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest};
use serde_json::json;

/// Common and legacy reference lists use the same wire format, even after restoration.
#[tokio::test]
async fn reference_requests_preserve_wire_format() {
    if !fixture("video::reference_requests_preserve_wire_format") {
        return;
    }
    let image = VideoReference::Image(ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "YQ==".into(),
    });
    let video = VideoReference::Video(VideoData::Url {
        url: "https://media.example/reference.mp4".into(),
    });
    for (route, ack, refs) in [
        (
            "fal:///bytedance/seedance-2.5/us/reference-to-video",
            ack("bytedance/seedance-2.5"),
            vec![video.clone()],
        ),
        (
            "openrouter:///bytedance/seedance-2.5",
            json!({"id":"job","polling_url":"/videos/job","status":"pending"}),
            vec![image.clone(), video, image.clone()],
        ),
        (
            "gemini:///veo-3.1-generate-preview",
            json!({"name":"models/veo-3.1-generate-preview/operations/job"}),
            vec![image],
        ),
    ] {
        let (base, calls) = serve(vec![reply(ack); 2]);
        let client = VideoOptions::default()
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        let request = refs.iter().cloned().fold(
            VideoRequest::new("Guide".into(), VideoInput::TextToVideo),
            VideoRequest::with_reference,
        );
        let legacy = VideoRequest::new(
            "Guide".into(),
            VideoInput::ReferenceToVideo { references: refs },
        );
        let restored = serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
        client.submit(&legacy).await.unwrap();
        client.submit(&restored).await.unwrap();
        let original = body(&calls.try_recv().unwrap());
        let updated = body(&calls.try_recv().unwrap());
        assert_eq!(original, updated, "{route}");
        if route.starts_with("fal:") {
            assert_eq!(
                updated["video_urls"],
                json!(["https://media.example/reference.mp4"])
            );
        }
    }
}

/// Built-in endpoints reject extra guidance and new primary roles they cannot preserve.
#[tokio::test]
async fn unsupported_video_combinations_never_reach_the_provider() {
    use rath::audio::generation::AudioData;
    if !fixture("video::unsupported_video_combinations_never_reach_the_provider") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    let frame = ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "YQ==".into(),
    };
    let guided = VideoRequest::new(
        "Guide".into(),
        VideoInput::ImageToVideo {
            start_image: frame.clone(),
            end_image: None,
        },
    )
    .with_reference(VideoReference::Image(frame.clone()));
    let audio = AudioData::Url {
        url: "https://asset.example/speech.wav".into(),
    };
    let speech = VideoRequest::new(
        "Talk".into(),
        VideoInput::SpeechToVideo {
            image: Some(frame),
            audio: audio.clone(),
        },
    );
    let edit = VideoRequest::new(
        "Edit".into(),
        VideoInput::VideoToVideo {
            video: VideoData::Url {
                url: "https://asset.example/source.mp4".into(),
            },
            audio: None,
        },
    );
    let sound = VideoRequest::new("Guide".into(), VideoInput::TextToVideo)
        .with_reference(VideoReference::Audio(audio));
    for route in [
        "fal:///fal-ai/wan/v2.2-5b/image-to-video",
        "fal:///bytedance/seedance-2.5/us/reference-to-video",
        "openrouter:///bytedance/seedance-2.5",
        "gemini:///veo-3.1-generate-preview",
        "wavespeed:///wavespeed-ai/wan-2.2/image-to-video",
        "krea:///video/minimax/hailuo-02",
        "replicate:///minimax/video-01",
    ] {
        for request in [&guided, &speech, &edit, &sound] {
            assert_video_rejected(
                &base,
                route,
                request.clone(),
                json!({}),
                ErrorKind::UnsupportedCapability,
            )
            .await;
        }
    }
    assert!(calls.try_recv().is_err());
}
