//! Fixed request fixtures shared with the pre-migration client, using only loopback HTTP.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;

use http::{json as reply, serve};
use rath::audio::{
    generation::AudioData,
    music::{MusicOptions, MusicRequest},
    sound::{SoundOptions, SoundRequest},
    stt::{SttOptions, SttRequest},
    tts::{TtsOptions, TtsRequest, TtsSettings},
};
use rath::images::{ImageData, ImageOptions, ImageRequest, ImageSettings};
use rath::video::{
    LipSyncMode, LipSyncModel, VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest,
};
use rath::{ErrorKind, Submission};
use serde_json::{Value, json};

fn route(provider: &str, model: &str, base: &str) -> String {
    format!("{provider}:///{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION")
}

fn frame() -> ImageData {
    ImageData::Url {
        url: "https://example.org/frame.png".into(),
    }
}

fn clip() -> VideoData {
    VideoData::Url {
        url: "https://example.org/clip.mp4".into(),
    }
}

/// Checks fal's endpoint and credential envelope before returning its JSON inputs.
fn fal_body(request: String, model: &str) -> Value {
    let (head, body) = request.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with(&format!("POST /{model} HTTP/1.1")));
    assert!(
        head.to_ascii_lowercase()
            .contains(&format!("authorization: key {}", env!("CARGO_PKG_VERSION")))
    );
    serde_json::from_str(body).unwrap()
}

fn ack(model: &str) -> (u16, &'static str, String) {
    reply(http::ack(
        &model.split('/').take(2).collect::<Vec<_>>().join("/"),
    ))
}

/// Every supported fal image family retains generation, prospective edits and native precedence.
#[tokio::test]
async fn fal_image_contracts() {
    for (family, generate, edit) in [
        (
            "blackforestlabs/flux-3/klein",
            "/text-to-image",
            "/edit-image",
        ),
        ("bytedance/seedream/v5/pro", "/text-to-image", "/edit"),
        ("openai/gpt-image-2", "", "/edit"),
        ("fal-ai/flux-2/klein/9b", "", "/edit"),
        ("fal-ai/nano-banana-2", "", "/edit"),
        ("fal-ai/nano-banana-pro", "", "/edit"),
    ] {
        for suffix in [generate, edit] {
            let model = format!("{family}{suffix}");
            let (base, calls) = serve(vec![reply(
                json!({"images":[{"url":"https://example.org/result.png"}]}),
            )]);
            let client = ImageOptions::default()
                .with_provider_config(json!({"prompt":"default","seed":4}))
                .create(&route("fal", &model, &base))
                .await
                .unwrap();
            let mut request = ImageRequest::new("Test".into())
                .with_settings(ImageSettings::default().with_count(1))
                .with_provider_config(json!({"seed":9}));
            let mut expected = json!({"prompt":"Test","seed":9,"model":model,"num_images":1});
            if suffix == edit {
                client.validate_plan(&request, 1).unwrap();
                let error = client.validate(&request).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Validation);
                assert!(error.message().contains("requires reference images"));
                request = request.with_references(vec![frame()]);
                expected["image_urls"] = json!(["https://example.org/frame.png"]);
            } else {
                assert_eq!(
                    client.validate_plan(&request, 1).unwrap_err().kind(),
                    ErrorKind::UnsupportedCapability
                );
            }
            assert!(calls.try_recv().is_err());
            assert_eq!(
                client.generate_image(&request).await.unwrap().images.len(),
                1
            );
            assert_eq!(fal_body(calls.try_recv().unwrap(), &model), expected);
        }
    }
}

/// Verified speech endpoints keep their distinct text keys, defaults, and queue identities.
#[tokio::test]
async fn fal_speech_contracts() {
    for (model, key) in [
        ("fal-ai/kokoro/american-english", "prompt"),
        ("fal-ai/elevenlabs/tts/turbo-v2.5", "text"),
        ("fal-ai/elevenlabs/tts/eleven-v3", "text"),
        ("fal-ai/minimax/speech-2.8-hd", "prompt"),
        ("fal-ai/minimax/speech-2.8-turbo", "prompt"),
        ("fal-ai/chatterbox/text-to-speech", "text"),
        ("fal-ai/chatterbox/text-to-speech/turbo", "text"),
        ("fal-ai/f5-tts", "gen_text"),
        ("google/gemini-3.8-flash-tts", "prompt"),
        ("google/gemini-3.8-flash-lite-tts", "prompt"),
        ("bytedance/seed-audio-1.5/text-to-audio", "prompt"),
        ("fal-ai/qwen-3-tts/text-to-speech/1.7b", "text"),
    ] {
        let (base, calls) = serve(vec![ack(model)]);
        let client = TtsOptions::default()
            .create(&route("fal", model, &base))
            .await
            .unwrap();
        let request = TtsRequest::new("Hello".into());
        let error = client
            .validate(&request.clone().with_format("bad".into()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("legacy Fal format selector"));
        assert!(calls.try_recv().is_err());
        let Submission::Queued(job) = client.submit(&request).await.unwrap() else {
            panic!("expected fal receipt")
        };
        assert_eq!(job.provider_model, model);
        let mut expected = json!({(key):"Hello"});
        if model.contains("minimax") {
            expected["output_format"] = json!("url");
        }
        if model.contains("qwen") {
            expected["max_new_tokens"] = json!(4096);
        }
        assert_eq!(fal_body(calls.try_recv().unwrap(), model), expected);
    }
}

/// A nested native default still conflicts with a typed speed when a sibling is overridden.
#[tokio::test]
async fn fal_speech_nested_conflict() {
    let (base, calls) = serve(vec![]);
    let client = TtsOptions::default()
        .with_provider_config(json!({"voice_setting":{"speed":1.1}}))
        .create(&route("fal", "fal-ai/minimax/speech-2.8-hd", &base))
        .await
        .unwrap();
    let request = TtsRequest::new("Hello".into())
        .with_settings(TtsSettings::default().with_speed(0.8))
        .with_provider_config(json!({"voice_setting":{"pitch":3}}));
    let error = client.submit(&request).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("/voice_setting/speed"));
    assert!(calls.try_recv().is_err());
}

/// Both speech recognition routes send exactly one MIME-labelled recording.
#[tokio::test]
async fn fal_transcription_contracts() {
    for model in [
        "fal-ai/wizper",
        "fal-ai/elevenlabs/speech-to-text/scribe-v2",
    ] {
        let (base, calls) = serve(vec![ack(model)]);
        let client = SttOptions::default()
            .create(&route("fal", model, &base))
            .await
            .unwrap();
        let error = client
            .validate(&SttRequest::new("audio/wav".into(), vec![]))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("audio must not be empty"));
        let request = SttRequest::new("audio/wav".into(), vec![1, 2, 3]);
        assert!(matches!(
            client.submit(&request).await.unwrap(),
            Submission::Queued(_)
        ));
        assert_eq!(
            fal_body(calls.try_recv().unwrap(), model),
            json!({"audio_url":"data:audio/wav;base64,AQID"})
        );
    }
}

/// All verified sound and music bindings keep their provider-specific fields and queue paths.
#[tokio::test]
async fn fal_audio_generation_contracts() {
    for model in [
        "fal-ai/elevenlabs/sound-effects/v2",
        "elevenlabs/sound-effects/v3",
        "fal-ai/stable-audio-3/small/sfx/text-to-audio",
    ] {
        let (base, calls) = serve(vec![ack(model)]);
        let client = SoundOptions::default()
            .create(&route("fal", model, &base))
            .await
            .unwrap();
        let request = SoundRequest::new("wind".into());
        let error = client
            .validate(&SoundRequest::new(String::new()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("prompt must not be blank"));
        assert!(matches!(
            client.submit(&request).await.unwrap(),
            Submission::Queued(_)
        ));
        let expected = if model.contains("stable-audio") {
            json!({"prompt":"wind"})
        } else {
            json!({"text":"wind","output_format":"mp3_44100_128"})
        };
        assert_eq!(fal_body(calls.try_recv().unwrap(), model), expected);
    }
    for model in [
        "fal-ai/elevenlabs/music",
        "elevenlabs/music/v2",
        "elevenlabs/music/v2.5",
        "google/lyria-3.5",
        "minimax/music-3",
        "fal-ai/ace-step/prompt-to-audio",
    ] {
        let (base, calls) = serve(vec![ack(model)]);
        let client = MusicOptions::default()
            .create(&route("fal", model, &base))
            .await
            .unwrap();
        let mut request = MusicRequest::new("fixture".into());
        let mut expected = json!({"prompt":"fixture"});
        if model.contains("elevenlabs") {
            expected["output_format"] = json!("mp3_44100_128");
        }
        if model.contains("minimax") {
            request = request.with_instrumental(true);
            expected["lyrics"] = json!("[instrumental]");
        }
        let error = client
            .validate(&MusicRequest::new(String::new()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("prompt must not be blank"));
        assert!(
            matches!(client.submit(&request).await.unwrap(), Submission::Queued(job) if job.provider_model == model)
        );
        assert_eq!(fal_body(calls.try_recv().unwrap(), model), expected);
    }
}

/// Each fal video contract keeps the exact media roles, including the lip-sync model selector.
#[tokio::test]
async fn fal_video_contracts() {
    for (model, role) in [
        ("fal-ai/kling-video/v3/pro/text-to-video", "text"),
        ("fal-ai/wan/v2.2-a14b/text-to-video", "text"),
        ("minimax/h3-max-turbo/image-to-video", "image_url"),
        (
            "fal-ai/kling-video/v3/pro/image-to-video",
            "start_image_url",
        ),
        ("fal-ai/wan/v2.2-5b/image-to-video", "image_url"),
        ("fal-ai/veo3.1/fast/image-to-video", "image_url"),
        ("fal-ai/veo3.1/fast/first-last-frame-to-video", "frames"),
        ("lightricks/ltx-2.5/image-to-video/fast", "image_url"),
        ("bytedance/seedance-2.5/us/image-to-video", "image_url"),
        ("bytedance/seedance-2.5/us/reference-to-video", "refs"),
        ("fal-ai/kling-video/v3/pro/motion-control", "motion"),
        ("fal-ai/kling-video/v2.6/standard/motion-control", "motion"),
        ("fal-ai/kling-video/v3/standard/motion-control", "motion"),
        ("fal-ai/sync-lipsync/v2", "sync"),
    ] {
        let (base, calls) = serve(vec![ack(model)]);
        let client = VideoOptions::default()
            .create(&route("fal", model, &base))
            .await
            .unwrap();
        let url = "https://example.org/frame.png";
        let video = "https://example.org/clip.mp4";
        let (input, expected) = match role {
            "text" => (VideoInput::TextToVideo, json!({"prompt":"Test"})),
            "motion" => (
                VideoInput::MotionTransfer {
                    character_image: frame(),
                    driving_video: clip(),
                },
                json!({"prompt":"Test","character_orientation":"video","image_url":url,"video_url":video}),
            ),
            "frames" => (
                VideoInput::ImageToVideo {
                    start_image: frame(),
                    end_image: Some(frame()),
                },
                json!({"prompt":"Test","first_frame_url":url,"last_frame_url":url}),
            ),
            "refs" => (
                VideoInput::ReferenceToVideo {
                    references: vec![VideoReference::Image(frame())],
                },
                json!({"prompt":"Test","image_urls":[url],"task":"reference"}),
            ),
            "sync" => (
                VideoInput::LipSync {
                    video: clip(),
                    audio: AudioData::Url {
                        url: "https://example.org/audio.wav".into(),
                    },
                    model: LipSyncModel::Pro,
                    sync_mode: LipSyncMode::Loop,
                },
                json!({"model":"lipsync-2-pro","sync_mode":"loop","video_url":video,"audio_url":"https://example.org/audio.wav"}),
            ),
            key => (
                VideoInput::ImageToVideo {
                    start_image: frame(),
                    end_image: None,
                },
                json!({"prompt":"Test",(key):url}),
            ),
        };
        let mut request = VideoRequest::new(
            if role == "sync" {
                String::new()
            } else {
                "Test".into()
            },
            input,
        );
        if role == "motion" {
            request = request.with_provider_config(json!({"character_orientation":"video"}));
        }
        let invalid = request
            .clone()
            .with_settings(rath::video::VideoSettings::default().with_duration_seconds(999));
        let error = client.submit(&invalid).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert!(error.to_string().contains("duration"));
        assert!(calls.try_recv().is_err());
        assert_eq!(client.submit(&request).await.unwrap().provider_model, model);
        assert_eq!(fal_body(calls.try_recv().unwrap(), model), expected);
    }
}

/// OpenRouter applies its model envelope and nested frame role to all verified video routes.
#[tokio::test]
async fn openrouter_video_contracts() {
    for model in [
        "google/veo-3.1",
        "google/veo-3.1-fast",
        "google/veo-3.1-lite",
        "tbc/mischief-1",
        "x-ai/grok-imagine-video-1.5-lite",
        "bytedance/seedance-2.0",
        "bytedance/seedance-2.5",
    ] {
        let (base, calls) = serve(vec![reply(
            json!({"id":"job","polling_url":"/videos/job","status":"pending"}),
        )]);
        let client = VideoOptions::default()
            .create(&route("openrouter", model, &base))
            .await
            .unwrap();
        let request = VideoRequest::new(
            "Test".into(),
            VideoInput::ImageToVideo {
                start_image: frame(),
                end_image: None,
            },
        );
        let invalid = request
            .clone()
            .with_settings(rath::video::VideoSettings::default().with_duration_seconds(999));
        let error = client.submit(&invalid).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert!(error.to_string().contains("duration"));
        assert!(calls.try_recv().is_err());
        assert_eq!(client.submit(&request).await.unwrap().provider_model, model);
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with("POST /videos "));
        let body: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            body,
            json!({"model":model,"prompt":"Test","frame_images":[{"type":"image_url","frame_type":"first_frame","image_url":{"url":"https://example.org/frame.png"}}]})
        );
    }
}

/// All three queue envelopes reject unsupported inputs before emitting a job.
#[tokio::test]
async fn queued_contracts_reject_unsupported_roles_before_http() {
    for (provider, image, video) in [
        (
            "wavespeed",
            "wavespeed-ai/z-image/turbo",
            "wavespeed-ai/wan-2.2/image-to-video",
        ),
        ("krea", "image/krea/krea-3", "video/minimax/hailuo-02"),
        (
            "replicate",
            "black-forest-labs/flux-schnell",
            "minimax/video-01",
        ),
    ] {
        let (base, calls) = serve(vec![reply(json!({}))]);
        let pictures = ImageOptions::default()
            .create(&route(provider, image, &base))
            .await
            .unwrap();
        let videos = VideoOptions::default()
            .create(&route(provider, video, &base))
            .await
            .unwrap();
        let edit = ImageRequest::new("Test".into()).with_references(vec![frame()]);
        let text = VideoRequest::new("Test".into(), VideoInput::TextToVideo);
        let edit_error = pictures.generate_image(&edit).await.unwrap_err();
        let role_error = videos.submit(&text).await.unwrap_err();
        for error in [&edit_error, &role_error] {
            assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
            assert_eq!(error.provider().unwrap().as_str(), provider);
        }
        assert!(edit_error.message().contains("text-to-image"));
        assert!(role_error.message().contains("image-to-video"));
        assert!(calls.try_recv().is_err());
    }
}
