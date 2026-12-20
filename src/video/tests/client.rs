use super::*;
use crate::video::{VideoBackend, VideoRequest, VideoResponse};
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus};

/// A downstream client implementing only the original required methods.
struct OriginalClient;

impl VideoBackend for OriginalClient {
    async fn submit(&self, _: &VideoRequest) -> Result<JobReceipt, RathError> {
        Err(RathError::new(ErrorKind::UnsupportedCapability, "test"))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        Err(RathError::new(ErrorKind::UnsupportedCapability, "test"))
    }
}

/// New webhook support does not force existing third-party clients to implement a parser.
#[tokio::test]
async fn default_webhook_method_is_unsupported() {
    let error = OriginalClient
        .parse_webhook(&http::HeaderMap::new(), b"{}")
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
}

/// Existing prompt-only default construction retains the five-second polling default.
#[test]
fn defaults_remain_text_to_video() {
    assert!(matches!(
        VideoRequest::default().input,
        super::super::VideoInput::TextToVideo
    ));
}

/// A fake backend observes the typed lip-sync request and returns an ordinary video job.
#[tokio::test]
async fn lip_sync_uses_existing_backend() {
    use crate::Provider;
    use crate::audio::generation::AudioData;
    use crate::video::{LipSyncMode, LipSyncModel, VideoClient, VideoData, VideoInput};
    struct Fake;
    impl VideoBackend for Fake {
        async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
            assert!(matches!(
                &request.input,
                VideoInput::LipSync {
                    sync_mode: LipSyncMode::Remap,
                    ..
                }
            ));
            Ok(JobReceipt::new(
                "job".into(),
                Provider::Fal,
                "fake".into(),
                JobOperation::Video,
            ))
        }
        async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
            Ok(JobStatus::Running { retry_after: None })
        }
    }
    let client = VideoClient::from_backend(Fake);
    let request = VideoRequest::new(
        String::new(),
        VideoInput::LipSync {
            video: VideoData::Url {
                url: "https://example.com/video".into(),
            },
            audio: AudioData::Url {
                url: "https://example.com/audio".into(),
            },
            model: LipSyncModel::Pro,
            sync_mode: LipSyncMode::Remap,
        },
    );
    let job = client.submit(&request).await.unwrap();
    assert!(matches!(
        client.poll(&job).await.unwrap(),
        JobStatus::Running { .. }
    ));
}

/// Existing serialized requests retain their defaults and custom backends explicitly opt into portable settings.
#[test]
fn custom_backends_accept_legacy_video_requests() {
    use crate::video::{VideoClient, VideoSettings};
    let legacy = serde_json::json!({"prompt":"Pan","input":{"type":"text_to_video"},"webhook_url":null,"provider_config":{"seed":9}});
    let request: VideoRequest = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), legacy);
    let client = VideoClient::from_backend(OriginalClient);
    client.validate(&request).unwrap();
    let timed = request.with_settings(VideoSettings::default().with_duration_seconds(8));
    assert_eq!(
        client.validate(&timed).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
}

/// Existing backends cannot silently interpret new source roles or discard supplemental guidance.
#[test]
fn custom_backends_must_opt_in_to_new_video_roles() {
    use crate::audio::generation::AudioData;
    use crate::video::{VideoClient, VideoData, VideoInput, VideoReference};
    let client = VideoClient::from_backend(OriginalClient);
    let video = VideoData::Url {
        url: "https://media.example/clip.mp4".into(),
    };
    let audio = AudioData::Url {
        url: "https://media.example/voice.wav".into(),
    };
    for request in [
        VideoRequest::new(
            "Talk".into(),
            VideoInput::SpeechToVideo { image: None, audio },
        ),
        VideoRequest::new(
            "Edit".into(),
            VideoInput::VideoToVideo {
                video: video.clone(),
                audio: None,
            },
        ),
        VideoRequest::new("Guide".into(), VideoInput::TextToVideo)
            .with_reference(VideoReference::Video(video)),
    ] {
        assert_eq!(
            client.validate(&request).unwrap_err().kind(),
            ErrorKind::UnsupportedCapability
        );
    }
}
