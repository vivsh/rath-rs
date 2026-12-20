//! Public compact scenario syntax and fair interleaving of complete job scripts.
#![cfg(feature = "testing")]

use base64::{Engine, engine::general_purpose::STANDARD};
use rath::{
    ErrorKind, JobOperation, JobReceipt, JobStatus, Provider, RathError, Submission,
    audio::{
        generation::AudioData,
        music::{MusicOptions, MusicRequest, MusicSettings},
        speech::{SpeechOptions, SpeechRequest},
    },
    images::{ImageData, ImageOptions, ImageRequest},
    llm::{LlmEvent, LlmOutput, LlmResponse},
    testing::{Fixture, MockScenario, Reply, ScriptedStream},
    video::{VideoData, VideoInput, VideoOptions, VideoRequest},
};
use std::{path::Path, time::Duration};

const IMAGE: &str = "fal:///fixture/image";
const SPEECH: &str = "fal:///fixture/speech";
const VIDEO: &str = "wavespeed:///fixture/video";
const MUSIC: &str = "fal:///fixture/music";
const PNG: &[u8] = include_bytes!("mock_scenario/fixtures/portrait.png");
const WAV: &[u8] = include_bytes!("compatible_models/fixtures/namaste.wav");
const MP4: &[u8] = include_bytes!("mock_scenario/fixtures/shot.mp4");

fn fixture_path(relative: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(relative)
}

#[tokio::test(start_paused = true)]
async fn complete_job_scripts_interleave_with_direct_calls_inside_unordered_group() {
    let portrait = Fixture::encoded("image/png", PNG).image().await.unwrap();
    let narration = Fixture::encoded("audio/wav", WAV).speech().await.unwrap();
    let clip = Fixture::encoded("video/mp4", MP4).video().await.unwrap();
    let failure = RathError::new(ErrorKind::Provider, "scripted terminal failure");
    let scenario = MockScenario::builder()
        .image(IMAGE)
        .generate_image(portrait)
        .unordered(|s| {
            s.video(VIDEO)
                .job("one")
                .matching("first clip", |r| r.prompt() == "first")
                .after(Duration::from_secs(2))
                .running()
                .succeeds(clip)
                .speech(SPEECH)
                .submit(narration)
                .video(VIDEO)
                .job("two")
                .matching("second clip", |r| r.prompt() == "second")
                .poll(
                    Reply::ok(JobStatus::Running {
                        retry_after: Some("1".into()),
                    })
                    .matching_headers("poll correlation", |headers| {
                        headers.contains_key("x-request-id")
                    }),
                )
                .failed(failure)
        })
        .build()
        .unwrap();

    let registry = scenario.registry().unwrap();
    let image = registry
        .image(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let portrait = image
        .generate_image(&ImageRequest::new("portrait".into()))
        .await
        .unwrap()
        .images
        .remove(0);
    let video = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let speech = registry
        .speech(SPEECH, SpeechOptions::default())
        .await
        .unwrap();
    let first = VideoRequest::new(
        "first".into(),
        VideoInput::ImageToVideo {
            start_image: portrait,
            end_image: None,
        },
    );
    let second = VideoRequest::new("second".into(), VideoInput::TextToVideo);
    let speech_request = SpeechRequest::new("hello".into());
    tokio::join!(
        async {
            let receipt = video.submit(&first).await.unwrap();
            assert_eq!(receipt.id, "one");
            assert!(matches!(
                video.poll(&receipt).await.unwrap(),
                JobStatus::Running { .. }
            ));
            let JobStatus::Succeeded(output) = video.poll(&receipt).await.unwrap() else {
                panic!("missing video")
            };
            assert!(
                matches!(&output.videos[0], VideoData::Base64 { data, .. } if STANDARD.decode(data).unwrap() == MP4)
            );
        },
        async {
            let Submission::Complete(output) = speech.submit(&speech_request).await.unwrap() else {
                panic!("missing speech")
            };
            assert_eq!(output.data, WAV);
        },
        async {
            let receipt = video.submit(&second).await.unwrap();
            assert_eq!(receipt.id, "two");
            assert!(
                matches!(video.with_provider_header("x-request-id", "two").unwrap().poll(&receipt).await.unwrap(), JobStatus::Running { retry_after: Some(hint) } if hint == "1")
            );
            assert!(
                matches!(video.poll(&receipt).await.unwrap(), JobStatus::Failed(error) if error.kind() == ErrorKind::Provider)
            );
        },
    );
    scenario.verify().unwrap();
    let calls = scenario.calls().unwrap();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.operation == "video.submit")
            .count(),
        2
    );
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.operation == "video.poll")
            .count(),
        4
    );
}

#[tokio::test]
async fn typed_fixtures_preserve_media_and_reject_invalid_categories_or_missing_bytes() {
    let portrait = Fixture::file(fixture_path("mock_scenario/fixtures/portrait.png"))
        .image()
        .await
        .unwrap();
    assert!(
        matches!(&portrait.images[0], ImageData::Base64 { mime_type, data } if mime_type == "image/png" && STANDARD.decode(data).unwrap() == PNG)
    );
    let speech = Fixture::file(fixture_path("compatible_models/fixtures/namaste.wav"))
        .speech()
        .await
        .unwrap();
    assert_eq!(speech.mime_type, "audio/wav");
    assert_eq!(speech.data, WAV);
    let audio = Fixture::file(fixture_path("compatible_models/fixtures/namaste.wav"))
        .audio()
        .await
        .unwrap();
    assert!(
        matches!(&audio.audios()[0], AudioData::Bytes { mime_type, data } if mime_type == "audio/wav" && data == WAV)
    );
    let video = Fixture::file(fixture_path("mock_scenario/fixtures/shot.mp4"))
        .video()
        .await
        .unwrap();
    assert!(
        matches!(&video.videos[0], VideoData::Base64 { mime_type, data } if mime_type == "video/mp4" && STANDARD.decode(data).unwrap() == MP4)
    );
    assert!(Fixture::encoded("video/mp4", MP4).image().await.is_err());
    assert!(Fixture::encoded("image/png", []).image().await.is_err());
    assert!(Fixture::bytes(PNG).image().await.is_err());
    assert!(
        Fixture::file(fixture_path("mock_scenario/fixtures/missing.png"))
            .image()
            .await
            .is_err()
    );
    assert!(
        Fixture::file(fixture_path("mock_scenario/fixtures/unsupported.xyz"))
            .video()
            .await
            .is_err()
    );
}

#[tokio::test]
async fn explicit_receipt_and_poll_remain_available_for_recovery_scenarios() {
    let mut fixture = JobReceipt::new(
        "saved-track".into(),
        Provider::Fal,
        "fixture/music".into(),
        JobOperation::Music { count: None },
    );
    fixture.raw_metadata = Some(serde_json::json!({"opaque": "saved"}));
    let result = Fixture::encoded("audio/wav", WAV).audio().await.unwrap();
    let scenario = MockScenario::builder()
        .music(MUSIC)
        .submit_receipt(fixture)
        .music(MUSIC)
        .poll("saved-track", JobStatus::Succeeded(result))
        .build()
        .unwrap();
    let registry = scenario.registry().unwrap();
    let music = registry
        .music(MUSIC, MusicOptions::default())
        .await
        .unwrap();
    let request =
        MusicRequest::new("score".into()).with_settings(MusicSettings::default().with_count(1));
    let Submission::Queued(receipt) = music.submit(&request).await.unwrap() else {
        panic!("missing receipt")
    };
    assert_eq!(
        receipt.raw_metadata,
        Some(serde_json::json!({"opaque": "saved"}))
    );
    assert!(matches!(
        receipt.operation,
        JobOperation::Music { count: Some(1) }
    ));
    let saved = serde_json::to_vec(&receipt).unwrap();
    let restored: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let registry = scenario.registry().unwrap();
    let music = registry
        .music(MUSIC, MusicOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        music.poll(&restored).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    scenario.verify().unwrap();
}

#[test]
fn malformed_jobs_and_streams_have_explicit_diagnostics() {
    let response = LlmResponse::new(Provider::OpenAi, LlmOutput::Output("done".into()));
    assert!(ScriptedStream::new([]).is_err());
    assert!(ScriptedStream::cancelled([LlmEvent::Completed { response }]).is_err());
    assert!(
        MockScenario::builder()
            .video(VIDEO)
            .job(" ")
            .finish()
            .build()
            .is_err()
    );
}
