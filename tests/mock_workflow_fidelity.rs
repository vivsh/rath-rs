//! Provider identity, recovery evidence and stream timing in application-style workflows.
#![cfg(feature = "testing")]

use futures_util::StreamExt;
use rath::{
    ErrorBody, ErrorKind, GenerationMetadata, JobOperation, JobReceipt, JobStatus, Provider,
    ProviderCost, RathError,
    images::{ImageOptions, ImageRequest, ImageResponse},
    llm::{LlmEvent, LlmOptions, LlmOutput, LlmResponse, Message},
    testing::{Fixture, MockScenario, Reply, ScriptedStream},
    video::{VideoData, VideoOptions, VideoRequest, VideoResponse},
};
use serde_json::json;
use std::{path::Path, time::Duration};

const FAL_VIDEO: &str = "fal:///fixture/paid-video";
const WAVE_VIDEO: &str = "wavespeed:///fixture/clip";
const IMAGE: &str = "fal:///fixture/image";
const LLM: &str = "openrouter:///fixture/text";
const ACCOUNT_A: &str = "https://account-a.example";
const ACCOUNT_B: &str = "https://account-b.example";

fn clip(name: &str) -> VideoResponse {
    VideoResponse::new(vec![VideoData::Url {
        url: format!("https://media.example/{name}.mp4"),
    }])
}

fn route_for(origin: &str) -> String {
    // Exercise a real Rath URL option instead of adding a mock-only account label.
    format!("{WAVE_VIDEO}?base_url={origin}")
}

#[tokio::test]
async fn uncertain_paid_submission_restores_accepted_receipt_without_resubmission() {
    let status_url = "https://queue.example/fixture/paid-video/requests/paid-42/status";
    let response_url = "https://queue.example/fixture/paid-video/requests/paid-42";
    let evidence = json!({
        "request_id": "paid-42",
        "status_url": status_url,
        "response_url": response_url,
    });
    let error = RathError::new(
        ErrorKind::AcceptanceUnknown,
        "submission acknowledgement was interrupted",
    )
    .with_context(Provider::Fal, "video submission")
    .with_request_id("paid-42", &[])
    .with_body(
        ErrorBody::Complete(serde_json::to_vec(&evidence).unwrap()),
        &[],
    );
    let cost = ProviderCost::new("0.012345678901", "USD").unwrap();
    let scenario = MockScenario::builder()
        .video(FAL_VIDEO)
        .submit(Reply::error(error))
        .video(FAL_VIDEO)
        .poll(
            "paid-42",
            Reply::ok(JobStatus::Running {
                retry_after: Some("1".into()),
            })
            .matching(
                "restored status and result endpoints",
                move |receipt: &JobReceipt| {
                    receipt.status_url.as_deref() == Some(status_url)
                        && receipt.response_url.as_deref() == Some(response_url)
                },
            )
            .matching_url("original model locator", |url| {
                url.provider() == &Provider::Fal && url.model() == "fixture/paid-video"
            }),
        )
        .video(FAL_VIDEO)
        .poll(
            "paid-42",
            JobStatus::Succeeded(
                clip("paid")
                    .with_provider(Provider::Fal)
                    .with_provider_request_id("paid-42"),
            ),
        )
        .billing(Provider::Fal, "paid-42", Some(cost.clone()))
        .build()
        .unwrap();

    let registry = scenario.registry().unwrap();
    let client = registry
        .video(FAL_VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let error = client.submit(&VideoRequest::default()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
    assert_eq!(error.provider(), Some(&Provider::Fal));
    let body = error.response_body().unwrap();
    assert!(body.is_complete());
    let accepted: serde_json::Value = serde_json::from_slice(body.bytes()).unwrap();
    let id = error.request_id().unwrap();
    assert_eq!(accepted["request_id"].as_str(), Some(id));
    let mut receipt = JobReceipt::new(
        id.into(),
        Provider::Fal,
        "fixture/paid-video".into(),
        JobOperation::Video,
    );
    receipt.status_url = accepted["status_url"].as_str().map(str::to_owned);
    receipt.response_url = accepted["response_url"].as_str().map(str::to_owned);
    let saved = serde_json::to_vec(&receipt).unwrap();
    drop(client);
    drop(registry);

    let registry = scenario.registry().unwrap();
    let client = registry
        .video(FAL_VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let restored: JobReceipt = serde_json::from_slice(&saved).unwrap();
    assert!(matches!(
        client.poll(&restored).await.unwrap(),
        JobStatus::Running { .. }
    ));
    let JobStatus::Succeeded(output) = client.poll(&restored).await.unwrap() else {
        panic!("the accepted job did not complete")
    };
    assert_eq!(
        registry.fetch_provider_cost(&output).await.unwrap(),
        Some(cost)
    );
    assert_eq!(
        scenario
            .calls()
            .unwrap()
            .iter()
            .filter(|call| call.operation == "video.submit")
            .count(),
        1
    );
    scenario.verify().unwrap();
}

#[tokio::test]
async fn concurrent_same_model_same_job_id_disambiguates_endpoints_and_restored_polls() {
    let route_a = route_for(ACCOUNT_A);
    let route_b = route_for(ACCOUNT_B);
    let scenario = MockScenario::builder()
        .unordered(|s| {
            s.video(WAVE_VIDEO)
                .job("shared-id")
                .matching_url("account A", |url| url.base_url() == Some(ACCOUNT_A))
                .running()
                .succeeds(clip("A"))
                .video(WAVE_VIDEO)
                .job("shared-id")
                .matching_url("account B", |url| url.base_url() == Some(ACCOUNT_B))
                .running()
                .succeeds(clip("B"))
        })
        .build()
        .unwrap();

    let registry = scenario.registry().unwrap();
    let a = registry
        .video(&route_a, VideoOptions::default())
        .await
        .unwrap();
    let b = registry
        .video(&route_b, VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::default();
    let (a_receipt, b_receipt) = tokio::join!(a.submit(&request), b.submit(&request));
    let a_receipt = a_receipt.unwrap();
    let b_receipt = b_receipt.unwrap();
    // The issuing provider, model and ID are intentionally identical across accounts.
    assert_eq!(a_receipt.id, b_receipt.id);
    assert_eq!(a_receipt.provider_model, b_receipt.provider_model);
    let saved_a = serde_json::to_vec(&a_receipt).unwrap();
    let saved_b = serde_json::to_vec(&b_receipt).unwrap();
    drop(a);
    drop(b);
    drop(registry);

    let registry = scenario.registry().unwrap();
    let a = registry
        .video(&route_a, VideoOptions::default())
        .await
        .unwrap();
    let b = registry
        .video(&route_b, VideoOptions::default())
        .await
        .unwrap();
    let ra: JobReceipt = serde_json::from_slice(&saved_a).unwrap();
    let rb: JobReceipt = serde_json::from_slice(&saved_b).unwrap();
    let (a_running, b_running) = tokio::join!(a.poll(&ra), b.poll(&rb));
    assert!(matches!(a_running.unwrap(), JobStatus::Running { .. }));
    assert!(matches!(b_running.unwrap(), JobStatus::Running { .. }));
    let (a_done, b_done) = tokio::join!(a.poll(&ra), b.poll(&rb));
    for (status, expected) in [(a_done.unwrap(), "A"), (b_done.unwrap(), "B")] {
        let JobStatus::Succeeded(response) = status else {
            panic!("missing completed job")
        };
        assert!(
            matches!(&response.videos[0], VideoData::Url { url } if url == &format!("https://media.example/{expected}.mp4"))
        );
        assert_eq!(response.provider_request_id(), Some("shared-id"));
    }
    scenario.verify().unwrap();

    let strict = MockScenario::builder()
        .video(WAVE_VIDEO)
        .job("one-account")
        .matching_url("original endpoint", |url| url.base_url() == Some(ACCOUNT_A))
        .succeeds(clip("A"))
        .build()
        .unwrap();
    let registry = strict.registry().unwrap();
    let a = registry
        .video(&route_a, VideoOptions::default())
        .await
        .unwrap();
    let b = registry
        .video(&route_b, VideoOptions::default())
        .await
        .unwrap();
    let receipt = a.submit(&request).await.unwrap();
    assert!(
        b.poll(&receipt)
            .await
            .unwrap_err()
            .to_string()
            .contains("unexpected")
    );
    assert!(matches!(
        a.poll(&receipt).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    // An application swallowing the wrong-account poll still fails verification.
    assert!(
        strict
            .verify()
            .unwrap_err()
            .to_string()
            .contains("unexpected")
    );
}

#[tokio::test(start_paused = true)]
async fn stalled_partial_stream_times_out_while_other_work_completes_then_releases_branch() {
    let scenario = MockScenario::builder()
        .unordered(|s| {
            s.branch(|b| {
                b.llm(LLM)
                    .execute_stream(
                        ScriptedStream::stalled([LlmEvent::TextDelta {
                            text: "partial".into(),
                        }])
                        .unwrap(),
                    )
                    .llm(LLM)
                    .execute(LlmResponse::new(
                        Provider::OpenRouter,
                        LlmOutput::Output("recovered".into()),
                    ))
            })
            .image(IMAGE)
            .generate_image(ImageResponse::new(vec![rath::images::ImageData::Url {
                url: "https://media.example/portrait.png".into(),
            }]))
        })
        .build()
        .unwrap();

    let registry = scenario.registry().unwrap();
    let llm = registry.llm(LLM, LlmOptions::default()).await.unwrap();
    let image = registry
        .image(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let messages = [Message::user("story")];
    let mut stream = llm.execute_stream(&messages).await.unwrap();
    let first = stream.next().await.unwrap().unwrap();
    assert!(matches!(first, LlmEvent::TextDelta { text } if text == "partial"));

    let start = tokio::time::Instant::now();
    let image_request = ImageRequest::new("portrait".into());
    let (timeout, image_result) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(5), stream.next()),
        image.generate_image(&image_request)
    );
    assert!(image_result.is_ok());
    assert!(timeout.is_err());
    assert_eq!(start.elapsed(), Duration::from_secs(5));
    assert!(
        scenario
            .verify()
            .unwrap_err()
            .to_string()
            .contains("unfinished")
    );
    // Timing out a single next() future does not release the underlying stream.
    drop(stream);
    assert!(
        matches!(llm.execute(&messages).await.unwrap().output, LlmOutput::Output(output) if output == json!("recovered"))
    );
    scenario.verify().unwrap();
}

#[tokio::test]
async fn compact_completion_binds_known_metadata_while_explicit_polls_preserve_raw_metadata() {
    let image = Fixture::file(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mock_scenario/fixtures/portrait.png"),
    )
    .image()
    .await
    .unwrap();
    let cost = ProviderCost::new("0.00001234567", "USD").unwrap();
    let scenario = MockScenario::builder()
        .image(IMAGE)
        .job("image-1")
        .succeeds(image)
        .billing(Provider::Fal, "image-1", Some(cost.clone()))
        .video(WAVE_VIDEO)
        .job("wave-1")
        .succeeds(clip("wave"))
        .billing(Provider::WaveSpeed, "wave-1", Some(cost.clone()))
        .video(WAVE_VIDEO)
        .job("explicit-1")
        .succeeds(
            clip("explicit")
                .with_provider_model("echoed-model")
                .with_provider_cost(ProviderCost::new("0", "USD").unwrap()),
        )
        .video(WAVE_VIDEO)
        .job("raw-1")
        .finish()
        .video(WAVE_VIDEO)
        .poll("raw-1", JobStatus::Succeeded(clip("raw")))
        .build()
        .unwrap();
    let registry = scenario.registry().unwrap();
    let image = registry
        .image(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let rath::Submission::Queued(receipt) = image
        .submit(&ImageRequest::new("portrait".into()))
        .await
        .unwrap()
    else {
        panic!("expected receipt")
    };
    let JobStatus::Succeeded(image) = image.poll(&receipt).await.unwrap() else {
        panic!("expected image")
    };
    assert_eq!(image.provider(), Some(&Provider::Fal));
    assert_eq!(image.provider_request_id(), Some("image-1"));
    assert!(image.provider_model().is_none());
    assert!(image.provider_cost().is_none());
    assert_eq!(
        registry.fetch_provider_cost(&image).await.unwrap(),
        Some(cost.clone())
    );

    let video = registry
        .video(WAVE_VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let receipt = video.submit(&VideoRequest::default()).await.unwrap();
    let JobStatus::Succeeded(wave) = video.poll(&receipt).await.unwrap() else {
        panic!("expected video")
    };
    assert_eq!(wave.provider(), Some(&Provider::WaveSpeed));
    assert_eq!(wave.provider_request_id(), Some("wave-1"));
    assert_eq!(wave.provider_model(), Some("fixture/clip"));
    assert_eq!(
        registry.fetch_provider_cost(&wave).await.unwrap(),
        Some(cost)
    );

    let receipt = video.submit(&VideoRequest::default()).await.unwrap();
    let JobStatus::Succeeded(explicit) = video.poll(&receipt).await.unwrap() else {
        panic!("expected explicitly reported metadata")
    };
    assert_eq!(explicit.provider_model(), Some("echoed-model"));
    assert_eq!(explicit.provider_request_id(), Some("explicit-1"));
    assert_eq!(
        registry.fetch_provider_cost(&explicit).await.unwrap(),
        Some(ProviderCost::new("0", "USD").unwrap())
    );

    let receipt = video.submit(&VideoRequest::default()).await.unwrap();
    let JobStatus::Succeeded(raw) = video.poll(&receipt).await.unwrap() else {
        panic!("expected raw result")
    };
    assert!(raw.provider().is_none());
    assert!(raw.provider_request_id().is_none());
    assert!(raw.provider_model().is_none());
    scenario.verify().unwrap();
}

#[tokio::test]
async fn malformed_mock_identifiers_are_rejected_consistently() {
    assert!(
        MockScenario::builder()
            .video(WAVE_VIDEO)
            .job(" ")
            .finish()
            .build()
            .is_err()
    );
    assert!(
        MockScenario::builder()
            .video(WAVE_VIDEO)
            .poll(
                "",
                Reply::error(RathError::new(ErrorKind::Transport, "fail"))
            )
            .build()
            .is_err()
    );
    assert!(
        MockScenario::builder()
            .billing(Provider::Fal, " ", None)
            .build()
            .is_err()
    );
    for scheme in ["fal", "claude", "Not-valid", ""] {
        assert!(
            MockScenario::builder()
                .billing(Provider::External(scheme.into()), "request-id", None)
                .build()
                .is_err(),
            "{scheme}"
        );
    }
    assert!(
        MockScenario::builder()
            .billing(Provider::External("studio".into()), "request-id", None)
            .build()
            .is_ok()
    );
    let malformed = JobReceipt::new(
        String::new(),
        Provider::WaveSpeed,
        "fixture/clip".into(),
        JobOperation::Video,
    );
    let scenario = MockScenario::builder()
        .video(WAVE_VIDEO)
        .submit(malformed)
        .build()
        .unwrap();
    let registry = scenario.registry().unwrap();
    let video = registry
        .video(WAVE_VIDEO, VideoOptions::default())
        .await
        .unwrap();
    assert!(video.submit(&VideoRequest::default()).await.is_err());
    assert!(scenario.verify().is_err());
}

#[tokio::test]
async fn ambiguous_container_extensions_use_the_requested_media_category() {
    use rath::audio::generation::AudioData;
    let prefix = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mock_scenario/fixtures");
    for (file, mime) in [("line.webm", "audio/webm"), ("line.mp4", "audio/mp4")] {
        let path = prefix.join(file);
        let bytes = tokio::fs::read(&path).await.unwrap();
        assert!(!bytes.is_empty());
        let audio = Fixture::file(&path).audio().await.unwrap();
        assert!(
            matches!(&audio.audios()[0], AudioData::Bytes { mime_type, data } if mime_type == mime && data == &bytes)
        );
        let speech = Fixture::file(&path).speech().await.unwrap();
        assert_eq!(speech.mime_type, mime);
        assert_eq!(speech.data, bytes);
    }
    let video = Fixture::file(prefix.join("shot.mp4"))
        .video()
        .await
        .unwrap();
    assert!(
        matches!(&video.videos[0], VideoData::Base64 { mime_type, .. } if mime_type == "video/mp4")
    );
    assert!(
        Fixture::file(prefix.join("line.webm"))
            .image()
            .await
            .is_err()
    );
    assert!(
        ScriptedStream::stalled([LlmEvent::Completed {
            response: LlmResponse::new(Provider::OpenRouter, LlmOutput::Output("done".into()))
        }])
        .is_err()
    );
}
