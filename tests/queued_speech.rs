//! Public TTS lifecycle exercised against a scripted loopback provider.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;
use http::{json as reply, serve};
use rath::{
    ErrorKind, JobReceipt, JobStatus, Submission,
    audio::tts::{TtsClient, TtsOptions, TtsRequest},
};
use serde_json::json;

fn acknowledgement() -> (u16, &'static str, String) {
    reply(
        json!({"request_id":"job","status_url":"BASE/fal-ai/kokoro/requests/job/status","response_url":"BASE/fal-ai/kokoro/requests/job"}),
    )
}
async fn client(base: &str) -> TtsClient {
    TtsOptions::default().create(&format!("fal:///fal-ai/kokoro/american-english?base_url={base}&api_key_env=RATH_SPEECH_FIXTURE_KEY")).await.unwrap()
}
/// Isolates the synthetic credential from concurrently running tests.
fn isolated(name: &str) -> bool {
    if std::env::var("RATH_SPEECH_FIXTURE_KEY").as_deref() == Ok("fixture-only") {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env("RATH_SPEECH_FIXTURE_KEY", "fixture-only")
            .status()
            .unwrap()
            .success()
    );
    false
}
/// The restored client performs exactly three caller-initiated checks and one submission.
#[tokio::test]
async fn restores_tts_receipt() {
    if !isolated("restores_tts_receipt") {
        return;
    }
    let (base, calls) = serve(vec![
        acknowledgement(),
        (
            200,
            "application/json\r\nRetry-After: 4",
            json!({"status":"IN_QUEUE"}).to_string(),
        ),
        reply(json!({"status":"IN_PROGRESS"})),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/file"}})),
        (200, "audio/wav", "wave".into()),
    ]);
    let first = client(&base).await;
    let Submission::Queued(job) = first
        .submit(&TtsRequest::new("Hello".into()))
        .await
        .unwrap()
    else {
        panic!("expected receipt")
    };
    let saved = serde_json::to_vec(&job).unwrap();
    drop(first);
    let job: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let restored = client(&base).await;
    assert!(
        matches!(restored.poll(&job).await.unwrap(),JobStatus::Queued{retry_after:Some(hint),..} if hint=="4")
    );
    assert!(matches!(
        restored.poll(&job).await.unwrap(),
        JobStatus::Running { .. }
    ));
    let JobStatus::Succeeded(audio) = restored.poll(&job).await.unwrap() else {
        panic!("expected success")
    };
    assert_eq!(audio.data, b"wave");
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 6);
    assert_eq!(wires.iter().filter(|r| r.starts_with("POST ")).count(), 1);
    assert_eq!(
        wires
            .iter()
            .filter(|r| r.starts_with("GET /fal-ai/kokoro/requests/job/status "))
            .count(),
        3
    );
    assert!(!wires[5].to_lowercase().contains("authorization"));
}
/// Transient check and download failures preserve the job, and a confirmed failure retains wire diagnostics.
#[tokio::test]
async fn distinguishes_check_download_and_remote_failure() {
    if !isolated("distinguishes_check_download_and_remote_failure") {
        return;
    }
    let (base, calls) = serve(vec![
        acknowledgement(),
        (503, "application/json\r\nRetry-After: 5", "{}".into()),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/file"}})),
        (503, "text/plain", "busy".into()),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/file"}})),
        (200, "audio/wav", "wave".into()),
        acknowledgement(),
        reply(
            json!({"status":"COMPLETED","error":"fixture-only failed","error_type":"startup_timeout"}),
        ),
    ]);
    let tts = client(&base).await;
    let input = TtsRequest::new("one".into());
    let Submission::Queued(job) = tts.submit(&input).await.unwrap() else {
        panic!("expected receipt")
    };
    let error = tts.poll(&job).await.unwrap_err();
    assert_eq!(error.retry_after(), Some("5"));
    assert_eq!(tts.poll(&job).await.unwrap_err().http_status(), Some(503));
    assert!(matches!(
        tts.poll(&job).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    assert_eq!(
        calls.try_iter().filter(|r| r.starts_with("POST ")).count(),
        1
    );
    let Submission::Queued(other) = tts.submit(&input).await.unwrap() else {
        panic!("expected receipt")
    };
    let JobStatus::Failed(error) = tts.poll(&other).await.unwrap() else {
        panic!("expected confirmed failure")
    };
    assert_eq!(error.http_status(), Some(200));
    assert_eq!(error.provider_code(), Some("startup_timeout"));
    assert!(!format!("{error:?}").contains("fixture-only"));
}
/// A server that reads the paid POST then disconnects causes ambiguous acceptance and no replay.
#[tokio::test]
async fn lost_acknowledgement() {
    if !isolated("lost_acknowledgement") {
        return;
    }
    let (base, calls) = serve(vec![(0, "", "".into())]);
    let error = client(&base)
        .await
        .submit(&TtsRequest::new("one".into()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
    assert_eq!(
        calls.try_iter().filter(|r| r.starts_with("POST ")).count(),
        1
    );
}

/// Voice conversion shares the speech receipt contract and preserves the source recording.
#[tokio::test]
async fn converts_speech_and_reopens_job() {
    use rath::audio::{
        generation::AudioData,
        speech::{SpeechInput, SpeechOptions, SpeechRequest},
        voice::Voice,
    };
    if !isolated("converts_speech_and_reopens_job") {
        return;
    }
    let (base, calls) = serve(vec![
        reply(http::ack("fal-ai/elevenlabs")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/file"}})),
        (200, "audio/wav", "voice".into()),
    ]);
    let url = format!(
        "fal:///fal-ai/elevenlabs/voice-changer?base_url={base}&api_key_env=RATH_SPEECH_FIXTURE_KEY"
    );
    let client = SpeechOptions::default().create(&url).await.unwrap();
    let request = SpeechRequest::new(SpeechInput::SpeechToSpeech {
        audio: AudioData::Url {
            url: "https://media.example/source.wav".into(),
        },
    })
    .with_voice(Voice::id("fal/elevenlabs", "voice-id"));
    let request = serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    client.validate(&request).unwrap();
    let Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
        panic!("expected queue")
    };
    drop(client);
    let client = SpeechOptions::default().create(&url).await.unwrap();
    let restored = serde_json::from_value(serde_json::to_value(&receipt).unwrap()).unwrap();
    let JobStatus::Succeeded(result) = client.poll(&restored).await.unwrap() else {
        panic!("expected speech")
    };
    assert_eq!(result.data, b"voice");
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 4);
    let sent: serde_json::Value =
        serde_json::from_str(wires[0].split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        sent,
        json!({"audio_url":"https://media.example/source.wav","voice":"voice-id"})
    );
}
