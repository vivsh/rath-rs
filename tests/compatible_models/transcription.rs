use super::{ack, body, endpoint, fixture, reply, serve, wire::serve_bytes};
use base64::{Engine, engine::general_purpose::STANDARD};
use rath::audio::stt::{SttOptions, SttRequest, SttSettings};
use rath::{ErrorKind, JobStatus, Submission};
use serde_json::json;

const WIZPER: &str = "fal:///fal-ai/wizper";
const SCRIBE: &str = "fal:///fal-ai/elevenlabs/speech-to-text/scribe-v2";
const WHISPER: &str = "openai:///whisper-1";
// Locally synthesized “नमस्ते”, 16 kHz mono PCM WAV. No provider credentials or network needed.
const WAV: &[u8] = include_bytes!("fixtures/namaste.wav");

/// The same restored Hindi recording reaches three models with the right language field and intact audio.
/// Both fal receipts resume on fresh clients and all three paths expose the same typed transcript.
#[tokio::test]
async fn hindi_wav_switches_by_url() {
    if !fixture("transcription::hindi_wav_switches_by_url") {
        return;
    }
    let request = SttRequest::new("audio/wav".into(), WAV.to_vec())
        .with_settings(SttSettings::default().with_language("hi"));
    let saved = serde_json::to_vec(&request).unwrap();
    let restored: SttRequest = serde_json::from_slice(&saved).unwrap();
    let transcript = "नमस्ते";
    let done = reply(json!({"status":"COMPLETED"}));
    let result = reply(json!({"text":transcript}));
    let (base, calls) = serve_bytes(vec![
        reply(ack("fal-ai/wizper")),
        done.clone(),
        result.clone(),
        reply(ack("fal-ai/elevenlabs")),
        done,
        result.clone(),
        result,
    ]);
    for route in [WIZPER, SCRIBE, WHISPER] {
        let url = endpoint(route, &base);
        let client = SttOptions::default().create(&url).await.unwrap();
        client.validate(&restored).unwrap();
        assert!(calls.try_recv().is_err());
        let submission = client.submit(&restored).await.unwrap();
        let wire = calls.try_recv().unwrap();
        let response = match submission {
            Submission::Queued(job) => {
                let model = route.strip_prefix("fal:///").unwrap();
                assert_eq!(job.provider_model, model);
                let wire = std::str::from_utf8(&wire).unwrap();
                assert!(wire.starts_with(&format!("POST /{model} ")));
                let (key, code) = if route == WIZPER {
                    ("language", "hi")
                } else {
                    ("language_code", "hin")
                };
                assert_eq!(
                    body(wire),
                    json!({(key):code,"audio_url":format!("data:audio/wav;base64,{}", STANDARD.encode(WAV))})
                );
                let saved_job = serde_json::to_vec(&job).unwrap();
                drop(client);
                let fresh = SttOptions::default().create(&url).await.unwrap();
                let JobStatus::Succeeded(response) = fresh
                    .poll(&serde_json::from_slice(&saved_job).unwrap())
                    .await
                    .unwrap()
                else {
                    panic!("expected transcript")
                };
                for _ in 0..2 {
                    assert!(calls.try_recv().unwrap().starts_with(b"GET "));
                }
                response
            }
            Submission::Complete(response) => {
                assert_eq!(route, WHISPER);
                assert!(wire.starts_with(b"POST /audio/transcriptions "));
                let text = String::from_utf8_lossy(&wire);
                assert!(text.contains("name=\"model\"\r\n\r\nwhisper-1\r\n"));
                assert!(text.contains("name=\"language\"\r\n\r\nhi\r\n"));
                assert!(!text.contains("name=\"settings\""));
                let start = wire.windows(4).position(|w| w == b"RIFF").unwrap();
                assert_eq!(&wire[start..start + WAV.len()], WAV);
                assert!(wire[start + WAV.len()..].starts_with(b"\r\n--"));
                response
            }
        };
        assert_eq!(response.text, transcript);
        assert_eq!(response.raw_metadata.unwrap()["text"], transcript);
    }
    assert_eq!(serde_json::to_vec(&restored).unwrap(), saved);
    assert!(calls.try_recv().is_err());
}

/// Native request overrides and unset language retain their pre-settings semantics, including explicit detection.
#[tokio::test]
async fn native_settings_and_legacy_requests() {
    if !fixture("transcription::native_settings_and_legacy_requests") {
        return;
    }
    let old = json!({"data":[1],"mime_type":"audio/wav","provider_config":{"language":null,"max_segment_len":9}});
    let old_request: SttRequest = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(serde_json::to_value(&old_request).unwrap(), old);
    assert_eq!(old_request.settings().language(), None);
    let (base, calls) = serve(vec![
        reply(ack("fal-ai/wizper")),
        reply(ack("fal-ai/wizper")),
        reply(ack("fal-ai/elevenlabs")),
        reply(json!({"text":"ok"})),
    ]);
    let wizper = SttOptions::default()
        .with_provider_config(json!({"language":"en","max_segment_len":15,"merge_chunks":false}))
        .create(&endpoint(WIZPER, &base))
        .await
        .unwrap();
    wizper.submit(&old_request).await.unwrap();
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"audio_url":"data:audio/wav;base64,AQ==","language":null,"max_segment_len":9,"merge_chunks":false})
    );
    let bare = SttRequest::new("audio/wav".into(), vec![1]);
    SttOptions::default()
        .create(&endpoint(WIZPER, &base))
        .await
        .unwrap()
        .submit(&bare)
        .await
        .unwrap();
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"audio_url":"data:audio/wav;base64,AQ=="})
    );
    let request = bare.with_settings(SttSettings::default().with_language("hi"));
    let scribe = SttOptions::default()
        .with_provider_config(json!({"tag_audio_events":false,"diarize":false}))
        .create(&endpoint(SCRIBE, &base))
        .await
        .unwrap();
    scribe
        .submit(
            &request
                .clone()
                .with_provider_config(json!({"diarize":true})),
        )
        .await
        .unwrap();
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"audio_url":"data:audio/wav;base64,AQ==","language_code":"hin","diarize":true,"tag_audio_events":false})
    );
    let whisper = SttOptions::default()
        .with_provider_config(json!({"temperature":0.5}))
        .create(&endpoint(WHISPER, &base))
        .await
        .unwrap();
    whisper
        .submit(&request.with_provider_config(json!({"temperature":0})))
        .await
        .unwrap();
    let wire = calls.try_recv().unwrap();
    assert!(wire.contains("name=\"temperature\"\r\n\r\n0\r\n"));
    assert!(wire.contains("name=\"language\"\r\n\r\nhi\r\n"));
}

/// Unsupported contracts, malformed codes and duplicate native fields all fail before a POST.
#[tokio::test]
async fn incompatible_settings_fail_before_submission() {
    if !fixture("transcription::incompatible_settings_fail_before_submission") {
        return;
    }
    let (base, calls) = serve(vec![reply(ack("unexpected/post"))]);
    for (route, code, defaults, overrides, kind) in [
        (
            WIZPER,
            "hi",
            json!({"language":"hi"}),
            json!({}),
            ErrorKind::Validation,
        ),
        (
            SCRIBE,
            "hi",
            json!({}),
            json!({"language_code":null}),
            ErrorKind::Validation,
        ),
        (
            WHISPER,
            "hi",
            json!({}),
            json!({"language":"hi"}),
            ErrorKind::Validation,
        ),
        (WIZPER, "", json!({}), json!({}), ErrorKind::Validation),
        (SCRIBE, "hi-IN", json!({}), json!({}), ErrorKind::Validation),
        (
            WHISPER,
            "zz",
            json!({}),
            json!({}),
            ErrorKind::UnsupportedCapability,
        ),
        (
            WIZPER,
            "zu",
            json!({}),
            json!({}),
            ErrorKind::UnsupportedCapability,
        ),
        (
            "openai:///example-stt",
            "hi",
            json!({}),
            json!({}),
            ErrorKind::UnsupportedCapability,
        ),
        (
            "gemini:///gemini-3.8-flash",
            "hi",
            json!({}),
            json!({}),
            ErrorKind::UnsupportedCapability,
        ),
    ] {
        let client = SttOptions::default()
            .with_provider_config(defaults)
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        let request = SttRequest::new("audio/wav".into(), vec![1])
            .with_settings(SttSettings::default().with_language(code))
            .with_provider_config(overrides);
        assert_eq!(client.validate(&request).unwrap_err().kind(), kind);
        assert_eq!(
            client
                .with_provider_header("X-Work", "stt")
                .unwrap()
                .submit(&request)
                .await
                .unwrap_err()
                .kind(),
            kind
        );
    }
    assert!(calls.try_recv().is_err());
}
