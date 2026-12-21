use serde_json::json;

use super::super::*;
use crate::providers::fal::tests::http::{json as reply, serve};

/// Constructs a model-bound audio backend for isolated local HTTP tests.
fn client<R: ?Sized>(base: String, model: &str, mapper: std::sync::Arc<R>) -> FalClient<R> {
    let mut url = crate::catalog::fixture_url(&format!("fal:///{model}")).unwrap();
    url.api_key = Some("secret-key".into());
    url.base_url = Some(base);
    let mut client = audio_client(&url, None).unwrap();
    client.translator = Some(mapper);
    client
}

/// Exercises pending states, model-bound endpoints and empty-transcript success for both STT models.
#[tokio::test]
async fn transcribes_both_models_and_keeps_metadata() {
    for model in [
        "fal-ai/wizper",
        "fal-ai/elevenlabs/speech-to-text/scribe-v2",
    ] {
        let (base, requests) = serve(vec![
            reply(super::super::super::tests::http::ack(
                super::super::super::video::queue_model(model),
            )),
            reply(json!({"status":"IN_QUEUE"})),
            reply(json!({"status":"IN_PROGRESS"})),
            reply(json!({"status":"COMPLETED"})),
            reply(json!({"text":"", "words":[{"speaker_id":"speaker_0"}]})),
        ]);
        let client = client::<dyn Translator<SttRequest>>(
            base,
            model,
            stt_mapper(&crate::catalog::fixture_url(&format!("fal:///{model}")).unwrap()).unwrap(),
        );
        let response = client
            .finish_transcription(
                &SttRequest::new("audio/wav".into(), vec![0, 255])
                    .with_provider_config(json!({"language_code":"hi"})),
            )
            .await
            .unwrap();
        assert_eq!(response.text, "");
        assert!(response.raw_metadata.unwrap().get("words").is_some());
        assert_eq!(client.model, model);
        let wires: Vec<_> = requests.try_iter().collect();
        assert_eq!(wires.len(), 5);
        assert!(wires[0].starts_with(&format!("POST /{model} ")));
        assert!(wires[0].contains("data:audio/wav;base64,AP8="));
        assert_eq!(wires.iter().filter(|r| r.starts_with("POST")).count(), 1);
    }
}

/// Confirms model selection binds the endpoint and its text mapping.
#[tokio::test]
async fn elevenlabs_override_downloads_audio() {
    let (base, requests) = serve(vec![
        reply(super::super::super::tests::http::ack("fal-ai/elevenlabs")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/audio", "content_type":"audio/mpeg"}})),
        (200, "application/octet-stream", "MP3".into()),
    ]);
    let client = client::<dyn Translator<TtsRequest>>(
        base,
        "fal-ai/elevenlabs/tts/turbo-v2.5",
        tts_mapper(
            &crate::catalog::fixture_url("fal:///fal-ai/elevenlabs/tts/turbo-v2.5").unwrap(),
        )
        .unwrap(),
    );
    let result = client
        .finish_speech(&TtsRequest {
            input: "Hello".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(result.mime_type, "audio/mpeg");
    assert_eq!(result.data, b"MP3");
    assert_eq!(client.model, "fal-ai/elevenlabs/tts/turbo-v2.5");
    let wires: Vec<_> = requests.try_iter().collect();
    assert!(wires[0].starts_with("POST /fal-ai/elevenlabs/tts/turbo-v2.5 "));
    assert!(wires[0].contains("\"text\":\"Hello\""));
    assert!(!wires[0].contains("\"prompt\""));
}

/// Rejects malformed results without including response content in ordinary errors.
#[tokio::test]
async fn missing_transcript_is_redacted_error() {
    let (base, _requests) = serve(vec![
        reply(super::super::super::tests::http::ack("fal-ai/wizper")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"private":"DISTINCTIVE_SECRET"})),
    ]);
    let error = client::<dyn Translator<SttRequest>>(
        base,
        "fal-ai/wizper",
        stt_mapper(&crate::catalog::fixture_url("fal:///fal-ai/wizper").unwrap()).unwrap(),
    )
    .finish_transcription(&SttRequest::new("audio/wav".into(), vec![1]))
    .await
    .unwrap_err();
    assert!(error.to_string().contains("transcript decoding"));
    assert!(!format!("{error:?} {error}").contains("DISTINCTIVE_SECRET"));
}

/// Rejects off-origin or credential-bearing queue URLs before making any authenticated follow-up.
#[tokio::test]
async fn queue_urls_cannot_redirect_credentials() {
    for url in [
        "http://127.0.0.1:1/SECRET",
        "https://user:SECRET@example.com/status",
        "file:///SECRET",
    ] {
        let (base, requests) = serve(vec![reply(json!({
            "status_url":url, "response_url":"BASE/result"
        }))]);
        let error = client::<dyn Translator<SttRequest>>(
            base,
            "fal-ai/wizper",
            stt_mapper(&crate::catalog::fixture_url("fal:///fal-ai/wizper").unwrap()).unwrap(),
        )
        .finish_transcription(&SttRequest::new("audio/wav".into(), vec![1]))
        .await
        .unwrap_err();
        assert!(!format!("{error} {error:?}").contains("SECRET"));
        assert_eq!(requests.try_iter().count(), 1);
    }
}

/// Rejects redirects, authentication, validation, rate limits and malformed JSON without resubmission.
#[tokio::test]
async fn submission_failures_are_preserved_and_not_retried() {
    for status in [302, 401, 422, 429, 500, 200] {
        let (base, requests) = serve(vec![(
            status,
            "application/json",
            "DISTINCTIVE_SECRET".into(),
        )]);
        let error = client::<dyn Translator<SttRequest>>(
            base,
            "fal-ai/wizper",
            stt_mapper(&crate::catalog::fixture_url("fal:///fal-ai/wizper").unwrap()).unwrap(),
        )
        .finish_transcription(&SttRequest::new("audio/wav".into(), vec![1]))
        .await
        .unwrap_err();
        assert!(
            String::from_utf8_lossy(error.response_body().unwrap().bytes())
                .contains("DISTINCTIVE_SECRET")
        );
        assert!(!error.to_string().contains("secret-key"));
        assert_eq!(requests.try_iter().count(), 1);
    }
}

/// Failed or unknown queue status is never decoded as a successful audio response.
#[tokio::test]
async fn failed_queue_status_does_not_fetch_result() {
    for status in [
        json!({"status":"COMPLETED", "error":"DISTINCTIVE_SECRET"}),
        json!({"status":"ALIEN"}),
    ] {
        let has_error = status.get("error").is_some();
        let (base, requests) = serve(vec![
            reply(super::super::super::tests::http::ack("fal-ai/wizper")),
            reply(status),
        ]);
        let error = client::<dyn Translator<SttRequest>>(
            base,
            "fal-ai/wizper",
            stt_mapper(&crate::catalog::fixture_url("fal:///fal-ai/wizper").unwrap()).unwrap(),
        )
        .finish_transcription(&SttRequest::new("audio/wav".into(), vec![1]))
        .await
        .unwrap_err();
        assert_eq!(error.to_string().contains("DISTINCTIVE_SECRET"), has_error);
        assert_eq!(requests.try_iter().count(), 2);
    }
}

/// Completed queue results preserve structured provider errors and never start an audio download.
#[tokio::test]
async fn completed_result_preserves_original_error() {
    let detail = json!({"code":"invalid_voice", "message":"Synthetic voice is unavailable"});
    let (base, requests) = serve(vec![
        reply(super::super::super::tests::http::ack("fal-ai/elevenlabs")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"error":detail})),
    ]);
    let error = client::<dyn Translator<TtsRequest>>(
        base,
        "fal-ai/elevenlabs/tts/turbo-v2.5",
        tts_mapper(
            &crate::catalog::fixture_url("fal:///fal-ai/elevenlabs/tts/turbo-v2.5").unwrap(),
        )
        .unwrap(),
    )
    .finish_speech(&TtsRequest::new("hi".into()))
    .await
    .unwrap_err();
    let rendered = error.to_string();
    assert!(rendered.contains("Synthetic voice is unavailable"));
    assert_eq!(error.provider_code(), Some("invalid_voice"));
    assert!(!rendered.contains("secret-key"));
    assert_eq!(requests.try_iter().count(), 3);
}

/// Output download failures and HTML bodies cannot masquerade as successful generated audio.
#[tokio::test]
async fn rejects_failed_or_non_audio_downloads() {
    for (status, mime, body) in [
        (403, "audio/wav", "SECRET"),
        (200, "text/html", "SECRET"),
        (200, "audio/wav", ""),
    ] {
        let (base, requests) = serve(vec![(status, mime, body.into())]);
        let error = download(
            &client::<dyn crate::registry::Translator<TtsRequest>>(
                base.clone(),
                "fal-ai/kokoro/american-english",
                tts_mapper(
                    &crate::catalog::fixture_url("fal:///fal-ai/kokoro/american-english").unwrap(),
                )
                .unwrap(),
            ),
            &json!({
                "audio":{"url":format!("{base}/audio?token=SECRET"), "content_type":"audio/wav"}
            }),
        )
        .await
        .unwrap_err();
        assert!(!error.to_string().contains("SECRET"));
        if status == 403 {
            assert!(
                String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("SECRET")
            );
        }
        assert!(!error.to_string().contains("token=SECRET"));
        let wires: Vec<_> = requests.try_iter().collect();
        assert_eq!(wires.len(), 1);
        assert!(!wires[0].to_lowercase().contains("authorization"));
    }
}

/// Both factories validate capability and options before attempting network traffic.
#[test]
fn factory_validation() {
    let mut url =
        crate::catalog::fixture_url("fal:///fal-ai/elevenlabs/speech-to-text/scribe-v2").unwrap();
    url.api_key = Some("test".into());
    assert!(crate::providers::create_stt_client(&url, SttOptions::default()).is_ok());
    assert!(crate::providers::create_tts_client(&url, TtsOptions::default()).is_err());
    assert!(
        new_stt_client(
            &url,
            SttOptions {
                provider_config: Some(json!([])),
                ..Default::default()
            }
        )
        .is_err()
    );
    url = crate::catalog::fixture_url("fal:///fal-ai/elevenlabs/tts/turbo-v2.5").unwrap();
    url.api_key = Some("test".into());
    assert!(crate::providers::create_tts_client(&url, TtsOptions::default()).is_ok());
    assert!(crate::providers::create_stt_client(&url, SttOptions::default()).is_err());
    assert!(
        new_tts_client(
            &url,
            TtsOptions {
                provider_config: Some(json!(false)),
                ..Default::default()
            }
        )
        .is_err()
    );
}

use crate::media_jobs::SpeechFixture as _;

use crate::media_jobs::TranscriptionFixture as _;
