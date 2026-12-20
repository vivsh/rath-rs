use super::{ack, body, endpoint, fixture, reply, serve};
use rath::audio::generation::AudioData;
use rath::audio::sound::{SoundOptions, SoundRequest, SoundSettings};
use rath::{ErrorKind, JobStatus, Submission};
use serde_json::json;

const STABLE: &str = "fal:///fal-ai/stable-audio-3/small/sfx/text-to-audio";
const SEED: &str = "openrouter:///bytedance-seed/seed-audio-1-5";
const QUEUE: &str = "fal-ai/stable-audio-3";

/// Only the model URL changes between a queued fal effect and a direct OpenRouter audio response.
#[tokio::test]
async fn switch_between_direct_and_queued() {
    if !fixture("sound_delivery::switch_between_direct_and_queued") {
        return;
    }
    let (base, calls) = serve(vec![
        reply(ack(QUEUE)),
        reply(json!({"status":"COMPLETED"})),
        reply(
            json!({"audio":{"url":"https://media.example/train.mp3","content_type":"application/octet-stream"}}),
        ),
        (200, "audio/pcm;rate=24000", "abcd".into()),
    ]);
    let brief = "Distant train whistle";
    let request =
        SoundRequest::new(brief.into()).with_settings(SoundSettings::default().with_looped(false));
    let restored: SoundRequest =
        serde_json::from_value(serde_json::to_value(request).unwrap()).unwrap();
    for route in [STABLE, SEED] {
        let url = endpoint(route, &base);
        let client = SoundOptions::default().create(&url).await.unwrap();
        client.validate(&restored).unwrap();
        let submission = client
            .with_provider_header("X-Work", "sfx-1")
            .unwrap()
            .submit(&restored)
            .await
            .unwrap();
        let wire = calls.try_recv().unwrap();
        assert!(wire.to_ascii_lowercase().contains("x-work: sfx-1"));
        match submission {
            Submission::Queued(receipt) => {
                assert_eq!(route, STABLE);
                assert_eq!(
                    receipt.provider_model,
                    STABLE.strip_prefix("fal:///").unwrap()
                );
                assert!(wire.starts_with("POST /fal-ai/stable-audio-3/small/sfx/text-to-audio "));
                assert_eq!(body(&wire), json!({"prompt":brief}));
                let saved = serde_json::to_vec(&receipt).unwrap();
                drop(client);
                let fresh = SoundOptions::default().create(&url).await.unwrap();
                let JobStatus::Succeeded(result) = fresh
                    .poll(&serde_json::from_slice(&saved).unwrap())
                    .await
                    .unwrap()
                else {
                    panic!("expected completed effect")
                };
                assert!(
                    matches!(result.single_audio().unwrap(), AudioData::Url {url} if url == "https://media.example/train.mp3")
                );
                for _ in 0..2 {
                    let wire = calls.try_recv().unwrap();
                    assert!(wire.starts_with("GET "));
                    assert!(!wire.to_ascii_lowercase().contains("x-work:"));
                }
            }
            Submission::Complete(result) => {
                assert_eq!(route, SEED);
                assert!(wire.starts_with("POST /audio/speech "));
                assert_eq!(
                    body(&wire),
                    json!({"model":"bytedance-seed/seed-audio-1-5","input":"[Distant train whistle]"})
                );
                assert!(
                    matches!(result.single_audio().unwrap(), AudioData::Base64 {mime_type,data} if mime_type == "audio/pcm" && data == "YWJjZA==")
                );
            }
        }
    }
    assert!(calls.try_recv().is_err());
}

/// Model defaults and per-call native options survive mapping alongside an explicit portable duration.
#[tokio::test]
async fn preserves_native_audio_controls() {
    if !fixture("sound_delivery::preserves_native_audio_controls") {
        return;
    }
    let (base, calls) = serve(vec![
        reply(ack(QUEUE)),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"data:audio/flac;base64,YWJjZA=="}})),
        (200, "application/octet-stream", "abcd".into()),
    ]);
    let req = SoundRequest::new("Rain".into());
    let stable = SoundOptions::default()
        .with_provider_config(json!({"seed":1,"output_format":"flac"}))
        .create(&endpoint(STABLE, &base))
        .await
        .unwrap();
    let Submission::Queued(job) = stable
        .submit(
            &req.clone()
                .with_provider_config(json!({"seed":9,"sync_mode":true}))
                .with_settings(SoundSettings::default().with_duration_seconds(25.5))
                .with_webhook_url("https://app.example/done".into()),
        )
        .await
        .unwrap()
    else {
        panic!("expected queued sound")
    };
    let wire = calls.try_recv().unwrap();
    assert!(wire.contains("?fal_webhook="));
    assert_eq!(
        body(&wire),
        json!({"prompt":"Rain","duration":25.5,"seed":9,"output_format":"flac","sync_mode":true})
    );
    let JobStatus::Succeeded(result) = stable.poll(&job).await.unwrap() else {
        panic!("expected inline audio")
    };
    assert!(
        matches!(result.single_audio().unwrap(),AudioData::Base64{mime_type,data} if mime_type=="audio/flac" && data=="YWJjZA==")
    );
    for _ in 0..2 {
        assert!(calls.try_recv().unwrap().starts_with("GET "));
    }
    let seed = SoundOptions::default()
        .with_provider_config(json!({"response_format":"mp3","speed":1.0}))
        .create(&endpoint(SEED, &base))
        .await
        .unwrap();
    let Submission::Complete(result) = seed
        .submit(&req.with_provider_config(json!({"speed":1.2})))
        .await
        .unwrap()
    else {
        panic!("expected direct sound")
    };
    assert_eq!(
        body(&calls.try_recv().unwrap()),
        json!({"model":"bytedance-seed/seed-audio-1-5","input":"[Rain]","response_format":"mp3","speed":1.2})
    );
    assert!(
        matches!(result.single_audio().unwrap(),AudioData::Base64{mime_type,..} if mime_type=="audio/mpeg")
    );
}

/// Unsupported looping, target durations, direct callbacks and native conflicts fail before any paid POST.
#[tokio::test]
async fn rejects_unsupported_sound_controls_locally() {
    if !fixture("sound_delivery::rejects_unsupported_sound_controls_locally") {
        return;
    }
    let (base, calls) = serve(vec![reply(ack(QUEUE))]);
    let req = SoundRequest::new("Waves".into());
    let duration = |s| {
        req.clone()
            .with_settings(SoundSettings::default().with_duration_seconds(s))
    };
    let looped = req
        .clone()
        .with_settings(SoundSettings::default().with_looped(true));
    for (route, request, kind) in [
        (STABLE, looped.clone(), ErrorKind::UnsupportedCapability),
        (SEED, looped, ErrorKind::UnsupportedCapability),
        (SEED, duration(8.0), ErrorKind::UnsupportedCapability),
        (
            SEED,
            req.clone().with_duration_seconds(8.0),
            ErrorKind::UnsupportedCapability,
        ),
        (
            SEED,
            req.clone()
                .with_webhook_url("https://app.example/done".into()),
            ErrorKind::UnsupportedCapability,
        ),
        (
            SEED,
            req.clone()
                .with_provider_config(json!({"response_format":"flac"})),
            ErrorKind::UnsupportedCapability,
        ),
        (STABLE, duration(0.9), ErrorKind::UnsupportedCapability),
        (STABLE, duration(120.1), ErrorKind::UnsupportedCapability),
        (
            STABLE,
            duration(10.0).with_provider_config(json!({"duration":10})),
            ErrorKind::Validation,
        ),
    ] {
        let client = SoundOptions::default()
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        assert_eq!(client.validate(&request).unwrap_err().kind(), kind);
        assert_eq!(
            client
                .with_provider_header("X-Work", "effect")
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

/// A direct backend rejects polling and preserves diagnostics for an invalid successful audio response.
#[tokio::test]
async fn direct_sound_has_no_receipt_and_checks_audio() {
    if !fixture("sound_delivery::direct_sound_has_no_receipt_and_checks_audio") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({"message":"unexpected envelope"}))]);
    let seed = SoundOptions::default()
        .create(&endpoint(SEED, &base))
        .await
        .unwrap();
    let receipt = rath::JobReceipt::new(
        "job".into(),
        rath::Provider::OpenRouter,
        "bytedance-seed/seed-audio-1-5".into(),
        rath::JobOperation::Sound,
    );
    assert_eq!(
        seed.poll(&receipt).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(calls.try_recv().is_err());
    let error = seed
        .submit(&SoundRequest::new("Rain".into()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.http_status(), Some(200));
    assert!(error.response_body().unwrap().is_complete());
    assert_eq!(calls.try_iter().count(), 1);
}
