use super::super::factory::*;
use super::super::fal::tests::http::{ack, json, serve};
use crate::audio::{
    generation::AudioData,
    music::MusicRequest,
    sound::SoundRequest,
    stt::SttRequest,
    tts::TtsRequest,
    voice::{Voice, VoiceSample},
    voice_clone::VoiceCloneRequest,
    voice_design::VoiceDesignRequest,
};
use crate::video::{VideoInput, VideoRequest};
use crate::{ErrorKind, JobOperation, JobReceipt, JobStatus, ModelUrl, Submission};
use serde_json::{Value, json as value};

const CALLBACK: &str = "https://hooks.example/completion?work=a%2Fb&attempt=1";

fn model_url(model: &str, base: &str) -> ModelUrl {
    let mut url = crate::catalog::fixture_url(model).unwrap();
    url.api_key = Some("fixture-key".into());
    url.base_url = Some(base.into());
    url
}

/// Checks the actual queue target and returns the input JSON for model-specific assertions.
fn callback_payload(wire: &str, base: &str, path: &str) -> Value {
    let (headers, body) = wire.split_once("\r\n\r\n").unwrap();
    let target = headers
        .strip_prefix("POST ")
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap();
    let url = reqwest::Url::parse(base).unwrap().join(target).unwrap();
    assert_eq!(url.path(), path);
    assert!(
        url.query_pairs()
            .eq([("fal_webhook".into(), CALLBACK.into())])
    );
    assert!(!body.contains(CALLBACK));
    serde_json::from_str(body).unwrap()
}

/// Music v2 uses its own queue app and resumes a persisted receipt after one POST.
#[tokio::test]
async fn eleven_music_v2_callback_and_resume() {
    let (base, calls) = serve(vec![
        json(ack("elevenlabs/music")),
        json(value!({"status": "IN_QUEUE"})),
        json(value!({"status": "COMPLETED"})),
        json(
            value!({"audio": {"url": "https://media.example/song.mp3", "content_type": "audio/mpeg"}}),
        ),
    ]);
    let url = model_url("fal:///elevenlabs/music/v2", &base);
    let client = create_music_client(&url, Default::default()).unwrap();
    for config in [
        value!({"composition_plan": {"chunks": []}}),
        value!({"seed": 42}),
    ] {
        let error = client
            .submit(&MusicRequest::new("jazz trio".into()).with_provider_config(config))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
    }
    let request = MusicRequest::new("jazz trio".into())
        .with_duration_seconds(18.25)
        .with_instrumental(true)
        .with_webhook_url(CALLBACK.into());
    let crate::Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
        panic!("expected queued music")
    };
    drop(client);
    let receipt: JobReceipt =
        serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    assert_eq!(receipt.provider_model, "elevenlabs/music/v2");
    assert!(matches!(
        receipt.operation,
        JobOperation::Music { count: None }
    ));
    let fresh = create_music_client(&url, Default::default()).unwrap();
    assert!(matches!(
        fresh.poll(&receipt).await.unwrap(),
        JobStatus::Queued { .. }
    ));
    let JobStatus::Succeeded(result) = fresh.poll(&receipt).await.unwrap() else {
        panic!("expected completed music");
    };
    assert!(
        matches!(result.single_audio().unwrap(), AudioData::Url { url } if url == "https://media.example/song.mp3")
    );
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 4);
    let payload = callback_payload(&wires[0], &base, "/elevenlabs/music/v2");
    assert_eq!(
        payload,
        value!({
            "prompt": "jazz trio", "music_length_ms": 18250, "force_instrumental": true, "output_format": "mp3_44100_128"
        })
    );
    assert!(wires[1].starts_with("GET /elevenlabs/music/requests/job/status "));
    assert!(wires[2].starts_with("GET /elevenlabs/music/requests/job/status "));
    assert!(wires[3].starts_with("GET /elevenlabs/music/requests/job "));
}

/// MiniMax maps a scoped voice and returns audio bytes through the existing TTS queue.
#[tokio::test]
async fn minimax_speech_callback_and_resume() {
    let (media, downloads) = serve(vec![(200, "audio/mpeg", "mock mp3".into())]);
    let (base, calls) = serve(vec![
        json(ack("fal-ai/minimax")),
        json(value!({"status": "IN_PROGRESS"})),
        json(value!({"status": "COMPLETED"})),
        json(value!({"audio": {"url": format!("{media}/speech.mp3")}, "duration_ms": 1250})),
    ]);
    let url = model_url("fal:///fal-ai/minimax/speech-2.8-hd", &base);
    let client = create_tts_client(&url, Default::default()).unwrap();
    let voice = Voice::id("fal/minimax/speech-2.8-hd", "Wise_Woman");
    let request = TtsRequest::new("Hello <#0.5#> again".into());
    let wrong_scope = request
        .clone()
        .with_voice(Voice::id("fal/elevenlabs", "Wise_Woman"));
    assert_eq!(
        client.submit(&wrong_scope).await.unwrap_err().kind(),
        ErrorKind::Validation
    );
    let malformed_settings = request
        .clone()
        .with_voice(voice.clone())
        .with_provider_config(value!({"voice_setting": "Wise_Woman"}));
    assert_eq!(
        client.submit(&malformed_settings).await.unwrap_err().kind(),
        ErrorKind::Validation
    );

    let request = request
        .with_voice(voice)
        .with_provider_config(value!({
            "output_format": "hex", "voice_setting": {"voice_id": "Deep_Voice_Man", "speed": 1.15},
            "language_boost": "English"
        }))
        .with_webhook_url(CALLBACK.into());
    let Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
        panic!("expected queued speech");
    };
    drop(client);
    let receipt: JobReceipt =
        serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    assert_eq!(receipt.provider_model, "fal-ai/minimax/speech-2.8-hd");
    assert!(matches!(receipt.operation, JobOperation::Speech));
    let fresh = create_tts_client(&url, Default::default()).unwrap();
    assert!(matches!(
        fresh.poll(&receipt).await.unwrap(),
        JobStatus::Running { .. }
    ));
    let JobStatus::Succeeded(result) = fresh.poll(&receipt).await.unwrap() else {
        panic!("expected completed speech");
    };
    assert_eq!(result.mime_type, "audio/mpeg");
    assert_eq!(result.data, b"mock mp3");
    assert_eq!(result.raw_metadata.unwrap()["duration_ms"], 1250);

    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 4);
    let payload = callback_payload(&wires[0], &base, "/fal-ai/minimax/speech-2.8-hd");
    assert_eq!(
        payload,
        value!({
            "prompt": "Hello <#0.5#> again", "output_format": "url",
            "voice_setting": {"voice_id": "Wise_Woman", "speed": 1.15}, "language_boost": "English"
        })
    );
    assert!(wires[1].starts_with("GET /fal-ai/minimax/requests/job/status "));
    assert!(wires[2].starts_with("GET /fal-ai/minimax/requests/job/status "));
    assert!(wires[3].starts_with("GET /fal-ai/minimax/requests/job "));
    let download = downloads.try_recv().unwrap();
    assert!(download.starts_with("GET /speech.mp3 "));
    assert!(!download.to_ascii_lowercase().contains("authorization:"));
    assert!(downloads.try_recv().is_err());
}

fn clone_request() -> VoiceCloneRequest {
    VoiceCloneRequest::new(vec![
        VoiceSample::new(crate::audio::generation::AudioData::Bytes {
            mime_type: "audio/wav".into(),
            data: b"wave".to_vec(),
        })
        .with_transcript("hello"),
    ])
}

/// Each fal adapter submits the same model input with or without the optional queue parameter.
#[tokio::test]
async fn fal_submits_and_omits_callback_for_each_queue() {
    macro_rules! check {
        ($factory:ident $(.$wait:ident)?, $model:literal, $app:literal, $request:expr) => {{
            let (base, calls) = serve(vec![json(ack($app)); 2]);
            let client = $factory(
                &model_url(concat!("fal:///", $model), &base),
                Default::default(),
            )$(.$wait)?
            .unwrap();
            let request = $request;
            let mut legacy = serde_json::to_value(&request).unwrap();
            legacy.as_object_mut().unwrap().remove("webhook_url");
            client
                .submit(&request.with_webhook_url(CALLBACK.into()))
                .await
                .unwrap();
            client
                .submit(&serde_json::from_value(legacy).unwrap())
                .await
                .unwrap();
            let wires: Vec<_> = calls.try_iter().collect();
            assert_eq!(wires.len(), 2, "{}", $model);
            let mut bodies = Vec::new();
            for (wire, expected) in wires.iter().zip([Some(CALLBACK), None]) {
                let (headers, body) = wire.split_once("\r\n\r\n").unwrap();
                let target = headers
                    .strip_prefix("POST ")
                    .unwrap()
                    .split_whitespace()
                    .next()
                    .unwrap();
                let url = reqwest::Url::parse(&base).unwrap().join(target).unwrap();
                assert_eq!(url.path(), concat!("/", $model));
                assert!(
                    url.query_pairs()
                        .eq(expected.map(|url| ("fal_webhook".into(), url.into())))
                );
                let payload: serde_json::Value = serde_json::from_str(body).unwrap();
                assert!(!body.contains("hooks.example"));
                assert!(
                    payload.get("fal_webhook").is_none() && payload.get("webhook_url").is_none()
                );
                bodies.push(payload);
            }
            assert_eq!(bodies[0], bodies[1]);
        }};
    }
    check!(
        create_sound_client,
        "fal-ai/elevenlabs/sound-effects/v2",
        "fal-ai/elevenlabs",
        SoundRequest::new("rain".into())
    );
    check!(
        create_tts_client,
        "fal-ai/kokoro/american-english",
        "fal-ai/kokoro",
        TtsRequest::new("hello".into())
    );
    check!(
        create_stt_client,
        "fal-ai/wizper",
        "fal-ai/wizper",
        SttRequest::new("audio/wav".into(), b"wave".to_vec())
    );
    check!(
        create_voice_design_client,
        "fal-ai/qwen-3-tts/voice-design/1.7b",
        "fal-ai/qwen-3-tts",
        VoiceDesignRequest::new(
            "A warm and softly spoken adult voice".into(),
            "Hello. ".repeat(20)
        )
    );
    check!(
        create_voice_clone_client,
        "fal-ai/qwen-3-tts/clone-voice/1.7b",
        "fal-ai/qwen-3-tts",
        clone_request()
    );
    check!(
        create_video_client.await,
        "fal-ai/wan/v2.2-a14b/text-to-video",
        "fal-ai/wan",
        VideoRequest::new("hello".into(), VideoInput::TextToVideo)
    );
}

/// Direct providers and project-registered Veo callbacks reject per-request delivery before generation.
#[tokio::test]
async fn unsupported_backends_refuse_before_transport() {
    let (base, calls) = serve(vec![(400, "application/json", "{}".into())]);
    macro_rules! reject {
        ($factory:ident $(.$wait:ident)?, $model:expr, $request:expr) => {{
            let client = $factory(&model_url($model, &base), Default::default())$(.$wait)?.unwrap();
            let request = $request.with_webhook_url(CALLBACK.into());
            let plain = client.submit(&request).await.unwrap_err();
            let annotated = client
                .with_provider_header("X-Work", "one")
                .unwrap()
                .submit(&request)
                .await
                .unwrap_err();
            assert_eq!(plain.kind(), ErrorKind::UnsupportedCapability);
            assert_eq!(annotated.kind(), ErrorKind::UnsupportedCapability);
        }};
    }
    for model in [
        "openai:///tts-1",
        "gemini:///gemini-3.8-flash-tts",
        "elevenlabs:///eleven_v3",
    ] {
        reject!(create_tts_client, model, TtsRequest::new("hello".into()));
    }
    for model in ["openai:///whisper-1", "gemini:///gemini-3.8-flash"] {
        reject!(
            create_stt_client,
            model,
            SttRequest::new("audio/wav".into(), b"wave".to_vec())
        );
    }
    reject!(
        create_voice_design_client,
        "elevenlabs:///eleven_ttv_v3",
        VoiceDesignRequest::new(
            "A warm and softly spoken adult voice".into(),
            "Hello. ".repeat(20)
        )
    );
    reject!(
        create_voice_clone_client,
        "elevenlabs:///ivc",
        clone_request()
    );
    reject!(
        create_video_client.await,
        "gemini:///veo-3.1-fast-generate-preview",
        VideoRequest::new("hello".into(), VideoInput::TextToVideo)
    );
    assert_eq!(calls.try_iter().count(), 0);
}

/// Invalid destinations fail locally even through a second client wrapping a webhook-capable backend.
#[tokio::test]
async fn callback_url_is_validated_before_dispatch() {
    use crate::audio::music::MusicClient;
    let (base, calls) = serve(vec![json(ack("fal-ai/elevenlabs"))]);
    let url = model_url("fal:///fal-ai/elevenlabs/music", &base);
    let client = MusicClient::from_backend(create_music_client(&url, Default::default()).unwrap());
    for invalid in [
        "/relative",
        "https:missing-slashes",
        "http://hooks.example",
        "https://user:secret@hooks.example",
        "https://hooks.example/#fragment",
        " https://hooks.example",
    ] {
        let request = MusicRequest::new("rain".into()).with_webhook_url(invalid.into());
        let err = client.submit(&request).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Validation);
        assert!(!format!("{err:?}").contains("secret"));
    }
    assert_eq!(calls.try_iter().count(), 0);
    client
        .submit(&MusicRequest::new("rain".into()).with_webhook_url(CALLBACK.into()))
        .await
        .unwrap();
    assert_eq!(calls.try_iter().count(), 1);
}
