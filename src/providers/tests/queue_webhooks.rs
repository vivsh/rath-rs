use super::super::factory::*;
use super::super::fal::tests::http::{ack, json, serve};
use crate::audio::{
    sound::SoundRequest, stt::SttRequest, tts::TtsRequest, voice::VoiceSample,
    voice_clone::VoiceCloneRequest, voice_design::VoiceDesignRequest,
};
use crate::video::{VideoInput, VideoRequest};
use crate::{ErrorKind, ModelUrl};

const CALLBACK: &str = "https://hooks.example/completion?work=a%2Fb&attempt=1";

fn model_url(model: &str, base: &str) -> ModelUrl {
    let mut url = ModelUrl::parse(model).unwrap();
    url.api_key = Some("fixture-key".into());
    url.base_url = Some(base.into());
    url
}

fn clone_request() -> VoiceCloneRequest {
    VoiceCloneRequest::new(vec![VoiceSample {
        mime_type: "audio/wav".into(),
        data: b"wave".to_vec(),
        transcript: Some("hello".into()),
    }])
}

/// Each fal adapter submits the same model input with or without the optional queue parameter.
#[tokio::test]
async fn fal_submits_and_omits_callback_for_each_queue() {
    macro_rules! check {
        ($factory:ident, $model:literal, $app:literal, $request:expr) => {{
            let (base, calls) = serve(vec![json(ack($app)); 2]);
            let client = $factory(
                &model_url(concat!("fal:///", $model), &base),
                Default::default(),
            )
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
        create_video_client,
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
        ($factory:ident, $model:expr, $request:expr) => {{
            let client = $factory(&model_url($model, &base), Default::default()).unwrap();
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
        create_video_client,
        "gemini:///veo-3.1-fast-generate-preview",
        VideoRequest::new("hello".into(), VideoInput::TextToVideo)
    );
    assert_eq!(calls.try_iter().count(), 0);
}

/// Invalid destinations fail locally even through a second client wrapping a webhook-capable backend.
#[tokio::test]
async fn callback_url_is_validated_before_dispatch() {
    use crate::audio::music::{MusicClient, MusicRequest};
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
