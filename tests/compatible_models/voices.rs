use super::{ack, body, endpoint, fixture, reply, serve};
use base64::{Engine, engine::general_purpose::STANDARD};
use rath::{
    ErrorKind, JobStatus, Submission,
    audio::{
        voice::{VoiceData, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest, VoiceCloneSettings},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest},
    },
};
use serde_json::json;

const QWEN: &str = "fal:///fal-ai/qwen-3-tts/clone-voice/1.7b";
const MINIMAX: &str = "fal:///fal-ai/minimax/voice-clone";
const IVC: &str = "elevenlabs:///ivc";
const DESIGN_V2: &str = "elevenlabs:///eleven_multilingual_ttv_v2";
const DESIGN_V3: &str = "elevenlabs:///eleven_ttv_v3";

fn design_request() -> VoiceDesignRequest {
    VoiceDesignRequest::new(
        "A warm narrator with a measured pace.".into(),
        "The last train had already left the station when Mira noticed the light still burning in the upstairs window.".into(),
    )
}

/// This 11-second PCM recording repeats the existing spoken Hindi fixture eighteen times.
fn sample() -> VoiceSample {
    VoiceSample::new(rath::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: include_bytes!("fixtures/clone-reference.wav").to_vec(),
    })
    .with_transcript(["नमस्ते"; 18].join(" "))
}

/// A restored design request switches between ElevenLabs models and retains native defaults and overrides.
#[tokio::test]
async fn design_switches_by_model_url() {
    if !fixture("voices::design_switches_by_model_url") {
        return;
    }
    let plan = design_request().with_provider_config(json!({"seed":42}));
    let saved = serde_json::to_value(plan).unwrap();
    let request: VoiceDesignRequest = serde_json::from_value(saved).unwrap();
    let preview = reply(json!({"text":request.text,"previews":[{
        "generated_voice_id":"preview1","media_type":"audio/mpeg","audio_base_64":"YQ=="
    }]}));
    let (base, calls) = serve(vec![preview.clone(), preview]);
    for route in [DESIGN_V2, DESIGN_V3] {
        let client = VoiceDesignOptions::default()
            .with_provider_config(json!({"seed":10,"loudness":0.5}))
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        client.validate(&request).unwrap();
        assert!(calls.try_recv().is_err());
        let Submission::Complete(response) = client.submit(&request).await.unwrap() else {
            panic!("expected direct previews")
        };
        assert_eq!(
            response.previews[0].sample.transcript.as_deref(),
            Some(request.text.as_str())
        );
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with("POST /text-to-voice/design "));
        assert_eq!(
            body(&wire),
            json!({"model_id":route.strip_prefix("elevenlabs:///").unwrap(),
            "text":request.text,"voice_description":request.description,"seed":42,"loudness":0.5,
            "auto_generate_text":false,"stream_previews":false})
        );
    }
}

/// One legacy WAV request switches models, resumes queued receipts and returns each model's scoped identity.
#[tokio::test]
async fn clone_switches_by_model_url() {
    if !fixture("voices::clone_switches_by_model_url") {
        return;
    }
    let reference = sample();
    let legacy = json!({"samples":[reference],"name":null,"provider_config":null});
    let request: VoiceCloneRequest = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), legacy);
    let done = reply(json!({"status":"COMPLETED"}));
    let (base, calls) = serve(vec![
        reply(ack("fal-ai/qwen-3-tts")),
        done.clone(),
        reply(json!({"speaker_embedding":{"url":"BASE/embedding"}})),
        (200, "application/octet-stream", "embedding".into()),
        reply(ack("fal-ai/minimax")),
        done,
        reply(json!({"custom_voice_id":"voice123"})),
    ]);
    let audio = format!(
        "data:audio/wav;base64,{}",
        STANDARD.encode(reference.audio().inline_bytes().unwrap().1)
    );
    for route in [QWEN, MINIMAX] {
        let url = endpoint(route, &base);
        let client = VoiceCloneOptions::default().create(&url).await.unwrap();
        client.validate(&request).unwrap();
        assert!(calls.try_recv().is_err());
        let Submission::Queued(receipt) = client.submit(&request).await.unwrap() else {
            panic!("expected queue")
        };
        let wire = calls.try_recv().unwrap();
        assert!(wire.starts_with(&format!(
            "POST /{} ",
            route.strip_prefix("fal:///").unwrap()
        )));
        let expected = if route == QWEN {
            json!({"audio_url":audio,"reference_text":reference.transcript})
        } else {
            json!({"audio_url":audio,"text":"Hello, this is a preview of your cloned voice!"})
        };
        assert_eq!(body(&wire), expected);
        let saved = serde_json::to_vec(&receipt).unwrap();
        drop(client);
        let restored = VoiceCloneOptions::default().create(&url).await.unwrap();
        let JobStatus::Succeeded(voice) = restored
            .poll(&serde_json::from_slice(&saved).unwrap())
            .await
            .unwrap()
        else {
            panic!("expected ready identity")
        };
        if route == QWEN {
            assert_eq!(voice.scope, "fal/qwen3-tts-1.7b");
            assert!(
                matches!(voice.data, VoiceData::Embedding {data,reference_text,..} if data == b"embedding" && reference_text == reference.transcript)
            );
        } else {
            assert_eq!(voice.scope, "fal/minimax/speech-2.8-hd");
            assert_eq!(voice.data, VoiceData::Id("voice123".into()));
        }
        let followups: Vec<_> = calls.try_iter().collect();
        assert_eq!(followups.len(), if route == QWEN { 3 } else { 2 });
        assert!(followups.iter().all(|wire| wire.starts_with("GET ")));
    }
}

/// Omission preserves native options; explicit booleans survive storage and reach JSON or multipart exactly once.
#[tokio::test]
async fn noise_reduction_on_the_wire() {
    if !fixture("voices::noise_reduction_on_the_wire") {
        return;
    }
    for route in [MINIMAX, IVC] {
        let fal = route == MINIMAX;
        let key = if fal {
            "noise_reduction"
        } else {
            "remove_background_noise"
        };
        let extra = if fal {
            "need_volume_normalization"
        } else {
            "description"
        };
        let response = if fal {
            ack("fal-ai/minimax")
        } else {
            json!({"voice_id":"voice123","requires_verification":false})
        };
        let (base, calls) = serve(vec![reply(response); 3]);
        let client = VoiceCloneOptions::default()
            .with_provider_config(json!({(extra):if fal {json!(true)} else {json!("first")}}))
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        for choice in [None, Some(false), Some(true)] {
            let value = if fal { json!(false) } else { json!("changed") };
            let mut native = json!({(extra):value});
            let mut request = VoiceCloneRequest::new(vec![sample()]);
            if !fal {
                request = request.with_name("Mira".into());
            }
            if let Some(enabled) = choice {
                request = request
                    .with_settings(VoiceCloneSettings::default().with_noise_reduction(enabled));
            } else {
                native[key] = json!(true);
            }
            let request: VoiceCloneRequest = serde_json::from_value(
                serde_json::to_value(request.with_provider_config(native)).unwrap(),
            )
            .unwrap();
            assert_eq!(request.settings().noise_reduction(), choice);
            client.validate(&request).unwrap();
            client
                .with_provider_header("X-Test", "noise")
                .unwrap()
                .submit(&request)
                .await
                .unwrap();
            let wire = calls.try_recv().unwrap();
            let expected = choice.unwrap_or(true);
            if fal {
                let payload = body(&wire);
                assert_eq!(payload[key], expected);
                assert_eq!(payload[extra], value);
                assert!(payload.get("settings").is_none());
            } else {
                let marker = format!("name=\"{key}\"\r\n\r\n");
                assert_eq!(wire.matches(&marker).count(), 1);
                assert!(wire.contains(&format!("{marker}{expected}\r\n")));
                assert!(wire.contains("name=\"description\"\r\n\r\nchanged\r\n"));
            }
        }
    }
}

/// Both submission paths enforce model, callback and native-field validation before sending HTTP.
#[tokio::test]
async fn invalid_design_does_not_submit() {
    if !fixture("voices::invalid_design_does_not_submit") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    let qwen = "fal:///fal-ai/qwen-3-tts/voice-design/1.7b";
    for (route, request, kind) in [
        (
            DESIGN_V3,
            design_request().with_language("en".into()),
            ErrorKind::UnsupportedCapability,
        ),
        (
            DESIGN_V2,
            VoiceDesignRequest::new("short".into(), "short".into()),
            ErrorKind::Validation,
        ),
        (
            qwen,
            design_request().with_language("hi".into()),
            ErrorKind::Validation,
        ),
        (
            qwen,
            design_request().with_webhook_url("invalid".into()),
            ErrorKind::Validation,
        ),
    ] {
        let client = VoiceDesignOptions::default()
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        assert_eq!(client.validate(&request).unwrap_err().kind(), kind);
        assert_eq!(client.submit(&request).await.unwrap_err().kind(), kind);
        assert_eq!(
            client
                .with_provider_header("X-Test", "design")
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

/// Explicit noise-reduction choices require model support and a single source in the request.
#[tokio::test]
async fn invalid_clones_do_not_submit() {
    if !fixture("voices::invalid_clones_do_not_submit") {
        return;
    }
    let (base, calls) = serve(vec![reply(json!({}))]);
    for (route, defaults, native, choice, kind) in [
        (
            QWEN,
            json!({}),
            json!({}),
            Some(false),
            ErrorKind::UnsupportedCapability,
        ),
        (
            QWEN,
            json!({}),
            json!({}),
            Some(true),
            ErrorKind::UnsupportedCapability,
        ),
        (
            MINIMAX,
            json!({"noise_reduction":null}),
            json!({}),
            Some(false),
            ErrorKind::Validation,
        ),
        (
            MINIMAX,
            json!({}),
            json!({"noise_reduction":true}),
            Some(true),
            ErrorKind::Validation,
        ),
        (
            IVC,
            json!({"remove_background_noise":true}),
            json!({}),
            Some(true),
            ErrorKind::Validation,
        ),
        (
            IVC,
            json!({}),
            json!({"remove_background_noise":null}),
            Some(false),
            ErrorKind::Validation,
        ),
        (
            IVC,
            json!({}),
            json!({"files":[]}),
            None,
            ErrorKind::Validation,
        ),
    ] {
        let client = VoiceCloneOptions::default()
            .with_provider_config(defaults)
            .create(&endpoint(route, &base))
            .await
            .unwrap();
        let mut request = VoiceCloneRequest::new(vec![sample()]).with_provider_config(native);
        if let Some(enabled) = choice {
            request =
                request.with_settings(VoiceCloneSettings::default().with_noise_reduction(enabled));
        }
        if route == IVC {
            request = request.with_name("Mira".into());
        }
        assert_eq!(client.validate(&request).unwrap_err().kind(), kind);
        assert_eq!(client.submit(&request).await.unwrap_err().kind(), kind);
        assert_eq!(
            client
                .with_provider_header("X-Test", "clone")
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
