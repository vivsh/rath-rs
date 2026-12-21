use serde_json::json;

use super::http::{json as reply, serve};
use crate::audio::tts::{TtsOptions, TtsRequest};
use crate::core::ModelUrl;
fn clone_request(data: Vec<u8>, mime: &str, text: &str) -> VoiceCloneRequest {
    VoiceCloneRequest::new(vec![
        VoiceSample::new(crate::audio::generation::AudioData::Bytes {
            mime_type: mime.into(),
            data,
        })
        .with_transcript(text),
    ])
}
use crate::audio::{
    voice::{Voice, VoiceData, VoiceSample},
    voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
    voice_design::{VoiceDesignOptions, VoiceDesignRequest},
};

/// Qwen design and synthesis preserve native settings through the existing queued audio path.
#[tokio::test]
async fn qwen_design_and_speech_complete_paths() {
    for (endpoint, config) in [
        (
            "fal-ai/qwen-3-tts/voice-design/1.7b",
            json!({"prompt":"A warm voice", "max_new_tokens":2048}),
        ),
        (
            "fal-ai/qwen-3-tts/text-to-speech/1.7b",
            json!({"speaker_voice_embedding_file_url":"data:application/octet-stream;base64,AQID", "reference_text":"Hello"}),
        ),
    ] {
        let (base, requests) = serve(vec![
            reply(super::http::ack("fal-ai/qwen-3-tts")),
            reply(json!({"status":"COMPLETED"})),
            reply(json!({"audio":{"url":"BASE/audio"}})),
            (200, "audio/mpeg", "speech".into()),
        ]);
        let mut url = crate::catalog::fixture_url(&format!("fal:///{endpoint}")).unwrap();
        url.base_url = Some(base);
        url.api_key = Some("test-secret".into());
        let data = qwen_audio(&url, &config).await;
        assert_eq!(data, b"speech");
        let wires: Vec<_> = requests.try_iter().collect();
        let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
        let mut expected = config;
        expected["text"] = json!("Hello");
        if endpoint.contains("text-to-speech") {
            expected["max_new_tokens"] = json!(4096);
        }
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            expected
        );
        assert!(!wires[3].to_lowercase().contains("authorization"));
    }
}

/// Calls the independent design or speech factory and checks reference audio metadata.
async fn qwen_audio(url: &ModelUrl, config: &serde_json::Value) -> Vec<u8> {
    let endpoint = &url.model;
    if endpoint.contains("voice-design") {
        let client =
            crate::providers::create_voice_design_client(url, VoiceDesignOptions::default())
                .unwrap();
        let crate::Submission::Queued(job) = client
            .submit(&VoiceDesignRequest {
                text: "Hello".into(),
                description: "A warm voice".into(),
                provider_config: Some(config.clone()),
                ..Default::default()
            })
            .await
            .unwrap()
        else {
            panic!("expected design job")
        };
        let saved = serde_json::to_vec(&job).unwrap();
        assert!(!format!("{job:?}").contains("Hello"));
        drop(client);
        let client =
            crate::providers::create_voice_design_client(url, VoiceDesignOptions::default())
                .unwrap();
        let crate::JobStatus::Succeeded(result) = client
            .poll(&serde_json::from_slice(&saved).unwrap())
            .await
            .unwrap()
        else {
            panic!("expected preview")
        };
        assert_eq!(
            result.previews[0].sample.transcript.as_deref(),
            Some("Hello")
        );
        assert!(result.previews[0].registration_token.is_none());
        result.previews[0]
            .sample
            .audio()
            .inline_bytes()
            .unwrap()
            .1
            .into_owned()
    } else {
        let client = crate::providers::create_tts_client(url, TtsOptions::default()).unwrap();
        client
            .finish_speech(&TtsRequest {
                input: "Hello".into(),
                voice: Some(Voice {
                    scope: "fal/qwen3-tts-1.7b".into(),
                    data: VoiceData::Embedding {
                        format: "qwen3-tts-1.7b/safetensors".into(),
                        data: vec![1, 2, 3],
                        reference_text: Some("Hello".into()),
                    },
                }),
                ..Default::default()
            })
            .await
            .unwrap()
            .data
    }
}

/// Voice cloning downloads the embedding without credentials and sends exact audio/transcript inputs.
#[tokio::test]
async fn qwen_clone_complete_path() {
    let (base, requests) = serve(vec![
        reply(super::http::ack("fal-ai/qwen-3-tts")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"speaker_embedding":{"url":"BASE/embedding"}})),
        (200, "application/octet-stream", "embedding".into()),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/qwen-3-tts/clone-voice/1.7b").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let crate::Submission::Queued(job) = client
        .submit(&clone_request(vec![1, 2, 3], "audio/mpeg", "Hello"))
        .await
        .unwrap()
    else {
        panic!("expected clone job")
    };
    let saved = serde_json::to_vec(&job).unwrap();
    drop(client);
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let crate::JobStatus::Succeeded(voice) = client
        .poll(&serde_json::from_slice(&saved).unwrap())
        .await
        .unwrap()
    else {
        panic!("expected identity")
    };
    assert_eq!(voice.scope, "fal/qwen3-tts-1.7b");
    assert!(
        matches!(voice.data, VoiceData::Embedding {data, reference_text, ..} if data == b"embedding" && reference_text.as_deref() == Some("Hello"))
    );
    let wires: Vec<_> = requests.try_iter().collect();
    assert_eq!(wires.len(), 4);
    let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        json!({
            "audio_url":"data:audio/mpeg;base64,AQID", "reference_text":"Hello"
        })
    );
    assert!(!wires[3].to_lowercase().contains("authorization"));
}

/// Kling registers one recording and restores its scoped ID from a fresh queue client.
#[tokio::test]
async fn kling_voice_registration_replays_its_scoped_identity() {
    let (base, requests) = serve(vec![
        reply(super::http::ack("fal-ai/kling-video")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"voice_id":"registered-voice"})),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/kling-video/create-voice").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let mut request = clone_request(vec![1, 2, 3], "audio/wav", "Hello");
    request.samples[0].transcript = None;
    let crate::Submission::Queued(job) = client.submit(&request).await.unwrap() else {
        panic!("expected registration receipt")
    };
    let saved = serde_json::to_vec(&job).unwrap();
    drop(client);
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let crate::JobStatus::Succeeded(voice) = client
        .poll(&serde_json::from_slice(&saved).unwrap())
        .await
        .unwrap()
    else {
        panic!("expected registered voice")
    };
    assert_eq!(voice, Voice::id("fal/kling-video", "registered-voice"));
    let wires: Vec<_> = requests.try_iter().collect();
    assert_eq!(wires.len(), 3);
    let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        json!({"voice_url":"data:audio/wav;base64,AQID"})
    );
}

/// Cloning rejects invalid inputs and speech endpoints before any HTTP request is made.
#[tokio::test]
async fn qwen_clone_validates_inputs_and_capability() {
    for endpoint in [
        "fal-ai/qwen-3-tts/clone-voice/1.7b",
        "fal-ai/kokoro/american-english",
    ] {
        let mut url = crate::catalog::fixture_url(&format!("fal:///{endpoint}")).unwrap();
        url.base_url = Some("http://127.0.0.1:1".into());
        url.api_key = Some("test-secret".into());
        let result =
            crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default());
        if endpoint.contains("kokoro") {
            assert!(result.is_err());
            continue;
        }
        let client = result.unwrap();
        for (data, mime, text) in [
            (vec![], "audio/mpeg", "Hello"),
            (vec![1], "text/plain", "Hello"),
            (vec![1], "audio/mpeg", " "),
        ] {
            let error = client
                .finish_clone(&clone_request(data, mime, text))
                .await
                .unwrap_err();
            assert!(matches!(
                error.kind(),
                crate::core::ErrorKind::Validation | crate::core::ErrorKind::UnsupportedCapability
            ));
        }
    }
}

/// A provider result missing the embedding URL retains its typed response evidence.
#[tokio::test]
async fn qwen_clone_rejects_missing_embedding() {
    let (base, _requests) = serve(vec![
        reply(super::http::ack("fal-ai/qwen-3-tts")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"speaker_embedding":{}})),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/qwen-3-tts/clone-voice/1.7b").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let error = client
        .finish_clone(&clone_request(vec![1], "audio/mpeg", "Hello"))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), crate::core::ErrorKind::InvalidResponse);
    assert!(error.response_body().is_some());
}

/// Eleven v3 uses the public factory and existing queue/download path without altering audio tags.
#[tokio::test]
async fn eleven_v3_complete_path() {
    let (base, requests) = serve(vec![
        reply(super::http::ack("fal-ai/elevenlabs")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/audio"}})),
        (200, "audio/mpeg", "test-audio".into()),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/elevenlabs/tts/eleven-v3").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client = crate::providers::create_tts_client(&url, TtsOptions::default()).unwrap();
    let result = client
        .finish_speech(&TtsRequest {
            input: "[whispers] Hello 世界".into(),
            voice: Some(Voice::id("fal/elevenlabs", "Rachel")),
            provider_config: Some(json!({"stability":0.5})),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(result.mime_type, "audio/mpeg");
    assert_eq!(result.data, b"test-audio");
    assert!(result.raw_metadata.unwrap().get("audio").is_some());
    let wires: Vec<_> = requests.try_iter().collect();
    assert_eq!(wires.len(), 4);
    assert!(wires[0].starts_with("POST /fal-ai/elevenlabs/tts/eleven-v3 "));
    let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        json!({
            "text":"[whispers] Hello 世界", "voice":"Rachel", "stability":0.5
        })
    );
    for request in &wires[..3] {
        assert!(request.contains("Key test-secret"));
    }
    assert!(!wires[3].to_lowercase().contains("authorization"));
}

/// Exercises construction, queue completion, payload mapping and unauthenticated audio download.
#[tokio::test]
async fn kokoro_complete_path() {
    let (base, requests) = serve(vec![
        reply(super::http::ack("fal-ai/kokoro")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"audio":{"url":"BASE/audio"}})),
        (200, "audio/wav", "RIFF-test-audio".into()),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/kokoro/american-english").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client = crate::providers::create_tts_client(&url, TtsOptions::default()).unwrap();
    let result = client
        .finish_speech(&TtsRequest {
            input: "Hello 世界".into(),
            voice: Some(Voice::id("fal/kokoro/american-english", "af_heart")),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(result.mime_type, "audio/wav");
    assert_eq!(result.data, b"RIFF-test-audio");
    assert!(result.raw_metadata.unwrap().get("audio").is_some());
    let wires: Vec<_> = requests.try_iter().collect();
    assert_eq!(wires.len(), 4);
    assert!(wires[0].starts_with("POST /fal-ai/kokoro/american-english "));
    assert!(wires[0].contains("\"prompt\":\"Hello 世界\""));
    for request in &wires[..3] {
        assert!(request.contains("Key test-secret"));
    }
    assert!(!wires[3].to_lowercase().contains("authorization"));
}

use crate::media_jobs::SpeechFixture as _;

use crate::media_jobs::CloneFixture as _;

/// Sends each typed voice and native cue through Fal's queue and downloads its exact audio result.
#[tokio::test]
async fn extended_speech_endpoints_use_their_own_wire_contracts() {
    for (model, app, scope, expected, result) in [
        (
            "fal-ai/minimax/speech-2.8-turbo",
            "fal-ai/minimax",
            "fal/minimax/speech-2.8-hd",
            json!({"prompt":"Hello", "voice_setting":{"voice_id":"Kore","emotion":"happy"},"output_format":"url"}),
            json!({"audio":{"url":"BASE/audio"}}),
        ),
        (
            "fal-ai/chatterbox/text-to-speech",
            "fal-ai/chatterbox",
            "fal/resemble-ai/chatterbox",
            json!({"text":"Hello","audio_url":"data:audio/wav;base64,AQID"}),
            json!({"audio":{"url":"BASE/audio"}}),
        ),
        (
            "fal-ai/chatterbox/text-to-speech/turbo",
            "fal-ai/chatterbox",
            "fal/resemble-ai/chatterbox",
            json!({"text":"Hello","audio_url":"data:audio/wav;base64,AQID"}),
            json!({"audio":"BASE/audio"}),
        ),
        (
            "fal-ai/f5-tts",
            "fal-ai/f5-tts",
            "fal/f5-tts",
            json!({"gen_text":"Hello","ref_audio_url":"data:audio/wav;base64,AQID","ref_text":"Exact words"}),
            json!({"audio_url":{"url":"BASE/audio"}}),
        ),
        (
            "google/gemini-3.8-flash-tts",
            "google/gemini-3.8-flash-tts",
            "fal/google/gemini-3.8-tts",
            json!({"prompt":"Hello","voice":"Kore","style_instructions":"Speak happily."}),
            json!({"audio":{"url":"BASE/audio"}}),
        ),
        (
            "google/gemini-3.8-flash-lite-tts",
            "google/gemini-3.8-flash-lite-tts",
            "fal/google/gemini-3.8-tts",
            json!({"prompt":"Hello","voice":"Kore","style_instructions":"Speak happily."}),
            json!({"audio":{"url":"BASE/audio"}}),
        ),
    ] {
        let (base, requests) = serve(vec![
            reply(super::http::ack(app)),
            reply(json!({"status":"COMPLETED"})),
            reply(result),
            (200, "audio/wav", "speech".into()),
        ]);
        let mut url = crate::catalog::fixture_url(&format!("fal:///{model}")).unwrap();
        url.base_url = Some(base);
        url.api_key = Some("test-secret".into());
        let voice =
            if expected.get("audio_url").is_some() || expected.get("ref_audio_url").is_some() {
                Voice {
                    scope: scope.into(),
                    data: VoiceData::ReferenceAudio {
                        samples: clone_request(vec![1, 2, 3], "audio/wav", "Exact words").samples,
                    },
                }
            } else {
                Voice::id(scope, "Kore")
            };
        let mut request = TtsRequest::new("Hello".into()).with_voice(voice);
        if expected.get("voice_setting").is_some() {
            request.provider_config =
                Some(json!({"voice_setting":{"voice_id":"old","emotion":"happy"}}));
        }
        if expected.get("style_instructions").is_some() {
            request.instructions = Some("Speak happily.".into());
        }
        let client = crate::providers::create_tts_client(&url, TtsOptions::default()).unwrap();
        let audio = client.finish_speech(&request).await.unwrap();
        assert_eq!(audio.data, b"speech");
        assert_eq!(audio.mime_type, "audio/wav");
        let wires: Vec<_> = requests.try_iter().collect();
        assert!(wires[0].starts_with(&format!("POST /{model} ")));
        let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            expected
        );
        assert!(!wires[3].to_lowercase().contains("authorization"));
    }
}

/// Persists a MiniMax clone receipt and recovers the reusable voice ID without downloading a preview.
#[tokio::test]
async fn minimax_clone_returns_an_id_from_a_saved_receipt() {
    let (base, requests) = serve(vec![
        reply(super::http::ack("fal-ai/minimax")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"custom_voice_id":"my-voice","audio":{"url":"BASE/preview"}})),
    ]);
    let mut url = crate::catalog::fixture_url("fal:///fal-ai/minimax/voice-clone").unwrap();
    url.base_url = Some(base);
    url.api_key = Some("test-secret".into());
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let crate::Submission::Queued(job) = client
        .submit(&clone_request(
            vec![1, 2, 3],
            "audio/wav",
            "Sample transcript",
        ))
        .await
        .unwrap()
    else {
        panic!("expected a queued clone")
    };
    assert!(matches!(&job.operation, crate::JobOperation::VoiceClone {
        transcript: Some(text), ..
    } if text == "Sample transcript"));
    let job = serde_json::from_slice(&serde_json::to_vec(&job).unwrap()).unwrap();
    let client =
        crate::providers::create_voice_clone_client(&url, VoiceCloneOptions::default()).unwrap();
    let crate::JobStatus::Succeeded(voice) = client.poll(&job).await.unwrap() else {
        panic!("expected the cloned voice ID")
    };
    assert_eq!(voice, Voice::id("fal/minimax/speech-2.8-hd", "my-voice"));
    let wires: Vec<_> = requests.try_iter().collect();
    let (_, body) = wires[0].split_once("\r\n\r\n").unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        json!({"audio_url":"data:audio/wav;base64,AQID", "text":"Hello, this is a preview of your cloned voice!"})
    );
    assert_eq!(wires.len(), 3);
}
