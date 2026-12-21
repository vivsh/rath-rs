use serde_json::json;

use super::super::*;

/// Runs the selected synthesis mapping with the same native layers used by the backend.
fn tts_payload(
    model: &str,
    config: &Option<Value>,
    request: &TtsRequest,
) -> Result<Map<String, Value>, RathError> {
    let url = crate::catalog::fixture_url(&format!("fal:///{model}"))?;
    let mapper = tts_mapper(&url)?;
    crate::registry::translation::fields(
        mapper.as_ref(),
        model,
        request,
        config.as_ref(),
        request.provider_config(),
    )
}

/// Runs the transcription mapping with native defaults and a complete recording.
fn stt_payload(
    model: &str,
    config: &Option<Value>,
    request: &SttRequest,
) -> Result<Map<String, Value>, RathError> {
    let url = crate::catalog::fixture_url(&format!("fal:///{model}"))?;
    let mapper = stt_mapper(&url)?;
    crate::registry::translation::fields(
        mapper.as_ref(),
        model,
        request,
        config.as_ref(),
        request.provider_config.as_ref(),
    )
}

/// MiniMax leaves its voice settings absent when the caller relies on provider defaults.
#[test]
fn minimax_speech_uses_the_provider_default_voice() {
    let payload = tts_payload(MINIMAX_SPEECH, &None, &TtsRequest::new("Hello".into())).unwrap();
    assert_eq!(
        Value::Object(payload),
        json!({"prompt": "Hello", "output_format": "url"})
    );
}

/// Explicit identity takes precedence over conflicting native embedding fields and reference text.
#[test]
fn typed_voice_removes_competing_native_identity() {
    let payload=tts_payload(super::super::super::voice::SPEECH, &None, &TtsRequest {
        input:"Hello".into(), voice:Some(crate::audio::voice::Voice::id("fal/qwen3-tts-1.7b","Ryan")),
        provider_config:Some(json!({"speaker_voice_embedding_file_url":"bad", "reference_text":"bad", "voice":"bad"})),
        language:Some("en".into()), instructions:Some("Speak softly".into()),..Default::default()
    }).unwrap();
    assert_eq!(payload["voice"], "Ryan");
    assert_eq!(payload["language"], "English");
    assert_eq!(payload["prompt"], "Speak softly");
    assert!(!payload.contains_key("speaker_voice_embedding_file_url"));
    assert!(!payload.contains_key("reference_text"));
}

/// Eleven v3 preserves inline delivery cues and typed text/voice precedence without extra defaults.
#[test]
fn eleven_v3_preserves_audio_tags_and_settings() {
    let input = "[whispers] Stay close. [laughs] I was only teasing.";
    let request = TtsRequest {
        input: input.into(),
        voice: Some(crate::audio::voice::Voice::id("fal/elevenlabs", "Rachel")),
        provider_config: Some(json!({"stability":0.5,"text":"ignored","voice":"ignored"})),
        ..Default::default()
    };
    let payload = tts_payload(ELEVENLABS_V3, &Some(json!({"stability":1.0})), &request).unwrap();
    assert_eq!(payload["text"], input);
    assert_eq!(payload["voice"], "Rachel");
    assert_eq!(payload["stability"], 0.5);
    assert!(!payload.contains_key("prompt"));
    assert!(!payload.contains_key("model"));
    let plain = tts_payload(
        ELEVENLABS_V3,
        &None,
        &TtsRequest {
            input: input.into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plain, json!({"text":input}).as_object().unwrap().clone());
}

/// Keeps typed values authoritative while request configuration overrides client defaults.
#[test]
fn tts_configuration_precedence() {
    let config = Some(json!({"speed":0.9,"stability":0.2,"text":"old", "voice":"old"}));
    let request = TtsRequest {
        input: "Hello".into(),
        voice: Some(crate::audio::voice::Voice::id("fal/elevenlabs", "Aria")),
        provider_config: Some(json!({"speed":1.1,"text":"override","voice":"override"})),
        ..Default::default()
    };
    let payload = tts_payload(ELEVENLABS, &config, &request).unwrap();
    assert_eq!(payload["text"], "Hello");
    assert_eq!(payload["voice"], "Aria");
    assert_eq!(payload["speed"], 1.1);
    assert_eq!(payload["stability"], 0.2);
    assert!(!payload.contains_key("model"));
    let payload = tts_payload(
        KOKORO,
        &None,
        &TtsRequest {
            input: "Hi".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(payload["prompt"], "Hi");
    assert!(!payload.contains_key("voice"));
}

/// Refuses unsupported models, empty input, explicit format and malformed configuration locally.
#[test]
fn rejects_invalid_tts_requests() {
    let valid = TtsRequest {
        input: "Hi".into(),
        ..Default::default()
    };
    assert!(tts_payload("unknown", &None, &valid).is_err());
    for request in [
        TtsRequest::default(),
        TtsRequest {
            format: Some("mp3".into()),
            ..valid.clone()
        },
        TtsRequest {
            provider_config: Some(json!([])),
            ..valid.clone()
        },
    ] {
        assert!(tts_payload(KOKORO, &None, &request).is_err());
    }
    assert!(tts_payload(KOKORO, &Some(json!(null)), &valid).is_err());
}

/// Encodes binary bytes faithfully and keeps language settings in the selected native schema.
#[test]
fn stt_data_uri_and_precedence() {
    let request = SttRequest::new("audio/wav".into(), vec![0, 255, 1, 128])
        .with_provider_config(json!({"audio_url":"untrusted", "language":null}));
    for model in [WIZPER, SCRIBE] {
        let payload = stt_payload(model, &Some(json!({"language":"en"})), &request).unwrap();
        assert_eq!(payload["audio_url"], "data:audio/wav;base64,AP8BgA==");
        assert!(payload["language"].is_null());
    }
}

/// Rejects invalid MIME syntax, empty audio, unsupported models and non-object settings.
#[test]
fn rejects_invalid_stt_requests() {
    let mut request = SttRequest::new("audio/wav".into(), vec![1]);
    assert!(stt_payload("unknown", &None, &request).is_err());
    assert!(stt_payload(WIZPER, &Some(json!(1)), &request).is_err());
    for mime in [
        "text/plain",
        "audio/",
        "audio/wav\r\nsecret",
        "audio/wav;secret=foo",
    ] {
        request = SttRequest::new(mime.into(), vec![1]);
        assert!(stt_payload(WIZPER, &None, &request).is_err());
    }
    request = SttRequest::new("audio/wav".into(), vec![]);
    assert!(stt_payload(WIZPER, &None, &request).is_err());
}

/// Accepts audio headers and generic downloads with metadata, while rejecting HTML responses.
#[test]
fn resolves_download_mime_without_hiding_errors() {
    assert_eq!(
        download_mime(Some("audio/WAV; charset=binary"), None).unwrap(),
        "audio/wav"
    );
    assert_eq!(
        download_mime(Some("application/octet-stream"), Some("audio/mpeg")).unwrap(),
        "audio/mpeg"
    );
    assert_eq!(download_mime(None, Some("audio/wav")).unwrap(), "audio/wav");
    assert!(download_mime(Some("text/html"), Some("audio/wav")).is_err());
    assert!(download_mime(None, None).is_err());
}

/// Keeps the ordered prompt and maps a scoped reference to the Seed Audio array.
#[test]
fn seed_audio_speech_uses_the_typed_voice_reference() {
    use crate::audio::voice::{Voice, VoiceData, VoiceSample};

    let mut request =
        TtsRequest::new("Narrator (sad): \"Wait.\"\nNarrator (angry): \"Answer me!\"".into());
    request.language = Some("en".into());
    request.provider_config = Some(json!({
        "audio_urls": ["https://example.com/unused.mp3"],
        "image_url": "https://example.com/unused.jpg"
    }));
    request.voice = Some(Voice::new(
        "fal/bytedance/seed-audio-1.5".into(),
        VoiceData::ReferenceAudio {
            samples: vec![
                VoiceSample::new(crate::audio::generation::AudioData::Bytes {
                    mime_type: "audio/mpeg".into(),
                    data: vec![1, 2, 3],
                })
                .with_transcript("Reference words."),
            ],
        },
    ));
    let payload = tts_payload(SEED_AUDIO, &None, &request).unwrap();
    assert_eq!(
        payload["audio_urls"],
        json!(["data:audio/mpeg;base64,AQID"])
    );
    assert_eq!(
        payload["prompt"],
        json!(format!(
            "[Perform the dialogue in English.]\n{}",
            request.text_input().unwrap()
        ))
    );
    assert!(!payload.contains_key("image_url"));
    assert!(!payload.contains_key("text"));

    request.language = Some("es-MX".into());
    let payload = tts_payload(SEED_AUDIO, &None, &request).unwrap();
    assert!(
        payload["prompt"]
            .as_str()
            .unwrap()
            .starts_with("[Perform the dialogue in Mexican Spanish.]")
    );
    request.language = Some("sv".into());
    assert!(tts_payload(SEED_AUDIO, &None, &request).is_err());
    request.language = Some("en".into());
    request.voice = Some(Voice::id("fal/bytedance/seed-audio-1.5", "wrong-kind"));
    assert!(tts_payload(SEED_AUDIO, &None, &request).is_err());
}
