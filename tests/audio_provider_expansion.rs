//! WaveSpeed queued audio and OpenRouter direct transcription through public clients.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;

use rath::audio::{
    generation::{AudioData, AudioFormat, AudioResponse},
    music::{MusicOptions, MusicRequest, MusicSettings},
    sound::{SoundOptions, SoundRequest, SoundSettings},
    speech::{SpeechInput, SpeechOptions, SpeechRequest, SpeechSettings},
    stt::{SttOptions, SttRequest, SttSettings, SttTranslator},
    voice::{Voice, VoiceSample},
};
use rath::{
    ErrorKind, GenerationMetadata, JobOperation, JobReceipt, JobStatus, Provider, Submission,
};
use serde_json::{Value, json};

const ENV: &str = "RATH_AUDIO_EXPANSION_FIXTURE";
const KEY: &str = "fixture-expansion-credential";

fn isolated(name: &str) -> bool {
    if std::env::var(ENV).as_deref() == Ok(KEY) {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(ENV, KEY)
            .status()
            .unwrap()
            .success()
    );
    false
}
fn route(scheme: &str, base: &str, model: &str) -> String {
    format!("{scheme}:///{model}?base_url={base}&api_key_env={ENV}")
}
fn body(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}
fn ack(id: &str) -> (u16, &'static str, String) {
    wire::json(json!({"code":200,"data":{"id":id,"status":"created"}}))
}
fn complete(id: &str, outputs: Value) -> (u16, &'static str, String) {
    wire::json(json!({"code":200,"data":{"id":id,"status":"completed","outputs":outputs}}))
}
fn queued<T>(submission: Submission<T>) -> JobReceipt {
    match submission {
        Submission::Queued(receipt) => receipt,
        _ => panic!("expected receipt"),
    }
}
fn succeeded<T>(status: JobStatus<T>) -> T {
    match status {
        JobStatus::Succeeded(response) => response,
        _ => panic!("expected completed prediction"),
    }
}
fn hosted() -> AudioData {
    AudioData::Url {
        url: "https://media.example/source.wav".into(),
    }
}
fn inline() -> AudioData {
    AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: b"wave".to_vec(),
    }
}

#[tokio::test]
async fn wavespeed_speech_restore_and_download_failure() {
    if !isolated("wavespeed_speech_restore_and_download_failure") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        ack("speech"),
        (
            200,
            "application/json\r\nRetry-After: 4",
            json!({"code":200,"data":{"id":"speech","status":"queued"}}).to_string(),
        ),
        complete("speech", json!(["BASE/media.wav"])),
        (502, "text/plain", "busy".into()),
        complete("speech", json!(["BASE/media.wav"])),
        (200, "audio/wav", "wave".into()),
        ack("convert"),
    ]);
    let model = "minimax/speech-2.8-hd";
    let url = route("wavespeed", &base, model);
    let client = SpeechOptions::default().create(&url).await.unwrap();
    let request = SpeechRequest::new("Hello".into())
        .with_voice(Voice::id(format!("wavespeed/{model}"), "voice"))
        .with_settings(
            SpeechSettings::default()
                .with_speed(1.2)
                .with_format(AudioFormat::Wav),
        )
        .with_webhook_url("https://app.example/callback".into());
    let receipt = queued(
        client
            .with_provider_header("X-Work", "speech")
            .unwrap()
            .submit(&request)
            .await
            .unwrap(),
    );
    let saved = serde_json::to_string(&receipt).unwrap();
    drop(client);
    let restored = SpeechOptions::default().create(&url).await.unwrap();
    let receipt: JobReceipt = serde_json::from_str(&saved).unwrap();
    assert!(
        matches!(restored.poll(&receipt).await.unwrap(), JobStatus::Queued { retry_after: Some(hint), .. } if hint == "4")
    );
    assert_eq!(
        restored.poll(&receipt).await.unwrap_err().request_id(),
        Some("speech")
    );
    let audio = succeeded(restored.poll(&receipt).await.unwrap());
    assert_eq!(audio.data, b"wave");
    assert_eq!(audio.provider(), Some(&Provider::WaveSpeed));
    assert_eq!(audio.provider_model(), Some(model));
    assert_eq!(audio.provider_request_id(), Some("speech"));
    let convert = SpeechOptions::default()
        .create(&route("wavespeed", &base, "elevenlabs/voice-changer"))
        .await
        .unwrap();
    assert_eq!(
        convert
            .validate(&SpeechRequest::new(SpeechInput::SpeechToSpeech {
                audio: inline()
            }))
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    convert
        .submit(&SpeechRequest::new(SpeechInput::SpeechToSpeech {
            audio: hosted(),
        }))
        .await
        .unwrap();
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 7);
    assert!(calls[0].starts_with("POST /minimax/speech-2.8-hd?standard_webhook="));
    assert!(calls[0].contains("x-work: speech"));
    assert_eq!(
        body(&calls[0]),
        json!({"text":"Hello","voice_id":"voice","speed":1.2,"format":"wav"})
    );
    for i in [3, 5] {
        assert!(!calls[i].contains("authorization"));
    }
    assert!(calls[2].contains(&format!("authorization: Bearer {KEY}")));
    assert_eq!(
        body(&calls[6]),
        json!({"audio":"https://media.example/source.wav"})
    );
}

#[tokio::test]
async fn wavespeed_music_preserves_all_outputs_and_saved_count() {
    if !isolated("wavespeed_music_preserves_all_outputs_and_saved_count") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        ack("music"),
        complete("music", json!(["https://media.example/one.wav"])),
        complete(
            "music",
            json!([
                "https://media.example/one.wav",
                "https://media.example/two.wav"
            ]),
        ),
        ack("sound"),
        complete("sound", json!(["https://media.example/sound.mp3"])),
    ]);
    let model = route("wavespeed", &base, "mureka-ai/mureka-v7.6/generate-song");
    let music = MusicOptions::default().create(&model).await.unwrap();
    let request = MusicRequest::new("Jazz".into())
        .with_lyrics("Hello world")
        .with_settings(
            MusicSettings::default()
                .with_count(2)
                .with_format(AudioFormat::Wav),
        );
    let job = queued(music.submit(&request).await.unwrap());
    let saved = serde_json::to_value(&job).unwrap();
    assert_eq!(saved["operation"], json!({"music":{"count":2}}));
    let restored: JobReceipt = serde_json::from_value(saved).unwrap();
    let other = MusicOptions::default().create(&model).await.unwrap();
    assert_eq!(
        other.poll(&restored).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let output = succeeded(other.poll(&restored).await.unwrap());
    assert_eq!(output.audios().len(), 2);
    assert!(output.single_audio().is_err());
    assert_eq!(output.provider_request_id(), Some("music"));
    assert_eq!(
        output.provider_model(),
        Some("mureka-ai/mureka-v7.6/generate-song")
    );
    assert_eq!(
        serde_json::from_value::<AudioResponse>(serde_json::to_value(&output).unwrap())
            .unwrap()
            .audios(),
        output.audios()
    );
    let sound = SoundOptions::default()
        .create(&route("wavespeed", &base, "elevenlabs/sound-effects-v3"))
        .await
        .unwrap();
    assert!(sound.poll(&restored).await.is_err());
    let effect = SoundRequest::new("Rain".into()).with_settings(
        SoundSettings::default()
            .with_duration_seconds(4.5)
            .with_looped(true),
    );
    let job = queued(sound.submit(&effect).await.unwrap());
    assert_eq!(succeeded(sound.poll(&job).await.unwrap()).audios().len(), 1);
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 5);
    assert_eq!(
        body(&calls[0]),
        json!({"prompt":"Jazz","lyrics":"Hello world","number_of_songs":2,"output_format":"wav"})
    );
    assert_eq!(
        body(&calls[3]),
        json!({"prompt":"Rain","duration":4.5,"loop":true})
    );
}

#[tokio::test]
async fn wavespeed_structured_stt_is_opt_in_and_recoverable() {
    if !isolated("wavespeed_structured_stt_is_opt_in_and_recoverable") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        ack("stt"),
        complete("stt", json!(["https://this-is-ambiguous.example"])),
        complete(
            "stt",
            json!([{"text":"https://spoken.example","words":[{"word":"hello"}]}]),
        ),
    ]);
    let model = route("wavespeed", &base, "studio/transcriber");
    assert!(SttOptions::default().create(&model).await.is_err());
    let registry = crate::catalog_fixture::registry()
        .with_stt_translator(
            "wavespeed:///studio/transcriber",
            SttTranslator::transcribe("audio").with_language("language"),
        )
        .unwrap();
    let client = registry.stt(&model, SttOptions::default()).await.unwrap();
    assert!(client.validate(&SttRequest::from_audio(inline())).is_err());
    let request =
        SttRequest::from_audio(hosted()).with_settings(SttSettings::default().with_language("hi"));
    let job = queued(client.submit(&request).await.unwrap());
    let job = serde_json::from_slice(&serde_json::to_vec(&job).unwrap()).unwrap();
    assert_eq!(
        client.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let output = succeeded(client.poll(&job).await.unwrap());
    assert_eq!(output.text, "https://spoken.example");
    assert_eq!(
        output.raw_metadata.unwrap()["outputs"][0]["words"][0]["word"],
        "hello"
    );
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(
        body(&calls[0]),
        json!({"audio":"https://media.example/source.wav","language":"hi"})
    );
}

#[tokio::test]
async fn wavespeed_upload_uses_only_ticket_headers() {
    if !isolated("wavespeed_upload_uses_only_ticket_headers") {
        return;
    }
    let ticket = wire::json(
        json!({"code":200,"data":{"size":4,"download_url":"BASE/file.wav","upload":{"method":"PUT","url":"BASE/storage?signature=temporary-secret","headers":{"Content-Type":"audio/wav","If-None-Match":"*"}}}}),
    );
    let (base, calls) = wire::serve(vec![ticket, (200, "text/plain", "".into())]);
    let url = route("wavespeed", &base, "studio/audio");
    assert_eq!(
        rath::wavespeed::upload(&url, "audio/wav", b"wave")
            .await
            .unwrap(),
        format!("{base}/file.wav")
    );
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].starts_with("POST /media/uploads "));
    assert!(calls[0].contains(&format!("authorization: Bearer {KEY}")));
    assert_eq!(
        body(&calls[0]),
        json!({"filename":"media.wav","content_type":"audio/wav","size":4})
    );
    assert!(calls[1].starts_with("PUT /storage?signature=temporary-secret "));
    assert!(calls[1].contains("if-none-match: *"));
    assert!(!calls[1].contains("authorization"));
    assert!(calls[1].ends_with("\r\n\r\nwave"));
}

#[tokio::test]
async fn openrouter_transcription_formats_cost_and_metadata() {
    if !isolated("openrouter_transcription_formats_cost_and_metadata") {
        return;
    }
    let formats = [
        ("audio/wav", "wav"),
        ("audio/mpeg", "mp3"),
        ("audio/flac", "flac"),
        ("audio/mp4", "m4a"),
        ("audio/ogg", "ogg"),
        ("audio/webm", "webm"),
        ("audio/aac", "aac"),
    ];
    let responses = formats.iter().enumerate().map(|(i,_)| {
        let usage = match i { 0 => r#", "cost":0.000000000123456789"#, 1 => r#", "cost":0"#, _ => "" };
        (200,"application/json\r\nx-generation-id: gen-transcript", format!(r#"{{"text":"नमस्ते","words":[{{"word":"नमस्ते","start":0.1}}],"usage":{{"input_tokens":5,"output_tokens":2,"seconds":1.5{usage}}}}}"#))
    }).collect();
    let (base, calls) = wire::serve(responses);
    let client = SttOptions::default()
        .create(&route("openrouter", &base, "openai/whisper-large-v3"))
        .await
        .unwrap();
    for (index, (mime, _)) in formats.iter().enumerate() {
        let request = SttRequest::from_audio(AudioData::Base64 {
            mime_type: (*mime).into(),
            data: "d2F2ZQ==".into(),
        })
        .with_settings(SttSettings::default().with_language("hi"))
        .with_provider_config(
            json!({"response_format":"verbose_json","timestamp_granularities":["word"]}),
        );
        let Submission::Complete(result) = client
            .with_provider_header("X-Work", "transcript")
            .unwrap()
            .submit(&request)
            .await
            .unwrap()
        else {
            panic!("expected direct response")
        };
        assert_eq!(result.text, "नमस्ते");
        assert_eq!(result.provider(), Some(&Provider::OpenRouter));
        assert_eq!(result.provider_request_id(), Some("gen-transcript"));
        assert_eq!(result.provider_model(), Some("openai/whisper-large-v3"));
        assert_eq!(result.token_usage().unwrap().total(), Some(7));
        match index {
            0 => assert_eq!(
                result.provider_cost().unwrap().amount().to_string(),
                "0.000000000123456789"
            ),
            1 => assert!(result.provider_cost().unwrap().amount().is_zero()),
            _ => assert!(result.provider_cost().is_none()),
        }
        assert_eq!(result.raw_metadata.unwrap()["words"][0]["start"], 0.1);
    }
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), formats.len());
    for (wire, (_, format)) in calls.iter().zip(formats) {
        assert!(wire.starts_with("POST /audio/transcriptions "));
        assert!(wire.contains("x-work: transcript"));
        assert_eq!(
            body(wire),
            json!({"model":"openai/whisper-large-v3","input_audio":{"data":"d2F2ZQ==","format":format},"language":"hi","response_format":"verbose_json","timestamp_granularities":["word"]})
        );
    }
}

#[tokio::test]
async fn openrouter_transcription_rejects_invalid_inputs_before_dispatch() {
    if !isolated("openrouter_transcription_rejects_invalid_inputs_before_dispatch") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"text":3})),
        wire::json(json!({"text":""})),
    ]);
    let client = SttOptions::default()
        .create(&route("openrouter", &base, "test/model"))
        .await
        .unwrap();
    let request = || SttRequest::new("audio/wav".into(), b"wave".to_vec());
    for invalid in [
        SttRequest::from_audio(hosted()),
        SttRequest::new("audio/xyz".into(), vec![1]),
        request().with_provider_config(json!({"input_audio":{"format":"wav","data":"YQ=="}})),
        request().with_settings(SttSettings::default().with_language("hin")),
        request()
            .with_settings(SttSettings::default().with_language("hi"))
            .with_provider_config(json!({"language":"en"})),
        request().with_provider_config(json!({"timestamp_granularities":["word"]})),
        request().with_webhook_url("https://app.example/callback".into()),
    ] {
        assert!(client.submit(&invalid).await.is_err());
    }
    assert_eq!(
        client.submit(&request()).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let Submission::Complete(output) = client.submit(&request()).await.unwrap() else {
        panic!("expected result")
    };
    assert!(output.text.is_empty());
    assert_eq!(calls.try_iter().count(), 2);
}

#[test]
fn old_recordings_and_receipts_roundtrip() {
    let old = json!({"mime_type":"audio/wav","data":[1,2],"provider_config":null});
    let stt: SttRequest = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(serde_json::to_value(&stt).unwrap(), old);
    let old_sample = json!({"mime_type":"audio/wav","data":[1,2],"transcript":"hello"});
    let sample: VoiceSample = serde_json::from_value(old_sample.clone()).unwrap();
    assert_eq!(serde_json::to_value(&sample).unwrap(), old_sample);
    let new = SttRequest::from_audio(hosted());
    let roundtrip: SttRequest =
        serde_json::from_value(serde_json::to_value(&new).unwrap()).unwrap();
    assert_eq!(roundtrip.audio(), new.audio());
    let old_output =
        json!({"audio":{"type":"url","url":"https://media.example/song.mp3"},"raw_metadata":null});
    let audio: AudioResponse = serde_json::from_value(old_output.clone()).unwrap();
    assert_eq!(serde_json::to_value(&audio).unwrap(), old_output);
    assert!(serde_json::from_value::<AudioResponse>(json!({"audios":[]})).is_err());
    let music: JobOperation = serde_json::from_value(json!("music")).unwrap();
    assert!(matches!(music, JobOperation::Music { count: None }));
    assert_eq!(serde_json::to_value(&music).unwrap(), json!("music"));
}

#[tokio::test]
async fn fal_music_translation_retains_all_sonilo_tracks() {
    if !isolated("fal_music_translation_retains_all_sonilo_tracks") {
        return;
    }
    let model = "sonilo/v1.1/text-to-music";
    let first = json!({"url":"https://media.example/one.m4a","content_type":"audio/mp4"});
    let second = json!({"url":"https://media.example/two.m4a","content_type":"audio/mp4"});
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("sonilo/v1.1")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"audio":first,"audios":[first,second]})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_music_translator(
            "fal:///sonilo/v1.1/text-to-music",
            rath::audio::music::MusicTranslator::generate("prompt").with_count("num_samples"),
        )
        .unwrap();
    let client = registry
        .music(&route("fal", &base, model), MusicOptions::default())
        .await
        .unwrap();
    let request =
        MusicRequest::new("Jazz".into()).with_settings(MusicSettings::default().with_count(2));
    let receipt = queued(client.submit(&request).await.unwrap());
    assert!(matches!(
        receipt.operation,
        JobOperation::Music { count: Some(2) }
    ));
    let response = succeeded(client.poll(&receipt).await.unwrap());
    assert_eq!(response.audios().len(), 2);
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(body(&calls[0]), json!({"prompt":"Jazz","num_samples":2}));
}

#[tokio::test]
async fn wavespeed_upload_rejects_bad_tickets_and_storage_failure() {
    if !isolated("wavespeed_upload_rejects_bad_tickets_and_storage_failure") {
        return;
    }
    let ticket = |headers| {
        wire::json(
            json!({"code":200,"data":{"size":4,"download_url":"BASE/file.wav","upload":{"method":"PUT","url":"BASE/storage?signature=temporary-secret","headers":headers}}}),
        )
    };
    let (base, calls) = wire::serve(vec![
        ticket(json!({"Content-Type":"audio/wav","Authorization":"temporary-secret"})),
        ticket(json!({"Content-Type":"audio/wav","If-None-Match":"*"})),
        (403, "text/plain", "temporary-secret".into()),
    ]);
    let route = route("wavespeed", &base, "studio/audio");
    assert!(
        rath::wavespeed::upload(&route, "audio/wav", &[])
            .await
            .is_err()
    );
    let error = rath::wavespeed::upload(&route, "audio/wav", b"wave")
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert!(!format!("{error:?}").contains("temporary-secret"));
    let error = rath::wavespeed::upload(&route, "audio/wav", b"wave")
        .await
        .unwrap_err();
    assert_eq!(error.http_status(), Some(403));
    assert!(!format!("{error:?}").contains("temporary-secret"));
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(
        calls
            .iter()
            .filter(|request| request.starts_with("PUT "))
            .count(),
        1
    );
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
