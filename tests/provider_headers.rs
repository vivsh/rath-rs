//! Per-operation wire behavior through public clients.
#[path = "../src/providers/fal/tests/http.rs"]
mod http;
use http::{ack, json, serve};
use rath::audio::music::{MusicOptions, MusicRequest};
use serde_json::json;

/// Concurrent calls share one client, and an explicitly annotated status check isolates its result GET.
#[tokio::test]
async fn music_calls_own_their_headers() {
    if !fixture("music_calls_own_their_headers") {
        return;
    }
    let (base, calls) = serve(vec![
        json(ack("fal-ai/elevenlabs")),
        json(ack("fal-ai/elevenlabs")),
        json(ack("fal-ai/elevenlabs")),
        json(json!({"status":"COMPLETED"})),
        json(json!({"audio":{"url":"BASE/file"}})),
    ]);
    let music = MusicOptions::default()
        .create(&format!(
            "fal:///fal-ai/elevenlabs/music?base_url={base}&api_key_env=RATH_HEADER_FIXTURE"
        ))
        .await
        .unwrap();
    let a = MusicRequest::new("rain".into());
    let b = MusicRequest::new("sun".into());
    let (first, second) = tokio::join!(
        music
            .with_provider_header("X-Correlation-Id", "work A")
            .unwrap()
            .submit(&a),
        music
            .with_provider_header("x-correlation-id", "work B")
            .unwrap()
            .submit(&b)
    );
    let rath::Submission::Queued(job) = first.unwrap() else {
        panic!("expected queued music")
    };
    second.unwrap();
    music.submit(&a).await.unwrap();
    music
        .with_provider_header("X-Correlation-Id", "status C")
        .unwrap()
        .poll(&job)
        .await
        .unwrap();
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 5);
    for wire in &wires[..2] {
        let (headers, body) = wire.split_once("\r\n\r\n").unwrap();
        let payload: serde_json::Value = serde_json::from_str(body).unwrap();
        let expected = if payload["prompt"] == "rain" {
            "work A"
        } else {
            "work B"
        };
        assert!(headers.contains(&format!("x-correlation-id: {expected}")));
        assert!(!body.contains("work "));
    }
    assert!(!wires[2].contains("x-correlation-id"));
    assert!(wires[3].contains("x-correlation-id: status C"));
    assert!(!wires[4].contains("x-correlation-id"));
}

/// Supplies a synthetic key to this test process without changing concurrent tests' environment.
fn fixture(name: &str) -> bool {
    if std::env::var("RATH_HEADER_FIXTURE").as_deref() == Ok("fixture-key") {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env("RATH_HEADER_FIXTURE", "fixture-key")
            .status()
            .unwrap()
            .success()
    );
    false
}

use futures_util::StreamExt;
use rath::ErrorKind;
use rath::llm::{LlmOptions, Message};
const PRIVATE: &str = "private-work-79";

fn locator(model: &str, base: &str) -> String {
    format!("{model}?base_url={base}&api_key_env=RATH_HEADER_FIXTURE")
}

/// Validation precedes I/O, uses case-insensitive names and never formats header values.
#[tokio::test]
async fn rejects_conflicts_and_redacts_debug() {
    let client = LlmOptions::default()
        .create("ollama:///test")
        .await
        .unwrap();
    for name in [
        "Bad Name",
        ":authority",
        "HoSt",
        "CONTENT-LENGTH",
        "transfer-encoding",
        "Connection",
        "X-Forwarded-Host",
        "Authorization",
        "Cookie",
        "x-goog-api-key",
        "xi-api-key",
        "anthropic-version",
        "content-type",
        "Accept",
    ] {
        let error = client.with_provider_header(name, PRIVATE).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(!format!("{error:?}").contains(PRIVATE));
    }
    assert!(
        client
            .with_provider_header("x-foo", "bad\r\nheader")
            .is_err()
    );
    let handle = client.with_provider_header("X-Work", PRIVATE).unwrap();
    assert!(!format!("{handle:?}").contains(PRIVATE));
    assert!(handle.with_provider_header("x-wOrK", "different").is_err());
}

/// Every directly dispatched LLM adapter attaches metadata to the generation and stream-opening POSTs.
#[tokio::test]
async fn llm_generation_streaming_and_counts() {
    if !fixture("llm_generation_streaming_and_counts") {
        return;
    }
    for scheme in ["openai", "anthropic", "ollama", "openrouter"] {
        let count = matches!(scheme, "openai" | "anthropic");
        let (base, calls) = serve(vec![
            (
                400,
                "application/json",
                json!({"error":{"message":PRIVATE}}).to_string()
            );
            if count { 4 } else { 2 }
        ]);
        let client = LlmOptions::default()
            .with_max_output_tokens(40)
            .create(&locator(&format!("{scheme}:///test"), &base))
            .await
            .unwrap();
        let tagged = || client.with_provider_header("X-Work", PRIVATE).unwrap();
        let messages = [Message::user("hello")];
        let mut errors = vec![
            tagged().execute(&messages).await.unwrap_err(),
            tagged().execute_stream(&messages).await.err().unwrap(),
        ];
        if count {
            errors.push(tagged().count_tokens(&messages).await.unwrap_err());
            errors.push(tagged().count_content_tokens("hello").await.unwrap_err());
        }
        for error in errors {
            assert_eq!(error.http_status(), Some(400), "{scheme} {error:?}");
            assert!(!format!("{error:?} {error}").contains(PRIVATE));
            assert!(
                !String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains(PRIVATE)
            );
        }
        let wires: Vec<_> = calls.try_iter().collect();
        assert_eq!(wires.len(), if count { 4 } else { 2 });
        for wire in wires {
            let (header, body) = wire.split_once("\r\n\r\n").unwrap();
            assert!(header.contains(&format!("x-work: {PRIVATE}")));
            assert!(!body.contains(PRIVATE));
        }
    }
}

/// A peer echo arriving after stream startup is sanitized even after the handle has been consumed.
#[tokio::test]
async fn late_stream_errors_are_private() {
    if !fixture("late_stream_errors_are_private") {
        return;
    }
    let (base, _calls) = serve(vec![(
        200,
        "text/event-stream",
        format!("data: {}\n\n", json!({"error":{"message":PRIVATE}})),
    )]);
    let client = LlmOptions::default()
        .create(&locator("openrouter:///model", &base))
        .await
        .unwrap();
    let mut stream = client
        .with_provider_header("X-Work", PRIVATE)
        .unwrap()
        .execute_stream(&[Message::user("hello")])
        .await
        .unwrap();
    let error = stream.next().await.unwrap().err().unwrap();
    assert!(!format!("{error:?} {error}").contains(PRIVATE));
    assert!(!String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains(PRIVATE));
}

/// Redirects on an annotated call stop at the origin. A plain call still follows its usual policy.
#[tokio::test]
async fn redirect_does_not_forward_headers() {
    if !fixture("redirect_does_not_forward_headers") {
        return;
    }
    let (target, target_calls) = serve(vec![(400, "application/json", "{}".into())]);
    let location = format!("text/plain\r\nLocation: {target}/redirected");
    let (base, source_calls) = serve(vec![
        (307, &location, String::new()),
        (307, &location, String::new()),
    ]);
    let client = LlmOptions::default()
        .create(&locator("ollama:///model", &base))
        .await
        .unwrap();
    let messages = [Message::user("hi")];
    let error = client
        .with_provider_header("X-Work", PRIVATE)
        .unwrap()
        .execute(&messages)
        .await
        .unwrap_err();
    assert_eq!(error.http_status(), Some(307));
    assert!(target_calls.try_recv().is_err());
    assert_eq!(
        client.execute(&messages).await.unwrap_err().http_status(),
        Some(400)
    );
    assert!(!target_calls.try_recv().unwrap().contains(PRIVATE));
    assert_eq!(source_calls.try_iter().count(), 2);
}

/// The same explicit poll header reaches neither the Fal result GET nor the audio download.
#[tokio::test]
async fn followup_download_and_remote_failure() {
    use rath::{
        JobStatus, Submission,
        audio::tts::{TtsOptions, TtsRequest},
    };
    if !fixture("followup_download_and_remote_failure") {
        return;
    }
    let (base, calls) = serve(vec![
        json(ack("fal-ai/kokoro")),
        json(json!({"status":"COMPLETED"})),
        json(json!({"audio":{"url":"BASE/file"}})),
        (200, "audio/wav", "wave".into()),
        json(json!({"status":"COMPLETED","error":PRIVATE})),
    ]);
    let client = TtsOptions::default()
        .create(&locator("fal:///fal-ai/kokoro/american-english", &base))
        .await
        .unwrap();
    let Submission::Queued(job) = client
        .with_provider_header("X-Work", "submit")
        .unwrap()
        .submit(&TtsRequest::new("hi".into()))
        .await
        .unwrap()
    else {
        panic!("expected receipt")
    };
    assert!(matches!(
        client
            .with_provider_header("X-Work", PRIVATE)
            .unwrap()
            .poll(&job)
            .await
            .unwrap(),
        JobStatus::Succeeded(_)
    ));
    let JobStatus::Failed(error) = client
        .with_provider_header("X-Work", PRIVATE)
        .unwrap()
        .poll(&job)
        .await
        .unwrap()
    else {
        panic!("expected remote failure")
    };
    assert!(!format!("{error:?} {error}").contains(PRIVATE));
    assert!(!String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains(PRIVATE));
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(wires.len(), 5);
    assert!(wires[0].contains("x-work: submit"));
    assert!(wires[1].contains(PRIVATE));
    assert!(wires[4].contains(PRIVATE));
    for wire in &wires[2..4] {
        assert!(!wire.contains("x-work"));
    }
}

/// Exercises the actual request builder, sending one expected HTTP rejection per operation.
macro_rules! check_wire {
    ($options:ty, $model:expr, $method:ident($($arg:expr),*)) => {{
        let (base, calls) = serve(vec![(400, "application/json", "{}".into())]);
        let client=<$options>::default().create(&locator($model,&base)).await.unwrap();
        let call=client.with_provider_header("X-Work",PRIVATE).unwrap();
        let error=call.$method($($arg),*).await.unwrap_err();
        assert_eq!(error.http_status(),Some(400),"{}: {error:?}",$model);
        let wire=calls.try_recv().unwrap();
        let (headers,body)=wire.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains(&format!("x-work: {PRIVATE}")), "{}", $model);
        assert!(!body.contains(PRIVATE));
        assert!(calls.try_recv().is_err());
    }};
}

/// All built-in remote embedding, image and video adapters send headers through their public clients.
#[tokio::test]
async fn embedding_image_and_video_transports() {
    use rath::{
        embeddings::{EmbedRequest, EmbeddingOptions},
        images::{ImageOptions, ImageRequest},
        video::{VideoInput, VideoOptions, VideoRequest},
    };
    if !fixture("embedding_image_and_video_transports") {
        return;
    }
    for model in [
        "openai:///embed",
        "gemini:///gemini-embedding-2",
        "ollama:///embed",
    ] {
        check_wire!(EmbeddingOptions, model, embed(&EmbedRequest::new("hello")));
    }
    for model in ["fal:///fal-ai/flux/schnell", "gemini:///gemini-3-pro-image"] {
        check_wire!(
            ImageOptions,
            model,
            generate_image(&ImageRequest::new("hello".into()))
        );
    }
    for model in [
        "fal:///fal-ai/wan/v2.2-a14b/text-to-video",
        "gemini:///veo-3.1-fast-generate-preview",
    ] {
        check_wire!(
            VideoOptions,
            model,
            submit(&VideoRequest::new("hello".into(), VideoInput::TextToVideo))
        );
    }
}

/// Direct speech, transcription, design, cloning, registration, and queued audio retain their independent inputs.
#[tokio::test]
async fn audio_transports() {
    use rath::audio::{
        sound::{SoundOptions, SoundRequest},
        stt::{SttOptions, SttRequest},
        tts::{TtsOptions, TtsRequest},
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest, VoicePreview},
    };
    if !fixture("audio_transports") {
        return;
    }
    for model in ["openai:///tts-1", "gemini:///gemini-3.8-flash-tts"] {
        check_wire!(TtsOptions, model, submit(&TtsRequest::new("hello".into())));
    }
    check_wire!(
        TtsOptions,
        "elevenlabs:///eleven_v3",
        submit(&TtsRequest::new("hello".into()).with_voice(Voice::id("elevenlabs", "voice123")))
    );
    for model in [
        "openai:///whisper-1",
        "gemini:///gemini-3.8-flash",
        "fal:///fal-ai/wizper",
    ] {
        check_wire!(
            SttOptions,
            model,
            submit(&SttRequest::new("audio/wav".into(), b"wave".to_vec()))
        );
    }
    let description = "A warm and softly spoken adult voice";
    for model in [
        "elevenlabs:///eleven_ttv_v3",
        "fal:///fal-ai/qwen-3-tts/voice-design/1.7b",
    ] {
        check_wire!(
            VoiceDesignOptions,
            model,
            submit(&VoiceDesignRequest::new(
                description.into(),
                "Hello. ".repeat(20)
            ))
        );
    }
    let sample = VoiceSample::new(rath::audio::generation::AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: b"wave".to_vec(),
    })
    .with_transcript("hello");
    let preview = VoicePreview::new(sample.clone(), "elevenlabs/voice-design".into())
        .with_registration_token("preview123".into());
    check_wire!(
        VoiceDesignOptions,
        "elevenlabs:///eleven_ttv_v3",
        register_voice(
            &preview,
            "name",
            Some(&json!({"voice_description":description}))
        )
    );
    let request = VoiceCloneRequest::new(vec![sample]);
    check_wire!(
        VoiceCloneOptions,
        "fal:///fal-ai/qwen-3-tts/clone-voice/1.7b",
        submit(&request)
    );
    check_wire!(
        VoiceCloneOptions,
        "elevenlabs:///ivc",
        submit(&request.with_name("name".into()))
    );
    check_wire!(
        SoundOptions,
        "fal:///fal-ai/elevenlabs/sound-effects/v2",
        submit(&SoundRequest::new("rain".into()))
    );
}

/// Header bytes and interior whitespace survive dispatch, while tracing an echoed error hides the value.
#[tokio::test]
async fn header_bytes_and_trace_privacy() {
    if !fixture("header_bytes_and_trace_privacy") {
        return;
    }
    let value = "privé\t  work";
    let (base, calls) = serve(vec![(
        400,
        "application/json",
        json!({"error":{"message":value}}).to_string(),
    )]);
    let client = LlmOptions::default()
        .create(&locator("openai:///test", &base))
        .await
        .unwrap();
    let path = std::env::temp_dir().join(format!("rath-headers-{}.log", uuid::Uuid::now_v7()));
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .without_time()
        .with_ansi(false)
        .with_writer(std::sync::Arc::new(std::fs::File::create(&path).unwrap()))
        .finish();
    {
        let _guard = tracing::subscriber::set_default(subscriber);
        let call = client
            .with_provider_header("X-Work", value.as_bytes())
            .unwrap();
        tracing::info!(?call, "annotated request");
        let error = call.execute(&[Message::user("hi")]).await.unwrap_err();
        tracing::info!(?error,display=%error,"request completed");
        assert!(!String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("privé"));
    }
    let trace = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(trace.contains("request completed"));
    assert!(!trace.contains("privé"));
    let wire = calls.try_recv().unwrap();
    assert!(wire.contains(&format!("x-work: {value}\r\n")));
}
