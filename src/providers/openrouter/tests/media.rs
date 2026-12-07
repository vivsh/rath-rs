use super::*;
use crate::providers::fal::tests::http::{json as reply, serve};

fn locator(base: &str, model: &str) -> ModelUrl {
    let mut url = ModelUrl::parse(&format!("openrouter:///{model}")).unwrap();
    url.base_url = Some(base.into());
    url.api_key = Some("fixture-key".into());
    url
}

fn body(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}

/// Images use the catalog model on the dedicated endpoint and decode URL and inline output in order.
#[tokio::test]
async fn image_routes_and_decodes_both_forms() {
    let (base, calls) = serve(vec![reply(json!({
        "data": [
            {"url":"https://images.example/result?signature=private"},
            {"b64_json":"iVBORw0KGgo=","media_type":null},
            {"b64_json":"/9j//9k=","media_type":"image/jpeg"}
        ],
        "usage":{"cost":0.031}
    }))]);
    let client = crate::providers::create_image_client(
        &locator(&base, "qwen/qwen-image-3-pro"),
        ImageOptions::default().with_provider_config(json!({
            "quality":"low","prompt":"default","size":"1K","response_format":"url"
        })),
    )
    .unwrap();
    let result = client
        .with_provider_header("X-Work", "still-42")
        .unwrap()
        .generate_image(
            &ImageRequest::new("A quiet garden".into())
                .with_size("2K".into())
                .with_provider_config(json!({"quality":"high","aspect_ratio":"16:9"})),
        )
        .await
        .unwrap();
    assert!(
        matches!(&result.images[0], ImageData::Url { url } if url == "https://images.example/result?signature=private")
    );
    assert!(
        matches!(&result.images[1], ImageData::Base64 { mime_type, data } if mime_type == "image/png" && data == "iVBORw0KGgo=")
    );
    assert!(
        matches!(&result.images[2], ImageData::Base64 { mime_type, .. } if mime_type == "image/jpeg")
    );
    let metadata = result.raw_metadata.unwrap();
    assert_eq!(metadata["usage"]["cost"], 0.031);
    assert!(metadata["data"][1].get("b64_json").is_none());
    let wire = calls.try_recv().unwrap();
    assert!(wire.starts_with("POST /images "));
    assert!(wire.contains("authorization: Bearer fixture-key"));
    assert!(wire.contains("x-work: still-42"));
    assert_eq!(
        body(&wire),
        json!({
            "model":"qwen/qwen-image-3-pro","prompt":"A quiet garden","size":"2K",
            "quality":"high","aspect_ratio":"16:9","response_format":"url"
        })
    );
    assert!(calls.try_recv().is_err());
}

/// Speech sends OpenRouter's model ID, scope and typed controls and buffers an audio response.
#[tokio::test]
async fn speech_routes_and_buffers_audio() {
    use crate::audio::voice::Voice;
    let (base, calls) = serve(vec![(
        200,
        "application/octet-stream",
        "fixture audio".into(),
    )]);
    let model = "hexgrad/kokoro-82m";
    let client = crate::providers::create_tts_client(
        &locator(&base, model),
        TtsOptions::default().with_provider_config(json!({"voice":"default","speed":1.0})),
    )
    .unwrap();
    let invalid = TtsRequest::new("hello".into()).with_voice(Voice::id("openai", "af_alloy"));
    let error = client.submit(&invalid).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert_eq!(error.provider(), Some(&Provider::OpenRouter));

    let timestamps = TtsRequest::new("hello".into())
        .with_provider_config(json!({"timestamp_granularities":["word"]}));
    let error = client.submit(&timestamps).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(calls.try_iter().count(), 0);

    let Submission::Complete(audio) = client
        .with_provider_header("X-Work", "speech-42")
        .unwrap()
        .submit(
            &TtsRequest::new("hello".into())
                .with_voice(Voice::id("openrouter/hexgrad/kokoro-82m", "af_alloy"))
                .with_format("mp3".into())
                .with_instructions("Read softly.".into())
                .with_provider_config(json!({"speed": 1.15, "response_format": "pcm"})),
        )
        .await
        .unwrap()
    else {
        panic!("expected direct speech");
    };
    assert_eq!(audio.mime_type, "audio/mpeg");
    assert_eq!(audio.data, b"fixture audio");
    let wire = calls.try_recv().unwrap();
    assert!(wire.starts_with("POST /audio/speech "));
    assert!(wire.contains("authorization: Bearer fixture-key"));
    assert!(wire.contains("x-work: speech-42"));
    assert_eq!(
        body(&wire),
        json!({
            "model":model,"input":"hello","voice":"af_alloy","response_format":"mp3",
            "speed":1.15,"instructions":"Read softly."
        })
    );
    assert!(calls.try_recv().is_err());
}

/// Speech rejects a successful JSON envelope instead of returning it as audio.
#[tokio::test]
async fn speech_rejects_non_audio_success() {
    let (base, calls) = serve(vec![reply(json!({"audio":"YWJj","words":[]}))]);
    let client = crate::providers::create_tts_client(
        &locator(&base, "hexgrad/kokoro-82m"),
        TtsOptions::default(),
    )
    .unwrap();
    let error = client
        .submit(&TtsRequest::new("hello".into()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    assert_eq!(error.provider(), Some(&Provider::OpenRouter));
    assert_eq!(error.http_status(), Some(200));
    assert!(error.response_body().unwrap().is_complete());
    assert_eq!(calls.try_iter().count(), 1);
}

/// Failed image responses keep their HTTP status, provider context and sanitized evidence.
#[tokio::test]
async fn image_failure_preserves_sanitized_evidence() {
    let (base, calls) = serve(vec![(
        429,
        "application/json",
        json!({"error":{"message":"fixture-key is rate limited"}}).to_string(),
    )]);
    let client = crate::providers::create_image_client(
        &locator(&base, "qwen/qwen-image-3-pro"),
        ImageOptions::default(),
    )
    .unwrap();
    let error = client
        .generate_image(&ImageRequest::new("hello".into()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Http);
    assert_eq!(error.provider(), Some(&Provider::OpenRouter));
    assert_eq!(error.http_status(), Some(429));
    assert!(
        !String::from_utf8_lossy(error.response_body().unwrap().bytes()).contains("fixture-key")
    );
    assert_eq!(calls.try_iter().count(), 1);
}

/// Unsafe URLs and corrupt or mislabeled inline images fail locally at the response boundary.
#[test]
fn image_decoder_rejects_unsafe_or_malformed_entries() {
    for item in [
        json!({"url":"https://user:secret@images.example/image"}),
        json!({"url":"https://images.example/image?token=fixture-key"}),
        json!({"b64_json":"--bad--", "media_type":"image/png"}),
        json!({"b64_json":"/9j//9k=", "media_type":"image/png"}),
    ] {
        let error = decode_images(json!({"data":[item]}), "fixture-key").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidResponse);
    }
}
