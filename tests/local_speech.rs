#![cfg(feature = "local-speech")]

use rath::{
    ErrorKind, GenerationMetadata, Provider, Submission,
    audio::{
        speech::{SpeechOptions, SpeechRequest, SpeechResponse, SpeechSettings},
        stt::{SttOptions, SttRequest, SttSettings},
        voice::Voice,
    },
    downloads::{Package, install},
    local_models,
};
use std::path::PathBuf;

fn model_root() -> PathBuf {
    std::env::var_os("RATH_LOCAL_SPEECH_MODELS")
        .map(PathBuf::from)
        .expect("set RATH_LOCAL_SPEECH_MODELS to an application-owned model directory")
}

async fn synthesize(
    client: &rath::audio::speech::SpeechClient,
    text: &str,
    language: &str,
    voice: Voice,
) -> SpeechResponse {
    let request = SpeechRequest::new(text.into())
        .with_voice(voice)
        .with_settings(SpeechSettings::default().with_language(language));
    let Submission::Complete(result) = client.submit(&request).await.unwrap() else {
        panic!("local synthesis returned a remote receipt");
    };
    assert_eq!(result.mime_type, "audio/wav");
    assert_eq!(result.provider(), Some(&Provider::Sherpa));
    assert!(result.fetch_provider_cost().await.unwrap().is_none());
    assert_eq!(&result.data[..4], b"RIFF");
    assert_eq!(&result.data[8..12], b"WAVE");
    assert!(result.data.len() > 1000);
    assert!(result.data[44..].iter().any(|byte| *byte != 0));
    result
}

#[tokio::test]
#[ignore = "requires separately downloaded Supertonic model"]
async fn real_supertonic_english_hindi_hinglish() {
    let weights = install(Package::Supertonic3, model_root()).await.unwrap();
    let client = SpeechOptions::default()
        .with_model_dir(weights)
        .create(local_models::SUPERTONIC_3)
        .await
        .unwrap();
    for (text, language) in [
        ("The morning is bright and sunny.", "en"),
        ("आज मौसम बहुत अच्छा है।", "hi"),
        ("आज meeting के बाद घर चलेंगे।", "hi"),
    ] {
        let result = synthesize(
            &client,
            text,
            language,
            Voice::id("sherpa/supertonic-3", "F1"),
        )
        .await;
        assert_eq!(result.provider_model(), Some("supertonic-3"));
        assert_eq!(
            u32::from_le_bytes(result.data[24..28].try_into().unwrap()),
            44100
        );
    }
}

#[tokio::test]
#[ignore = "requires separately downloaded Kokoro model"]
async fn real_kokoro_english_hindi_hinglish() {
    let weights = install(Package::Kokoro, model_root()).await.unwrap();
    let client = SpeechOptions::default()
        .with_model_dir(&weights)
        .create(local_models::KOKORO)
        .await
        .unwrap();
    assert!(
        SpeechOptions::default()
            .with_model_dir(&weights)
            .create(local_models::SUPERTONIC_3)
            .await
            .is_err()
    );
    for (text, language, voice) in [
        ("The morning is bright and sunny.", "en", "af_heart"),
        ("आज मौसम बहुत अच्छा है।", "hi", "hf_alpha"),
        ("आज meeting के बाद घर चलेंगे।", "hi", "hf_alpha"),
    ] {
        let result = synthesize(
            &client,
            text,
            language,
            Voice::id("sherpa/kokoro-82m", voice),
        )
        .await;
        assert_eq!(result.provider_model(), Some("kokoro-82m"));
        assert_eq!(
            u32::from_le_bytes(result.data[24..28].try_into().unwrap()),
            24000
        );
    }
}

#[tokio::test]
#[ignore = "requires separately downloaded Whisper and Supertonic weights"]
async fn real_whisper_transcribes_after_thirty_seconds_and_hindi() {
    let root = model_root();
    let whisper = SttOptions::default()
        .with_model_dir(install(Package::WhisperTurbo, &root).await.unwrap())
        .create(local_models::WHISPER_TURBO)
        .await
        .unwrap();
    let speech = SpeechOptions::default()
        .with_model_dir(install(Package::Supertonic3, &root).await.unwrap())
        .create(local_models::SUPERTONIC_3)
        .await
        .unwrap();
    let voice = Voice::id("sherpa/supertonic-3", "F1");
    let english = synthesize(
        &speech,
        "The morning is bright and sunny.",
        "en",
        voice.clone(),
    )
    .await;
    let final_words = synthesize(
        &speech,
        "The red apple is on the table.",
        "en",
        voice.clone(),
    )
    .await;
    let mut wav = english.data;
    wav.resize(44 + 32 * 44100 * 2, 0);
    wav.extend_from_slice(&final_words.data[44..]);
    let size = wav.len() as u32;
    wav[4..8].copy_from_slice(&(size - 8).to_le_bytes());
    wav[40..44].copy_from_slice(&(size - 44).to_le_bytes());
    let request = SttRequest::new("audio/wav".into(), wav)
        .with_settings(SttSettings::default().with_language("en"));
    let Submission::Complete(result) = whisper.submit(&request).await.unwrap() else {
        panic!("local recognition returned a remote receipt");
    };
    assert_eq!(result.provider(), Some(&Provider::Whisper));
    assert_eq!(result.provider_model(), Some("whisper-large-v3-turbo"));
    let text = result.text.to_lowercase();
    assert!(
        text.contains("morning") && text.contains("apple"),
        "{result:?}"
    );
    let metadata = result.raw_metadata.unwrap();
    assert_eq!(metadata["language"], "en");
    assert!(
        metadata["segments"]
            .as_array()
            .unwrap()
            .iter()
            .any(|segment| {
                segment["end_seconds"].as_f64().unwrap() > 32.0
                    && segment["text"]
                        .as_str()
                        .unwrap()
                        .to_lowercase()
                        .contains("apple")
            }),
        "{metadata}"
    );
    let hindi = synthesize(&speech, "आज मौसम बहुत अच्छा है।", "hi", voice.clone()).await;
    let request = SttRequest::new("audio/wav".into(), hindi.data)
        .with_settings(SttSettings::default().with_language("hi"));
    let Submission::Complete(result) = whisper.submit(&request).await.unwrap() else {
        panic!("expected complete transcription");
    };
    assert!(result.text.contains("मौसम"), "{result:?}");
    assert_eq!(result.raw_metadata.unwrap()["language"], "hi");
    let mixed = synthesize(&speech, "आज meeting के बाद घर चलेंगे।", "hi", voice).await;
    let request = SttRequest::new("audio/wav".into(), mixed.data);
    let Submission::Complete(result) = whisper.submit(&request).await.unwrap() else {
        panic!("expected complete transcription");
    };
    assert!(
        result.text.contains("घर")
            && (result.text.to_lowercase().contains("meeting") || result.text.contains("मीटिंग")),
        "{result:?}"
    );
    assert_eq!(result.raw_metadata.unwrap()["language"], "hi");
}

#[tokio::test]
async fn local_models_require_matching_verified_assets() {
    let directory = tempfile::tempdir().unwrap();
    for (locator, options) in [
        (local_models::SUPERTONIC_3, SpeechOptions::default()),
        (
            local_models::KOKORO,
            SpeechOptions::default().with_model_dir(directory.path()),
        ),
    ] {
        let error = options
            .create(locator)
            .await
            .err()
            .expect("missing assets accepted");
        assert!(matches!(
            error.kind(),
            ErrorKind::Validation | ErrorKind::Other
        ));
    }
    assert!(
        SttOptions::default()
            .with_model_dir(directory.path())
            .create(local_models::WHISPER_TURBO)
            .await
            .is_err()
    );
    assert!(
        SpeechOptions::default()
            .with_model_dir(directory.path())
            .create("sherpa:///unknown")
            .await
            .is_err()
    );
}

#[tokio::test]
async fn built_in_local_factories_resolve_constants_without_a_catalogue() {
    use rath::registry::ProviderRegistry;
    let registry = ProviderRegistry::with_builtins();
    for locator in [local_models::SUPERTONIC_3, local_models::KOKORO] {
        let error = registry
            .speech(locator, SpeechOptions::default())
            .await
            .err()
            .expect("missing model directory accepted");
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.to_string().contains("with_model_dir"));
    }
    let error = registry
        .stt(local_models::WHISPER_TURBO, SttOptions::default())
        .await
        .err()
        .expect("missing model directory accepted");
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.to_string().contains("with_model_dir"));
}
