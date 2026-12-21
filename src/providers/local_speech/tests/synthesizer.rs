use super::*;
use crate::{
    GenerationMetadata,
    audio::{
        speech::{SpeechInput, SpeechSettings},
        voice::Voice,
    },
};

struct Mock;
impl SpeechModel for Mock {
    fn generate(
        &self,
        text: &str,
        language: &str,
        speaker: i32,
        speed: f32,
    ) -> Result<RenderedAudio, RathError> {
        assert_eq!(text, "नमस्ते world");
        assert_eq!(language, "hi");
        assert_eq!(speaker, 31);
        assert_eq!(speed, 1.25);
        Ok(RenderedAudio {
            rate: 24000,
            samples: vec![-1., 0.5, 1.],
        })
    }
}

#[tokio::test]
async fn typed_speech_dispatch_returns_complete_pcm_with_metadata() {
    let client = SpeechClient::from_backend(Backend {
        model: Arc::new(Mock),
        package: Package::Kokoro,
        locator: "kokoro-test".into(),
    });
    let request = SpeechRequest::new("नमस्ते world".into()).with_settings(
        SpeechSettings::default()
            .with_language("hi")
            .with_speed(1.25)
            .with_format(SpeechFormat::Wav),
    );
    let Submission::Complete(response) = client.submit(&request).await.unwrap() else {
        panic!("expected direct submission")
    };
    assert_eq!(response.provider(), Some(&Provider::Sherpa));
    assert_eq!(response.provider_model(), Some("kokoro-test"));
    assert_eq!(response.mime_type, "audio/wav");
    assert_eq!(&response.data[44..], &[0, 128, 0, 64, 255, 127]);
    let invalid = request.with_voice(Voice::id("sherpa/kokoro-82m", "af_heart"));
    assert!(client.submit(&invalid).await.is_err());
}

#[test]
fn speech_controls_reject_unsupported_inputs_and_mismatched_voice_names() {
    let package = Package::Supertonic3;
    let request = SpeechRequest::new("words".into());
    assert_eq!(prepare(package, &request).unwrap().speaker, 0);
    for invalid in [
        request.clone().with_voice(Voice::id("wrong-scope", "F1")),
        request
            .clone()
            .with_voice(Voice::id("sherpa/supertonic-3", "F6")),
        request
            .clone()
            .with_settings(SpeechSettings::default().with_speed(9.0)),
        request
            .clone()
            .with_settings(SpeechSettings::default().with_format(SpeechFormat::Mp3)),
        request.clone().with_instructions("whisper".into()),
        request
            .clone()
            .with_provider_config(json!({"unsupported":true})),
        SpeechRequest::new(SpeechInput::TextToSpeech { text: " ".into() }),
    ] {
        assert!(prepare(package, &invalid).is_err(), "{invalid:?}");
    }
    assert!(
        encode_wav(RenderedAudio {
            rate: 24000,
            samples: vec![f32::NAN]
        })
        .is_err()
    );
    assert!(
        encode_wav(RenderedAudio {
            rate: 0,
            samples: vec![0.5]
        })
        .is_err()
    );
}

#[test]
fn kokoro_chunks_preserve_no_word_loss_and_reject_unsupported_scripts() {
    let words = (0..200).map(|_| "wɜːd").collect::<Vec<_>>().join(" ");
    let chunks = phoneme_chunks(&words).unwrap();
    assert!(chunks.len() > 1);
    assert!(chunks.iter().all(|c| c.len() <= 400));
    let joined = chunks
        .iter()
        .map(|chunk| {
            chunk
                .iter()
                .map(|c| char::from_u32(*c as u32).unwrap())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(joined, words);
    assert!(phoneme_chunks(&"a".repeat(401)).is_err());
    assert!(check_kokoro_text("नमस्ते world").is_ok());
    assert!(check_kokoro_text("中文").is_err());
}

#[test]
fn local_voice_indices_and_language_defaults_follow_the_pinned_package() {
    let text = SpeechRequest::new("नमस्ते".into());
    let hindi = text
        .clone()
        .with_settings(SpeechSettings::default().with_language("hi"));
    let prepared = prepare(Package::Kokoro, &hindi).unwrap();
    assert_eq!((prepared.speaker, prepared.language), (31, "hi"));
    let explicit = text
        .clone()
        .with_voice(Voice::id("sherpa/kokoro-82m", "hf_beta"));
    let prepared = prepare(Package::Kokoro, &explicit).unwrap();
    assert_eq!((prepared.speaker, prepared.language), (32, "hi"));
    assert!(
        prepare(
            Package::Kokoro,
            &hindi.with_voice(Voice::id("sherpa/kokoro-82m", "af_heart"))
        )
        .is_err()
    );
    assert!(
        prepare(
            Package::Kokoro,
            &text.with_settings(SpeechSettings::default().with_language("ja"))
        )
        .is_err()
    );
}
