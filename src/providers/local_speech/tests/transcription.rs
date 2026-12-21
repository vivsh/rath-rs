use super::*;
use crate::{
    GenerationMetadata,
    audio::{
        generation::{AudioData, pcm16_wav},
        stt::SttSettings,
    },
};

struct Mock {
    failure: bool,
}
impl Recognizer for Mock {
    fn recognize(
        &self,
        samples: &[f32],
        language: Option<&str>,
        threads: i32,
    ) -> Result<Recognition, RathError> {
        assert_eq!(samples.len(), 1600);
        assert_eq!(language, Some("hi"));
        assert_eq!(threads, 2);
        if self.failure {
            return Err(failed("mock inference failure"));
        }
        Ok(Recognition {
            text: "नमस्ते world".into(),
            metadata: json!({"language":"hi","segments":[{"start_seconds":0.0,"end_seconds":0.1,"text":"नमस्ते world"}]}),
        })
    }
}

fn client(failure: bool) -> SttClient {
    SttClient::from_backend(Backend {
        model: Arc::new(Mock { failure }),
        threads: 2,
        locator: "whisper-test".into(),
    })
}

#[tokio::test]
async fn transcription_dispatch_decodes_resamples_and_propagates_inference_errors() {
    let wav = pcm16_wav(vec![0; 800 * 2], 8000).unwrap();
    let request = SttRequest::new("audio/wav".into(), wav)
        .with_settings(SttSettings::default().with_language("hi"));
    let Submission::Complete(result) = client(false).submit(&request).await.unwrap() else {
        panic!("expected direct submission")
    };
    assert_eq!(result.provider(), Some(&Provider::Whisper));
    assert_eq!(result.provider_model(), Some("whisper-test"));
    assert_eq!(result.text, "नमस्ते world");
    assert_eq!(
        result.raw_metadata.unwrap()["segments"][0]["end_seconds"],
        0.1
    );
    let error = client(true).submit(&request).await.err().unwrap();
    assert!(error.to_string().contains("mock inference failure"));
    assert!(
        client(false)
            .validate(
                &request
                    .clone()
                    .with_settings(SttSettings::default().with_language("zz"))
            )
            .is_err()
    );
    assert!(
        client(false)
            .validate(&request.with_provider_config(json!({"diarize":true})))
            .is_err()
    );
    assert!(
        client(false)
            .submit(&SttRequest::from_audio(AudioData::Url {
                url: "https://example.com/test.wav".into()
            }))
            .await
            .is_err()
    );
}

#[test]
fn local_language_selection_uses_the_runtime_vocabulary_and_existing_alias() {
    let request = |language| {
        SttRequest::new("audio/wav".into(), vec![])
            .with_settings(SttSettings::default().with_language(language))
    };
    assert_eq!(prepare(&request("ja")).unwrap(), Some("ja"));
    assert_eq!(prepare(&request("jv")).unwrap(), Some("jw"));
    assert!(prepare(&request("english")).is_err());
}
