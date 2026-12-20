//! A single external backend with three distinct submission contracts.
use super::{Calls, echoed_error};
use http::HeaderMap;
use rath::{
    ErrorKind, JobOperation, JobReceipt, JobStatus, Provider, RathError, Submission,
    audio::{
        generation::{AudioData, AudioResponse},
        music::{MusicBackend, MusicClient, MusicDuration, MusicRequest, MusicSettings},
        sound::{SoundBackend, SoundClient, SoundRequest, SoundSettings},
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneBackend, VoiceCloneClient, VoiceCloneRequest, VoiceCloneSettings},
    },
};
use std::sync::{Arc, atomic::Ordering::Relaxed};

struct Studio(Arc<Calls>);

fn job(operation: JobOperation) -> JobReceipt {
    JobReceipt::new(
        "job-7".into(),
        Provider::External("studio".into()),
        "model".into(),
        operation,
    )
}

impl SoundBackend for Studio {
    fn supports_webhook_url(&self) -> bool {
        self.0.webhook.fetch_add(1, Relaxed);
        true
    }

    fn validate(&self, _: &SoundRequest) -> Result<(), RathError> {
        self.0.validate.fetch_add(1, Relaxed);
        Ok(())
    }

    /// Count construction before polling to catch eager selection of the plain hook.
    fn submit(
        &self,
        request: &SoundRequest,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send {
        self.0.submit.fetch_add(1, Relaxed);
        async move {
            assert_eq!(request.settings().looped(), Some(false));
            Ok(Submission::Complete(AudioResponse::new(AudioData::Url {
                url: "https://example.test/sound".into(),
            })))
        }
    }

    /// Only the annotated hook acknowledges a queued sound.
    fn submit_with_headers(
        &self,
        request: &SoundRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send {
        self.0.submit_headers.fetch_add(1, Relaxed);
        async move {
            assert_eq!(headers["x-work"], "sound");
            assert_eq!(
                request.webhook_url.as_deref(),
                Some("https://example.test/done")
            );
            Ok(Submission::Queued(job(JobOperation::Sound)))
        }
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        self.0.poll.fetch_add(1, Relaxed);
        assert!(matches!(receipt.operation, JobOperation::Sound));
        Ok(JobStatus::Running { retry_after: None })
    }
}

impl MusicBackend for Studio {
    fn supports_webhook_url(&self) -> bool {
        self.0.webhook.fetch_add(1, Relaxed);
        true
    }

    fn validate(&self, _: &MusicRequest) -> Result<(), RathError> {
        self.0.validate.fetch_add(1, Relaxed);
        Ok(())
    }

    fn submit(
        &self,
        _: &MusicRequest,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send {
        self.0.submit.fetch_add(1, Relaxed);
        async { Ok(Submission::Queued(job(JobOperation::Music { count: None }))) }
    }

    /// Simulate loss of the submission acknowledgement with sensitive provider evidence.
    fn submit_with_headers(
        &self,
        _: &MusicRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<AudioResponse>, RathError>> + Send {
        self.0.submit_headers.fetch_add(1, Relaxed);
        async move {
            let secret = headers["x-work"].to_str().unwrap();
            Err(
                RathError::new(ErrorKind::AcceptanceUnknown, format!("lost {secret}"))
                    .with_source(echoed_error(secret)),
            )
        }
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        self.0.poll.fetch_add(1, Relaxed);
        assert!(matches!(
            receipt.operation,
            JobOperation::Music { count: None }
        ));
        Ok(JobStatus::Running {
            retry_after: Some("3".into()),
        })
    }

    /// A successful status read can report a failed job with private evidence.
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        self.0.poll_headers.fetch_add(1, Relaxed);
        assert!(matches!(
            receipt.operation,
            JobOperation::Music { count: None }
        ));
        Ok(JobStatus::Failed(echoed_error(
            headers["x-work"].to_str().unwrap(),
        )))
    }
}

/// Invalid callbacks and conflicting legacy controls precede the model's own validation.
#[tokio::test]
async fn sound_preflight_stops_before_backend_validation() {
    let calls = Arc::new(Calls::default());
    let client = SoundClient::from_backend(Studio(calls.clone()));
    let request = SoundRequest::new("rain".into())
        .with_looped(false)
        .with_settings(SoundSettings::default().with_looped(false));
    let error = client
        .with_provider_header("X-Work", "sound")
        .unwrap()
        .submit(&request)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("legacy looped"));
    let invalid = request.with_webhook_url("http://invalid.example".into());
    let error = client.submit(&invalid).await.unwrap_err();
    assert!(error.message().contains("webhook_url"));
    assert_eq!(calls.webhook.load(Relaxed), 1);
    assert_eq!(calls.validate.load(Relaxed), 0);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
}

/// Plain and annotated requests choose exactly one hook and retain both sound delivery modes.
#[tokio::test]
async fn sound_preserves_direct_and_queued_delivery() {
    let calls = Arc::new(Calls::default());
    let client = SoundClient::from_backend(Studio(calls.clone()));
    let request =
        SoundRequest::new("rain".into()).with_settings(SoundSettings::default().with_looped(false));
    let Submission::Complete(response) = SoundBackend::submit(&client, &request).await.unwrap()
    else {
        panic!("expected direct sound");
    };
    assert!(
        matches!(response.single_audio().unwrap(), AudioData::Url { url } if url == "https://example.test/sound")
    );
    let request = request.with_webhook_url("https://example.test/done".into());
    let mut headers = HeaderMap::new();
    headers.insert("x-work", "sound".parse().unwrap());
    let Submission::Queued(receipt) =
        SoundBackend::submit_with_headers(&client, &request, &headers)
            .await
            .unwrap()
    else {
        panic!("expected queued sound");
    };
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Running { retry_after: None }
    ));
    assert_eq!(calls.webhook.load(Relaxed), 1);
    assert_eq!(calls.validate.load(Relaxed), 2);
    assert_eq!(calls.submit.load(Relaxed), 1);
    assert_eq!(calls.submit_headers.load(Relaxed), 1);
    assert_eq!(calls.poll.load(Relaxed), 1);
}

/// Music checks duration before duplicate fields and never retries an ambiguous submission.
#[tokio::test]
async fn music_preflight_and_lost_acknowledgement_never_replay() {
    let calls = Arc::new(Calls::default());
    let client = MusicClient::from_backend(Studio(calls.clone()));
    let settings = MusicSettings::default().with_instrumental(false);
    let request = MusicRequest::new("fixture".into())
        .with_settings(settings)
        .with_instrumental(false);
    let error = client.submit(&request).await.unwrap_err();
    assert!(error.message().contains("conflicts with legacy"));
    let invalid = request.with_settings(settings.with_duration(MusicDuration::TargetSeconds(0.0)));
    let call = || client.with_provider_header("X-Work", "private").unwrap();
    let error = call().submit(&invalid).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert_eq!(
        error.message(),
        "music duration must be positive and finite"
    );
    assert_eq!(calls.validate.load(Relaxed), 0);
    let valid =
        MusicRequest::new("fixture".into()).with_webhook_url("https://example.test/done".into());
    let error = call().submit(&valid).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::AcceptanceUnknown);
    assert_eq!(error.message(), "lost [REDACTED]");
    let cause = error.source().unwrap();
    assert_eq!(cause.request_id(), Some("job-7"));
    assert_eq!(cause.message(), "rejected [REDACTED]");
    assert_eq!(calls.webhook.load(Relaxed), 1);
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 1);
}

/// Music always returns a receipt and each poll reads it once without resubmitting.
#[tokio::test]
async fn music_restores_a_receipt_and_redacts_confirmed_failure() {
    let calls = Arc::new(Calls::default());
    let client = MusicClient::from_backend(Studio(calls.clone()));
    let Submission::Queued(receipt) =
        MusicBackend::submit(&client, &MusicRequest::new("fixture".into()))
            .await
            .unwrap()
    else {
        panic!("expected queued music")
    };
    let saved = serde_json::to_vec(&receipt).unwrap();
    drop(client);
    let client = MusicClient::from_backend(Studio(calls.clone()));
    let restored = serde_json::from_slice(&saved).unwrap();
    assert!(
        matches!(client.poll(&restored).await.unwrap(), JobStatus::Running { retry_after: Some(delay) } if delay == "3")
    );
    let mut headers = HeaderMap::new();
    headers.insert("x-work", "read-secret".parse().unwrap());
    let JobStatus::Failed(error) = MusicBackend::poll_with_headers(&client, &restored, &headers)
        .await
        .unwrap()
    else {
        panic!("expected a confirmed job failure");
    };
    assert_eq!(error.message(), "rejected [REDACTED]");
    assert_eq!(error.http_status(), Some(422));
    assert_eq!(
        error.response_body().unwrap().bytes(),
        b"\xffprefix [REDACTED]"
    );
    assert_eq!(calls.validate.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 1);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
    assert_eq!(calls.poll.load(Relaxed), 1);
    assert_eq!(calls.poll_headers.load(Relaxed), 1);
}

fn clone_request() -> VoiceCloneRequest {
    VoiceCloneRequest::new(vec![
        VoiceSample::new(rath::audio::generation::AudioData::Bytes {
            mime_type: "audio/wav".into(),
            data: vec![1, 2, 3],
        })
        .with_transcript("reference words"),
    ])
}

impl VoiceCloneBackend for Studio {
    fn supports_webhook_url(&self) -> bool {
        self.0.webhook.fetch_add(1, Relaxed);
        true
    }

    fn submit(
        &self,
        _: &VoiceCloneRequest,
    ) -> impl Future<Output = Result<Submission<Voice>, RathError>> + Send {
        self.0.submit.fetch_add(1, Relaxed);
        async { Ok(Submission::Complete(Voice::id("studio", "direct"))) }
    }

    /// Carry only the reference words into the receipt for a queued clone.
    fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &HeaderMap,
    ) -> impl Future<Output = Result<Submission<Voice>, RathError>> + Send {
        self.0.submit_headers.fetch_add(1, Relaxed);
        async move {
            assert!(headers["x-work"].is_sensitive());
            Ok(Submission::Queued(job(JobOperation::VoiceClone {
                transcript: request.samples[0].transcript.clone(),
                voice_id: None,
            })))
        }
    }

    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        self.0.poll.fetch_add(1, Relaxed);
        assert!(
            matches!(&receipt.operation, JobOperation::VoiceClone { transcript: Some(words), .. } if words == "reference words")
        );
        Ok(JobStatus::Succeeded(Voice::id("studio", "queued")))
    }
}

/// Callback errors precede the default backend's rejection of either explicit noise setting.
#[tokio::test]
async fn cloning_preserves_callback_precedence_and_processing_opt_in() {
    let calls = Arc::new(Calls::default());
    let client = VoiceCloneClient::from_backend(Studio(calls.clone()));
    for enabled in [false, true] {
        let request = clone_request()
            .with_settings(VoiceCloneSettings::default().with_noise_reduction(enabled));
        let error = client.submit(&request).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
        assert!(error.message().contains("noise reduction"));
        let invalid = request.with_webhook_url("http://invalid.example".into());
        let error = client
            .with_provider_header("X-Work", "secret")
            .unwrap()
            .submit(&invalid)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("webhook_url"));
    }
    assert_eq!(calls.webhook.load(Relaxed), 2);
    assert_eq!(calls.submit.load(Relaxed), 0);
    assert_eq!(calls.submit_headers.load(Relaxed), 0);
}

/// Omitted processing preserves direct identities and restored jobs retain their transcript.
#[tokio::test]
async fn cloning_reopens_scoped_voices_without_header_fallback() {
    let calls = Arc::new(Calls::default());
    let client = VoiceCloneClient::from_backend(Studio(calls.clone()));
    let request = clone_request();
    let Submission::Complete(voice) = client.submit(&request).await.unwrap() else {
        panic!("expected an immediate identity");
    };
    assert_eq!(voice, Voice::id("studio", "direct"));
    let queued = request.with_webhook_url("https://example.test/done".into());
    let Submission::Queued(receipt) = client
        .with_provider_header("X-Work", "submit-secret")
        .unwrap()
        .submit(&queued)
        .await
        .unwrap()
    else {
        panic!("expected a voice receipt");
    };
    let saved = serde_json::to_string(&receipt).unwrap();
    assert!(!saved.contains("submit-secret"));
    drop(client);
    let client = VoiceCloneClient::from_backend(Studio(calls.clone()));
    let restored = serde_json::from_str(&saved).unwrap();
    let error = client
        .with_provider_header("X-Work", "poll-secret")
        .unwrap()
        .poll(&restored)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    assert_eq!(calls.poll.load(Relaxed), 0);
    let JobStatus::Succeeded(voice) = VoiceCloneBackend::poll(&client, &restored).await.unwrap()
    else {
        panic!("expected a completed identity");
    };
    assert_eq!(voice, Voice::id("studio", "queued"));
    assert_eq!(calls.webhook.load(Relaxed), 1);
    assert_eq!(calls.submit.load(Relaxed), 1);
    assert_eq!(calls.submit_headers.load(Relaxed), 1);
    assert_eq!(calls.poll.load(Relaxed), 1);
}
