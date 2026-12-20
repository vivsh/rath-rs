use super::*;
use crate::Provider;
use crate::{JobOperation, JobReceipt, JobStatus, Submission, audio::generation::AudioResponse};

struct Fake;
impl MusicBackend for Fake {
    async fn submit(&self, _: &MusicRequest) -> Result<Submission<AudioResponse>, RathError> {
        Ok(Submission::Queued(JobReceipt::new(
            "fake".into(),
            Provider::Fal,
            "fixture".into(),
            JobOperation::Music { count: None },
        )))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}

/// Concrete clients dispatch to independent injected backends.
#[tokio::test]
async fn injected_music_backend() {
    let client = MusicClient::from_backend(Fake);
    let Submission::Queued(receipt) = client
        .submit(&MusicRequest::new("rain".into()))
        .await
        .unwrap()
    else {
        panic!("expected queued music")
    };
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Running { .. }
    ));
}

/// Existing custom backends accept legacy requests and reject unimplemented portable settings before dispatch.
#[tokio::test]
async fn portable_controls_require_custom_backend_support() {
    let client = MusicClient::from_backend(Fake);
    let request = MusicRequest::new("rain".into()).with_instrumental(true);
    client.validate(&request).unwrap();
    let request = request
        .with_settings(MusicSettings::default().with_duration(MusicDuration::TargetSeconds(12.0)));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        crate::ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client.submit(&request).await.unwrap_err().kind(),
        crate::ErrorKind::UnsupportedCapability
    );
}

/// Nonfinite durations cannot turn into a different setting when saved and restored.
#[test]
fn duration_serialization_rejects_nonfinite_seconds() {
    for seconds in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let request = MusicRequest::new("score".into()).with_settings(
            MusicSettings::default().with_duration(MusicDuration::TargetSeconds(seconds)),
        );
        assert!(serde_json::to_value(&request).is_err());
        assert_eq!(
            request.validate_settings().unwrap_err().kind(),
            crate::ErrorKind::Validation
        );
    }
}
