use super::*;
use crate::Provider;
use crate::{JobOperation, JobReceipt, JobStatus, Submission, audio::generation::AudioResponse};

struct Fake;
impl SoundBackend for Fake {
    async fn submit(&self, _: &SoundRequest) -> Result<Submission<AudioResponse>, RathError> {
        Ok(Submission::Queued(JobReceipt::new(
            "fake".into(),
            Provider::Fal,
            "fixture".into(),
            JobOperation::Sound,
        )))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}

/// Concrete clients dispatch to independent injected backends.
#[tokio::test]
async fn injected_sound_backend() {
    let client = SoundClient::from_backend(Fake);
    let Submission::Queued(receipt) = client
        .submit(&SoundRequest::new("rain".into()))
        .await
        .unwrap()
    else {
        panic!("expected queued sound")
    };
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Running { .. }
    ));
}

/// Custom backends must opt into portable settings, while continuing to accept legacy requests.
#[tokio::test]
async fn custom_sound_backend_requires_portable_opt_in() {
    let client = SoundClient::from_backend(Fake);
    let request = SoundRequest::new("rain".into()).with_looped(true);
    client.validate(&request).unwrap();
    let request = request.with_settings(SoundSettings::default().with_duration_seconds(2.0));
    assert_eq!(
        client.validate(&request).unwrap_err().kind(),
        crate::ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client.submit(&request).await.unwrap_err().kind(),
        crate::ErrorKind::UnsupportedCapability
    );
}

/// Invalid target durations fail before model dispatch and nonfinite values cannot silently become null on save.
#[test]
fn invalid_portable_sound_durations() {
    let client = SoundClient::from_backend(Fake);
    for seconds in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        let request = SoundRequest::new("wind".into())
            .with_settings(SoundSettings::default().with_duration_seconds(seconds));
        assert_eq!(
            client.validate(&request).unwrap_err().kind(),
            crate::ErrorKind::Validation
        );
        if !seconds.is_finite() {
            assert!(serde_json::to_value(&request).is_err());
        }
    }
}
