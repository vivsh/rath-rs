use super::*;
use crate::Provider;
use crate::{JobOperation, JobReceipt, JobStatus, audio::generation::AudioResponse};

struct Fake;
impl SoundBackend for Fake {
    async fn submit(&self, _: &SoundRequest) -> Result<JobReceipt, RathError> {
        Ok(JobReceipt::new(
            "fake".into(),
            Provider::Fal,
            "fixture".into(),
            JobOperation::Sound,
        ))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}

/// Concrete clients dispatch to independent injected backends.
#[tokio::test]
async fn injected_sound_backend() {
    let client = SoundClient::from_backend(Fake);
    let receipt = client
        .submit(&SoundRequest::new("rain".into()))
        .await
        .unwrap();
    assert!(matches!(
        client.poll(&receipt).await.unwrap(),
        JobStatus::Running { .. }
    ));
}
