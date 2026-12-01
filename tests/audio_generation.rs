use rath::{JobOperation, JobReceipt, JobStatus, audio::generation::AudioResponse};

use rath::audio::music::{MusicBackend, MusicClient, MusicOptions, MusicRequest};
use rath::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::{ModelUrl, Provider, RathError};

struct Fake;
impl SoundBackend for Fake {
    async fn submit(&self, _: &SoundRequest) -> Result<JobReceipt, RathError> {
        Ok(JobReceipt::new(
            "sound".into(),
            Provider::External("audio-test".into()),
            "sound-model".into(),
            JobOperation::Sound,
        ))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl MusicBackend for Fake {
    async fn submit(&self, _: &MusicRequest) -> Result<JobReceipt, RathError> {
        Ok(JobReceipt::new(
            "music".into(),
            Provider::External("audio-test".into()),
            "music-model".into(),
            JobOperation::Music,
        ))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl ProviderFactory for Fake {
    async fn sound(&self, _: &ModelUrl, _: SoundOptions) -> Result<SoundClient, RathError> {
        Ok(SoundClient::from_backend(Fake))
    }
    async fn music(&self, _: &ModelUrl, _: MusicOptions) -> Result<MusicClient, RathError> {
        Ok(MusicClient::from_backend(Fake))
    }
}

/// External factories route both capabilities and clients outlive their registry.
#[tokio::test]
async fn external_audio_factory() {
    let registry = ProviderRegistry::new()
        .register("audio-test", Fake)
        .unwrap();
    let sound = registry
        .sound("audio-test:///sound-model", SoundOptions::default())
        .await
        .unwrap();
    let music = registry
        .music("audio-test:///music-model", MusicOptions::default())
        .await
        .unwrap();
    drop(registry);
    let s = sound
        .submit(&SoundRequest::new("rain".into()))
        .await
        .unwrap();
    let m = music
        .submit(&MusicRequest::new("jazz".into()))
        .await
        .unwrap();
    assert_eq!(s.id, "sound");
    assert_eq!(m.id, "music");
    assert!(matches!(
        sound.poll(&s).await.unwrap(),
        JobStatus::Running { .. }
    ));
    assert!(matches!(
        music.poll(&m).await.unwrap(),
        JobStatus::Running { .. }
    ));
}
