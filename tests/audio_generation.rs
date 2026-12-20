use rath::{JobOperation, JobReceipt, JobStatus, Submission, audio::generation::AudioResponse};

use rath::audio::music::{MusicBackend, MusicClient, MusicOptions, MusicRequest};
use rath::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use rath::registry::{ProviderFactory, ProviderRegistry};
use rath::{ModelUrl, Provider, RathError};

struct Fake;
impl SoundBackend for Fake {
    async fn submit(&self, _: &SoundRequest) -> Result<Submission<AudioResponse>, RathError> {
        Ok(Submission::Queued(JobReceipt::new(
            "sound".into(),
            Provider::External("audio-test".into()),
            "sound-model".into(),
            JobOperation::Sound,
        )))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl MusicBackend for Fake {
    async fn submit(&self, _: &MusicRequest) -> Result<Submission<AudioResponse>, RathError> {
        Ok(Submission::Queued(JobReceipt::new(
            "music".into(),
            Provider::External("audio-test".into()),
            "music-model".into(),
            JobOperation::Music { count: None },
        )))
    }
    async fn poll(&self, _: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        Ok(JobStatus::Running { retry_after: None })
    }
}
impl ProviderFactory<SoundOptions> for Fake {
    type Client = SoundClient;
    async fn create(&self, _: &ModelUrl, _: SoundOptions) -> Result<SoundClient, RathError> {
        Ok(SoundClient::from_backend(Fake))
    }
}

impl ProviderFactory<MusicOptions> for Fake {
    type Client = MusicClient;
    async fn create(&self, _: &ModelUrl, _: MusicOptions) -> Result<MusicClient, RathError> {
        Ok(MusicClient::from_backend(Fake))
    }
}

/// External factories route both capabilities and clients outlive their registry.
#[tokio::test]
async fn external_audio_factory() {
    let registry = ProviderRegistry::new()
        .with_music_factory(rath::Provider::External("audio-test".into()), Fake)
        .unwrap()
        .with_sound_factory(rath::Provider::External("audio-test".into()), Fake)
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
    let Submission::Queued(s) = sound
        .submit(&SoundRequest::new("rain".into()))
        .await
        .unwrap()
    else {
        panic!("expected queued sound")
    };
    let Submission::Queued(m) = music
        .submit(&MusicRequest::new("jazz".into()))
        .await
        .unwrap()
    else {
        panic!("expected queued music")
    };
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

/// A legacy backend receives ordinary calls, and its default header hook refuses annotated calls.
#[tokio::test]
async fn legacy_backend_requires_header_opt_in() {
    let client = MusicClient::from_backend(Fake);
    let request = MusicRequest::new("jazz".into());
    assert_eq!(
        client
            .with_provider_header("X-Work", "42")
            .unwrap()
            .submit(&request)
            .await
            .unwrap_err()
            .kind(),
        rath::ErrorKind::UnsupportedCapability
    );
    assert!(
        matches!(client.submit(&request).await.unwrap(), Submission::Queued(job) if job.id == "music")
    );
}

/// Existing custom backends opt out of callbacks by default and still accept ordinary submissions.
#[tokio::test]
async fn legacy_backend_requires_webhook_opt_in() {
    let client = MusicClient::from_backend(Fake);
    let request = MusicRequest::new("jazz".into());
    let callback = request
        .clone()
        .with_webhook_url("https://hooks.example/job".into());
    assert_eq!(
        client.submit(&callback).await.unwrap_err().kind(),
        rath::ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        client
            .with_provider_header("X-Work", "42")
            .unwrap()
            .submit(&callback)
            .await
            .unwrap_err()
            .kind(),
        rath::ErrorKind::UnsupportedCapability
    );
    assert!(
        matches!(client.submit(&request).await.unwrap(), Submission::Queued(job) if job.id == "music")
    );
}
