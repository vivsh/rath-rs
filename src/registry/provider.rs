use super::ProviderFactory;
use crate::audio::music::{MusicClient, MusicOptions};
use crate::audio::sound::{SoundClient, SoundOptions};
use crate::audio::stt::{SttClient, SttOptions};
use crate::audio::tts::{TtsClient, TtsOptions};
use crate::audio::voice_clone::{VoiceCloneClient, VoiceCloneOptions};
use crate::audio::voice_design::{VoiceDesignClient, VoiceDesignOptions};
use crate::embeddings::{EmbeddingClient, EmbeddingOptions};
use crate::images::{ImageClient, ImageOptions};
use crate::llm::{LlmClient, LlmOptions};
use crate::video::{VideoClient, VideoOptions};
use crate::{ModelUrl, Provider, RathError};

/// Stateless construction through Rath's built-in provider dispatch.
/// Decorators can call `create` directly without consulting the registry again.
pub struct BuiltinProviderFactory;

impl ProviderFactory<LlmOptions> for BuiltinProviderFactory {
    type Client = LlmClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
        let options = super::prepare::llm(url, options)?;
        crate::providers::create_llm_client(url, options)
    }
}

impl ProviderFactory<EmbeddingOptions> for BuiltinProviderFactory {
    type Client = EmbeddingClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    /// Validate typed setup before a local loader can touch the filesystem or start a worker.
    async fn create(
        &self,
        url: &ModelUrl,
        options: EmbeddingOptions,
    ) -> Result<EmbeddingClient, RathError> {
        validate_options(url, options.provider_config.as_ref())?;
        if let Some(setup) = &options.fastembed {
            setup.validate()?;
        }
        crate::providers::create_embedding_client(url, options).await
    }
}

impl ProviderFactory<VoiceDesignOptions> for BuiltinProviderFactory {
    type Client = VoiceDesignClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    async fn create(
        &self,
        url: &ModelUrl,
        options: VoiceDesignOptions,
    ) -> Result<VoiceDesignClient, RathError> {
        validate_options(url, options.provider_config.as_ref())?;
        crate::providers::create_voice_design_client(url, options)
    }
}

impl ProviderFactory<VoiceCloneOptions> for BuiltinProviderFactory {
    type Client = VoiceCloneClient;
    const ACCEPTS_TRANSLATORS: bool = true;

    async fn create(
        &self,
        url: &ModelUrl,
        options: VoiceCloneOptions,
    ) -> Result<VoiceCloneClient, RathError> {
        validate_options(url, options.provider_config.as_ref())?;
        crate::providers::create_voice_clone_client(url, options)
    }
}

/// Recheck the final endpoint and native defaults when a decorator delegates directly.
fn validate_options(url: &ModelUrl, native: Option<&serde_json::Value>) -> Result<(), RathError> {
    super::url::validate_controls(url, false)?;
    crate::core::url::validate_endpoint(url)?;
    super::prepare::native(native)
}

/// Keeps the registration support check identical to the decorator forwarding check.
macro_rules! builtin_media {
    ($options:ident, $client:ident, $name:literal, $providers:pat, $create:ident $(, $wait:ident)?) => {
        impl $options {
            pub(super) fn supports_translation(provider: &Provider) -> bool {
                matches!(provider, $providers)
            }

            pub(super) fn unsupported_translation(provider: Provider) -> RathError {
                RathError::unsupported(provider, concat!(
                    $name, " translation. Register a factory with ACCEPTS_TRANSLATORS enabled via with_",
                    $name, "_factory before adding this translator"
                ))
            }
        }

        impl ProviderFactory<$options> for BuiltinProviderFactory {
            type Client = $client;
            const ACCEPTS_TRANSLATORS: bool = true;

            /// Validates the final options after any changes by a forwarding factory.
            async fn create(&self, url: &ModelUrl, options: $options) -> Result<$client, RathError> {
                validate_options(url, options.provider_config.as_ref())?;
                if options.translator.is_some() && !$options::supports_translation(url.provider()) {
                    return Err($options::unsupported_translation(url.provider().clone()));
                }
                crate::providers::$create(url, options)$(.$wait)?
            }
        }
    };
}

builtin_media!(
    ImageOptions,
    ImageClient,
    "image",
    Provider::Fal
        | Provider::OpenRouter
        | Provider::WaveSpeed
        | Provider::Krea
        | Provider::Replicate,
    create_image_client
);
builtin_media!(
    VideoOptions,
    VideoClient,
    "video",
    Provider::Fal
        | Provider::OpenRouter
        | Provider::WaveSpeed
        | Provider::Krea
        | Provider::Replicate,
    create_video_client,
    await
);
builtin_media!(
    TtsOptions,
    TtsClient,
    "tts",
    Provider::Fal | Provider::OpenRouter | Provider::WaveSpeed,
    create_speech_client,
    await
);
builtin_media!(
    SttOptions,
    SttClient,
    "stt",
    Provider::Fal | Provider::WaveSpeed | Provider::OpenRouter,
    create_transcription_client,
    await
);
builtin_media!(
    SoundOptions,
    SoundClient,
    "sound",
    Provider::Fal | Provider::OpenRouter | Provider::WaveSpeed,
    create_sound_client
);
builtin_media!(
    MusicOptions,
    MusicClient,
    "music",
    Provider::Fal | Provider::WaveSpeed,
    create_music_client
);
