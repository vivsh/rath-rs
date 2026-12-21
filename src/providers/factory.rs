use super::{anthropic, elevenlabs, fal, gemini, ollama, openai, openrouter, queued_media};
use crate::audio::music::{MusicClient, MusicOptions};
use crate::audio::sound::{SoundClient, SoundOptions};
use crate::audio::stt::{SttClient, SttOptions};
use crate::audio::tts::{TtsClient, TtsOptions};
use crate::audio::voice_clone::{VoiceCloneClient, VoiceCloneOptions};
use crate::audio::voice_design::{VoiceDesignClient, VoiceDesignOptions};
use crate::core::{ModelUrl, Provider};
use crate::embeddings::{EmbeddingClient, EmbeddingOptions};
use crate::images::{ImageClient, ImageOptions};
use crate::llm::{LlmClient, LlmOptions, RathError};
use crate::video::{VideoClient, VideoOptions};

/// Constructs an independent voice-design adapter without invoking generation.
pub(crate) fn create_voice_design_client(
    url: &ModelUrl,
    options: VoiceDesignOptions,
) -> Result<VoiceDesignClient, RathError> {
    match url.provider {
        Provider::Fal => fal::new_voice_design_client(url, options),
        Provider::ElevenLabs => elevenlabs::new_design(url, options),
        _ => Err(RathError::unsupported(url.provider.clone(), "voice design")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Constructs an independent cloning adapter without creating any voice resources.
pub(crate) fn create_voice_clone_client(
    url: &ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    match url.provider {
        Provider::Fal => fal::new_voice_clone_client(url, options),
        Provider::WaveSpeed => queued_media::clone_voice(url, options),
        Provider::ElevenLabs => elevenlabs::new_clone(url, options),
        _ => Err(RathError::unsupported(
            url.provider.clone(),
            "voice cloning",
        )),
    }
    .map_err(|error| construction_error(error, url))
}

/// Selects a supported LLM adapter using the configured model URL and options.
pub(crate) fn create_llm_client(
    url: &ModelUrl,
    options: LlmOptions,
) -> Result<LlmClient, RathError> {
    match url.provider {
        Provider::Gemini => gemini::new_client(url, options),
        Provider::OpenAi => openai::new_client(url, options),
        Provider::OpenRouter => openrouter::new_client(url, options),
        Provider::Anthropic => anthropic::new_client(url, options),
        Provider::Ollama => ollama::new_client(url, options),
        _ => Err(RathError::unsupported(url.provider.clone(), "llm")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Dispatches to the local session loader or a remote embedding backend without inference.
pub(crate) async fn create_embedding_client(
    url: &ModelUrl,
    options: EmbeddingOptions,
) -> Result<EmbeddingClient, RathError> {
    match url.provider {
        Provider::FastEmbed => return super::local_embeddings(url, options).await,
        Provider::Gemini => gemini::new_embedding_client(url, options),
        Provider::OpenAi => openai::new_embedding_client(url, options),
        Provider::Ollama => ollama::new_embedding_client(url, options),
        _ => Err(RathError::unsupported(url.provider.clone(), "embeddings")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Selects a supported image adapter or returns an unsupported capability error.
pub(crate) fn create_image_client(
    url: &ModelUrl,
    options: ImageOptions,
) -> Result<ImageClient, RathError> {
    match url.provider {
        Provider::Gemini => gemini::new_image_client(url, options),
        Provider::Fal => fal::new_image_client(url, options),
        Provider::OpenRouter => openrouter::new_image_client(url, options),
        Provider::WaveSpeed | Provider::Krea | Provider::Replicate => {
            queued_media::image(url, options)
        }
        _ => Err(RathError::unsupported(url.provider.clone(), "image")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Constructs a local speech model on a blocking worker or a remote speech client.
pub(crate) async fn create_speech_client(
    url: &ModelUrl,
    options: TtsOptions,
) -> Result<TtsClient, RathError> {
    if url.provider == Provider::Sherpa {
        #[cfg(feature = "local-speech")]
        return super::local_speech::speech(url, options)
            .await
            .map_err(|e| construction_error(e, url));
        #[cfg(not(feature = "local-speech"))]
        return Err(RathError::unsupported(
            Provider::Sherpa,
            "local speech; enable local-speech",
        ));
    }
    if options.model_dir.is_some() {
        return Err(RathError::unsupported(
            url.provider.clone(),
            "local model directory",
        ));
    }
    create_tts_client(url, options)
}

/// Selects a supported speech synthesis adapter or returns an unsupported capability error.
pub(crate) fn create_tts_client(
    url: &ModelUrl,
    options: TtsOptions,
) -> Result<TtsClient, RathError> {
    match url.provider {
        Provider::Gemini => gemini::new_tts_client(url, options),
        Provider::OpenAi => openai::new_tts_client(url, options),
        Provider::Fal => fal::new_tts_client(url, options),
        Provider::ElevenLabs => elevenlabs::new_tts(url, options),
        Provider::OpenRouter => openrouter::new_tts_client(url, options),
        Provider::WaveSpeed => queued_media::speech(url, options),
        _ => Err(RathError::unsupported(
            url.provider.clone(),
            "text-to-speech",
        )),
    }
    .map_err(|error| construction_error(error, url))
}

/// Constructs a model-bound sound adapter without generating audio.
pub(crate) fn create_sound_client(
    url: &ModelUrl,
    options: SoundOptions,
) -> Result<SoundClient, RathError> {
    match url.provider {
        Provider::Fal => fal::generation::new_sound(url, options),
        Provider::OpenRouter => openrouter::new_sound_client(url, options),
        Provider::WaveSpeed => queued_media::sound(url, options),
        _ => Err(RathError::unsupported(url.provider.clone(), "sound")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Constructs a model-bound music adapter without generating audio.
pub(crate) fn create_music_client(
    url: &ModelUrl,
    options: MusicOptions,
) -> Result<MusicClient, RathError> {
    match url.provider {
        Provider::Fal => fal::generation::new_music(url, options),
        Provider::WaveSpeed => queued_media::music(url, options),
        _ => Err(RathError::unsupported(url.provider.clone(), "music")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Constructs the local Whisper client or a remote transcription client.
pub(crate) async fn create_transcription_client(
    url: &ModelUrl,
    options: SttOptions,
) -> Result<SttClient, RathError> {
    if url.provider == Provider::Whisper {
        #[cfg(feature = "local-speech")]
        return super::local_speech::transcription(url, options)
            .await
            .map_err(|e| construction_error(e, url));
        #[cfg(not(feature = "local-speech"))]
        return Err(RathError::unsupported(
            Provider::Whisper,
            "local transcription; enable local-speech",
        ));
    }
    if options.model_dir.is_some() {
        return Err(RathError::unsupported(
            url.provider.clone(),
            "local model directory",
        ));
    }
    create_stt_client(url, options)
}

/// Selects a supported speech transcription adapter or returns an unsupported capability error.
pub(crate) fn create_stt_client(
    url: &ModelUrl,
    options: SttOptions,
) -> Result<SttClient, RathError> {
    match url.provider {
        Provider::Gemini => gemini::new_stt_client(url, options),
        Provider::OpenAi => openai::new_stt_client(url, options),
        Provider::Fal => fal::new_stt_client(url, options),
        Provider::WaveSpeed => queued_media::stt(url, options),
        Provider::OpenRouter => openrouter::new_stt_client(url, options),
        _ => Err(RathError::unsupported(
            url.provider.clone(),
            "speech-to-text",
        )),
    }
    .map_err(|error| construction_error(error, url))
}

/// Selects a supported video adapter or returns an unsupported capability error.
pub(crate) async fn create_video_client(
    url: &ModelUrl,
    options: VideoOptions,
) -> Result<VideoClient, RathError> {
    match url.provider {
        Provider::Gemini => gemini::new_video_client(url, options),
        Provider::Fal => crate::registry::ProviderFactory::create(&fal::Fal, url, options).await,
        Provider::OpenRouter => openrouter::new_video_client(url, options),
        Provider::WaveSpeed | Provider::Krea | Provider::Replicate => {
            queued_media::video(url, options)
        }
        _ => Err(RathError::unsupported(url.provider.clone(), "video")),
    }
    .map_err(|error| construction_error(error, url))
}

/// Adds construction context and sanitizes operation-local credentials at the common factory boundary.
fn construction_error(error: RathError, url: &ModelUrl) -> RathError {
    let env = match url.provider {
        Provider::Gemini => "GEMINI_API_KEY",
        Provider::OpenAi => "OPENAI_API_KEY",
        Provider::OpenRouter => "OPENROUTER_API_KEY",
        Provider::Anthropic => "ANTHROPIC_API_KEY",
        Provider::Ollama => "OLLAMA_API_KEY",
        Provider::Fal => "FAL_KEY",
        Provider::WaveSpeed => "WAVESPEED_API_KEY",
        Provider::Krea => "KREA_API_KEY",
        Provider::Replicate => "REPLICATE_API_TOKEN",
        Provider::ElevenLabs => "ELEVENLABS_API_KEY",
        Provider::Onnx
        | Provider::FastEmbed
        | Provider::Sherpa
        | Provider::Whisper
        | Provider::External(_) => {
            return error
                .with_context(url.provider.clone(), "client construction")
                .sanitized(&url.api_key.as_deref().into_iter().collect::<Vec<_>>());
        }
    };
    let fallback = std::env::var(env).ok();
    let secrets: Vec<_> = url
        .api_key
        .as_deref()
        .or(fallback.as_deref())
        .into_iter()
        .collect();
    error
        .with_context(url.provider.clone(), "client construction")
        .sanitized(&secrets)
}
