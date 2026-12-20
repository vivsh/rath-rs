use super::erased::{ErasedFactory, Factories};
use super::translation::{self, ImageMapping, Mappings, Translator};
use super::{BuiltinProviderFactory, ProviderFactory, url};
use crate::audio::music::{MusicClient, MusicOptions, MusicRequest};
use crate::audio::sound::{SoundClient, SoundOptions, SoundRequest};
use crate::audio::stt::{SttClient, SttOptions, SttRequest};
use crate::audio::tts::{TtsClient, TtsOptions, TtsRequest};
use crate::audio::voice_clone::{VoiceCloneClient, VoiceCloneOptions};
use crate::audio::voice_design::{VoiceDesignClient, VoiceDesignOptions};
use crate::embeddings::{EmbeddingClient, EmbeddingOptions};
use crate::images::{ImageClient, ImageOptions, ImagePlan};
use crate::llm::{LlmClient, LlmOptions};
use crate::video::{VideoClient, VideoOptions, VideoRequest};
#[cfg(feature = "local-pose")]
use crate::vision::{BodyPoseDetector, BodyPoseOptions, HeadPoseEstimator, HeadPoseOptions};
#[cfg(feature = "local-face-detection")]
use crate::vision::{FaceDetectionOptions, FaceDetector};
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Generates type-checked registration for a single options/client pair.
macro_rules! factory_method {
    ($kind:ident, $bind:ident, $options:ident, $client:ident, $name:literal) => {
        #[doc = concat!("Binds one ", $name, " factory. Duplicate bindings and reserved external schemes are errors.")]
        pub fn $bind(
            mut self,
            provider: Provider,
            factory: impl ProviderFactory<$options, Client = $client> + 'static,
        ) -> Result<Self, RathError> {
            let scheme = provider.as_str();
            if !url::valid_registration_provider(&provider)
            {
                return Err(RathError::new(
                    ErrorKind::Validation, concat!("invalid or reserved external ", $name, " provider"),
                ));
            }
            if self.$kind.contains_key(scheme) {
                return Err(RathError::new(
                    ErrorKind::Validation, format!("duplicate {} factory for {scheme}", $name),
                ));
            }
            self.$kind.insert(scheme.into(), Box::new(factory));
            Ok(self)
        }
    };
}

/// Keeps the six typed registration pairs identical, including guarded overlap rules.
macro_rules! media_methods {
    ($plain:ident, $guarded:ident, $register:ident, $rules:ident,
     [$($bound:tt)+], $operation:literal, $kind:ident, $bind:ident, $options:ident, $client:ident) => {
        factory_method!($kind, $bind, $options, $client, $operation);

        #[doc = concat!("Opens the ", $operation, " client. Rejection or ambiguous translation is final.")]
        pub async fn $kind(
            &self,
            raw: &str,
            mut options: $options,
        ) -> Result<$client, RathError> {
            let url = self.model_url(raw, false)?;
            super::prepare::native(options.provider_config.as_ref())?;
            let factory = self.factory(&self.$kind, &url, $operation)?;
            options.translator = translation::select(&self.$rules, &url, stringify!($kind))
                .map_err(|error| construction_error(error, &url))?;
            if options.translator.is_some() && !factory.accepts_translators() {
                return Err(construction_error(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    concat!("selected ", stringify!($kind), " factory does not accept translators"),
                ), &url));
            }
            factory.create(&url, options).await.map_err(|error| construction_error(error, &url))
        }

        #[doc = concat!("Registers a mapping for ", $operation, " using a bare URL with at most one whole `**` segment.")]
        /// Invalid patterns, unsupported providers and overlapping unguarded rules fail here.
        pub fn $plain(
            self,
            pattern: &str,
            translator: impl $($bound)+ + 'static,
        ) -> Result<Self, RathError> {
            self.$register(pattern, None, translator)
        }

        #[doc = concat!("Narrows the ", $operation, " URL pattern with a predicate on the model ID.")]
        /// Only matching paths invoke the predicate. Multiple matches fail when opening the client.
        pub fn $guarded(
            self,
            pattern: &str,
            predicate: impl Fn(&str) -> bool + Send + Sync + 'static,
            translator: impl $($bound)+ + 'static,
        ) -> Result<Self, RathError> {
            self.$register(pattern, Some(Box::new(predicate)), translator)
        }

        /// Checks support for the provider before retaining a mapping.
        fn $register(
            mut self,
            pattern: &str,
            predicate: Option<translation::Predicate>,
            translator: impl $($bound)+ + 'static,
        ) -> Result<Self, RathError> {
            let (provider, path) = url::pattern(pattern)?;
            if !$options::supports_translation(&provider)
                && !self.$kind.get(provider.as_str()).is_some_and(|f| f.accepts_translators())
            {
                return Err($options::unsupported_translation(provider));
            }
            translation::register(
                &mut self.$rules, &provider, path, predicate, Arc::new(translator), stringify!($kind),
            )?;
            Ok(self)
        }
    };
}

/// Vision clients share registry selection and never implicitly provision models.
#[cfg(any(feature = "local-face-detection", feature = "local-pose"))]
macro_rules! vision_methods {
    ($kind:ident, $bind:ident, $options:ident, $client:ident, $name:literal) => {
        factory_method!($kind, $bind, $options, $client, $name);

        #[doc = concat!("Opens a ", $name, " client. Unknown models and invalid files fail during construction.")]
        pub async fn $kind(&self, raw: &str, options: $options) -> Result<$client, RathError> {
            let url = self.model_url(raw, false)?;
            self.factory(&self.$kind, &url, $name)?
                .create(&url, options)
                .await
                .map_err(|error| vision_error(error, &url))
        }
    };
}

/// Application-owned factories. Returned clients own their execution dependencies.
#[derive(Default)]
pub struct ProviderRegistry {
    pub(super) builtins: bool,
    pub(super) billing: BTreeMap<String, Box<dyn super::billing::ErasedBilling>>,
    pub(super) media_uploads: BTreeMap<String, Box<dyn super::media_upload::ErasedMediaUpload>>,
    #[cfg(feature = "local-pose")]
    body_pose: Factories<BodyPoseOptions, BodyPoseDetector>,
    #[cfg(feature = "local-pose")]
    head_pose: Factories<HeadPoseOptions, HeadPoseEstimator>,
    #[cfg(feature = "local-face-detection")]
    face_detection: Factories<FaceDetectionOptions, FaceDetector>,
    llm: Factories<LlmOptions, LlmClient>,
    embeddings: Factories<EmbeddingOptions, EmbeddingClient>,
    voice_design: Factories<VoiceDesignOptions, VoiceDesignClient>,
    voice_clone: Factories<VoiceCloneOptions, VoiceCloneClient>,
    pub(super) webhook_bindings: BTreeMap<String, Box<dyn super::webhook::ErasedWebhookVerifier>>,
    image: Factories<ImageOptions, ImageClient>,
    video: Factories<VideoOptions, VideoClient>,
    tts: Factories<TtsOptions, TtsClient>,
    stt: Factories<SttOptions, SttClient>,
    sound: Factories<SoundOptions, SoundClient>,
    music: Factories<MusicOptions, MusicClient>,
    video_translators: Mappings<dyn Translator<VideoRequest>>,
    image_translators: Mappings<ImageMapping>,
    tts_translators: Mappings<dyn Translator<TtsRequest>>,
    stt_translators: Mappings<dyn Translator<SttRequest>>,
    sound_translators: Mappings<dyn Translator<SoundRequest>>,
    music_translators: Mappings<dyn Translator<MusicRequest>>,
    compatible_models: BTreeMap<String, BTreeMap<String, String>>,
}
impl ProviderRegistry {
    /// Starts empty. Explicit capability factories can enable individual providers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables built-in capabilities wherever no explicit factory is bound.
    pub fn with_builtins() -> Self {
        Self {
            builtins: true,
            ..Self::default()
        }
    }

    /// Declares that a remote built-in model uses the contract of another model from that provider.
    ///
    /// Pass bare model locators. Supply credentials, base URL and other options when opening the
    /// target model. Registration performs no I/O. Duplicate targets, self references and chains
    /// are rejected. The chosen client checks the reference contract when it is constructed.
    pub fn with_compatible_model(
        mut self,
        model_url: &str,
        reference_url: &str,
    ) -> Result<Self, RathError> {
        let target = compatibility_locator(model_url)?;
        let reference = compatibility_locator(reference_url)?;
        if target.provider != reference.provider {
            return Err(compatibility_error(
                "model and reference must use the same provider",
            ));
        }
        let target_model = compatibility_key(&target);
        let reference_model = compatibility_key(&reference);
        let models = self
            .compatible_models
            .entry(target.provider.as_str().into())
            .or_default();
        if target_model == reference_model
            || models.contains_key(reference_model)
            || models.values().any(|model| model == target_model)
        {
            return Err(compatibility_error(
                "model compatibility must reference a model directly",
            ));
        }
        if models.contains_key(target_model) {
            return Err(compatibility_error(
                "model compatibility is already declared",
            ));
        }
        models.insert(target_model.into(), reference_model.into());
        Ok(self)
    }

    /// Preserves all target options and attaches only the declared reference model.
    fn model_url(&self, raw: &str, llm: bool) -> Result<ModelUrl, RathError> {
        let mut url = url::parse_for(raw, llm)?;
        url.compatibility_model = self
            .compatible_models
            .get(url.provider.as_str())
            .and_then(|models| models.get(compatibility_key(&url)))
            .cloned();
        Ok(url)
    }

    factory_method!(llm, with_llm_factory, LlmOptions, LlmClient, "llm");

    /// Opens an LLM after applying URL precedence. Validation or factory errors are final.
    pub async fn llm(&self, raw: &str, options: LlmOptions) -> Result<LlmClient, RathError> {
        let url = self.model_url(raw, true)?;
        let options = super::prepare::llm(&url, options)?;
        self.factory(&self.llm, &url, "llm")?
            .create(&url, options)
            .await
            .map_err(|e| construction_error(e, &url))
    }
    factory_method!(
        embeddings,
        with_embeddings_factory,
        EmbeddingOptions,
        EmbeddingClient,
        "embeddings"
    );

    /// Opens an embedding client. Invalid settings and local session failures are returned.
    pub async fn embeddings(
        &self,
        raw: &str,
        options: EmbeddingOptions,
    ) -> Result<EmbeddingClient, RathError> {
        let url = self.model_url(raw, false)?;
        super::prepare::native(options.provider_config.as_ref())?;
        self.factory(&self.embeddings, &url, "embeddings")?
            .create(&url, options)
            .await
            .map_err(|e| construction_error(e, &url))
    }

    media_methods!(
        with_image_translator,
        with_image_translator_if,
        register_image_translator,
        image_translators,
        [for<'a> Translator<ImagePlan<'a>>],
        "image",
        image,
        with_image_factory,
        ImageOptions,
        ImageClient
    );
    media_methods!(
        with_video_translator,
        with_video_translator_if,
        register_video_translator,
        video_translators,
        [Translator<VideoRequest>],
        "video",
        video,
        with_video_factory,
        VideoOptions,
        VideoClient
    );
    media_methods!(
        with_tts_translator,
        with_tts_translator_if,
        register_tts_translator,
        tts_translators,
        [Translator<TtsRequest>],
        "text-to-speech",
        tts,
        with_tts_factory,
        TtsOptions,
        TtsClient
    );
    /// Opens a speech synthesis or conversion client.
    pub async fn speech(&self, raw: &str, options: TtsOptions) -> Result<TtsClient, RathError> {
        self.tts(raw, options).await
    }

    /// Registers a speech mapping using the same rules as the legacy TTS name.
    pub fn with_speech_translator(
        self,
        pattern: &str,
        translator: impl Translator<TtsRequest> + 'static,
    ) -> Result<Self, RathError> {
        self.with_tts_translator(pattern, translator)
    }

    /// Registers a speech mapping guarded by the actual model ID.
    pub fn with_speech_translator_if(
        self,
        pattern: &str,
        predicate: impl Fn(&str) -> bool + Send + Sync + 'static,
        translator: impl Translator<TtsRequest> + 'static,
    ) -> Result<Self, RathError> {
        self.with_tts_translator_if(pattern, predicate, translator)
    }

    /// Binds a speech factory, sharing legacy TTS registrations.
    pub fn with_speech_factory(
        self,
        provider: Provider,
        factory: impl ProviderFactory<TtsOptions, Client = TtsClient> + 'static,
    ) -> Result<Self, RathError> {
        self.with_tts_factory(provider, factory)
    }

    media_methods!(
        with_stt_translator,
        with_stt_translator_if,
        register_stt_translator,
        stt_translators,
        [Translator<SttRequest>],
        "speech-to-text",
        stt,
        with_stt_factory,
        SttOptions,
        SttClient
    );
    media_methods!(
        with_sound_translator,
        with_sound_translator_if,
        register_sound_translator,
        sound_translators,
        [Translator<SoundRequest>],
        "sound",
        sound,
        with_sound_factory,
        SoundOptions,
        SoundClient
    );
    media_methods!(
        with_music_translator,
        with_music_translator_if,
        register_music_translator,
        music_translators,
        [Translator<MusicRequest>],
        "music",
        music,
        with_music_factory,
        MusicOptions,
        MusicClient
    );
    factory_method!(
        voice_design,
        with_voice_design_factory,
        VoiceDesignOptions,
        VoiceDesignClient,
        "voice design"
    );

    /// Opens a voice design client without creating a preview. Factory errors are final.
    pub async fn voice_design(
        &self,
        raw: &str,
        options: VoiceDesignOptions,
    ) -> Result<VoiceDesignClient, RathError> {
        let url = self.model_url(raw, false)?;
        super::prepare::native(options.provider_config.as_ref())?;
        self.factory(&self.voice_design, &url, "voice design")?
            .create(&url, options)
            .await
            .map_err(|e| construction_error(e, &url))
    }
    factory_method!(
        voice_clone,
        with_voice_clone_factory,
        VoiceCloneOptions,
        VoiceCloneClient,
        "voice cloning"
    );

    /// Opens a voice cloning client without registering a voice. Factory errors are final.
    pub async fn voice_clone(
        &self,
        raw: &str,
        options: VoiceCloneOptions,
    ) -> Result<VoiceCloneClient, RathError> {
        let url = self.model_url(raw, false)?;
        super::prepare::native(options.provider_config.as_ref())?;
        self.factory(&self.voice_clone, &url, "voice cloning")?
            .create(&url, options)
            .await
            .map_err(|e| construction_error(e, &url))
    }

    #[cfg(feature = "local-face-detection")]
    vision_methods!(
        face_detection,
        with_face_detection_factory,
        FaceDetectionOptions,
        FaceDetector,
        "face detection"
    );

    #[cfg(feature = "local-pose")]
    vision_methods!(
        head_pose,
        with_head_pose_factory,
        HeadPoseOptions,
        HeadPoseEstimator,
        "head pose"
    );
    #[cfg(feature = "local-pose")]
    vision_methods!(
        body_pose,
        with_body_pose_factory,
        BodyPoseOptions,
        BodyPoseDetector,
        "body pose"
    );

    /// Selects the exact binding or an enabled built-in without retaining a second factory table.
    fn factory<'a, O: 'static, C>(
        &self,
        bindings: &'a Factories<O, C>,
        url: &ModelUrl,
        capability: &'static str,
    ) -> Result<&'a dyn ErasedFactory<O, C>, RathError>
    where
        BuiltinProviderFactory: ProviderFactory<O, Client = C>,
    {
        if let Some(factory) = bindings.get(url.provider().as_str()) {
            return Ok(factory.as_ref());
        }
        if self.builtins && !matches!(url.provider(), Provider::External(_)) {
            return Ok(&BuiltinProviderFactory);
        }
        Err(RathError::new(
            ErrorKind::UnsupportedCapability,
            format!(
                "provider '{}' is not enabled or registered for {capability}",
                url.provider().as_str()
            ),
        )
        .with_context(url.provider().clone(), "client construction")
        .with_source(RathError::unsupported(url.provider().clone(), capability)))
    }
}

/// Keep model-load operations and their local evidence visible without unpacking a wrapper.
#[cfg(any(feature = "local-face-detection", feature = "local-pose"))]
fn vision_error(error: RathError, url: &ModelUrl) -> RathError {
    if url.provider == Provider::Onnx && error.local_media().is_some() {
        return error;
    }
    construction_error(error, url)
}

fn construction_error(error: RathError, url: &ModelUrl) -> RathError {
    error
        .with_context(url.provider.clone(), "client construction")
        .sanitized(&url.api_key.as_deref().into_iter().collect::<Vec<_>>())
}

/// Checks compatibility declarations without resolving credentials or accepting path escapes.
fn compatibility_locator(raw: &str) -> Result<ModelUrl, RathError> {
    if raw.contains(['?', '#']) {
        return Err(compatibility_error(
            "model compatibility requires bare locators",
        ));
    }
    let url = ModelUrl::parse(raw).map_err(|_| compatibility_error("invalid model locator"))?;
    if matches!(url.provider, Provider::FastEmbed | Provider::Onnx) {
        return Err(RathError::unsupported(
            url.provider,
            "remote model compatibility",
        ));
    }
    if !valid_model_path(&url) {
        return Err(compatibility_error("invalid model path for compatibility"));
    }
    Ok(url)
}

/// Accepts only provider model identifiers without path escapes or dot segments.
pub(super) fn valid_model_path(url: &ModelUrl) -> bool {
    url::valid_path(&url.provider, compatibility_key(url))
}

/// Gemini accepts an optional resource prefix for the same model identity.
fn compatibility_key(url: &ModelUrl) -> &str {
    if url.provider == crate::Provider::Gemini {
        url.model.strip_prefix("models/").unwrap_or(&url.model)
    } else {
        &url.model
    }
}

fn compatibility_error(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}
#[cfg(test)]
#[path = "tests/routing.rs"]
mod tests;
