use super::erased::{ErasedFactory, Factories};
use super::translation::{self, ImageMapping, Mappings, MediaBinding, Translator};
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
#[cfg(feature = "local-object-detection")]
use crate::vision::{ObjectDetectionOptions, ObjectDetector};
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
            let mut url = url::parse_for(raw, false)?;
            super::prepare::native(options.provider_config.as_ref())?;
            let factory = self.factory(&self.$kind, &url, $operation)?;
            let selected = translation::select(&self.$rules, &url, stringify!($kind))
                .map_err(|error| construction_error(error, &url))?;
            if selected.is_some() && !factory.accepts_translators() {
                return Err(construction_error(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    concat!("selected ", stringify!($kind), " factory does not accept translators"),
                ), &url));
            }
            options.translator = match selected {
                Some(MediaBinding::Translator(mapping)) => Some(mapping),
                Some(MediaBinding::Protocol(binding)) => {
                    url.protocol_binding = Some(binding);
                    None
                }
                None => None,
            };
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
                &mut self.$rules, &provider, path, predicate, MediaBinding::Translator(Arc::new(translator)), stringify!($kind),
            )?;
            Ok(self)
        }
    };
}

/// Vision clients share registry selection and never implicitly provision models.
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
macro_rules! vision_methods {
    ($kind:ident, $bind:ident, $options:ident, $client:ident, $name:literal) => {
        factory_method!($kind, $bind, $options, $client, $name);

        #[doc = concat!("Opens a ", $name, " client. Unknown models and invalid files fail during construction.")]
        pub async fn $kind(&self, raw: &str, options: $options) -> Result<$client, RathError> {
            let url = url::parse_for(raw, false)?;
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
    #[cfg(feature = "local-object-detection")]
    object_detection: Factories<ObjectDetectionOptions, ObjectDetector>,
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
    video_translators: Mappings<MediaBinding<dyn Translator<VideoRequest>>>,
    image_translators: Mappings<MediaBinding<ImageMapping>>,
    tts_translators: Mappings<MediaBinding<dyn Translator<TtsRequest>>>,
    stt_translators: Mappings<MediaBinding<dyn Translator<SttRequest>>>,
    sound_translators: Mappings<MediaBinding<dyn Translator<SoundRequest>>>,
    music_translators: Mappings<MediaBinding<dyn Translator<MusicRequest>>>,
    llm_translators: Mappings<Arc<crate::llm::LlmTranslator>>,
    embedding_translators: Mappings<Arc<crate::embeddings::EmbeddingTranslator>>,
    other_presets:
        BTreeMap<crate::catalog::Capability, Mappings<Arc<crate::catalog::ProtocolBinding>>>,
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

    pub(crate) fn standalone_for(raw: &str) -> Result<Self, RathError> {
        let registry = Self::with_builtins();
        #[cfg(feature = "builtin-catalog")]
        if raw
            .split_once(":///")
            .and_then(|(scheme, _)| crate::core::builtin(scheme))
            .is_some_and(|provider| crate::local_models::is_local_provider(&provider))
        {
            return Ok(registry);
        }
        #[cfg(feature = "builtin-catalog")]
        return registry.with_catalog(&crate::catalog::ModelCatalog::builtin_for(raw));
        #[cfg(not(feature = "builtin-catalog"))]
        {
            let _ = raw;
            Ok(registry)
        }
    }
    #[cfg(test)]
    pub(crate) fn standalone() -> Result<Self, RathError> {
        let registry = Self::with_builtins();
        #[cfg(feature = "builtin-catalog")]
        return registry.with_catalog(&crate::catalog::ModelCatalog::builtin());
        #[cfg(not(feature = "builtin-catalog"))]
        Ok(registry)
    }

    fn model_with_preset(
        &self,
        raw: &str,
        llm: bool,
        capability: crate::catalog::Capability,
    ) -> Result<ModelUrl, RathError> {
        let mut url = url::parse_for(raw, llm)?;
        if let Some(rules) = self.other_presets.get(&capability) {
            url.protocol_binding = translation::select(rules, &url, "model")?;
        }
        Ok(url)
    }

    fn register_catalogue_policy<T>(
        rules: &mut Mappings<Arc<T>>,
        catalog: &crate::catalog::ModelCatalog,
        name: &str,
        mapper: Arc<T>,
        capability: &str,
        supported: impl Fn(&Provider) -> bool,
    ) -> Result<(), RathError> {
        let mut register = |pattern: &str, guard: Option<crate::catalog::ModelGuard>, source| {
            let (provider, path) = url::pattern(pattern)?;
            if !supported(&provider) {
                return Err(RathError::unsupported(provider, capability));
            }
            let path = crate::catalog::canonical_model(&provider, path);
            let predicate = guard.map(|guard| {
                Box::new(move |model: &str| guard.matches(model)) as translation::Predicate
            });
            translation::register_rule(
                rules,
                &provider,
                path,
                predicate,
                Arc::clone(&mapper),
                capability,
                source,
            )
        };
        for entry in catalog
            .entries()
            .iter()
            .filter(|e| e.translators().iter().any(|n| n == name))
        {
            register(entry.url(), None, translation::RuleSource::CatalogueExact)?;
        }
        for rule in catalog.rules().iter().filter(|r| r.translator() == name) {
            register(
                rule.pattern(),
                rule.guard().cloned(),
                translation::RuleSource::CatalogueFamily(rule.guard().cloned()),
            )?;
        }
        Ok(())
    }

    /// Installs a validated catalogue. Later catalogue entries replace identical model bindings;
    /// explicit application translators take precedence over catalogue rules.
    pub fn with_catalog(
        mut self,
        catalog: &crate::catalog::ModelCatalog,
    ) -> Result<Self, RathError> {
        catalog.validate()?;
        use crate::catalog::TranslatorDefinition;
        // Definitions are compiled once and shared by every locator in this catalogue.
        for (name, definition) in catalog.definitions() {
            macro_rules! bind {
                ($mapping:expr, $options:ty, $factory:ident, $rules:ident, $capability:literal, $ty:ty) => {{
                    let mapper: MediaBinding<$ty> = $mapping;
                    let profile = mapper.preset();
                    let mut register = |pattern: &str,
                                        guard: Option<crate::catalog::ModelGuard>,
                                        source: translation::RuleSource|
                     -> Result<(), RathError> {
                        let (provider, path) = url::pattern(pattern)?;
                        let path = crate::catalog::canonical_model(&provider, path);
                        if let Some(preset) = profile {
                            if preset.provider() != provider {
                                return Err(RathError::unsupported(
                                    provider,
                                    "catalogue protocol profile",
                                ));
                            }
                        }
                        if !(self.builtins
                            && (profile.is_some() || <$options>::supports_translation(&provider)))
                            && !self
                                .$factory
                                .get(provider.as_str())
                                .is_some_and(|f| f.accepts_translators())
                        {
                            return Err(<$options>::unsupported_translation(provider));
                        }
                        let predicate = guard.map(|guard| {
                            Box::new(move |model: &str| guard.matches(model))
                                as translation::Predicate
                        });
                        translation::register_rule(
                            &mut self.$rules,
                            &provider,
                            path,
                            predicate,
                            mapper.clone(),
                            $capability,
                            source,
                        )
                    };
                    for entry in catalog
                        .entries()
                        .iter()
                        .filter(|e| e.translators().iter().any(|n| n == name))
                    {
                        register(entry.url(), None, translation::RuleSource::CatalogueExact)?;
                    }
                    for rule in catalog.rules().iter().filter(|r| r.translator() == name) {
                        register(
                            rule.pattern(),
                            rule.guard().cloned(),
                            translation::RuleSource::CatalogueFamily(rule.guard().cloned()),
                        )?;
                    }
                }};
            }
            match definition {
                TranslatorDefinition::Llm(mapping) => Self::register_catalogue_policy(
                    &mut self.llm_translators,
                    catalog,
                    name,
                    Arc::new(mapping.clone()),
                    "LLM",
                    |p| {
                        self.builtins
                            && matches!(
                                p,
                                Provider::Gemini
                                    | Provider::OpenAi
                                    | Provider::OpenRouter
                                    | Provider::Anthropic
                                    | Provider::Ollama
                            )
                            || self
                                .llm
                                .get(p.as_str())
                                .is_some_and(|f| f.accepts_translators())
                    },
                )?,
                TranslatorDefinition::Embeddings(mapping) => Self::register_catalogue_policy(
                    &mut self.embedding_translators,
                    catalog,
                    name,
                    Arc::new(mapping.clone()),
                    "embeddings",
                    |p| {
                        self.builtins
                            && matches!(
                                p,
                                Provider::Gemini
                                    | Provider::OpenAi
                                    | Provider::Ollama
                                    | Provider::FastEmbed
                            )
                            || self
                                .embeddings
                                .get(p.as_str())
                                .is_some_and(|f| f.accepts_translators())
                    },
                )?,
                TranslatorDefinition::Image(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    ImageOptions,
                    image,
                    image_translators,
                    "image",
                    ImageMapping
                ),
                TranslatorDefinition::Video(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    VideoOptions,
                    video,
                    video_translators,
                    "video",
                    dyn Translator<VideoRequest>
                ),
                TranslatorDefinition::Speech(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    TtsOptions,
                    tts,
                    tts_translators,
                    "tts",
                    dyn Translator<TtsRequest>
                ),
                TranslatorDefinition::Transcription(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    SttOptions,
                    stt,
                    stt_translators,
                    "stt",
                    dyn Translator<SttRequest>
                ),
                TranslatorDefinition::Sound(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    SoundOptions,
                    sound,
                    sound_translators,
                    "sound",
                    dyn Translator<SoundRequest>
                ),
                TranslatorDefinition::Music(mapping) => bind!(
                    MediaBinding::Translator(Arc::new(mapping.clone())),
                    MusicOptions,
                    music,
                    music_translators,
                    "music",
                    dyn Translator<MusicRequest>
                ),
                TranslatorDefinition::Preset(binding) => {
                    let preset = &binding.preset;
                    let binding = Arc::<crate::catalog::ProtocolBinding>::from(binding.clone());
                    use crate::catalog::Capability::*;
                    match preset.capability() {
                        Image => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            ImageOptions,
                            image,
                            image_translators,
                            "image",
                            ImageMapping
                        ),
                        Video => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            VideoOptions,
                            video,
                            video_translators,
                            "video",
                            dyn Translator<VideoRequest>
                        ),
                        Speech => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            TtsOptions,
                            tts,
                            tts_translators,
                            "tts",
                            dyn Translator<TtsRequest>
                        ),
                        Transcription => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            SttOptions,
                            stt,
                            stt_translators,
                            "stt",
                            dyn Translator<SttRequest>
                        ),
                        Sound => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            SoundOptions,
                            sound,
                            sound_translators,
                            "sound",
                            dyn Translator<SoundRequest>
                        ),
                        Music => bind!(
                            MediaBinding::Protocol(Arc::clone(&binding)),
                            MusicOptions,
                            music,
                            music_translators,
                            "music",
                            dyn Translator<MusicRequest>
                        ),
                        capability => {
                            let factory_enabled = match capability {
                                VoiceDesign => self
                                    .voice_design
                                    .get(preset.provider().as_str())
                                    .is_some_and(|f| f.accepts_translators()),
                                VoiceClone => self
                                    .voice_clone
                                    .get(preset.provider().as_str())
                                    .is_some_and(|f| f.accepts_translators()),
                                _ => false,
                            };
                            let builtin_available = matches!(capability, VoiceDesign | VoiceClone);
                            let enabled = (self.builtins && builtin_available) || factory_enabled;
                            let rules = self.other_presets.entry(capability).or_default();
                            let mut register =
                                |pattern: &str,
                                 guard: Option<crate::catalog::ModelGuard>,
                                 source|
                                 -> Result<(), RathError> {
                                    let (provider, path) = url::pattern(pattern)?;
                                    if preset.provider() != provider || !enabled {
                                        return Err(RathError::unsupported(
                                            provider,
                                            "catalogue protocol profile",
                                        ));
                                    }
                                    let path = crate::catalog::canonical_model(&provider, path);
                                    let predicate = guard.map(|guard| {
                                        Box::new(move |model: &str| guard.matches(model))
                                            as translation::Predicate
                                    });
                                    translation::register_rule(
                                        rules,
                                        &provider,
                                        path,
                                        predicate,
                                        Arc::clone(&binding),
                                        "model",
                                        source,
                                    )
                                };
                            for entry in catalog
                                .entries()
                                .iter()
                                .filter(|e| e.translators().iter().any(|n| n == name))
                            {
                                register(
                                    entry.url(),
                                    None,
                                    translation::RuleSource::CatalogueExact,
                                )?;
                            }
                            for rule in catalog.rules().iter().filter(|r| r.translator() == name) {
                                register(
                                    rule.pattern(),
                                    rule.guard().cloned(),
                                    translation::RuleSource::CatalogueFamily(rule.guard().cloned()),
                                )?;
                            }
                        }
                    }
                }
            }
        }
        Ok(self)
    }

    /// Registers a typed language model policy for a model URL pattern.
    pub fn with_llm_translator(
        mut self,
        pattern: &str,
        translator: crate::llm::LlmTranslator,
    ) -> Result<Self, RathError> {
        let (provider, path) = url::pattern(pattern)?;
        if !(self.builtins
            && matches!(
                provider,
                Provider::Gemini
                    | Provider::OpenAi
                    | Provider::OpenRouter
                    | Provider::Anthropic
                    | Provider::Ollama
            ))
            && !self
                .llm
                .get(provider.as_str())
                .is_some_and(|f| f.accepts_translators())
        {
            return Err(RathError::unsupported(provider, "LLM translation"));
        }
        translation::register(
            &mut self.llm_translators,
            &provider,
            path,
            None,
            Arc::new(translator),
            "LLM",
        )?;
        Ok(self)
    }

    /// Registers an explicit embedding task policy for a model URL pattern.
    pub fn with_embeddings_translator(
        mut self,
        pattern: &str,
        translator: crate::embeddings::EmbeddingTranslator,
    ) -> Result<Self, RathError> {
        let (provider, path) = url::pattern(pattern)?;
        if !(self.builtins
            && matches!(
                provider,
                Provider::Gemini | Provider::OpenAi | Provider::Ollama | Provider::FastEmbed
            ))
            && !self
                .embeddings
                .get(provider.as_str())
                .is_some_and(|f| f.accepts_translators())
        {
            return Err(RathError::unsupported(provider, "embedding translation"));
        }
        translation::register(
            &mut self.embedding_translators,
            &provider,
            path,
            None,
            Arc::new(translator),
            "embeddings",
        )?;
        Ok(self)
    }

    factory_method!(llm, with_llm_factory, LlmOptions, LlmClient, "llm");

    /// Opens an LLM after applying URL precedence. Validation or factory errors are final.
    pub async fn llm(&self, raw: &str, mut options: LlmOptions) -> Result<LlmClient, RathError> {
        let url = self.model_with_preset(raw, true, crate::catalog::Capability::Llm)?;
        options.translator = translation::select(&self.llm_translators, &url, "LLM")?;
        let factory = self.factory(&self.llm, &url, "llm")?;
        if options.translator.is_some() && !factory.accepts_translators() {
            return Err(RathError::unsupported(
                url.provider.clone(),
                "selected LLM factory does not accept translators",
            ));
        }
        let options = super::prepare::llm(&url, options)?;
        factory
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
        mut options: EmbeddingOptions,
    ) -> Result<EmbeddingClient, RathError> {
        let url = self.model_with_preset(raw, false, crate::catalog::Capability::Embeddings)?;
        super::prepare::native(options.provider_config.as_ref())?;
        let factory = self.factory(&self.embeddings, &url, "embeddings")?;
        options.translator = translation::select(&self.embedding_translators, &url, "embeddings")?;
        if options.translator.is_some() && !factory.accepts_translators() {
            return Err(RathError::unsupported(
                url.provider.clone(),
                "selected embedding factory does not accept translators",
            ));
        }
        factory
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
        let url = self.model_with_preset(raw, false, crate::catalog::Capability::VoiceDesign)?;
        super::prepare::native(options.provider_config.as_ref())?;
        self.profile_factory(&self.voice_design, &url, "voice design")?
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
        let url = self.model_with_preset(raw, false, crate::catalog::Capability::VoiceClone)?;
        super::prepare::native(options.provider_config.as_ref())?;
        self.profile_factory(&self.voice_clone, &url, "voice cloning")?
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

    #[cfg(feature = "local-object-detection")]
    vision_methods!(
        object_detection,
        with_object_detection_factory,
        ObjectDetectionOptions,
        ObjectDetector,
        "object detection"
    );

    fn profile_factory<'a, O: 'static, C>(
        &self,
        bindings: &'a Factories<O, C>,
        url: &ModelUrl,
        capability: &'static str,
    ) -> Result<&'a dyn ErasedFactory<O, C>, RathError>
    where
        BuiltinProviderFactory: ProviderFactory<O, Client = C>,
    {
        let factory = self.factory(bindings, url, capability)?;
        if url.protocol_binding().is_some() && !factory.accepts_translators() {
            return Err(construction_error(
                RathError::unsupported(
                    url.provider.clone(),
                    "selected factory does not accept catalogue profiles",
                ),
                url,
            ));
        }
        Ok(factory)
    }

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
#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection"
))]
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

/// Accepts only provider model identifiers without path escapes or dot segments.
pub(super) fn valid_model_path(url: &ModelUrl) -> bool {
    url::valid_path(
        &url.provider,
        crate::catalog::canonical_model(&url.provider, url.model()),
    )
}

#[cfg(test)]
#[path = "tests/routing.rs"]
mod tests;
