use crate::audio::{
    music::MusicTranslator, sound::SoundTranslator, speech::SpeechTranslator, stt::SttTranslator,
};
use crate::images::ImageTranslator;
use crate::video::VideoTranslator;
use crate::{ErrorKind, RathError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Type of client a model binding supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Capability {
    Llm,
    Embeddings,
    Image,
    Video,
    Speech,
    Transcription,
    Sound,
    Music,
    VoiceDesign,
    VoiceClone,
}

/// Reusable typed translator data, independent of model identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "capability", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TranslatorDefinition {
    Llm(crate::llm::LlmTranslator),
    Embeddings(crate::embeddings::EmbeddingTranslator),
    Image(ImageTranslator),
    Video(VideoTranslator),
    Speech(SpeechTranslator),
    Transcription(SttTranslator),
    Sound(SoundTranslator),
    Music(MusicTranslator),
    /// Selects a reusable verified protocol profile.
    Preset(Box<super::ProtocolBinding>),
}

macro_rules! definitions {
    ($($kind:ident($ty:ty)),* $(,)?) => {
        $(impl From<$ty> for TranslatorDefinition {
            fn from(value: $ty) -> Self { Self::$kind(value) }
        })*
        impl TranslatorDefinition {
            /// Capability served by this mapping.
            pub fn capability(&self) -> Capability {
                match self { $(Self::$kind(_) => Capability::$kind,)* Self::Preset(binding) => binding.preset.capability(), }
            }
        }
    };
}
definitions!(
    Llm(crate::llm::LlmTranslator),
    Embeddings(crate::embeddings::EmbeddingTranslator),
    Image(ImageTranslator),
    Video(VideoTranslator),
    Speech(SpeechTranslator),
    Transcription(SttTranslator),
    Sound(SoundTranslator),
    Music(MusicTranslator)
);

/// A concrete model and the named mappings that it supports.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    url: String,
    #[serde(default)]
    translators: Vec<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    metadata: Map<String, Value>,
}
impl From<super::ProtocolBinding> for TranslatorDefinition {
    fn from(binding: super::ProtocolBinding) -> Self {
        Self::Preset(Box::new(binding))
    }
}
impl TranslatorDefinition {
    /// Selects a reusable profile without model-specific parameters.
    pub fn preset(preset: super::ProtocolPreset) -> Self {
        Self::Preset(Box::new(super::ProtocolBinding::new(preset)))
    }
}

impl ModelEntry {
    /// Constructs a model locator; the catalogue checks its mappings on registration.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            translators: vec![],
            metadata: Map::new(),
        }
    }
    /// Associates a named translator from the enclosing catalogue.
    pub fn with_translator(mut self, name: impl Into<String>) -> Self {
        self.translators.push(name.into());
        self
    }
    /// Associates application-owned descriptive metadata.
    pub fn with_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.metadata = metadata;
        self
    }
    /// The bare model locator.
    pub fn url(&self) -> &str {
        &self.url
    }
    /// Named mappings in this catalogue.
    pub fn translators(&self) -> &[String] {
        &self.translators
    }
    /// Optional descriptive annotations, ignored by execution.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }
}

/// A narrowly defined, serializable model-family predicate.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelGuard {
    /// Match a literal initial part of a model name.
    Prefix(String),
    /// Match a numeric major/minor version below the supplied pair.
    VersionBefore {
        optional_prefix: Option<String>,
        major: u32,
        minor: u32,
    },
    /// Match the part before an optional model tag.
    NameBeforeTag(String),
    /// Compare the native identifier without ASCII case distinctions.
    EqualsIgnoreAsciiCase(String),
}
impl ModelGuard {
    pub(crate) fn matches(&self, model: &str) -> bool {
        match self {
            Self::Prefix(prefix) => model.starts_with(prefix),
            Self::EqualsIgnoreAsciiCase(name) => model.eq_ignore_ascii_case(name),
            Self::NameBeforeTag(name) => model.split(':').next() == Some(name.as_str()),
            Self::VersionBefore {
                optional_prefix,
                major,
                minor,
            } => {
                let model = optional_prefix
                    .as_deref()
                    .and_then(|prefix| model.strip_prefix(prefix))
                    .unwrap_or(model);
                let version = model.split('-').next().unwrap_or(model);
                let mut parts = version.split('.');
                let Some(m) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
                    return false;
                };
                let n = parts
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                (m, n) < (*major, *minor)
            }
        }
    }
}

/// Associates a named mapping with a URL pattern and optional family guard.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogRule {
    pattern: String,
    translator: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guard: Option<ModelGuard>,
}
impl CatalogRule {
    /// Creates an unguarded pattern binding.
    pub fn new(pattern: impl Into<String>, translator: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            translator: translator.into(),
            guard: None,
        }
    }
    /// Restricts the pattern with a declarative family guard.
    pub fn with_guard(mut self, guard: ModelGuard) -> Self {
        self.guard = Some(guard);
        self
    }
    /// Pattern used by the registry.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }
    /// Mapping name in this catalogue.
    pub fn translator(&self) -> &str {
        &self.translator
    }
    /// Optional family guard.
    pub fn guard(&self) -> Option<&ModelGuard> {
        self.guard.as_ref()
    }
}

/// Versioned model and reusable translator declarations; no provider connections are retained.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCatalog {
    schema_version: u32,
    #[serde(default, deserialize_with = "unique_definitions")]
    translators: BTreeMap<String, TranslatorDefinition>,
    #[serde(default)]
    models: Vec<ModelEntry>,
    #[serde(default)]
    rules: Vec<CatalogRule>,
}

fn invalid(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

fn unique_definitions<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, TranslatorDefinition>, D::Error> {
    struct Visitor;
    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = BTreeMap<String, TranslatorDefinition>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "uniquely named translators")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut access: M,
        ) -> Result<Self::Value, M::Error> {
            let mut map = BTreeMap::new();
            while let Some((name, value)) = access.next_entry::<String, TranslatorDefinition>()? {
                if map.insert(name.clone(), value).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate translator '{name}'"
                    )));
                }
            }
            Ok(map)
        }
    }
    d.deserialize_map(Visitor)
}

impl Default for ModelCatalog {
    fn default() -> Self {
        Self::new()
    }
}
impl ModelCatalog {
    /// Empty schema-version-one catalogue.
    pub fn new() -> Self {
        Self {
            schema_version: 1,
            translators: BTreeMap::new(),
            models: vec![],
            rules: vec![],
        }
    }
    /// Loads and validates external JSON without resolving credentials or opening clients.
    pub fn from_json(json: &str) -> Result<Self, RathError> {
        let catalog: Self = serde_json::from_str(json).map_err(|cause| {
            invalid("invalid model catalogue JSON")
                .with_source(RathError::from_native_error(ErrorKind::Validation, &cause))
        })?;
        catalog.validate()?;
        Ok(catalog)
    }
    /// Adds a reusable named mapping; duplicate names are errors.
    pub fn with_translator(
        mut self,
        name: impl Into<String>,
        mapping: impl Into<TranslatorDefinition>,
    ) -> Result<Self, RathError> {
        let name = name.into();
        if name.trim().is_empty() || self.translators.contains_key(&name) {
            return Err(invalid(format!("empty or duplicate translator '{name}'")));
        }
        let mapping = mapping.into();
        if let TranslatorDefinition::Preset(binding) = &mapping {
            binding.validate()?;
        }
        self.translators.insert(name, mapping);
        Ok(self)
    }
    /// Adds an exact model binding, checked against existing catalogue entries.
    pub fn with_model(mut self, entry: ModelEntry) -> Result<Self, RathError> {
        self.models.push(entry);
        self.validate()?;
        Ok(self)
    }
    /// Adds a family rule, checking its references and locator grammar.
    pub fn with_rule(mut self, rule: CatalogRule) -> Result<Self, RathError> {
        self.rules.push(rule);
        self.validate()?;
        Ok(self)
    }
    /// Enumerates declared concrete models for a capability; wildcard rules are not enumerated.
    pub fn models(&self, capability: Capability) -> impl Iterator<Item = &ModelEntry> {
        self.models.iter().filter(move |entry| {
            entry.translators.iter().any(|name| {
                self.translators
                    .get(name)
                    .is_some_and(|t| t.capability() == capability)
            })
        })
    }
    #[cfg(feature = "builtin-catalog")]
    pub(super) fn from_presets(bindings: &[(&str, super::ProtocolPreset)]) -> Self {
        let mut catalog = Self::new();
        for (url, preset) in bindings {
            let name = preset.key().to_owned();
            catalog.translators.insert(
                name.clone(),
                TranslatorDefinition::from(super::builtin::binding(*preset)),
            );
            catalog
                .models
                .push(ModelEntry::new(*url).with_translator(name));
        }
        catalog
    }
    #[cfg(feature = "builtin-catalog")]
    pub(super) fn builtin_models<T: Into<TranslatorDefinition>>(
        &mut self,
        selection: Option<(&crate::Provider, &str)>,
        name: &str,
        definition: impl FnOnce() -> T,
        urls: &[&str],
    ) {
        let matches = |url: &&str| {
            selection.is_none_or(|(selected_provider, selected_model)| {
                crate::registry::catalogue_pattern(url).is_ok_and(|(provider, path)| {
                    &provider == selected_provider
                        && super::canonical_model(&provider, path) == selected_model
                })
            })
        };
        if !urls.iter().any(matches) {
            return;
        }
        self.translators.insert(name.into(), definition().into());
        self.models.extend(
            urls.iter()
                .filter(|url| matches(url))
                .map(|url| ModelEntry::new(*url).with_translator(name)),
        );
    }
    #[cfg(feature = "builtin-catalog")]
    pub(super) fn builtin_rule<T: Into<TranslatorDefinition>>(
        &mut self,
        selection: Option<(&crate::Provider, &str)>,
        name: &str,
        definition: impl FnOnce() -> T,
        rule: CatalogRule,
    ) {
        if let Some((selected_provider, selected_model)) = selection
            && !crate::registry::catalogue_pattern(rule.pattern()).is_ok_and(|(provider, path)| {
                &provider == selected_provider
                    && crate::registry::translation::matches(
                        super::canonical_model(&provider, path),
                        selected_model,
                    )
                    && rule
                        .guard()
                        .is_none_or(|guard| guard.matches(selected_model))
            })
        {
            return;
        }
        self.translators.insert(name.into(), definition().into());
        self.rules.push(rule);
    }
    /// The named translator definitions in this catalogue.
    pub fn definitions(&self) -> &BTreeMap<String, TranslatorDefinition> {
        &self.translators
    }
    /// All declared exact models, including models with several capabilities.
    pub fn entries(&self) -> &[ModelEntry] {
        &self.models
    }
    /// All declared model family rules.
    pub fn rules(&self) -> &[CatalogRule] {
        &self.rules
    }
    pub(crate) fn validate(&self) -> Result<(), RathError> {
        if self.schema_version != 1 {
            return Err(invalid(format!(
                "unsupported model catalogue schema version {}",
                self.schema_version
            )));
        }
        if self.translators.keys().any(|name| name.trim().is_empty()) {
            return Err(invalid("empty catalogue translator name"));
        }
        for mapping in self.translators.values() {
            if let TranslatorDefinition::Preset(binding) = mapping {
                binding.validate()?;
            }
        }
        let mut keys = BTreeSet::new();
        for entry in &self.models {
            let (provider, path) = crate::registry::catalogue_pattern(&entry.url)?;
            if crate::local_models::is_local_provider(&provider) {
                return Err(invalid(
                    "local model locators are selected directly through local_models",
                ));
            }
            if path.contains("**") || entry.translators.is_empty() {
                return Err(invalid(
                    "catalogue model requires an exact locator and at least one translator",
                ));
            }
            for name in &entry.translators {
                let definition = self.translators.get(name).ok_or_else(|| {
                    invalid(format!("unknown translator '{name}' for {}", entry.url))
                })?;
                if !keys.insert((
                    provider.as_str().to_owned(),
                    super::canonical_model(&provider, path).to_owned(),
                    definition.capability(),
                )) {
                    return Err(invalid(format!(
                        "duplicate catalogue model capability for {}",
                        entry.url
                    )));
                }
            }
        }
        let mut rules = BTreeSet::new();
        for rule in &self.rules {
            let (provider, path) = crate::registry::catalogue_pattern(&rule.pattern)?;
            if crate::local_models::is_local_provider(&provider) {
                return Err(invalid(
                    "local model locators are selected directly through local_models",
                ));
            }
            let definition = self.translators.get(&rule.translator).ok_or_else(|| {
                invalid(format!(
                    "unknown translator '{}' for {}",
                    rule.translator, rule.pattern
                ))
            })?;
            if !rules.insert((
                provider.as_str().to_owned(),
                path.to_owned(),
                definition.capability(),
                rule.guard.clone(),
            )) {
                return Err(invalid("duplicate catalogue family rule"));
            }
        }
        Ok(())
    }
}
