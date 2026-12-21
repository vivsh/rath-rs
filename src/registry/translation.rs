//! Application and built-in mappings from typed requests to model inputs.
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, fmt, sync::Arc};

/// Writes model inputs without I/O. Both preflight and submission may invoke the mapper.
/// Reject unsupported settings or roles. Transport, callbacks and decoding stay provider-owned.
pub trait Translator<R>: Send + Sync {
    /// Shared voice identity namespace declared by a speech mapping.
    fn voice_scope(&self) -> Option<&str> {
        None
    }
    /// Explicit file result projection, when the model declares a compatible layout.
    fn file_result(&self) -> Option<&super::FileResult> {
        None
    }
    /// Explicit response projection for a compatible transcript envelope.
    fn text_result(&self) -> Option<&super::TextResult> {
        None
    }
    /// Maps this request into the checked fields, or fails before dispatch.
    fn translate(
        &self,
        model: &str,
        request: &R,
        fields: &mut InputFields,
    ) -> Result<(), RathError>;
}

impl<R, F> Translator<R> for F
where
    F: Fn(&str, &R, &mut InputFields) -> Result<(), RathError> + Send + Sync,
{
    fn translate(
        &self,
        model: &str,
        request: &R,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        self(model, request, fields)
    }
}

impl<R> fmt::Debug for dyn Translator<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Translator")
    }
}

pub(crate) type Selection<R> = Option<Arc<dyn Translator<R>>>;
pub(crate) type ImageMapping = dyn for<'a> Translator<crate::images::ImagePlan<'a>>;
pub(super) type Predicate = Box<dyn Fn(&str) -> bool + Send + Sync>;
/// Selection priority; catalogue entries can be deliberately replaced by later loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RuleSource {
    Explicit,
    CatalogueExact,
    CatalogueFamily(Option<crate::catalog::ModelGuard>),
}
impl RuleSource {
    fn priority(&self) -> u8 {
        match self {
            Self::Explicit => 3,
            Self::CatalogueExact => 2,
            Self::CatalogueFamily(_) => 1,
        }
    }
}
pub(super) struct Rule<T> {
    path: String,
    predicate: Option<Predicate>,
    translator: T,
    source: RuleSource,
}
pub(super) type Mappings<T> = BTreeMap<String, Vec<Rule<T>>>;

/// Splits a validated path into the literal segments on either side of its wildcard.
fn wildcard(path: &str) -> Option<(&str, &str)> {
    let (head, tail) = path.split_once("**")?;
    Some((head.trim_end_matches('/'), tail.trim_start_matches('/')))
}

fn starts_with(path: &str, head: &str) -> bool {
    head.is_empty() || path == head || path.strip_prefix(head).is_some_and(|s| s.starts_with('/'))
}

fn ends_with(path: &str, tail: &str) -> bool {
    tail.is_empty() || path == tail || path.strip_suffix(tail).is_some_and(|s| s.ends_with('/'))
}

/// A wildcard consumes zero or more whole segments. Prefix and suffix cannot reuse a segment.
pub(crate) fn matches(pattern: &str, model: &str) -> bool {
    let Some((head, tail)) = wildcard(pattern) else {
        return model == pattern;
    };
    let boundary = usize::from(!head.is_empty() && !tail.is_empty());
    !model.is_empty()
        && model.len() >= head.len() + tail.len() + boundary
        && starts_with(model, head)
        && ends_with(model, tail)
}

/// Finds a concrete intersection without enumerating models. Compatible literal ends
/// can always be concatenated because both wildcards admit arbitrary intermediate paths.
pub(super) fn intersection(a: &str, b: &str) -> Option<String> {
    let Some((ah, at)) = wildcard(a) else {
        return matches(b, a).then(|| a.to_owned());
    };
    let Some((bh, bt)) = wildcard(b) else {
        return matches(a, b).then(|| b.to_owned());
    };
    let head = if ah.len() >= bh.len() { ah } else { bh };
    let tail = if at.len() >= bt.len() { at } else { bt };
    if !starts_with(head, ah)
        || !starts_with(head, bh)
        || !ends_with(tail, at)
        || !ends_with(tail, bt)
    {
        return None;
    }
    let sample = match (head, tail) {
        ("", "") => "model".to_owned(),
        ("", path) | (path, "") => path.to_owned(),
        _ => format!("{head}/{tail}"),
    };
    (matches(a, &sample) && matches(b, &sample)).then_some(sample)
}

/// Rejects unconditional overlaps before publishing a rule. Never probe arbitrary guards.
pub(super) fn register<T>(
    registrations: &mut Mappings<T>,
    provider: &Provider,
    path: &str,
    predicate: Option<Predicate>,
    translator: T,
    capability: &str,
) -> Result<(), RathError> {
    register_rule(
        registrations,
        provider,
        path,
        predicate,
        translator,
        capability,
        RuleSource::Explicit,
    )
}

pub(super) fn register_rule<T>(
    registrations: &mut Mappings<T>,
    provider: &Provider,
    path: &str,
    predicate: Option<Predicate>,
    translator: T,
    capability: &str,
    source: RuleSource,
) -> Result<(), RathError> {
    let scheme = provider.as_str();
    let entries = registrations.entry(scheme.into()).or_default();
    if source != RuleSource::Explicit
        && let Some(existing) = entries
            .iter_mut()
            .find(|r| r.path == path && r.source == source)
    {
        existing.translator = translator;
        existing.predicate = predicate;
        return Ok(());
    }
    if predicate.is_none() {
        for existing in entries
            .iter()
            .filter(|r| r.predicate.is_none() && r.source.priority() == source.priority())
        {
            if let Some(sample) = intersection(&existing.path, path)
                && super::url::valid_path(provider, &sample)
            {
                return Err(RathError::new(
                    ErrorKind::Validation,
                    format!(
                        "ambiguous {capability} translator for {scheme}:///{sample}: {scheme}:///{} overlaps {scheme}:///{path}",
                        existing.path
                    ),
                ));
            }
        }
    }
    entries.push(Rule {
        path: path.into(),
        predicate,
        translator,
        source,
    });
    Ok(())
}

/// Evaluates scoped guards once at construction and rejects ambiguous or conflicting contracts.
pub(super) fn select<T: Clone>(
    registrations: &Mappings<T>,
    url: &ModelUrl,
    capability: &str,
) -> Result<Option<T>, RathError> {
    let scheme = url.provider().as_str();
    let Some(entries) = registrations.get(scheme) else {
        return Ok(None);
    };
    for priority in (1..=3).rev() {
        let model = if priority == 3 {
            url.model()
        } else {
            crate::catalog::canonical_model(url.provider(), url.model())
        };
        let mut scoped = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.source.priority() == priority && matches(&entry.path, model))
            .peekable();
        // Unrelated entries cannot narrow the locator grammar.
        if scoped.peek().is_none() {
            continue;
        }
        if !(if priority == 3 {
            super::routing::valid_model_path(url)
        } else {
            super::url::valid_path(url.provider(), model)
        }) {
            return Err(RathError::new(
                ErrorKind::Validation,
                "invalid translator model path",
            ));
        }
        let mut matching =
            scoped.filter(|(_, entry)| entry.predicate.as_ref().is_none_or(|guard| guard(model)));
        let Some((first, selected)) = matching.next() else {
            continue;
        };
        if let Some((second, other)) = matching.next() {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!(
                    "multiple {capability} translators match {scheme}:///{model}: #{} {scheme}:///{} and #{} {scheme}:///{}",
                    first + 1,
                    selected.path,
                    second + 1,
                    other.path
                ),
            ));
        }
        return Ok(Some(selected.translator.clone()));
    }
    Ok(None)
}

/// Per-request model inputs. Native overrides take precedence over defaults.
/// A translator must explicitly consume a native value before replacing it.
/// A native field in either layer conflicts with a typed assignment to that field.
#[derive(Default)]
pub struct InputFields {
    native: Map<String, Value>,
    shadowed_native: Map<String, Value>,
    mapped: Map<String, Value>,
    nested: Vec<(super::FieldPath, Value)>,
    validation_only: bool,
}

impl InputFields {
    /// Validates and combines client defaults and per-call native controls.
    pub fn new(defaults: Option<&Value>, overrides: Option<&Value>) -> Result<Self, RathError> {
        let mut fields = Self::default();
        for config in [defaults, overrides].into_iter().flatten() {
            super::prepare::native(Some(config))?;
            if let Some(values) = config.as_object() {
                for (key, value) in values {
                    if let Some(previous) = fields.native.insert(key.clone(), value.clone()) {
                        fields.shadowed_native.insert(key.clone(), previous);
                    }
                }
            }
        }
        Ok(fields)
    }

    /// Borrows a native control after applying request overrides.
    pub fn get_native(&self, key: &str) -> Option<&Value> {
        self.native.get(key)
    }

    /// Consumes the effective value and its displaced default for explicit normalization or replacement.
    pub fn take_native(&mut self, key: &str) -> Option<Value> {
        self.shadowed_native.remove(key);
        self.native.remove(key)
    }

    /// Writes one field, refusing empty names, native collisions and duplicate roles.
    pub fn insert(&mut self, key: &str, value: Value) -> Result<(), RathError> {
        if key.trim().is_empty()
            || self.native.contains_key(key)
            || self.mapped.contains_key(key)
            || self
                .nested
                .iter()
                .any(|(path, _)| path.segments.first().is_some_and(|root| root == key))
        {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("empty or conflicting translated input field '{key}'"),
            ));
        }
        self.mapped.insert(key.into(), value);
        Ok(())
    }

    /// Writes a literal or nested object field without replacing native values or mapped siblings.
    pub fn insert_path(&mut self, path: &super::FieldPath, value: Value) -> Result<(), RathError> {
        let segments = &path.segments;
        if segments.is_empty() || segments.iter().any(|part| part.trim().is_empty()) {
            return Err(super::mapping::invalid("empty translated input path"));
        }
        if segments.len() == 1 {
            return self.insert(&segments[0], value);
        }
        let conflict = || {
            super::mapping::invalid(format!(
                "conflicting translated input path '{}'",
                segments.join(".")
            ))
        };
        if self.mapped.contains_key(&segments[0])
            || self.nested.iter().any(|(other, _)| {
                segments.starts_with(&other.segments) || other.segments.starts_with(segments)
            })
        {
            return Err(conflict());
        }
        if self.conflicts_with_native(path) {
            return Err(conflict());
        }
        self.nested.push((path.clone(), value));
        Ok(())
    }

    pub(crate) fn native_path(&self, path: &super::FieldPath) -> Option<&Value> {
        let (root, rest) = path.segments.split_first()?;
        let mut value = self.native.get(root)?;
        for part in rest {
            value = value.get(part)?;
        }
        Some(value)
    }

    /// Checks both native layers, even if the request replaced the containing object.
    pub(crate) fn conflicts_with_native(&self, path: &super::FieldPath) -> bool {
        fn conflicts(mut map: &Map<String, Value>, segments: &[String]) -> bool {
            for (index, part) in segments.iter().enumerate() {
                let Some(value) = map.get(part) else {
                    return false;
                };
                if index + 1 == segments.len() {
                    return true;
                }
                let Some(object) = value.as_object() else {
                    return true;
                };
                map = object;
            }
            false
        }
        conflicts(&self.native, &path.segments) || conflicts(&self.shadowed_native, &path.segments)
    }

    /// Checks transport ownership and returns the completed model arguments.
    pub fn finish(mut self) -> Result<Map<String, Value>, RathError> {
        self.native.append(&mut self.mapped);
        for (path, value) in self.nested {
            let mut map = &mut self.native;
            let Some((leaf, parents)) = path.segments.split_last() else {
                return Err(super::mapping::invalid("empty translated input path"));
            };
            for parent in parents {
                map = map
                    .entry(parent.clone())
                    .or_insert_with(|| Value::Object(Map::new()))
                    .as_object_mut()
                    .ok_or_else(|| {
                        super::mapping::invalid("expected object for translated input path")
                    })?;
            }
            if map.contains_key(leaf) {
                return Err(super::mapping::invalid("conflicting translated input path"));
            }
            map.insert(leaf.clone(), value);
        }
        validate_fields(&self.native)?;
        Ok(self.native)
    }

    /// A built-in mapper may omit payload encoding when its output will be discarded.
    pub(crate) fn validation_only(&self) -> bool {
        self.validation_only
    }

    pub(crate) fn native(&self) -> &Map<String, Value> {
        &self.native
    }

    /// Moves merged native inputs into provider-owned scratch for nested or legacy overrides.
    /// The mapper must return the resulting fields through the checked writer.
    pub(crate) fn take_inputs(&mut self) -> Map<String, Value> {
        self.shadowed_native.clear();
        std::mem::take(&mut self.native)
    }

    pub(crate) fn extend(&mut self, fields: Map<String, Value>) -> Result<(), RathError> {
        for (name, value) in fields {
            self.insert(&name, value)?;
        }
        Ok(())
    }
}

/// Runs the selected mapping on a fresh input object and enforces transport ownership.
#[cfg(test)]
pub(crate) fn fields<R>(
    translator: &(impl Translator<R> + ?Sized),
    model: &str,
    request: &R,
    defaults: Option<&Value>,
    overrides: Option<&Value>,
) -> Result<Map<String, Value>, RathError> {
    fields_with_mode(
        translator,
        crate::catalog::fixture_contract(model),
        request,
        defaults,
        overrides,
        false,
    )
}

/// Runs the same checked translation in preflight or payload mode without retaining any inputs.
pub(crate) fn fields_with_mode<R>(
    translator: &(impl Translator<R> + ?Sized),
    model: &str,
    request: &R,
    defaults: Option<&Value>,
    overrides: Option<&Value>,
    validation_only: bool,
) -> Result<Map<String, Value>, RathError> {
    let mut fields = InputFields::new(defaults, overrides)?;
    fields.validation_only = validation_only;
    translator.translate(model, request, &mut fields)?;
    fields.finish()
}

/// Keeps the transport envelope outside application-controlled input, including native overrides.
pub(crate) fn validate_fields(fields: &Map<String, Value>) -> Result<(), RathError> {
    for name in fields.keys() {
        if name.trim().is_empty()
            || matches!(
                name.to_ascii_lowercase().as_str(),
                "model"
                    | "url"
                    | "endpoint"
                    | "base_url"
                    | "api_key"
                    | "api_key_env"
                    | "authorization"
                    | "headers"
                    | "webhook"
                    | "webhook_url"
                    | "webhook_events_filter"
                    | "fal_webhook"
                    | "standard_webhook"
                    | "callback_url"
                    | "webhook_signing_secret_env"
                    | "enable_sync_mode"
                    | "enable_base64_output"
                    | "stream"
                    | "streaming"
            )
        {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("'{name}' is reserved by the provider transport"),
            ));
        }
    }
    Ok(())
}

/// Rejects unset mappings and collisions so a second role cannot overwrite a supplied field.
pub(crate) fn put(
    fields: &mut Map<String, Value>,
    name: Option<&str>,
    role: &str,
    value: Value,
) -> Result<(), RathError> {
    let key = name.ok_or_else(|| {
        RathError::new(
            ErrorKind::UnsupportedCapability,
            format!("translator does not support {role}"),
        )
    })?;
    if key.trim().is_empty() || fields.contains_key(key) {
        return Err(RathError::new(
            ErrorKind::Validation,
            format!("empty or duplicate translated field for {role}"),
        ));
    }
    fields.insert(key.into(), value);
    Ok(())
}

#[cfg(test)]
#[path = "tests/translation.rs"]
mod tests;

/// One selected model contract, either a typed mapper or a native provider profile.
pub(super) enum MediaBinding<T: ?Sized> {
    Translator(Arc<T>),
    Protocol(Arc<crate::catalog::ProtocolBinding>),
}
impl<T: ?Sized> Clone for MediaBinding<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Translator(mapping) => Self::Translator(Arc::clone(mapping)),
            Self::Protocol(binding) => Self::Protocol(Arc::clone(binding)),
        }
    }
}
impl<T: ?Sized> MediaBinding<T> {
    pub(super) fn preset(&self) -> Option<crate::catalog::ProtocolPreset> {
        match self {
            Self::Translator(_) => None,
            Self::Protocol(binding) => Some(binding.preset),
        }
    }
}
