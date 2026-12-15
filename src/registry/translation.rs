//! Application and built-in mappings from typed requests to model inputs.
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, fmt, sync::Arc};

/// Writes model inputs without I/O. Both preflight and submission may invoke the mapper.
/// Reject unsupported settings or roles. Transport, callbacks and decoding stay provider-owned.
pub trait Translator<R>: Send + Sync {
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
pub(super) struct Rule<T: ?Sized> {
    path: String,
    predicate: Option<Predicate>,
    translator: Arc<T>,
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
pub(super) fn matches(pattern: &str, model: &str) -> bool {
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
pub(super) fn register<T: ?Sized>(
    registrations: &mut Mappings<T>,
    provider: &Provider,
    path: &str,
    predicate: Option<Predicate>,
    translator: Arc<T>,
    capability: &str,
) -> Result<(), RathError> {
    let scheme = provider.as_str();
    let entries = registrations.entry(scheme.into()).or_default();
    if predicate.is_none() {
        for existing in entries.iter().filter(|r| r.predicate.is_none()) {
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
    });
    Ok(())
}

/// Evaluates scoped guards once at construction and rejects ambiguous or conflicting contracts.
pub(super) fn select<T: ?Sized>(
    registrations: &Mappings<T>,
    url: &ModelUrl,
    capability: &str,
) -> Result<Option<Arc<T>>, RathError> {
    let scheme = url.provider().as_str();
    let Some(entries) = registrations.get(scheme) else {
        return Ok(None);
    };
    let model = url.model();
    let mut scoped = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| matches(&entry.path, model))
        .peekable();
    // An unrelated translator must not narrow the factory's own locator grammar.
    if scoped.peek().is_none() {
        return Ok(None);
    }
    if !super::routing::valid_model_path(url) {
        return Err(RathError::new(
            ErrorKind::Validation,
            "invalid translator model path",
        ));
    }
    let mut matching =
        scoped.filter(|(_, entry)| entry.predicate.as_ref().is_none_or(|guard| guard(model)));
    let Some((first, selected)) = matching.next() else {
        return Ok(None);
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
    if url.compatibility_model.is_some() {
        return Err(RathError::new(
            ErrorKind::Validation,
            format!(
                "choose either a {capability} translator or a compatibility declaration for {scheme}:///{model}"
            ),
        ));
    }
    Ok(Some(Arc::clone(&selected.translator)))
}

/// Per-request model inputs. Native overrides take precedence over defaults.
/// A translator must explicitly consume a native value before replacing it.
#[derive(Default)]
pub struct InputFields {
    native: Map<String, Value>,
    mapped: Map<String, Value>,
    validation_only: bool,
}

impl InputFields {
    /// Validates and combines client defaults and per-call native controls.
    pub fn new(defaults: Option<&Value>, overrides: Option<&Value>) -> Result<Self, RathError> {
        let mut fields = Self::default();
        for config in [defaults, overrides].into_iter().flatten() {
            super::prepare::native(Some(config))?;
            if let Some(values) = config.as_object() {
                fields.native.extend(values.clone());
            }
        }
        Ok(fields)
    }

    /// Borrows a native control after applying request overrides.
    pub fn get_native(&self, key: &str) -> Option<&Value> {
        self.native.get(key)
    }

    /// Consumes a native value for explicit normalization or replacement.
    pub fn take_native(&mut self, key: &str) -> Option<Value> {
        self.native.remove(key)
    }

    /// Writes one field, refusing empty names, native collisions and duplicate roles.
    pub fn insert(&mut self, key: &str, value: Value) -> Result<(), RathError> {
        if key.trim().is_empty() || self.native.contains_key(key) || self.mapped.contains_key(key) {
            return Err(RathError::new(
                ErrorKind::Validation,
                format!("empty or conflicting translated input field '{key}'"),
            ));
        }
        self.mapped.insert(key.into(), value);
        Ok(())
    }

    /// Checks transport ownership and returns the completed model arguments.
    pub fn finish(mut self) -> Result<Map<String, Value>, RathError> {
        validate_fields(&self.mapped)?;
        validate_fields(&self.native)?;
        self.native.append(&mut self.mapped);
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
    fields_with_mode(translator, model, request, defaults, overrides, false)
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
