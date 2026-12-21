//! Stateless queue operations for sound effects and music.
use super::{FalClient, audio, queue};
use crate::audio::generation::{AudioData, AudioResponse};
use crate::audio::music::{MusicBackend, MusicClient, MusicDuration, MusicOptions, MusicRequest};
use crate::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use crate::catalog::{
    NativeInstrumental, NativeMusicDuration, NativeMusicMapping, NativeSoundMapping,
};
use crate::core::error::http;
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use serde_json::{Map, Value};
use std::time::Duration;

/// Constructs the requested sound model with redirects disabled and bounded requests.
pub(crate) fn new_sound(url: &ModelUrl, options: SoundOptions) -> Result<SoundClient, RathError> {
    let defaults = options.provider_config;
    Ok(match options.translator {
        Some(selected) => SoundClient::from_backend(client::<_, true>(url, defaults, selected)?),
        None => {
            let binding = url
                .protocol_binding
                .clone()
                .filter(|b| b.parameters.sound.is_some())
                .ok_or_else(|| RathError::unsupported(Provider::Fal, "sound model"))?;
            let mapper: std::sync::Arc<dyn crate::registry::Translator<SoundRequest>> =
                std::sync::Arc::new(
                    move |_: &str,
                          request: &SoundRequest,
                          fields: &mut crate::registry::InputFields| {
                        let mapping = binding
                            .parameters
                            .sound
                            .as_ref()
                            .ok_or_else(|| invalid("missing sound mapping"))?;
                        sound(mapping, request, fields)
                    },
                );
            SoundClient::from_backend(client::<_, false>(url, defaults, mapper)?)
        }
    })
}

/// Constructs a supported prompt-based music model without submitting work.
pub(crate) fn new_music(url: &ModelUrl, options: MusicOptions) -> Result<MusicClient, RathError> {
    let defaults = options.provider_config;
    Ok(match options.translator {
        Some(selected) => MusicClient::from_backend(client::<_, true>(url, defaults, selected)?),
        None => {
            let binding = url
                .protocol_binding
                .clone()
                .filter(|b| b.parameters.music.is_some())
                .ok_or_else(|| RathError::unsupported(Provider::Fal, "music model"))?;
            let mapper: std::sync::Arc<dyn crate::registry::Translator<MusicRequest>> =
                std::sync::Arc::new(
                    move |_: &str,
                          request: &MusicRequest,
                          fields: &mut crate::registry::InputFields| {
                        let mapping = binding
                            .parameters
                            .music
                            .as_ref()
                            .ok_or_else(|| invalid("missing music mapping"))?;
                        music(mapping, request, fields)
                    },
                );
            MusicClient::from_backend(client::<_, false>(url, defaults, mapper)?)
        }
    })
}

/// Builds an immutable audio transport with safe redirects and a bounded request timeout.
fn client<R: ?Sized, const CUSTOM: bool>(
    url: &ModelUrl,
    config: Option<Value>,
    mapper: std::sync::Arc<R>,
) -> Result<FalClient<R, CUSTOM>, RathError> {
    let mut client = audio::audio_client(url, config)?;
    client.translator = Some(mapper);
    if queue::parse_url(&client.queue_base_url, "queue configuration")?
        .query()
        .is_some()
    {
        return Err(invalid("queue base URL cannot contain a query"));
    }
    client.http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| http::transport(Provider::Fal, "audio construction", e, &[&client.api_key]))?;
    Ok(client)
}

impl<const CUSTOM: bool> SoundBackend
    for FalClient<dyn crate::registry::Translator<SoundRequest>, CUSTOM>
{
    fn validate(&self, request: &SoundRequest) -> Result<(), RathError> {
        self.translate(
            request,
            request.provider_config.as_ref(),
            "sound generation",
            true,
        )
        .map(drop)
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    /// Validates and submits one sound-effects request.
    async fn submit(&self, request: &SoundRequest) -> Result<Submission<AudioResponse>, RathError> {
        SoundBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &SoundRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, RathError> {
        let payload = self.translate(
            request,
            request.provider_config.as_ref(),
            "sound generation",
            false,
        )?;
        queue::submit(
            self,
            headers,
            JobOperation::Sound,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        SoundBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Sound, |raw| {
            audio_result(
                self,
                raw,
                self.translator
                    .as_deref()
                    .and_then(|mapping| mapping.file_result()),
            )
            .map(|result| result.with_provider_request_id(&job.id))
        })
        .await
    }
}

/// Encodes a sound effect using the selected model's native controls and duration range.
fn sound(
    mapping: &NativeSoundMapping,
    request: &SoundRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    let payload = mapping.fields(crate::Provider::Fal, request, fields)?;
    fields.extend(payload)
}

impl<const CUSTOM: bool> MusicBackend
    for FalClient<dyn crate::registry::Translator<MusicRequest>, CUSTOM>
{
    fn validate(&self, request: &MusicRequest) -> Result<(), RathError> {
        self.translate(
            request,
            request.provider_config.as_ref(),
            "music generation",
            true,
        )
        .map(drop)
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    /// Validates and submits one music request.
    async fn submit(&self, request: &MusicRequest) -> Result<Submission<AudioResponse>, RathError> {
        MusicBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &MusicRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<AudioResponse>, RathError> {
        let payload = self.translate(
            request,
            request.provider_config.as_ref(),
            "music generation",
            false,
        )?;
        queue::submit(
            self,
            headers,
            JobOperation::Music {
                count: request.settings().count(),
            },
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        MusicBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        queue::poll(
            self,
            headers,
            job,
            &JobOperation::Music { count: None },
            |raw| {
                let result = audio_result(
                    self,
                    raw,
                    self.translator
                        .as_deref()
                        .and_then(|mapping| mapping.file_result()),
                )?;
                if let JobOperation::Music { count } = job.operation {
                    result.check_count(count)?;
                }
                Ok(result.with_provider_request_id(&job.id))
            },
        )
        .await
    }
}

/// Encodes the selected endpoint's prompt, instrumental control and duration semantics.
fn music(
    mapping: &NativeMusicMapping,
    request: &MusicRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    request.input().validate_prompt_only(request.references())?;
    let mut payload = config(fields, &request.prompt)?;
    if payload.contains_key("composition_plan") {
        return Err(invalid(
            "composition_plan is incompatible with prompt-based music",
        ));
    }
    let settings = request.settings();
    if settings.format().is_some() || settings.count().is_some() {
        return Err(RathError::unsupported(
            Provider::Fal,
            "portable music output format or count",
        ));
    }
    for field in &mapping.forbidden_nonnull {
        if payload.get(field).is_some_and(|value| !value.is_null()) {
            return Err(invalid(&format!(
                "{field} requires a different music contract"
            )));
        }
    }
    let mut prompt = String::new();
    apply_music_duration(mapping, request, &mut payload, &mut prompt)?;
    if let Some(lyrics) = request.lyrics() {
        let field = mapping.lyrics_field.as_ref().ok_or_else(|| {
            RathError::unsupported(Provider::Fal, "exact lyrics on this music route")
        })?;
        if payload.contains_key(field) {
            return Err(invalid("typed lyrics conflict with native lyrics"));
        }
        payload.insert(field.clone(), Value::String(lyrics.into()));
    }
    apply_instrumental(mapping, request, &mut payload, &mut prompt)?;
    if mapping.lyrics_required
        && !mapping
            .lyrics_field
            .as_ref()
            .and_then(|field| payload.get(field))
            .and_then(Value::as_str)
            .is_some_and(|lyrics| !lyrics.trim().is_empty())
    {
        return Err(invalid("music mapping requires lyrics for a vocal request"));
    }
    prompt.push_str(&request.prompt);
    if mapping
        .prompt_max_chars
        .is_some_and(|max| prompt.chars().count() > max)
    {
        return Err(invalid("music prompt exceeds declared character limit"));
    }
    payload.extend(mapping.fixed.clone());
    payload.insert(mapping.prompt_field.clone(), Value::String(prompt));
    fields.extend(payload)
}

fn apply_music_duration(
    mapping: &NativeMusicMapping,
    request: &MusicRequest,
    payload: &mut Map<String, Value>,
    prompt: &mut String,
) -> Result<(), RathError> {
    let requirement = request.settings().duration();
    let seconds = requirement
        .map(MusicDuration::seconds)
        .or(request.duration_seconds);
    match &mapping.duration {
        NativeMusicDuration::Target { mapping: duration }
        | NativeMusicDuration::Max { mapping: duration } => {
            if let Some(required) = requirement {
                let compatible = matches!(
                    (&mapping.duration, required),
                    (
                        NativeMusicDuration::Target { .. },
                        MusicDuration::TargetSeconds(_)
                    ) | (
                        NativeMusicDuration::Max { .. },
                        MusicDuration::MaxSeconds(_)
                    )
                );
                if !compatible || !duration.seconds.contains(&required.seconds()) {
                    return Err(RathError::unsupported(
                        Provider::Fal,
                        "requested music duration or timing mode",
                    ));
                }
                reject_native_music_field(payload, &duration.field)?;
            }
            duration.apply(payload, seconds)?;
        }
        NativeMusicDuration::Prompt { prefix, suffix } => {
            if requirement.is_some() {
                if !matches!(requirement, Some(MusicDuration::PromptHintSeconds(_))) {
                    return Err(RathError::unsupported(
                        Provider::Fal,
                        "requested music duration or timing mode",
                    ));
                }
                reject_native_music_field(payload, &mapping.prompt_field)?;
            }
            if let Some(seconds) = seconds {
                if !seconds.is_finite() || seconds <= 0.0 {
                    return Err(invalid("music duration must be positive and finite"));
                }
                prompt.push_str(&format!("{prefix}{seconds}{suffix}"));
            }
        }
    }
    Ok(())
}

fn apply_instrumental(
    mapping: &NativeMusicMapping,
    request: &MusicRequest,
    payload: &mut Map<String, Value>,
    prompt: &mut String,
) -> Result<(), RathError> {
    let requirement = request.settings().instrumental();
    let instrumental = requirement.or(request.instrumental);
    match &mapping.instrumental {
        NativeInstrumental::Flag { field } => {
            if requirement.is_some() {
                reject_native_music_field(payload, field)?;
            }
            if let Some(value) = instrumental {
                payload.insert(field.clone(), Value::Bool(value));
            }
            crate::catalog::audio::boolean(payload, field)?;
        }
        NativeInstrumental::Lyrics { field, value } => {
            if instrumental == Some(true) {
                if requirement.is_some() {
                    reject_native_music_field(payload, field)?;
                }
                payload.insert(field.clone(), Value::String(value.clone()));
            }
        }
        NativeInstrumental::Prompt { instruction } => {
            if requirement == Some(true) {
                return Err(RathError::unsupported(
                    Provider::Fal,
                    "required instrumental output on a prompt-only model",
                ));
            }
            if instrumental == Some(true) {
                prompt.push_str(instruction);
            }
        }
    }
    Ok(())
}

fn reject_native_music_field(native: &Map<String, Value>, key: &str) -> Result<(), RathError> {
    if native.contains_key(key) {
        return Err(invalid(&format!(
            "portable music setting conflicts with native {key}"
        )));
    }
    Ok(())
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}
/// Merges native defaults and enforces a nonblank prompt.
fn config(
    fields: &mut crate::registry::InputFields,
    prompt: &str,
) -> Result<Map<String, Value>, RathError> {
    if prompt.trim().is_empty() {
        return Err(invalid("prompt must not be blank"));
    }
    Ok(fields.take_inputs())
}

/// Decodes generated music and sound without downloading the provider's media.
fn audio_result<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    raw: Value,
    projection: Option<&crate::registry::FileResult>,
) -> Result<AudioResponse, RathError> {
    if let Some(projection) = projection
        && let Some(files) = projection.project(&raw, "audio/", "audio/mpeg", &client.api_key)?
    {
        let audios = files
            .into_iter()
            .map(|file| match file {
                crate::core::media::File::Url(url) => AudioData::Url { url: url.into() },
                crate::core::media::File::Inline { mime, data } => AudioData::Base64 {
                    mime_type: mime.into(),
                    data: data.into(),
                },
            })
            .collect();
        return AudioResponse::from_audios(audios)
            .map(|result| result.with_provider(Provider::Fal).with_raw_metadata(raw));
    }
    // Sonilo provides every track in audios and repeats the first in audio for preview.
    if let Some(audios) = raw.get("audios") {
        let list = audios
            .as_array()
            .filter(|items| !items.is_empty())
            .ok_or_else(|| RathError::invalid("invalid or empty audios array", &raw))?;
        let outputs = list
            .iter()
            .map(|item| audio_file(client, item))
            .collect::<Result<Vec<_>, _>>()?;
        for (field, preview) in super::media_result::audio_fields(&raw) {
            if audio_file(client, preview)? != outputs[0] {
                return Err(RathError::invalid(
                    format!("{field} preview differs from first generated track"),
                    &raw,
                ));
            }
        }
        return AudioResponse::from_audios(outputs)
            .map(|result| result.with_provider(Provider::Fal).with_raw_metadata(raw));
    }
    let value = super::media_result::audio_field(&raw, CUSTOM)?;
    let output = audio_file(client, value)?;
    Ok(AudioResponse::new(output).with_provider(Provider::Fal))
}

fn audio_file<const CUSTOM: bool>(
    client: &FalClient<impl ?Sized, CUSTOM>,
    audio: &Value,
) -> Result<AudioData, RathError> {
    let policy = client.protocol_binding.as_ref().and_then(|b| {
        b.parameters
            .sound
            .as_ref()
            .map(|s| &s.result)
            .or_else(|| b.parameters.music.as_ref().map(|m| &m.result))
    });
    let url = audio
        .get("url")
        .and_then(Value::as_str)
        .or_else(|| {
            (policy.is_some_and(|p| p.url_string) || CUSTOM)
                .then(|| audio.as_str())
                .flatten()
        })
        .ok_or_else(|| {
            RathError::invalid("missing audio.url", audio).sanitized(&[&client.api_key])
        })?;
    if (policy.is_some_and(|p| p.data_uri) || CUSTOM) && url.starts_with("data:") {
        return stable_inline_audio(url);
    }
    queue::parse_url(url, "audio URL")?;
    if !client.api_key.is_empty() && url.contains(&client.api_key) {
        return Err(invalid("audio URL contains a credential"));
    }
    if let Some(mime) = audio.get("content_type") {
        let valid = mime
            .as_str()
            .is_some_and(crate::audio::voice::valid_audio_mime);
        let stable_binary =
            policy.is_some_and(|p| p.octet_stream) && mime == "application/octet-stream";
        if !valid && !stable_binary && !(CUSTOM && mime.is_null()) {
            return Err(RathError::invalid("invalid audio content_type", audio)
                .sanitized(&[&client.api_key]));
        }
    }
    Ok(AudioData::Url { url: url.into() })
}

/// Decodes Stable Audio's inline output when the caller requests native sync_mode.
fn stable_inline_audio(url: &str) -> Result<AudioData, RathError> {
    let (mime, data) = crate::core::media::data_uri(url, "audio/").map_err(|cause| {
        RathError::new(ErrorKind::InvalidResponse, "invalid Stable Audio data URI")
            .with_source(cause)
    })?;
    Ok(AudioData::Base64 {
        mime_type: mime.into(),
        data: data.into(),
    })
}

#[cfg(test)]
#[path = "tests/generation.rs"]
mod tests;
