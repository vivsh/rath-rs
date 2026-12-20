//! Stateless queue operations for sound effects and music.
use super::{FalClient, audio, queue};
use crate::audio::generation::{AudioData, AudioResponse};
use crate::audio::music::{
    MusicBackend, MusicClient, MusicDuration, MusicOptions, MusicRequest, MusicSettings,
};
use crate::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use crate::core::error::http;
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use serde_json::{Map, Value};
use std::time::Duration;

const MUSIC: &str = "fal-ai/elevenlabs/music";
const MUSIC_V2: &str = "elevenlabs/music/v2";
const MUSIC_V25: &str = "elevenlabs/music/v2.5";
const LYRIA_35: &str = "google/lyria-3.5";
const MINIMAX_MUSIC_3: &str = "minimax/music-3";
const ACE_STEP: &str = "fal-ai/ace-step/prompt-to-audio";
const STABLE_SFX: &str = "fal-ai/stable-audio-3/small/sfx/text-to-audio";
const SOUND: &str = "fal-ai/elevenlabs/sound-effects/v2";
const SOUND_V3: &str = "elevenlabs/sound-effects/v3";

/// Constructs the requested sound model with redirects disabled and bounded requests.
pub(crate) fn new_sound(url: &ModelUrl, options: SoundOptions) -> Result<SoundClient, RathError> {
    if options.translator.is_none()
        && !matches!(url.contract_model(), SOUND | SOUND_V3 | STABLE_SFX)
    {
        return Err(RathError::unsupported(Provider::Fal, "sound model"));
    }
    let defaults = options.provider_config;
    Ok(match options.translator {
        Some(selected) => SoundClient::from_backend(client::<_, true>(url, defaults, selected)?),
        None => SoundClient::from_backend(client::<
            dyn crate::registry::Translator<SoundRequest>,
            false,
        >(url, defaults, std::sync::Arc::new(sound))?),
    })
}

/// Constructs a supported prompt-based music model without submitting work.
pub(crate) fn new_music(url: &ModelUrl, options: MusicOptions) -> Result<MusicClient, RathError> {
    if options.translator.is_none()
        && !matches!(
            url.contract_model(),
            MUSIC | MUSIC_V2 | MUSIC_V25 | LYRIA_35 | MINIMAX_MUSIC_3 | ACE_STEP
        )
    {
        return Err(RathError::unsupported(Provider::Fal, "music model"));
    }
    let defaults = options.provider_config;
    Ok(match options.translator {
        Some(selected) => MusicClient::from_backend(client::<_, true>(url, defaults, selected)?),
        None => MusicClient::from_backend(client::<
            dyn crate::registry::Translator<MusicRequest>,
            false,
        >(url, defaults, std::sync::Arc::new(music))?),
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
            audio_result(self, raw).map(|result| result.with_provider_request_id(&job.id))
        })
        .await
    }
}

/// Encodes a sound effect using the selected model's native controls and duration range.
fn sound(
    model: &str,
    request: &SoundRequest,
    fields: &mut crate::registry::InputFields,
) -> Result<(), RathError> {
    request.input().validate_prompt_only(request.references())?;
    let mut payload = config(fields, &request.prompt)?;
    let (prompt_key, duration_key, min, max) = match model {
        SOUND => ("text", "duration_seconds", 0.5, 22.0),
        SOUND_V3 => ("text", "duration_seconds", 0.5, 30.0),
        STABLE_SFX => ("prompt", "duration", 1.0, 120.0),
        _ => return Err(RathError::unsupported(Provider::Fal, "sound model")),
    };
    let settings = request.settings();
    if settings.format().is_some() {
        return Err(RathError::unsupported(
            Provider::Fal,
            "portable sound output format",
        ));
    }
    if settings.duration_seconds().is_some() && payload.contains_key(duration_key) {
        return Err(invalid(&format!(
            "portable sound setting conflicts with native {duration_key}"
        )));
    }
    if settings
        .duration_seconds()
        .is_some_and(|s| !(min..=max).contains(&s))
    {
        return Err(RathError::new(
            ErrorKind::UnsupportedCapability,
            format!("this fal sound model supports durations from {min} to {max} seconds"),
        ));
    }
    let looped = settings.looped().or(request.looped);
    if model == STABLE_SFX {
        if looped == Some(true) {
            return Err(RathError::unsupported(
                Provider::Fal,
                "seamless Stable Audio sound loops",
            ));
        }
    } else {
        if settings.looped().is_some() && payload.contains_key("loop") {
            return Err(invalid("portable sound setting conflicts with native loop"));
        }
        if let Some(looped) = looped {
            payload.insert("loop".into(), Value::Bool(looped));
        }
        boolean(&payload, "loop")?;
        payload.insert(
            "output_format".into(),
            Value::String("mp3_44100_128".into()),
        );
    }
    payload.insert(prompt_key.into(), Value::String(request.prompt.clone()));
    if let Some(seconds) = settings.duration_seconds().or(request.duration_seconds) {
        payload.insert(duration_key.into(), finite(seconds)?);
    }
    duration(&payload, duration_key, min, max)?;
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
                let result = audio_result(self, raw)?;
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
    model: &str,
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
    validate_music_settings(model, settings, &payload)?;
    if let Some(lyrics) = request.lyrics() {
        if model != MINIMAX_MUSIC_3 {
            return Err(RathError::unsupported(
                Provider::Fal,
                "exact lyrics on this music route",
            ));
        }
        if payload.contains_key("lyrics") {
            return Err(invalid("typed lyrics conflict with native lyrics"));
        }
        payload.insert("lyrics".into(), Value::String(lyrics.to_owned()));
    }
    let seconds = settings
        .duration()
        .map(MusicDuration::seconds)
        .or(request.duration_seconds);
    let instrumental = settings.instrumental().or(request.instrumental);
    match model {
        LYRIA_35 => lyria_prompt(&mut payload, &request.prompt, seconds, instrumental)?,
        ACE_STEP => {
            payload.insert("prompt".into(), Value::String(request.prompt.clone()));
            if let Some(seconds) = seconds {
                payload.insert("duration".into(), finite(seconds)?);
            }
            if let Some(instrumental) = instrumental {
                payload.insert("instrumental".into(), Value::Bool(instrumental));
            }
            duration(&payload, "duration", 5.0, 240.0)?;
            boolean(&payload, "instrumental")?;
        }
        MINIMAX_MUSIC_3 => {
            payload.insert("prompt".into(), Value::String(request.prompt.clone()));
            if let Some(seconds) = seconds {
                payload.insert("duration".into(), finite(seconds)?);
            }
            duration(&payload, "duration", 1.0, 300.0)?;
            if instrumental == Some(true) {
                payload.insert("lyrics".into(), Value::String("[instrumental]".into()));
            }
            if !payload
                .get("lyrics")
                .and_then(Value::as_str)
                .is_some_and(|lyrics| !lyrics.trim().is_empty())
            {
                return Err(invalid(
                    "MiniMax Music 3 requires lyrics for a vocal request",
                ));
            }
        }
        _ => {
            payload.insert(
                "output_format".into(),
                Value::String("mp3_44100_128".into()),
            );
            if matches!(model, MUSIC_V2 | MUSIC_V25)
                && payload.get("seed").is_some_and(|seed| !seed.is_null())
            {
                return Err(invalid("Eleven Music seed requires a composition plan"));
            }
            payload.insert("prompt".into(), Value::String(request.prompt.clone()));
            if let Some(seconds) = seconds {
                if !seconds.is_finite() || !(3.0..=600.0).contains(&seconds) {
                    return Err(invalid("music duration is out of range"));
                }
                let millis = (seconds * 1000.0).round();
                if !(3000.0..=600000.0).contains(&millis) {
                    return Err(invalid("music duration is out of range"));
                }
                payload.insert("music_length_ms".into(), Value::from(millis as u64));
            }
            if let Some(value) = instrumental {
                payload.insert("force_instrumental".into(), Value::Bool(value));
            }
            if let Some(value) = payload.get("music_length_ms") {
                let ms = value
                    .as_u64()
                    .ok_or_else(|| invalid("music_length_ms must be an integer"))?;
                if !(3000..=600000).contains(&ms) {
                    return Err(invalid("music duration is out of range"));
                }
            }
            boolean(&payload, "force_instrumental")?;
        }
    }
    fields.extend(payload)
}

/// Checks semantic compatibility before reusing the endpoint's existing wire encoder.
/// Native objects are merged by top-level key, so a key present in either input remains present here.
fn validate_music_settings(
    model: &str,
    settings: &MusicSettings,
    native: &Map<String, Value>,
) -> Result<(), RathError> {
    if let Some(duration) = settings.duration() {
        let key = match (duration, model) {
            (MusicDuration::TargetSeconds(s), MUSIC | MUSIC_V2 | MUSIC_V25)
                if (3.0..=600.0).contains(&s) =>
            {
                "music_length_ms"
            }
            (MusicDuration::TargetSeconds(s), ACE_STEP) if (5.0..=240.0).contains(&s) => "duration",
            (MusicDuration::MaxSeconds(s), MINIMAX_MUSIC_3) if (1.0..=300.0).contains(&s) => {
                "duration"
            }
            (MusicDuration::PromptHintSeconds(_), LYRIA_35) => "prompt",
            _ => {
                return Err(RathError::unsupported(
                    Provider::Fal,
                    "requested music duration or timing mode",
                ));
            }
        };
        reject_native_music_field(native, key)?;
    }
    if let Some(instrumental) = settings.instrumental() {
        match model {
            MUSIC | MUSIC_V2 | MUSIC_V25 => {
                reject_native_music_field(native, "force_instrumental")?
            }
            ACE_STEP => reject_native_music_field(native, "instrumental")?,
            MINIMAX_MUSIC_3 if instrumental => reject_native_music_field(native, "lyrics")?,
            LYRIA_35 if instrumental => {
                return Err(RathError::unsupported(
                    Provider::Fal,
                    "required instrumental output on a prompt-only model",
                ));
            }
            _ => {}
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

/// Lyria uses prompt directions for both duration and an instrumental performance.
fn lyria_prompt(
    payload: &mut Map<String, Value>,
    brief: &str,
    seconds: Option<f64>,
    instrumental: Option<bool>,
) -> Result<(), RathError> {
    let mut prompt = String::new();
    if let Some(seconds) = seconds {
        if !seconds.is_finite() || seconds <= 0.0 {
            return Err(invalid("music duration must be positive and finite"));
        }
        prompt.push_str(&format!("Target duration: {seconds} seconds.\n"));
    }
    if instrumental == Some(true) {
        prompt.push_str("Create instrumental music without vocals or spoken words.\n");
    }
    prompt.push_str(brief);
    if prompt.chars().count() > 5000 {
        return Err(invalid("Lyria music prompt exceeds 5000 characters"));
    }
    payload.insert("prompt".into(), Value::String(prompt));
    Ok(())
}

fn invalid(message: &str) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}
fn finite(value: f64) -> Result<Value, RathError> {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .ok_or_else(|| invalid("duration must be finite"))
}
fn duration(map: &Map<String, Value>, key: &str, min: f64, max: f64) -> Result<(), RathError> {
    if let Some(v) = map.get(key) {
        let n = v.as_f64().ok_or_else(|| invalid("invalid duration"))?;
        if !n.is_finite() || !(min..=max).contains(&n) {
            return Err(invalid("duration is out of range"));
        }
    }
    Ok(())
}
fn boolean(map: &Map<String, Value>, key: &str) -> Result<(), RathError> {
    if map.get(key).is_some_and(|v| !v.is_boolean()) {
        return Err(invalid("invalid boolean control"));
    }
    Ok(())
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
) -> Result<AudioResponse, RathError> {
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
    let url = audio
        .get("url")
        .and_then(Value::as_str)
        .or_else(|| {
            (client.contract_model() == LYRIA_35 || CUSTOM)
                .then(|| audio.as_str())
                .flatten()
        })
        .ok_or_else(|| {
            RathError::invalid("missing audio.url", audio).sanitized(&[&client.api_key])
        })?;
    if (client.contract_model() == STABLE_SFX || CUSTOM) && url.starts_with("data:") {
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
            client.contract_model() == STABLE_SFX && mime == "application/octet-stream";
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
