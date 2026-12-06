//! Stateless queue operations for sound effects and music.
use super::{FalClient, audio, merged_config, queue};
use crate::audio::generation::{AudioData, AudioResponse};
use crate::audio::music::{MusicBackend, MusicClient, MusicOptions, MusicRequest};
use crate::audio::sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest};
use crate::core::error::http;
use crate::{ErrorKind, ModelUrl, Provider, RathError};
use crate::{JobOperation, JobReceipt, JobStatus};
use serde_json::{Map, Value};
use std::time::Duration;

const MUSIC: &str = "fal-ai/elevenlabs/music";
const MUSIC_V2: &str = "elevenlabs/music/v2";
const SOUND: &str = "fal-ai/elevenlabs/sound-effects/v2";

/// Constructs the supported model with redirects disabled and bounded requests.
pub(crate) fn new_sound(url: &ModelUrl, options: SoundOptions) -> Result<SoundClient, RathError> {
    if url.contract_model() != SOUND {
        return Err(RathError::unsupported(Provider::Fal, "sound model"));
    }
    Ok(SoundClient::from_backend(client(
        url,
        options.provider_config,
    )?))
}

/// Constructs a supported prompt-based music model without submitting work.
pub(crate) fn new_music(url: &ModelUrl, options: MusicOptions) -> Result<MusicClient, RathError> {
    if !matches!(url.contract_model(), MUSIC | MUSIC_V2) {
        return Err(RathError::unsupported(Provider::Fal, "music model"));
    }
    Ok(MusicClient::from_backend(client(
        url,
        options.provider_config,
    )?))
}

/// Builds an immutable audio transport with safe redirects and a bounded request timeout.
fn client(url: &ModelUrl, config: Option<Value>) -> Result<FalClient, RathError> {
    let mut client = audio::audio_client(url, config)?;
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

impl SoundBackend for FalClient {
    fn supports_webhook_url(&self) -> bool {
        true
    }

    /// Validates and submits one sound-effects request.
    async fn submit(&self, request: &SoundRequest) -> Result<JobReceipt, RathError> {
        SoundBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &SoundRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let mut payload = config(self, &request.provider_config, &request.prompt)?;
        payload.insert("text".into(), Value::String(request.prompt.clone()));
        if let Some(value) = request.duration_seconds {
            payload.insert("duration_seconds".into(), finite(value)?);
        }
        if let Some(value) = request.looped {
            payload.insert("loop".into(), Value::Bool(value));
        }
        duration(&payload, "duration_seconds", 0.5, 22.0)?;
        boolean(&payload, "loop")?;
        queue::submit(
            self,
            headers,
            JobOperation::Sound,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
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
            audio_result(self, raw)
        })
        .await
    }
}

impl MusicBackend for FalClient {
    fn supports_webhook_url(&self) -> bool {
        true
    }

    /// Validates and submits one music request.
    async fn submit(&self, request: &MusicRequest) -> Result<JobReceipt, RathError> {
        MusicBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &MusicRequest,
        headers: &::http::HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let mut payload = config(self, &request.provider_config, &request.prompt)?;
        if payload.contains_key("composition_plan") {
            return Err(invalid(
                "composition_plan is incompatible with prompt-based music",
            ));
        }
        if self.contract_model() == MUSIC_V2
            && payload.get("seed").is_some_and(|seed| !seed.is_null())
        {
            return Err(invalid("Eleven Music v2 seed requires a composition plan"));
        }
        payload.insert("prompt".into(), Value::String(request.prompt.clone()));
        if let Some(seconds) = request.duration_seconds {
            if !seconds.is_finite() || !(3.0..=600.0).contains(&seconds) {
                return Err(invalid("music duration is out of range"));
            }
            let millis = (seconds * 1000.0).round();
            if !(3000.0..=600000.0).contains(&millis) {
                return Err(invalid("music duration is out of range"));
            }
            payload.insert("music_length_ms".into(), Value::from(millis as u64));
        }
        if let Some(value) = request.instrumental {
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
        queue::submit(
            self,
            headers,
            JobOperation::Music,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        MusicBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        queue::poll(self, headers, job, &JobOperation::Music, |raw| {
            audio_result(self, raw)
        })
        .await
    }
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
/// Merges native defaults and enforces a nonblank prompt and fixed output format.
fn config(
    client: &FalClient,
    native: &Option<Value>,
    prompt: &str,
) -> Result<Map<String, Value>, RathError> {
    if prompt.trim().is_empty() {
        return Err(invalid("prompt must not be blank"));
    }
    crate::registry::prepare::native(client.provider_config.as_ref())?;
    crate::registry::prepare::native(native.as_ref())?;
    let mut payload = merged_config(&client.provider_config, native);
    payload.insert(
        "output_format".into(),
        Value::String("mp3_44100_128".into()),
    );
    Ok(payload)
}

/// Decodes generated music and sound without downloading the provider's media.
fn audio_result(client: &FalClient, raw: Value) -> Result<AudioResponse, RathError> {
    let url = raw
        .get("audio")
        .and_then(|v| v.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            RathError::invalid("missing audio.url", &raw).sanitized(&[&client.api_key])
        })?;
    queue::parse_url(url, "audio URL")?;
    if !client.api_key.is_empty() && url.contains(&client.api_key) {
        return Err(invalid("audio URL contains a credential"));
    }
    if let Some(mime) = raw.get("audio").and_then(|v| v.get("content_type")) {
        let valid = mime
            .as_str()
            .is_some_and(crate::audio::voice::valid_audio_mime);
        if !valid {
            return Err(RathError::invalid("invalid audio content_type", &raw)
                .sanitized(&[&client.api_key]));
        }
    }
    Ok(AudioResponse::new(AudioData::Url { url: url.into() }))
}

#[cfg(test)]
#[path = "tests/generation.rs"]
mod tests;
