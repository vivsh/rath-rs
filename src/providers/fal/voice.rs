//! Fal voice design, cloning and synthesis identity mapping.
use crate::audio::voice_clone::VoiceCloneBackend;
use crate::audio::voice_design::VoiceDesignBackend;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::json;

use super::{
    FalClient,
    audio::{
        CHATTERBOX, CHATTERBOX_TURBO, F5_TTS, GEMINI_LITE, GEMINI_SPEECH, MINIMAX_SPEECH,
        MINIMAX_TURBO, SEED_AUDIO,
    },
    merged_config, queue,
};
use crate::audio::{
    tts::TtsRequest,
    voice::{Voice, VoiceData, VoiceSample, invalid, validate_config, validate_samples},
    voice_clone::{VoiceCloneClient, VoiceCloneOptions, VoiceCloneRequest},
    voice_design::{
        VoiceDesignClient, VoiceDesignOptions, VoiceDesignRequest, VoiceDesignResponse,
        VoicePreview,
    },
};
use crate::core::{Provider, RathError, error::http};
use crate::{JobOperation, JobReceipt, JobStatus, Submission};
use serde_json::{Map, Value};

pub(super) const DESIGN: &str = "fal-ai/qwen-3-tts/voice-design/1.7b";
pub(super) const CLONE: &str = "fal-ai/qwen-3-tts/clone-voice/1.7b";
pub(super) const SPEECH: &str = "fal-ai/qwen-3-tts/text-to-speech/1.7b";
const SCOPE: &str = "fal/qwen3-tts-1.7b";
const FORMAT: &str = "qwen3-tts-1.7b/safetensors";
const MINIMAX_CLONE: &str = "fal-ai/minimax/voice-clone";
const KLING_CLONE: &str = "fal-ai/kling-video/create-voice";
const KLING_SCOPE: &str = "fal/kling-video";
const MINIMAX_SCOPE: &str = "fal/minimax/speech-2.8-hd";
const CHATTERBOX_SCOPE: &str = "fal/resemble-ai/chatterbox";
const F5_SCOPE: &str = "fal/f5-tts";
const GEMINI_SCOPE: &str = "fal/google/gemini-3.8-tts";
const SEED_AUDIO_SCOPE: &str = "fal/bytedance/seed-audio-1.5";

/// Constructs only the verified Qwen design endpoint.
pub(crate) fn new_design(
    url: &crate::core::ModelUrl,
    options: VoiceDesignOptions,
) -> Result<VoiceDesignClient, RathError> {
    if url.contract_model() != DESIGN {
        return Err(RathError::unsupported(
            Provider::Fal,
            "voice design endpoint",
        ));
    }
    Ok(VoiceDesignClient::from_backend(super::audio::audio_client(
        url,
        options.provider_config,
    )?))
}

/// Constructs a verified Fal voice cloning client.
pub(crate) fn new_clone(
    url: &crate::core::ModelUrl,
    options: VoiceCloneOptions,
) -> Result<VoiceCloneClient, RathError> {
    if !matches!(url.contract_model(), CLONE | MINIMAX_CLONE | KLING_CLONE) {
        return Err(RathError::unsupported(
            Provider::Fal,
            "voice clone endpoint",
        ));
    }
    Ok(VoiceCloneClient::from_backend(super::audio::audio_client(
        url,
        options.provider_config,
    )?))
}

impl VoiceDesignBackend for FalClient<()> {
    fn validate(&self, request: &VoiceDesignRequest) -> Result<(), RathError> {
        validate_config(request.provider_config.as_ref())?;
        if request.description.trim().is_empty() || request.text.trim().is_empty() {
            return Err(invalid(
                "voice description and sample text must not be blank",
            ));
        }
        if let Some(language) = &request.language {
            qwen_language(language)?;
        }
        Ok(())
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(
        &self,
        request: &VoiceDesignRequest,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        VoiceDesignBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceDesignRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<VoiceDesignResponse>, RathError> {
        let mut payload = merged_config(&self.provider_config, &request.provider_config);
        payload.insert("prompt".into(), json!(request.description));
        payload.insert("text".into(), json!(request.text));
        payload.entry("max_new_tokens").or_insert(json!(2048));
        if let Some(language) = &request.language {
            payload.insert("language".into(), json!(qwen_language(language)?));
        }
        let operation = JobOperation::VoiceDesign {
            transcript: Some(request.text.clone()),
        };
        queue::submit(
            self,
            headers,
            operation,
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        VoiceDesignBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<VoiceDesignResponse>, RathError> {
        let JobOperation::VoiceDesign {
            transcript: Some(text),
            ..
        } = &job.operation
        else {
            return Err(invalid("missing design transcript"));
        };
        queue::poll(self, headers, job, &job.operation, |raw| {
            super::audio::audio_url(&raw)?;
            Ok(raw)
        })
        .await?
        .finish(|raw| async move {
            let (mime_type, data) = super::audio::download(self, &raw).await?;
            Ok(VoiceDesignResponse::new(vec![VoicePreview {
                sample: VoiceSample::new(crate::audio::generation::AudioData::Bytes {
                    mime_type,
                    data,
                })
                .with_transcript(text.clone()),
                scope: SCOPE.into(),
                registration_token: None,
            }])
            .with_provider(Provider::Fal)
            .with_provider_request_id(&job.id)
            .with_raw_metadata(raw))
        })
        .await
    }
}

/// Both fal cloning contracts take exactly one reference recording.
fn clone_sample(request: &VoiceCloneRequest) -> Result<&VoiceSample, RathError> {
    match request.samples.as_slice() {
        [sample] => Ok(sample),
        _ => Err(invalid("Fal cloning requires exactly one reference sample")),
    }
}

impl VoiceCloneBackend for FalClient<()> {
    fn validate(&self, request: &VoiceCloneRequest) -> Result<(), RathError> {
        validate_samples(&request.samples)?;
        validate_config(request.provider_config.as_ref())?;
        let sample = clone_sample(request)?;
        if request.name.is_some() {
            return Err(invalid("this Fal cloning endpoint does not support a name"));
        }
        match self.contract_model() {
            CLONE if request.settings().noise_reduction().is_some() => Err(RathError::unsupported(
                Provider::Fal,
                "noise reduction for Qwen voice cloning",
            )),
            CLONE if sample.transcript.is_none() => {
                Err(invalid("Qwen cloning requires a transcript"))
            }
            KLING_CLONE if request.settings().noise_reduction().is_some() => {
                Err(RathError::unsupported(
                    Provider::Fal,
                    "noise reduction for Kling voice registration",
                ))
            }
            KLING_CLONE
                if !matches!(
                    sample.audio().inline_len()?.0,
                    "audio/wav" | "audio/x-wav" | "audio/mpeg" | "audio/mp3"
                ) =>
            {
                Err(invalid(
                    "Kling voice registration requires WAV or MP3 audio",
                ))
            }
            CLONE | KLING_CLONE => Ok(()),
            MINIMAX_CLONE => {
                request.check_noise_reduction(self.provider_config.as_ref(), "noise_reduction")
            }
            _ => Err(RathError::unsupported(
                Provider::Fal,
                "voice cloning for selected endpoint",
            )),
        }
    }

    fn supports_webhook_url(&self) -> bool {
        true
    }

    async fn submit(&self, request: &VoiceCloneRequest) -> Result<Submission<Voice>, RathError> {
        VoiceCloneBackend::submit_with_headers(self, request, &::http::HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &VoiceCloneRequest,
        headers: &::http::HeaderMap,
    ) -> Result<Submission<Voice>, RathError> {
        let sample = clone_sample(request)?;
        let mut payload = merged_config(&self.provider_config, &request.provider_config);
        let key = if self.contract_model() == KLING_CLONE {
            "voice_url"
        } else {
            "audio_url"
        };
        payload.insert(key.into(), sample_uri(sample)?);
        if self.contract_model() == CLONE {
            payload.insert("reference_text".into(), json!(sample.transcript));
        } else if self.contract_model() == MINIMAX_CLONE {
            if let Some(enabled) = request.settings().noise_reduction() {
                payload.insert("noise_reduction".into(), json!(enabled));
            }
            payload
                .entry("text")
                .or_insert(json!("Hello, this is a preview of your cloned voice!"));
        }
        queue::submit(
            self,
            headers,
            JobOperation::VoiceClone {
                transcript: sample.transcript.clone(),
                voice_id: None,
            },
            payload,
            request.webhook_url.as_deref(),
        )
        .await
        .map(Submission::Queued)
    }
    async fn poll(&self, job: &JobReceipt) -> Result<JobStatus<Voice>, RathError> {
        VoiceCloneBackend::poll_with_headers(self, job, &::http::HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        job: &JobReceipt,
        headers: &::http::HeaderMap,
    ) -> Result<JobStatus<Voice>, RathError> {
        if !matches!(job.operation, JobOperation::VoiceClone { .. }) {
            return Err(invalid("expected voice clone receipt"));
        }
        let identity = match self.contract_model() {
            MINIMAX_CLONE => Some((MINIMAX_SCOPE, "custom_voice_id")),
            KLING_CLONE => Some((KLING_SCOPE, "voice_id")),
            _ => None,
        };
        if let Some((scope, key)) = identity {
            return queue::poll(self, headers, job, &job.operation, |raw| {
                let id = raw[key]
                    .as_str()
                    .filter(|id| !id.trim().is_empty())
                    .ok_or_else(|| RathError::invalid(&format!("missing {key}"), &raw))?;
                Ok(Voice::id(scope, id))
            })
            .await;
        }
        let JobOperation::VoiceClone {
            transcript: Some(text),
            ..
        } = &job.operation
        else {
            return Err(invalid("missing clone transcript"));
        };
        queue::poll(self, headers, job, &job.operation, |raw| {
            let url = raw["speaker_embedding"]["url"]
                .as_str()
                .ok_or_else(|| RathError::invalid("missing speaker_embedding.url", &raw))?;
            queue::parse_url(url, "speaker embedding URL")
        })
        .await?
        .finish(|url| async move {
            let data = download(self, url).await?;
            Ok(Voice {
                scope: SCOPE.into(),
                data: VoiceData::Embedding {
                    format: FORMAT.into(),
                    data,
                    reference_text: Some(text.clone()),
                },
            })
        })
        .await
    }
}

/// Applies typed controls after native settings, preventing native voice settings from shadowing them.
pub(super) fn condition(
    model: &str,
    request: &TtsRequest,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    if model == SPEECH {
        payload.entry("max_new_tokens").or_insert(json!(4096));
    }
    if let Some(voice) = &request.voice {
        apply_voice(model, voice, payload)?;
    }
    if model == SEED_AUDIO {
        return seed_audio_direction(request, payload);
    }
    if let Some(language) = request.language() {
        if model != SPEECH {
            return Err(RathError::unsupported(
                Provider::Fal,
                "typed language for selected model",
            ));
        }
        payload.insert(
            "language".into(),
            json!(speech_language(request, language, qwen_language)?),
        );
    }
    if let Some(instructions) = &request.instructions {
        if matches!(model, GEMINI_SPEECH | GEMINI_LITE) {
            if instructions.trim().is_empty() {
                return Err(invalid("instructions must not be blank"));
            }
            payload.insert("style_instructions".into(), json!(instructions));
            return Ok(());
        }
        if model != SPEECH
            || payload.contains_key("speaker_voice_embedding_file_url")
            || request
                .voice()
                .is_some_and(|v| matches!(v.data, VoiceData::Embedding { .. }))
        {
            return Err(RathError::unsupported(
                Provider::Fal,
                "delivery instructions for selected voice",
            ));
        }
        if instructions.trim().is_empty() {
            return Err(invalid("instructions must not be blank"));
        }
        payload.insert("prompt".into(), json!(instructions));
    }
    Ok(())
}

/// Places optional typed direction before the Seed Audio speech prompt.
fn seed_audio_direction(
    request: &TtsRequest,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    let language = request
        .language()
        .map(|tag| speech_language(request, tag, seed_audio_language))
        .transpose()?
        .map(|language| format!("[Perform the dialogue in {language}.]\n"))
        .unwrap_or_default();
    let instructions = request.instructions.as_deref().unwrap_or_default();
    if request.instructions.is_some() && instructions.trim().is_empty() {
        return Err(invalid("instructions must not be blank"));
    }
    if !language.is_empty() || !instructions.is_empty() {
        let separator = if instructions.is_empty() { "" } else { "\n" };
        payload.insert(
            "prompt".into(),
            json!(format!(
                "{language}{instructions}{separator}{}",
                request.text_input()?
            )),
        );
    }
    Ok(())
}

/// Preserves the historical language error for legacy requests and reports unsupported portable tags.
fn speech_language(
    request: &TtsRequest,
    tag: &str,
    map: fn(&str) -> Result<&'static str, RathError>,
) -> Result<&'static str, RathError> {
    map(tag).map_err(|e| {
        if request.settings().language().is_some() {
            RathError::unsupported(Provider::Fal, "requested speech language")
        } else {
            e
        }
    })
}

/// Maps the documented generation languages and preserves regional variants.
fn seed_audio_language(tag: &str) -> Result<&'static str, RathError> {
    match tag {
        "zh" => Ok("Chinese"),
        "en" => Ok("English"),
        "ja" => Ok("Japanese"),
        "ko" => Ok("Korean"),
        "es-MX" => Ok("Mexican Spanish"),
        "de" => Ok("German"),
        "fr" => Ok("French"),
        "pt-BR" => Ok("Brazilian Portuguese"),
        "th" => Ok("Thai"),
        "id" => Ok("Indonesian"),
        "vi" => Ok("Vietnamese"),
        "ms" => Ok("Malay"),
        "ar" => Ok("Arabic"),
        "es-ES" => Ok("European Spanish"),
        "pt-PT" => Ok("European Portuguese"),
        "fil" => Ok("Filipino"),
        "it" => Ok("Italian"),
        "ru" => Ok("Russian"),
        "nl" => Ok("Dutch"),
        "pl" => Ok("Polish"),
        "tr" => Ok("Turkish"),
        "fi" => Ok("Finnish"),
        "da" => Ok("Danish"),
        "no" => Ok("Norwegian"),
        "cs" => Ok("Czech"),
        "hu" => Ok("Hungarian"),
        "el" => Ok("Greek"),
        "ro" => Ok("Romanian"),
        "hi" => Ok("Hindi"),
        _ => Err(invalid("unsupported explicit Seed Audio language tag")),
    }
}

/// Replaces all competing native identity fields with the explicit typed voice.
fn apply_voice(
    model: &str,
    voice: &Voice,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    let scope = match model {
        SPEECH => SCOPE,
        "fal-ai/kokoro/american-english" => "fal/kokoro/american-english",
        MINIMAX_SPEECH | MINIMAX_TURBO => MINIMAX_SCOPE,
        CHATTERBOX | CHATTERBOX_TURBO => CHATTERBOX_SCOPE,
        F5_TTS => F5_SCOPE,
        GEMINI_SPEECH | GEMINI_LITE => GEMINI_SCOPE,
        SEED_AUDIO => SEED_AUDIO_SCOPE,
        _ => "fal/elevenlabs",
    };
    voice.validate(scope)?;
    for key in [
        "voice",
        "speaker_voice_embedding_file_url",
        "reference_text",
    ] {
        payload.remove(key);
    }
    match &voice.data {
        VoiceData::Id(id) if matches!(model, MINIMAX_SPEECH | MINIMAX_TURBO) => {
            let settings = payload
                .entry("voice_setting")
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or_else(|| invalid("MiniMax voice_setting must be an object"))?;
            settings.insert("voice_id".into(), json!(id));
        }
        VoiceData::ReferenceAudio { samples }
            if matches!(model, CHATTERBOX | CHATTERBOX_TURBO | F5_TTS) =>
        {
            let [sample] = samples.as_slice() else {
                return Err(invalid(
                    "this speech model requires exactly one reference recording",
                ));
            };
            if model == F5_TTS {
                payload.remove("ref_text");
                if let Some(text) = &sample.transcript {
                    payload.insert("ref_text".into(), json!(text));
                }
            }
        }
        VoiceData::ReferenceAudio { samples } if model == SEED_AUDIO => {
            let [sample] = samples.as_slice() else {
                return Err(invalid(
                    "Seed Audio speech requires one reference recording",
                ));
            };
            if !matches!(
                sample.audio().inline_len()?.0,
                "audio/mpeg" | "audio/wav" | "audio/x-wav"
            ) || sample.audio().inline_len()?.1 > 15_000_000
            {
                return Err(invalid(
                    "Seed Audio accepts an MP3 or WAV reference up to 15 MB",
                ));
            }
            payload.remove("image_url");
        }
        VoiceData::Id(id)
            if !matches!(model, CHATTERBOX | CHATTERBOX_TURBO | F5_TTS | SEED_AUDIO) =>
        {
            payload.insert("voice".into(), json!(id));
        }
        VoiceData::Embedding {
            format,
            reference_text,
            ..
        } if model == SPEECH && format == FORMAT => {
            if let Some(text) = reference_text {
                payload.insert("reference_text".into(), json!(text));
            }
        }
        _ => {
            return Err(RathError::unsupported(
                Provider::Fal,
                "selected voice representation",
            ));
        }
    }
    Ok(())
}

/// Attaches validated voice media only when constructing the final submission body.
pub(super) fn encode_speech_media(
    model: &str,
    voice: &Voice,
    payload: &mut Map<String, Value>,
) -> Result<(), RathError> {
    match &voice.data {
        VoiceData::ReferenceAudio { samples } => {
            if let [sample] = samples.as_slice() {
                let value = sample_uri(sample)?;
                match model {
                    SEED_AUDIO => payload.insert("audio_urls".into(), Value::Array(vec![value])),
                    F5_TTS => payload.insert("ref_audio_url".into(), value),
                    _ => payload.insert("audio_url".into(), value),
                };
            }
        }
        VoiceData::Embedding { data, .. } => {
            payload.insert(
                "speaker_voice_embedding_file_url".into(),
                json!(format!(
                    "data:application/octet-stream;base64,{}",
                    STANDARD.encode(data)
                )),
            );
        }
        VoiceData::Id(_) => {}
    }
    Ok(())
}

/// Maps only supported base language tags; regional accent is not inferred from a language.
fn qwen_language(tag: &str) -> Result<&'static str, RathError> {
    match tag {
        "en" => Ok("English"),
        "zh" => Ok("Chinese"),
        "es" => Ok("Spanish"),
        "fr" => Ok("French"),
        "de" => Ok("German"),
        "it" => Ok("Italian"),
        "ja" => Ok("Japanese"),
        "ko" => Ok("Korean"),
        "pt" => Ok("Portuguese"),
        "ru" => Ok("Russian"),
        _ => Err(invalid("unsupported Qwen language tag")),
    }
}

/// Encodes an already validated typed reference recording for Fal.
fn sample_uri(sample: &VoiceSample) -> Result<Value, RathError> {
    Ok(json!(crate::core::media::audio(sample.audio(), false)?))
}

/// Downloads opaque model data without credentials, rejecting empty or non-binary responses.
async fn download(client: &FalClient<()>, url: reqwest::Url) -> Result<Vec<u8>, RathError> {
    let response = http::send(
        client.http.get(url),
        Provider::Fal,
        "embedding download",
        &[&client.api_key],
    )
    .await?;
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .split(';')
        .next()
        .unwrap_or_default()
        .to_owned();
    http::read_checked(
        response,
        Provider::Fal,
        "embedding download",
        &[&client.api_key],
        |bytes| {
            if bytes.is_empty()
                || !matches!(
                    mime.as_str(),
                    "application/octet-stream" | "application/x-safetensors"
                )
            {
                return Err(queue::failed("speaker embedding bytes"));
            }
            Ok(())
        },
    )
    .await
}
