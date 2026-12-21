//! WaveSpeed audio input contracts and capability-specific prediction results.

use super::{Backend, response};
use crate::audio::{
    generation::{AudioData, AudioInput, AudioResponse},
    music::{MusicBackend, MusicClient, MusicOptions, MusicRequest},
    sound::{SoundBackend, SoundClient, SoundOptions, SoundRequest},
    speech::{
        SpeechBackend, SpeechClient, SpeechInput, SpeechOptions, SpeechRequest, SpeechResponse,
    },
    stt::{SttBackend, SttClient, SttOptions, SttRequest, SttResponse},
    voice::VoiceData,
};
use crate::core::error::http;
use crate::registry::Translator;
use crate::{
    ErrorKind, JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError, Submission,
};
use ::http::HeaderMap;
use serde_json::Value;
use std::sync::Arc;

const SPEECH: &str = "speech generation";
const SOUND: &str = "sound generation";
const MUSIC: &str = "music generation";
const STT: &str = "speech transcription";

fn missing_mapping(operation: &str) -> RathError {
    RathError::new(
        ErrorKind::UnsupportedCapability,
        format!(
            "no verified WaveSpeed {operation} mapping for this model; register a model translator or a custom factory"
        ),
    )
}

pub(in crate::providers) fn speech(
    url: &ModelUrl,
    options: SpeechOptions,
) -> Result<SpeechClient, RathError> {
    let mapping: Arc<dyn Translator<SpeechRequest>> =
        options.translator.ok_or_else(|| missing_mapping(SPEECH))?;
    Ok(SpeechClient::from_backend(Backend::new(
        url,
        options.provider_config,
        mapping,
        SPEECH,
    )?))
}

pub(in crate::providers) fn sound(
    url: &ModelUrl,
    options: SoundOptions,
) -> Result<SoundClient, RathError> {
    let mapping: Arc<dyn Translator<SoundRequest>> =
        options.translator.ok_or_else(|| missing_mapping(SOUND))?;
    Ok(SoundClient::from_backend(Backend::new(
        url,
        options.provider_config,
        mapping,
        SOUND,
    )?))
}

pub(in crate::providers) fn music(
    url: &ModelUrl,
    options: MusicOptions,
) -> Result<MusicClient, RathError> {
    let mapping: Arc<dyn Translator<MusicRequest>> =
        options.translator.ok_or_else(|| missing_mapping(MUSIC))?;
    Ok(MusicClient::from_backend(Backend::new(
        url,
        options.provider_config,
        mapping,
        MUSIC,
    )?))
}

pub(in crate::providers) fn stt(
    url: &ModelUrl,
    options: SttOptions,
) -> Result<SttClient, RathError> {
    let mapping: Arc<dyn Translator<SttRequest>> =
        options.translator.ok_or_else(|| missing_mapping(STT))?;
    Ok(SttClient::from_backend(Backend::new(
        url,
        options.provider_config,
        mapping,
        STT,
    )?))
}

fn hosted(audio: &AudioData) -> Result<(), RathError> {
    match audio {
        AudioData::Url { url } => crate::core::media::url(url).map(drop),
        _ => Err(hosted_error()),
    }
}

fn hosted_error() -> RathError {
    RathError::new(
        ErrorKind::UnsupportedCapability,
        "WaveSpeed requires hosted media URLs; use rath::wavespeed::upload first",
    )
}

fn hosted_input(input: &AudioInput, references: &[AudioData]) -> Result<(), RathError> {
    match input {
        AudioInput::AudioToAudio { audio } => hosted(audio)?,
        AudioInput::ImageToAudio { image } => match image {
            crate::images::ImageData::Url { url } => {
                crate::core::media::url(url)?;
            }
            _ => return Err(hosted_error()),
        },
        AudioInput::VideoToAudio { video } => match video {
            crate::video::VideoData::Url { url } => {
                crate::core::media::url(url)?;
            }
            _ => return Err(hosted_error()),
        },
        AudioInput::TextToAudio => {}
    }
    references.iter().try_for_each(hosted)
}

impl<M: ?Sized> Backend<M> {
    fn audio_fields<R>(
        &self,
        request: &R,
        overrides: Option<&Value>,
        validation_only: bool,
        operation: &'static str,
    ) -> Result<Value, RathError>
    where
        M: Translator<R>,
    {
        crate::registry::translation::fields_with_mode(
            self.translator.as_ref(),
            &self.model,
            request,
            self.defaults.as_ref(),
            overrides,
            validation_only,
        )
        .map(Value::Object)
        .map_err(|error| self.error(operation, error))
    }

    async fn audio_submit<R, T>(
        &self,
        request: &R,
        overrides: Option<&Value>,
        webhook: Option<&str>,
        headers: &HeaderMap,
        operation: &'static str,
        job_operation: JobOperation,
    ) -> Result<Submission<T>, RathError>
    where
        M: Translator<R>,
    {
        let fields = self.audio_fields(request, overrides, false, operation)?;
        let (id, _) = self.submit_job(fields, webhook, headers, operation).await?;
        self.receipt(id, job_operation).map(Submission::Queued)
    }

    async fn audio_poll<T>(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
        expected: &JobOperation,
        operation: &'static str,
        decode: impl FnOnce(&Value) -> Result<T, RathError>,
    ) -> Result<JobStatus<T>, RathError> {
        self.validate_receipt(receipt, expected, operation)?;
        self.read_decoded(&receipt.id, headers, operation, decode)
            .await
    }

    fn audio_result(
        &self,
        receipt: &JobReceipt,
        job: &Value,
        projection: Option<&crate::registry::FileResult>,
    ) -> Result<AudioResponse, RathError> {
        let urls = response::projected_urls(
            &self.provider,
            job,
            &self.key,
            projection,
            "audio/",
            "audio/mpeg",
        )?;
        let result = AudioResponse::from_audios(
            urls.into_iter().map(|url| AudioData::Url { url }).collect(),
        )?;
        let count = match receipt.operation {
            JobOperation::Music { count } => count,
            _ => None,
        };
        result.check_count(count)?;
        Ok(result
            .with_provider(Provider::WaveSpeed)
            .with_provider_model(&self.model)
            .with_provider_request_id(&receipt.id)
            .with_raw_metadata(job.clone()))
    }
}

impl Backend<dyn Translator<SpeechRequest>> {
    fn check(&self, request: &SpeechRequest) -> Result<(), RathError> {
        super::super::speech::validate_translated_input(
            Provider::WaveSpeed,
            &self.model,
            self.translator.voice_scope(),
            request,
        )?;
        if let SpeechInput::SpeechToSpeech { audio } = request.input() {
            hosted(audio)?;
        }
        if let Some(voice) = request.voice()
            && let VoiceData::ReferenceAudio { samples } = &voice.data
        {
            for sample in samples {
                hosted(sample.audio())?;
            }
        }
        Ok(())
    }

    async fn speech_result(
        &self,
        receipt: &JobReceipt,
        url: String,
    ) -> Result<SpeechResponse, RathError> {
        // Never forward the WaveSpeed bearer key to the output CDN.
        let secrets = [self.key.as_str(), url.as_str()];
        let response =
            http::send(self.http.get(&url), Provider::WaveSpeed, SPEECH, &secrets).await?;
        let mime = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .filter(|mime| crate::audio::voice::valid_audio_mime(mime))
            .map(str::to_owned);
        let data = http::read_checked(response, Provider::WaveSpeed, SPEECH, &secrets, |bytes| {
            if bytes.is_empty() || mime.is_none() {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "WaveSpeed speech download requires nonempty audio and an audio content type",
                ));
            }
            Ok(())
        })
        .await?;
        let mime = mime.ok_or_else(|| {
            RathError::new(
                ErrorKind::InvalidResponse,
                "missing WaveSpeed speech content type",
            )
        })?;
        Ok(SpeechResponse::new(mime, data)
            .with_provider(Provider::WaveSpeed)
            .with_provider_model(&self.model)
            .with_provider_request_id(&receipt.id))
    }
}

impl SpeechBackend for Backend<dyn Translator<SpeechRequest>> {
    fn validate(&self, request: &SpeechRequest) -> Result<(), RathError> {
        self.check(request)
            .map_err(|error| self.error(SPEECH, error))?;
        self.audio_fields(request, request.provider_config(), true, SPEECH)
            .map(drop)
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }
    async fn submit(
        &self,
        request: &SpeechRequest,
    ) -> Result<Submission<SpeechResponse>, RathError> {
        self.submit_with_headers(request, &HeaderMap::new()).await
    }
    async fn submit_with_headers(
        &self,
        request: &SpeechRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<SpeechResponse>, RathError> {
        self.audio_submit(
            request,
            request.provider_config(),
            request.webhook_url(),
            headers,
            SPEECH,
            JobOperation::Speech,
        )
        .await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<SpeechResponse>, RathError> {
        self.poll_with_headers(receipt, &HeaderMap::new()).await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<SpeechResponse>, RathError> {
        self.audio_poll(receipt, headers, &JobOperation::Speech, SPEECH, |job| {
            let mut urls = response::projected_urls(
                &self.provider,
                job,
                &self.key,
                self.translator.file_result(),
                "audio/",
                "audio/mpeg",
            )?;
            if urls.len() != 1 {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "expected one speech audio output",
                ));
            }
            Ok((urls.remove(0), job.clone()))
        })
        .await?
        .finish(|(url, job)| async {
            self.speech_result(receipt, url)
                .await
                .map(|result| result.with_raw_metadata(job))
                .map_err(|error| {
                    self.error(SPEECH, error)
                        .with_request_id(&receipt.id, &[&self.key])
                })
        })
        .await
    }
}

// Each capability supplies its own input check and operation binding; submission and recovery
// use exactly the same transport and result decoder.
macro_rules! queued_audio {
    ($backend:ident, $request:ty, $operation:expr, $receipt:expr, $expected:expr, $output:ty, $validate:expr, $decode:expr) => {
        impl $backend for Backend<dyn Translator<$request>> {
            fn validate(&self, request: &$request) -> Result<(), RathError> {
                ($validate)(request).map_err(|error| self.error($operation, error))?;
                self.audio_fields(request, request.provider_config.as_ref(), true, $operation)
                    .map(drop)
            }
            fn supports_webhook_url(&self) -> bool {
                true
            }
            async fn submit(&self, request: &$request) -> Result<Submission<$output>, RathError> {
                self.submit_with_headers(request, &HeaderMap::new()).await
            }
            async fn submit_with_headers(
                &self,
                request: &$request,
                headers: &HeaderMap,
            ) -> Result<Submission<$output>, RathError> {
                self.audio_submit(
                    request,
                    request.provider_config.as_ref(),
                    request.webhook_url.as_deref(),
                    headers,
                    $operation,
                    ($receipt)(request),
                )
                .await
            }
            async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<$output>, RathError> {
                self.poll_with_headers(receipt, &HeaderMap::new()).await
            }
            async fn poll_with_headers(
                &self,
                receipt: &JobReceipt,
                headers: &HeaderMap,
            ) -> Result<JobStatus<$output>, RathError> {
                self.audio_poll(receipt, headers, &$expected, $operation, |job| {
                    ($decode)(self, receipt, job)
                })
                .await
            }
        }
    };
}

queued_audio!(
    SoundBackend,
    SoundRequest,
    SOUND,
    |_: &SoundRequest| JobOperation::Sound,
    JobOperation::Sound,
    AudioResponse,
    |request: &SoundRequest| hosted_input(request.input(), request.references()),
    |backend: &Backend<dyn Translator<SoundRequest>>, receipt, job| backend.audio_result(
        receipt,
        job,
        backend.translator.file_result()
    )
);
queued_audio!(
    MusicBackend,
    MusicRequest,
    MUSIC,
    |request: &MusicRequest| JobOperation::Music {
        count: request.settings().count()
    },
    JobOperation::Music { count: None },
    AudioResponse,
    |request: &MusicRequest| hosted_input(request.input(), request.references()),
    |backend: &Backend<dyn Translator<MusicRequest>>, receipt, job| backend.audio_result(
        receipt,
        job,
        backend.translator.file_result()
    )
);
queued_audio!(
    SttBackend,
    SttRequest,
    STT,
    |_: &SttRequest| JobOperation::Transcription,
    JobOperation::Transcription,
    SttResponse,
    |request: &SttRequest| hosted(request.audio()),
    |backend: &Backend<dyn Translator<SttRequest>>, receipt: &JobReceipt, job: &Value| {
        let text_field = "text";
        let projected = backend
            .translator
            .text_result()
            .map(|result| result.project(job))
            .transpose()?
            .flatten();
        let text = projected
            .or_else(|| {
                job["outputs"]
                    .as_array()
                    .and_then(|items| match items.as_slice() {
                        [output] => output.get(text_field).and_then(Value::as_str),
                        _ => None,
                    })
            })
            .ok_or_else(|| {
                RathError::new(
                    ErrorKind::InvalidResponse,
                    format!(
                        "expected one structured WaveSpeed transcript output with {text_field}"
                    ),
                )
            })?;
        Ok(SttResponse::new(text.into())
            .with_provider(Provider::WaveSpeed)
            .with_provider_model(&backend.model)
            .with_provider_request_id(&receipt.id)
            .with_raw_metadata(job.clone()))
    }
);
