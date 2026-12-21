//! Local Whisper inference with operation-local decoder state and complete audio.
use super::{decode, failed, invalid, no_request_config, setup, unsupported, worker_failed};
use crate::{
    ErrorKind, ModelUrl, Provider, RathError, Submission,
    audio::stt::{SttBackend, SttClient, SttOptions, SttRequest, SttResponse},
    downloads::Package,
};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub(in crate::providers) async fn transcription(
    url: &ModelUrl,
    options: SttOptions,
) -> Result<SttClient, RathError> {
    if !crate::local_models::matches(url, crate::local_models::WHISPER_TURBO) {
        return Err(unsupported(
            Provider::Whisper,
            "unknown local transcription model; use local_models",
        ));
    }
    let (directory, threads) = setup(
        Package::WhisperTurbo,
        options.model_dir,
        options.provider_config.as_ref(),
    )
    .await?;
    let context = tokio::task::spawn_blocking(move || WhisperModel::load(&directory))
        .await
        .map_err(worker_failed)??;
    Ok(SttClient::from_backend(Backend {
        model: Arc::new(context),
        threads,
        locator: url.model().to_owned(),
    }))
}

fn prepare(request: &SttRequest) -> Result<Option<&str>, RathError> {
    no_request_config(request.provider_config.as_ref())?;
    let Some(language) = request.settings().language() else {
        return Ok(None);
    };
    let code = if language == "jv" { "jw" } else { language };
    // Use the runtime's own language vocabulary; accept codes, not expanded language names.
    let supported = !code.contains('\0')
        && whisper_rs::get_lang_id(code)
            .and_then(whisper_rs::get_lang_str)
            .is_some_and(|native| native == code);
    if !supported {
        return Err(unsupported(
            Provider::Whisper,
            "requested transcription language",
        ));
    }
    Ok(Some(code))
}

struct Recognition {
    text: String,
    metadata: Value,
}

trait Recognizer: Send + Sync + 'static {
    fn recognize(
        &self,
        samples: &[f32],
        language: Option<&str>,
        threads: i32,
    ) -> Result<Recognition, RathError>;
}

struct Backend<M> {
    model: Arc<M>,
    threads: i32,
    locator: String,
}

impl<M: Recognizer> SttBackend for Backend<M> {
    fn validate(&self, request: &SttRequest) -> Result<(), RathError> {
        prepare(request)
            .and_then(|_| decode::validate(request.audio()))
            .map_err(|error| error.with_context(Provider::Whisper, "transcribe local speech"))
    }

    async fn submit(&self, request: &SttRequest) -> Result<Submission<SttResponse>, RathError> {
        let language = prepare(request)?.map(str::to_owned);
        let model = Arc::clone(&self.model);
        let audio = request.audio().clone();
        let threads = self.threads;
        let recognition = tokio::task::spawn_blocking(move || {
            let samples = decode::pcm16k(audio)?;
            model.recognize(&samples, language.as_deref(), threads)
        })
        .await
        .map_err(worker_failed)
        .and_then(|result| result)
        .map_err(|error| error.with_context(Provider::Whisper, "transcribe local speech"))?;
        Ok(Submission::Complete(
            SttResponse::new(recognition.text)
                .with_provider(Provider::Whisper)
                .with_provider_model(&self.locator)
                .with_raw_metadata(recognition.metadata),
        ))
    }
}

/// The context owns the immutable GGML weights. Every decode obtains a fresh state.
struct WhisperModel {
    context: WhisperContext,
}

impl WhisperModel {
    fn load(directory: &Path) -> Result<Self, RathError> {
        let path = super::native_path(directory, "ggml-large-v3-turbo-q5_0.bin")?;
        let mut parameters = WhisperContextParameters::default();
        parameters.use_gpu(false).flash_attn(true);
        let context = WhisperContext::new_with_params(path, parameters).map_err(whisper_error)?;
        if !context.is_multilingual() {
            return Err(failed("pinned Whisper model is not multilingual"));
        }
        Ok(Self { context })
    }
}

fn whisper_error(error: whisper_rs::WhisperError) -> RathError {
    failed("whisper.cpp operation failed")
        .with_source(RathError::from_native_error(ErrorKind::Other, &error))
}

impl Recognizer for WhisperModel {
    fn recognize(
        &self,
        samples: &[f32],
        language: Option<&str>,
        threads: i32,
    ) -> Result<Recognition, RathError> {
        if samples.is_empty() || samples.len() > i32::MAX as usize {
            return Err(invalid("empty or oversized Whisper PCM input"));
        }
        if let Some(language) = language
            && (language.contains('\0') || whisper_rs::get_lang_id(language).is_none())
        {
            return Err(unsupported(Provider::Whisper, "Whisper input language"));
        }
        let mut state = self.context.create_state().map_err(whisper_error)?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(threads);
        params.set_language(language);
        params.set_translate(false);
        params.set_no_context(true);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_print_special(false);
        state.full(params, samples).map_err(whisper_error)?;
        let mut text = String::new();
        let mut segments = Vec::new();
        for segment in state.as_iter() {
            let words = segment.to_str().map_err(whisper_error)?;
            let start = segment.start_timestamp();
            let end = segment.end_timestamp();
            if start < 0 || end < start {
                return Err(RathError::new(
                    ErrorKind::InvalidResponse,
                    "Whisper returned invalid segment timestamps",
                ));
            }
            text.push_str(words);
            segments.push(json!({"start_seconds":start as f64 /100.0,"end_seconds":end as f64/100.0,"text":words}));
        }
        let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state());
        Ok(Recognition {
            text: text.trim().to_owned(),
            metadata: json!({"language":detected,"requested_language":language,"segments":segments}),
        })
    }
}

#[cfg(test)]
#[path = "tests/transcription.rs"]
mod tests;
