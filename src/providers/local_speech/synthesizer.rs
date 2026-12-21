use super::{failed, invalid, native_path, no_request_config, setup, unsupported, worker_failed};
use crate::{
    ErrorKind, ModelUrl, Provider, RathError, Submission,
    audio::{
        generation::pcm16_wav,
        speech::{
            SpeechBackend, SpeechClient, SpeechFormat, SpeechOptions, SpeechRequest, SpeechResponse,
        },
        voice::VoiceData,
    },
    downloads::Package,
};
use serde_json::json;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsSupertonicModelConfig,
};
use std::{collections::HashSet, path::Path, sync::Arc};
use uccharan::{Lang, Options, Phonemizer, profile::Profile};

/// Loads the verified pinned CPU model once. All per-utterance controls stay local.
pub(in crate::providers) async fn speech(
    url: &ModelUrl,
    options: SpeechOptions,
) -> Result<SpeechClient, RathError> {
    let package = match url {
        url if crate::local_models::matches(url, crate::local_models::SUPERTONIC_3) => {
            Package::Supertonic3
        }
        url if crate::local_models::matches(url, crate::local_models::KOKORO) => Package::Kokoro,
        _ => {
            return Err(unsupported(
                Provider::Sherpa,
                "unknown local speech model; use local_models",
            ));
        }
    };
    let (directory, threads) =
        setup(package, options.model_dir, options.provider_config.as_ref()).await?;
    let model =
        tokio::task::spawn_blocking(move || SherpaModel::load(package, &directory, threads))
            .await
            .map_err(worker_failed)??;
    Ok(SpeechClient::from_backend(Backend {
        model: Arc::new(model),
        package,
        locator: url.model().to_owned(),
    }))
}

struct Utterance<'a> {
    text: &'a str,
    language: &'a str,
    speaker: i32,
    speed: f32,
}

/// Native Kokoro voice names use the first letter for their frontend dialect.
fn kokoro_language(voice: &str) -> Result<&'static str, RathError> {
    match voice.as_bytes().first() {
        Some(b'a') => Ok("en-us"),
        Some(b'b') => Ok("en-gb"),
        Some(b'h') => Ok("hi"),
        _ => Err(unsupported(
            Provider::Sherpa,
            "Kokoro voice language; English and Hindi are available",
        )),
    }
}

fn accepts_language(actual: &str, requested: &str) -> bool {
    actual == requested
        || (actual.starts_with("en-") && requested == "en")
        || (actual == "hi" && requested == "hi-in")
}

fn voice_and_language(package: Package, request: &SpeechRequest) -> Result<(i32, &str), RathError> {
    let (scope, default) = match package {
        Package::Kokoro => ("sherpa/kokoro-82m", "af_heart"),
        Package::Supertonic3 => ("sherpa/supertonic-3", "F1"),
        _ => return Err(unsupported(Provider::Sherpa, "local synthesis package")),
    };
    let explicit_voice = match request.voice() {
        Some(voice) => {
            voice.validate(scope)?;
            match &voice.data {
                VoiceData::Id(id) => Some(id.as_str()),
                _ => {
                    return Err(unsupported(
                        Provider::Sherpa,
                        "local speech requires a preset voice ID",
                    ));
                }
            }
        }
        None => None,
    };
    let language = request.language();
    if let Some(language) = language
        && !package
            .speech_languages()
            .split_ascii_whitespace()
            .any(|tag| tag == language)
    {
        return Err(unsupported(
            Provider::Sherpa,
            "requested speech language on this local model",
        ));
    }
    let voice = if let Some(voice) = explicit_voice {
        voice
    } else if let (Some(requested), Package::Kokoro) = (language, package)
        && !accepts_language(kokoro_language(default)?, requested)
    {
        package
            .speech_voices()
            .find(|name| {
                kokoro_language(name).is_ok_and(|actual| accepts_language(actual, requested))
            })
            .ok_or_else(|| unsupported(Provider::Sherpa, "Kokoro voice for requested language"))?
    } else {
        default
    };
    if !package.speech_voices().any(|available| available == voice) {
        return Err(invalid("voice ID is unavailable in the pinned local model"));
    }
    let speaker = package
        .voices()
        .split_ascii_whitespace()
        .position(|name| name == voice)
        .ok_or_else(|| invalid("unknown voice ID in the pinned model"))? as i32;
    let language = if package == Package::Kokoro {
        let native = kokoro_language(voice)?;
        if language.is_some_and(|requested| !accepts_language(native, requested)) {
            return Err(invalid("Kokoro voice and speech language disagree"));
        }
        native
    } else {
        language.unwrap_or("na")
    };
    Ok((speaker, language))
}

fn prepare(package: Package, request: &SpeechRequest) -> Result<Utterance<'_>, RathError> {
    no_request_config(request.provider_config())?;
    let text = request.text_input()?;
    if text.trim().is_empty() || text.contains('\0') {
        return Err(invalid("speech text must be nonempty and contain no NUL"));
    }
    if request.instructions().is_some() {
        return Err(unsupported(
            Provider::Sherpa,
            "delivery instructions for preset local speech",
        ));
    }
    if request.format().is_some_and(|value| value != "wav")
        || request
            .settings()
            .format()
            .is_some_and(|value| value != SpeechFormat::Wav)
    {
        return Err(unsupported(
            Provider::Sherpa,
            "local speech encoding; WAV is available",
        ));
    }
    let speed = request.settings().speed().unwrap_or(1.0);
    if !(0.5..=2.0).contains(&speed) {
        return Err(unsupported(
            Provider::Sherpa,
            "speech speed outside the range 0.5 to 2.0",
        ));
    }
    let (speaker, language) = voice_and_language(package, request)?;
    if package == Package::Kokoro {
        check_kokoro_text(text)?;
    }
    Ok(Utterance {
        text,
        language,
        speaker,
        speed: speed as f32,
    })
}

/// Avoid routing arbitrary scripts to an unavailable phonemizer pack.
fn check_kokoro_text(text: &str) -> Result<(), RathError> {
    if text.chars().any(|c| c.is_alphabetic() && !matches!(c as u32, 0x0041..=0x007a | 0x00c0..=0x024f | 0x0900..=0x097f | 0xa8e0..=0xa8ff)) {
        return Err(unsupported(Provider::Sherpa, "Kokoro text outside Latin and Devanagari scripts"));
    }
    Ok(())
}

pub(super) struct RenderedAudio {
    pub(super) rate: u32,
    pub(super) samples: Vec<f32>,
}

/// The operation-local inference boundary, shared by the real and mock model implementations.
trait SpeechModel: Send + Sync + 'static {
    fn generate(
        &self,
        text: &str,
        language: &str,
        speaker: i32,
        speed: f32,
    ) -> Result<RenderedAudio, RathError>;
}

struct Backend<M> {
    model: Arc<M>,
    package: Package,
    locator: String,
}

impl<M: SpeechModel> SpeechBackend for Backend<M> {
    fn validate(&self, request: &SpeechRequest) -> Result<(), RathError> {
        prepare(self.package, request)
            .map(drop)
            .map_err(|error| error.with_context(Provider::Sherpa, "synthesize local speech"))
    }

    async fn submit(
        &self,
        request: &SpeechRequest,
    ) -> Result<Submission<SpeechResponse>, RathError> {
        let input = prepare(self.package, request)?;
        let model = Arc::clone(&self.model);
        let text = input.text.to_owned();
        let language = input.language.to_owned();
        let (speaker, speed) = (input.speaker, input.speed);
        let data = tokio::task::spawn_blocking(move || {
            let result = model.generate(&text, &language, speaker, speed)?;
            encode_wav(result)
        })
        .await
        .map_err(worker_failed)
        .and_then(|result| result)
        .map_err(|error| error.with_context(Provider::Sherpa, "synthesize local speech"))?;
        Ok(Submission::Complete(
            SpeechResponse::new("audio/wav".into(), data)
                .with_provider(Provider::Sherpa)
                .with_provider_model(&self.locator),
        ))
    }
}

/// Convert the model's finite floating-point samples to standard signed PCM16.
fn encode_wav(audio: RenderedAudio) -> Result<Vec<u8>, RathError> {
    if audio.rate == 0 || audio.samples.is_empty() || audio.samples.iter().any(|s| !s.is_finite()) {
        return Err(RathError::new(
            ErrorKind::InvalidResponse,
            "local TTS returned invalid PCM samples or sample rate",
        ));
    }
    let mut pcm = Vec::new();
    let bytes = audio
        .samples
        .len()
        .checked_mul(2)
        .filter(|n| *n <= u32::MAX as usize - 36)
        .ok_or_else(|| invalid("local TTS output exceeds WAV container size"))?;
    pcm.try_reserve_exact(bytes).map_err(|e| {
        failed("cannot allocate speech PCM")
            .with_source(RathError::from_native_error(ErrorKind::Other, &e))
    })?;
    for sample in audio.samples {
        let sample = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    pcm16_wav(pcm, audio.rate)
}

/// A reusable model handle; Kokoro also owns its phonemizer and vocabulary.
struct SherpaModel {
    engine: OfflineTts,
    frontend: Option<KokoroFrontend>,
}

struct KokoroFrontend {
    phonemizer: Phonemizer,
    vocabulary: HashSet<char>,
}

impl SherpaModel {
    fn load(package: Package, dir: &Path, threads: i32) -> Result<Self, RathError> {
        let path = |name: &str| native_path(dir, name).map(Some);
        let mut config = OfflineTtsConfig::default();
        config.model.provider = Some("cpu".into());
        config.model.num_threads = threads;
        let frontend = match package {
            Package::Supertonic3 => {
                config.model.supertonic = OfflineTtsSupertonicModelConfig {
                    duration_predictor: path("duration_predictor.int8.onnx")?,
                    text_encoder: path("text_encoder.int8.onnx")?,
                    vector_estimator: path("vector_estimator.int8.onnx")?,
                    vocoder: path("vocoder.int8.onnx")?,
                    tts_json: path("tts.json")?,
                    unicode_indexer: path("unicode_indexer.bin")?,
                    voice_style: path("voice.bin")?,
                };
                None
            }
            Package::Kokoro => {
                config.model.kokoro = OfflineTtsKokoroModelConfig {
                    model: path("model.onnx")?,
                    voices: path("voices.bin")?,
                    tokens: path("tokens.txt")?,
                    ..Default::default()
                };
                Some(KokoroFrontend::load(dir)?)
            }
            _ => return Err(unsupported(Provider::Sherpa, "local synthesis package")),
        };
        let engine = OfflineTts::create(&config)
            .ok_or_else(|| failed("Sherpa-ONNX failed to load verified speech weights"))?;
        if engine.num_speakers() != package.voices().split_ascii_whitespace().count() as i32
            || engine.sample_rate() <= 0
        {
            return Err(failed(
                "loaded local model has unexpected speaker count or sample rate",
            ));
        }
        Ok(Self { engine, frontend })
    }
}

impl KokoroFrontend {
    fn load(dir: &Path) -> Result<Self, RathError> {
        let text = std::fs::read_to_string(dir.join("tokens.txt"))
            .map_err(|e| RathError::from_native_error(ErrorKind::Other, &e))?;
        let vocabulary: HashSet<char> = text
            .lines()
            .filter_map(|line| {
                let (symbol, _) = line.rsplit_once(' ')?;
                let mut chars = symbol.chars();
                let first = chars.next()?;
                chars.next().is_none().then_some(first)
            })
            .collect();
        if vocabulary.is_empty() {
            return Err(invalid("Kokoro phoneme vocabulary is empty"));
        }
        let phonemizer = Phonemizer::new();
        for language in [Lang::EnUs, Lang::EnGb, Lang::Hi] {
            phonemizer.ensure(language).map_err(|e| {
                failed("could not initialize Kokoro pronunciation data")
                    .with_source(RathError::from_native_error(ErrorKind::Other, &e))
            })?;
        }
        Ok(Self {
            phonemizer,
            vocabulary,
        })
    }
    fn codepoints(&self, text: &str, language: &str) -> Result<Vec<Vec<i32>>, RathError> {
        let lang = match language {
            "en-us" => Lang::EnUs,
            "en-gb" => Lang::EnGb,
            "hi" => Lang::Hi,
            _ => return Err(unsupported(Provider::Sherpa, "Kokoro phonemizer language")),
        };
        let phonemes = self
            .phonemizer
            .render(text, &Options::new(lang), Profile::Kokoro, true);
        if phonemes.trim().is_empty() {
            return Err(invalid("Kokoro produced no phonemes for speech text"));
        }
        if let Some(symbol) = phonemes
            .chars()
            .find(|symbol| !self.vocabulary.contains(symbol))
        {
            return Err(invalid(format!(
                "Kokoro phonemizer produced an unsupported symbol U+{:04X}",
                symbol as u32
            )));
        }
        phoneme_chunks(&phonemes)
    }
}

/// Keep each native Kokoro invocation below the model context window, without dropping any words.
fn phoneme_chunks(phonemes: &str) -> Result<Vec<Vec<i32>>, RathError> {
    const WINDOW: usize = 400;
    let mut chunks = Vec::new();
    let mut chunk = Vec::new();
    for word in phonemes.split_whitespace() {
        let len = word.chars().count();
        if len > WINDOW {
            return Err(invalid(
                "one phonemized word exceeds the Kokoro context window",
            ));
        }
        if !chunk.is_empty() && chunk.len() + 1 + len > WINDOW {
            chunks.push(std::mem::take(&mut chunk));
        }
        if !chunk.is_empty() {
            chunk.push(' ' as i32);
        }
        chunk.extend(word.chars().map(|c| c as i32));
    }
    if !chunk.is_empty() {
        chunks.push(chunk);
    }
    Ok(chunks)
}

impl SpeechModel for SherpaModel {
    fn generate(
        &self,
        text: &str,
        language: &str,
        speaker: i32,
        speed: f32,
    ) -> Result<RenderedAudio, RathError> {
        let mut config = GenerationConfig {
            sid: speaker,
            speed,
            num_steps: 8,
            ..Default::default()
        };
        if let Some(frontend) = &self.frontend {
            config.phoneme_codepoints = Some(frontend.codepoints(text, language)?);
        } else {
            config.extra = Some(std::collections::HashMap::from([(
                "lang".into(),
                json!(language),
            )]));
        }
        let audio = self
            .engine
            .generate_with_config(text, &config, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| failed("Sherpa-ONNX speech inference failed"))?;
        let rate = u32::try_from(audio.sample_rate())
            .map_err(|_| failed("invalid local speech sample rate"))?;
        Ok(RenderedAudio {
            rate,
            samples: audio.samples().to_vec(),
        })
    }
}

#[cfg(test)]
#[path = "tests/synthesizer.rs"]
mod tests;
