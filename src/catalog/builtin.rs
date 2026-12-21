//! Built-in compatibility declarations. The only remote model catalogue in Rath.
use super::{ModelCatalog, ProtocolPreset};

pub(super) const BINDINGS: &[(&str, ProtocolPreset)] = &[
    (
        "fal:///fal-ai/qwen-3-tts/voice-design/1.7b",
        ProtocolPreset::FalVoiceDesign,
    ),
    (
        "fal:///fal-ai/qwen-3-tts/clone-voice/1.7b",
        ProtocolPreset::FalVoiceClone,
    ),
    (
        "wavespeed:///minimax/voice-clone",
        ProtocolPreset::WaveSpeedVoiceClone,
    ),
    (
        "elevenlabs:///eleven_multilingual_ttv_v2",
        ProtocolPreset::ElevenLabsVoiceDesign,
    ),
    (
        "elevenlabs:///eleven_ttv_v3",
        ProtocolPreset::ElevenLabsVoiceDesign,
    ),
    ("elevenlabs:///ivc", ProtocolPreset::ElevenLabsVoiceClone),
];

pub(super) fn binding(preset: ProtocolPreset) -> super::ProtocolBinding {
    let mut binding = super::ProtocolBinding::new(preset);
    use super::voice::{
        ClonePreview, VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping, VoiceDesignResult,
        VoiceNameMapping, VoiceSampleEncoding,
    };
    use crate::registry::{FileEncoding, FileResult};
    use ProtocolPreset::*;
    binding.parameters.voice_design = match preset {
        FalVoiceDesign => {
            let mut design = VoiceDesignMapping::new(
                "fal/qwen3-tts-1.7b",
                "prompt",
                "text",
                VoiceDesignResult::File {
                    file: FileResult::single("audio")
                        .with_encodings([FileEncoding::HostedFile, FileEncoding::DataUri]),
                },
            );
            design.languages = Some((
                "language".into(),
                [
                    ("en", "English"),
                    ("zh", "Chinese"),
                    ("es", "Spanish"),
                    ("fr", "French"),
                    ("de", "German"),
                    ("it", "Italian"),
                    ("ja", "Japanese"),
                    ("ko", "Korean"),
                    ("pt", "Portuguese"),
                    ("ru", "Russian"),
                ]
                .into_iter()
                .map(|(a, b)| (a.into(), b.into()))
                .collect(),
            ));
            design
                .defaults
                .insert("max_new_tokens".into(), serde_json::json!(2048));
            Some(design)
        }
        ElevenLabsVoiceDesign => {
            let mut design = VoiceDesignMapping::new(
                "elevenlabs/voice-design",
                "voice_description",
                "text",
                VoiceDesignResult::Previews {
                    array: "previews".into(),
                    transcript: "text".into(),
                    token: "generated_voice_id".into(),
                    audio: "audio_base_64".into(),
                    mime: "media_type".into(),
                    registered_scope: "elevenlabs".into(),
                    registered_id: "voice_id".into(),
                },
            );
            design.description_length = Some(20..=1000);
            design.text_length = Some(100..=1000);
            Some(design)
        }
        _ => None,
    };
    binding.parameters.voice_clone = match preset {
        FalVoiceClone => {
            let mut clone = VoiceCloneMapping::single(
                "fal/qwen3-tts-1.7b",
                "audio_url",
                VoiceCloneResult::Embedding {
                    url: crate::registry::FieldPath::nested(["speaker_embedding", "url"]),
                    format: "qwen3-tts-1.7b/safetensors".into(),
                },
            );
            clone.transcript_field = Some("reference_text".into());
            Some(clone)
        }
        WaveSpeedVoiceClone => {
            let mut clone = VoiceCloneMapping::single(
                "wavespeed/minimax",
                "audio",
                VoiceCloneResult::CallerId {
                    preview: FileResult::array("outputs"),
                    echo: Some("custom_voice_id".into()),
                },
            );
            clone.sample_encoding = VoiceSampleEncoding::Https;
            clone.name = Some(VoiceNameMapping {
                field: "custom_voice_id".into(),
                required: true,
                native_allowed: true,
                min_length: 8,
                alphanumeric_id: true,
            });
            clone.noise_reduction = Some("need_noise_reduction".into());
            clone.preview = Some(ClonePreview {
                text_field: "text".into(),
                default_text: "This is a preview of the cloned voice.".into(),
                max_length: Some(2000),
                renderer: Some("speech-02-hd".into()),
            });
            Some(clone)
        }
        ElevenLabsVoiceClone => {
            let mut clone = VoiceCloneMapping::single(
                "elevenlabs",
                "files",
                VoiceCloneResult::Id {
                    field: "voice_id".into(),
                },
            );
            clone.sample_encoding = VoiceSampleEncoding::Multipart;
            clone.max_samples = None;
            clone.name = Some(VoiceNameMapping::required("name"));
            clone.noise_reduction = Some("remove_background_noise".into());
            Some(clone)
        }
        _ => None,
    };
    binding
}

impl ModelCatalog {
    /// Returns the built-in compatibility catalogue for the enabled transports.
    pub fn builtin() -> Self {
        Self::builtin_policies(Self::from_presets(BINDINGS), None)
    }
    pub(crate) fn builtin_for(raw: &str) -> Self {
        let bare = raw.split('?').next().unwrap_or(raw);
        let Ok((provider, path)) = crate::registry::catalogue_pattern(bare) else {
            return Self::new();
        };
        let model = super::canonical_model(&provider, path);
        let selected: Vec<_> = BINDINGS
            .iter()
            .copied()
            .filter(|(locator, preset)| {
                preset.provider() == provider
                    && locator
                        .split_once(":///")
                        .is_some_and(|(_, path)| path == model)
            })
            .collect();
        Self::builtin_policies(Self::from_presets(&selected), Some((&provider, model)))
    }

    fn builtin_audio(mut catalog: Self, selection: Option<(&crate::Provider, &str)>) -> Self {
        use super::{
            AudioDurationMapping, NativeAudioResult, NativeInstrumental, NativeMusicDuration,
            NativeMusicMapping, NativeSoundMapping,
        };
        use ProtocolPreset::*;
        let duration = |field: &str, min, max, milliseconds| AudioDurationMapping {
            field: field.into(),
            seconds: min..=max,
            milliseconds,
        };
        let mp3 = || {
            serde_json::Map::from_iter([(
                "output_format".into(),
                serde_json::json!("mp3_44100_128"),
            )])
        };
        let sound = |preset, mapping| {
            let mut b = super::ProtocolBinding::new(preset);
            b.parameters.sound = Some(mapping);
            b
        };
        let music = |mapping| {
            let mut b = super::ProtocolBinding::new(FalMusic);
            b.parameters.music = Some(mapping);
            b
        };
        let flag = |field: &str| NativeInstrumental::Flag {
            field: field.into(),
        };
        catalog.builtin_models(
            selection,
            "fal-sound/sound",
            || {
                sound(
                    FalSound,
                    NativeSoundMapping {
                        prompt_field: "text".into(),
                        duration: Some(duration("duration_seconds", 0.5, 22.0, false)),
                        loop_field: Some("loop".into()),
                        fixed: mp3(),
                        cue: false,
                        encodings: vec![],
                        result: Default::default(),
                    },
                )
            },
            &["fal:///fal-ai/elevenlabs/sound-effects/v2"],
        );
        catalog.builtin_models(
            selection,
            "fal-sound/sound-v3",
            || {
                sound(
                    FalSound,
                    NativeSoundMapping {
                        prompt_field: "text".into(),
                        duration: Some(duration("duration_seconds", 0.5, 30.0, false)),
                        loop_field: Some("loop".into()),
                        fixed: mp3(),
                        cue: false,
                        encodings: vec![],
                        result: Default::default(),
                    },
                )
            },
            &["fal:///elevenlabs/sound-effects/v3"],
        );
        catalog.builtin_models(
            selection,
            "fal-sound/stable-sfx",
            || {
                sound(
                    FalSound,
                    NativeSoundMapping {
                        prompt_field: "prompt".into(),
                        duration: Some(duration("duration", 1.0, 120.0, false)),
                        loop_field: None,
                        fixed: Default::default(),
                        cue: false,
                        encodings: vec![],
                        result: NativeAudioResult {
                            data_uri: true,
                            octet_stream: true,
                            ..Default::default()
                        },
                    },
                )
            },
            &["fal:///fal-ai/stable-audio-3/small/sfx/text-to-audio"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-sound/cue",
            || {
                sound(
                    OpenRouterSound,
                    NativeSoundMapping {
                        prompt_field: "input".into(),
                        duration: None,
                        loop_field: None,
                        fixed: Default::default(),
                        cue: true,
                        encodings: vec!["mp3".into(), "pcm".into()],
                        result: Default::default(),
                    },
                )
            },
            &["openrouter:///bytedance-seed/seed-audio-1-5"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/music",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Target {
                        mapping: duration("music_length_ms", 3.0, 600.0, true),
                    },
                    instrumental: flag("force_instrumental"),
                    lyrics_field: None,
                    lyrics_required: false,
                    prompt_max_chars: None,
                    forbidden_nonnull: vec![],
                    fixed: mp3(),
                    result: Default::default(),
                })
            },
            &["fal:///fal-ai/elevenlabs/music"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/music-v2",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Target {
                        mapping: duration("music_length_ms", 3.0, 600.0, true),
                    },
                    instrumental: flag("force_instrumental"),
                    lyrics_field: None,
                    lyrics_required: false,
                    prompt_max_chars: None,
                    forbidden_nonnull: vec!["seed".into()],
                    fixed: mp3(),
                    result: Default::default(),
                })
            },
            &["fal:///elevenlabs/music/v2"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/music-v25",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Target {
                        mapping: duration("music_length_ms", 3.0, 600.0, true),
                    },
                    instrumental: flag("force_instrumental"),
                    lyrics_field: None,
                    lyrics_required: false,
                    prompt_max_chars: None,
                    forbidden_nonnull: vec!["seed".into()],
                    fixed: mp3(),
                    result: Default::default(),
                })
            },
            &["fal:///elevenlabs/music/v2.5"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/ace-step",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Target {
                        mapping: duration("duration", 5.0, 240.0, false),
                    },
                    instrumental: flag("instrumental"),
                    lyrics_field: None,
                    lyrics_required: false,
                    prompt_max_chars: None,
                    forbidden_nonnull: vec![],
                    fixed: Default::default(),
                    result: Default::default(),
                })
            },
            &["fal:///fal-ai/ace-step/prompt-to-audio"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/minimax-music-3",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Max {
                        mapping: duration("duration", 1.0, 300.0, false),
                    },
                    instrumental: NativeInstrumental::Lyrics {
                        field: "lyrics".into(),
                        value: "[instrumental]".into(),
                    },
                    lyrics_field: Some("lyrics".into()),
                    lyrics_required: true,
                    prompt_max_chars: None,
                    forbidden_nonnull: vec![],
                    fixed: Default::default(),
                    result: Default::default(),
                })
            },
            &["fal:///minimax/music-3"],
        );
        catalog.builtin_models(
            selection,
            "fal-music/lyria-35",
            || {
                music(NativeMusicMapping {
                    prompt_field: "prompt".into(),
                    duration: NativeMusicDuration::Prompt {
                        prefix: "Target duration: ".into(),
                        suffix: " seconds.\n".into(),
                    },
                    instrumental: NativeInstrumental::Prompt {
                        instruction: "Create instrumental music without vocals or spoken words.\n"
                            .into(),
                    },
                    lyrics_field: None,
                    lyrics_required: false,
                    prompt_max_chars: Some(5000),
                    forbidden_nonnull: vec![],
                    fixed: Default::default(),
                    result: NativeAudioResult {
                        url_string: true,
                        ..Default::default()
                    },
                })
            },
            &["fal:///google/lyria-3.5"],
        );
        catalog
    }
    fn builtin_native_speech(
        mut catalog: Self,
        selection: Option<(&crate::Provider, &str)>,
    ) -> Self {
        use super::{
            NativeSpeechMapping, SpeechControls, SpeechFormats, SpeechSpeed, TranscriptionLanguage,
        };
        use crate::audio::tts::TtsFormat::*;
        use crate::registry::FieldPath;
        use ProtocolPreset::*;
        let speech = |preset, mapping| {
            let mut binding = super::ProtocolBinding::new(preset);
            binding.parameters.speech = Some(mapping);
            binding
        };
        let rate = |field: FieldPath, min, max| {
            Some(SpeechSpeed {
                field,
                range: min..=max,
            })
        };
        let formats = |encodings: &[crate::audio::tts::TtsFormat]| {
            Some(SpeechFormats {
                field: "response_format".into(),
                values: encodings.iter().map(|v| (*v, v.as_str().into())).collect(),
            })
        };
        catalog.builtin_models(
            selection,
            "openai/speech-rate",
            || {
                speech(
                    OpenAiSpeech,
                    NativeSpeechMapping {
                        controls: SpeechControls {
                            speed: rate("speed".into(), 0.25, 4.0),
                            formats: formats(&[Mp3, Wav, Flac]),
                        },
                        ..Default::default()
                    },
                )
            },
            &[
                "openai:///tts-1",
                "openai:///tts-1-hd",
                "openai:///gpt-4o-mini-tts",
            ],
        );
        catalog.builtin_models(
            selection,
            "openrouter-speech/rate",
            || {
                speech(
                    OpenRouterSpeech,
                    NativeSpeechMapping {
                        controls: SpeechControls {
                            speed: rate("speed".into(), 0.25, 4.0),
                            formats: formats(&[Mp3]),
                        },
                        ..Default::default()
                    },
                )
            },
            &["openrouter:///hexgrad/kokoro-82m"],
        );
        catalog.builtin_models(
            selection,
            "gemini/speech-styled",
            || {
                speech(
                    GeminiSpeech,
                    NativeSpeechMapping {
                        gemini_structured_style: true,
                        voice_names: VOICES.iter().map(|v| (*v).into()).collect(),
                        language_tags: LANGUAGES.iter().map(|v| (*v).into()).collect(),
                        default_voice: Some("Kore".into()),
                        output_formats: vec![Wav],
                        legacy_formats: vec!["wav".into(), "pcm".into()],
                        ..Default::default()
                    },
                )
            },
            &[
                "gemini:///gemini-3.8-flash-tts",
                "gemini:///gemini-3.8-flash-lite-tts",
            ],
        );
        catalog.builtin_models(
            selection,
            "gemini/speech-plain",
            || {
                speech(
                    GeminiSpeech,
                    NativeSpeechMapping {
                        gemini_structured_style: false,
                        voice_names: VOICES.iter().map(|v| (*v).into()).collect(),
                        language_tags: LANGUAGES.iter().map(|v| (*v).into()).collect(),
                        default_voice: Some("Kore".into()),
                        output_formats: vec![Wav],
                        legacy_formats: vec!["wav".into(), "pcm".into()],
                        ..Default::default()
                    },
                )
            },
            &[
                "gemini:///gemini-2.5-flash-preview-tts",
                "gemini:///gemini-2.5-pro-preview-tts",
                "gemini:///gemini-3.1-flash-tts-preview",
            ],
        );
        catalog.builtin_models(
            selection,
            "elevenlabs/rate",
            || {
                speech(
                    ElevenLabsSpeech,
                    NativeSpeechMapping {
                        conversion: false,
                        controls: SpeechControls {
                            speed: rate(FieldPath::nested(["voice_settings", "speed"]), 0.7, 1.2),
                            formats: None,
                        },
                        query_formats: vec![(Mp3, "mp3_44100_128".into())],
                        legacy_formats: vec!["mp3_44100_128".into(), "mp3_22050_32".into()],
                        default_format: Some("mp3_44100_128".into()),
                        ..Default::default()
                    },
                )
            },
            &[
                "elevenlabs:///eleven_multilingual_v2",
                "elevenlabs:///eleven_turbo_v2_5",
            ],
        );
        catalog.builtin_models(
            selection,
            "elevenlabs/fixed",
            || {
                speech(
                    ElevenLabsSpeech,
                    NativeSpeechMapping {
                        conversion: false,
                        controls: SpeechControls {
                            speed: None,
                            formats: None,
                        },
                        query_formats: vec![(Mp3, "mp3_44100_128".into())],
                        legacy_formats: vec!["mp3_44100_128".into(), "mp3_22050_32".into()],
                        default_format: Some("mp3_44100_128".into()),
                        ..Default::default()
                    },
                )
            },
            &["elevenlabs:///eleven_v3"],
        );
        catalog.builtin_models(
            selection,
            "elevenlabs/conversion",
            || {
                speech(
                    ElevenLabsSpeech,
                    NativeSpeechMapping {
                        conversion: true,
                        controls: SpeechControls {
                            speed: None,
                            formats: None,
                        },
                        query_formats: vec![(Mp3, "mp3_44100_128".into())],
                        legacy_formats: vec!["mp3_44100_128".into(), "mp3_22050_32".into()],
                        default_format: Some("mp3_44100_128".into()),
                        ..Default::default()
                    },
                )
            },
            &[
                "elevenlabs:///eleven_multilingual_sts_v2",
                "elevenlabs:///eleven_english_sts_v2",
            ],
        );

        let stt = |preset, field: &str, values| {
            let mut binding = super::ProtocolBinding::new(preset);
            binding.parameters.transcription = Some(TranscriptionLanguage {
                field: field.into(),
                values,
            });
            binding
        };
        let whisper = || {
            WHISPER_CODES
                .split_ascii_whitespace()
                .map(|v| (v.into(), v.into()))
                .chain([("jv".into(), "jw".into())])
        };
        catalog.builtin_models(
            selection,
            "fal-stt/wizper",
            || {
                stt(
                    FalTranscription,
                    "language",
                    whisper().chain([("haw".into(), "haw".into())]).collect(),
                )
            },
            &["fal:///fal-ai/wizper"],
        );
        catalog.builtin_models(
            selection,
            "fal-stt/scribe",
            || {
                stt(
                    FalTranscription,
                    "language_code",
                    SCRIBE_CODES
                        .iter()
                        .flat_map(|&(a, b)| [(a.into(), b.into()), (b.into(), b.into())])
                        .chain(
                            "ast ceb fil kea luo nso umb yue"
                                .split_ascii_whitespace()
                                .map(|v| (v.into(), v.into())),
                        )
                        .collect(),
                )
            },
            &["fal:///fal-ai/elevenlabs/speech-to-text/scribe-v2"],
        );
        catalog.builtin_models(
            selection,
            "openai/stt-language",
            || stt(OpenAiTranscription, "language", whisper().collect()),
            &["openai:///whisper-1"],
        );
        catalog
    }
    fn builtin_speech(mut catalog: Self, selection: Option<(&crate::Provider, &str)>) -> Self {
        use super::{
            FalSpeechMapping, NativeSpeechMapping, SpeechControls, SpeechEmbeddingMapping,
            SpeechFormats, SpeechReferenceMapping, SpeechSpeed,
        };
        use crate::audio::tts::TtsFormat::*;
        use crate::registry::FieldPath;
        use serde_json::json;
        let speed = |field: FieldPath, min, max| {
            Some(SpeechSpeed {
                field,
                range: min..=max,
            })
        };
        let formats = |field: FieldPath, values: Vec<(crate::audio::tts::TtsFormat, String)>| {
            Some(SpeechFormats { field, values })
        };
        let bind = |fal, controls| {
            let mut binding = super::ProtocolBinding::new(ProtocolPreset::FalSpeech);
            binding.parameters.speech = Some(NativeSpeechMapping {
                fal: Some(fal),
                controls,
                ..Default::default()
            });
            binding
        };
        let text = |scope: &str, key: &str| FalSpeechMapping::new(scope, key);
        let reference = |field: &str, transcript: Option<&str>| SpeechReferenceMapping {
            field: field.into(),
            array: false,
            transcript: transcript.map(str::to_owned),
            mime_types: vec![],
            max_bytes: None,
            clear: vec![],
        };
        let minimax = || {
            let mut wire = text("fal/minimax/speech-2.8-hd", "prompt");
            wire.voice_id = Some(FieldPath::nested(["voice_setting", "voice_id"]));
            wire.fixed.insert("output_format".into(), json!("url"));
            bind(
                wire,
                SpeechControls {
                    speed: speed(FieldPath::nested(["voice_setting", "speed"]), 0.5, 2.0),
                    formats: formats(
                        FieldPath::nested(["audio_setting", "format"]),
                        vec![(Mp3, "mp3".into()), (Flac, "flac".into())],
                    ),
                },
            )
        };
        let chatterbox = |turbo| {
            let mut wire = text("fal/resemble-ai/chatterbox", "text");
            wire.voice_id = None;
            wire.reference = Some(reference("audio_url", None));
            wire.result_string = turbo;
            bind(wire, Default::default())
        };
        let gemini = || {
            let mut wire = text("fal/google/gemini-3.8-tts", "prompt");
            wire.forbidden_nonnull = vec!["speakers".into(), "turns".into()];
            wire.direction.instructions_field = Some("style_instructions".into());
            bind(wire, Default::default())
        };
        catalog.builtin_models(
            selection,
            "fal-speech/kokoro",
            || {
                bind(
                    text("fal/kokoro/american-english", "prompt"),
                    SpeechControls {
                        speed: speed("speed".into(), 0.1, 5.0),
                        ..Default::default()
                    },
                )
            },
            &["fal:///fal-ai/kokoro/american-english"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/elevenlabs",
            || {
                bind(
                    text("fal/elevenlabs", "text"),
                    SpeechControls {
                        speed: speed("speed".into(), 0.7, 1.2),
                        ..Default::default()
                    },
                )
            },
            &["fal:///fal-ai/elevenlabs/tts/turbo-v2.5"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/elevenlabs-v3",
            || {
                bind(
                    text("fal/elevenlabs", "text"),
                    SpeechControls {
                        formats: formats(
                            "output_format".into(),
                            vec![(Mp3, "mp3_44100_128".into())],
                        ),
                        ..Default::default()
                    },
                )
            },
            &["fal:///fal-ai/elevenlabs/tts/eleven-v3"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/minimax-speech",
            minimax,
            &["fal:///fal-ai/minimax/speech-2.8-hd"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/minimax-turbo",
            minimax,
            &["fal:///fal-ai/minimax/speech-2.8-turbo"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/chatterbox",
            || chatterbox(false),
            &["fal:///fal-ai/chatterbox/text-to-speech"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/chatterbox-turbo",
            || chatterbox(true),
            &["fal:///fal-ai/chatterbox/text-to-speech/turbo"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/f5-tts",
            || {
                let mut wire = text("fal/f5-tts", "gen_text");
                wire.voice_id = None;
                wire.reference = Some(reference("ref_audio_url", Some("ref_text")));
                wire.result_field = "audio_url".into();
                bind(wire, Default::default())
            },
            &["fal:///fal-ai/f5-tts"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/gemini-speech",
            gemini,
            &["fal:///google/gemini-3.8-flash-tts"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/gemini-lite",
            gemini,
            &["fal:///google/gemini-3.8-flash-lite-tts"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/seed-audio",
            || {
                let mut wire = text("fal/bytedance/seed-audio-1.5", "prompt");
                wire.voice_id = None;
                let mut audio = reference("audio_urls", None);
                audio.array = true;
                audio.mime_types = vec![
                    "audio/mpeg".into(),
                    "audio/wav".into(),
                    "audio/x-wav".into(),
                ];
                audio.max_bytes = Some(15_000_000);
                audio.clear = vec!["image_url".into()];
                wire.reference = Some(audio);
                wire.direction.languages = [
                    ("zh", "Chinese"),
                    ("en", "English"),
                    ("ja", "Japanese"),
                    ("ko", "Korean"),
                    ("es-MX", "Mexican Spanish"),
                    ("de", "German"),
                    ("fr", "French"),
                    ("pt-BR", "Brazilian Portuguese"),
                    ("th", "Thai"),
                    ("id", "Indonesian"),
                    ("vi", "Vietnamese"),
                    ("ms", "Malay"),
                    ("ar", "Arabic"),
                    ("es-ES", "European Spanish"),
                    ("pt-PT", "European Portuguese"),
                    ("fil", "Filipino"),
                    ("it", "Italian"),
                    ("ru", "Russian"),
                    ("nl", "Dutch"),
                    ("pl", "Polish"),
                    ("tr", "Turkish"),
                    ("fi", "Finnish"),
                    ("da", "Danish"),
                    ("no", "Norwegian"),
                    ("cs", "Czech"),
                    ("hu", "Hungarian"),
                    ("el", "Greek"),
                    ("ro", "Romanian"),
                    ("hi", "Hindi"),
                ]
                .into_iter()
                .map(|(a, b)| (a.into(), b.into()))
                .collect();
                wire.direction.language_prefix =
                    Some(("[Perform the dialogue in ".into(), ".]\n".into()));
                wire.direction.prepend_instructions = true;
                bind(
                    wire,
                    SpeechControls {
                        speed: speed("speed".into(), 0.5, 2.0),
                        formats: formats(
                            "output_format".into(),
                            vec![(Mp3, "mp3".into()), (Wav, "wav".into())],
                        ),
                    },
                )
            },
            &["fal:///bytedance/seed-audio-1.5/text-to-audio"],
        );
        catalog.builtin_models(
            selection,
            "fal-voice/speech",
            || {
                let mut wire = text("fal/qwen3-tts-1.7b", "text");
                wire.defaults.insert("max_new_tokens".into(), json!(4096));
                wire.embedding = Some(SpeechEmbeddingMapping {
                    field: "speaker_voice_embedding_file_url".into(),
                    format: "qwen3-tts-1.7b/safetensors".into(),
                    transcript: Some("reference_text".into()),
                });
                wire.direction.language_field = Some("language".into());
                wire.direction.languages = [
                    ("en", "English"),
                    ("zh", "Chinese"),
                    ("es", "Spanish"),
                    ("fr", "French"),
                    ("de", "German"),
                    ("it", "Italian"),
                    ("ja", "Japanese"),
                    ("ko", "Korean"),
                    ("pt", "Portuguese"),
                    ("ru", "Russian"),
                ]
                .into_iter()
                .map(|(a, b)| (a.into(), b.into()))
                .collect();
                wire.direction.instructions_field = Some("prompt".into());
                wire.direction.embedding_excludes_instructions = true;
                bind(wire, Default::default())
            },
            &["fal:///fal-ai/qwen-3-tts/text-to-speech/1.7b"],
        );
        catalog.builtin_models(
            selection,
            "fal-speech/voice-changer",
            || {
                crate::audio::speech::SpeechTranslator::convert("audio_url")
                    .with_voice("voice")
                    .with_voice_scope("fal/elevenlabs")
            },
            &["fal:///fal-ai/elevenlabs/voice-changer"],
        );
        catalog
    }
    fn builtin_video(mut catalog: Self, selection: Option<(&crate::Provider, &str)>) -> Self {
        use super::{
            ClosingFrame, FrameCountMapping, LipSyncSelectors, NativeVideoMapping, VideoAudio,
            VideoDurationRule, VideoFrameFields, VideoOutputMapping, VideoRoles,
        };
        use crate::registry::{CanvasMapping, DurationEncoding, DurationField, ExactSizePreset};
        use serde_json::json;
        let ratios = |field: &str, labels: &[&str]| {
            CanvasMapping::default().with_ratio_presets(
                field,
                labels.iter().map(|label| {
                    let (a, b) = label.split_once(':').expect("declared ratio");
                    (
                        a.parse::<u32>().expect("declared ratio"),
                        b.parse::<u32>().expect("declared ratio"),
                        *label,
                    )
                }),
            )
        };
        let ratio_size = |aspect: &str, resolution: &str, sizes: &[(u32, u32, &str)]| {
            sizes
                .iter()
                .flat_map(|(width, height, tier)| {
                    [
                        ExactSizePreset::new(
                            *width,
                            *height,
                            vec![
                                (aspect.into(), json!("16:9")),
                                (resolution.into(), json!(tier)),
                            ],
                        ),
                        ExactSizePreset::new(
                            *height,
                            *width,
                            vec![
                                (aspect.into(), json!("9:16")),
                                (resolution.into(), json!(tier)),
                            ],
                        ),
                    ]
                })
                .collect::<Vec<_>>()
        };
        let flat_size = |field: &str, sizes: &[&str]| {
            sizes
                .iter()
                .map(|label| {
                    let (w, h) = label.split_once('x').expect("declared dimensions");
                    ExactSizePreset::new(
                        w.parse().expect("declared width"),
                        h.parse().expect("declared height"),
                        vec![(field.into(), json!(label))],
                    )
                })
                .collect::<Vec<_>>()
        };
        let duration = |field: &str, min, max, encoding| {
            DurationField::new(field)
                .with_range(min, max)
                .with_encoding(encoding)
        };
        let durations = |field: &str, values: &[f64], encoding| {
            DurationField::new(field)
                .with_allowed_values(values.iter().copied())
                .with_encoding(encoding)
        };
        let frame_fields = |start: &str, end: &str| {
            Some(VideoFrameFields {
                start: start.into(),
                end: end.into(),
            })
        };
        let rule = |field: &str, values: Vec<serde_json::Value>, duration_field: &str, min, max| {
            VideoDurationRule {
                when_field: field.into(),
                when_values: values,
                duration_field: duration_field.into(),
                min_seconds: min,
                max_seconds: max,
            }
        };
        let bind = |preset: ProtocolPreset,
                    roles: VideoRoles,
                    mut output: VideoOutputMapping,
                    frame_fields,
                    reference_duration| {
            let mut binding = super::ProtocolBinding::new(preset);
            if preset == ProtocolPreset::FalVideo {
                output
                    .resolution_conflicts
                    .push(("draft".into(), json!(true)));
            }
            let mut mapping = NativeVideoMapping {
                roles,
                output,
                frame_fields,
                reference_duration,
                ..Default::default()
            };
            if preset == ProtocolPreset::FalVideo {
                if mapping.roles.image_references > 0 || mapping.roles.video_references > 0 {
                    mapping.reference_fields = Some(super::VideoReferenceFields {
                        images: (mapping.roles.image_references > 0).then(|| "image_urls".into()),
                        videos: (mapping.roles.video_references > 0).then(|| "video_urls".into()),
                        task: Some(("task".into(), json!("reference"))),
                    });
                }
                if mapping.roles.motion {
                    mapping.motion_fields = Some(super::MotionTransferFields {
                        image: "image_url".into(),
                        video: "video_url".into(),
                        required_controls: vec![(
                            "character_orientation".into(),
                            vec![json!("image"), json!("video")],
                        )],
                    });
                }
            }
            if preset == ProtocolPreset::GeminiVideo {
                mapping.inline_frame_mime_types = vec!["image/png".into(), "image/jpeg".into()];
                mapping.max_frame_base64_bytes = Some(28_000_000);
            }
            binding.parameters.video = Some(mapping);
            binding
        };
        use ClosingFrame::*;
        use DurationEncoding::*;
        use ProtocolPreset::*;
        catalog.builtin_models(
            selection,
            "fal-video/kling-t2v",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        text: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 3.0, 15.0, SecondsString)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16", "1:1"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///fal-ai/kling-video/v3/pro/text-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/kling-i2v",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 3.0, 15.0, SecondsString)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        ..Default::default()
                    },
                    frame_fields("start_image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///fal-ai/kling-video/v3/pro/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/kling-motion",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        motion: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///fal-ai/kling-video/v3/pro/motion-control"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/motion-26",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        motion: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///fal-ai/kling-video/v2.6/standard/motion-control"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/motion-std",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        motion: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///fal-ai/kling-video/v3/standard/motion-control"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/lip-sync",
            || {
                let mut binding = bind(
                    FalVideo,
                    VideoRoles {
                        lip_sync: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        ..Default::default()
                    },
                    None,
                    None,
                );
                binding.parameters.lip_sync = Some(LipSyncSelectors {
                    standard: "lipsync-2".into(),
                    pro: "lipsync-2-pro".into(),
                });
                binding
            },
            &["fal:///fal-ai/sync-lipsync/v2"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/wan-t2v",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        text: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        canvas: ratios("aspect_ratio", &["16:9", "9:16", "1:1"])
                            .with_resolution_tiers("resolution", ["480p", "580p", "720p"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///fal-ai/wan/v2.2-a14b/text-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/wan-i2v",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Forbidden),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        canvas: ratios("aspect_ratio", &["16:9", "9:16", "1:1"])
                            .with_resolution_tiers("resolution", ["580p", "720p"]),
                        frame_count: Some(FrameCountMapping {
                            field: "num_frames".into(),
                            fps_field: "frames_per_second".into(),
                            default_fps: 24,
                            fps_range: 4..=60,
                            frame_range: 17..=161,
                            boundary_frames: 1,
                            interpolation: Some(super::FrameInterpolation {
                                adjust_fps: "adjust_fps_for_interpolation".into(),
                                algorithm: "interpolator_model".into(),
                                disabled: "none".into(),
                                frames: "num_interpolated_frames".into(),
                            }),
                        }),
                        ..Default::default()
                    },
                    frame_fields("image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///fal-ai/wan/v2.2-5b/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/veo-start",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Forbidden),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[4.0, 6.0, 8.0], SecondsWithUnit)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspect_ratio",
                                "resolution",
                                &[
                                    (1280, 720, "720p"),
                                    (1920, 1080, "1080p"),
                                    (3840, 2160, "4k"),
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4k"]),
                        duration_rules: vec![rule(
                            "resolution",
                            vec![json!("1080p"), json!("4k")],
                            "duration",
                            Some(8),
                            Some(8),
                        )],
                        ..Default::default()
                    },
                    frame_fields("image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///fal-ai/veo3.1/fast/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/veo-frames",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Required),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[4.0, 6.0, 8.0], SecondsWithUnit)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspect_ratio",
                                "resolution",
                                &[
                                    (1280, 720, "720p"),
                                    (1920, 1080, "1080p"),
                                    (3840, 2160, "4k"),
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4k"]),
                        duration_rules: vec![rule(
                            "resolution",
                            vec![json!("1080p"), json!("4k")],
                            "duration",
                            Some(8),
                            Some(8),
                        )],
                        ..Default::default()
                    },
                    frame_fields("first_frame_url", "last_frame_url"),
                    None,
                )
            },
            &["fal:///fal-ai/veo3.1/fast/first-last-frame-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/h3",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 1.0, 15.0, Seconds)),
                        canvas: CanvasMapping::default()
                            .with_resolution_tiers("resolution", ["480P", "768P", "1080P"]),
                        duration_rules: vec![rule(
                            "target_audio_url",
                            vec![],
                            "duration",
                            Some(2),
                            None,
                        )],
                        ..Default::default()
                    },
                    frame_fields("image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///minimax/h3-max-turbo/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/ltx",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations(
                            "duration",
                            &[6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
                            Seconds,
                        )),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspect_ratio",
                                "resolution",
                                &[
                                    (1280, 720, "720p"),
                                    (1920, 1080, "1080p"),
                                    (2560, 1440, "1440p"),
                                    (3840, 2160, "2160p"),
                                ],
                            ))
                            .with_resolution_tiers(
                                "resolution",
                                ["720p", "1080p", "1440p", "2160p"],
                            ),
                        duration_rules: vec![
                            rule(
                                "resolution",
                                vec![json!("1440p"), json!("2160p")],
                                "duration",
                                None,
                                Some(10),
                            ),
                            rule(
                                "fps",
                                vec![json!(48), json!(50)],
                                "duration",
                                None,
                                Some(10),
                            ),
                        ],
                        ..Default::default()
                    },
                    frame_fields("image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///lightricks/ltx-2.5/image-to-video/fast"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/seed-frames",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 4.0, 30.0, SecondsString)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: CanvasMapping::default()
                            .with_resolution_tiers("resolution", ["480p", "720p", "1080p", "4k"]),
                        ..Default::default()
                    },
                    frame_fields("image_url", "end_image_url"),
                    None,
                )
            },
            &["fal:///bytedance/seedance-2.5/us/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "fal-video/seed-refs",
            || {
                bind(
                    FalVideo,
                    VideoRoles {
                        image_references: 30,
                        video_references: 10,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 4.0, 30.0, SecondsString)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios(
                            "aspect_ratio",
                            &["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                        )
                        .with_resolution_tiers("resolution", ["480p", "720p", "1080p", "4k"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["fal:///bytedance/seedance-2.5/us/reference-to-video"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/veo",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(flat_size(
                                "size",
                                &[
                                    "1280x720",
                                    "720x1280",
                                    "1920x1080",
                                    "1080x1920",
                                    "3840x2160",
                                    "2160x3840",
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4K"]),
                        duration_rules: vec![
                            rule(
                                "resolution",
                                vec![json!("1080p"), json!("4K"), json!("4k")],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                            rule(
                                "size",
                                vec![
                                    json!("1920x1080"),
                                    json!("1080x1920"),
                                    json!("3840x2160"),
                                    json!("2160x3840"),
                                ],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                        ],
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///google/veo-3.1"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/fast",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(flat_size(
                                "size",
                                &[
                                    "1280x720",
                                    "720x1280",
                                    "1920x1080",
                                    "1080x1920",
                                    "3840x2160",
                                    "2160x3840",
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4K"]),
                        duration_rules: vec![
                            rule(
                                "resolution",
                                vec![json!("1080p"), json!("4K"), json!("4k")],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                            rule(
                                "size",
                                vec![
                                    json!("1920x1080"),
                                    json!("1080x1920"),
                                    json!("3840x2160"),
                                    json!("2160x3840"),
                                ],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                        ],
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///google/veo-3.1-fast"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/lite",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios("aspect_ratio", &["16:9", "9:16"])
                            .with_exact_presets(flat_size(
                                "size",
                                &["1280x720", "720x1280", "1920x1080", "1080x1920"],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p"]),
                        duration_rules: vec![
                            rule(
                                "resolution",
                                vec![json!("1080p"), json!("4K"), json!("4k")],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                            rule(
                                "size",
                                vec![
                                    json!("1920x1080"),
                                    json!("1080x1920"),
                                    json!("3840x2160"),
                                    json!("2160x3840"),
                                ],
                                "duration",
                                Some(8),
                                Some(8),
                            ),
                        ],
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///google/veo-3.1-lite"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/mischief",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        frames: Some(Forbidden),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("duration", &[3.0, 5.0], Seconds)),
                        audio: VideoAudio::Fixed(false),
                        canvas: ratios("aspect_ratio", &["16:9"])
                            .with_exact_presets(flat_size("size", &["854x480", "1280x720"]))
                            .with_resolution_tiers("resolution", ["480p", "720p"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///tbc/mischief-1"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/grok",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Forbidden),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 1.0, 15.0, Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios(
                            "aspect_ratio",
                            &[
                                "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2",
                            ],
                        )
                        .with_exact_presets(flat_size("size", &[]))
                        .with_resolution_tiers("resolution", ["480p", "720p", "1080p"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///x-ai/grok-imagine-video-1.5-lite"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/seed",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        image_references: 9,
                        video_references: 3,
                        mixed_references: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 4.0, 15.0, Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios(
                            "aspect_ratio",
                            &["1:1", "3:4", "9:16", "4:3", "16:9", "21:9", "9:21"],
                        )
                        .with_exact_presets(flat_size(
                            "size",
                            &[
                                "480x480",
                                "480x640",
                                "480x854",
                                "640x480",
                                "854x480",
                                "1120x480",
                                "720x720",
                                "720x960",
                                "720x1280",
                                "720x1680",
                                "960x720",
                                "1280x720",
                                "1680x720",
                                "1080x1080",
                                "1080x1440",
                                "1080x1920",
                                "1440x1080",
                                "1920x1080",
                                "2520x1080",
                                "3840x2160",
                                "2160x3840",
                                "2160x2160",
                                "2880x2160",
                                "2160x2880",
                                "5040x2160",
                            ],
                        ))
                        .with_resolution_tiers("resolution", ["480p", "720p", "1080p", "4K"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///bytedance/seedance-2.0"],
        );
        catalog.builtin_models(
            selection,
            "openrouter-video/seed25",
            || {
                bind(
                    OpenRouterVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        image_references: 30,
                        video_references: 10,
                        mixed_references: true,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(duration("duration", 4.0, 30.0, Seconds)),
                        audio: VideoAudio::Selectable("generate_audio".into()),
                        canvas: ratios(
                            "aspect_ratio",
                            &["16:9", "4:3", "1:1", "3:4", "9:16", "21:9"],
                        )
                        .with_exact_presets(flat_size(
                            "size",
                            &[
                                "854x480",
                                "752x560",
                                "640x640",
                                "560x752",
                                "480x854",
                                "992x432",
                                "1280x720",
                                "1112x834",
                                "960x960",
                                "834x1112",
                                "720x1280",
                                "1470x630",
                                "1920x1080",
                                "1440x1080",
                                "1080x1080",
                                "1080x1440",
                                "1080x1920",
                                "2520x1080",
                            ],
                        ))
                        .with_resolution_tiers("resolution", ["480p", "720p", "1080p"]),
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["openrouter:///bytedance/seedance-2.5"],
        );
        catalog.builtin_models(
            selection,
            "gemini/video-full",
            || {
                bind(
                    GeminiVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        image_references: 3,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("durationSeconds", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Fixed(true),
                        canvas: ratios("aspectRatio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspectRatio",
                                "resolution",
                                &[
                                    (1280, 720, "720p"),
                                    (1920, 1080, "1080p"),
                                    (3840, 2160, "4k"),
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4k"]),
                        duration_rules: vec![rule(
                            "resolution",
                            vec![json!("1080p"), json!("4k")],
                            "durationSeconds",
                            Some(8),
                            Some(8),
                        )],
                        ..Default::default()
                    },
                    None,
                    Some(8),
                )
            },
            &["gemini:///veo-3.1-generate-preview"],
        );
        catalog.builtin_models(
            selection,
            "gemini/video-fast",
            || {
                bind(
                    GeminiVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        image_references: 3,
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("durationSeconds", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Fixed(true),
                        canvas: ratios("aspectRatio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspectRatio",
                                "resolution",
                                &[
                                    (1280, 720, "720p"),
                                    (1920, 1080, "1080p"),
                                    (3840, 2160, "4k"),
                                ],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p", "4k"]),
                        duration_rules: vec![rule(
                            "resolution",
                            vec![json!("1080p"), json!("4k")],
                            "durationSeconds",
                            Some(8),
                            Some(8),
                        )],
                        ..Default::default()
                    },
                    None,
                    Some(8),
                )
            },
            &["gemini:///veo-3.1-fast-generate-preview"],
        );
        catalog.builtin_models(
            selection,
            "gemini/video-lite",
            || {
                bind(
                    GeminiVideo,
                    VideoRoles {
                        text: true,
                        frames: Some(Optional),
                        ..Default::default()
                    },
                    VideoOutputMapping {
                        duration: Some(durations("durationSeconds", &[4.0, 6.0, 8.0], Seconds)),
                        audio: VideoAudio::Fixed(true),
                        canvas: ratios("aspectRatio", &["16:9", "9:16"])
                            .with_exact_presets(ratio_size(
                                "aspectRatio",
                                "resolution",
                                &[(1280, 720, "720p"), (1920, 1080, "1080p")],
                            ))
                            .with_resolution_tiers("resolution", ["720p", "1080p"]),
                        duration_rules: vec![rule(
                            "resolution",
                            vec![json!("1080p"), json!("4k")],
                            "durationSeconds",
                            Some(8),
                            Some(8),
                        )],
                        ..Default::default()
                    },
                    None,
                    None,
                )
            },
            &["gemini:///veo-3.1-lite-generate-preview"],
        );
        catalog
    }
    fn builtin_policies(mut catalog: Self, selection: Option<(&crate::Provider, &str)>) -> Self {
        catalog = Self::builtin_video(catalog, selection);
        catalog = Self::builtin_speech(catalog, selection);
        catalog = Self::builtin_native_speech(catalog, selection);
        catalog = Self::builtin_audio(catalog, selection);
        use crate::audio::{
            music::MusicTranslator, sound::SoundTranslator, speech::SpeechTranslator,
            stt::SttTranslator,
        };
        use crate::images::{ImageFormat, ImageLimits};
        use crate::registry::{CanvasMapping, ExactCanvasLimits, SizeEncoding};
        use crate::registry::{DurationField, PromptField, TextResult};
        catalog.builtin_models(
            selection,
            "openrouter-image/references",
            || {
                let mut binding = super::ProtocolBinding::new(ProtocolPreset::OpenRouterImage);
                binding.parameters.image = Some(super::NativeImageMapping {
                    limits: ImageLimits {
                        min_references: 0,
                        max_references: Some(3),
                        max_count: Some(6),
                        formats: vec![ImageFormat::Png],
                    },
                    canvas: CanvasMapping::default()
                        .with_ratio_presets(
                            "aspect_ratio",
                            [
                                (1, 1, "1:1"),
                                (1, 2, "1:2"),
                                (1, 4, "1:4"),
                                (2, 1, "2:1"),
                                (2, 3, "2:3"),
                                (3, 2, "3:2"),
                                (3, 4, "3:4"),
                                (4, 1, "4:1"),
                                (4, 3, "4:3"),
                                (4, 5, "4:5"),
                                (5, 4, "5:4"),
                                (9, 16, "9:16"),
                                (16, 9, "16:9"),
                            ],
                        )
                        .with_exact_size("size", SizeEncoding::XSeparated)
                        .with_exact_limits(ExactCanvasLimits {
                            min_pixels: Some(262144),
                            max_pixels: Some(4194304),
                            max_ratio: Some(8),
                            ..Default::default()
                        })
                        .with_resolution_tiers("resolution", ["1K", "2K"]),
                    count_field: Some("n".into()),
                    legacy_size_field: Some("size".into()),
                    ..Default::default()
                });
                binding
            },
            &["openrouter:///qwen/qwen-image-3-pro"],
        );
        let fal_canvas = |limits: ExactCanvasLimits| {
            CanvasMapping::default()
                .with_ratio_presets(
                    "image_size",
                    [
                        (1, 1, "square_hd"),
                        (4, 3, "landscape_4_3"),
                        (3, 4, "portrait_4_3"),
                        (16, 9, "landscape_16_9"),
                        (9, 16, "portrait_16_9"),
                    ],
                )
                .with_exact_size("image_size", SizeEncoding::Object)
                .with_exact_limits(limits)
        };
        let banana_canvas = |tiers: &[&str]| {
            CanvasMapping::default()
                .with_ratio_presets(
                    "aspect_ratio",
                    [
                        (21, 9, "21:9"),
                        (16, 9, "16:9"),
                        (3, 2, "3:2"),
                        (4, 3, "4:3"),
                        (5, 4, "5:4"),
                        (1, 1, "1:1"),
                        (4, 5, "4:5"),
                        (3, 4, "3:4"),
                        (2, 3, "2:3"),
                        (9, 16, "9:16"),
                        (4, 1, "4:1"),
                        (1, 4, "1:4"),
                        (8, 1, "8:1"),
                        (1, 8, "1:8"),
                    ],
                )
                .with_resolution_tiers("resolution", tiers.iter().copied())
        };
        let image = |refs: std::ops::RangeInclusive<usize>, count, mask, formats, canvas| {
            let mut binding = super::ProtocolBinding::new(ProtocolPreset::FalImage);
            binding.parameters.image = Some(super::NativeImageMapping {
                limits: ImageLimits {
                    min_references: *refs.start(),
                    max_references: Some(*refs.end()),
                    max_count: Some(count),
                    formats,
                },
                canvas,
                masked_edit: mask,
                count_field: Some("num_images".into()),
                format_field: Some("output_format".into()),
                legacy_size_field: Some("image_size".into()),
                ..Default::default()
            });
            binding
        };
        let gemini_image = |refs, extended: bool, tiers: &[&str]| {
            let mut ratios = vec![
                (1, 1, "1:1"),
                (2, 3, "2:3"),
                (3, 2, "3:2"),
                (3, 4, "3:4"),
                (4, 3, "4:3"),
                (4, 5, "4:5"),
                (5, 4, "5:4"),
                (9, 16, "9:16"),
                (16, 9, "16:9"),
                (21, 9, "21:9"),
            ];
            if extended {
                ratios.extend([(1, 4, "1:4"), (4, 1, "4:1"), (1, 8, "1:8"), (8, 1, "8:1")]);
            }
            let mut binding = super::ProtocolBinding::new(ProtocolPreset::GeminiImage);
            binding.parameters.image = Some(super::NativeImageMapping {
                limits: ImageLimits {
                    min_references: 0,
                    max_references: Some(refs),
                    max_count: Some(1),
                    formats: vec![],
                },
                canvas: CanvasMapping::default()
                    .with_ratio_presets("aspectRatio", ratios)
                    .with_resolution_tiers("imageSize", tiers.iter().copied()),
                masked_edit: false,
                ..Default::default()
            });
            binding
        };
        let queue_image = |preset,
                           limits,
                           canvas,
                           count_field,
                           format_field,
                           legacy_size,
                           default_resolution,
                           format_aliases| {
            let mut binding = super::ProtocolBinding::new(preset);
            binding.parameters.image = Some(super::NativeImageMapping {
                limits,
                canvas,
                count_field,
                format_field,
                legacy_size_field: legacy_size,
                default_resolution,
                format_aliases,
                ..Default::default()
            });
            binding
        };
        let image_counts = |count| ImageLimits {
            min_references: 0,
            max_count: Some(count),
            max_references: Some(0),
            formats: vec![],
        };
        catalog.builtin_models(
            selection,
            "wave/image",
            || {
                queue_image(
                    ProtocolPreset::WaveSpeedImage,
                    image_counts(1),
                    CanvasMapping::default()
                        .with_exact_size("size", SizeEncoding::TimesSeparated)
                        .with_exact_limits(ExactCanvasLimits {
                            min_side: Some(256),
                            max_side: Some(1536),
                            ..Default::default()
                        }),
                    None,
                    Some("output_format".into()),
                    Some("size".into()),
                    None,
                    vec![],
                )
            },
            &["wavespeed:///wavespeed-ai/z-image/turbo"],
        );
        catalog.builtin_models(
            selection,
            "krea/image",
            || {
                queue_image(
                    ProtocolPreset::KreaImage,
                    image_counts(1),
                    CanvasMapping::default()
                        .with_ratio_presets(
                            "aspect_ratio",
                            [
                                (1, 1, "1:1"),
                                (4, 5, "4:5"),
                                (3, 4, "3:4"),
                                (2, 3, "2:3"),
                                (9, 16, "9:16"),
                                (5, 4, "5:4"),
                                (4, 3, "4:3"),
                                (3, 2, "3:2"),
                                (16, 9, "16:9"),
                                (21, 9, "21:9"),
                            ],
                        )
                        .with_resolution_tiers("resolution", ["1K", "2K", "4K"]),
                    None,
                    None,
                    None,
                    Some("1K".into()),
                    vec![],
                )
            },
            &["krea:///image/krea/krea-3"],
        );
        catalog.builtin_models(selection,"replicate/image",||queue_image(ProtocolPreset::ReplicateImage,image_counts(4),
            CanvasMapping::default().with_ratio_presets("aspect_ratio",[(1,1,"1:1"),(16,9,"16:9"),(21,9,"21:9"),(3,2,"3:2"),(2,3,"2:3"),(4,5,"4:5"),(5,4,"5:4"),(3,4,"3:4"),(4,3,"4:3"),(9,16,"9:16"),(9,21,"9:21")]),
            Some("num_outputs".into()),Some("output_format".into()),None,None,vec![(ImageFormat::Jpeg,"jpg".into())]),&[
                "replicate:///black-forest-labs/flux-schnell",
                "replicate:///black-forest-labs/flux-schnell:53d5d1586a229bd033e060941789bfb0c177cefd5ef638f34b3099658343a897"]);
        let queued_video = |preset,
                            start: &str,
                            end: &str,
                            durations: Vec<f64>,
                            tiers: Vec<&str>,
                            rules,
                            hosted,
                            max_frame,
                            fixed_duration| {
            use super::{
                ClosingFrame, NativeVideoMapping, VideoAudio, VideoFrameFields, VideoOutputMapping,
                VideoRoles,
            };
            let mut binding = super::ProtocolBinding::new(preset);
            binding.parameters.video = Some(NativeVideoMapping {
                roles: VideoRoles {
                    frames: Some(if end.is_empty() {
                        ClosingFrame::Forbidden
                    } else {
                        ClosingFrame::Optional
                    }),
                    ..Default::default()
                },
                output: VideoOutputMapping {
                    duration: if durations.is_empty() {
                        None
                    } else {
                        Some(
                            crate::registry::DurationField::new("duration")
                                .with_allowed_values(durations),
                        )
                    },
                    audio: VideoAudio::Fixed(false),
                    canvas: CanvasMapping::default().with_resolution_tiers("resolution", tiers),
                    duration_rules: rules,
                    fixed_duration,
                    ..Default::default()
                },
                frame_fields: Some(VideoFrameFields {
                    start: start.into(),
                    end: end.into(),
                }),
                hosted_frames: hosted,
                max_frame_uri_bytes: max_frame,
                ..Default::default()
            });
            binding
        };
        catalog.builtin_models(
            selection,
            "wave/video",
            || {
                queued_video(
                    ProtocolPreset::WaveSpeedVideo,
                    "image",
                    "last_image",
                    vec![5.0, 8.0],
                    vec!["480p", "720p"],
                    vec![],
                    true,
                    None,
                    None,
                )
            },
            &["wavespeed:///wavespeed-ai/wan-2.2/image-to-video"],
        );
        catalog.builtin_models(
            selection,
            "krea/video",
            || {
                queued_video(
                    ProtocolPreset::KreaVideo,
                    "start_image",
                    "end_image",
                    vec![6.0, 10.0],
                    vec!["768p", "1080p"],
                    vec![super::VideoDurationRule {
                        when_field: "resolution".into(),
                        when_values: vec![serde_json::json!("1080p")],
                        duration_field: "duration".into(),
                        min_seconds: None,
                        max_seconds: Some(6),
                    }],
                    false,
                    Some(1024),
                    None,
                )
            },
            &["krea:///video/minimax/hailuo-02"],
        );
        catalog.builtin_models(selection,"replicate/video",||queued_video(ProtocolPreset::ReplicateVideo,"first_frame_image","",vec![],vec![],vec![],false,None,Some(6)),&[
            "replicate:///minimax/video-01","replicate:///minimax/video-01:c8bcc4751328608bb75043b3af7bed4eabcf1a6c0a478d50a4cf57fa04bd5101"]);
        catalog.builtin_models(
            selection,
            "GeminiThreeImageRefs",
            || gemini_image(3, false, &[]),
            &["gemini:///gemini-2.5-flash-image"],
        );
        catalog.builtin_models(
            selection,
            "GeminiExtendedImage",
            || gemini_image(14, true, &["512", "1K", "2K", "4K"]),
            &["gemini:///gemini-3.1-flash-image"],
        );
        catalog.builtin_models(
            selection,
            "GeminiLiteImage",
            || gemini_image(0, false, &["1K"]),
            &["gemini:///gemini-3.1-flash-lite-image"],
        );
        catalog.builtin_models(
            selection,
            "GeminiProImage",
            || gemini_image(14, false, &["1K", "2K", "4K"]),
            &["gemini:///gemini-3-pro-image"],
        );
        catalog.builtin_models(
            selection,
            "GeminiExtendedRatioImage",
            || gemini_image(14, true, &["1K", "2K", "4K"]),
            &["gemini:///gemini-nano-banana-2.1"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/klein3/generate",
            || {
                image(
                    0..=0,
                    4,
                    false,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        min_side: Some(256),
                        max_side: Some(4096),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///blackforestlabs/flux-3/klein/text-to-image"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/klein3/edit",
            || {
                image(
                    1..=10,
                    4,
                    false,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        min_side: Some(256),
                        max_side: Some(4096),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///blackforestlabs/flux-3/klein/edit-image"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/klein2/generate",
            || {
                image(
                    0..=0,
                    4,
                    false,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        multiple: Some(16),
                        max_side: Some(14142),
                        max_pixels: Some(4194304),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///fal-ai/flux-2/klein/9b"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/klein2/edit",
            || {
                image(
                    1..=4,
                    4,
                    false,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        multiple: Some(16),
                        max_side: Some(14142),
                        max_pixels: Some(4194304),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///fal-ai/flux-2/klein/9b/edit"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/seedream/generate",
            || {
                image(
                    0..=0,
                    6,
                    false,
                    vec![ImageFormat::Png, ImageFormat::Jpeg],
                    fal_canvas(ExactCanvasLimits {
                        min_pixels: Some(921600),
                        max_pixels: Some(4624220),
                        max_ratio: Some(16),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///bytedance/seedream/v5/pro/text-to-image"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/seedream/edit",
            || {
                image(
                    1..=10,
                    6,
                    false,
                    vec![ImageFormat::Png, ImageFormat::Jpeg],
                    fal_canvas(ExactCanvasLimits {
                        min_pixels: Some(921600),
                        max_pixels: Some(4624220),
                        max_ratio: Some(16),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///bytedance/seedream/v5/pro/edit"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/gpt/generate",
            || {
                image(
                    0..=0,
                    10,
                    false,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        multiple: Some(16),
                        max_side: Some(3840),
                        max_ratio: Some(3),
                        min_pixels: Some(655360),
                        max_pixels: Some(8294400),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///openai/gpt-image-2"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/gpt/edit",
            || {
                image(
                    1..=16,
                    10,
                    true,
                    vec![],
                    fal_canvas(ExactCanvasLimits {
                        multiple: Some(16),
                        max_side: Some(3840),
                        max_ratio: Some(3),
                        min_pixels: Some(655360),
                        max_pixels: Some(8294400),
                        ..Default::default()
                    }),
                )
            },
            &["fal:///openai/gpt-image-2/edit"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/banana2/generate",
            || {
                image(
                    0..=0,
                    4,
                    false,
                    vec![],
                    banana_canvas(&["0.5K", "1K", "2K", "4K"]),
                )
            },
            &["fal:///fal-ai/nano-banana-2"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/banana2/edit",
            || {
                image(
                    1..=14,
                    4,
                    false,
                    vec![],
                    banana_canvas(&["0.5K", "1K", "2K", "4K"]),
                )
            },
            &["fal:///fal-ai/nano-banana-2/edit"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/banana-pro/generate",
            || image(0..=0, 4, false, vec![], banana_canvas(&["1K", "2K", "4K"])),
            &["fal:///fal-ai/nano-banana-pro"],
        );
        catalog.builtin_models(
            selection,
            "fal-image/banana-pro/edit",
            || image(1..=14, 4, false, vec![], banana_canvas(&["1K", "2K", "4K"])),
            &["fal:///fal-ai/nano-banana-pro/edit"],
        );
        catalog.builtin_models(
            selection,
            "fal-kling-clone",
            || {
                use super::voice::{VoiceCloneMapping, VoiceCloneResult};

                let mut clone = VoiceCloneMapping::single(
                    "fal/kling-video",
                    "voice_url",
                    VoiceCloneResult::Id {
                        field: "voice_id".into(),
                    },
                );
                clone.mime_types = ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3"]
                    .into_iter()
                    .map(str::to_owned)
                    .collect();

                let mut binding = super::ProtocolBinding::new(ProtocolPreset::FalVoiceClone);
                binding.parameters.voice_clone = Some(clone);
                binding
            },
            &["fal:///fal-ai/kling-video/create-voice"],
        );
        catalog.builtin_models(
            selection,
            "fal-minimax-clone",
            || {
                use super::voice::{ClonePreview, VoiceCloneMapping, VoiceCloneResult};

                let mut clone = VoiceCloneMapping::single(
                    "fal/minimax/speech-2.8-hd",
                    "audio_url",
                    VoiceCloneResult::Id {
                        field: "custom_voice_id".into(),
                    },
                );
                clone.noise_reduction = Some("noise_reduction".into());
                clone.preview = Some(ClonePreview {
                    text_field: "text".into(),
                    default_text: "Hello, this is a preview of your cloned voice!".into(),
                    max_length: None,
                    renderer: None,
                });

                let mut binding = super::ProtocolBinding::new(ProtocolPreset::FalVoiceClone);
                binding.parameters.voice_clone = Some(clone);
                binding
            },
            &["fal:///fal-ai/minimax/voice-clone"],
        );
        catalog.builtin_models(
            selection,
            "wave-voice",
            || {
                SpeechTranslator::synthesize("text")
                    .with_voice("voice_id")
                    .with_voice_scope("wavespeed/minimax")
                    .with_required_voice(true)
                    .with_speed("speed")
                    .with_speed_range(0.5, 2.0)
                    .with_format("format")
                    .with_allowed_formats(["mp3", "wav", "pcm", "flac"])
            },
            &["wavespeed:///minimax/speech-2.8-hd"],
        );
        catalog.builtin_models(
            selection,
            "wave-convert",
            || SpeechTranslator::convert("audio").with_voice("voice_id"),
            &["wavespeed:///elevenlabs/voice-changer"],
        );
        catalog.builtin_models(
            selection,
            "wave-sound",
            || {
                SoundTranslator::generate("prompt")
                    .with_duration(DurationField::new("duration").with_range(0.5, 30.0))
                    .with_looped("loop")
            },
            &["wavespeed:///elevenlabs/sound-effects-v3"],
        );
        catalog.builtin_models(
            selection,
            "wave-music",
            || {
                MusicTranslator::generate("prompt")
                    .with_lyrics("lyrics")
                    .with_instrumental("is_instrumental")
            },
            &["wavespeed:///minimax/music-3.0"],
        );
        catalog.builtin_models(
            selection,
            "wave-multi-song",
            || {
                MusicTranslator::generate(PromptField::Optional("prompt".into()))
                    .with_lyrics("lyrics")
                    .with_required_lyrics(true)
                    .with_count("number_of_songs")
                    .with_max_count(3)
                    .with_format("output_format")
                    .with_allowed_formats(["mp3", "wav", "flac"])
            },
            &["wavespeed:///mureka-ai/mureka-v7.6/generate-song"],
        );
        catalog.builtin_models(
            selection,
            "wave-whisper",
            || {
                SttTranslator::transcribe("audio")
                    .with_language_map(
                        "language",
                        WHISPER_CODES
                            .split_ascii_whitespace()
                            .map(|code| (code, code))
                            .chain([("jv", "jw"), ("haw", "haw"), ("yue", "yue")]),
                    )
                    .with_https_only(true)
            },
            &[
                "wavespeed:///wavespeed-ai/openai-whisper",
                "wavespeed:///wavespeed-ai/openai-whisper-turbo",
            ],
        );
        catalog.builtin_models(
            selection,
            "wave-lyrics",
            || {
                SttTranslator::transcribe("audio")
                    .with_result(TextResult::single_item_field("outputs", "lyrics"))
            },
            &["wavespeed:///wavespeed-ai/heartmula/transcribe-lyrics"],
        );
        catalog.builtin_models(
            selection,
            "wave-scribe",
            || SttTranslator::transcribe("audio").with_language("language_code"),
            &[
                "wavespeed:///elevenlabs/scribe-v2",
                "wavespeed:///elevenlabs/scribe-v3",
            ],
        );
        use crate::catalog::{CatalogRule, ModelGuard};
        use crate::embeddings::{EmbeddingTranslator, RetrievalFormat};
        use crate::llm::{
            GeminiThinkingLevel, LlmTranslator, StructuredOutputStrategy, ThinkingMapping,
        };
        catalog.builtin_rule(
            selection,
            "gemma-levels",
            || {
                LlmTranslator::default().with_thinking(ThinkingMapping::GeminiLevels {
                    off: GeminiThinkingLevel::Minimal,
                    low: GeminiThinkingLevel::High,
                    medium: GeminiThinkingLevel::High,
                    high: GeminiThinkingLevel::High,
                    xhigh: GeminiThinkingLevel::High,
                })
            },
            CatalogRule::new("gemini:///**", "gemma-levels")
                .with_guard(ModelGuard::Prefix("gemma-4-".into())),
        );
        catalog.builtin_rule(
            selection,
            "gemini-legacy-tools",
            || {
                LlmTranslator::default()
                    .with_structured_output(StructuredOutputStrategy::FinalToolWhenToolsEnabled)
            },
            CatalogRule::new("gemini:///**", "gemini-legacy-tools").with_guard(
                ModelGuard::VersionBefore {
                    optional_prefix: Some("gemini-".into()),
                    major: 3,
                    minor: 1,
                },
            ),
        );
        catalog.builtin_rule(
            selection,
            "query-instructions",
            || {
                EmbeddingTranslator::default().with_retrieval(
                    RetrievalFormat::Unchanged,
                    RetrievalFormat::InstructionThenText {
                        default_instruction: None,
                        instruction_prefix: "Instruct: ".into(),
                        separator: "\n".into(),
                        text_prefix: "Query: ".into(),
                    },
                )
            },
            CatalogRule::new("ollama:///**", "query-instructions")
                .with_guard(ModelGuard::NameBeforeTag("qwen3-embedding".into())),
        );
        #[cfg(feature = "fastembed")]
        catalog.builtin_rule(
            selection,
            "retrieval-prefix",
            || {
                EmbeddingTranslator::default().with_retrieval(
                    RetrievalFormat::Unchanged,
                    RetrievalFormat::InstructionThenText {
                        default_instruction: Some(
                            "Represent this sentence for searching relevant passages:".into(),
                        ),
                        instruction_prefix: String::new(),
                        separator: " ".into(),
                        text_prefix: String::new(),
                    },
                )
            },
            CatalogRule::new("fastembed:///**", "retrieval-prefix")
                .with_guard(ModelGuard::EqualsIgnoreAsciiCase("BGESmallENV15".into())),
        );
        catalog
    }
}

const VOICES: &[&str] = &[
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
];
const LANGUAGES: &[&str] = &[
    "de-DE", "en-AU", "en-GB", "en-IN", "en-US", "es-US", "fr-FR", "hi-IN", "pt-BR", "ar-XA",
    "es-ES", "fr-CA", "id-ID", "it-IT", "ja-JP", "tr-TR", "vi-VN", "bn-IN", "gu-IN", "kn-IN",
    "ml-IN", "mr-IN", "ta-IN", "te-IN", "nl-NL", "ko-KR", "cmn-CN", "pl-PL", "ru-RU", "th-TH",
];

const WHISPER_CODES: &str = "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh";

const SCRIBE_CODES: &[(&str, &str)] = &[
    ("af", "afr"),
    ("am", "amh"),
    ("ar", "ara"),
    ("as", "asm"),
    ("az", "aze"),
    ("be", "bel"),
    ("bg", "bul"),
    ("bn", "ben"),
    ("bs", "bos"),
    ("ca", "cat"),
    ("cs", "ces"),
    ("cy", "cym"),
    ("da", "dan"),
    ("de", "deu"),
    ("el", "ell"),
    ("en", "eng"),
    ("es", "spa"),
    ("et", "est"),
    ("fa", "fas"),
    ("ff", "ful"),
    ("fi", "fin"),
    ("fr", "fra"),
    ("ga", "gle"),
    ("gl", "glg"),
    ("gu", "guj"),
    ("ha", "hau"),
    ("he", "heb"),
    ("hi", "hin"),
    ("hr", "hrv"),
    ("hu", "hun"),
    ("hy", "hye"),
    ("id", "ind"),
    ("ig", "ibo"),
    ("is", "isl"),
    ("it", "ita"),
    ("ja", "jpn"),
    ("jv", "jav"),
    ("ka", "kat"),
    ("kk", "kaz"),
    ("km", "khm"),
    ("kn", "kan"),
    ("ko", "kor"),
    ("ku", "kur"),
    ("ky", "kir"),
    ("lb", "ltz"),
    ("lg", "lug"),
    ("ln", "lin"),
    ("lo", "lao"),
    ("lt", "lit"),
    ("lv", "lav"),
    ("mi", "mri"),
    ("mk", "mkd"),
    ("ml", "mal"),
    ("mn", "mon"),
    ("mr", "mar"),
    ("ms", "msa"),
    ("mt", "mlt"),
    ("my", "mya"),
    ("ne", "nep"),
    ("nl", "nld"),
    ("no", "nor"),
    ("ny", "nya"),
    ("oc", "oci"),
    ("or", "ori"),
    ("pa", "pan"),
    ("pl", "pol"),
    ("ps", "pus"),
    ("pt", "por"),
    ("ro", "ron"),
    ("ru", "rus"),
    ("sd", "snd"),
    ("si", "sin"),
    ("sk", "slk"),
    ("sl", "slv"),
    ("sn", "sna"),
    ("so", "som"),
    ("sr", "srp"),
    ("sv", "swe"),
    ("sw", "swa"),
    ("ta", "tam"),
    ("te", "tel"),
    ("tg", "tgk"),
    ("th", "tha"),
    ("tr", "tur"),
    ("uk", "ukr"),
    ("ur", "urd"),
    ("uz", "uzb"),
    ("vi", "vie"),
    ("wo", "wol"),
    ("xh", "xho"),
    ("zh", "zho"),
    ("zu", "zul"),
];
