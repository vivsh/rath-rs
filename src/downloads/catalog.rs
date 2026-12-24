//! Immutable manifest of supported package releases and their verified files.

/// A checksum-pinned package provisioned through [super::install].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Package {
    /// OpenCV Zoo YuNet March 2023 human face detection weights as `yunet.onnx`.
    YuNet,
    /// DeepGHS Anime Face Detection v1.4 nano weights as `anime-face.onnx`.
    AnimeFace,
    /// 6DRepNet head pose weights as `sixdrepnet.onnx`.
    SixDRepNet,
    /// YOLOX-Pose-m body pose weights as `yolox-pose.onnx`.
    YoloxPose,
    /// YOLOX-Nano COCO detection weights as `yolox-nano.onnx`.
    YoloxNano,
    /// NanoDet-Plus-m 320 COCO detection weights as `nanodet-plus-m-320.onnx`.
    NanoDetPlusM320,
    /// Supertonic 3 CPU ONNX speech model and preset voices.
    Supertonic3,
    /// Kokoro 82M CPU ONNX speech model and preset voices.
    Kokoro,
    /// Multilingual Whisper Large V3 Turbo Q5_0 GGML checkpoint.
    WhisperTurbo,
    /// Paired FFmpeg and ffprobe executables for Apple Silicon macOS or GNU/Linux x86-64.
    Ffmpeg,
}

pub(super) struct File {
    pub name: &'static str,
    pub sha256: &'static str,
}

pub(super) struct Download {
    pub file: File,
    pub url: &'static str,
}

/// Identifies the complete set of files that must be verified before publication.
pub(super) enum Source {
    Direct(&'static [Download]),
    TarXz {
        archive: Download,
        members: &'static [File],
    },
}

pub(super) struct Release {
    pub directory: &'static str,
    pub source: Source,
}

impl Release {
    /// Returns the published files. A transport archive is not part of the installed package.
    pub fn files(&self) -> impl Iterator<Item = &File> {
        let (members, direct) = match &self.source {
            Source::Direct(files) => (&[][..], *files),
            Source::TarXz { members, .. } => (*members, &[][..]),
        };
        members.iter().chain(direct.iter().map(|item| &item.file))
    }
}

const YUNET: Release = Release {
    directory: "yunet-2023mar",
    source: Source::Direct(&[Download {
        url: "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        file: File {
            name: "yunet.onnx",
            sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        },
    }]),
};

const ANIME_FACE: Release = Release {
    directory: "anime-face-v1.4-n",
    source: Source::Direct(&[Download {
        url: "https://huggingface.co/deepghs/anime_face_detection/resolve/784dc4c0bb692351ddcdbe6131a050b17d3025d5/face_detect_v1.4_n/model.onnx?download=true",
        file: File {
            name: "anime-face.onnx",
            sha256: "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9",
        },
    }]),
};

const SIXDREPNET: Release = Release {
    directory: "sixdrepnet-ae91bf5",
    source: Source::Direct(&[Download {
        url: "https://huggingface.co/mlboydaisuke/6DRepNet-HeadPose-OpenVINO/resolve/ae91bf5f5ec99f5fee57948dff5601ac743ded5a/6drepnet.onnx?download=true",
        file: File {
            name: "sixdrepnet.onnx",
            sha256: "7a0ede49b22803e4e6bacbd3549dbde4e4892217022ef63462a974dd452417ea",
        },
    }]),
};

const YOLOX_POSE: Release = Release {
    directory: "yolox-pose-m-e81795e",
    source: Source::Direct(&[Download {
        url: "https://huggingface.co/Advantech-EIOT/AMD_yolox-pose-m_640x640_FP32/resolve/e81795e7a133d50dd0b4b5f16f2f5c1b9adaf940/yolox-pose-m_640x640_fp32.onnx?download=true",
        file: File {
            name: "yolox-pose.onnx",
            sha256: "d8ab7adccbd7f94e2316017d7fec640b60983758afd2fbd30f670adf675b2b06",
        },
    }]),
};

const YOLOX_NANO: Release = Release {
    directory: "yolox-nano-c789161",
    source: Source::Direct(&[Download {
        url: "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        file: File {
            name: "yolox-nano.onnx",
            sha256: "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        },
    }]),
};

const NANODET_PLUS_M_320: Release = Release {
    directory: "nanodet-plus-m-320-4f12723",
    source: Source::Direct(&[Download {
        url: "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m_320.onnx",
        file: File {
            name: "nanodet-plus-m-320.onnx",
            sha256: "4f12723cce3d48e47ca92cb925ba74d97a965c069208edca660bbb9f7ce2c610",
        },
    }]),
};

const MAC_FFMPEG: Release = Release {
    directory: "shaka-n8.1.2-2",
    source: Source::Direct(&[
        Download {
            url: "https://github.com/shaka-project/static-ffmpeg-binaries/releases/download/n8.1.2-2/ffmpeg-osx-arm64",
            file: File {
                name: "ffmpeg",
                sha256: "bae78d9849a6e99eadcc83872f4de68adbd149d0847290bbada612d25c12f15e",
            },
        },
        Download {
            url: "https://github.com/shaka-project/static-ffmpeg-binaries/releases/download/n8.1.2-2/ffprobe-osx-arm64",
            file: File {
                name: "ffprobe",
                sha256: "e510a6099182ab55ab062f7e29d3662e587a954a39d0bbae0c6aa3ad110b5478",
            },
        },
    ]),
};

pub(super) const LINUX_FFMPEG: Release = Release {
    directory: "jellyfin-ffmpeg_8.1.3-2_portable_linux64-gpl",
    source: Source::TarXz {
        archive: Download {
            url: "https://github.com/jellyfin/jellyfin-ffmpeg/releases/download/v8.1.3-2/jellyfin-ffmpeg_8.1.3-2_portable_linux64-gpl.tar.xz",
            file: File {
                name: "release.tar.xz",
                sha256: "1df84d04c4322902dba81c290508cdf3d89524d210b9fe03154bea6c4e3bfbb6",
            },
        },
        members: &[
            File {
                name: "ffmpeg",
                sha256: "c03a86655431dd0bc2412f0c98c9712445b63c17daee3a9a6e4008c962a56ad1",
            },
            File {
                name: "ffprobe",
                sha256: "72733c695f2445f61f79a7b6b68a02a05523c032f28f63649cdfdb2df8cb0622",
            },
        ],
    },
};

const SUPERTONIC3: Release = Release {
    directory: "supertonic3-cca5a0e",
    source: Source::Direct(&[
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/LICENSE?download=true",
            file: File {
                name: "LICENSE",
                sha256: "0dfe0d0ba84416fe3879d9a34f4909d8d0137c78d1e95834177b0414ac096fa2",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/duration_predictor.int8.onnx?download=true",
            file: File {
                name: "duration_predictor.int8.onnx",
                sha256: "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/text_encoder.int8.onnx?download=true",
            file: File {
                name: "text_encoder.int8.onnx",
                sha256: "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/tts.json?download=true",
            file: File {
                name: "tts.json",
                sha256: "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/unicode_indexer.bin?download=true",
            file: File {
                name: "unicode_indexer.bin",
                sha256: "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/vector_estimator.int8.onnx?download=true",
            file: File {
                name: "vector_estimator.int8.onnx",
                sha256: "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/vocoder.int8.onnx?download=true",
            file: File {
                name: "vocoder.int8.onnx",
                sha256: "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4/voice.bin?download=true",
            file: File {
                name: "voice.bin",
                sha256: "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8",
            },
        },
    ]),
};

const KOKORO: Release = Release {
    directory: "kokoro-v1.0-f7b96bb",
    source: Source::Direct(&[
        Download {
            url: "https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/resolve/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b/model.onnx?download=true",
            file: File {
                name: "model.onnx",
                sha256: "b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/resolve/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b/tokens.txt?download=true",
            file: File {
                name: "tokens.txt",
                sha256: "6ebb6bb288f20f3ae8d004d3c2ca27697da27c037d75e81a60e2a6a663f95425",
            },
        },
        Download {
            url: "https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/resolve/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b/voices.bin?download=true",
            file: File {
                name: "voices.bin",
                sha256: "1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29",
            },
        },
    ]),
};

const WHISPER_TURBO: Release = Release {
    directory: "whisper-turbo-q5-0-fb5ed93",
    source: Source::Direct(&[Download {
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/fb5ed9369c26eaf08392504d8446da431e0fffb9/ggml-large-v3-turbo-q5_0.bin?download=true",
        file: File {
            name: "ggml-large-v3-turbo-q5_0.bin",
            sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        },
    }]),
};

impl Package {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::YuNet => "YuNet",
            Self::AnimeFace => "AnimeFace",
            Self::SixDRepNet => "6DRepNet",
            Self::YoloxPose => "YOLOX-Pose",
            Self::YoloxNano => "YOLOX-Nano",
            Self::NanoDetPlusM320 => "NanoDet-Plus-m 320",
            Self::Ffmpeg => "FFmpeg",
            Self::Supertonic3 => "Supertonic 3",
            Self::Kokoro => "Kokoro 82M",
            Self::WhisperTurbo => "Whisper Large V3 Turbo",
        }
    }

    /// Selects the pinned release matching this host.
    pub(super) fn release(self) -> Option<&'static Release> {
        match self {
            Self::YuNet => Some(&YUNET),
            Self::AnimeFace => Some(&ANIME_FACE),
            Self::SixDRepNet => Some(&SIXDREPNET),
            Self::YoloxPose => Some(&YOLOX_POSE),
            Self::YoloxNano => Some(&YOLOX_NANO),
            Self::NanoDetPlusM320 => Some(&NANODET_PLUS_M_320),
            Self::Supertonic3 => Some(&SUPERTONIC3),
            Self::Kokoro => Some(&KOKORO),
            Self::WhisperTurbo => Some(&WHISPER_TURBO),
            Self::Ffmpeg => match (std::env::consts::OS, std::env::consts::ARCH) {
                ("macos", "aarch64") => Some(&MAC_FFMPEG),
                ("linux", "x86_64") if cfg!(target_env = "gnu") => Some(&LINUX_FFMPEG),
                _ => None,
            },
        }
    }

    /// Limits redirects to this package's pinned hosting service and its asset CDN.
    pub(super) fn trusted_host(self, host: &str) -> bool {
        match self {
            Self::YuNet => host == "media.githubusercontent.com",
            Self::AnimeFace
            | Self::SixDRepNet
            | Self::YoloxPose
            | Self::Supertonic3
            | Self::Kokoro
            | Self::WhisperTurbo => matches!(
                host,
                "huggingface.co"
                    | "cas-bridge.xethub.hf.co"
                    | "cdn-lfs.huggingface.co"
                    | "cdn-lfs-us-1.hf.co"
                    | "us.aws.cdn.hf.co"
            ),
            Self::Ffmpeg | Self::YoloxNano | Self::NanoDetPlusM320 => matches!(
                host,
                "github.com"
                    | "release-assets.githubusercontent.com"
                    | "objects.githubusercontent.com"
            ),
        }
    }
}

#[cfg(feature = "local-speech")]
impl Package {
    /// Languages supported by the pinned model and the installed pronunciation frontend.
    pub(crate) fn speech_languages(self) -> &'static str {
        match self {
            Self::Supertonic3 => {
                "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi na"
            }
            Self::Kokoro => "en en-us en-gb hi hi-in",
            _ => "",
        }
    }

    /// Preset voices runnable with the available local pronunciation frontend.
    pub(crate) fn speech_voices(self) -> impl Iterator<Item = &'static str> {
        self.voices().split_ascii_whitespace().filter(move |voice| {
            self != Self::Kokoro || matches!(voice.as_bytes().first(), Some(b'a' | b'b' | b'h'))
        })
    }

    /// Voice IDs in the verified model's speaker-index order.
    pub(crate) fn voices(self) -> &'static str {
        match self {
            Self::Supertonic3 => "F1 F2 F3 F4 F5 M1 M2 M3 M4 M5",
            Self::Kokoro => {
                "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis ef_dora em_alex ff_siwis hf_alpha hf_beta hm_omega hm_psi if_sara im_nicola jf_alpha jf_gongitsune jf_nezumi jf_tebukuro jm_kumo pf_dora pm_alex pm_santa zf_xiaobei zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi zm_yunxia zm_yunyang em_santa"
            }
            _ => "",
        }
    }
}
