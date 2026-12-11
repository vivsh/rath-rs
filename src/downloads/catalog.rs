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

impl Package {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::YuNet => "YuNet",
            Self::AnimeFace => "AnimeFace",
            Self::SixDRepNet => "6DRepNet",
            Self::YoloxPose => "YOLOX-Pose",
            Self::Ffmpeg => "FFmpeg",
        }
    }

    /// Selects the pinned release matching this host.
    pub(super) fn release(self) -> Option<&'static Release> {
        match self {
            Self::YuNet => Some(&YUNET),
            Self::AnimeFace => Some(&ANIME_FACE),
            Self::SixDRepNet => Some(&SIXDREPNET),
            Self::YoloxPose => Some(&YOLOX_POSE),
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
            Self::AnimeFace | Self::SixDRepNet | Self::YoloxPose => matches!(
                host,
                "huggingface.co"
                    | "cas-bridge.xethub.hf.co"
                    | "cdn-lfs.huggingface.co"
                    | "cdn-lfs-us-1.hf.co"
                    | "us.aws.cdn.hf.co"
            ),
            Self::Ffmpeg => matches!(
                host,
                "github.com"
                    | "release-assets.githubusercontent.com"
                    | "objects.githubusercontent.com"
            ),
        }
    }
}
