//! Model locators for Rath's checksum-pinned local download packages.
//!
//! Local clients select the runtime through these locators and use caller-provisioned weights.
//! The constants are available independently of optional runtimes and the remote catalogue.

/// YuNet human face detection.
pub const YUNET: &str = "onnx:///yunet";
/// AnimeFace face detection.
pub const ANIME_FACE: &str = "onnx:///animeface";
/// 6DRepNet head pose estimation.
pub const SIXDREPNET: &str = "onnx:///6drepnet";
/// YOLOX-Pose body pose detection.
pub const YOLOX_POSE: &str = "onnx:///yolox-pose-m";
/// YOLOX-Nano fixed-class object detection.
pub const YOLOX_NANO: &str = "onnx:///yolox-nano";
/// NanoDet-Plus-m fixed-class object detection at 320 × 320.
pub const NANODET_PLUS_M_320: &str = "onnx:///nanodet-plus-m-320";
/// Supertonic 3 speech synthesis.
pub const SUPERTONIC_3: &str = "sherpa:///supertonic-3";
/// Kokoro 82M speech synthesis.
pub const KOKORO: &str = "sherpa:///kokoro-82m";
/// Multilingual Whisper Large V3 Turbo transcription.
pub const WHISPER_TURBO: &str = "whisper:///whisper-large-v3-turbo";

/// Schemes identifying the pinned local-model runtimes.
pub(crate) fn is_local_provider(provider: &crate::Provider) -> bool {
    matches!(
        provider,
        crate::Provider::Onnx | crate::Provider::Sherpa | crate::Provider::Whisper
    )
}

#[cfg(any(
    feature = "local-face-detection",
    feature = "local-pose",
    feature = "local-object-detection",
    feature = "local-speech"
))]
pub(crate) fn matches(url: &crate::ModelUrl, locator: &str) -> bool {
    locator.split_once(":///").is_some_and(|(provider, model)| {
        url.provider().as_str() == provider && url.model() == model
    })
}

/// The two verified object-detector export layouts.
#[cfg(feature = "local-object-detection")]
#[derive(Clone, Copy)]
pub(crate) enum ObjectModel {
    YoloxNano,
    NanoDet,
}

#[cfg(feature = "local-object-detection")]
impl ObjectModel {
    pub(crate) fn from_url(url: &crate::ModelUrl) -> Option<Self> {
        if matches(url, YOLOX_NANO) {
            Some(Self::YoloxNano)
        } else if matches(url, NANODET_PLUS_M_320) {
            Some(Self::NanoDet)
        } else {
            None
        }
    }
}
