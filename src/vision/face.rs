//! Face detection in encoded source coordinates.
use crate::processing::{ImageInput, LocalRequest, Rect, client::private};

/// Detects faces in a still image borrowed through execution.
#[derive(Debug, Clone, Copy)]
pub struct DetectFaces<'a> {
    input: ImageInput<'a>,
    min_score: Option<f32>,
}

impl<'a> DetectFaces<'a> {
    /// Uses a local still-image path or encoded PNG, JPEG, or WebP bytes.
    pub fn new(input: impl Into<ImageInput<'a>>) -> Self {
        Self {
            input: input.into(),
            min_score: None,
        }
    }

    /// Overrides the detector's score threshold. Execution rejects values outside zero through one.
    pub fn with_min_score(mut self, score: f32) -> Self {
        self.min_score = Some(score);
        self
    }

    /// Returns the borrowed image source.
    pub fn input(&self) -> ImageInput<'a> {
        self.input
    }

    /// Returns the explicit score threshold when set.
    pub fn min_score(&self) -> Option<f32> {
        self.min_score
    }
}

/// A face rectangle in original encoded image pixels and its detector confidence.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DetectedFace {
    /// Bounds clipped to the input raster.
    pub bounds: Rect,
    /// Detector-specific confidence from zero through one.
    pub score: f32,
}

impl DetectedFace {
    /// Constructs a detection from source bounds and a confidence score.
    pub fn new(bounds: Rect, score: f32) -> Self {
        Self { bounds, score }
    }
}

impl private::Sealed for DetectFaces<'_> {}
impl LocalRequest for DetectFaces<'_> {
    type Output = Vec<DetectedFace>;
}

super::client::vision_client!(
    FaceDetectionOptions,
    face_detection,
    FaceDetector,
    ErasedFaces,
    DetectFaces,
    Vec<DetectedFace>,
    "face detection"
);

impl FaceDetector {
    /// Opens a local YuNet human face model. Missing or incompatible ONNX files fail before inference.
    pub async fn human(path: impl Into<std::path::PathBuf>) -> Result<Self, crate::RathError> {
        let url = crate::ModelUrl::parse(crate::local_models::YUNET)?;
        crate::registry::ProviderFactory::create(
            &crate::registry::BuiltinProviderFactory,
            &url,
            FaceDetectionOptions::default().with_model_file(path),
        )
        .await
    }
    /// Opens a local AnimeFace model. Missing or incompatible ONNX files fail before inference.
    pub async fn anime(path: impl Into<std::path::PathBuf>) -> Result<Self, crate::RathError> {
        let url = crate::ModelUrl::parse(crate::local_models::ANIME_FACE)?;
        crate::registry::ProviderFactory::create(
            &crate::registry::BuiltinProviderFactory,
            &url,
            FaceDetectionOptions::default().with_model_file(path),
        )
        .await
    }
}
