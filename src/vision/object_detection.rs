//! Fixed-class object detection for a borrowed image.
use std::fmt;

use crate::processing::{ImageInput, LocalRequest, Rect, client::private};

pub(crate) const MAX_DETECTIONS: usize = 300;

/// Source image accepted by object detection.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum ObjectImage<'a> {
    /// An encoded still-image path or buffer.
    Encoded(ImageInput<'a>),
    /// Tightly packed, row-major RGB8 or RGBA8 pixels.
    Pixels {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Whether each RGB pixel has a trailing alpha byte.
        alpha: bool,
        /// Borrowed pixels with no row padding.
        bytes: &'a [u8],
    },
}

impl fmt::Debug for ObjectImage<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoded(input) => input.fmt(f),
            Self::Pixels {
                width,
                height,
                alpha,
                bytes,
            } => f
                .debug_struct("Pixels")
                .field("width", width)
                .field("height", height)
                .field("alpha", alpha)
                .field("len", &bytes.len())
                .finish(),
        }
    }
}

/// Detects objects in one encoded image or decoded frame.
#[derive(Clone, Copy, Debug)]
pub struct DetectObjects<'a> {
    input: ObjectImage<'a>,
    classes: Option<&'a [&'a str]>,
    min_score: Option<f32>,
}

impl<'a> DetectObjects<'a> {
    /// Borrows a local image path or encoded PNG, JPEG or WebP bytes.
    pub fn new(input: impl Into<ImageInput<'a>>) -> Self {
        Self {
            input: ObjectImage::Encoded(input.into()),
            classes: None,
            min_score: None,
        }
    }

    /// Borrows tightly packed, row-major RGB8 pixels. Execution validates dimensions and length.
    pub fn from_rgb8(width: u32, height: u32, bytes: &'a [u8]) -> Self {
        Self::pixels(width, height, false, bytes)
    }

    /// Borrows tightly packed, row-major RGBA8 pixels. Execution validates dimensions and length.
    pub fn from_rgba8(width: u32, height: u32, bytes: &'a [u8]) -> Self {
        Self::pixels(width, height, true, bytes)
    }

    fn pixels(width: u32, height: u32, alpha: bool, bytes: &'a [u8]) -> Self {
        Self {
            input: ObjectImage::Pixels {
                width,
                height,
                alpha,
                bytes,
            },
            classes: None,
            min_score: None,
        }
    }

    /// Restricts detections to a nonempty list of exact model labels, such as `"backpack"`.
    /// An unsupported label fails validation before image decoding. By default all classes are used.
    pub fn with_classes(mut self, classes: &'a [&'a str]) -> Self {
        self.classes = Some(classes);
        self
    }

    /// Overrides the detector's default minimum of 0.10. Accepts finite values in `[0, 1]`.
    /// For tracking, use [super::ObjectTracker::detection_min_score] to retain weak candidates.
    pub fn with_min_score(mut self, score: f32) -> Self {
        self.min_score = Some(score);
        self
    }

    /// Returns the borrowed input image.
    pub fn input(&self) -> ObjectImage<'a> {
        self.input
    }

    /// Returns the explicit class filter, if supplied.
    pub fn classes(&self) -> Option<&'a [&'a str]> {
        self.classes
    }

    /// Returns the explicit score threshold, if supplied.
    pub fn min_score(&self) -> Option<f32> {
        self.min_score
    }
}

/// One detected instance of a model class.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectDetection {
    /// Exact class label, lowercase for the built-in COCO models.
    pub label: String,
    /// Model confidence from zero through one.
    pub score: f32,
    /// Nonempty rectangle clipped to the source raster.
    pub bounds: Rect,
}

impl private::Sealed for DetectObjects<'_> {}
impl LocalRequest for DetectObjects<'_> {
    type Output = Vec<ObjectDetection>;
}

super::client::vision_client!(
    ObjectDetectionOptions,
    object_detection,
    ObjectDetector,
    ErasedObjectDetection,
    DetectObjects,
    Vec<ObjectDetection>,
    "object detection"
);

impl ObjectDetector {
    /// Compiles a local ONNX detector for a supported [crate::local_models] locator.
    /// Unknown locators, missing files and incompatible weights fail during construction.
    /// The built-in detector returns up to 300 detections in descending confidence order.
    pub async fn load(
        locator: &str,
        path: impl Into<std::path::PathBuf>,
    ) -> Result<Self, crate::RathError> {
        ObjectDetectionOptions::default()
            .with_model_file(path)
            .create(locator)
            .await
    }
}
