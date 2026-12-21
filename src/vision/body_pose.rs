//! Local 2D body pose detection for all people in an encoded still image.
use crate::processing::{ImageInput, LocalRequest, Rect, client::private};

pub(crate) const JOINTS: usize = 17;

/// Detects body poses in one still image borrowed through execution.
#[derive(Clone, Copy, Debug)]
pub struct DetectBodyPoses<'a> {
    input: ImageInput<'a>,
    min_score: Option<f32>,
}

impl<'a> DetectBodyPoses<'a> {
    /// Borrows a local still-image path or encoded PNG, JPEG, or WebP bytes.
    pub fn new(input: impl Into<ImageInput<'a>>) -> Self {
        Self {
            input: input.into(),
            min_score: None,
        }
    }

    /// Sets the minimum person score. Execution accepts finite values from zero through one.
    pub fn with_min_score(mut self, score: f32) -> Self {
        self.min_score = Some(score);
        self
    }

    /// Returns the borrowed image source.
    pub fn input(&self) -> ImageInput<'a> {
        self.input
    }

    /// Returns the explicit minimum when set. The detector defaults to 0.3.
    pub fn min_score(&self) -> Option<f32> {
        self.min_score
    }
}

/// Anatomical joint names in COCO keypoint order. Left and right belong to the subject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BodyJoint {
    /// Nose.
    Nose,
    /// Left eye.
    LeftEye,
    /// Right eye.
    RightEye,
    /// Left ear.
    LeftEar,
    /// Right ear.
    RightEar,
    /// Left shoulder.
    LeftShoulder,
    /// Right shoulder.
    RightShoulder,
    /// Left elbow.
    LeftElbow,
    /// Right elbow.
    RightElbow,
    /// Left wrist.
    LeftWrist,
    /// Right wrist.
    RightWrist,
    /// Left hip.
    LeftHip,
    /// Right hip.
    RightHip,
    /// Left knee.
    LeftKnee,
    /// Right knee.
    RightKnee,
    /// Left ankle.
    LeftAnkle,
    /// Right ankle.
    RightAnkle,
}

/// One joint in original encoded image pixels with a top-left origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyKeypoint {
    /// Horizontal pixel coordinate clipped to the source raster.
    pub x: f32,
    /// Vertical pixel coordinate clipped to the source raster.
    pub y: f32,
    /// Estimated visibility score from zero through one.
    pub score: f32,
}

/// A detected person and their 17 body keypoints.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyPose {
    /// Person rectangle clipped to the source raster.
    pub bounds: Rect,
    /// Person confidence from zero through one.
    pub score: f32,
    /// Keypoints in COCO order, including those with low visibility.
    pub joints: [BodyKeypoint; JOINTS],
}

impl BodyPose {
    /// Looks up a keypoint by its anatomical name.
    pub fn joint(&self, joint: BodyJoint) -> BodyKeypoint {
        self.joints[joint as usize]
    }
}

impl private::Sealed for DetectBodyPoses<'_> {}
impl LocalRequest for DetectBodyPoses<'_> {
    type Output = Vec<BodyPose>;
}

super::client::vision_client!(
    BodyPoseOptions,
    body_pose,
    BodyPoseDetector,
    ErasedBodyPose,
    DetectBodyPoses,
    Vec<BodyPose>,
    "body pose detection"
);

impl BodyPoseDetector {
    /// Opens a local YOLOX-Pose body pose model. Missing or incompatible ONNX files fail before inference.
    pub async fn load(path: impl Into<std::path::PathBuf>) -> Result<Self, crate::RathError> {
        let url = crate::ModelUrl::parse(crate::local_models::YOLOX_POSE)?;
        crate::registry::ProviderFactory::create(
            &crate::registry::BuiltinProviderFactory,
            &url,
            BodyPoseOptions::default().with_model_file(path),
        )
        .await
    }
}
