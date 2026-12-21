//! Local head orientation estimates from a selected face crop.
use crate::processing::{ImageInput, LocalRequest, Rect, client::private};

/// Estimates the head orientation of one subject in an encoded still image.
#[derive(Clone, Copy, Debug)]
pub struct EstimateHeadPose<'a> {
    input: ImageInput<'a>,
    bounds: &'a Rect,
}

impl<'a> EstimateHeadPose<'a> {
    /// Borrows an image source and a positive face rectangle fully inside its encoded raster.
    pub fn new(input: impl Into<ImageInput<'a>>, bounds: &'a Rect) -> Self {
        Self {
            input: input.into(),
            bounds,
        }
    }

    /// Returns the borrowed image source.
    pub fn input(&self) -> ImageInput<'a> {
        self.input
    }

    /// Returns the selected face rectangle in encoded source pixels.
    pub fn bounds(&self) -> &'a Rect {
        self.bounds
    }
}

/// Camera-relative Euler angles in degrees, using the model's signed Z-Y-X convention.
/// The axes point right, down, and into the image. At a yaw of ±90°, roll is set to zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadPose {
    /// Left or right turn about the vertical axis, in the range −90° to 90°.
    pub yaw_degrees: f32,
    /// Up or down tilt about the horizontal axis, in the range −180° to 180°.
    pub pitch_degrees: f32,
    /// In-plane rotation about the viewing axis, in the range −180° to 180°.
    pub roll_degrees: f32,
}

impl private::Sealed for EstimateHeadPose<'_> {}
impl LocalRequest for EstimateHeadPose<'_> {
    type Output = HeadPose;
}

super::client::vision_client!(
    HeadPoseOptions,
    head_pose,
    HeadPoseEstimator,
    ErasedHeadPose,
    EstimateHeadPose,
    HeadPose,
    "head pose estimation"
);

impl HeadPoseEstimator {
    /// Opens a local 6DRepNet head pose model. Missing or incompatible ONNX files fail before inference.
    pub async fn load(path: impl Into<std::path::PathBuf>) -> Result<Self, crate::RathError> {
        let url = crate::ModelUrl::parse(crate::local_models::SIXDREPNET)?;
        crate::registry::ProviderFactory::create(
            &crate::registry::BuiltinProviderFactory,
            &url,
            HeadPoseOptions::default().with_model_file(path),
        )
        .await
    }
}
