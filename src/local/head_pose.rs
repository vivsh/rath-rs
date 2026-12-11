//! Local head orientation estimates from a selected face crop.
use super::{
    ExecuteLocal, ImageInput, LocalRequest, LocalStage, Rect, client::private, pose_model, still,
    still_codec,
};
use crate::RathError;
use image::{RgbaImage, imageops};
use std::{path::Path, sync::Arc};
use tract_onnx::prelude::*;

const LOAD: &str = "load_head_pose_estimator";
const ESTIMATE: &str = "estimate_head_pose";
const SIDE: usize = 224;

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

/// A caller-owned, reusable head pose estimator that runs on the CPU.
pub struct HeadPoseEstimator {
    plan: Arc<TypedRunnableModel>,
}

impl HeadPoseEstimator {
    /// Loads the supported 6DRepNet ONNX export from a local file.
    /// Missing weights and incompatible models return structured startup diagnostics.
    pub async fn load(path: &Path) -> Result<Self, RathError> {
        let plan = pose_model::load(
            LOAD,
            path,
            SIDE,
            "serving_default_args_0",
            &[("serving_default_output_0_output", &[1, 6])],
        )
        .await?;
        Ok(Self { plan })
    }

    /// Returns the selected face's head pose or a request, decode, or inference diagnostic.
    pub async fn execute(&self, request: EstimateHeadPose<'_>) -> Result<HeadPose, RathError> {
        ExecuteLocal::execute(self, request).await
    }
}

impl ExecuteLocal<EstimateHeadPose<'_>> for HeadPoseEstimator {
    async fn execute(&self, request: EstimateHeadPose<'_>) -> Result<HeadPose, RathError> {
        let (pixels, _) =
            still_codec::decode(ESTIMATE, LocalStage::Validation, 0, request.input, None).await?;
        still::checked_crop(ESTIMATE, request.bounds, pixels.dimensions())
            .map_err(|error| error.with_local_input_index(0))?;
        let bounds = request.bounds.clone();
        let plan = Arc::clone(&self.plan);
        tokio::task::spawn_blocking(move || estimate(&plan, pixels, &bounds))
            .await
            .map_err(|error| {
                pose_model::inference_error(ESTIMATE, format!("Head pose worker failed: {error}"))
            })?
    }
}

/// Runs 6DRepNet on a face resized to the export's RGB ImageNet-normalized input.
fn estimate(
    plan: &Arc<TypedRunnableModel>,
    pixels: RgbaImage,
    bounds: &Rect,
) -> Result<HeadPose, RathError> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let face = imageops::crop_imm(&pixels, bounds.x, bounds.y, bounds.width, bounds.height);
    let output = pose_model::infer(
        ESTIMATE,
        plan,
        face.to_image(),
        (SIDE as u32, SIDE as u32),
        SIDE,
        0.0,
        |rgb| std::array::from_fn(|plane| (rgb[plane] / 255.0 - MEAN[plane]) / STD[plane]),
    )?;
    let values = pose_model::output(ESTIMATE, &output)?;
    let values = <[f32; 6]>::try_from(values).map_err(|_| {
        pose_model::inference_error(ESTIMATE, "6DRepNet must return six rotation values")
    })?;
    decode_pose(values).ok_or_else(|| {
        pose_model::inference_error(
            ESTIMATE,
            "6DRepNet returned a non-finite or degenerate rotation",
        )
    })
}

/// Orthonormalizes the two predicted columns and extracts Z-Y-X Euler angles.
fn decode_pose(values: [f32; 6]) -> Option<HeadPose> {
    let [a, b, c, d, e, f] = values.map(f64::from);
    let x = unit([a, b, c])?;
    let z = unit(cross(x, unit([d, e, f])?))?;
    let y = cross(z, x);
    let horizontal = x[0].hypot(x[1]);
    let (pitch, roll) = if horizontal > 1e-6 {
        (y[2].atan2(z[2]), x[1].atan2(x[0]))
    } else {
        ((-z[1]).atan2(y[1]), 0.0)
    };
    Some(HeadPose {
        yaw_degrees: (-x[2]).atan2(horizontal).to_degrees() as f32,
        pitch_degrees: pitch.to_degrees() as f32,
        roll_degrees: roll.to_degrees() as f32,
    })
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm = v[0].hypot(v[1]).hypot(v[2]);
    (norm.is_finite() && norm > 1e-10).then(|| v.map(|value| value / norm))
}

fn cross([a, b, c]: [f64; 3], [d, e, f]: [f64; 3]) -> [f64; 3] {
    [b * f - c * e, c * d - a * f, a * e - b * d]
}

#[cfg(test)]
#[path = "tests/head_pose.rs"]
mod tests;
