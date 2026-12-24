//! Local head orientation estimates from a selected face crop.
use super::model::{self, ImageTensor};
use crate::processing::{ExecuteLocal, LocalStage, Rect, still, still_codec};
use crate::{
    ErrorKind, ModelUrl, RathError,
    registry::ProviderFactory,
    vision::{EstimateHeadPose, HeadPose, HeadPoseEstimator, HeadPoseOptions},
};
use image::{RgbaImage, imageops};
use std::sync::Arc;
use tract_onnx::prelude::*;

const LOAD: &str = "load_head_pose_estimator";
const ESTIMATE: &str = "estimate_head_pose";
const SIDE: usize = 224;

/// A caller-owned, reusable head pose estimator that runs on the CPU.
struct OnnxHeadPose {
    plan: Arc<TypedRunnableModel>,
}

impl ProviderFactory<HeadPoseOptions> for super::Onnx {
    type Client = HeadPoseEstimator;

    /// Validate the model before loading the pinned export on the blocking pool.
    async fn create(
        &self,
        url: &ModelUrl,
        options: HeadPoseOptions,
    ) -> Result<HeadPoseEstimator, RathError> {
        if !crate::local_models::matches(url, crate::local_models::SIXDREPNET) {
            return Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "unsupported ONNX head pose estimation model, expected 6drepnet",
            ));
        }
        let path = super::factory::required_file(options.model_file, "head pose estimation")?;
        let plan = model::load(
            LOAD,
            path,
            "pose",
            SIDE,
            "serving_default_args_0",
            &[("serving_default_output_0_output", &[1, 6])],
        )
        .await?;
        Ok(HeadPoseEstimator::from_backend(OnnxHeadPose { plan }))
    }
}

impl ExecuteLocal<EstimateHeadPose<'_>> for OnnxHeadPose {
    async fn execute(&self, request: EstimateHeadPose<'_>) -> Result<HeadPose, RathError> {
        let (pixels, _) =
            still_codec::decode(ESTIMATE, LocalStage::Validation, 0, request.input(), None).await?;
        still::checked_crop(ESTIMATE, request.bounds(), pixels.dimensions())
            .map_err(|error| error.with_local_input_index(0))?;
        let bounds = request.bounds().clone();
        let plan = Arc::clone(&self.plan);
        tokio::task::spawn_blocking(move || estimate(&plan, pixels, &bounds))
            .await
            .map_err(|error| {
                model::inference_error(ESTIMATE, format!("Head pose worker failed: {error}"))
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
    let output = model::infer(
        ESTIMATE,
        plan,
        face.to_image(),
        ImageTensor {
            resized: (SIDE as u32, SIDE as u32),
            side: SIDE,
            background: 0.0,
            filter: imageops::FilterType::CatmullRom,
        },
        |rgb| std::array::from_fn(|plane| (rgb[plane] / 255.0 - MEAN[plane]) / STD[plane]),
    )?;
    let values = model::output(ESTIMATE, &output)?;
    let values = <[f32; 6]>::try_from(values).map_err(|_| {
        model::inference_error(ESTIMATE, "6DRepNet must return six rotation values")
    })?;
    decode_pose(values).ok_or_else(|| {
        model::inference_error(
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
