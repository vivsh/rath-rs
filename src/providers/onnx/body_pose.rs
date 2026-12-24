//! Local 2D body pose detection for all people in an encoded still image.
use super::model::{self, ImageTensor};
use crate::processing::{
    ExecuteLocal, LocalStage, Rect,
    image::{invalid, iou},
    still, still_codec,
};
use crate::{
    ErrorKind, ModelUrl, RathError,
    registry::ProviderFactory,
    vision::{BodyKeypoint, BodyPose, BodyPoseDetector, BodyPoseOptions, DetectBodyPoses, JOINTS},
};
use image::RgbaImage;
use std::sync::Arc;
use tract_onnx::prelude::*;

const LOAD: &str = "load_body_pose_detector";
const DETECT: &str = "detect_body_poses";
const SIDE: usize = 640;
const ANCHORS: usize = 8400;
const CHANNELS: usize = 5 + JOINTS * 3;
const DEFAULT_SCORE: f32 = 0.3;
const NMS_IOU: f32 = 0.65;

/// A caller-owned, reusable multi-person body pose detector that runs on the CPU.
struct OnnxBodyPose {
    plan: Arc<TypedRunnableModel>,
}

impl ProviderFactory<BodyPoseOptions> for super::Onnx {
    type Client = BodyPoseDetector;

    /// Validate the model before loading the pinned export on the blocking pool.
    async fn create(
        &self,
        url: &ModelUrl,
        options: BodyPoseOptions,
    ) -> Result<BodyPoseDetector, RathError> {
        if !crate::local_models::matches(url, crate::local_models::YOLOX_POSE) {
            return Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "unsupported ONNX body pose detection model, expected yolox-pose-m",
            ));
        }
        let path = super::factory::required_file(options.model_file, "body pose detection")?;
        let plan = model::load(
            LOAD,
            path,
            "pose",
            SIDE,
            "images",
            &[("output0", &[1, CHANNELS, ANCHORS])],
        )
        .await?;
        Ok(BodyPoseDetector::from_backend(OnnxBodyPose { plan }))
    }
}

impl ExecuteLocal<DetectBodyPoses<'_>> for OnnxBodyPose {
    async fn execute(&self, request: DetectBodyPoses<'_>) -> Result<Vec<BodyPose>, RathError> {
        let min_score = request.min_score().unwrap_or(DEFAULT_SCORE);
        if !(0.0..=1.0).contains(&min_score) {
            return Err(invalid(
                DETECT,
                "minimum body confidence must be between zero and one",
            ));
        }
        let (pixels, _) =
            still_codec::decode(DETECT, LocalStage::Validation, 0, request.input(), None).await?;
        let plan = Arc::clone(&self.plan);
        tokio::task::spawn_blocking(move || detect(&plan, pixels, min_score))
            .await
            .map_err(|error| {
                model::inference_error(DETECT, format!("Body pose worker failed: {error}"))
            })?
    }
}

/// Runs YOLOX-Pose with BGR pixels in a 640-square letterbox padded on the right and bottom.
fn detect(
    plan: &Arc<TypedRunnableModel>,
    pixels: RgbaImage,
    min_score: f32,
) -> Result<Vec<BodyPose>, RathError> {
    let original = pixels.dimensions();
    let resized = still::contained(
        f64::from(original.0) / f64::from(original.1),
        SIDE as u32,
        SIDE as u32,
    );
    let output = model::infer(
        DETECT,
        plan,
        pixels,
        ImageTensor {
            resized,
            side: SIDE,
            background: 114.0,
            filter: image::imageops::FilterType::CatmullRom,
        },
        |[r, g, b]| [b, g, r],
    )?;
    decode_poses(
        model::output(DETECT, &output)?,
        original,
        resized,
        min_score,
    )
}

/// Clips and suppresses overlapping boxes in model pixels before restoring source coordinates.
fn decode_poses(
    output: &[f32],
    (width, height): (u32, u32),
    (resized_w, resized_h): (u32, u32),
    min_score: f32,
) -> Result<Vec<BodyPose>, RathError> {
    if output.len() != CHANNELS * ANCHORS || output.iter().any(|value| !value.is_finite()) {
        return Err(model::inference_error(
            DETECT,
            "YOLOX-Pose returned an invalid or non-finite tensor",
        ));
    }
    let scores = &output[4 * ANCHORS..5 * ANCHORS];
    if scores.iter().any(|score| !(0.0..=1.0).contains(score)) {
        return Err(model::inference_error(
            DETECT,
            "YOLOX-Pose returned an invalid person confidence",
        ));
    }
    let mut indices: Vec<_> = (0..ANCHORS)
        .filter(|&i| scores[i] > 0.0 && scores[i] >= min_score)
        .collect();
    indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut retained = Vec::new();
    let mut results = Vec::new();
    let source_x = |x: f32| f64::from(x) * f64::from(width) / f64::from(resized_w);
    let source_y = |y: f32| f64::from(y) * f64::from(height) / f64::from(resized_h);
    for index in indices {
        let channel = |c| output[c * ANCHORS + index];
        let (cx, cy, w, h) = (channel(0), channel(1), channel(2), channel(3));
        let edges = [
            (cx - w / 2.0).clamp(0.0, resized_w as f32),
            (cy - h / 2.0).clamp(0.0, resized_h as f32),
            (cx + w / 2.0).clamp(0.0, resized_w as f32),
            (cy + h / 2.0).clamp(0.0, resized_h as f32),
        ];
        let [left, top, right, bottom] = edges;
        if left >= right
            || top >= bottom
            || retained.iter().any(|&other| iou(edges, other) > NMS_IOU)
        {
            continue;
        }
        retained.push(edges);
        let (x, y) = (source_x(left).floor() as u32, source_y(top).floor() as u32);
        let bounds = Rect::new(
            x,
            y,
            source_x(right).ceil() as u32 - x,
            source_y(bottom).ceil() as u32 - y,
        );
        let joints = std::array::from_fn(|joint| {
            let first = 5 + joint * 3;
            BodyKeypoint {
                x: source_x(channel(first)).clamp(0.0, f64::from(width - 1)) as f32,
                y: source_y(channel(first + 1)).clamp(0.0, f64::from(height - 1)) as f32,
                score: channel(first + 2),
            }
        });
        if joints
            .iter()
            .any(|joint| !(0.0..=1.0).contains(&joint.score))
        {
            return Err(model::inference_error(
                DETECT,
                "YOLOX-Pose returned an invalid joint confidence",
            ));
        }
        results.push(BodyPose {
            bounds,
            score: scores[index],
            joints,
        });
    }
    Ok(results)
}

#[cfg(test)]
#[path = "tests/body_pose.rs"]
mod tests;
