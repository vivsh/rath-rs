//! Local 2D body pose detection for all people in an encoded still image.
use super::{
    ExecuteLocal, ImageInput, LocalRequest, LocalStage, Rect,
    client::private,
    image::{invalid, iou},
    pose_model, still, still_codec,
};
use crate::RathError;
use image::RgbaImage;
use std::{path::Path, sync::Arc};
use tract_onnx::prelude::*;

const LOAD: &str = "load_body_pose_detector";
const DETECT: &str = "detect_body_poses";
const SIDE: usize = 640;
const ANCHORS: usize = 8400;
const JOINTS: usize = 17;
const CHANNELS: usize = 5 + JOINTS * 3;
const DEFAULT_SCORE: f32 = 0.3;
const NMS_IOU: f32 = 0.65;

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

/// A caller-owned, reusable multi-person body pose detector that runs on the CPU.
pub struct BodyPoseDetector {
    plan: Arc<TypedRunnableModel>,
}

impl BodyPoseDetector {
    /// Loads the supported YOLOX-Pose-m ONNX export from a local file.
    /// Missing weights and incompatible models return structured startup diagnostics.
    pub async fn load(path: &Path) -> Result<Self, RathError> {
        let plan = pose_model::load(
            LOAD,
            path,
            SIDE,
            "images",
            &[("output0", &[1, CHANNELS, ANCHORS])],
        )
        .await?;
        Ok(Self { plan })
    }

    /// Returns poses in descending person confidence. An empty list means no person passed the threshold.
    pub async fn execute(&self, request: DetectBodyPoses<'_>) -> Result<Vec<BodyPose>, RathError> {
        ExecuteLocal::execute(self, request).await
    }
}

impl ExecuteLocal<DetectBodyPoses<'_>> for BodyPoseDetector {
    async fn execute(&self, request: DetectBodyPoses<'_>) -> Result<Vec<BodyPose>, RathError> {
        let min_score = request.min_score.unwrap_or(DEFAULT_SCORE);
        if !(0.0..=1.0).contains(&min_score) {
            return Err(invalid(
                DETECT,
                "minimum body confidence must be between zero and one",
            ));
        }
        let (pixels, _) =
            still_codec::decode(DETECT, LocalStage::Validation, 0, request.input, None).await?;
        let plan = Arc::clone(&self.plan);
        tokio::task::spawn_blocking(move || detect(&plan, pixels, min_score))
            .await
            .map_err(|error| {
                pose_model::inference_error(DETECT, format!("Body pose worker failed: {error}"))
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
    let output = pose_model::infer(DETECT, plan, pixels, resized, SIDE, 114.0, |[r, g, b]| {
        [b, g, r]
    })?;
    decode_poses(
        pose_model::output(DETECT, &output)?,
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
        return Err(pose_model::inference_error(
            DETECT,
            "YOLOX-Pose returned an invalid or non-finite tensor",
        ));
    }
    let scores = &output[4 * ANCHORS..5 * ANCHORS];
    if scores.iter().any(|score| !(0.0..=1.0).contains(score)) {
        return Err(pose_model::inference_error(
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
            return Err(pose_model::inference_error(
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
