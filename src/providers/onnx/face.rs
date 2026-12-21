//! CPU face detection over encoded still images.
use crate::processing::{
    ExecuteLocal, LocalIssue, LocalStage, Rect,
    diagnostic::{LocalMediaDiagnostic, io_error},
    image::{invalid, iou},
    still, still_codec,
};
use crate::{
    ErrorKind, ModelUrl, RathError,
    registry::ProviderFactory,
    vision::{DetectFaces, DetectedFace, FaceDetectionOptions, FaceDetector},
};
use image::RgbaImage;
use std::{fs::File, io::BufReader, path::Path, sync::Arc};
use tract_onnx::prelude::*;

const LOAD: &str = "load_face_detector";
const DETECT: &str = "detect_faces";
const SIDE: u32 = 640;
const PLANES: usize = SIDE as usize * SIDE as usize;
const YUNET_STRIDES: [u32; 3] = [8, 16, 32];
const ANIME_ANCHORS: usize = 8400;

#[derive(Clone, Copy)]
enum ModelKind {
    Human,
    Anime,
}

/// A caller-owned face model compiled for CPU inference and reusable across still images.
struct OnnxFaces {
    plan: Arc<TypedRunnableModel>,
    kind: ModelKind,
}

impl ProviderFactory<FaceDetectionOptions> for super::Onnx {
    type Client = FaceDetector;

    /// Resolve the export before opening any file, then compile on a blocking worker.
    async fn create(
        &self,
        url: &ModelUrl,
        options: FaceDetectionOptions,
    ) -> Result<FaceDetector, RathError> {
        let kind = match url {
            url if crate::local_models::matches(url, crate::local_models::YUNET) => {
                ModelKind::Human
            }
            url if crate::local_models::matches(url, crate::local_models::ANIME_FACE) => {
                ModelKind::Anime
            }
            _ => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "unsupported ONNX face model, expected yunet or animeface",
                ));
            }
        };
        let path = super::factory::required_file(options.model_file, "face detection")?;
        tokio::task::spawn_blocking(move || load(&path, kind))
            .await
            .map_err(|err| io_error(LOAD, LocalStage::Validation, std::io::Error::other(err)))?
            .map(FaceDetector::from_backend)
    }
}

impl ExecuteLocal<DetectFaces<'_>> for OnnxFaces {
    async fn execute(&self, request: DetectFaces<'_>) -> Result<Vec<DetectedFace>, RathError> {
        let kind = self.kind;
        let min_score = request.min_score().unwrap_or(match kind {
            ModelKind::Human => 0.6,
            ModelKind::Anime => 0.278,
        });
        if !(0.0..=1.0).contains(&min_score) {
            return Err(invalid(
                DETECT,
                "face confidence must be between zero and one",
            ));
        }
        let (pixels, _) =
            still_codec::decode(DETECT, LocalStage::Validation, 0, request.input(), None).await?;
        let plan = Arc::clone(&self.plan);
        tokio::task::spawn_blocking(move || detect(&plan, kind, pixels, min_score))
            .await
            .map_err(|err| io_error(DETECT, LocalStage::Render, std::io::Error::other(err)))?
            .map_err(|err| err.with_local_input_index(0))
    }
}

/// Validates concrete input and output shapes before retaining the compiled CPU plan.
fn load(path: &Path, kind: ModelKind) -> Result<OnnxFaces, RathError> {
    let file = File::open(path).map_err(|err| io_error(LOAD, LocalStage::Validation, err))?;
    let model_error = |err: TractError| invalid(LOAD, &format!("Invalid face model: {err:#}"));
    // The anime export carries symbolic intermediate shapes. Infer them from the fixed input.
    let onnx = tract_onnx::onnx().with_ignore_value_info(matches!(kind, ModelKind::Anime));
    let proto = onnx
        .proto_model_for_read(&mut BufReader::new(file))
        .map_err(model_error)?;
    let graph = proto
        .graph
        .as_ref()
        .ok_or_else(|| invalid(LOAD, "Face model has no graph"))?;
    let (input, outputs): (&str, &[&str]) = match kind {
        ModelKind::Human => (
            "input",
            &[
                "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16",
                "bbox_32", "kps_8", "kps_16", "kps_32",
            ],
        ),
        ModelKind::Anime => ("images", &["output0"]),
    };
    if graph.input.len() != 1
        || graph.input[0].name != input
        || !graph
            .output
            .iter()
            .map(|output| output.name.as_str())
            .eq(outputs.iter().copied())
    {
        return Err(invalid(
            LOAD,
            "Face model endpoints do not match the selected detector",
        ));
    }
    let model = onnx
        .model_for_proto_model(&proto)
        .and_then(|model| {
            model.with_input_fact(0, f32::fact([1, 3, SIDE as usize, SIDE as usize]).into())
        })
        .and_then(|model| model.into_optimized())
        .map_err(model_error)?;
    match kind {
        ModelKind::Human => {
            for (head, stride) in YUNET_STRIDES.into_iter().enumerate() {
                let anchors = (SIDE / stride).pow(2) as usize;
                for (group, channels) in [1, 1, 4, 10].into_iter().enumerate() {
                    validate_output(&model, group * 3 + head, [1, anchors, channels])?;
                }
            }
        }
        ModelKind::Anime => validate_output(&model, 0, [1, 5, ANIME_ANCHORS])?,
    }
    let plan = model.into_runnable().map_err(model_error)?;
    Ok(OnnxFaces { plan, kind })
}

fn validate_output(model: &TypedModel, index: usize, shape: [usize; 3]) -> Result<(), RathError> {
    let fact = model
        .output_fact(index)
        .map_err(|err| invalid(LOAD, &format!("Cannot inspect face model output: {err:#}")))?;
    if fact.datum_type != f32::datum_type() || fact.shape.as_concrete() != Some(&shape) {
        return Err(invalid(
            LOAD,
            &format!("Face model output {index} must contain f32 values with shape {shape:?}"),
        ));
    }
    Ok(())
}

fn inference_error(message: impl Into<String>) -> RathError {
    LocalMediaDiagnostic::new(LocalStage::Render, LocalIssue::ModelInference).error(DETECT, message)
}

/// Inference and preprocessing run on the blocking pool. All input and output tensors are request-local.
fn detect(
    plan: &Arc<TypedRunnableModel>,
    kind: ModelKind,
    pixels: RgbaImage,
    min_score: f32,
) -> Result<Vec<DetectedFace>, RathError> {
    let original = pixels.dimensions();
    let (w, h) = match kind {
        ModelKind::Human => {
            still::contained(f64::from(original.0) / f64::from(original.1), SIDE, SIDE)
        }
        // DeepGHS's fixed-size inference stretches the input and restores each axis independently.
        ModelKind::Anime => (SIDE, SIDE),
    };
    let pixels = still::resize(pixels, w, h)
        .map_err(|err| still_codec::failure(DETECT, LocalStage::Render, Some(0), err))?;
    let mut input = vec![0.0; 3 * PLANES];
    let (channels, scale) = match kind {
        ModelKind::Human => ([2, 1, 0], 1.0),
        ModelKind::Anime => ([0, 1, 2], 1.0 / 255.0),
    };
    for (x, y, pixel) in pixels.enumerate_pixels() {
        let offset = (y * SIDE + x) as usize;
        let weight = f32::from(pixel[3]) / 255.0 * scale;
        for (plane, channel) in channels.into_iter().enumerate() {
            input[plane * PLANES + offset] = f32::from(pixel[channel]) * weight;
        }
    }
    let tensor = Tensor::from_shape(&[1, 3, SIDE as usize, SIDE as usize], &input)
        .map_err(|err| inference_error(format!("Could not prepare face model input: {err:#}")))?;
    let output = plan
        .run(tvec!(tensor.into()))
        .map_err(|err| inference_error(format!("Face inference failed: {err:#}")))?;
    let (candidates, overlap) = match kind {
        ModelKind::Human => (yunet(&output, min_score)?, 0.3),
        ModelKind::Anime => (anime(&output, min_score)?, 0.7),
    };
    Ok(select(candidates, original, (w, h), overlap))
}

/// A scored bounding box in model input pixels before clipping and integer rounding.
struct Candidate {
    edges: [f32; 4],
    score: f32,
}

impl Candidate {
    fn from_center(cx: f32, cy: f32, w: f32, h: f32, score: f32) -> Self {
        Self {
            edges: [cx - w / 2., cy - h / 2., cx + w / 2., cy + h / 2.],
            score,
        }
    }
}

fn output_at(outputs: &[TValue], i: usize) -> Result<&[f32], RathError> {
    outputs
        .get(i)
        .ok_or_else(|| inference_error("Face model omitted an output"))?
        .try_as_plain_ram()
        .map_err(|_| inference_error("Face model output is unavailable in CPU memory"))?
        .as_slice::<f32>()
        .map_err(|_| inference_error("Face model output must contain float pixels or scores"))
}

/// Decodes YuNet's three feature grids using matched classification and objectness scores.
fn yunet(outputs: &[TValue], threshold: f32) -> Result<Vec<Candidate>, RathError> {
    let mut result = Vec::new();
    for (level, stride) in YUNET_STRIDES.into_iter().enumerate() {
        let cols = (SIDE / stride) as usize;
        let cls = output_at(outputs, level)?;
        let obj = output_at(outputs, level + 3)?;
        let boxes = output_at(outputs, level + 6)?;
        for (anchor, ((cls, obj), bbox)) in
            cls.iter().zip(obj).zip(boxes.chunks_exact(4)).enumerate()
        {
            if !cls.is_finite() || !obj.is_finite() {
                return Err(inference_error("YuNet returned a nonfinite confidence"));
            }
            let score = (cls.clamp(0., 1.) * obj.clamp(0., 1.)).sqrt();
            if score < threshold {
                continue;
            }
            let scale = stride as f32;
            let cx = ((anchor % cols) as f32 + bbox[0]) * scale;
            let cy = ((anchor / cols) as f32 + bbox[1]) * scale;
            let candidate =
                Candidate::from_center(cx, cy, bbox[2].exp() * scale, bbox[3].exp() * scale, score);
            if !candidate.edges.iter().all(|coord| coord.is_finite()) {
                return Err(inference_error("YuNet returned nonfinite face bounds"));
            }
            result.push(candidate);
        }
    }
    Ok(result)
}

/// Reads the anime detector's four center/size planes and its single confidence plane.
fn anime(outputs: &[TValue], threshold: f32) -> Result<Vec<Candidate>, RathError> {
    let output = output_at(outputs, 0)?;
    let mut result = Vec::new();
    let mut planes = output.chunks_exact(ANIME_ANCHORS);
    let (Some(xs), Some(ys), Some(widths), Some(heights), Some(scores)) = (
        planes.next(),
        planes.next(),
        planes.next(),
        planes.next(),
        planes.next(),
    ) else {
        return Err(inference_error(
            "Anime face model output is missing prediction planes",
        ));
    };
    for (i, &score) in scores.iter().enumerate() {
        if !(0.0..=1.0).contains(&score) {
            return Err(inference_error(
                "Anime face model returned an invalid confidence",
            ));
        }
        if score >= threshold {
            let candidate = Candidate::from_center(xs[i], ys[i], widths[i], heights[i], score);
            if !candidate.edges.iter().all(|coord| coord.is_finite()) {
                return Err(inference_error(
                    "Anime face model returned nonfinite face bounds",
                ));
            }
            result.push(candidate);
        }
    }
    Ok(result)
}

/// Clips boxes to the unpadded image, suppresses duplicates, then restores original pixel coordinates.
fn select(
    mut candidates: Vec<Candidate>,
    original: (u32, u32),
    resized: (u32, u32),
    nms: f32,
) -> Vec<DetectedFace> {
    let (w, h) = (resized.0 as f32, resized.1 as f32);
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut retained: Vec<Candidate> = Vec::new();
    for mut candidate in candidates {
        let [l, t, r, b] = candidate.edges;
        candidate.edges = [
            l.clamp(0., w),
            t.clamp(0., h),
            r.clamp(0., w),
            b.clamp(0., h),
        ];
        let [l, t, r, b] = candidate.edges;
        if l < r
            && t < b
            && !retained
                .iter()
                .any(|other| iou(candidate.edges, other.edges) > nms)
        {
            retained.push(candidate);
        }
    }
    let x = |p: f32| f64::from(p) * f64::from(original.0) / f64::from(resized.0);
    let y = |p: f32| f64::from(p) * f64::from(original.1) / f64::from(resized.1);
    retained
        .into_iter()
        .map(|candidate| {
            let [l, t, r, b] = candidate.edges;
            let (left, top) = (x(l).floor() as u32, y(t).floor() as u32);
            let (right, bottom) = (x(r).ceil() as u32, y(b).ceil() as u32);
            DetectedFace::new(
                Rect::new(left, top, right - left, bottom - top),
                candidate.score,
            )
        })
        .collect()
}

#[cfg(test)]
#[path = "tests/face.rs"]
mod tests;
