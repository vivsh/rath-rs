//! CPU inference for the pinned COCO object detectors.
use super::model::{self, ImageTensor};
use crate::{
    ErrorKind, ModelUrl, RathError,
    local_models::ObjectModel as Model,
    processing::{
        ExecuteLocal, LocalStage, Rect,
        image::{invalid, iou},
        still_codec,
    },
    registry::ProviderFactory,
    vision::{
        DetectObjects, MAX_DETECTIONS, ObjectDetection, ObjectDetectionOptions, ObjectDetector,
        ObjectImage,
    },
};
use image::{RgbImage, imageops::FilterType};
use std::sync::Arc;
use tract_onnx::prelude::TypedRunnableModel;

const LOAD: &str = "load_object_detector";
const DETECT: &str = "detect_objects";
const NMS_IOU: f32 = 0.55;

// Contiguous COCO indices used by both upstream ONNX exports.
const LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

impl Model {
    fn side(self) -> usize {
        match self {
            Self::YoloxNano => 416,
            Self::NanoDet => 320,
        }
    }

    fn strides(self) -> &'static [usize] {
        match self {
            Self::YoloxNano => &[8, 16, 32],
            Self::NanoDet => &[8, 16, 32, 64],
        }
    }

    fn output(self) -> &'static [(&'static str, &'static [usize])] {
        match self {
            Self::YoloxNano => &[("output", &[1, 3549, 85])],
            Self::NanoDet => &[("output", &[1, 2125, 112])],
        }
    }

    fn image(self, (width, height): (u32, u32)) -> (ImageTensor, [f64; 2]) {
        let side = self.side();
        let (resized, scale, background) = match self {
            Self::YoloxNano => {
                // YOLOX uses unnormalized BGR with right/bottom letterbox padding.
                let scale = side as f64 / f64::from(width.max(height));
                let adjust =
                    |edge| (f64::from(edge) * scale).floor().clamp(1.0, side as f64) as u32;
                ((adjust(width), adjust(height)), [scale; 2], 114.0)
            }
            Self::NanoDet => (
                (side as u32, side as u32),
                [
                    side as f64 / f64::from(width),
                    side as f64 / f64::from(height),
                ],
                0.0,
            ),
        };
        (
            ImageTensor {
                resized,
                side,
                background,
                filter: FilterType::Triangle,
            },
            scale,
        )
    }

    fn preprocess(self, [r, g, b]: [f32; 3]) -> [f32; 3] {
        match self {
            Self::YoloxNano => [b, g, r],
            Self::NanoDet => [
                (b - 103.53) / 57.375,
                (g - 116.28) / 57.12,
                (r - 123.675) / 58.395,
            ],
        }
    }
}

struct OnnxObjects {
    model: Model,
    plan: Arc<TypedRunnableModel>,
}

impl ProviderFactory<ObjectDetectionOptions> for super::Onnx {
    type Client = ObjectDetector;

    async fn create(
        &self,
        url: &ModelUrl,
        options: ObjectDetectionOptions,
    ) -> Result<ObjectDetector, RathError> {
        let model = Model::from_url(url).ok_or_else(|| {
            RathError::new(
                ErrorKind::UnsupportedCapability,
                "unsupported ONNX object detector, expected yolox-nano or nanodet-plus-m-320",
            )
        })?;
        let input = match model {
            Model::YoloxNano => "images",
            Model::NanoDet => "data",
        };
        let path = super::factory::required_file(options.model_file, "object detection")?;
        let plan = model::load(
            LOAD,
            path,
            "object detection",
            model.side(),
            input,
            model.output(),
        )
        .await?;
        Ok(ObjectDetector::from_backend(OnnxObjects { model, plan }))
    }
}

impl ExecuteLocal<DetectObjects<'_>> for OnnxObjects {
    async fn execute(&self, request: DetectObjects<'_>) -> Result<Vec<ObjectDetection>, RathError> {
        let min_score = request.min_score().unwrap_or(0.10);
        if !(0.0..=1.0).contains(&min_score) {
            return Err(invalid(
                DETECT,
                "minimum object confidence must be between zero and one",
            ));
        }
        let classes = class_filter(request.classes())?;
        let (width, height, alpha, bytes) = match request.input() {
            ObjectImage::Encoded(input) => {
                let (pixels, _) =
                    still_codec::decode(DETECT, LocalStage::Validation, 0, input, None).await?;
                (pixels.width(), pixels.height(), true, pixels.into_raw())
            }
            ObjectImage::Pixels {
                width,
                height,
                alpha,
                bytes,
            } => {
                validate_pixels(width, height, alpha, bytes.len())?;
                (width, height, alpha, bytes.to_vec())
            }
        };
        let plan = Arc::clone(&self.plan);
        let model = self.model;
        tokio::task::spawn_blocking(move || {
            let (input, scale) = model.image((width, height));
            let pixels = opaque_pixels(width, height, bytes, alpha, input.background as u8)?;
            let outputs =
                model::infer_rgb(DETECT, &plan, pixels, input, |rgb| model.preprocess(rgb))?;
            decode(
                model,
                model::output(DETECT, &outputs)?,
                (width, height),
                scale,
                &classes,
                min_score,
            )
        })
        .await
        .map_err(|error| {
            model::inference_error(DETECT, format!("Object detection worker failed: {error}"))
        })?
    }
}

fn class_filter(classes: Option<&[&str]>) -> Result<Vec<usize>, RathError> {
    let Some(classes) = classes else {
        return Ok((0..LABELS.len()).collect());
    };
    if classes.is_empty() {
        return Err(invalid(
            DETECT,
            "object class filter must contain at least one COCO label",
        ));
    }
    let mut included = [false; LABELS.len()];
    for &label in classes {
        let index = LABELS
            .iter()
            .position(|&candidate| candidate == label)
            .ok_or_else(|| {
                invalid(
                    DETECT,
                    &format!("unsupported object class {label:?}; use an exact COCO label"),
                )
            })?;
        included[index] = true;
    }
    Ok(included
        .iter()
        .enumerate()
        .filter_map(|(i, &included)| included.then_some(i))
        .collect())
}

fn validate_pixels(width: u32, height: u32, alpha: bool, len: usize) -> Result<(), RathError> {
    let channels = if alpha { 4 } else { 3 };
    still_codec::buffer_limit(width, height, channels as u64)
        .map_err(|error| still_codec::failure(DETECT, LocalStage::Validation, Some(0), error))?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels));
    if width == 0 || height == 0 || expected != Some(len) {
        return Err(invalid(
            DETECT,
            "decoded frame must have positive dimensions and tightly packed RGB8 or RGBA8 pixels",
        )
        .with_local_input_index(0));
    }
    Ok(())
}

/// Flattens alpha onto the model's padding color before resizing, reusing the owned byte buffer.
fn opaque_pixels(
    width: u32,
    height: u32,
    mut bytes: Vec<u8>,
    alpha: bool,
    background: u8,
) -> Result<RgbImage, RathError> {
    if alpha {
        let pixels = bytes.len() / 4;
        for i in 0..pixels {
            let source = 4 * i;
            let a = u16::from(bytes[source + 3]);
            for channel in 0..3 {
                let color = bytes[source + channel];
                bytes[3 * i + channel] = if a == 255 {
                    color
                } else {
                    ((u16::from(color) * a + u16::from(background) * (255 - a) + 127) / 255) as u8
                };
            }
        }
        bytes.truncate(pixels * 3);
    }
    RgbImage::from_raw(width, height, bytes).ok_or_else(|| {
        model::inference_error(
            DETECT,
            "Object detector received an inconsistent pixel buffer",
        )
    })
}

struct Candidate {
    class: usize,
    score: f32,
    edges: [f32; 4],
}

fn decode(
    model: Model,
    raw: &[f32],
    (width, height): (u32, u32),
    [scale_x, scale_y]: [f64; 2],
    classes: &[usize],
    min_score: f32,
) -> Result<Vec<ObjectDetection>, RathError> {
    let [_, anchors, columns] = model.output()[0].1 else {
        return Err(model::inference_error(
            DETECT,
            "Invalid object detector output contract",
        ));
    };
    if raw.len() != anchors * columns || raw.iter().any(|value| !value.is_finite()) {
        return Err(model::inference_error(
            DETECT,
            "Object detector returned an invalid or non-finite tensor",
        ));
    }

    let mut rows = raw.chunks_exact(*columns);
    let mut candidates = Vec::new();
    for &stride in model.strides() {
        let grid = model.side().div_ceil(stride);
        for (cell, row) in rows.by_ref().take(grid * grid).enumerate() {
            let (objectness, probabilities) = match model {
                Model::YoloxNano => (row[4], &row[5..]),
                Model::NanoDet => (1.0, &row[..LABELS.len()]),
            };
            if !(0.0..=1.0).contains(&objectness)
                || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
            {
                return Err(model::inference_error(
                    DETECT,
                    "Object detector returned an invalid confidence",
                ));
            }
            let mut scores = classes
                .iter()
                .map(|&class| (class, probabilities[class] * objectness))
                .filter(|&(_, score)| score > 0.0 && score >= min_score)
                .peekable();
            if scores.peek().is_none() {
                continue;
            }
            let x = (cell % grid) as f32;
            let y = (cell / grid) as f32;
            let edges = decode_box(model, row, x, y).map(|edge| edge * stride as f32);
            if edges.iter().any(|edge| !edge.is_finite()) {
                return Err(model::inference_error(
                    DETECT,
                    "Object detector returned invalid box coordinates",
                ));
            }
            let clip = |value: f32, scale: f64, limit| {
                (f64::from(value) / scale).clamp(0.0, f64::from(limit)) as f32
            };
            let [l, t, r, b] = edges;
            let edges = [
                clip(l, scale_x, width),
                clip(t, scale_y, height),
                clip(r, scale_x, width),
                clip(b, scale_y, height),
            ];
            if edges[0] < edges[2] && edges[1] < edges[3] {
                candidates.extend(scores.map(|(class, score)| Candidate {
                    class,
                    score,
                    edges,
                }));
            }
        }
    }
    Ok(suppress(candidates))
}

fn decode_box(model: Model, row: &[f32], x: f32, y: f32) -> [f32; 4] {
    match model {
        Model::YoloxNano => {
            let (cx, cy) = (x + row[0], y + row[1]);
            let (w, h) = (row[2].exp() * 0.5, row[3].exp() * 0.5);
            [cx - w, cy - h, cx + w, cy + h]
        }
        Model::NanoDet => {
            let [l, t, r, b] = std::array::from_fn(|i| {
                let start = LABELS.len() + 8 * i;
                distribution_distance(&row[start..start + 8])
            });
            [x - l, y - t, x + r, y + b]
        }
    }
}

/// NanoDet regresses an eight-bin distribution for each edge distance.
fn distribution_distance(logits: &[f32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut total, mut weighted) = (0.0, 0.0);
    for (i, &logit) in logits.iter().enumerate() {
        let weight = (logit - max).exp();
        total += weight;
        weighted += i as f32 * weight;
    }
    weighted / total
}

fn suppress(mut candidates: Vec<Candidate>) -> Vec<ObjectDetection> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut retained: [Vec<[f32; 4]>; LABELS.len()] = std::array::from_fn(|_| Vec::new());
    let mut results = Vec::new();
    for Candidate {
        class,
        score,
        edges,
    } in candidates
    {
        if retained[class]
            .iter()
            .any(|&other| iou(edges, other) > NMS_IOU)
        {
            continue;
        }
        retained[class].push(edges);
        let [left, top, right, bottom] = edges;
        let (x, y) = (left.floor() as u32, top.floor() as u32);
        results.push(ObjectDetection {
            label: LABELS[class].into(),
            score,
            bounds: Rect::new(x, y, right.ceil() as u32 - x, bottom.ceil() as u32 - y),
        });
        if results.len() == MAX_DETECTIONS {
            break;
        }
    }
    results
}

#[cfg(test)]
#[path = "tests/object_detection.rs"]
mod tests;
