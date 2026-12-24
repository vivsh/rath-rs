//! Class-aware tracking over successive detection results.
use super::{MAX_DETECTIONS, ObjectDetection, object_assignment::assign};
use crate::{
    ErrorKind, ModelUrl, RathError,
    local_models::ObjectModel,
    processing::{
        LocalIssue, LocalMediaDiagnostic, LocalStage, Rect,
        image::{invalid, iou},
    },
};
use std::{collections::BTreeMap, time::Duration};

const OP: &str = "track_objects";
const DEFAULT_MIN_SCORE: f32 = 0.20;
const DEFAULT_MAX_GAP: Duration = Duration::from_millis(600);
const MAX_ACTIVE: usize = 4 * MAX_DETECTIONS;

/// A detection associated with one stream-local track ID.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackedObject {
    /// ID allocated by the tracker. IDs increase and are never reused in that tracker.
    pub id: u64,
    /// The detection observed on this update, in source pixels.
    pub detection: ObjectDetection,
}

/// Tracks detections for one clip or camera stream. Construct a fresh tracker for a new stream.
/// The tracker owns only recent observations and motion estimates.
pub struct ObjectTracker {
    tracks: Vec<Track>,
    last_update: Option<Duration>,
    next_id: u64,
    min_score: f32,
    max_gap: Duration,
}

struct Track {
    id: u64,
    label: String,
    observed_at: Duration,
    edges: [f32; 4],
    velocity: [f32; 2],
}

impl Default for ObjectTracker {
    fn default() -> Self {
        Self {
            tracks: Vec::new(),
            last_update: None,
            next_id: 1,
            min_score: DEFAULT_MIN_SCORE,
            max_gap: DEFAULT_MAX_GAP,
        }
    }
}

impl ObjectTracker {
    /// Creates a tracker with a track-start confidence of 0.20.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a tracker with a caller-selected start confidence in `(0, 1]`.
    /// A detection with at least half that score can continue an existing track.
    pub fn with_min_score(score: f32) -> Result<Self, RathError> {
        if !(score > 0.0 && score <= 1.0) {
            return Err(invalid(
                OP,
                "track-start confidence must be greater than zero and at most one",
            ));
        }
        Ok(Self {
            min_score: score,
            ..Self::default()
        })
    }

    /// Selects the tracking score for a supported built-in COCO model locator.
    /// Use [Self::detection_min_score] with the corresponding detector request.
    /// Other locators require an explicit score via [Self::with_min_score].
    pub fn for_model(locator: &str) -> Result<Self, RathError> {
        let url = ModelUrl::parse(locator)?;
        let score = match ObjectModel::from_url(&url) {
            Some(ObjectModel::YoloxNano) => 0.02,
            Some(ObjectModel::NanoDet) => DEFAULT_MIN_SCORE,
            None => {
                return Err(RathError::new(
                    ErrorKind::UnsupportedCapability,
                    "no tracker score for this model; select one with ObjectTracker::with_min_score",
                ));
            }
        };
        Self::with_min_score(score)
    }

    /// Minimum detector score that lets a weak observation continue a track.
    pub fn detection_min_score(&self) -> f32 {
        self.min_score / 2.0
    }

    /// Overrides the maximum time since a track was observed. The gap must be positive.
    /// Configure it to cover the application's sampling and brief occlusions.
    pub fn with_max_gap(mut self, gap: Duration) -> Result<Self, RathError> {
        if gap.is_zero() {
            return Err(invalid(OP, "maximum track gap must be positive"));
        }
        self.max_gap = gap;
        Ok(self)
    }

    /// Updates the stream with up to 300 detections. Timestamps must strictly increase.
    /// Pass an empty slice for a sampled frame with no detections.
    /// Tracks can resume within the configured gap (600 ms by default). Results are observed boxes sorted by ID.
    /// Invalid input and exceeding the 1,200 retained-track limit leave the tracker unchanged.
    pub fn update(
        &mut self,
        timestamp: Duration,
        detections: &[ObjectDetection],
    ) -> Result<Vec<TrackedObject>, RathError> {
        let boxes = frame_boxes(self.last_update, timestamp, detections)?;
        let predictions: Vec<_> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, track)| timestamp - track.observed_at <= self.max_gap)
            .map(|(index, track)| {
                let last = self
                    .last_update
                    .filter(|last| track.observed_at < *last)
                    .map(|_| track.edges);
                Prediction {
                    index,
                    predicted: track.predict(timestamp),
                    last,
                }
            })
            .collect();
        let assigned = self.associate(&predictions, detections, &boxes);

        let starts = detections
            .iter()
            .zip(&assigned)
            .filter(|(detection, link)| link.is_none() && detection.score >= self.min_score)
            .count();
        if predictions.len() + starts > MAX_ACTIVE
            || self.next_id.checked_add(starts as u64).is_none()
        {
            return Err(
                LocalMediaDiagnostic::new(LocalStage::Validation, LocalIssue::OutputLimit).error(
                    OP,
                    "object tracker exhausted its active-track or ID capacity",
                ),
            );
        }

        let mut result = Vec::new();
        let mut new_tracks = Vec::with_capacity(starts);
        for (j, detection) in detections.iter().enumerate() {
            let id = match assigned[j] {
                Some(i) => {
                    let track = &mut self.tracks[i];
                    track.observe(timestamp, boxes[j]);
                    track.id
                }
                None if detection.score >= self.min_score => {
                    let id = self.next_id;
                    self.next_id += 1;
                    new_tracks.push(Track {
                        id,
                        label: detection.label.clone(),
                        observed_at: timestamp,
                        edges: boxes[j],
                        velocity: [0.0; 2],
                    });
                    id
                }
                None => continue,
            };
            result.push(TrackedObject {
                id,
                detection: detection.clone(),
            });
        }
        self.tracks
            .retain(|track| timestamp - track.observed_at <= self.max_gap);
        self.tracks.extend(new_tracks);
        self.last_update = Some(timestamp);
        result.sort_unstable_by_key(|object| object.id);
        Ok(result)
    }

    fn associate(
        &self,
        predictions: &[Prediction],
        detections: &[ObjectDetection],
        boxes: &[[f32; 4]],
    ) -> Vec<Option<usize>> {
        let mut classes: BTreeMap<&str, Candidates> = BTreeMap::new();
        for (index, prediction) in predictions.iter().enumerate() {
            classes
                .entry(&self.tracks[prediction.index].label)
                .or_default()
                .predictions
                .push(index);
        }
        for (index, detection) in detections.iter().enumerate() {
            if let Some(candidates) = classes.get_mut(detection.label.as_str()) {
                if detection.score >= self.min_score {
                    candidates.strong.push(index);
                } else if detection.score * 2.0 >= self.min_score {
                    candidates.weak.push(index);
                }
            }
        }

        let mut assigned = vec![None; detections.len()];
        let mut matched = vec![false; predictions.len()];
        for candidates in classes.into_values() {
            for (indices, gate) in [(&candidates.strong, 0.15), (&candidates.weak, 0.25)] {
                let available: Vec<_> = candidates
                    .predictions
                    .iter()
                    .copied()
                    .filter(|&i| !matched[i])
                    .collect();
                if available.is_empty() || indices.is_empty() {
                    continue;
                }
                let overlaps: Vec<_> = available
                    .iter()
                    .flat_map(|&i| {
                        indices.iter().map(move |&j| {
                            let score = predictions[i].overlap(boxes[j], gate);
                            if score >= gate { score } else { 0.0 }
                        })
                    })
                    .collect();
                for (i, j) in assign(available.len(), indices.len(), &overlaps) {
                    let prediction = available[i];
                    assigned[indices[j]] = Some(predictions[prediction].index);
                    matched[prediction] = true;
                }
            }
        }
        assigned
    }
}

#[derive(Default)]
struct Candidates {
    predictions: Vec<usize>,
    strong: Vec<usize>,
    weak: Vec<usize>,
}

struct Prediction {
    index: usize,
    predicted: [f32; 4],
    last: Option<[f32; 4]>,
}

impl Prediction {
    fn overlap(&self, bounds: [f32; 4], gate: f32) -> f32 {
        let forecast = iou(self.predicted, bounds);
        if forecast >= gate {
            return forecast;
        }
        // Only retry against the last observation after a missed frame.
        // Prefer a plausible motion match over a stale position.
        self.last
            .map_or(forecast, |last| (0.8 * iou(last, bounds)).max(forecast))
    }
}

impl Track {
    fn predict(&self, timestamp: Duration) -> [f32; 4] {
        let elapsed = (timestamp - self.observed_at).as_secs_f32();
        let [x, y] = self.velocity.map(|value| value * elapsed);
        let [left, top, right, bottom] = self.edges;
        [left + x, top + y, right + x, bottom + y]
    }

    fn observe(&mut self, timestamp: Duration, edges: [f32; 4]) {
        let elapsed = (timestamp - self.observed_at).as_secs_f32();
        let center = |[l, t, r, b]: [f32; 4]| [(l + r) * 0.5, (t + b) * 0.5];
        let [x, y] = center(edges);
        let [old_x, old_y] = center(self.edges);
        self.velocity = [(x - old_x) / elapsed, (y - old_y) / elapsed];
        self.edges = edges;
        self.observed_at = timestamp;
    }
}

fn frame_boxes(
    previous: Option<Duration>,
    timestamp: Duration,
    detections: &[ObjectDetection],
) -> Result<Vec<[f32; 4]>, RathError> {
    if previous.is_some_and(|previous| timestamp <= previous) {
        return Err(invalid(OP, "frame timestamps must strictly increase"));
    }
    if detections.len() > MAX_DETECTIONS {
        return Err(invalid(
            OP,
            "object tracking accepts at most 300 detections per frame",
        ));
    }

    detections
        .iter()
        .enumerate()
        .map(|(index, detection)| {
            let Rect {
                x,
                y,
                width,
                height,
                ..
            } = detection.bounds;
            let right = x.checked_add(width);
            let bottom = y.checked_add(height);
            match (right, bottom) {
                (Some(right), Some(bottom))
                    if right > x
                        && bottom > y
                        && !detection.label.trim().is_empty()
                        && (0.0..=1.0).contains(&detection.score) =>
                {
                    Ok([x, y, right, bottom].map(|edge| edge as f32))
                }
                _ => Err(invalid(
                    OP,
                    "expected a nonempty class, finite confidence in [0, 1] and valid bounds",
                )
                .with_local_input_index(index)),
            }
        })
        .collect()
}

#[cfg(test)]
#[path = "tests/object_tracking.rs"]
mod tests;
