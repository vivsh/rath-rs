#![cfg(feature = "local-object-detection")]

use rath::{
    ErrorKind, ModelUrl, Provider, RathError,
    local_models::{NANODET_PLUS_M_320, YOLOX_NANO},
    processing::{ExecuteLocal, ImageInput, LocalIssue, Rect},
    registry::{ProviderFactory, ProviderRegistry},
    vision::{
        DetectObjects, ObjectDetection, ObjectDetectionOptions, ObjectDetector, ObjectImage,
        ObjectTracker,
    },
};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    time::Duration,
};

struct MockObjects;

impl ExecuteLocal<DetectObjects<'_>> for MockObjects {
    async fn execute(&self, request: DetectObjects<'_>) -> Result<Vec<ObjectDetection>, RathError> {
        assert!(matches!(
            request.input(),
            ObjectImage::Encoded(ImageInput::Buffer(b"frame"))
        ));
        assert_eq!(request.classes(), Some(&["backpack"][..]));
        assert_eq!(request.min_score(), Some(0.05));
        Ok(vec![ObjectDetection {
            label: "backpack".into(),
            score: 0.9,
            bounds: Rect::new(10, 20, 120, 180),
        }])
    }
}

impl ProviderFactory<ObjectDetectionOptions> for MockObjects {
    type Client = ObjectDetector;

    async fn create(
        &self,
        url: &ModelUrl,
        options: ObjectDetectionOptions,
    ) -> Result<ObjectDetector, RathError> {
        assert_eq!(url.model(), "coco");
        assert_eq!(options.model_file(), Some(Path::new("fixture.onnx")));
        Ok(ObjectDetector::from_backend(MockObjects))
    }
}

#[tokio::test]
async fn registry_mock_dispatches_a_borrowed_request_and_feeds_the_tracker() {
    let registry = ProviderRegistry::new()
        .with_object_detection_factory(Provider::External("fixture".into()), MockObjects)
        .unwrap();
    let detector = registry
        .object_detection(
            "fixture:///coco",
            ObjectDetectionOptions::default().with_model_file("fixture.onnx"),
        )
        .await
        .unwrap();
    drop(registry);

    let detections = detector
        .execute(
            DetectObjects::new(&b"frame"[..])
                .with_classes(&["backpack"])
                .with_min_score(0.05),
        )
        .await
        .unwrap();
    let tracks = ObjectTracker::new()
        .update(Duration::ZERO, &detections)
        .unwrap();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].id, 1);
    assert_eq!(tracks[0].detection, detections[0]);
}

#[tokio::test]
async fn model_validation_keeps_unknown_missing_and_invalid_weights_distinct() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("detector.onnx");
    let unsupported = ObjectDetector::load("onnx:///unknown", &path)
        .await
        .err()
        .unwrap();
    assert_eq!(unsupported.kind(), ErrorKind::UnsupportedCapability);
    let missing = ObjectDetector::load(YOLOX_NANO, &path).await.err().unwrap();
    assert_eq!(missing.operation(), Some("load_object_detector"));
    assert!(matches!(
        missing.local_media().unwrap().issue,
        LocalIssue::Io(std::io::ErrorKind::NotFound, _)
    ));
    std::fs::write(&path, b"bad graph").unwrap();
    let invalid = ObjectDetector::load(NANODET_PLUS_M_320, &path)
        .await
        .err()
        .unwrap();
    assert_eq!(invalid.operation(), Some("load_object_detector"));
    assert_eq!(
        invalid.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
}

fn model_fixture_dir() -> PathBuf {
    std::env::var_os("RATH_OBJECT_TEST_DIR")
        .map(PathBuf::from)
        .expect("set RATH_OBJECT_TEST_DIR to the directory containing both pinned ONNX files")
}

#[tokio::test]
#[ignore = "requires both pinned object detector weights"]
async fn real_detector_rejects_weights_for_the_other_locator() {
    let dir = model_fixture_dir();
    for (locator, file) in [
        (YOLOX_NANO, "nanodet-plus-m-320.onnx"),
        (NANODET_PLUS_M_320, "yolox-nano.onnx"),
    ] {
        let error = ObjectDetector::load(locator, dir.join(file))
            .await
            .err()
            .unwrap();
        assert_eq!(error.operation(), Some("load_object_detector"));
        assert_eq!(
            error.local_media().unwrap().issue,
            LocalIssue::InvalidRequest
        );
    }
}

#[derive(Deserialize)]
struct Frame {
    clip: String,
    time: f64,
    path: String,
    objects: Vec<GroundTruth>,
}

#[derive(Deserialize)]
struct GroundTruth {
    label: String,
    #[serde(rename = "box")]
    edges: [f64; 4],
    visibility: f64,
}

#[tokio::test]
#[ignore = "requires the two ONNX models and the fixed-class benchmark frames"]
async fn real_detectors_track_backpack_crossing_and_occlusion() {
    let weights = model_fixture_dir();
    let clips = PathBuf::from(std::env::var_os("RATH_OBJECT_CLIP_DIR").expect(
        "set RATH_OBJECT_CLIP_DIR to the benchmark directory containing fixtures/frames.json",
    ));
    let frames: Vec<Frame> =
        serde_json::from_slice(&std::fs::read(clips.join("fixtures/frames.json")).unwrap())
            .unwrap();

    for (locator, file) in [
        (YOLOX_NANO, "yolox-nano.onnx"),
        (NANODET_PLUS_M_320, "nanodet-plus-m-320.onnx"),
    ] {
        let detector = ObjectDetector::load(locator, weights.join(file))
            .await
            .unwrap();
        let path = clips.join(&frames[0].path);
        let bytes = std::fs::read(&path).unwrap();
        let floor = ObjectTracker::for_model(locator)
            .unwrap()
            .detection_min_score();
        let filtered = DetectObjects::new(&path)
            .with_classes(&["backpack"])
            .with_min_score(floor);
        let found = detector.execute(filtered).await.unwrap();
        assert!(!found.is_empty());
        assert_eq!(
            found,
            detector
                .execute(
                    DetectObjects::new(&bytes)
                        .with_classes(&["backpack"])
                        .with_min_score(floor)
                )
                .await
                .unwrap()
        );
        let decoded = image::load_from_memory(&bytes).unwrap();
        let rgba = decoded.to_rgba8();
        let rgb = decoded.to_rgb8();
        assert_eq!(
            found,
            detector
                .execute(
                    DetectObjects::from_rgba8(rgba.width(), rgba.height(), rgba.as_raw())
                        .with_classes(&["backpack"])
                        .with_min_score(floor)
                )
                .await
                .unwrap()
        );
        assert_eq!(
            found,
            detector
                .execute(
                    DetectObjects::from_rgb8(rgb.width(), rgb.height(), rgb.as_raw())
                        .with_classes(&["backpack"])
                        .with_min_score(floor)
                )
                .await
                .unwrap()
        );
        let invalid_raw = detector
            .execute(DetectObjects::from_rgb8(2, 2, &[0; 11]))
            .await
            .unwrap_err();
        assert_eq!(
            invalid_raw.local_media().unwrap().issue,
            LocalIssue::InvalidRequest
        );
        let invalid = detector
            .execute(DetectObjects::new(&b"bad"[..]).with_classes(&["red backpack"]))
            .await
            .unwrap_err();
        assert_eq!(invalid.kind(), ErrorKind::Validation);
        assert!(invalid.to_string().contains("unsupported object class"));
        assert!(
            detector
                .execute(filtered.with_min_score(1.0))
                .await
                .unwrap()
                .is_empty()
        );

        check_clip(&detector, &clips, &frames, "crossing", locator, 43).await;
        check_clip(&detector, &clips, &frames, "occlusion", locator, 33).await;
    }
}

async fn check_clip(
    detector: &ObjectDetector,
    fixtures: &Path,
    frames: &[Frame],
    scene: &str,
    locator: &str,
    min_hits: usize,
) {
    let mut tracker = ObjectTracker::for_model(locator).unwrap();
    let floor = tracker.detection_min_score();
    let mut hits = 0;
    let mut blue = BTreeSet::new();
    let mut before = BTreeSet::new();
    let mut after = BTreeSet::new();
    for frame in frames.iter().filter(|frame| frame.clip == scene) {
        let path = fixtures.join(&frame.path);
        let found = detector
            .execute(
                DetectObjects::new(&path)
                    .with_classes(&["backpack"])
                    .with_min_score(floor),
            )
            .await
            .unwrap();
        let tracks = tracker
            .update(Duration::from_secs_f64(frame.time), &found)
            .unwrap();
        assert!(
            tracks
                .iter()
                .all(|track| track.detection.label == "backpack")
        );
        let mut used = BTreeSet::new();
        for truth in frame
            .objects
            .iter()
            .filter(|object| object.visibility >= 0.45)
        {
            let matched = tracks
                .iter()
                .filter(|track| !used.contains(&track.id))
                .map(|track| (track.id, overlap(&track.detection.bounds, truth.edges)))
                .filter(|&(_, iou)| iou >= 0.50)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((id, _)) = matched {
                used.insert(id);
                hits += 1;
                if truth.label == "blue backpack" {
                    blue.insert(id);
                } else if frame.time < 2.3 {
                    before.insert(id);
                } else if frame.time > 3.3 {
                    after.insert(id);
                }
            }
        }
    }
    assert!(hits >= min_hits, "{scene}: {locator}, {hits} matches");
    assert!(
        !blue.is_empty() && !before.is_empty() && !after.is_empty(),
        "{scene}: expected both bags and recovery after overlap"
    );
    if locator == NANODET_PLUS_M_320 {
        assert_eq!(blue.len(), 1, "{scene}: blue bag must keep its track ID");
    }
    eprintln!(
        "{scene} for {locator}: {hits} matches, blue {blue:?}, red before {before:?}, red after {after:?}"
    );
}

fn overlap(bounds: &Rect, [left, top, right, bottom]: [f64; 4]) -> f64 {
    let x = f64::from(bounds.x);
    let y = f64::from(bounds.y);
    let w = f64::from(bounds.width);
    let h = f64::from(bounds.height);
    let shared =
        (right.min(x + w) - left.max(x)).max(0.0) * (bottom.min(y + h) - top.max(y)).max(0.0);
    shared / (w * h + (right - left) * (bottom - top) - shared)
}
