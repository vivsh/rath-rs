use super::*;
use crate::local_models;

fn detection(label: &str, x: u32, score: f32) -> ObjectDetection {
    ObjectDetection {
        label: label.to_string(),
        score,
        bounds: Rect::new(x, 10, 20, 30),
    }
}

#[test]
fn tracks_two_instances_of_the_same_class_through_a_crossing() {
    let mut tracker = ObjectTracker::new();
    let frames = [
        (0, 48),
        (8, 40),
        (16, 32),
        (24, 24),
        (32, 16),
        (40, 8),
        (48, 0),
    ];
    for (i, (a, b)) in frames.into_iter().enumerate() {
        let (left, right) = (a.min(b), a.max(b));
        let observations = [
            detection("backpack", left, 0.8),
            detection("backpack", right, 0.8),
        ];
        let tracked = tracker
            .update(Duration::from_millis(i as u64 * 100), &observations)
            .unwrap();
        assert_eq!(
            tracked
                .iter()
                .map(|r| (r.id, r.detection.bounds.x))
                .collect::<Vec<_>>(),
            [(1, a), (2, b)]
        );
    }
}

#[test]
fn weak_observation_only_continues_a_track_and_expired_ids_are_not_reused() {
    let mut tracker = ObjectTracker::new();
    let start = tracker
        .update(Duration::ZERO, &[detection("backpack", 10, 0.8)])
        .unwrap();
    assert!(
        tracker
            .update(Duration::from_millis(100), &[])
            .unwrap()
            .is_empty()
    );
    let resumed = tracker
        .update(
            Duration::from_millis(600),
            &[
                detection("backpack", 10, 0.11),
                detection("backpack", 150, 0.11),
                detection("handbag", 10, 0.11),
            ],
        )
        .unwrap();
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed[0].id, start[0].id);

    let new = tracker
        .update(
            Duration::from_millis(1201),
            &[detection("backpack", 10, 0.8)],
        )
        .unwrap();
    assert_eq!(new[0].id, start[0].id + 1);
}

#[test]
fn failed_update_leaves_timestamp_and_tracks_available_for_retry() {
    let mut tracker = ObjectTracker::new();
    tracker
        .update(Duration::ZERO, &[detection("backpack", 10, 0.8)])
        .unwrap();
    let repeated = tracker.update(Duration::ZERO, &[]).unwrap_err();
    assert_eq!(repeated.kind(), crate::ErrorKind::Validation);

    let timestamp = Duration::from_millis(100);
    let mut bad = detection("backpack", 10, 0.8);
    bad.bounds.x = u32::MAX;
    let invalid = tracker
        .update(timestamp, &[detection("dog", 15, 0.8), bad])
        .unwrap_err();
    assert_eq!(invalid.local_media().unwrap().input_index, Some(1));
    let observations = tracker
        .update(
            timestamp,
            &[detection("backpack", 10, 0.11), detection("dog", 10, 0.8)],
        )
        .unwrap();
    assert_eq!(observations[0].id, 1);
    assert_eq!(observations[1].id, 2);
}

#[test]
fn capacity_error_preserves_state() {
    let mut tracker = ObjectTracker::new();
    let detections: Vec<_> = (0..MAX_DETECTIONS)
        .map(|x| detection("dog", x as u32 * 32, 0.9))
        .collect();
    for frame in 0..4 {
        let mut moved = detections.clone();
        for d in &mut moved {
            d.bounds.y = 40 * frame;
        }
        assert_eq!(
            tracker
                .update(Duration::from_millis(u64::from(frame) * 50), &moved)
                .unwrap()
                .len(),
            MAX_DETECTIONS
        );
    }
    let time = Duration::from_millis(200);
    let error = tracker
        .update(time, &[detection("cat", 0, 0.9)])
        .unwrap_err();
    assert_eq!(error.kind(), crate::ErrorKind::OutputLimitReached);
    let result = tracker.update(time, &detections).unwrap();
    assert_eq!(result[0].id, 1);
    assert!(result.iter().all(|track| track.id <= MAX_ACTIVE as u64));
}

#[test]
fn association_preserves_existing_ids_when_the_best_pair_would_strand_a_track() {
    let mut tracker = ObjectTracker::new();
    tracker
        .update(
            Duration::ZERO,
            &[
                detection("backpack", 20, 0.9),
                detection("backpack", 32, 0.9),
            ],
        )
        .unwrap();
    let observations = tracker
        .update(
            Duration::from_millis(200),
            &[
                detection("backpack", 22, 0.9),
                detection("backpack", 8, 0.9),
            ],
        )
        .unwrap();
    assert_eq!(
        observations
            .iter()
            .map(|result| (result.id, result.detection.bounds.x))
            .collect::<Vec<_>>(),
        [(1, 8), (2, 22)]
    );
}

#[test]
fn resumes_a_stopped_object_after_a_missed_frame() {
    let mut tracker = ObjectTracker::new();
    tracker
        .update(Duration::ZERO, &[detection("backpack", 0, 0.9)])
        .unwrap();
    tracker
        .update(Duration::from_millis(50), &[detection("backpack", 10, 0.9)])
        .unwrap();
    tracker.update(Duration::from_millis(100), &[]).unwrap();
    let recovered = tracker
        .update(
            Duration::from_millis(250),
            &[detection("backpack", 10, 0.9)],
        )
        .unwrap();
    assert_eq!(recovered[0].id, 1);
}

#[test]
fn gap_can_cover_a_sparse_sampling_interval() {
    assert!(ObjectTracker::new().with_max_gap(Duration::ZERO).is_err());
    let mut tracker = ObjectTracker::new()
        .with_max_gap(Duration::from_secs(2))
        .unwrap();
    let objects = [detection("backpack", 10, 0.9)];
    assert_eq!(tracker.update(Duration::ZERO, &objects).unwrap()[0].id, 1);
    tracker.update(Duration::from_secs(1), &[]).unwrap();
    assert_eq!(
        tracker.update(Duration::from_secs(2), &objects).unwrap()[0].id,
        1
    );
    assert_eq!(
        tracker
            .update(Duration::from_millis(4001), &objects)
            .unwrap()[0]
            .id,
        2
    );
}

#[test]
fn tracked_model_scores_supply_the_corresponding_detection_floor() {
    let mut yolox = ObjectTracker::for_model(local_models::YOLOX_NANO).unwrap();
    assert_eq!(yolox.detection_min_score(), 0.01);
    let objects = [detection("backpack", 10, 0.03)];
    assert!(
        ObjectTracker::new()
            .update(Duration::ZERO, &objects)
            .unwrap()
            .is_empty()
    );
    assert_eq!(yolox.update(Duration::ZERO, &objects).unwrap()[0].id, 1);
    assert_eq!(
        ObjectTracker::for_model(local_models::NANODET_PLUS_M_320)
            .unwrap()
            .detection_min_score(),
        0.10
    );
    assert!(ObjectTracker::for_model(local_models::YUNET).is_err());
}
