use super::*;
use crate::{processing::LocalIssue, vision::BodyJoint};

/// Suppression keeps the stronger box and restores each axis with the source raster scale.
#[test]
fn suppresses_duplicates_and_maps_named_joints() {
    let mut output = vec![0.0; CHANNELS * ANCHORS];
    for (i, x, score) in [
        (0, 50.0, 0.8),
        (1, 51.0, 0.9),
        (2, 240.0, 0.7),
        (3, 500.0, 0.95),
    ] {
        for (channel, value) in [x, 60.0, 50.0, 80.0, score, x, 10.0, 0.8]
            .into_iter()
            .enumerate()
        {
            output[channel * ANCHORS + i] = value;
        }
        output[(5 + 3 * BodyJoint::LeftShoulder as usize) * ANCHORS + i] = 17.0;
    }
    let poses = decode_poses(&output, (600, 640), (300, 320), 0.3).unwrap();
    assert_eq!(poses.len(), 2);
    assert_eq!(poses[0].bounds, Rect::new(52, 40, 100, 160));
    assert_eq!(poses[0].score, 0.9);
    assert_eq!(
        poses[0].joint(BodyJoint::Nose),
        BodyKeypoint {
            x: 102.,
            y: 20.,
            score: 0.8
        }
    );
    assert_eq!(poses[0].joint(BodyJoint::LeftShoulder).x, 34.);
    assert_eq!(poses[1].bounds.x, 430);
    assert!(
        decode_poses(&output, (600, 640), (300, 320), 1.)
            .unwrap()
            .is_empty()
    );
}

/// Invalid model values produce an indexed inference error instead of an empty detection.
#[test]
fn rejects_invalid_pose_output() {
    let mut output = vec![0.0; CHANNELS * ANCHORS];
    output[4 * ANCHORS] = f32::NAN;
    let error = decode_poses(&output, (640, 640), (640, 640), 0.3).unwrap_err();
    let diagnostic = error.local_media().unwrap();
    assert_eq!(diagnostic.issue, LocalIssue::ModelInference);
    assert_eq!(diagnostic.input_index, Some(0));
    assert!(decode_poses(&[0.0], (640, 640), (640, 640), 0.3).is_err());
}
