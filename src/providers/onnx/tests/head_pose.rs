use super::*;

/// Euler decoding follows the signed axes, including near-profile orientations.
#[test]
fn decodes_rotation_columns() {
    let a = std::f32::consts::FRAC_1_SQRT_2;
    for (rotation, expected) in [
        ([1., 0., 0., 0., 1., 0.], [0., 0., 0.]),
        ([a, 0., -a, 0., 1., 0.], [45., 0., 0.]),
        ([a, 0., a, 0., 1., 0.], [-45., 0., 0.]),
        ([1., 0., 0., 0., a, a], [0., 45., 0.]),
        ([a, -a, 0., a, a, 0.], [0., 0., -45.]),
        ([0., 0., -1., 0., 1., 0.], [90., 0., 0.]),
    ] {
        let pose = decode_pose(rotation).unwrap();
        for (angle, want) in [pose.yaw_degrees, pose.pitch_degrees, pose.roll_degrees]
            .into_iter()
            .zip(expected)
        {
            assert!((angle - want).abs() < 0.0001, "{pose:?}");
        }
    }
}

/// Degenerate and non-finite rotation columns cannot produce a successful head pose.
#[test]
fn rejects_invalid_rotations() {
    assert!(decode_pose([0.0; 6]).is_none());
    assert!(decode_pose([1., 0., 0., 1., 0., 0.]).is_none());
    assert!(decode_pose([1., 0., 0., f32::NAN, 0., 0.]).is_none());
}
