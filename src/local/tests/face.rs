use super::*;

/// Duplicate faces are suppressed, padding is discarded, and each axis maps to source pixels.
#[test]
fn face_selection_restores_source_rectangles() {
    let proposal = |edges, score| Candidate { edges, score };
    let faces = select(
        vec![
            proposal([-2.0, 10.0, 48.0, 50.0], 0.75),
            proposal([-5.0, 10.0, 50.0, 50.0], 0.9),
            proposal([98.0, 31.0, 110.0, 80.0], 0.8),
            proposal([0.0, 64.0, 100.0, 80.0], 0.99),
        ],
        (250, 128),
        (100, 64),
        0.3,
    );
    assert_eq!(
        faces,
        [
            DetectedFace::new(Rect::new(0, 20, 125, 80), 0.9),
            DetectedFace::new(Rect::new(245, 62, 5, 66), 0.8),
        ]
    );
}
