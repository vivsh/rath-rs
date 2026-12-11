#![cfg(feature = "local-face-detection")]

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use rath::{
    RathError,
    local::{
        CropRect, DetectFaces, DetectedFace, ExecuteLocal, FaceDetector, ImageInput, LocalIssue,
        Rect,
    },
};
use std::{io::Cursor, path::PathBuf};

struct FixtureDetector;

impl ExecuteLocal<DetectFaces<'_>> for FixtureDetector {
    async fn execute(&self, request: DetectFaces<'_>) -> Result<Vec<DetectedFace>, RathError> {
        assert!(matches!(request.input(), ImageInput::Buffer(b"fixture")));
        assert_eq!(request.min_score(), Some(0.75));
        Ok(vec![DetectedFace::new(Rect::new(10, 20, 30, 40), 0.9)])
    }
}

/// Consumers can inject a face result using the same request and rectangle types as the real detector.
#[tokio::test]
async fn mock_returns_a_reusable_crop() {
    let faces = FixtureDetector
        .execute(DetectFaces::new(b"fixture").with_min_score(0.75))
        .await
        .unwrap();
    let crop: CropRect = Rect::new(10, 20, 30, 40);
    assert_eq!(faces[0].bounds, crop);
    assert_eq!(faces[0].score, 0.9);
}

/// A missing model file produces a startup I/O diagnostic.
#[tokio::test]
async fn missing_model_reports_a_loading_failure() {
    let dir = tempfile::tempdir().unwrap();
    let Err(error) = FaceDetector::human(&dir.path().join("missing.onnx")).await else {
        panic!("missing model unexpectedly loaded");
    };
    assert_eq!(error.operation(), Some("load_face_detector"));
    assert!(matches!(
        error.local_media().unwrap().issue,
        LocalIssue::Io(std::io::ErrorKind::NotFound, _)
    ));
}

fn fixtures() -> PathBuf {
    std::env::var_os("RATH_FACE_TEST_DIR")
        .map(PathBuf::from)
        .expect("set RATH_FACE_TEST_DIR to the directory prepared using the README links")
}

fn blank_image() -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(RgbaImage::from_pixel(120, 72, Rgba([28, 28, 28, 255])))
        .write_to(&mut bytes, ImageFormat::Png)
        .unwrap();
    bytes.into_inner()
}

/// The YuNet graph finds the astronaut's face in encoded source coordinates and can be reused.
#[tokio::test]
#[ignore = "requires separately downloaded face model and fixture files"]
async fn real_yunet_detects_human_face() {
    let dir = fixtures();
    let detector = FaceDetector::human(&dir.join("yunet.onnx")).await.unwrap();
    let photo = dir.join("astronaut.png");
    let faces = detector.execute(DetectFaces::new(&photo)).await.unwrap();
    let bounds = &faces.first().expect("expected the astronaut's face").bounds;
    assert!((165..195).contains(&bounds.x), "{faces:?}");
    assert!((55..95).contains(&bounds.y), "{faces:?}");
    assert!((72..118).contains(&bounds.width), "{faces:?}");
    assert!((75..132).contains(&bounds.height), "{faces:?}");
    let encoded = std::fs::read(photo).unwrap();
    assert_eq!(
        detector.execute(DetectFaces::new(&encoded)).await.unwrap(),
        faces
    );
    assert!(
        detector
            .execute(DetectFaces::new(&blank_image()))
            .await
            .unwrap()
            .is_empty()
    );
    let err = detector
        .execute(DetectFaces::new(b"broken image"))
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::InvalidMedia);
}

/// The DeepGHS graph locates a drawn face, accepts both input forms, and rejects incompatible weights.
#[tokio::test]
#[ignore = "requires separately downloaded face model and fixture files"]
async fn real_deepghs_detects_anime_face() {
    let dir = fixtures();
    let detector = FaceDetector::anime(&dir.join("anime-face.onnx"))
        .await
        .unwrap();
    let image = dir.join("anime-portrait.jpg");
    let faces = detector.execute(DetectFaces::new(&image)).await.unwrap();
    let bounds = &faces
        .first()
        .expect("expected the drawn portrait's face")
        .bounds;
    assert!(bounds.width >= 180 && bounds.height >= 200, "{faces:?}");
    assert!(
        (300..750).contains(&(bounds.x + bounds.width / 2)),
        "{faces:?}"
    );
    assert!(
        (220..840).contains(&(bounds.y + bounds.height / 2)),
        "{faces:?}"
    );
    assert!(bounds.x + bounds.width <= 1014 && bounds.y + bounds.height <= 1017);
    let image = std::fs::read(image).unwrap();
    assert_eq!(
        detector.execute(DetectFaces::new(&image)).await.unwrap(),
        faces
    );
    assert!(
        detector
            .execute(DetectFaces::new(&blank_image()))
            .await
            .unwrap()
            .is_empty()
    );
    let Err(error) = FaceDetector::anime(&dir.join("yunet.onnx")).await else {
        panic!("human weights unexpectedly loaded as an anime model");
    };
    assert_eq!(error.operation(), Some("load_face_detector"));
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
}
