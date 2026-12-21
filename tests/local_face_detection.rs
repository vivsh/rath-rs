#![cfg(feature = "local-face-detection")]

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use rath::{
    ErrorKind, ModelUrl, Provider, RathError,
    processing::{ExecuteLocal, ImageInput, LocalIssue, Rect},
    registry::ProviderFactory,
    vision::{DetectFaces, DetectedFace, FaceDetectionOptions, FaceDetector},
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
    let crop: Rect = Rect::new(10, 20, 30, 40);
    assert_eq!(faces[0].bounds, crop);
    assert_eq!(faces[0].score, 0.9);
}

/// A missing model file produces a startup I/O diagnostic.
#[tokio::test]
async fn missing_model_reports_a_loading_failure() {
    let dir = tempfile::tempdir().unwrap();
    let Err(error) = FaceDetectionOptions::default()
        .with_model_file(dir.path().join("missing.onnx"))
        .create(rath::local_models::YUNET)
        .await
    else {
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
    let detector = FaceDetector::human(dir.join("yunet.onnx")).await.unwrap();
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
    let detector = FaceDetector::anime(dir.join("anime-face.onnx"))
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
    let Err(error) = FaceDetectionOptions::default()
        .with_model_file(dir.join("yunet.onnx"))
        .create(rath::local_models::ANIME_FACE)
        .await
    else {
        panic!("human weights unexpectedly loaded as an anime model");
    };
    assert_eq!(error.operation(), Some("load_face_detector"));
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
}

impl ProviderFactory<FaceDetectionOptions> for FixtureDetector {
    type Client = FaceDetector;
    const ACCEPTS_TRANSLATORS: bool = true;
    async fn create(
        &self,
        url: &ModelUrl,
        options: FaceDetectionOptions,
    ) -> Result<FaceDetector, RathError> {
        assert_eq!(url.model(), "yunet");
        assert_eq!(
            options.model_file(),
            Some(std::path::Path::new("mock.onnx"))
        );
        Ok(FaceDetector::from_backend(Self))
    }
}

/// The selected factory sees the file but can inject a mock without touching it.
#[tokio::test]
async fn registered_faces_outlive_the_registry() {
    let registry = rath::registry::ProviderRegistry::with_builtins()
        .with_face_detection_factory(Provider::Onnx, FixtureDetector)
        .unwrap();
    let client = registry
        .face_detection(
            rath::local_models::YUNET,
            FaceDetectionOptions::default().with_model_file("mock.onnx"),
        )
        .await
        .unwrap();
    drop(registry);
    let bytes = b"fixture".to_vec();
    let faces = client
        .execute(DetectFaces::new(&bytes).with_min_score(0.75))
        .await
        .unwrap();
    assert_eq!(faces[0].bounds, Rect::new(10, 20, 30, 40));
    assert_eq!(bytes, b"fixture");
}

/// Invalid choices are rejected before any graph or media is opened.
#[tokio::test]
async fn missing_files_and_unsupported_routes_are_distinct() {
    for (uri, expected) in [
        (rath::local_models::YUNET, ErrorKind::Validation),
        ("onnx:///unknown", ErrorKind::UnsupportedCapability),
        ("fal:///yunet", ErrorKind::UnsupportedCapability),
    ] {
        let error = FaceDetectionOptions::default()
            .create(uri)
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), expected);
    }
}

/// An explicit refusal is final, including when a built-in detector could open the same model.
#[tokio::test]
async fn selected_face_factory_cannot_fall_back() {
    struct Reject;
    impl ProviderFactory<FaceDetectionOptions> for Reject {
        type Client = FaceDetector;
        const ACCEPTS_TRANSLATORS: bool = true;
        async fn create(
            &self,
            _: &ModelUrl,
            _: FaceDetectionOptions,
        ) -> Result<FaceDetector, RathError> {
            Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "mock refused",
            ))
        }
    }
    let registry = rath::registry::ProviderRegistry::with_builtins()
        .with_face_detection_factory(Provider::Onnx, Reject)
        .unwrap();
    let error = registry
        .face_detection(rath::local_models::YUNET, Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.message(), "mock refused");
    assert_eq!(error.provider(), Some(&Provider::Onnx));
    let error = registry
        .face_detection("onnx:///yunet?api_key_env=NO_SECRET", Default::default())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidUrl);
    assert!(
        registry
            .with_face_detection_factory(Provider::Onnx, FixtureDetector)
            .is_err()
    );
}

/// The two exports keep their distinct source rectangles, scores and thresholds after construction.
#[tokio::test]
#[ignore = "requires separately downloaded face model and fixture files"]
async fn real_face_factories_keep_source_coordinates_and_scores() {
    let dir = fixtures();
    let registry = rath::registry::ProviderRegistry::with_builtins();
    for (url, model, input, expected, score) in [
        (
            rath::local_models::YUNET,
            "yunet.onnx",
            "astronaut.png",
            Rect::new(178, 62, 92, 113),
            0.943366,
        ),
        (
            rath::local_models::ANIME_FACE,
            "anime-face.onnx",
            "anime-portrait.jpg",
            Rect::new(169, 354, 563, 569),
            0.854479,
        ),
    ] {
        let client = registry
            .face_detection(
                url,
                FaceDetectionOptions::default().with_model_file(dir.join(model)),
            )
            .await
            .unwrap();
        let bytes = tokio::fs::read(dir.join(input)).await.unwrap();
        let request = DetectFaces::new(&bytes);
        let faces = client.execute(request).await.unwrap();
        assert_eq!(faces.len(), 1);
        let bounds = &faces[0].bounds;
        for (actual, want) in [
            (bounds.x, expected.x),
            (bounds.y, expected.y),
            (bounds.width, expected.width),
            (bounds.height, expected.height),
        ] {
            assert!(actual.abs_diff(want) <= 1, "{faces:?}");
        }
        assert!((faces[0].score - score).abs() < 0.001, "{faces:?}");
        assert!(
            client
                .execute(request.with_min_score(1.))
                .await
                .unwrap()
                .is_empty()
        );
    }
}

/// Swapping the real detector exports must fail during construction, before any inference.
#[tokio::test]
#[ignore = "requires separately downloaded face models"]
async fn face_constructors_reject_swapped_weights() {
    let dir = fixtures();
    for error in [
        FaceDetector::human(dir.join("anime-face.onnx"))
            .await
            .err()
            .unwrap(),
        FaceDetector::anime(dir.join("yunet.onnx"))
            .await
            .err()
            .unwrap(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.local_media().is_some());
    }
}
