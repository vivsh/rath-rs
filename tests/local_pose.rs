#![cfg(feature = "local-pose")]

use image::{ImageFormat, Rgba, RgbaImage, imageops};
use rath::{
    ErrorKind, ModelUrl, Provider, RathError,
    processing::{ExecuteLocal, ImageInput, LocalIssue, Rect},
    registry::{ProviderFactory, ProviderRegistry},
    vision::{
        BodyJoint, BodyKeypoint, BodyPose, BodyPoseDetector, BodyPoseOptions, DetectBodyPoses,
        EstimateHeadPose, HeadPose, HeadPoseEstimator, HeadPoseOptions,
    },
};
use std::{io::Cursor, path::PathBuf};

struct MockPose;

impl ExecuteLocal<EstimateHeadPose<'_>> for MockPose {
    async fn execute(&self, request: EstimateHeadPose<'_>) -> Result<HeadPose, RathError> {
        assert!(matches!(request.input(), ImageInput::Buffer(b"face")));
        assert_eq!(request.bounds(), &Rect::new(12, 20, 60, 72));
        Ok(HeadPose {
            yaw_degrees: 22.0,
            pitch_degrees: 4.0,
            roll_degrees: -7.0,
        })
    }
}

impl ExecuteLocal<DetectBodyPoses<'_>> for MockPose {
    async fn execute(&self, request: DetectBodyPoses<'_>) -> Result<Vec<BodyPose>, RathError> {
        assert!(matches!(request.input(), ImageInput::Buffer(b"body")));
        assert_eq!(request.min_score(), Some(0.75));
        let mut joints = [BodyKeypoint {
            x: 0.,
            y: 0.,
            score: 0.,
        }; 17];
        joints[BodyJoint::LeftWrist as usize] = BodyKeypoint {
            x: 104.,
            y: 62.,
            score: 0.94,
        };
        Ok(vec![BodyPose {
            bounds: Rect::new(12, 20, 180, 200),
            score: 0.9,
            joints,
        }])
    }
}

/// A consumer can inject head and body results through the production request types.
#[tokio::test]
async fn mock_pose_requests_are_typed_and_borrow_the_inputs() {
    let bounds = Rect::new(12, 20, 60, 72);
    let head = MockPose
        .execute(EstimateHeadPose::new(b"face", &bounds))
        .await
        .unwrap();
    assert_eq!(head.yaw_degrees, 22.0);
    let bodies = MockPose
        .execute(DetectBodyPoses::new(b"body").with_min_score(0.75))
        .await
        .unwrap();
    assert_eq!(bodies[0].joint(BodyJoint::LeftWrist).x, 104.0);
    assert_eq!(bodies[0].joint(BodyJoint::RightWrist).score, 0.0);
}

/// Missing and malformed local weights report the responsible model-load operation.
#[tokio::test]
async fn invalid_model_files_are_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("pose.onnx");
    let Err(error) = HeadPoseOptions::default()
        .with_model_file(&model)
        .create(rath::local_models::SIXDREPNET)
        .await
    else {
        panic!("missing head weights loaded");
    };
    assert_eq!(error.operation(), Some("load_head_pose_estimator"));
    assert!(matches!(
        error.local_media().unwrap().issue,
        LocalIssue::Io(std::io::ErrorKind::NotFound, _)
    ));
    std::fs::write(&model, b"bad graph").unwrap();
    let Err(error) = BodyPoseOptions::default()
        .with_model_file(&model)
        .create(rath::local_models::YOLOX_POSE)
        .await
    else {
        panic!("malformed body weights loaded");
    };
    assert_eq!(error.operation(), Some("load_body_pose_detector"));
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
}

fn fixtures() -> PathBuf {
    std::env::var_os("RATH_POSE_TEST_DIR")
        .map(PathBuf::from)
        .expect("set RATH_POSE_TEST_DIR to the directory prepared using the README")
}

fn as_png(raster: &RgbaImage) -> Vec<u8> {
    let mut encoded = Cursor::new(Vec::new());
    raster.write_to(&mut encoded, ImageFormat::Png).unwrap();
    encoded.into_inner()
}

/// The pinned head model estimates plausible angles for both sources and diagnoses bad input.
#[tokio::test]
#[ignore = "requires separately downloaded pose model and fixture files"]
async fn real_head_pose_on_photo_and_anime() {
    let dir = fixtures();
    let head = HeadPoseEstimator::load(dir.join("sixdrepnet.onnx"))
        .await
        .unwrap();
    let astronaut = dir.join("astronaut.png");
    let face = Rect::new(177, 66, 96, 108);
    let photo = head
        .execute(EstimateHeadPose::new(&astronaut, &face))
        .await
        .unwrap();
    let anime = std::fs::read(dir.join("anime-portrait.jpg")).unwrap();
    let anime_face = Rect::new(150, 300, 510, 600);
    let drawn = head
        .execute(EstimateHeadPose::new(&anime, &anime_face))
        .await
        .unwrap();
    assert!(photo.yaw_degrees.abs() < 35.0, "{photo:?}");
    assert!(photo.pitch_degrees.abs() < 35.0, "{photo:?}");
    assert!(photo.roll_degrees.abs() < 15.0, "{photo:?}");
    assert!((5.0..45.0).contains(&drawn.yaw_degrees), "{drawn:?}");
    assert!(drawn.roll_degrees.abs() < 25.0, "{drawn:?}");
    let anime = image::load_from_memory(&anime).unwrap().to_rgba8();
    let mirrored = as_png(&imageops::flip_horizontal(&anime));
    let mirrored_face = Rect::new(
        anime.width() - anime_face.x - anime_face.width,
        anime_face.y,
        anime_face.width,
        anime_face.height,
    );
    let mirrored = head
        .execute(EstimateHeadPose::new(&mirrored, &mirrored_face))
        .await
        .unwrap();
    assert!(
        mirrored.yaw_degrees < 0.0,
        "{drawn:?}, mirrored {mirrored:?}"
    );

    let invalid_crop = Rect::new(u32::MAX, 3, 5, 6);
    let error = head
        .execute(EstimateHeadPose::new(&astronaut, &invalid_crop))
        .await
        .unwrap_err();
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
    assert_eq!(error.local_media().unwrap().input_index, Some(0));
    let error = head
        .execute(EstimateHeadPose::new(b"broken", &face))
        .await
        .unwrap_err();
    assert_eq!(error.local_media().unwrap().issue, LocalIssue::InvalidMedia);
}

/// The pinned body model locates named joints on a photo and a full-length anime illustration.
#[tokio::test]
#[ignore = "requires separately downloaded pose model and fixture files"]
async fn real_body_pose_on_photo_and_anime() {
    let dir = fixtures();
    let body = BodyPoseDetector::load(dir.join("yolox-pose.onnx"))
        .await
        .unwrap();
    let skier = dir.join("skier.jpg");
    let photo = body.execute(DetectBodyPoses::new(&skier)).await.unwrap();
    let anime = std::fs::read(dir.join("wikipe-tan.png")).unwrap();
    let drawn = body.execute(DetectBodyPoses::new(&anime)).await.unwrap();
    assert_eq!(photo.len(), 1, "{photo:?}");
    let nose = photo[0].joint(BodyJoint::Nose);
    let ankle = photo[0].joint(BodyJoint::LeftAnkle);
    assert!(
        (340.0..400.0).contains(&nose.x) && (50.0..110.0).contains(&nose.y),
        "{nose:?}"
    );
    assert!(
        (295.0..390.0).contains(&ankle.y) && ankle.score > 0.3,
        "{ankle:?}"
    );
    assert_eq!(drawn.len(), 1, "{drawn:?}");
    let nose = drawn[0].joint(BodyJoint::Nose);
    let ankle = drawn[0].joint(BodyJoint::LeftAnkle);
    assert!(
        (340.0..510.0).contains(&nose.x) && (390.0..570.0).contains(&nose.y) && nose.score > 0.5,
        "{nose:?}"
    );
    assert!(
        (580.0..770.0).contains(&ankle.x)
            && (1750.0..1950.0).contains(&ankle.y)
            && ankle.score > 0.5,
        "{ankle:?}"
    );
}

/// Multiple people, a blank image, and invalid inputs produce distinct results.
#[tokio::test]
#[ignore = "requires separately downloaded pose model and fixture files"]
async fn real_body_pose_detects_multiple_people_and_empty_scenes() {
    let dir = fixtures();
    let body = BodyPoseOptions::default()
        .with_model_file(dir.join("yolox-pose.onnx"))
        .create(rath::local_models::YOLOX_POSE)
        .await
        .unwrap();
    let skier = image::open(dir.join("skier.jpg")).unwrap().to_rgba8();
    let crop = imageops::crop_imm(&skier, 240, 0, 325, 425).to_image();
    let mut group = RgbaImage::new(650, 425);
    imageops::replace(&mut group, &crop, 0, 0);
    imageops::replace(&mut group, &imageops::flip_horizontal(&crop), 325, 0);
    let poses = body
        .execute(DetectBodyPoses::new(&as_png(&group)))
        .await
        .unwrap();
    assert_eq!(poses.len(), 2, "{poses:?}");
    assert!(poses[0].score >= poses[1].score);
    assert_ne!(
        poses[0].joint(BodyJoint::Nose).x < 325.0,
        poses[1].joint(BodyJoint::Nose).x < 325.0
    );
    let blank = RgbaImage::from_pixel(160, 90, Rgba([114, 114, 114, 255]));
    assert!(
        body.execute(DetectBodyPoses::new(&as_png(&blank)))
            .await
            .unwrap()
            .is_empty()
    );

    let error = body
        .execute(DetectBodyPoses::new(b"broken"))
        .await
        .unwrap_err();
    assert_eq!(error.local_media().unwrap().issue, LocalIssue::InvalidMedia);
    let error = body
        .execute(DetectBodyPoses::new(b"broken").with_min_score(f32::NAN))
        .await
        .unwrap_err();
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::InvalidRequest
    );
}

impl ProviderFactory<HeadPoseOptions> for MockPose {
    type Client = HeadPoseEstimator;
    async fn create(
        &self,
        url: &ModelUrl,
        options: HeadPoseOptions,
    ) -> Result<HeadPoseEstimator, RathError> {
        assert_eq!(url.model(), "studio/head");
        assert!(options.model_file().is_none());
        Ok(HeadPoseEstimator::from_backend(Self))
    }
}

impl ProviderFactory<BodyPoseOptions> for MockPose {
    type Client = BodyPoseDetector;
    async fn create(
        &self,
        url: &ModelUrl,
        options: BodyPoseOptions,
    ) -> Result<BodyPoseDetector, RathError> {
        assert_eq!(url.model(), "studio/body");
        assert_eq!(
            options.model_file(),
            Some(std::path::Path::new("body-file"))
        );
        Ok(BodyPoseDetector::from_backend(Self))
    }
}

/// External pose clients run independently from one shared factory after the registry is gone.
#[tokio::test]
async fn shared_pose_factory_preserves_borrowed_requests() {
    let factory = std::sync::Arc::new(MockPose);
    let provider = Provider::External("fixture".into());
    let registry = ProviderRegistry::new()
        .with_head_pose_factory(provider.clone(), factory.clone())
        .unwrap()
        .with_body_pose_factory(provider.clone(), factory)
        .unwrap();
    let head = registry
        .head_pose("fixture:///studio/head", Default::default())
        .await
        .unwrap();
    let body = registry
        .body_pose(
            "fixture:///studio/body",
            BodyPoseOptions::default().with_model_file("body-file"),
        )
        .await
        .unwrap();
    assert!(registry.with_head_pose_factory(provider, MockPose).is_err());
    let bounds = Rect::new(12, 20, 60, 72);
    let bytes = b"face".to_vec();
    let head = ExecuteLocal::execute(&head, EstimateHeadPose::new(&bytes, &bounds))
        .await
        .unwrap();
    assert_eq!(head.roll_degrees, -7.);
    let people = body
        .execute(DetectBodyPoses::new(b"body").with_min_score(0.75))
        .await
        .unwrap();
    assert_eq!(people[0].joint(BodyJoint::LeftWrist).score, 0.94);
    assert_eq!(bytes, b"face");
}

/// Pose exports are capability-specific and require explicit files on the built-in ONNX path.
#[tokio::test]
async fn pose_validation_precedes_loading() {
    for (url, kind) in [
        (rath::local_models::SIXDREPNET, ErrorKind::Validation),
        (
            rath::local_models::YOLOX_POSE,
            ErrorKind::UnsupportedCapability,
        ),
    ] {
        let error = HeadPoseOptions::default().create(url).await.err().unwrap();
        assert_eq!(error.kind(), kind);
    }
    let error = BodyPoseOptions::default()
        .with_model_file("")
        .create(rath::local_models::YOLOX_POSE)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Validation);
    let error = BodyPoseOptions::default()
        .with_model_file("missing.onnx")
        .create(rath::local_models::SIXDREPNET)
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
}

/// File and buffer executions through a registry-bound estimator retain the same orientation.
#[tokio::test]
#[ignore = "requires separately downloaded pose model and fixture files"]
async fn real_pose_registry_preserves_file_and_buffer_inputs() {
    let dir = fixtures();
    let registry = rath::registry::ProviderRegistry::with_builtins();
    let head = registry
        .head_pose(
            rath::local_models::SIXDREPNET,
            HeadPoseOptions::default().with_model_file(dir.join("sixdrepnet.onnx")),
        )
        .await
        .unwrap();
    let body = registry
        .body_pose(
            rath::local_models::YOLOX_POSE,
            BodyPoseOptions::default().with_model_file(dir.join("yolox-pose.onnx")),
        )
        .await
        .unwrap();
    drop(registry);
    let portrait = dir.join("anime-portrait.jpg");
    let encoded = tokio::fs::read(&portrait).await.unwrap();
    let bounds = Rect::new(150, 300, 510, 600);
    let pose = head
        .execute(EstimateHeadPose::new(&portrait, &bounds))
        .await
        .unwrap();
    assert_eq!(
        pose,
        head.execute(EstimateHeadPose::new(&encoded, &bounds))
            .await
            .unwrap()
    );
    for (actual, expected) in [
        (pose.yaw_degrees, 18.677),
        (pose.pitch_degrees, -46.816),
        (pose.roll_degrees, -8.035),
    ] {
        assert!((actual - expected).abs() < 0.1, "{pose:?}");
    }
    let skier = dir.join("skier.jpg");
    let bytes = tokio::fs::read(&skier).await.unwrap();
    let people = body.execute(DetectBodyPoses::new(&bytes)).await.unwrap();
    assert_eq!(
        people,
        body.execute(DetectBodyPoses::new(&skier)).await.unwrap()
    );
    assert_eq!(people.len(), 1);
    assert!(
        body.execute(DetectBodyPoses::new(&bytes).with_min_score(1.))
            .await
            .unwrap()
            .is_empty()
    );
}

/// A head model cannot be loaded as a body detector or vice versa.
#[tokio::test]
#[ignore = "requires separately downloaded pose models"]
async fn pose_constructors_reject_swapped_weights() {
    let dir = fixtures();
    for error in [
        HeadPoseEstimator::load(dir.join("yolox-pose.onnx"))
            .await
            .err()
            .unwrap(),
        BodyPoseDetector::load(dir.join("sixdrepnet.onnx"))
            .await
            .err()
            .unwrap(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.local_media().is_some());
    }
}
