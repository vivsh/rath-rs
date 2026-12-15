#[cfg(feature = "local-pose")]
mod body_pose;
mod client;
#[cfg(feature = "local-face-detection")]
mod face;
#[cfg(feature = "local-pose")]
mod head_pose;

#[cfg(feature = "local-pose")]
pub(crate) use body_pose::JOINTS;
#[cfg(feature = "local-pose")]
pub use body_pose::{
    BodyJoint, BodyKeypoint, BodyPose, BodyPoseDetector, BodyPoseOptions, DetectBodyPoses,
};
#[cfg(feature = "local-face-detection")]
pub use face::{DetectFaces, DetectedFace, FaceDetectionOptions, FaceDetector};
#[cfg(feature = "local-pose")]
pub use head_pose::{EstimateHeadPose, HeadPose, HeadPoseEstimator, HeadPoseOptions};
