#[cfg(feature = "local-pose")]
mod body_pose;
#[cfg(feature = "local-face-detection")]
mod face;
mod factory;
#[cfg(feature = "local-pose")]
mod head_pose;
#[cfg(feature = "local-pose")]
mod pose_model;

use factory::Onnx;
