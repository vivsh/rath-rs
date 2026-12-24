#[cfg(feature = "local-pose")]
mod body_pose;
#[cfg(feature = "local-face-detection")]
mod face;
mod factory;
#[cfg(feature = "local-pose")]
mod head_pose;
#[cfg(any(feature = "local-pose", feature = "local-object-detection"))]
mod model;
#[cfg(feature = "local-object-detection")]
mod object_detection;

use factory::Onnx;
