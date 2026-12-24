use crate::{
    ErrorKind, ModelUrl, Provider, RathError,
    registry::{BuiltinProviderFactory, ProviderFactory},
};
use std::path::PathBuf;

/// CPU model construction uses only the explicitly supplied file.
pub(crate) struct Onnx;

pub(super) fn required_file(path: Option<PathBuf>, capability: &str) -> Result<PathBuf, RathError> {
    path.filter(|p| !p.as_os_str().is_empty()).ok_or_else(|| {
        RathError::new(
            ErrorKind::Validation,
            format!("ONNX {capability} requires a local model file"),
        )
    })
}

/// Keep direct decorators on the same provider boundary as registry construction.
macro_rules! builtin_vision {
    ($options:ident, $client:ident, $name:literal) => {
        impl ProviderFactory<crate::vision::$options> for BuiltinProviderFactory {
            type Client = crate::vision::$client;
            const ACCEPTS_TRANSLATORS: bool = true;
            async fn create(
                &self,
                url: &ModelUrl,
                options: crate::vision::$options,
            ) -> Result<Self::Client, RathError> {
                if url.provider() != &Provider::Onnx {
                    return Err(RathError::unsupported(url.provider().clone(), $name));
                }
                Onnx.create(url, options).await
            }
        }
    };
}

#[cfg(feature = "local-face-detection")]
builtin_vision!(FaceDetectionOptions, FaceDetector, "face detection");
#[cfg(feature = "local-pose")]
builtin_vision!(HeadPoseOptions, HeadPoseEstimator, "head pose estimation");
#[cfg(feature = "local-pose")]
builtin_vision!(BodyPoseOptions, BodyPoseDetector, "body pose detection");
#[cfg(feature = "local-object-detection")]
builtin_vision!(ObjectDetectionOptions, ObjectDetector, "object detection");
