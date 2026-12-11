mod audio;
#[cfg(feature = "local-pose")]
mod body_pose;
mod client;
mod diagnostic;
#[cfg(feature = "local-face-detection")]
mod face;
#[cfg(feature = "local-pose")]
mod head_pose;
mod image;
mod image_processor;
mod lossless_jpeg;
mod overlay;
mod overlay_text;
mod overlay_transform;
#[cfg(feature = "local-pose")]
mod pose_model;
mod probe;
mod sequence;
mod still;
mod still_clip;
mod still_codec;
mod thumbnail;
mod tools;
mod video;
mod video_edits;
mod video_overlays;

pub use audio::{AudibleSpan, DetectAudibleSpan, MixAudio, MixTrack};
#[cfg(feature = "local-pose")]
pub use body_pose::{BodyJoint, BodyKeypoint, BodyPose, BodyPoseDetector, DetectBodyPoses};
/// Original name for the audio and video processor.
pub use client::MediaProcessor as MediaClient;
/// Original name for the media processor's startup builder.
pub use client::MediaProcessorOptions as LocalMediaOptions;
pub use client::{ExecuteLocal, LocalRequest, MediaProcessor, MediaProcessorOptions, ToolSource};
pub use diagnostic::{LocalIssue, LocalMediaDiagnostic, LocalStage, Tool};
#[cfg(feature = "local-face-detection")]
pub use face::{DetectFaces, DetectedFace, FaceDetector};
#[cfg(feature = "local-pose")]
pub use head_pose::{EstimateHeadPose, HeadPose, HeadPoseEstimator};
pub use image::{CropRect, ExtractLastFrame, Fit, Framing, Rect, RenderImage};
pub use image_processor::{ImageEncoding, ImageInput, ImageOutput, ImageProcessor};
pub use overlay::{Anchor, Font, Overlay, Size};
pub use probe::{
    AudioDuration, CountAudioSamples, DurationBasis, MeasurePictureTiming, MediaInfo, MediaProfile,
    PictureTiming, ProbeMedia, StreamInfo, StreamKind, ValidateMedia,
};
pub use sequence::{AudioPlacement, GainRamp, RenderSequence};
pub use still_clip::RenderStillClip;
pub use thumbnail::{ImageThumbnail, VideoThumbnail};
pub use video::{
    AssembleVideo, AudioMux, AudioOverrun, CopyVideoStream, TrimVideo, TrimVideoFrames,
};
pub use video_edits::{Effect, Transition};
