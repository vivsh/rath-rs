mod audio;
pub(crate) mod client;
pub(crate) mod diagnostic;
pub(crate) mod image;
mod image_processor;
mod lossless_jpeg;
mod overlay;
mod overlay_text;
mod overlay_transform;
mod probe;
mod sequence;
pub(crate) mod still;
mod still_clip;
pub(crate) mod still_codec;
mod thumbnail;
mod tools;
#[cfg(feature = "testing")]
pub(crate) use tools::render as publish_fixture;
mod video;
mod video_edits;
mod video_overlays;

pub use audio::{AudibleSpan, DetectAudibleSpan, MixAudio, MixTrack};
pub use client::{ExecuteLocal, LocalRequest, MediaProcessor, MediaProcessorOptions, ToolSource};
pub use diagnostic::{LocalIssue, LocalMediaDiagnostic, LocalStage, Tool};
pub use image::{ExtractLastFrame, Fit, Framing, Rect, RenderImage};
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
