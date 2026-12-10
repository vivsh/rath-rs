mod audio;
mod client;
mod diagnostic;
mod image;
mod image_processor;
#[cfg(feature = "local-media-install")]
mod install;
mod probe;
mod sequence;
mod still;
mod still_codec;
mod thumbnail;
mod tools;
mod video;

pub use audio::{AudibleSpan, DetectAudibleSpan, MixAudio, MixTrack};
/// Original name for the audio and video processor.
pub use client::MediaProcessor as MediaClient;
/// Original name for the media processor's startup builder.
pub use client::MediaProcessorOptions as LocalMediaOptions;
pub use client::{ExecuteLocal, LocalRequest, MediaProcessor, MediaProcessorOptions, ToolSource};
pub use diagnostic::{LocalIssue, LocalMediaDiagnostic, LocalStage, Tool};
pub use image::{Corner, CropRect, ExtractLastFrame, Fit, Framing, RenderImage, Watermark};
pub use image_processor::{ImageEncoding, ImageInput, ImageOutput, ImageProcessor};
pub use probe::{
    AudioDuration, CountAudioSamples, DurationBasis, MeasurePictureTiming, MediaInfo, MediaProfile,
    PictureTiming, ProbeMedia, StreamInfo, StreamKind, ValidateMedia,
};
pub use sequence::{AudioPlacement, GainRamp, RenderSequence};
pub use thumbnail::{ImageThumbnail, VideoThumbnail};
pub use video::{
    AssembleVideo, AudioMux, AudioOverrun, CopyVideoStream, TrimVideo, TrimVideoFrames,
};
