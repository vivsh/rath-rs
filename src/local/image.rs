use super::{
    client::{ExecuteLocal, LocalRequest, MediaProcessor, private},
    diagnostic::*,
    image_processor::{ImageEncoding, ImageInput, ImageOutput},
    overlay::Overlay,
    tools::{self, Runner},
};
use crate::{RathError, images::Canvas};
use std::path::Path;

/// Extracts the final displayed frame of the primary video stream into a new RGB PNG.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ExtractLastFrame<'a> {
    /// Seekable local clip.
    pub input: &'a Path,
    /// New destination. Existing files are preserved.
    pub output: &'a Path,
}
impl<'a> ExtractLastFrame<'a> {
    /// Constructs a request borrowing both paths through completion.
    pub fn new(input: &'a Path, output: &'a Path) -> Self {
        Self { input, output }
    }
}
impl private::Sealed for ExtractLastFrame<'_> {}
impl LocalRequest for ExtractLastFrame<'_> {
    type Output = ();
}
impl ExecuteLocal<ExtractLastFrame<'_>> for MediaProcessor {
    async fn execute(&self, req: ExtractLastFrame<'_>) -> Result<(), RathError> {
        extract(self, req).await
    }
}

/// Decode through EOF and check that the produced PNG can be decoded before publication.
async fn extract(r: &impl Runner, req: ExtractLastFrame<'_>) -> Result<(), RathError> {
    const OP: &str = "extract_last_frame";
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        cmd.args(["-err_detect", "explode"]);
        tools::input(&mut cmd, tools::VIDEO, req.input, OP)?;
        // A single framecrc record reports the geometry negotiated by FFmpeg's display transform.
        // The independent PNG output keeps consuming frames through EOF.
        cmd.args([
            "-map",
            "0:V:0",
            "-frames:v",
            "1",
            "-c:v",
            "wrapped_avframe",
            "-f",
            "framecrc",
            "pipe:1",
        ]);
        cmd.args([
            "-map",
            "0:V:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "png",
            "-f",
            "image2",
            "-update",
            "1",
        ])
        .arg(path);
        let record = r
            .run(OP, LocalStage::Render, Tool::Ffmpeg, cmd, 4096)
            .await?;
        let expected = displayed_dimensions(&record).ok_or_else(|| {
            LocalMediaDiagnostic::new(LocalStage::Verification, LocalIssue::MalformedProbe)
                .error(OP, "FFmpeg did not report the displayed frame dimensions")
        })?;
        super::still_codec::verify_file(OP, path, ::image::ImageFormat::Png, expected).await
    })
    .await
}

/// Read the sole video stream's displayed width and height from a framecrc header.
fn displayed_dimensions(report: &[u8]) -> Option<(u32, u32)> {
    let value = std::str::from_utf8(report)
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("#dimensions 0:"))?;
    let (w, h) = value.trim().split_once('x')?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// Source fitting rule applied before overlays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Framing {
    /// Center entire picture with padding.
    #[default]
    Contain,
    /// Fill canvas and center-crop.
    Cover,
}
/// Rectangle in encoded source pixels, with a top-left origin.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Rect {
    /// x in source pixels.
    pub x: u32,
    /// y in source pixels.
    pub y: u32,
    /// width in source pixels.
    pub width: u32,
    /// height in source pixels.
    pub height: u32,
}
impl Rect {
    /// Constructs a rectangle from its origin and dimensions.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}
/// Original name for a source rectangle.
pub type CropRect = Rect;

/// Intersection over union of two nonempty boxes in edge coordinates.
#[cfg(any(feature = "local-face-detection", feature = "local-pose"))]
pub(super) fn iou([l, t, r, b]: [f32; 4], [ll, tt, rr, bb]: [f32; 4]) -> f32 {
    let overlap = (r.min(rr) - l.max(ll)).max(0.) * (b.min(bb) - t.max(tt)).max(0.);
    overlap / ((r - l) * (b - t) + (rr - ll) * (bb - tt) - overlap)
}

/// Requested canvas and framing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Fit {
    /// Exact output size.
    pub canvas: Canvas,
    /// How to fit the source.
    pub framing: Framing,
}
impl Fit {
    /// Constructs the required inputs for Fit.
    pub fn new(canvas: Canvas, framing: Framing) -> Self {
        Self { canvas, framing }
    }
}
/// Renders one transformed still; defaults to RGBA PNG.
#[derive(Debug)]
#[non_exhaustive]
pub struct RenderImage<'a> {
    /// Source still.
    pub input: ImageInput<'a>,
    /// Destination for the verified encoded still.
    pub output: ImageOutput<'a>,
    /// Output codec and encoding controls.
    pub encoding: ImageEncoding,
    /// Crop in source coordinates.
    pub crop: Option<Rect>,
    /// Output canvas and framing.
    pub fit: Option<Fit>,
    /// Layers composited in insertion order after crop and fit.
    pub(super) overlays: Vec<Overlay<'a>>,
}
impl<'a> RenderImage<'a> {
    /// Constructs the required inputs for RenderImage.
    pub fn new(input: impl Into<ImageInput<'a>>, output: impl Into<ImageOutput<'a>>) -> Self {
        Self {
            input: input.into(),
            output: output.into(),
            encoding: ImageEncoding::Png,
            crop: None,
            fit: None,
            overlays: Vec::new(),
        }
    }
    /// Selects an output encoding independent of the destination filename.
    pub fn with_encoding(mut self, encoding: ImageEncoding) -> Self {
        self.encoding = encoding;
        self
    }
    /// Crop in source coordinates.
    pub fn with_crop(mut self, value: Rect) -> Self {
        self.crop = Some(value);
        self
    }
    /// Adds an image or text layer on top of the layers already added.
    pub fn with_overlay(mut self, overlay: Overlay<'a>) -> Self {
        self.overlays.push(overlay);
        self
    }
}
impl private::Sealed for RenderImage<'_> {}
impl LocalRequest for RenderImage<'_> {
    type Output = ();
}
impl ExecuteLocal<RenderImage<'_>> for MediaProcessor {
    async fn execute(&self, req: RenderImage<'_>) -> Result<(), RathError> {
        super::still::render(Some(self), req).await
    }
}

impl RenderImage<'_> {
    /// Fits the cropped source onto an exact output canvas.
    pub fn with_fit(mut self, canvas: Canvas, framing: Framing) -> Self {
        self.fit = Some(Fit::new(canvas, framing));
        self
    }
}
pub(super) fn invalid(op: &'static str, msg: &str) -> RathError {
    LocalMediaDiagnostic::new(LocalStage::Validation, LocalIssue::InvalidRequest).error(op, msg)
}
pub(super) fn dimensions(canvas: Canvas, op: &'static str) -> Result<(u32, u32), RathError> {
    match canvas {
        Canvas::Exact { width, height } => Ok((width, height)),
        _ => Err(invalid(
            op,
            "local rendering requires an exact pixel canvas",
        )),
    }
}
/// Check canvas bounds, including even video dimensions required by the pixel format.
pub(super) fn size(canvas: Canvas, video: bool, op: &'static str) -> Result<(u32, u32), RathError> {
    let (w, h) = dimensions(canvas, op)?;
    if [w, h]
        .into_iter()
        .any(|v| v == 0 || v > 4096 || (video && v % 2 != 0))
    {
        return Err(invalid(
            op,
            "canvas must be 1–4096 pixels per axis; video dimensions must be even",
        ));
    }
    Ok((w, h))
}
/// Fits into the given bounds in square display pixels, rounding to the nearest multiple.
/// The explicit dimensions also work on FFmpeg builds predating scale's reset_sar option.
/// FFmpeg truncates its SAR-adjusted input width when passing it to integer av_rescale.
pub(super) fn contain_scale(width: &str, height: &str, multiple: u32) -> String {
    let scaled_w = format!("round(({height})*trunc(iw*sar)/(ih*{multiple}))*{multiple}");
    let scaled_h = format!("round(({width})*ih/trunc(iw*sar*{multiple}))*{multiple}");
    format!("scale=w='min({width},{scaled_w})':h='min({height},{scaled_h})',setsar=1")
}
#[cfg(test)]
#[path = "tests/image.rs"]
mod tests;
