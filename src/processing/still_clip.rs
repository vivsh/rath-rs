//! Renders a still as a silent clip with an optional frame-based camera move.
use super::{
    Framing, ImageInput, LocalStage, MediaProcessor, Overlay, Rect, Tool,
    client::{ExecuteLocal, LocalRequest, private},
    image::{invalid, size},
    probe::{self, MediaProfile},
    still, still_codec, tools, video,
    video_overlays::{self, VideoOverlays},
};
use crate::{RathError, images::Canvas};
use std::{ops::Range, path::Path};

const OP: &str = "render_still_clip";

/// Renders a silent MP4 from one still, with an exact number of frames at constant cadence.
#[derive(Debug, Clone)]
pub struct RenderStillClip<'a> {
    input: ImageInput<'a>,
    output: &'a Path,
    frames: u32,
    fps: u32,
    canvas: Option<Canvas>,
    crops: Option<(Rect, Rect)>,
    overlays: VideoOverlays<'a>,
}

impl<'a> RenderStillClip<'a> {
    #[cfg(feature = "testing")]
    pub(crate) fn output(&self) -> &'a Path {
        self.output
    }
    /// Borrows an encoded still and a new destination. Defaults to 24 fps and a stationary view.
    pub fn new(input: impl Into<ImageInput<'a>>, output: &'a Path, frames: u32) -> Self {
        Self {
            input: input.into(),
            output,
            frames,
            fps: 24,
            canvas: None,
            crops: None,
            overlays: Vec::new(),
        }
    }

    /// Sets an exact even-sized output raster. Defaults to the opening crop or the source raster.
    pub fn with_canvas(mut self, canvas: Canvas) -> Self {
        self.canvas = Some(canvas);
        self
    }

    /// Sets the positive integer playback cadence.
    pub fn with_fps(mut self, fps: u32) -> Self {
        self.fps = fps;
        self
    }

    /// Moves linearly from the first crop to the last crop in source pixels, endpoints included.
    /// Both crops must fit the source and match the aspect of the output canvas.
    pub fn with_pan_zoom(mut self, start: Rect, end: Rect) -> Self {
        self.crops = Some((start, end));
        self
    }

    /// Adds a layer above the moving picture for the full output.
    pub fn with_overlay(mut self, overlay: Overlay<'a>) -> Self {
        self.overlays.push((None, overlay));
        self
    }

    /// Adds a layer on a nonempty, half-open range of zero-based output frames.
    pub fn with_overlay_during(mut self, frames: Range<u32>, overlay: Overlay<'a>) -> Self {
        self.overlays.push((Some(frames), overlay));
        self
    }
}

impl private::Sealed for RenderStillClip<'_> {}
impl LocalRequest for RenderStillClip<'_> {
    type Output = ();
}
impl ExecuteLocal<RenderStillClip<'_>> for MediaProcessor {
    async fn execute(&self, req: RenderStillClip<'_>) -> Result<(), RathError> {
        render(self, req).await
    }
}

/// Builds the camera filter from in-bounds rectangles and the exact requested output geometry.
fn camera(
    crops: Option<&(Rect, Rect)>,
    source: (u32, u32),
    canvas: Canvas,
    frames: u32,
) -> Result<String, RathError> {
    let Some((start, end)) = crops else {
        return video::fit(canvas, Framing::Cover, OP);
    };
    let (w, h) = size(canvas, true, OP)?;
    for crop in [start, end] {
        still::checked_crop(OP, crop, source)?;
        if u64::from(crop.width) * u64::from(h) != u64::from(crop.height) * u64::from(w) {
            return Err(invalid(
                OP,
                "pan/zoom crops must match the output canvas aspect",
            ));
        }
    }
    if start == end {
        return Ok(format!(
            "crop={}:{}:{}:{}:exact=1,scale={w}:{h}:flags=bicubic,setsar=1",
            start.width, start.height, start.x, start.y
        ));
    }
    if frames == 1 {
        return Err(invalid(
            OP,
            "distinct pan/zoom endpoints require at least two frames",
        ));
    }
    // The perspective filter counts its first output frame as 1.
    let last = frames - 1;
    let lerp = |a: u32, b: u32| format!("{a}+({b}-{a})*(on-1)/{last}");
    let left = lerp(start.x, end.x);
    let top = lerp(start.y, end.y);
    let right = lerp(start.x + start.width, end.x + end.width);
    let bottom = lerp(start.y + start.height, end.y + end.height);
    // Map the interpolated source corners to a full raster, then scale to the output canvas.
    Ok(format!(
        "perspective=sense=source:eval=frame:interpolation=cubic:x0='{left}':y0='{top}':x1='{right}':y1='{top}':x2='{left}':y2='{bottom}':x3='{right}':y3='{bottom}',scale={w}:{h}:flags=bicubic,setsar=1"
    ))
}

/// Prepares the still once, renders the moving picture before overlays, and verifies before publishing.
async fn render(r: &MediaProcessor, req: RenderStillClip<'_>) -> Result<(), RathError> {
    if req.frames == 0 || req.fps == 0 || req.frames > i32::MAX as u32 || req.fps > i32::MAX as u32
    {
        return Err(invalid(
            OP,
            "frame count and frame rate must be positive and fit within signed 32-bit limits",
        ));
    }
    let pixels = still::decode_source(Some(r), req.input, OP).await?;
    let (w, h) = pixels.dimensions();
    let canvas = req.canvas.unwrap_or_else(|| {
        req.crops
            .as_ref()
            .map_or(Canvas::exact(w, h), |(start, _)| {
                Canvas::exact(start.width, start.height)
            })
    });
    let dimensions = size(canvas, true, OP)?;
    let camera = camera(req.crops.as_ref(), (w, h), canvas, req.frames)?;
    tools::render(OP, req.output, async |output| {
        let source = output.with_file_name("still.png");
        let file = source.clone();
        still_codec::blocking(OP, LocalStage::Render, Some(0), move || {
            // MP4 picture is opaque. Composite the still against black before sampling.
            let opaque = image::RgbImage::from_fn(w, h, |x, y| {
                let p = pixels[(x, y)];
                let channel = |value: u8| ((u32::from(value) * u32::from(p[3]) + 127) / 255) as u8;
                image::Rgb([channel(p[0]), channel(p[1]), channel(p[2])])
            });
            opaque.save_with_format(file, image::ImageFormat::Png)
        })
        .await?;
        let mut cmd = tools::command(Tool::Ffmpeg);
        cmd.arg("-framerate").arg(req.fps.to_string());
        tools::input(&mut cmd, "png_pipe", &source, OP)?;
        let mut graph = format!(
            "[0:v:0]format=yuv444p,tpad=stop={}:stop_mode=clone,{camera}[picture]",
            req.frames - 1
        );
        let picture = video_overlays::append(
            r,
            OP,
            (&mut cmd, &mut graph),
            output,
            dimensions,
            1,
            req.overlays,
        )
        .await?;
        cmd.arg("-filter_complex")
            .arg(graph)
            .arg("-map")
            .arg(format!("[{picture}]"))
            .args([
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-fps_mode",
                "passthrough",
            ]);
        video::finish(r, OP, cmd, output, MediaProfile::Video).await?;
        probe::verify_size(r, OP, output, canvas).await?;
        video::check_count(r, OP, output, u64::from(req.frames)).await
    })
    .await
}
