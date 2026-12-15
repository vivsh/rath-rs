use super::{
    client::{ExecuteLocal, LocalRequest, MediaProcessor, private},
    diagnostic::*,
    tools::{self, Runner},
};
use super::{
    image::{Fit, Framing, contain_scale, dimensions, invalid, size},
    overlay::Overlay,
    probe::{self, AUDIO, AudioDuration, MeasurePictureTiming, MediaProfile},
    video_edits::{Effect, Timeline, Transition},
    video_overlays::{self, VideoOverlays},
};
use crate::{RathError, images::Canvas};
use std::process::Command;
use std::{path::Path, time::Duration};
/// Policy when replacement audio exceeds the decoded picture duration.
#[derive(Clone, Copy, Debug)]
pub enum AudioOverrun {
    /// Reject an overrun larger than one microsecond.
    Reject,
}
/// Audio attached to a copied video stream.
#[derive(Clone, Copy, Debug)]
pub enum AudioMux<'a> {
    /// Drop all audio streams.
    Remove,
    /// Pad short replacement audio to picture length.
    Replace {
        input: &'a Path,
        overrun: AudioOverrun,
    },
}
/// Retains a time-capped prefix at original cadence.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrimVideo<'a> {
    /// Source clip.
    pub input: &'a Path,
    /// New MP4 destination.
    pub output: &'a Path,
    /// Positive duration cap in seconds.
    pub max_seconds: u16,
    /// Optional output framing.
    pub fit: Option<Fit>,
}
impl<'a> TrimVideo<'a> {
    /// Constructs the required inputs for TrimVideo.
    pub fn new(input: &'a Path, output: &'a Path, max_seconds: u16) -> Self {
        Self {
            input,
            output,
            max_seconds,
            fit: None,
        }
    }
    /// Optional output framing.
    pub fn with_fit(mut self, value: Fit) -> Self {
        self.fit = Some(value);
        self
    }
}
impl private::Sealed for TrimVideo<'_> {}
impl LocalRequest for TrimVideo<'_> {
    type Output = ();
}
impl ExecuteLocal<TrimVideo<'_>> for MediaProcessor {
    async fn execute(&self, req: TrimVideo<'_>) -> Result<(), RathError> {
        trim(self, req).await
    }
}
/// Produces exactly the requested count of silent frames.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrimVideoFrames<'a> {
    /// Source clip.
    pub input: &'a Path,
    /// New MP4 destination.
    pub output: &'a Path,
    /// Exact number of frames.
    pub frames: u32,
    /// Playback frames per second.
    pub fps: u32,
    /// Optional exact output canvas. Center-pad the native raster without rescaling.
    pub padding: Option<Canvas>,
    /// Accepted encoded source rasters, when restricted by the caller.
    pub allowed_input_sizes: Option<&'a [Canvas]>,
}
impl<'a> TrimVideoFrames<'a> {
    /// Constructs the required inputs for TrimVideoFrames.
    pub fn new(input: &'a Path, output: &'a Path, frames: u32, fps: u32) -> Self {
        Self {
            input,
            output,
            frames,
            fps,
            padding: None,
            allowed_input_sizes: None,
        }
    }
    /// Centers the native picture on a black canvas. A smaller canvas fails validation.
    pub fn with_padding(mut self, canvas: Canvas) -> Self {
        self.padding = Some(canvas);
        self
    }
    /// Requires the primary picture to match one of the listed exact input sizes.
    pub fn with_allowed_input_sizes(mut self, sizes: &'a [Canvas]) -> Self {
        self.allowed_input_sizes = Some(sizes);
        self
    }
}
impl private::Sealed for TrimVideoFrames<'_> {}
impl LocalRequest for TrimVideoFrames<'_> {
    type Output = ();
}
impl ExecuteLocal<TrimVideoFrames<'_>> for MediaProcessor {
    async fn execute(&self, req: TrimVideoFrames<'_>) -> Result<(), RathError> {
        trim_frames(self, req).await
    }
}
/// Remuxes primary encoded picture without re-encoding.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CopyVideoStream<'a> {
    /// Source clip.
    pub input: &'a Path,
    /// New MP4 destination.
    pub output: &'a Path,
    /// Audio removal or replacement policy.
    pub audio: AudioMux<'a>,
}
impl<'a> CopyVideoStream<'a> {
    /// Constructs the required inputs for CopyVideoStream.
    pub fn new(input: &'a Path, output: &'a Path, audio: AudioMux<'a>) -> Self {
        Self {
            input,
            output,
            audio,
        }
    }
}
impl private::Sealed for CopyVideoStream<'_> {}
impl LocalRequest for CopyVideoStream<'_> {
    type Output = ();
}
impl ExecuteLocal<CopyVideoStream<'_>> for MediaProcessor {
    async fn execute(&self, req: CopyVideoStream<'_>) -> Result<(), RathError> {
        copy_picture(self, req).await
    }
}
/// Concatenates normalized picture clips and an optional soundtrack.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AssembleVideo<'a> {
    /// Ordered clips, including repeats.
    pub clips: Vec<&'a Path>,
    /// New MP4 destination.
    pub output: &'a Path,
    /// Output dimensions, defaulting to the opening clip.
    pub canvas: Option<Canvas>,
    /// Fit rule for each clip.
    pub framing: Framing,
    /// Playback frame rate.
    pub fps: u32,
    /// External replacement soundtrack.
    pub soundtrack: Option<&'a Path>,
    overlays: VideoOverlays<'a>,
    transitions: Vec<(usize, Transition)>,
    effects: Vec<Effect>,
    /// Optional positive playback cap.
    pub max_seconds: Option<u16>,
}
impl<'a> AssembleVideo<'a> {
    /// Constructs the required inputs for AssembleVideo.
    pub fn new(clips: impl IntoIterator<Item = &'a Path>, output: &'a Path) -> Self {
        Self {
            clips: clips.into_iter().collect(),
            output,
            canvas: None,
            framing: Framing::Contain,
            fps: 24,
            soundtrack: None,
            overlays: Vec::new(),
            transitions: Vec::new(),
            effects: Vec::new(),
            max_seconds: None,
        }
    }
    /// Output dimensions, defaulting to the opening clip.
    pub fn with_canvas(mut self, value: Canvas) -> Self {
        self.canvas = Some(value);
        self
    }
    /// Fit rule for each clip.
    pub fn with_framing(mut self, value: Framing) -> Self {
        self.framing = value;
        self
    }
    /// Playback frame rate.
    pub fn with_fps(mut self, value: u32) -> Self {
        self.fps = value;
        self
    }
    /// External replacement soundtrack.
    pub fn with_soundtrack(mut self, value: &'a Path) -> Self {
        self.soundtrack = Some(value);
        self
    }
    /// Adds a layer visible throughout the assembled output.
    pub fn with_overlay(mut self, overlay: Overlay<'a>) -> Self {
        self.overlays.push((None, overlay));
        self
    }
    /// Adds a layer active on a nonempty, half-open range of zero-based output frames.
    pub fn with_overlay_during(
        mut self,
        frames: std::ops::Range<u32>,
        overlay: Overlay<'a>,
    ) -> Self {
        self.overlays.push((Some(frames), overlay));
        self
    }
    /// Applies a transition between the zero-based clip index and the clip immediately after it.
    /// Each boundary accepts at most one transition.
    pub fn with_transition_after(mut self, index: usize, transition: Transition) -> Self {
        self.transitions.push((index, transition));
        self
    }
    /// Appends an effect on the output picture after overlays, in insertion order.
    pub fn with_effect(mut self, effect: Effect) -> Self {
        self.effects.push(effect);
        self
    }
    /// Optional positive playback cap.
    pub fn with_max_seconds(mut self, value: u16) -> Self {
        self.max_seconds = Some(value);
        self
    }
}
impl private::Sealed for AssembleVideo<'_> {}
impl LocalRequest for AssembleVideo<'_> {
    type Output = ();
}
impl ExecuteLocal<AssembleVideo<'_>> for MediaProcessor {
    async fn execute(&self, req: AssembleVideo<'_>) -> Result<(), RathError> {
        assemble(self, req).await
    }
}

/// Build aspect-preserving geometry for the requested exact output raster.
pub(super) fn fit(canvas: Canvas, framing: Framing, op: &'static str) -> Result<String, RathError> {
    let (w, h) = size(canvas, true, op)?;
    Ok(match framing {
        Framing::Contain => {
            let scale = contain_scale(&w.to_string(), &h.to_string(), 2);
            format!("{scale},pad={w}:{h}:(ow-iw)/2:(oh-ih)/2")
        }
        Framing::Cover => format!(
            "crop=w='max(1,min(iw,ih*{w}/{h}/sar))':h='max(1,min(ih,iw*sar*{h}/{w}))':exact=1,scale={w}:{h},setsar=1"
        ),
    })
}
/// Encode or remux into explicit MP4 format and decode the primary stream before publication.
pub(super) async fn finish(
    r: &impl Runner,
    op: &'static str,
    mut cmd: Command,
    path: &Path,
    profile: MediaProfile,
) -> Result<(), RathError> {
    cmd.args(["-movflags", "+faststart", "-f", "mp4"]).arg(path);
    r.run(op, LocalStage::Render, Tool::Ffmpeg, cmd, 0).await?;
    probe::verify(r, op, path, profile).await
}
/// Trim with an optional canvas while retaining existing audio and video cadence.
async fn trim(r: &impl Runner, req: TrimVideo<'_>) -> Result<(), RathError> {
    const OP: &str = "trim_video";
    if req.max_seconds == 0 {
        return Err(invalid(OP, "duration must be positive"));
    }
    let profile = if probe::metadata(r, req.input, OP).await?.audio().is_some() {
        MediaProfile::Mp4H264Aac
    } else {
        MediaProfile::Video
    };
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        tools::input(&mut cmd, tools::VIDEO, req.input, OP)?;
        cmd.args(["-map", "0:V:0", "-map", "0:a:0?", "-t"])
            .arg(req.max_seconds.to_string());
        if let Some(f) = &req.fit {
            cmd.arg("-vf").arg(fit(f.canvas, f.framing, OP)?);
        }
        cmd.args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-c:a",
            "aac",
        ]);
        finish(r, OP, cmd, path, profile).await
    })
    .await
}
/// Reject a short or unreadable output before exposing the staged file.
pub(super) async fn check_count(
    r: &impl Runner,
    op: &'static str,
    path: &Path,
    expected: u64,
) -> Result<(), RathError> {
    let actual = probe::metadata(r, path, op)
        .await?
        .picture()
        .and_then(|s| s.frame_count)
        .ok_or_else(|| probe::bad(op, "output has no frame count"))?;
    if actual != expected {
        return Err(LocalMediaDiagnostic::new(
            LocalStage::Verification,
            LocalIssue::FrameCountMismatch { expected, actual },
        )
        .error(
            op,
            format!("requested {expected} frames; output contains {actual}"),
        ));
    }
    Ok(())
}
/// Validate source geometry and build the exact-frame filter before rendering.
async fn frame_filter(
    r: &impl Runner,
    req: &TrimVideoFrames<'_>,
    op: &'static str,
) -> Result<String, RathError> {
    let mut filter = format!("fps={}", req.fps);
    if req.padding.is_none() && req.allowed_input_sizes.is_none() {
        return Ok(filter);
    }
    let actual = probe::metadata(r, req.input, op)
        .await?
        .picture()
        .and_then(|p| p.canvas)
        .ok_or_else(|| invalid(op, "source is missing a playable picture with dimensions"))?;
    let (w, h) = dimensions(actual, op)?;
    if let Some(sizes) = req.allowed_input_sizes {
        if sizes.is_empty()
            || sizes.iter().any(
                |size| !matches!(size, Canvas::Exact {width, height} if *width > 0 && *height > 0),
            )
        {
            return Err(invalid(
                op,
                "allowed input sizes must be a nonempty list of exact positive rasters",
            ));
        }
        if !sizes.contains(&actual) {
            return Err(invalid(
                op,
                &format!("source raster {w}×{h} is outside the allowed input sizes {sizes:?}"),
            ));
        }
    }
    if let Some(canvas) = req.padding {
        let (output_w, output_h) = size(canvas, true, op)?;
        if w > output_w || h > output_h {
            return Err(invalid(
                op,
                &format!("source raster {w}×{h} exceeds the padding canvas {output_w}×{output_h}"),
            ));
        }
        filter.push_str(&format!(",pad={output_w}:{output_h}:(ow-iw)/2:(oh-ih)/2"));
    }
    Ok(filter)
}
/// Convert cadence and validate the exact frame count before committing the output.
async fn trim_frames(r: &impl Runner, req: TrimVideoFrames<'_>) -> Result<(), RathError> {
    const OP: &str = "trim_video_frames";
    if req.frames == 0 || req.fps == 0 {
        return Err(invalid(OP, "frame count and frame rate must be positive"));
    }
    let filter = frame_filter(r, &req, OP).await?;
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        if req.padding.is_some() {
            cmd.arg("-noautorotate");
        }
        tools::input(&mut cmd, tools::VIDEO, req.input, OP)?;
        cmd.args(["-map", "0:V:0", "-vf"])
            .arg(filter)
            .args(["-an", "-frames:v"])
            .arg(req.frames.to_string())
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"]);
        finish(r, OP, cmd, path, MediaProfile::Video).await?;
        check_count(r, OP, path, u64::from(req.frames)).await?;
        if let Some(canvas) = req.padding {
            probe::verify_size(r, OP, path, canvas).await?;
        }
        Ok(())
    })
    .await
}
/// Attach validated audio or strip it while preserving encoded picture packets.
async fn copy_picture(r: &impl Runner, req: CopyVideoStream<'_>) -> Result<(), RathError> {
    const OP: &str = "copy_video_stream";
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        tools::input(&mut cmd, tools::VIDEO, req.input, OP)?;
        if let AudioMux::Replace { input, .. } = req.audio {
            let picture = probe::timing(r, MeasurePictureTiming::new(req.input), OP)
                .await?
                .duration;
            let audio = probe::duration(r, AudioDuration::new(input), OP).await?;
            if audio.saturating_sub(picture) > Duration::from_micros(1) {
                return Err(LocalMediaDiagnostic::new(
                    LocalStage::Validation,
                    LocalIssue::AudioOverrun { picture, audio },
                )
                .error(
                    OP,
                    format!("audio ends at {audio:?}, picture ends at {picture:?}"),
                ));
            }
            tools::input(&mut cmd, "wav", input, OP)?;
            cmd.args([
                "-map",
                "0:V:0",
                "-map",
                "1:a:0",
                "-af",
                "apad",
                "-shortest",
                "-c:a",
                "aac",
            ]);
        } else {
            cmd.args(["-map", "0:V:0", "-an"]);
        }
        cmd.args(["-c:v", "copy"]);
        finish(r, OP, cmd, path, MediaProfile::Video).await?;
        if matches!(req.audio, AudioMux::Replace { .. }) {
            probe::verify(r, OP, path, MediaProfile::Audio).await?;
        }
        Ok(())
    })
    .await
}
/// Normalize each clip, concatenate picture, and optionally overlay and fit a replacement track.
async fn assemble(r: &MediaProcessor, req: AssembleVideo<'_>) -> Result<(), RathError> {
    const OP: &str = "assemble_video";
    let Some(first) = req.clips.first() else {
        return Err(invalid(OP, "assembly requires at least one clip"));
    };
    if req.fps == 0 || req.max_seconds == Some(0) {
        return Err(invalid(OP, "duration and frame rate must be positive"));
    }
    let canvas = match req.canvas {
        Some(c) => c,
        None => probe::metadata(r, first, OP)
            .await?
            .picture()
            .and_then(|s| s.canvas)
            .ok_or_else(|| invalid(OP, "opening clip has no raster"))?,
    };
    let fit = fit(canvas, req.framing, OP)?;
    let timeline = if req.transitions.is_empty() && req.effects.is_empty() {
        None
    } else {
        Some(
            Timeline::measure(
                r,
                OP,
                &req.clips,
                req.fps,
                &req.transitions,
                &req.effects,
                req.max_seconds,
            )
            .await?,
        )
    };
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        let mut graph = String::new();
        let n = req.clips.len();
        let format = if timeline.is_some() {
            "yuv444p"
        } else {
            "yuv420p"
        };
        for (i, clip) in req.clips.iter().enumerate() {
            tools::input(&mut cmd, tools::VIDEO, clip, OP)?;
            graph.push_str(&format!(
                "[{i}:V:0]{fit},fps={},format={format},setpts=PTS-STARTPTS[c{i}];",
                req.fps
            ));
        }
        if let Some(timeline) = &timeline {
            timeline.append_picture(&mut graph, req.fps);
        } else {
            for i in 0..n {
                graph.push_str(&format!("[c{i}]"));
            }
            graph.push_str(&format!("concat=n={n}:v=1:a=0[picture]"));
        }
        if let Some(a) = req.soundtrack {
            tools::input(&mut cmd, AUDIO, a, OP)?;
        }
        let picture = video_overlays::append(
            r,
            OP,
            (&mut cmd, &mut graph),
            path,
            dimensions(canvas, OP)?,
            n + usize::from(req.soundtrack.is_some()),
            req.overlays,
        )
        .await?;
        let output = if let Some(timeline) = &timeline {
            timeline.append_effects(&mut graph, &picture, &req.effects);
            cmd.args(["-fps_mode", "passthrough"]);
            "v".to_owned()
        } else {
            picture
        };
        cmd.args(["-filter_complex", &graph, "-map", &format!("[{output}]")])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"]);
        let profile = if req.soundtrack.is_some() {
            // FFmpeg 6.1 can stall if unbounded audio padding shares the picture graph.
            cmd.args(["-map", &format!("{n}:a:0")])
                .args(["-af", "asetpts=PTS-STARTPTS,apad"])
                .args(["-c:a", "aac", "-shortest"]);
            MediaProfile::Mp4H264Aac
        } else {
            MediaProfile::Video
        };
        if let Some(cap) = req.max_seconds {
            cmd.arg("-t").arg(cap.to_string());
        }
        finish(r, OP, cmd, path, profile).await?;
        probe::verify_size(r, OP, path, canvas).await?;
        if let Some(timeline) = timeline {
            check_count(r, OP, path, timeline.frames).await?;
        }
        Ok(())
    })
    .await
}
