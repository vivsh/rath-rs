use super::{
    audio::{gain, mix_filter},
    image::{Framing, invalid},
    probe::{self, AUDIO, MediaProfile},
    video,
};
use super::{
    client::{ExecuteLocal, LocalRequest, MediaProcessor, private},
    diagnostic::*,
    tools::{self, Runner},
};
use crate::RathError;
use std::{fmt::Write, ops::Range, path::Path};
const OP: &str = "render_sequence";
const MIX_RATE: u32 = 48000;
const SOURCE_FORMAT: &str = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo";
const ASSEMBLY_FPS: u32 = 24;
/// Gain change measured from the start of a placement.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GainRamp {
    /// Placement-relative start.
    pub start_sample: u64,
    /// Ramp length, zero for a step.
    pub duration_samples: u64,
    /// Initial gain.
    pub from_db: f32,
    /// Final gain.
    pub to_db: f32,
}
impl GainRamp {
    /// Constructs the required inputs for GainRamp.
    pub fn new(start_sample: u64, duration_samples: u64, from_db: f32, to_db: f32) -> Self {
        Self {
            start_sample,
            duration_samples,
            from_db,
            to_db,
        }
    }
}
/// One sample-aligned placement on the 48 kHz sequence clock.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AudioPlacement<'a> {
    /// Local audio source.
    pub input: &'a Path,
    /// Source range after looping, at 48 kHz.
    pub source_samples: Range<u64>,
    /// Offset on the output clock.
    pub at_sample: u64,
    /// Decoded loop period.
    pub loop_samples: Option<u64>,
    /// Initial gain.
    pub gain_db: f32,
    /// Entry fade length.
    pub fade_in_samples: u64,
    /// Exit fade length.
    pub fade_out_samples: u64,
    /// Ordered gain automation.
    pub gain_ramps: Vec<GainRamp>,
}
impl<'a> AudioPlacement<'a> {
    /// Constructs the required inputs for AudioPlacement.
    pub fn new(input: &'a Path, source_samples: Range<u64>, at_sample: u64) -> Self {
        Self {
            input,
            source_samples,
            at_sample,
            loop_samples: None,
            gain_db: 0.0,
            fade_in_samples: 0,
            fade_out_samples: 0,
            gain_ramps: Vec::new(),
        }
    }
    /// Decoded loop period.
    pub fn with_loop_samples(mut self, value: u64) -> Self {
        self.loop_samples = Some(value);
        self
    }
    /// Initial gain.
    pub fn with_gain_db(mut self, value: f32) -> Self {
        self.gain_db = value;
        self
    }
    /// Entry fade length.
    pub fn with_fade_in_samples(mut self, value: u64) -> Self {
        self.fade_in_samples = value;
        self
    }
    /// Exit fade length.
    pub fn with_fade_out_samples(mut self, value: u64) -> Self {
        self.fade_out_samples = value;
        self
    }
    /// Ordered gain automation.
    pub fn with_gain_ramps(mut self, value: Vec<GainRamp>) -> Self {
        self.gain_ramps = value;
        self
    }
}
/// Assembles finished clips with synchronized embedded dialogue and a resolved score.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RenderSequence<'a> {
    /// Ordered clips.
    pub clips: Vec<&'a Path>,
    /// New MP4 destination.
    pub output: &'a Path,
    /// Additional score or sound effects.
    pub audio_placements: Vec<AudioPlacement<'a>>,
}
impl<'a> RenderSequence<'a> {
    /// Constructs the required inputs for RenderSequence.
    pub fn new(clips: impl IntoIterator<Item = &'a Path>, output: &'a Path) -> Self {
        Self {
            clips: clips.into_iter().collect(),
            output,
            audio_placements: Vec::new(),
        }
    }
    /// Additional score or sound effects.
    pub fn with_audio_placements(mut self, value: Vec<AudioPlacement<'a>>) -> Self {
        self.audio_placements = value;
        self
    }
}
impl private::Sealed for RenderSequence<'_> {}
impl LocalRequest for RenderSequence<'_> {
    type Output = ();
}
impl ExecuteLocal<RenderSequence<'_>> for MediaProcessor {
    async fn execute(&self, req: RenderSequence<'_>) -> Result<(), RathError> {
        sequence(self, req).await
    }
}

/// Validate the renderer’s sample arithmetic before generating filters.
fn check(p: &AudioPlacement<'_>, total: u64) -> Result<(), RathError> {
    let len = p
        .source_samples
        .end
        .checked_sub(p.source_samples.start)
        .filter(|v| *v > 0)
        .ok_or_else(|| invalid(OP, "source range must be nonempty and ordered"))?;
    if p.at_sample.checked_add(len).is_none_or(|end| end > total)
        || p.fade_in_samples > len
        || p.fade_out_samples > len
        || !gain(p.gain_db)
        || p.loop_samples
            .is_some_and(|n| n == 0 || n > i32::MAX as u64)
    {
        return Err(invalid(
            OP,
            "invalid placement range, fade, gain or loop length",
        ));
    }
    let mut previous = 0;
    for ramp in &p.gain_ramps {
        if ramp.start_sample < previous
            || ramp.start_sample > len
            || !gain(ramp.from_db)
            || !gain(ramp.to_db)
        {
            return Err(invalid(OP, "invalid placement gain ramp"));
        }
        previous = ramp.start_sample;
    }
    Ok(())
}
/// Decode through the required source sample using the same resampler as the mix.
async fn check_source(
    r: &impl Runner,
    p: &AudioPlacement<'_>,
    input: usize,
) -> Result<(), RathError> {
    let required = p.loop_samples.unwrap_or(p.source_samples.end);
    let mut cmd = tools::command(Tool::Ffmpeg);
    // Empty stdout is evidence of an early EOF here. Decoder errors still fail the probe.
    cmd.args(["-abort_on", "0"]);
    tools::input(&mut cmd, AUDIO, p.input, OP)?;
    cmd.args(["-map", "0:a:0", "-af"])
        .arg(format!(
            "{SOURCE_FORMAT},atrim=start_sample={}:end_sample={required}",
            required - 1
        ))
        .args([
            "-frames:a",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ]);
    let sample = r
        .run(OP, LocalStage::Validation, Tool::Ffmpeg, cmd, 4)
        .await?;
    if sample.len() != 4 {
        let mut diagnostic =
            LocalMediaDiagnostic::new(LocalStage::Validation, LocalIssue::InvalidRequest);
        diagnostic.input_index = Some(input);
        return Err(diagnostic.error(OP, format!("Audio placement input {input} requires {required} decoded samples at 48 kHz but ends earlier")));
    }
    Ok(())
}

/// Align each shot's embedded audio to picture, then add the resolved score placements.
async fn sequence(r: &impl Runner, req: RenderSequence<'_>) -> Result<(), RathError> {
    if req.clips.is_empty() {
        return Err(invalid(OP, "sequence requires at least one clip"));
    }
    let mut clips = Vec::new();
    let mut canvas = None;
    let mut total = 0u64;
    for path in &req.clips {
        let info = probe::metadata(r, path, OP).await?;
        let pic = info
            .picture()
            .ok_or_else(|| invalid(OP, "clip is missing a picture"))?;
        if canvas.is_none() {
            canvas = pic.canvas;
        }
        let frames = info.sequence_frame_count()?;
        let offset = info
            .audio()
            .map(|a| {
                let v = pic.start_us.unwrap_or(0);
                let us = i128::from(a.start_us.unwrap_or(v)) - i128::from(v);
                let n = us * 48;
                i64::try_from((n + n.signum() * 500) / 1000)
                    .map_err(|_| invalid(OP, "embedded audio offset overflow"))
            })
            .transpose()?;
        clips.push((frames, offset));
        total = total
            .checked_add(u64::from(frames) * 2000)
            .ok_or_else(|| invalid(OP, "sequence exceeds timeline range"))?;
    }
    for (index, p) in req.audio_placements.iter().enumerate() {
        check(p, total)?;
        check_source(r, p, clips.len() + index).await?;
    }
    let fit = video::fit(
        canvas.ok_or_else(|| invalid(OP, "opening clip is missing dimensions"))?,
        Framing::Contain,
        OP,
    )?;
    let dialogue = clips.iter().any(|(_, a)| a.is_some());
    let mut graph = filters(&clips, &fit, dialogue)?;
    let mut audio_label = dialogue.then_some("[a]");
    if !req.audio_placements.is_empty() {
        for (i, p) in req.audio_placements.iter().enumerate() {
            append_audio(&mut graph, p, clips.len() + i, i)?;
        }
        graph.push(';');
        if dialogue {
            graph.push_str("[a]");
        }
        for i in 0..req.audio_placements.len() {
            graph.push_str(&format!("[m{i}]"));
        }
        graph.push_str(&mix_filter(
            usize::from(dialogue) + req.audio_placements.len(),
        ));
        graph.push_str(&format!(",apad,atrim=end_sample={total}[soundtrack]"));
        audio_label = Some("[soundtrack]");
    }
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        for clip in &req.clips {
            tools::input(&mut cmd, tools::VIDEO, clip, OP)?;
        }
        for p in &req.audio_placements {
            tools::input(&mut cmd, AUDIO, p.input, OP)?;
        }
        cmd.arg("-filter_complex")
            .arg(&graph)
            .args(["-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p"]);
        let profile = if let Some(label) = audio_label {
            cmd.args(["-map", label, "-c:a", "aac"]);
            MediaProfile::Mp4H264Aac
        } else {
            MediaProfile::Video
        };
        video::finish(r, OP, cmd, path, profile).await?;
        video::check_count(r, OP, path, total / 2000).await
    })
    .await
}

/// Writes one sample-aligned source range with gain automation and independent entry and exit fades.
pub(super) fn append_audio(
    graph: &mut String,
    track: &AudioPlacement,
    input: usize,
    index: usize,
) -> Result<(), RathError> {
    let bad = |_| invalid(OP, "cannot format score mix");
    let rate = MIX_RATE;
    let length = track.source_samples.end - track.source_samples.start;
    write!(graph, ";[{input}:a:0]{SOURCE_FORMAT},").map_err(bad)?;
    if let Some(length) = track.loop_samples {
        write!(graph, "aloop=loop=-1:size={length},").map_err(bad)?;
    }
    write!(
        graph,
        "atrim=start_sample={}:end_sample={},asetpts=PTS-STARTPTS,",
        track.source_samples.start, track.source_samples.end
    )
    .map_err(bad)?;
    if track.gain_ramps.is_empty() {
        write!(graph, "volume={}dB,", track.gain_db).map_err(bad)?;
    } else {
        let mut gain = track.gain_db.to_string();
        for ramp in &track.gain_ramps {
            let since = format!("(t*{rate}-{})", ramp.start_sample);
            let value = if ramp.duration_samples == 0 {
                ramp.to_db.to_string()
            } else {
                format!(
                    "({})+({})*min(1,{since}/{})",
                    ramp.from_db,
                    ramp.to_db - ramp.from_db,
                    ramp.duration_samples
                )
            };
            gain = format!("if(lt(t*{rate},{}),{gain},{value})", ramp.start_sample);
        }
        write!(
            graph,
            "asetnsamples=n={}:p=0,volume='pow(10,({gain})/20)':eval=frame,",
            rate / 1000
        )
        .map_err(bad)?;
    }
    if track.fade_in_samples != 0 {
        write!(graph, "afade=t=in:ss=0:ns={},", track.fade_in_samples).map_err(bad)?;
    }
    if track.fade_out_samples != 0 {
        write!(
            graph,
            "afade=t=out:ss={}:ns={},",
            length - track.fade_out_samples,
            track.fade_out_samples
        )
        .map_err(bad)?;
    }
    write!(graph, "adelay={}S:all=1[m{index}]", track.at_sample).map_err(bad)
}

/// Assigns each soundtrack exactly its picture's sample count and inserts silence for silent Shots.
fn filters(clips: &[(u32, Option<i64>)], fit: &str, has_audio: bool) -> Result<String, RathError> {
    let mut graph = String::new();
    let error = |_| invalid(OP, "cannot format sequence filter");
    for (index, clip) in clips.iter().enumerate() {
        let frames = clip.0;
        write!(graph, "[{index}:V:0]setpts=PTS-STARTPTS,{fit},setsar=1,fps={ASSEMBLY_FPS},format=yuv420p,tpad=stop=1:stop_mode=clone,trim=end_frame={frames}[v{index}];").map_err(error)?;
        if has_audio {
            let samples = u64::from(clip.0) * 2000;
            match clip.1 {
                Some(offset) => {
                    write!(graph, "[{index}:a:0]aformat=sample_rates={MIX_RATE}:channel_layouts=stereo,asetpts=PTS-STARTPTS,").map_err(error)?;
                    if offset > 0 {
                        write!(graph, "adelay={offset}S:all=1,").map_err(error)?;
                    } else if offset < 0 {
                        write!(
                            graph,
                            "atrim=start_sample={},asetpts=PTS-STARTPTS,",
                            offset.unsigned_abs()
                        )
                        .map_err(error)?;
                    }
                    graph.push_str("apad,");
                }
                None => write!(graph, "anullsrc=r={MIX_RATE}:cl=stereo,").map_err(error)?,
            }
            write!(graph, "atrim=end_sample={samples}[a{index}];").map_err(error)?;
        }
    }
    for index in 0..clips.len() {
        write!(graph, "[v{index}]").map_err(error)?;
        if has_audio {
            write!(graph, "[a{index}]").map_err(error)?;
        }
    }
    write!(
        graph,
        "concat=n={}:v=1:a={}[v]",
        clips.len(),
        u8::from(has_audio)
    )
    .map_err(error)?;
    if has_audio {
        graph.push_str("[a]");
    }
    Ok(graph)
}
