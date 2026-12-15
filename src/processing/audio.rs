use super::{
    client::{ExecuteLocal, LocalRequest, MediaProcessor, private},
    diagnostic::*,
    tools::{self, Runner},
};
use super::{
    image::invalid,
    probe::{self, AUDIO, MediaProfile},
};
use crate::RathError;
use std::ops::Range;
use std::{path::Path, time::Duration};
/// Playback measurement with ordinary negative outcomes distinct from decoder failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudibleSpan {
    /// Sustained audible extent, including pauses in between.
    Found(Range<Duration>),
    /// Recording contains no sustained audible windows.
    NoSustainedAudio,
    /// Recording exceeds the request limit.
    BeyondLimit,
}
/// A placement of a source on the 48 kHz mix clock.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MixTrack<'a> {
    /// Local input file.
    pub input: &'a Path,
    /// Start offset in milliseconds.
    pub start_ms: u32,
    /// Track gain in decibels.
    pub gain_db: f32,
    /// Maximum played samples at 48 kHz.
    pub max_samples: Option<u64>,
}
impl<'a> MixTrack<'a> {
    /// Constructs the required inputs for MixTrack.
    pub fn new(input: &'a Path) -> Self {
        Self {
            input,
            start_ms: 0,
            gain_db: 0.0,
            max_samples: None,
        }
    }
    /// Start offset in milliseconds.
    pub fn with_start_ms(mut self, value: u32) -> Self {
        self.start_ms = value;
        self
    }
    /// Track gain in decibels.
    pub fn with_gain_db(mut self, value: f32) -> Self {
        self.gain_db = value;
        self
    }
    /// Maximum played samples at 48 kHz.
    pub fn with_max_samples(mut self, value: u64) -> Self {
        self.max_samples = Some(value);
        self
    }
}
/// Renders a peak-limited 48 kHz stereo PCM24 WAV.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MixAudio<'a> {
    /// New WAV destination.
    pub output: &'a Path,
    /// Track placements in input order.
    pub tracks: Vec<MixTrack<'a>>,
}
impl<'a> MixAudio<'a> {
    /// Constructs the required inputs for MixAudio.
    pub fn new(output: &'a Path, tracks: impl IntoIterator<Item = MixTrack<'a>>) -> Self {
        Self {
            output,
            tracks: tracks.into_iter().collect(),
        }
    }
}
impl private::Sealed for MixAudio<'_> {}
impl LocalRequest for MixAudio<'_> {
    type Output = ();
}
impl ExecuteLocal<MixAudio<'_>> for MediaProcessor {
    async fn execute(&self, req: MixAudio<'_>) -> Result<(), RathError> {
        mix(self, req).await
    }
}
/// Finds sustained audible windows without trimming internal pauses.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DetectAudibleSpan<'a> {
    /// Local input file.
    pub input: &'a Path,
    /// Maximum accepted recording duration.
    pub max_duration: Duration,
}
impl<'a> DetectAudibleSpan<'a> {
    /// Constructs the required inputs for DetectAudibleSpan.
    pub fn new(input: &'a Path, max_duration: Duration) -> Self {
        Self {
            input,
            max_duration,
        }
    }
}
impl private::Sealed for DetectAudibleSpan<'_> {}
impl LocalRequest for DetectAudibleSpan<'_> {
    type Output = AudibleSpan;
}
impl ExecuteLocal<DetectAudibleSpan<'_>> for MediaProcessor {
    async fn execute(&self, req: DetectAudibleSpan<'_>) -> Result<AudibleSpan, RathError> {
        audible(self, req).await
    }
}

pub(super) fn mix_filter(count: usize) -> String {
    format!("amix=inputs={count}:duration=longest:normalize=0,alimiter=level=0:latency=1")
}
pub(super) fn gain(value: f32) -> bool {
    (-96.0..=24.0).contains(&value)
}
/// Resample, trim, place and peak-limit the inputs before checking the output audio profile.
async fn mix(r: &impl Runner, req: MixAudio<'_>) -> Result<(), RathError> {
    const OP: &str = "mix_audio";
    if req.tracks.is_empty()
        || req
            .tracks
            .iter()
            .any(|t| !gain(t.gain_db) || t.max_samples == Some(0))
    {
        return Err(invalid(
            OP,
            "supply tracks with positive sample caps and gains from -96 to +24 dB",
        ));
    }
    tools::render(OP, req.output, async |path| {
        let mut cmd = tools::command(Tool::Ffmpeg);
        let mut graph = String::new();
        for (i, t) in req.tracks.iter().enumerate() {
            tools::input(&mut cmd, AUDIO, t.input, OP)?;
            let trim = t
                .max_samples
                .map(|n| format!("atrim=end_sample={n},"))
                .unwrap_or_default();
            graph.push_str(&format!(
                "[{i}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            ));
            graph.push_str(&format!(
                "{trim}asetpts=PTS-STARTPTS,volume={}dB,adelay={}:all=1[t{i}];",
                t.gain_db, t.start_ms
            ));
        }
        for i in 0..req.tracks.len() {
            graph.push_str(&format!("[t{i}]"));
        }
        graph.push_str(&mix_filter(req.tracks.len()));
        graph.push_str("[out]");
        cmd.arg("-filter_complex")
            .arg(graph)
            .args(["-map", "[out]", "-c:a", "pcm_s24le", "-f", "wav"])
            .arg(path);
        r.run(OP, LocalStage::Render, Tool::Ffmpeg, cmd, 0).await?;
        probe::verify(r, OP, path, MediaProfile::WavPcm24Stereo48Khz).await
    })
    .await
}
/// Decode enough samples to distinguish an overlong audition from an ordinary silent recording.
async fn audible(r: &impl Runner, req: DetectAudibleSpan<'_>) -> Result<AudibleSpan, RathError> {
    const OP: &str = "detect_audible_span";
    let max_samples = req.max_duration.as_nanos() * 8000 / 1_000_000_000;
    if !(1..i64::MAX as u128).contains(&max_samples) {
        return Err(invalid(
            OP,
            "analysis duration is outside the representable 8 kHz sample range",
        ));
    }
    let max_samples = max_samples as u64;
    tools::staged(
        OP,
        None,
        LocalStage::Probe,
        "Measurement completed",
        async |dir| {
            let pcm = dir.join("audition.pcm");
            let mut cmd = tools::command(Tool::Ffmpeg);
            tools::input(&mut cmd, AUDIO, req.input, OP)?;
            cmd.args(["-map", "0:a:0", "-ac", "1", "-ar", "8000", "-af"])
                .arg(format!(
                    "aresample=8000,atrim=end_sample={}",
                    max_samples + 1
                ))
                .args(["-f", "s16le"])
                .arg(&pcm);
            r.run(OP, LocalStage::Probe, Tool::Ffmpeg, cmd, 0).await?;
            let bytes = tokio::fs::metadata(&pcm)
                .await
                .map_err(|e| io_error(OP, LocalStage::Probe, e))?
                .len();
            if bytes > max_samples * 2 {
                return Ok(AudibleSpan::BeyondLimit);
            }
            if bytes == 0 || bytes % 2 != 0 {
                return Err(
                    LocalMediaDiagnostic::new(LocalStage::Probe, LocalIssue::InvalidMedia)
                        .error(OP, "decoder returned incomplete PCM samples"),
                );
            }
            let windows = bytes / 320;
            let mut peak = 0;
            scan_windows(&pcm, windows, |_, power| peak = peak.max(power)).await?;
            let threshold = (peak / 256).max(10000);
            let (mut previous, mut first, mut end) = (false, None, 0);
            scan_windows(&pcm, windows, |i, power| {
                let active = power >= threshold;
                if active && previous {
                    first.get_or_insert(i - 1);
                    end = i + 1;
                }
                previous = active;
            })
            .await?;
            Ok(match first {
                Some(start) => AudibleSpan::Found(
                    Duration::from_millis(start * 20)..Duration::from_millis(end * 20),
                ),
                None => AudibleSpan::NoSustainedAudio,
            })
        },
    )
    .await
}

/// Visit complete 20 ms windows using bounded memory, preserving the on-disk recording for a second pass.
async fn scan_windows(
    path: &Path,
    count: u64,
    mut visit: impl FnMut(u64, i64) + Send,
) -> Result<(), RathError> {
    use tokio::io::AsyncReadExt;
    let io = |e| io_error("detect_audible_span", LocalStage::Probe, e);
    let mut reader = tokio::io::BufReader::new(tokio::fs::File::open(path).await.map_err(io)?);
    let mut window = [0u8; 320];
    for index in 0..count {
        reader.read_exact(&mut window).await.map_err(io)?;
        let energy = window
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| i64::from(i16::from_le_bytes(*p)).pow(2))
            .sum::<i64>()
            / 160;
        visit(index, energy);
    }
    Ok(())
}
