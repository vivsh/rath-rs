//! Frame-based transitions and effects on normalized picture clips.
use super::{
    LocalStage, Tool,
    image::invalid,
    probe,
    tools::{self, Runner},
};
use crate::RathError;
use std::path::Path;

/// How two adjacent video clips join.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Transition {
    /// Overlaps adjacent clips for this many frames and blends their pictures.
    Dissolve {
        /// Positive number of overlapping frames.
        frames: u32,
    },
}

impl Transition {
    /// Blends the end of a clip with the opening of the next clip for the given frame count.
    pub fn dissolve(frames: u32) -> Self {
        Self::Dissolve { frames }
    }
}

/// An effect on the final assembled picture, including its overlays.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Effect {
    /// Starts at black and reaches full brightness over the opening frames.
    FadeIn {
        /// Positive number of output frames affected.
        frames: u32,
    },
    /// Fades to black over the closing frames.
    FadeOut {
        /// Positive number of output frames affected.
        frames: u32,
    },
}

/// Resolved footage lengths after cadence conversion, with non-overlapping transition regions.
pub(super) struct Timeline {
    lengths: Vec<u64>,
    overlaps: Vec<u64>,
    pub(super) frames: u64,
}

impl Timeline {
    /// Counts frames at output cadence before deriving clip boundaries and the capped output length.
    pub(super) async fn measure(
        runner: &impl Runner,
        op: &'static str,
        paths: &[&Path],
        fps: u32,
        transitions: &[(usize, Transition)],
        effects: &[Effect],
        cap: Option<u16>,
    ) -> Result<Self, RathError> {
        let mut overlaps = vec![0; paths.len().saturating_sub(1)];
        for &(after, Transition::Dissolve { frames }) in transitions {
            let overlap = overlaps
                .get_mut(after)
                .ok_or_else(|| invalid(op, "transition needs a clip on each side"))?;
            if frames == 0 || *overlap != 0 {
                return Err(invalid(
                    op,
                    "transition lengths must be positive and boundaries unique",
                ));
            }
            *overlap = u64::from(frames);
        }
        let mut lengths = Vec::with_capacity(paths.len());
        let mut total = 0u64;
        for (i, path) in paths.iter().enumerate() {
            let frames = count(runner, op, path, fps)
                .await
                .map_err(|err| err.with_local_input_index(i))?;
            let (head, tail) = adjacent(&overlaps, i);
            if frames < head + tail {
                return Err(invalid(op, "transitions exceed the available clip frames")
                    .with_local_input_index(i));
            }
            total = total
                .checked_add(frames - head)
                .ok_or_else(|| invalid(op, "output frame count overflow"))?;
            lengths.push(frames);
        }
        if let Some(seconds) = cap {
            total = total.min(u64::from(fps) * u64::from(seconds));
        }
        for effect in effects {
            let (Effect::FadeIn { frames } | Effect::FadeOut { frames }) = *effect;
            if frames == 0 || u64::from(frames) > total || total > i32::MAX as u64 {
                return Err(invalid(op, "fade must fit inside the output frame range"));
            }
        }
        Ok(Self {
            lengths,
            overlaps,
            frames: total,
        })
    }

    /// Separates disjoint clip regions, blends each overlap, and joins them on the output clock.
    pub(super) fn append_picture(&self, graph: &mut String, fps: u32) {
        let mut parts = Vec::new();
        for (i, &length) in self.lengths.iter().enumerate() {
            let (head, tail) = adjacent(&self.overlaps, i);
            let mut slices = Vec::new();
            if head > 0 {
                slices.push((0, head, format!("head{i}")));
                parts.push(format!("blend{i}"));
            }
            if head < length - tail {
                let body = format!("body{i}");
                slices.push((head, length - tail, body.clone()));
                parts.push(body);
            }
            if tail > 0 {
                slices.push((length - tail, length, format!("tail{i}")));
            }
            append_slices(graph, i, &slices);
        }
        for (i, &frames) in self.overlaps.iter().enumerate() {
            if frames > 0 {
                let next = i + 1;
                let divisor = frames + 1;
                graph.push_str(&format!(
                    "[tail{i}][head{next}]blend=shortest=1:all_expr='A*(1-N/{divisor})+B*N/{divisor}'[blend{next}];"
                ));
            }
        }
        for part in &parts {
            graph.push_str(&format!("[{part}]"));
        }
        graph.push_str(&format!(
            "concat=n={}:v=1:a=0,trim=end_frame={},settb=1/{fps},setpts=N[picture]",
            parts.len(),
            self.frames
        ));
    }

    /// Runs effects in insertion order on the final composed frames.
    pub(super) fn append_effects(&self, graph: &mut String, picture: &str, effects: &[Effect]) {
        graph.push_str(&format!(";[{picture}]"));
        for effect in effects {
            let (direction, start, frames) = match *effect {
                Effect::FadeIn { frames } => ("in", 0, frames),
                Effect::FadeOut { frames: 1 } if self.frames == 1 => ("in", 0, 1),
                Effect::FadeOut { frames: 1 } => ("out", self.frames - 2, 1),
                Effect::FadeOut { frames } => ("out", self.frames - u64::from(frames), frames),
            };
            let intervals = frames.saturating_sub(1).max(1);
            graph.push_str(&format!(
                "fade=t={direction}:s={start}:n={intervals}:color=black,"
            ));
        }
        graph.push_str("format=yuv420p[v]");
    }
}

fn adjacent(overlaps: &[u64], index: usize) -> (u64, u64) {
    let head = index
        .checked_sub(1)
        .and_then(|i| overlaps.get(i))
        .copied()
        .unwrap_or(0);
    (head, overlaps.get(index).copied().unwrap_or(0))
}

/// Sends each nonempty range to a separate pad and resets its presentation timestamps.
fn append_slices(graph: &mut String, index: usize, slices: &[(u64, u64, String)]) {
    if slices.len() > 1 {
        graph.push_str(&format!("[c{index}]split={}", slices.len()));
        for part in 0..slices.len() {
            graph.push_str(&format!("[c{index}p{part}]"));
        }
        graph.push(';');
    }
    for (part, (start, end, label)) in slices.iter().enumerate() {
        let input = if slices.len() == 1 {
            format!("c{index}")
        } else {
            format!("c{index}p{part}")
        };
        graph.push_str(&format!(
            "[{input}]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[{label}];"
        ));
    }
}

/// Uses the same cadence filter as the render path and reads the final FFmpeg progress count.
async fn count(
    runner: &impl Runner,
    op: &'static str,
    path: &Path,
    fps: u32,
) -> Result<u64, RathError> {
    let mut cmd = tools::command(Tool::Ffmpeg);
    cmd.args(["-nostats", "-stats_period", "3600", "-progress", "pipe:1"]);
    tools::input(&mut cmd, tools::VIDEO, path, op)?;
    cmd.args(["-map", "0:V:0", "-vf"])
        .arg(format!("fps={fps}"))
        .args(["-fps_mode", "passthrough", "-f", "null", "-"]);
    let out = runner
        .run(op, LocalStage::Probe, Tool::Ffmpeg, cmd, 16 * 1024)
        .await?;
    let text = std::str::from_utf8(&out).map_err(|_| probe::bad(op, "invalid progress output"))?;
    text.trim_end()
        .strip_suffix("progress=end")
        .and_then(|report| {
            report
                .lines()
                .rev()
                .find_map(|line| line.strip_prefix("frame="))
        })
        .and_then(|frames| frames.trim().parse::<u64>().ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| probe::bad(op, "clip has no normalized frames"))
}
