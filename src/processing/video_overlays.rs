//! Shared overlay inputs and composition for video outputs.
use super::{LocalStage, MediaProcessor, Overlay, image::invalid, overlay, still_codec, tools};
use crate::RathError;
use std::{ops::Range, path::Path, process::Command};

pub(super) type VideoOverlays<'a> = Vec<(Option<Range<u32>>, Overlay<'a>)>;

/// Appends prepared overlays to the picture stream and returns the final picture label.
pub(super) async fn append(
    processor: &MediaProcessor,
    op: &'static str,
    (cmd, graph): (&mut Command, &mut String),
    staging: &Path,
    dimensions: (u32, u32),
    first_input: usize,
    overlays: VideoOverlays<'_>,
) -> Result<String, RathError> {
    let mut picture = "picture".to_owned();
    for (layer, (frames, options)) in overlays.into_iter().enumerate() {
        let input = first_input + layer;
        if frames.as_ref().is_some_and(|range| range.is_empty()) {
            return Err(
                invalid(op, "overlay frame range must be nonempty and ordered")
                    .with_local_input_index(input),
            );
        }
        let overlay = overlay::prepare(Some(processor), options, dimensions, op, input).await?;
        let path = staging.with_file_name(format!("layer-{layer}.png"));
        let file = path.clone();
        let (x, y) = (overlay.x, overlay.y);
        still_codec::blocking(op, LocalStage::Render, Some(input), move || {
            overlay
                .pixels
                .save_with_format(file, image::ImageFormat::Png)
        })
        .await?;
        tools::input(cmd, "png_pipe", &path, op)?;
        let out = format!("layer{layer}");
        let timing = frames.map_or_else(String::new, |range| {
            format!(":enable='gte(n,{})*lt(n,{})'", range.start, range.end)
        });
        graph.push_str(&format!(
            ";[{input}:v:0]format=rgba[overlay{layer}];[{picture}][overlay{layer}]overlay=x={x}:y={y}:format=yuv444:eof_action=repeat{timing}[{out}]"
        ));
        picture = out;
    }
    Ok(picture)
}
