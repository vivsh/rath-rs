//! Lossless JPEG files unsupported by the native still decoder use the configured FFmpeg.
use super::{
    ImageInput, LocalIssue, LocalMediaDiagnostic, LocalStage, MediaProcessor, Tool,
    diagnostic::io_error,
    still_codec,
    tools::{self, Runner},
};
use crate::RathError;
use image::{ImageFormat, ImageResult};
use std::{
    fs::File,
    io::{self, BufReader, Cursor, Read, Seek},
    path::PathBuf,
};

/// Inspect the primary JPEG's frame header, skipping complete metadata segments and thumbnails.
pub(super) fn dimensions(mut reader: impl Read + Seek) -> ImageResult<Option<(u32, u32)>> {
    let mut marker = [0; 2];
    match reader.read_exact(&mut marker) {
        Ok(()) if marker == [0xff, 0xd8] => {}
        Ok(()) => return Ok(None),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(err) => return Err(err.into()),
    }
    loop {
        reader.read_exact(&mut marker)?;
        if marker[0] != 0xff {
            return Ok(None);
        }
        while marker[1] == 0xff {
            reader.read_exact(&mut marker[1..])?;
        }
        match marker[1] {
            0xc3 => return frame_dimensions(&mut reader).map(Some),
            0xe0..=0xef | 0xfe | 0xc4 | 0xdb | 0xdd | 0xcc => {
                let mut length = [0; 2];
                reader.read_exact(&mut length)?;
                let Some(n) = u16::from_be_bytes(length).checked_sub(2) else {
                    return Ok(None);
                };
                reader.seek_relative(i64::from(n))?;
            }
            _ => return Ok(None),
        }
    }
}

/// Read the entire SOF3 segment before reporting the encoded canvas to callers.
fn frame_dimensions(reader: &mut impl Read) -> ImageResult<(u32, u32)> {
    let mut header = [0; 8];
    reader.read_exact(&mut header)?;
    let [lh, ll, precision, yh, yl, xh, xl, components] = header;
    let width = u16::from_be_bytes([xh, xl]);
    let height = u16::from_be_bytes([yh, yl]);
    if width == 0
        || height == 0
        || !(2..=16).contains(&precision)
        || components == 0
        || u16::from_be_bytes([lh, ll]) != 8 + 3 * u16::from(components)
    {
        return Err(still_codec::malformed(
            ImageFormat::Jpeg,
            "invalid lossless JPEG frame header",
        ));
    }
    let mut seen = [false; 256];
    for _ in 0..components {
        let mut component = [0; 3];
        reader.read_exact(&mut component)?;
        let [id, sampling, table] = component;
        if seen[usize::from(id)]
            || !(1..=4).contains(&(sampling >> 4))
            || !(1..=4).contains(&(sampling & 15))
            || table != 0
        {
            return Err(still_codec::malformed(
                ImageFormat::Jpeg,
                "invalid lossless JPEG component",
            ));
        }
        seen[usize::from(id)] = true;
    }
    Ok((u32::from(width), u32::from(height)))
}

const OP: &str = "decode_lossless_jpeg";

/// Decode only SOF3 into a caller-local temporary PNG, enforcing the still raster limit first.
pub(super) async fn normalize(
    processor: &MediaProcessor,
    input: ImageInput<'_>,
    input_index: usize,
) -> Result<Option<(tempfile::TempDir, PathBuf)>, RathError> {
    let size = match input {
        ImageInput::Buffer(bytes) => dimensions(Cursor::new(bytes)).map_err(|err| {
            still_codec::failure(OP, LocalStage::Validation, Some(input_index), err)
        })?,
        ImageInput::File(path) => {
            let path = path.to_owned();
            still_codec::blocking(OP, LocalStage::Validation, Some(input_index), move || {
                dimensions(BufReader::new(File::open(path)?))
            })
            .await?
        }
    };
    let Some((w, h)) = size else {
        return Ok(None);
    };
    decode(processor, input, w, h)
        .await
        .map(Some)
        .map_err(|err| err.with_local_input_index(input_index))
}

/// Convert one identified lossless JPEG into a verified temporary image at its encoded dimensions.
async fn decode(
    processor: &MediaProcessor,
    input: ImageInput<'_>,
    w: u32,
    h: u32,
) -> Result<(tempfile::TempDir, PathBuf), RathError> {
    let io = |err| io_error(OP, LocalStage::Render, err);
    still_codec::buffer_limit(w, h, 4).map_err(|_| {
        LocalMediaDiagnostic::new(LocalStage::Render, LocalIssue::OutputLimit)
            .error(OP, "JPEG exceeds raster limit")
    })?;
    let dir = tokio::task::spawn_blocking(tempfile::tempdir)
        .await
        .map_err(|err| io(std::io::Error::other(err)))?
        .map_err(io)?;
    let staged = dir.path().join("input.jpg");
    let source = match input {
        ImageInput::File(path) => path,
        ImageInput::Buffer(bytes) => {
            tokio::fs::write(&staged, bytes).await.map_err(io)?;
            staged.as_path()
        }
    };
    let original = source.to_path_buf();
    still_codec::blocking(OP, LocalStage::Validation, None, move || {
        still_codec::jpeg_aspect(&mut BufReader::new(File::open(original)?)).map(|_| ())
    })
    .await?;
    let png = dir.path().join("decoded.png");
    let mut cmd = tools::command(Tool::Ffmpeg);
    cmd.args(["-err_detect", "explode", "-noautorotate"]);
    // FFmpeg checks its aligned decoder surface against max_pixels, including row padding.
    if let Some(bytes) = image::Limits::default().max_alloc {
        cmd.arg("-max_pixels").arg((bytes / 4).to_string());
    }
    tools::input(&mut cmd, "jpeg_pipe", source, OP)?;
    cmd.args([
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-c:v",
        "png",
        "-pix_fmt",
        "rgba",
        "-f",
        "image2",
    ])
    .arg(&png);
    processor
        .run(OP, LocalStage::Render, Tool::Ffmpeg, cmd, 0)
        .await?;
    still_codec::verify_file(OP, &png, image::ImageFormat::Png, (w, h)).await?;
    Ok((dir, png))
}
