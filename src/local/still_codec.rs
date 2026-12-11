//! Content-based still-image decoding and verification on Tokio's blocking pool.
use super::{ImageInput, MediaInfo, MediaProfile, StreamInfo, StreamKind, diagnostic::*};
use crate::{RathError, images::Canvas};
use image::{
    DynamicImage, ImageDecoder, ImageError, ImageFormat, ImageReader, ImageResult, RgbaImage,
};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Cursor, Seek, SeekFrom},
    path::Path,
};

/// Translate native codec and filesystem errors with the failing source or watermark index.
pub(super) fn failure(
    op: &'static str,
    stage: LocalStage,
    index: Option<usize>,
    error: ImageError,
) -> RathError {
    let issue = match &error {
        ImageError::IoError(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            LocalIssue::InvalidMedia
        }
        ImageError::IoError(e) => LocalIssue::Io(e.kind(), e.raw_os_error()),
        ImageError::Limits(_) => LocalIssue::OutputLimit,
        _ => LocalIssue::InvalidMedia,
    };
    let mut diagnostic = LocalMediaDiagnostic::new(stage, issue);
    diagnostic.input_index = index;
    diagnostic.error(op, format!("Still image {stage:?} failed: {error}"))
}

pub(super) async fn blocking<T: Send + 'static>(
    op: &'static str,
    stage: LocalStage,
    index: Option<usize>,
    work: impl FnOnce() -> ImageResult<T> + Send + 'static,
) -> Result<T, RathError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| io_error(op, stage, io::Error::other(e)))?
        .map_err(|e| failure(op, stage, index, e))
}

fn codec(format: Option<ImageFormat>) -> Option<&'static str> {
    match format? {
        ImageFormat::Png => Some("png"),
        ImageFormat::Jpeg => Some("mjpeg"),
        ImageFormat::WebP => Some("webp"),
        _ => None,
    }
}

/// Only recognized standalone stills take the native probe path. Containers proceed to ffprobe.
pub(super) async fn probe(path: &Path) -> Result<Option<MediaInfo>, RathError> {
    let path = path.to_owned();
    blocking("probe_media", LocalStage::Probe, Some(0), move || {
        let mut reader = BufReader::new(File::open(path)?);
        let format = image::guess_format(reader.fill_buf()?).ok();
        let Some((format, codec)) = format.zip(codec(format)) else {
            return Ok(None);
        };
        let lossless = if format == ImageFormat::Jpeg {
            let dimensions = super::lossless_jpeg::dimensions(&mut reader)?;
            reader.rewind()?;
            dimensions
        } else {
            None
        };
        let (w, h) = if let Some(size) = lossless {
            size
        } else if format == ImageFormat::Jpeg {
            let mut decoder = jpeg_decoder(reader);
            decoder.decode_headers().map_err(jpeg_error)?;
            let (w, h) = decoder
                .dimensions()
                .ok_or_else(|| malformed(format, "missing JPEG dimensions"))?;
            (w as u32, h as u32)
        } else {
            ImageReader::with_format(reader, format).into_dimensions()?
        };
        let mut picture = StreamInfo::new(StreamKind::Video, codec);
        picture.canvas = Some(Canvas::exact(w, h));
        Ok(Some(MediaInfo::new(None, vec![picture])))
    })
    .await
}

pub(super) fn malformed(
    format: ImageFormat,
    reason: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> ImageError {
    ImageError::Decoding(image::error::DecodingError::new(format.into(), reason))
}

/// Keep both the decoded raster and any single resampling buffer within the native allocation limit.
pub(super) fn buffer_limit(w: u32, h: u32, bytes_per_pixel: u64) -> ImageResult<()> {
    image::Limits::default().reserve((u64::from(w) * u64::from(h)).saturating_mul(bytes_per_pixel))
}

/// Decode a complete PNG, including trailing chunks and checksums, and obtain its physical pixel aspect.
fn png(reader: impl BufRead + Seek) -> ImageResult<(RgbaImage, f64)> {
    let bad = |e| match e {
        png::DecodingError::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => {
            ImageError::IoError(e)
        }
        other => malformed(ImageFormat::Png, other),
    };
    let mut options = png::DecodeOptions::default();
    options.set_ignore_checksums(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = png::Decoder::new_with_options(reader, options);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(bad)?;
    let info = reader.info();
    let (w, h) = info.size();
    buffer_limit(w, h, 4)?;
    // FFmpeg interprets the horizontal and vertical pHYs fields as the SAR numerator and denominator.
    let aspect = info
        .pixel_dims
        .filter(|p| p.xppu > 0 && p.yppu > 0)
        .map_or(1.0, |p| f64::from(p.xppu) / f64::from(p.yppu));
    if info.animation_control.is_some() {
        return Err(malformed(
            ImageFormat::Png,
            "expected a standalone still, found animated PNG",
        ));
    }
    let invalid = || malformed(ImageFormat::Png, "invalid PNG raster length");
    let mut bytes = vec![0; reader.output_buffer_size().ok_or_else(invalid)?];
    let frame = reader.next_frame(&mut bytes).map_err(bad)?;
    reader.finish().map_err(bad)?;
    let image = match frame.color_type {
        png::ColorType::Rgba => {
            return Ok((
                RgbaImage::from_raw(w, h, bytes).ok_or_else(invalid)?,
                aspect,
            ));
        }
        png::ColorType::Rgb => {
            DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, bytes).ok_or_else(invalid)?)
        }
        png::ColorType::GrayscaleAlpha => DynamicImage::ImageLumaA8(
            image::GrayAlphaImage::from_raw(w, h, bytes).ok_or_else(invalid)?,
        ),
        png::ColorType::Grayscale => {
            DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, bytes).ok_or_else(invalid)?)
        }
        png::ColorType::Indexed => {
            return Err(malformed(
                ImageFormat::Png,
                "indexed pixels were not expanded",
            ));
        }
    };
    Ok((image.into_rgba8(), aspect))
}

/// Check the primary JPEG through its own EOI, skipping length-delimited metadata (including embedded thumbnails).
/// FFmpeg uses the JFIF horizontal and vertical densities as its sample-aspect numerator and denominator.
pub(super) fn jpeg_aspect(reader: &mut (impl BufRead + Seek)) -> ImageResult<f64> {
    let mut aspect = 1.0;
    loop {
        if reader.skip_until(0xff)? == 0 {
            return Err(malformed(
                ImageFormat::Jpeg,
                "missing JPEG end-of-image marker",
            ));
        }
        let mut marker = [0xff];
        while marker[0] == 0xff {
            reader.read_exact(&mut marker)?;
        }
        match marker[0] {
            0xd9 => break,
            0x00 | 0x01 | 0xd0..=0xd8 => continue,
            _ => {}
        }
        let mut length = [0; 2];
        reader.read_exact(&mut length)?;
        let length = u16::from_be_bytes(length)
            .checked_sub(2)
            .ok_or_else(|| malformed(ImageFormat::Jpeg, "invalid JPEG marker length"))?;
        if marker[0] == 0xe0 && length >= 12 {
            let mut header = [0; 12];
            reader.read_exact(&mut header)?;
            if header.starts_with(b"JFIF\0") {
                let x = u16::from_be_bytes([header[8], header[9]]);
                let y = u16::from_be_bytes([header[10], header[11]]);
                if x != 0 && y != 0 {
                    aspect = f64::from(x) / f64::from(y);
                }
            }
            reader.seek_relative(i64::from(length) - 12)?;
        } else {
            reader.seek_relative(i64::from(length))?;
        }
    }
    reader.rewind()?;
    Ok(aspect)
}

/// Configure strict decoding and use the dimensions in the JPEG header to bound allocations.
fn jpeg_decoder<R: BufRead + Seek>(reader: R) -> zune_jpeg::JpegDecoder<R> {
    let options = zune_core::options::DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(u16::MAX as usize)
        .set_max_height(u16::MAX as usize)
        .jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGBA);
    zune_jpeg::JpegDecoder::new_with_options(reader, options)
}
fn jpeg_error(error: zune_jpeg::errors::DecodeErrors) -> ImageError {
    malformed(ImageFormat::Jpeg, error.to_string())
}
/// Decode a JPEG in encoded coordinates, preserving its JFIF aspect for watermark fitting.
fn jpeg(mut reader: impl BufRead + Seek) -> ImageResult<(RgbaImage, f64)> {
    let aspect = jpeg_aspect(&mut reader)?;
    let mut decoder = jpeg_decoder(reader);
    decoder.decode_headers().map_err(jpeg_error)?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| malformed(ImageFormat::Jpeg, "missing JPEG dimensions"))?;
    let (w, h) = (w as u32, h as u32);
    buffer_limit(w, h, 4)?;
    let bytes = decoder.decode().map_err(jpeg_error)?;
    let pixels = RgbaImage::from_raw(w, h, bytes)
        .ok_or_else(|| malformed(ImageFormat::Jpeg, "incomplete RGBA raster"))?;
    Ok((pixels, aspect))
}

/// Require the selected codec for output verification and decode the entire still.
fn read(
    mut reader: impl BufRead + Seek,
    expected: Option<ImageFormat>,
) -> ImageResult<(RgbaImage, f64)> {
    let format = image::guess_format(reader.fill_buf()?).ok();
    if let Some(required) = expected
        && format != Some(required)
    {
        return Err(malformed(
            required,
            "image signature does not match the requested format",
        ));
    }
    match format {
        Some(ImageFormat::Png) => png(reader),
        Some(ImageFormat::Jpeg) => jpeg(reader),
        Some(ImageFormat::WebP) => {
            let mut header = [0; 8];
            reader.read_exact(&mut header)?;
            let length = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            if reader.seek(SeekFrom::End(0))? < 8 + u64::from(length) {
                return Err(malformed(ImageFormat::WebP, "truncated WebP RIFF payload"));
            }
            reader.rewind()?;
            let mut decoder = image::codecs::webp::WebPDecoder::new(reader)?;
            if decoder.has_animation() {
                return Err(malformed(
                    ImageFormat::WebP,
                    "expected a standalone still, found animated WebP",
                ));
            }
            let (w, h) = decoder.dimensions();
            buffer_limit(w, h, 4)?;
            decoder.set_limits(image::Limits::default())?;
            Ok((DynamicImage::from_decoder(decoder)?.into_rgba8(), 1.0))
        }
        _ => Err(ImageError::Unsupported(
            image::error::UnsupportedError::from_format_and_kind(
                image::error::ImageFormatHint::Unknown,
                image::error::UnsupportedErrorKind::GenericFeature(
                    "expected PNG, JPEG, or WebP content".into(),
                ),
            ),
        )),
    }
}

/// Blocking workers own their inputs through completion, including when the caller drops the future.
pub(super) async fn decode(
    op: &'static str,
    stage: LocalStage,
    index: usize,
    source: ImageInput<'_>,
    expected: Option<ImageFormat>,
) -> Result<(RgbaImage, f64), RathError> {
    match source {
        ImageInput::File(path) => {
            let path = path.to_owned();
            blocking(op, stage, Some(index), move || {
                read(BufReader::new(File::open(path)?), expected)
            })
            .await
        }
        ImageInput::Buffer(bytes) => {
            let bytes = bytes.to_vec();
            blocking(op, stage, Some(index), move || {
                read(Cursor::new(bytes), expected)
            })
            .await
        }
    }
}
/// Verify codec, decodability, and dimensions at the publication boundary.
pub(super) fn verify(
    op: &'static str,
    reader: impl BufRead + Seek,
    format: ImageFormat,
    expected: (u32, u32),
) -> Result<(), RathError> {
    let (pixels, _) =
        read(reader, Some(format)).map_err(|e| failure(op, LocalStage::Verification, None, e))?;
    if pixels.dimensions() != expected {
        return Err(LocalMediaDiagnostic::new(
            LocalStage::Verification,
            LocalIssue::SizeMismatch {
                expected: Canvas::exact(expected.0, expected.1),
                actual: Canvas::exact(pixels.width(), pixels.height()),
            },
        )
        .error(op, "encoded dimensions differ from the requested raster"));
    }
    Ok(())
}

/// Reopen the staged file on the blocking pool so verification checks the bytes that will be linked.
pub(super) async fn verify_file(
    op: &'static str,
    path: &Path,
    format: ImageFormat,
    expected: (u32, u32),
) -> Result<(), RathError> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let file = File::open(path).map_err(|e| io_error(op, LocalStage::Verification, e))?;
        verify(op, BufReader::new(file), format, expected)
    })
    .await
    .map_err(|e| io_error(op, LocalStage::Verification, io::Error::other(e)))?
}

/// Decode a still throughout for the requested image profile.
pub(super) async fn validate(
    op: &'static str,
    path: &Path,
    expected: MediaProfile,
) -> Result<(), RathError> {
    decode(
        op,
        LocalStage::Verification,
        0,
        path.into(),
        (expected == MediaProfile::Png).then_some(ImageFormat::Png),
    )
    .await
    .map(|_| ())
}
