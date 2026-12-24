//! Standalone still geometry and PNG rendering. All pixel buffers belong to one execution.
use super::{
    Fit, Framing, ImageEncoding, ImageInput, ImageOutput, MediaProcessor, Rect, RenderImage,
    diagnostic::*,
    image::{invalid, size},
    overlay, still_codec as codec, tools,
};
use crate::RathError;
use image::{ImageEncoder, ImageResult, Rgba, RgbaImage, imageops};
use std::{
    fs::File,
    io::{BufWriter, Cursor, Write},
};

const OP: &str = "render_image";

/// Check crop edges using subtraction so extreme caller-supplied coordinates cannot wrap.
pub(crate) fn checked_crop(
    op: &'static str,
    crop: &Rect,
    (w, h): (u32, u32),
) -> Result<(), RathError> {
    if crop.width == 0
        || crop.height == 0
        || crop.width > w
        || crop.height > h
        || crop.x > w - crop.width
        || crop.y > h - crop.height
    {
        return Err(invalid(op, "crop must fit inside the original raster"));
    }
    Ok(())
}

/// Fit a display aspect into two positive bounds, rounding to the nearest pixel.
pub(crate) fn contained(aspect: f64, w: u32, h: u32) -> (u32, u32) {
    let width = (f64::from(h) * aspect).round().clamp(1., f64::from(w));
    let height = (f64::from(w) / aspect).round().clamp(1., f64::from(h));
    (width as u32, height as u32)
}

/// Resample in premultiplied alpha so invisible RGB cannot bleed into visible edges.
pub(crate) fn resize(src: RgbaImage, w: u32, h: u32) -> ImageResult<RgbaImage> {
    resize_with_filter(src, w, h, imageops::FilterType::CatmullRom)
}

pub(crate) fn resize_with_filter(
    src: RgbaImage,
    w: u32,
    h: u32,
    filter: imageops::FilterType,
) -> ImageResult<RgbaImage> {
    if src.dimensions() == (w, h) {
        return Ok(src);
    }
    codec::buffer_limit(w, h, 4)?;
    codec::buffer_limit(src.width(), h, 16)?;
    if src.pixels().all(|p| p[3] == 255) {
        return Ok(imageops::resize(&src, w, h, filter));
    }
    codec::buffer_limit(src.width(), src.height(), 16)?;
    codec::buffer_limit(w, h, 16)?;
    let premultiplied = image::Rgba32FImage::from_fn(src.width(), src.height(), |x, y| {
        let p = src.get_pixel(x, y);
        let a = f32::from(p[3]) / 255.;
        Rgba([
            f32::from(p[0]) / 255. * a,
            f32::from(p[1]) / 255. * a,
            f32::from(p[2]) / 255. * a,
            a,
        ])
    });
    let scaled = imageops::resize(&premultiplied, w, h, filter);
    Ok(RgbaImage::from_fn(w, h, |x, y| {
        let p = scaled.get_pixel(x, y);
        let a = (p[3] * 255.).round() as u8;
        if a == 0 {
            return Rgba([0; 4]);
        }
        let channel = |n: f32| (n / p[3] * 255.).round() as u8;
        Rgba([channel(p[0]), channel(p[1]), channel(p[2]), a])
    }))
}

/// Center the entire source in transparent padding, or center-crop before scaling to fill.
fn fit(src: RgbaImage, w: u32, h: u32, framing: Framing) -> ImageResult<RgbaImage> {
    let (sw, sh) = src.dimensions();
    match framing {
        Framing::Contain => {
            let (pw, ph) = contained(f64::from(sw) / f64::from(sh), w, h);
            let picture = resize(src, pw, ph)?;
            if (pw, ph) == (w, h) {
                return Ok(picture);
            }
            let mut canvas = RgbaImage::new(w, h);
            imageops::replace(
                &mut canvas,
                &picture,
                i64::from((w - pw) / 2),
                i64::from((h - ph) / 2),
            );
            Ok(canvas)
        }
        Framing::Cover => {
            let aspect = f64::from(w) / f64::from(h);
            let cw = (f64::from(sh) * aspect)
                .clamp(1., f64::from(sw))
                .round_ties_even() as u32;
            let ch = (f64::from(sw) / aspect)
                .clamp(1., f64::from(sh))
                .round_ties_even() as u32;
            let cropped = if (cw, ch) == (sw, sh) {
                src
            } else {
                let center = |space| (f64::from(space) / 2.).round_ties_even() as u32;
                imageops::crop_imm(&src, center(sw - cw), center(sh - ch), cw, ch).to_image()
            };
            resize(cropped, w, h)
        }
    }
}

pub(super) fn validate_encoding(
    op: &'static str,
    encoding: ImageEncoding,
) -> Result<(), RathError> {
    if let ImageEncoding::Jpeg { quality } = encoding
        && !(1..=100).contains(&quality)
    {
        return Err(invalid(op, "JPEG quality must be from 1 through 100"));
    }
    Ok(())
}

/// Decodes the original raster, using the media processor's SOF3 fallback when available.
pub(super) async fn decode_source(
    processor: Option<&MediaProcessor>,
    input: ImageInput<'_>,
    op: &'static str,
) -> Result<RgbaImage, RathError> {
    let staged = match processor {
        Some(processor) => super::lossless_jpeg::normalize(processor, input, 0).await?,
        None => None,
    };
    let input = staged.as_ref().map_or(input, |(_, path)| path.into());
    codec::decode(op, LocalStage::Validation, 0, input, None)
        .await
        .map(|(pixels, _)| pixels)
}

/// Decode inputs, check source-dependent constraints, and verify the staged output before publication.
pub(super) async fn render(
    processor: Option<&MediaProcessor>,
    req: RenderImage<'_>,
) -> Result<(), RathError> {
    validate_encoding(OP, req.encoding)?;
    let src = decode_source(processor, req.input, OP).await?;
    let mut expected = src.dimensions();
    if let Some(c) = &req.crop {
        checked_crop(OP, c, expected)?;
        expected = (c.width, c.height);
    }
    if let Some(Fit { canvas, .. }) = req.fit {
        expected = size(canvas, false, OP)?;
    }
    let (w, h) = expected;
    let mut picture = codec::blocking(OP, LocalStage::Render, None, move || {
        let mut picture = match req.crop {
            Some(c) => imageops::crop_imm(&src, c.x, c.y, c.width, c.height).to_image(),
            None => src,
        };
        if let Some(f) = req.fit {
            picture = fit(picture, w, h, f.framing)?;
        }
        Ok(picture)
    })
    .await?;
    for (index, layer) in req.overlays.into_iter().enumerate() {
        let input_index = index + 1;
        let layer = overlay::prepare(processor, layer, expected, OP, input_index).await?;
        picture = codec::blocking(OP, LocalStage::Render, Some(input_index), move || {
            imageops::overlay(&mut picture, &layer.pixels, layer.x, layer.y);
            Ok(picture)
        })
        .await?;
    }
    publish(OP, req.output, req.encoding, picture, expected).await
}

/// Encode the finished pixels, flattening transparency onto white for JPEG.
fn encode(
    writer: impl Write,
    pixels: RgbaImage,
    encoding: ImageEncoding,
) -> ImageResult<image::ImageFormat> {
    let (w, h) = pixels.dimensions();
    match encoding {
        ImageEncoding::Png => {
            image::codecs::png::PngEncoder::new(writer).write_image(
                pixels.as_raw(),
                w,
                h,
                image::ExtendedColorType::Rgba8,
            )?;
            Ok(image::ImageFormat::Png)
        }
        ImageEncoding::WebP => {
            image::codecs::webp::WebPEncoder::new_lossless(writer).write_image(
                pixels.as_raw(),
                w,
                h,
                image::ExtendedColorType::Rgba8,
            )?;
            Ok(image::ImageFormat::WebP)
        }
        ImageEncoding::Jpeg { quality } => {
            let rgb = image::RgbImage::from_fn(w, h, |x, y| {
                let p = pixels.get_pixel(x, y);
                let alpha = u32::from(p[3]);
                let flatten =
                    |v: u8| ((u32::from(v) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
                image::Rgb([flatten(p[0]), flatten(p[1]), flatten(p[2])])
            });
            image::codecs::jpeg::JpegEncoder::new_with_quality(writer, quality).write_image(
                rgb.as_raw(),
                w,
                h,
                image::ExtendedColorType::Rgb8,
            )?;
            Ok(image::ImageFormat::Jpeg)
        }
    }
}

/// Verify the actual staged bytes before the hard link or the caller's vector replacement.
pub(super) async fn publish(
    op: &'static str,
    output: ImageOutput<'_>,
    encoding: ImageEncoding,
    picture: RgbaImage,
    expected: (u32, u32),
) -> Result<(), RathError> {
    match output {
        ImageOutput::File(path) => {
            tools::render(op, path, async move |staged| {
                let target = staged.to_owned();
                let format = codec::blocking(op, LocalStage::Render, None, move || {
                    let mut writer = BufWriter::new(File::create_new(target)?);
                    let format = encode(&mut writer, picture, encoding)?;
                    writer.flush()?;
                    Ok(format)
                })
                .await?;
                codec::verify_file(op, staged, format, expected).await
            })
            .await
        }
        ImageOutput::Buffer(target) => {
            let (bytes, format) = codec::blocking(op, LocalStage::Render, None, move || {
                let mut bytes = Vec::new();
                let format = encode(&mut bytes, picture, encoding)?;
                Ok((bytes, format))
            })
            .await?;
            let verified = tokio::task::spawn_blocking(move || {
                codec::verify(op, Cursor::new(&bytes), format, expected)?;
                Ok(bytes)
            })
            .await
            .map_err(|e| io_error(op, LocalStage::Verification, std::io::Error::other(e)))?;
            *target = verified?;
            Ok(())
        }
    }
}
