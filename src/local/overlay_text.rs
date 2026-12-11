//! CPU text shaping and rasterization with an operation-local font database.
use super::{Font, LocalStage, diagnostic::io_error, image::invalid, still_codec};
use crate::RathError;
use cosmic_text::{
    Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap, fontdb,
};
use image::{Pixel, Rgba, RgbaImage};

const LATIN: &[u8] = include_bytes!("../../assets/fonts/NotoSans.ttf");
const DEVANAGARI: &[u8] = include_bytes!("../../assets/fonts/NotoSansDevanagari.ttf");

/// Loads only bundled or explicitly selected fonts and shapes the caller's text.
pub(super) async fn prepare(
    text: &str,
    font: Option<Font<'_>>,
    size: u32,
    rgba: [u8; 4],
    op: &'static str,
    index: usize,
) -> Result<RgbaImage, RathError> {
    if text.trim().is_empty() || text.len() > 65_536 {
        return Err(invalid(
            op,
            "overlay text must contain visible text and fit within 64 KiB",
        )
        .with_local_input_index(index));
    }
    let custom = match font {
        None => None,
        Some(Font::Bytes(bytes)) => Some(bytes.to_vec()),
        Some(Font::File(path)) => Some(tokio::fs::read(path).await.map_err(|err| {
            super::diagnostic::io_error(op, LocalStage::Validation, err)
                .with_local_input_index(index)
        })?),
    };
    let text = text.to_owned();
    tokio::task::spawn_blocking(move || rasterize(&text, custom, size, rgba, op))
        .await
        .map_err(|err| io_error(op, LocalStage::Render, std::io::Error::other(err)))
        .and_then(|result| result)
        .map_err(|err| err.with_local_input_index(index))
}

/// Shapes complete paragraphs, then uses visible glyph bounds for anchoring.
fn rasterize(
    text: &str,
    custom: Option<Vec<u8>>,
    size: u32,
    rgba: [u8; 4],
    op: &'static str,
) -> Result<RgbaImage, RathError> {
    let mut db = fontdb::Database::new();
    match custom {
        Some(bytes) => db.load_font_data(bytes),
        None => {
            db.load_font_source(fontdb::Source::Binary(std::sync::Arc::new(LATIN)));
            db.load_font_source(fontdb::Source::Binary(std::sync::Arc::new(DEVANAGARI)));
            db.set_sans_serif_family("Noto Sans");
        }
    }
    let family = db
        .faces()
        .next()
        .and_then(|face| face.families.first())
        .map(|(name, _)| name.clone())
        .ok_or_else(|| invalid(op, "cannot read the selected overlay font"))?;
    let mut fonts = FontSystem::new_with_locale_and_db("en-US".into(), db);
    let mut buffer = Buffer::new(&mut fonts, Metrics::new(size as f32, size as f32 * 1.4));
    buffer.set_wrap(Wrap::None);
    buffer.set_text(
        text,
        &Attrs::new().family(Family::Name(&family)),
        Shaping::Advanced,
        None,
    );
    buffer.shape_until_scroll(&mut fonts, false);
    for run in buffer.layout_runs() {
        if let Some(glyph) = run.glyphs.iter().find(|glyph| glyph.glyph_id == 0) {
            return Err(invalid(
                op,
                &format!(
                    "overlay font is missing a glyph at bytes {}..{} of line {}",
                    glyph.start,
                    glyph.end,
                    run.line_i + 1
                ),
            ));
        }
        if run.line_w > 8192.0 || run.line_y > 8192.0 {
            return Err(invalid(
                op,
                "overlay text exceeds the 8192-pixel layout limit",
            ));
        }
    }

    let mut cache = SwashCache::new();
    let color = Color::rgb(rgba[0], rgba[1], rgba[2]);
    let (mut left, mut top, mut right, mut bottom) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    buffer.draw(&mut fonts, &mut cache, color, |x, y, _, _, pixel| {
        if pixel.a() != 0 {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
    });
    if left > right {
        return Err(invalid(op, "overlay text has no visible glyphs"));
    }
    let (w, h) = ((right - left + 1) as u32, (bottom - top + 1) as u32);
    still_codec::buffer_limit(w, h, 4)
        .map_err(|err| still_codec::failure(op, LocalStage::Render, None, err))?;
    let mut pixels = RgbaImage::new(w, h);
    buffer.draw(&mut fonts, &mut cache, color, |x, y, _, _, pixel| {
        if pixel.a() != 0 {
            pixels
                .get_pixel_mut((x - left) as u32, (y - top) as u32)
                .blend(&Rgba([pixel.r(), pixel.g(), pixel.b(), pixel.a()]));
        }
    });
    if rgba[3] != 255 {
        for pixel in pixels.pixels_mut() {
            pixel[3] = ((u16::from(pixel[3]) * u16::from(rgba[3]) + 127) / 255) as u8;
        }
    }
    Ok(pixels)
}
