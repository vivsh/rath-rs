//! Shared geometry and raster preparation for still-image and video overlays.
use super::{
    ImageInput, LocalStage, MediaProcessor, overlay_transform::Transform, still, still_codec,
};
use crate::RathError;
use image::RgbaImage;
use std::{fmt, path::Path};

/// A point shared by the output canvas and the overlay bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Anchor {
    /// Upper left.
    #[default]
    TopLeft,
    /// Middle of the upper edge.
    TopCenter,
    /// Upper right.
    TopRight,
    /// Middle of the left edge.
    CenterLeft,
    /// Center of both axes.
    Center,
    /// Middle of the right edge.
    CenterRight,
    /// Lower left.
    BottomLeft,
    /// Middle of the lower edge.
    BottomCenter,
    /// Lower right.
    BottomRight,
}

impl Anchor {
    /// Aligns the same point of the layer and canvas, rounding centering toward the upper left.
    fn position(self, (w, h): (u32, u32), (lw, lh): (u32, u32)) -> (i64, i64) {
        use Anchor::*;
        let x = i64::from(w) - i64::from(lw);
        let y = i64::from(h) - i64::from(lh);
        match self {
            TopLeft => (0, 0),
            TopCenter => (x.div_euclid(2), 0),
            TopRight => (x, 0),
            CenterLeft => (0, y.div_euclid(2)),
            Center => (x.div_euclid(2), y.div_euclid(2)),
            CenterRight => (x, y.div_euclid(2)),
            BottomLeft => (0, y),
            BottomCenter => (x.div_euclid(2), y),
            BottomRight => (x, y),
        }
    }
}

/// Size in output pixels or a percentage of the final canvas.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Size {
    /// Exact pixel count.
    Pixels(u32),
    /// Percentage of the canvas width.
    WidthPercent(f32),
    /// Percentage of the canvas height.
    HeightPercent(f32),
    /// Percentage of the shorter canvas edge.
    ShortEdgePercent(f32),
}

impl Size {
    /// Sets an absolute size in pixels.
    pub fn pixels(value: u32) -> Self {
        Self::Pixels(value)
    }

    /// Sets a size relative to the output width. For example, 12 means 12 percent.
    pub fn percent_of_width(value: f32) -> Self {
        Self::WidthPercent(value)
    }

    /// Sets a size relative to the output height.
    pub fn percent_of_height(value: f32) -> Self {
        Self::HeightPercent(value)
    }

    /// Sets a size relative to the shorter of the output's two sides.
    pub fn percent_of_short_edge(value: f32) -> Self {
        Self::ShortEdgePercent(value)
    }

    fn resolve(self, (w, h): (u32, u32)) -> Option<u32> {
        let pct = |axis, percent| f64::from(axis) * f64::from(percent) / 100.0;
        let pixels = match self {
            Self::Pixels(px) => f64::from(px),
            Self::WidthPercent(p) => pct(w, p),
            Self::HeightPercent(p) => pct(h, p),
            Self::ShortEdgePercent(p) => pct(w.min(h), p),
        };
        (pixels > 0.0 && pixels <= 4096.0).then(|| pixels.round().max(1.0) as u32)
    }
}

/// Caller-supplied OpenType or TrueType font for a text overlay.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Font<'a> {
    /// Read the local font file during execution.
    File(&'a Path),
    /// Borrow encoded font bytes through execution.
    Bytes(&'a [u8]),
}

impl fmt::Debug for Font<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Bytes(bytes) => f.debug_struct("Bytes").field("len", &bytes.len()).finish(),
        }
    }
}

impl<'a> Font<'a> {
    /// Selects a local OpenType or TrueType file.
    pub fn file(path: &'a Path) -> Self {
        Self::File(path)
    }

    /// Selects encoded OpenType or TrueType bytes.
    pub fn bytes(bytes: &'a [u8]) -> Self {
        Self::Bytes(bytes)
    }
}

#[derive(Clone, Debug)]
enum Content<'a> {
    Image(ImageInput<'a>),
    Text(&'a str),
}

/// One ordered image or text layer. Starts at the top left at full opacity.
#[derive(Clone, Debug)]
pub struct Overlay<'a> {
    content: Content<'a>,
    anchor: Anchor,
    offset: (i32, i32),
    opacity: f32,
    width: Option<Size>,
    font: Option<Font<'a>>,
    font_size: Option<Size>,
    color: Option<[u8; 4]>,
    transform: Transform,
}

impl<'a> Overlay<'a> {
    fn new(content: Content<'a>) -> Self {
        Self {
            content,
            anchor: Anchor::TopLeft,
            offset: (0, 0),
            opacity: 1.0,
            width: None,
            font: None,
            font_size: None,
            color: None,
            transform: Transform::default(),
        }
    }

    /// Adds a still image from a file or encoded bytes. Uses its display size by default.
    pub fn image(input: impl Into<ImageInput<'a>>) -> Self {
        Self::new(Content::Image(input.into()))
    }

    /// Adds text using the bundled Noto Sans fonts, white, at 32 pixels by default.
    /// Explicit line breaks create multiple lines.
    pub fn text(text: &'a str) -> Self {
        Self::new(Content::Text(text))
    }

    /// Aligns the matching points of the transformed layer bounds and final output canvas.
    pub fn at(mut self, anchor: Anchor) -> Self {
        self.anchor = anchor;
        self
    }

    /// Offsets from the anchor in pixels. Positive values move right and down.
    /// The output clips pixels beyond the canvas.
    pub fn offset(mut self, x: i32, y: i32) -> Self {
        self.offset = (x, y);
        self
    }

    /// Multiplies the alpha of this layer by a value from zero to one.
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Rotates the sized layer around its center, after flips and shear.
    /// Angles must be finite. Positive degrees turn clockwise.
    pub fn rotate_degrees(mut self, degrees: f64) -> Self {
        self.transform.rotation = degrees;
        self
    }

    /// Mirrors the sized layer left to right before shear and rotation.
    pub fn flip_horizontal(mut self) -> Self {
        self.transform.horizontal_flip = true;
        self
    }

    /// Mirrors the sized layer top to bottom before shear and rotation.
    pub fn flip_vertical(mut self) -> Self {
        self.transform.vertical_flip = true;
        self
    }

    /// Shears the sized layer around its center after flips and before rotation.
    /// Positive horizontal shear shifts the lower edge to the right. Positive vertical shear
    /// moves the right edge down. Each angle must be strictly between -90 and 90
    /// degrees, and the combination must keep both axes distinct.
    pub fn shear_degrees(mut self, horizontal: f64, vertical: f64) -> Self {
        self.transform.shear = (horizontal, vertical);
        self
    }

    /// Sets the image width while preserving display aspect. Valid for image overlays.
    pub fn with_width(mut self, width: Size) -> Self {
        self.width = Some(width);
        self
    }

    /// Selects a font for text. The selected font must cover the supplied text.
    pub fn with_font(mut self, font: Font<'a>) -> Self {
        self.font = Some(font);
        self
    }

    /// Sets the text font size, relative to the final output canvas if requested.
    pub fn with_font_size(mut self, size: Size) -> Self {
        self.font_size = Some(size);
        self
    }

    /// Sets text color as red, green, blue, and alpha bytes.
    pub fn with_color(mut self, rgba: [u8; 4]) -> Self {
        self.color = Some(rgba);
        self
    }
}

/// A raster and its top-left offset in output pixels, owned for one render.
pub(super) struct PreparedOverlay {
    pub pixels: RgbaImage,
    pub x: i64,
    pub y: i64,
}

/// Decodes or rasterizes one overlay using shared rules for both processors.
pub(super) async fn prepare(
    processor: Option<&MediaProcessor>,
    overlay: Overlay<'_>,
    canvas: (u32, u32),
    op: &'static str,
    index: usize,
) -> Result<PreparedOverlay, RathError> {
    let invalid = |reason: &str| super::image::invalid(op, reason).with_local_input_index(index);
    if !(0.0..=1.0).contains(&overlay.opacity) {
        return Err(invalid("overlay opacity must be between zero and one"));
    }
    let transform = overlay.transform;
    transform.validate().map_err(invalid)?;
    let pixels = match overlay.content {
        Content::Image(input) => {
            if overlay.font.is_some() || overlay.font_size.is_some() || overlay.color.is_some() {
                return Err(invalid("font and text color require a text overlay"));
            }
            let width = overlay
                .width
                .map(|width| {
                    width
                        .resolve(canvas)
                        .ok_or_else(|| invalid("overlay width must resolve to 1–4096 pixels"))
                })
                .transpose()?;
            prepare_image(processor, input, width, op, index).await?
        }
        Content::Text(text) => {
            if overlay.width.is_some() {
                return Err(invalid("overlay width requires an image overlay"));
            }
            let size = overlay
                .font_size
                .unwrap_or(Size::Pixels(32))
                .resolve(canvas)
                .ok_or_else(|| invalid("font size must resolve to 1–4096 pixels"))?;
            super::overlay_text::prepare(
                text,
                overlay.font,
                size,
                overlay.color.unwrap_or([255; 4]),
                op,
                index,
            )
            .await?
        }
    };
    let opacity = overlay.opacity;
    let pixels = if transform.is_identity() && opacity == 1.0 {
        pixels
    } else {
        still_codec::blocking(op, LocalStage::Render, Some(index), move || {
            let mut pixels = transform.apply(pixels)?;
            if opacity != 1.0 {
                for pixel in pixels.pixels_mut() {
                    pixel[3] = (f32::from(pixel[3]) * opacity).round() as u8;
                }
            }
            Ok(pixels)
        })
        .await?
    };
    let (x, y) = overlay.anchor.position(canvas, pixels.dimensions());
    let x =
        (x + i64::from(overlay.offset.0)).clamp(-i64::from(pixels.width()), i64::from(canvas.0));
    let y =
        (y + i64::from(overlay.offset.1)).clamp(-i64::from(pixels.height()), i64::from(canvas.1));
    Ok(PreparedOverlay { pixels, x, y })
}

/// Preserves display aspect for square-pixel output and uses the media processor's JPEG fallback.
async fn prepare_image(
    processor: Option<&MediaProcessor>,
    input: ImageInput<'_>,
    width: Option<u32>,
    op: &'static str,
    index: usize,
) -> Result<RgbaImage, RathError> {
    let staged = match processor {
        Some(processor) => super::lossless_jpeg::normalize(processor, input, index).await?,
        None => None,
    };
    let input = staged.as_ref().map_or(input, |(_, path)| path.into());
    let (pixels, sar) = still_codec::decode(op, LocalStage::Validation, index, input, None).await?;
    still_codec::blocking(op, LocalStage::Render, Some(index), move || {
        let display_width = (f64::from(pixels.width()) * sar).trunc().max(1.0);
        let w = width.map_or(display_width, f64::from);
        let h = (f64::from(pixels.height()) * w / display_width)
            .round()
            .max(1.0);
        if w > f64::from(u32::MAX) || h > f64::from(u32::MAX) {
            return Err(image::ImageError::Limits(
                image::error::LimitError::from_kind(image::error::LimitErrorKind::DimensionError),
            ));
        }
        still::resize(pixels, w as u32, h as u32)
    })
    .await
}
