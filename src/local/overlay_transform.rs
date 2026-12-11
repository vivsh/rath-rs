//! CPU transforms of a single, sized overlay raster.
use super::still_codec::buffer_limit;
use image::{
    ImageError, ImageResult, Rgba, RgbaImage,
    error::{LimitError, LimitErrorKind},
    imageops,
};

/// Options owned by the overlay request. Geometry is computed from the sized raster.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Transform {
    pub rotation: f64,
    pub shear: (f64, f64),
    pub horizontal_flip: bool,
    pub vertical_flip: bool,
}

impl Transform {
    /// Rejects undefined shears and transforms whose inverse would be numerically unstable.
    pub(super) fn validate(self) -> Result<(), &'static str> {
        if !self.rotation.is_finite() {
            return Err("overlay rotation must be finite");
        }
        if ![self.shear.0, self.shear.1]
            .into_iter()
            .all(|angle| angle.is_finite() && angle.abs() < 90.0)
        {
            return Err(
                "overlay shear angles must be finite and strictly between -90 and 90 degrees",
            );
        }
        let (sx, sy) = self.slopes();
        if (1.0 - sx * sy).abs() <= 1e-6 {
            return Err("overlay shear must keep both axes distinct");
        }
        Ok(())
    }

    pub(super) fn is_identity(self) -> bool {
        self.rotation.rem_euclid(360.0) == 0.0
            && self.shear == (0.0, 0.0)
            && !self.horizontal_flip
            && !self.vertical_flip
    }

    fn slopes(self) -> (f64, f64) {
        (
            self.shear.0.to_radians().tan(),
            self.shear.1.to_radians().tan(),
        )
    }

    /// Flips first, then applies shear and clockwise rotation around the raster center.
    pub(super) fn apply(self, mut pixels: RgbaImage) -> ImageResult<RgbaImage> {
        if self.horizontal_flip {
            imageops::flip_horizontal_in_place(&mut pixels);
        }
        if self.vertical_flip {
            imageops::flip_vertical_in_place(&mut pixels);
        }
        let angle = self.rotation.rem_euclid(360.0);
        if self.shear == (0.0, 0.0) {
            match angle {
                0.0 => return Ok(pixels),
                90.0 => return Ok(imageops::rotate90(&pixels)),
                180.0 => {
                    imageops::rotate180_in_place(&mut pixels);
                    return Ok(pixels);
                }
                270.0 => return Ok(imageops::rotate270(&pixels)),
                _ => {}
            }
        }
        let (sin, cos) = match angle {
            0.0 => (0.0, 1.0),
            90.0 => (1.0, 0.0),
            180.0 => (0.0, -1.0),
            270.0 => (-1.0, 0.0),
            _ => angle.to_radians().sin_cos(),
        };
        let (sx, sy) = self.slopes();
        resample(
            &pixels,
            [
                cos - sin * sy,
                cos * sx - sin,
                sin + cos * sy,
                sin * sx + cos,
            ],
        )
    }
}

/// Fits the transformed pixel edges, then maps output pixel centers back into the source.
fn resample(pixels: &RgbaImage, [a, b, c, d]: [f64; 4]) -> ImageResult<RgbaImage> {
    let (w, h) = (f64::from(pixels.width()), f64::from(pixels.height()));
    let out_w = (a.abs() * w + b.abs() * h).ceil();
    let out_h = (c.abs() * w + d.abs() * h).ceil();
    if out_w > f64::from(u32::MAX) || out_h > f64::from(u32::MAX) {
        return Err(ImageError::Limits(LimitError::from_kind(
            LimitErrorKind::DimensionError,
        )));
    }
    buffer_limit(out_w as u32, out_h as u32, 4)?;
    let determinant = a * d - b * c;
    Ok(RgbaImage::from_fn(out_w as u32, out_h as u32, |x, y| {
        let x = f64::from(x) + 0.5 - out_w / 2.0;
        let y = f64::from(y) + 0.5 - out_h / 2.0;
        let sx = (d * x - b * y) / determinant + (w - 1.0) / 2.0;
        let sy = (a * y - c * x) / determinant + (h - 1.0) / 2.0;
        bilinear(pixels, sx, sy)
    }))
}

/// Interpolates premultiplied colors so completely transparent pixels contribute no RGB.
fn bilinear(pixels: &RgbaImage, x: f64, y: f64) -> Rgba<u8> {
    if x <= -1.0 || y <= -1.0 || x >= f64::from(pixels.width()) || y >= f64::from(pixels.height()) {
        return Rgba([0; 4]);
    }
    let (left, top) = (x.floor(), y.floor());
    let (fx, fy) = (x - left, y - top);
    let mut rgb = [0.0; 3];
    let mut alpha = 0.0;
    for (py, wy) in [(top, 1.0 - fy), (top + 1.0, fy)] {
        for (px, wx) in [(left, 1.0 - fx), (left + 1.0, fx)] {
            if px >= 0.0
                && py >= 0.0
                && let Some(pixel) = pixels.get_pixel_checked(px as u32, py as u32)
            {
                let weight = f64::from(pixel[3]) * wx * wy;
                alpha += weight;
                for (sum, &channel) in rgb.iter_mut().zip(&pixel.0[..3]) {
                    *sum += f64::from(channel) * weight;
                }
            }
        }
    }
    let opacity = alpha.round() as u8;
    if opacity == 0 {
        return Rgba([0; 4]);
    }
    let [r, g, b] = rgb.map(|sum| (sum / alpha).round() as u8);
    Rgba([r, g, b, opacity])
}
