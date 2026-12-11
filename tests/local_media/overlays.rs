use super::*;
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use std::io::Cursor;

fn png(picture: RgbaImage) -> Vec<u8> {
    let mut output = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(picture)
        .write_to(&mut output, ImageFormat::Png)
        .unwrap();
    output.into_inner()
}

/// Every anchor aligns matching points. Relative width is resolved after fitting.
#[tokio::test]
async fn anchors_and_relative_image_size_use_the_final_canvas() {
    let base = png(RgbaImage::new(2, 2));
    let logo = png(RgbaImage::from_pixel(2, 1, Rgba([255, 0, 0, 255])));
    for (anchor, (x, y)) in [
        (Anchor::TopLeft, (0, 0)),
        (Anchor::TopCenter, (6, 0)),
        (Anchor::TopRight, (12, 0)),
        (Anchor::CenterLeft, (0, 3)),
        (Anchor::Center, (6, 3)),
        (Anchor::CenterRight, (12, 3)),
        (Anchor::BottomLeft, (0, 6)),
        (Anchor::BottomCenter, (6, 6)),
        (Anchor::BottomRight, (12, 6)),
    ] {
        let mut out = Vec::new();
        ImageProcessor::new()
            .execute(
                RenderImage::new(&base, &mut out)
                    .with_fit(Canvas::exact(16, 8), Framing::Contain)
                    .with_overlay(
                        Overlay::image(&logo)
                            .at(anchor)
                            .with_width(Size::percent_of_width(25.0)),
                    ),
            )
            .await
            .unwrap();
        let rendered = image::load_from_memory(&out).unwrap().into_rgba8();
        assert_eq!(rendered.dimensions(), (16, 8));
        for (px, py, color) in rendered.enumerate_pixels() {
            let inside = (x..x + 4).contains(&px) && (y..y + 2).contains(&py);
            assert_eq!(color.0, if inside { [255, 0, 0, 255] } else { [0; 4] });
        }
    }
}

/// A styled Hindi title shapes conjuncts, scales with the canvas, and accepts the same font by path or bytes.
#[tokio::test]
async fn hindi_text_shapes_and_scales_with_the_canvas() {
    let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/fonts");
    let font = fonts.join("NotoSansDevanagari.ttf");
    let font_bytes = std::fs::read(&font).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let dst = dir.path().join("title.png");
    let text = "पहला दृश्य";
    let base = png(RgbaImage::new(240, 80));
    let large = png(RgbaImage::new(480, 160));
    let title = Overlay::text(text)
        .at(Anchor::BottomCenter)
        .offset(0, -3)
        .with_font_size(Size::percent_of_height(40.0))
        .with_color([34, 56, 210, 180]);
    let mut bytes = Vec::new();
    ImageProcessor::new()
        .execute(RenderImage::new(&base, &mut bytes).with_overlay(title.clone()))
        .await
        .unwrap();
    let rendered = image::load_from_memory(&bytes).unwrap().into_rgba8();
    let spans = |raster: &RgbaImage| {
        let ink: Vec<_> = raster
            .enumerate_pixels()
            .filter(|(_, _, pixel)| pixel[3] > 0)
            .collect();
        assert!(!ink.is_empty());
        let (l, r) = (
            ink.iter().map(|p| p.0).min().unwrap(),
            ink.iter().map(|p| p.0).max().unwrap(),
        );
        let (t, b) = (
            ink.iter().map(|p| p.1).min().unwrap(),
            ink.iter().map(|p| p.1).max().unwrap(),
        );
        assert!((raster.width() as i64 - 1 - i64::from(l + r)).abs() <= 1);
        assert_eq!(b, raster.height() - 4);
        assert!(
            ink.iter()
                .all(|(_, _, pixel)| pixel[3] <= 180 && pixel[2] > 150)
        );
        (r - l + 1, b - t + 1)
    };
    let (small_w, small_h) = spans(&rendered);
    ImageProcessor::new()
        .execute(
            RenderImage::new(&base, &dst).with_overlay(title.clone().with_font(Font::file(&font))),
        )
        .await
        .unwrap();
    assert_eq!(image::open(dst).unwrap().into_rgba8(), rendered);
    ImageProcessor::new()
        .execute(
            RenderImage::new(&large, &mut bytes)
                .with_overlay(title.with_font(Font::bytes(&font_bytes))),
        )
        .await
        .unwrap();
    let (w, h) = spans(&image::load_from_memory(&bytes).unwrap().into_rgba8());
    assert!((i64::from(w) - 2 * i64::from(small_w)).abs() <= 4);
    assert!((i64::from(h) - 2 * i64::from(small_h)).abs() <= 4);
}

/// Missing glyphs identify the layer and retain the caller's original output.
#[tokio::test]
async fn missing_glyph_keeps_the_destination() {
    let base = png(RgbaImage::new(80, 80));
    let mut output = vec![42];
    let error = ImageProcessor::new()
        .execute(
            RenderImage::new(&base, &mut output)
                .with_overlay(Overlay::text("OK"))
                .with_overlay(Overlay::text("漢")),
        )
        .await
        .unwrap_err();
    assert_eq!(error.local_media().unwrap().input_index, Some(2));
    assert!(error.to_string().contains("missing a glyph"), "{error}");
    assert_eq!(output, [42]);
}

/// Real FFmpeg composites image and text in insertion order across the concat boundary.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn video_overlays_follow_zero_based_output_frames() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("base.mp4");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=192x96:r=24",
                "-frames:v",
                "4",
                "-c:v",
                "libx264",
            ])
            .arg(&clip),
    )
    .await;
    let logo = png(RgbaImage::from_pixel(1, 1, Rgba([0, 255, 0, 255])));
    let cover = png(RgbaImage::from_pixel(1, 1, Rgba([255, 0, 0, 255])));
    let output = dir.path().join("output.mp4");
    let media = MediaProcessorOptions::default().create().await.unwrap();
    fn corner(color: &[u8]) -> Overlay<'_> {
        Overlay::image(color)
            .at(Anchor::BottomRight)
            .offset(-3, -3)
            .with_width(Size::percent_of_short_edge(25.0))
    }
    // Two four-frame clips. Keep the logo visible but replace it on frames 0 and 1.
    media
        .execute(
            AssembleVideo::new([clip.as_path(), clip.as_path()], &output)
                .with_overlay(corner(&logo))
                .with_overlay_during(0..2, corner(&cover))
                .with_overlay_during(
                    3..5,
                    Overlay::text("प्रथम दृश्य")
                        .at(Anchor::TopCenter)
                        .offset(0, 3)
                        .with_font_size(Size::percent_of_height(25.0)),
                ),
        )
        .await
        .unwrap();
    let frames = fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&output)
            .args([
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]),
    )
    .await;
    assert_eq!(frames.len(), 8 * 192 * 96 * 3);
    for (i, frame) in frames.chunks_exact(192 * 96 * 3).enumerate() {
        let pixel = |x: usize, y: usize| &frame[(192 * y + x) * 3..][..3];
        let expected = if i < 2 { 0 } else { 1 };
        assert!(
            pixel(170, 74)[expected] > 190,
            "frame {i}: {:?}",
            pixel(170, 74)
        );
        assert!(pixel(160, 74)[expected] < 30, "relative width on frame {i}");
        let white = frame[..192 * 48 * 3]
            .chunks_exact(3)
            .any(|p| p.iter().all(|&c| c > 185));
        assert_eq!(
            white,
            (3..5).contains(&i),
            "Hindi title visibility on frame {i}"
        );
    }
}

/// Asymmetric pixels prove flip direction, both quarter-turn directions, and anchoring after rotation.
#[tokio::test]
async fn overlay_flips_and_quarter_turns_preserve_pixels() {
    let base = png(RgbaImage::new(8, 7));
    let logo = png(RgbaImage::from_fn(2, 3, |x, y| {
        Rgba([(2 * y + x + 1) as u8, 0, 0, 255])
    }));
    let overlay = Overlay::image(&logo).at(Anchor::BottomRight).offset(-1, -1);
    for (layer, width, height, expected) in [
        (overlay.clone().flip_horizontal(), 2, 3, [2, 1, 4, 3, 6, 5]),
        (overlay.clone().flip_vertical(), 2, 3, [5, 6, 3, 4, 1, 2]),
        (
            overlay.clone().rotate_degrees(90.0),
            3,
            2,
            [5, 3, 1, 6, 4, 2],
        ),
        (
            overlay.clone().rotate_degrees(-90.0),
            3,
            2,
            [2, 4, 6, 1, 3, 5],
        ),
        (
            overlay
                .flip_horizontal()
                .rotate_degrees(450.0)
                .flip_vertical(),
            3,
            2,
            [2, 4, 6, 1, 3, 5],
        ),
    ] {
        let mut out = Vec::new();
        ImageProcessor::new()
            .execute(RenderImage::new(&base, &mut out).with_overlay(layer))
            .await
            .unwrap();
        let rendered = image::load_from_memory(&out).unwrap().into_rgba8();
        let (left, top) = (7 - width, 6 - height);
        for (x, y, pixel) in rendered.enumerate_pixels() {
            let inside = (left..7).contains(&x) && (top..6).contains(&y);
            assert_eq!(
                pixel.0,
                if inside {
                    [expected[((y - top) * width + x - left) as usize], 0, 0, 255]
                } else {
                    [0; 4]
                }
            );
        }
    }
}

/// Shear shifts the expected row or column, and fractional transforms keep transparent edges clean.
#[tokio::test]
async fn overlay_shear_and_fractional_rotation_preserve_alpha() {
    let base = png(RgbaImage::new(24, 24));
    let red = png(RgbaImage::from_pixel(6, 6, Rgba([255, 0, 0, 255])));
    let mut out = Vec::new();
    for (angles, top_left, bottom_right, outside) in [
        ((45.0, 0.0), (1, 0), (10, 5), (10, 0)),
        ((0.0, 45.0), (0, 1), (5, 10), (0, 10)),
    ] {
        ImageProcessor::new()
            .execute(
                RenderImage::new(&base, &mut out)
                    .with_overlay(Overlay::image(&red).shear_degrees(angles.0, angles.1)),
            )
            .await
            .unwrap();
        let moved = image::load_from_memory(&out).unwrap().into_rgba8();
        assert_eq!(moved[top_left], Rgba([255, 0, 0, 255]));
        assert_eq!(moved[bottom_right], Rgba([255, 0, 0, 255]));
        assert_eq!(moved[outside], Rgba([0; 4]));
    }

    let masked = png(RgbaImage::from_fn(8, 8, |x, _| {
        if x < 4 {
            Rgba([255, 0, 0, 255])
        } else {
            Rgba([0, 0, 255, 0])
        }
    }));
    ImageProcessor::new()
        .execute(
            RenderImage::new(&base, &mut out).with_overlay(
                Overlay::image(&masked)
                    .rotate_degrees(45.0)
                    .at(Anchor::BottomRight),
            ),
        )
        .await
        .unwrap();
    let moved = image::load_from_memory(&out).unwrap().into_rgba8();
    assert!(moved.pixels().any(|p| p[3] > 0 && p[3] < 255));
    assert!(moved.pixels().any(|p| p[3] == 255));
    for (x, y, pixel) in moved.enumerate_pixels().filter(|(_, _, p)| p[3] != 0) {
        assert!(x >= 12 && y >= 12);
        assert!(pixel[0] >= 254);
        assert_eq!(pixel[1], 0);
        assert_eq!(pixel[2], 0);
    }
}

/// Invalid angles and oversized output report an indexed diagnostic without replacing the destination.
#[tokio::test]
async fn invalid_overlay_transforms_keep_the_destination() {
    let base = png(RgbaImage::new(24, 24));
    let logo = png(RgbaImage::from_pixel(6, 6, Rgba([255, 0, 0, 255])));
    let layer = Overlay::image(&logo);
    for (bad, issue) in [
        (
            layer.clone().rotate_degrees(f64::NAN),
            LocalIssue::InvalidRequest,
        ),
        (
            layer.clone().shear_degrees(90.0, 0.0),
            LocalIssue::InvalidRequest,
        ),
        (
            layer.clone().shear_degrees(45.0, 45.0),
            LocalIssue::InvalidRequest,
        ),
        (
            layer.clone().shear_degrees(89.99999999, 0.0),
            LocalIssue::OutputLimit,
        ),
    ] {
        let mut out = vec![42];
        let error = ImageProcessor::new()
            .execute(
                RenderImage::new(&base, &mut out)
                    .with_overlay(layer.clone())
                    .with_overlay(bad),
            )
            .await
            .unwrap_err();
        let diagnostic = error.local_media().unwrap();
        assert_eq!(diagnostic.input_index, Some(2));
        assert_eq!(diagnostic.issue, issue);
        assert_eq!(out, [42]);
    }
}

/// Decoded FFmpeg frames preserve the transformed logo's colors, bounds, and visibility.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_video_overlay_applies_flip_shear_and_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("base.mp4");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=96x64:r=24",
                "-frames:v",
                "4",
                "-c:v",
                "libx264",
            ])
            .arg(&clip),
    )
    .await;

    let logo = png(RgbaImage::from_fn(16, 8, |x, _| {
        if x < 8 {
            Rgba([255, 0, 0, 255])
        } else {
            Rgba([0, 255, 0, 255])
        }
    }));
    let layer = Overlay::image(&logo)
        .at(Anchor::BottomRight)
        .offset(-4, -4)
        .rotate_degrees(90.0)
        .shear_degrees(45.0, 0.0)
        .flip_horizontal();
    let output = dir.path().join("output.mp4");
    MediaProcessorOptions::default()
        .create()
        .await
        .unwrap()
        .execute(AssembleVideo::new([clip.as_path()], &output).with_overlay_during(1..3, layer))
        .await
        .unwrap();

    let frames = fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&output)
            .args([
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]),
    )
    .await;
    assert_eq!(frames.len(), 4 * 96 * 64 * 3);
    for (index, frame) in frames.chunks_exact(96 * 64 * 3).enumerate() {
        let pixel = |x: usize, y: usize| &frame[(96 * y + x) * 3..][..3];
        if (1..3).contains(&index) {
            assert!(
                pixel(88, 42)[1] > 190,
                "green at frame {index}: {:?}",
                pixel(88, 42)
            );
            let red = pixel(88, 52);
            assert!(
                red[0] > 150 && red[1] < 65 && red[2] < 65,
                "red at frame {index}: {red:?}"
            );
        } else {
            assert!(frame.iter().all(|&c| c < 20), "frame {index} must be black");
        }
        // The shear leaves this corner of the expanded 8x24 raster transparent.
        assert!(
            pixel(85, 37).iter().all(|&c| c < 35),
            "corner at frame {index}"
        );
        assert!(
            pixel(94, 54).iter().all(|&c| c < 20),
            "right margin at frame {index}"
        );
    }
}
