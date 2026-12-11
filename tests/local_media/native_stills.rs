use super::*;
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use std::io::Cursor;

/// Create an encoded fixture in memory without any external executable.
fn png(pixels: RgbaImage) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(pixels)
        .write_to(&mut bytes, ImageFormat::Png)
        .unwrap();
    bytes.into_inner()
}

/// Run all file/buffer combinations and conversion through the public processor with PATH empty.
#[test]
fn image_processing_without_executables() {
    let exe = std::env::current_exe().unwrap();
    let result = std::process::Command::new(exe)
        .args(["--exact", "native_stills::image_only_child", "--ignored"])
        .env("PATH", "")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

/// Invoked in a child process so other concurrently running tests retain their own PATH.
#[tokio::test]
#[ignore = "run in a child process with an empty PATH"]
async fn image_only_child() {
    let dir = tempfile::tempdir().unwrap();
    let processor = ImageProcessor::new();
    let base = png(RgbaImage::from_fn(12, 8, |x, y| {
        Rgba([x as u8, y as u8, 100, (x * 20) as u8])
    }));
    let mut title = Vec::new();
    processor
        .execute(
            RenderImage::new(&base, &mut title)
                .with_fit(Canvas::exact(240, 80), Framing::Contain)
                .with_overlay(Overlay::text("Scene 1 — पहला दृश्य")),
        )
        .await
        .unwrap();
    assert!(
        image::load_from_memory(&title)
            .unwrap()
            .into_rgba8()
            .pixels()
            .any(|p| *p == Rgba([255; 4]))
    );
    let preview = dir.path().join("thumbnail.webp");
    processor
        .execute(ImageThumbnail::new(&base, &preview, 6, 6).with_encoding(ImageEncoding::WebP))
        .await
        .unwrap();
    let saved = std::fs::read(&preview).unwrap();
    assert_eq!(image::guess_format(&saved).unwrap(), ImageFormat::WebP);
    assert_eq!(
        image::load_from_memory(&saved)
            .unwrap()
            .into_rgba8()
            .dimensions(),
        (6, 4)
    );
    let mut small = Vec::new();
    processor
        .execute(ImageThumbnail::new(&preview, &mut small, 80, 60))
        .await
        .unwrap();
    assert_eq!(
        image::load_from_memory(&small).unwrap().into_rgba8(),
        image::load_from_memory(&saved).unwrap().into_rgba8()
    );
    let error = processor
        .execute(ImageThumbnail::new(&base, &preview, 2, 2))
        .await
        .unwrap_err();
    assert_eq!(error.operation(), Some("image_thumbnail"));
    assert_eq!(error.local_media().unwrap().issue, LocalIssue::TargetExists);
    assert_eq!(std::fs::read(preview).unwrap(), saved);
    let cropped = dir.path().join("opaque-file");
    processor
        .execute(RenderImage::new(&base, &cropped).with_crop(CropRect::new(2, 1, 4, 3)))
        .await
        .unwrap();
    let rgba = image::load_from_memory(&std::fs::read(&cropped).unwrap())
        .unwrap()
        .into_rgba8();
    assert_eq!(rgba.dimensions(), (4, 3));
    for (x, y, p) in rgba.enumerate_pixels() {
        assert_eq!(
            p.0,
            [(x + 2) as u8, (y + 1) as u8, 100, ((x + 2) * 20) as u8]
        );
    }
    let mut webp = vec![13];
    processor
        .execute(RenderImage::new(&cropped, &mut webp).with_encoding(ImageEncoding::WebP))
        .await
        .unwrap();
    assert_eq!(image::guess_format(&webp).unwrap(), ImageFormat::WebP);
    assert_eq!(image::load_from_memory(&webp).unwrap().into_rgba8(), rgba);
    let mut jpeg = Vec::new();
    processor
        .execute(
            RenderImage::new(&webp, &mut jpeg).with_encoding(ImageEncoding::Jpeg { quality: 100 }),
        )
        .await
        .unwrap();
    let named = dir.path().join("source.jpg");
    std::fs::write(&named, &jpeg).unwrap();
    processor
        .execute(ValidateMedia::new(&named, MediaProfile::Image))
        .await
        .unwrap();
    let info = processor.execute(ProbeMedia::new(&named)).await.unwrap();
    let picture = info.picture().unwrap();
    assert_eq!(picture.canvas, Some(Canvas::exact(4, 3)));
    assert_eq!(picture.codec, "mjpeg");
    let dest = dir.path().join("result.jpg");
    processor
        .execute(RenderImage::new(&named, &dest))
        .await
        .unwrap();
    processor
        .execute(ValidateMedia::new(&dest, MediaProfile::Png))
        .await
        .unwrap();
    assert_eq!(
        image::guess_format(&std::fs::read(dest).unwrap()).unwrap(),
        ImageFormat::Png
    );
}

/// Crop/fitting order, transparent contain, center cover, premultiplied edges and all watermark anchors are observable in pixels.
#[tokio::test]
async fn native_geometry_and_alpha() {
    let processor = ImageProcessor::new();
    let source = png(RgbaImage::from_fn(6, 2, |x, _| {
        Rgba([x as u8, 30, 40, 255])
    }));
    let mut bytes = Vec::new();
    processor
        .execute(
            RenderImage::new(&source, &mut bytes)
                .with_crop(CropRect::new(1, 0, 4, 2))
                .with_fit(Canvas::exact(4, 4), Framing::Contain),
        )
        .await
        .unwrap();
    let actual = image::load_from_memory(&bytes).unwrap().into_rgba8();
    for (x, y, p) in actual.enumerate_pixels() {
        assert_eq!(
            p.0,
            if y == 0 || y == 3 {
                [0; 4]
            } else {
                [(x + 1) as u8, 30, 40, 255]
            }
        );
    }
    processor
        .execute(
            RenderImage::new(&source, &mut bytes).with_fit(Canvas::exact(2, 2), Framing::Cover),
        )
        .await
        .unwrap();
    let actual = image::load_from_memory(&bytes).unwrap().into_rgba8();
    for (x, _, p) in actual.enumerate_pixels() {
        assert_eq!(p[0], (x + 2) as u8);
    }
    let odd = png(RgbaImage::from_fn(5, 2, |x, _| Rgba([x as u8, 0, 0, 255])));
    processor
        .execute(RenderImage::new(&odd, &mut bytes).with_fit(Canvas::exact(2, 2), Framing::Cover))
        .await
        .unwrap();
    let centered = image::load_from_memory(&bytes).unwrap().into_rgba8();
    assert_eq!(centered.get_pixel(0, 0)[0], 2);
    let edge = png(RgbaImage::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgba([255, 0, 0, 255])
        } else {
            Rgba([0, 0, 255, 0])
        }
    }));
    processor
        .execute(RenderImage::new(&edge, &mut bytes).with_fit(Canvas::exact(8, 4), Framing::Cover))
        .await
        .unwrap();
    let edge = image::load_from_memory(&bytes).unwrap().into_rgba8();
    assert!(edge.pixels().any(|p| p[3] > 0 && p[3] < 255));
    for p in edge.pixels().filter(|p| p[3] > 0) {
        assert_eq!(p[2], 0);
    }
    let clear = png(RgbaImage::new(6, 5));
    let logo = png(RgbaImage::from_pixel(1, 1, Rgba([0, 255, 0, 128])));
    for (anchor, offset, position) in [
        (Anchor::TopLeft, (1, 1), (1, 1)),
        (Anchor::TopRight, (-1, 1), (4, 1)),
        (Anchor::BottomLeft, (1, -1), (1, 3)),
        (Anchor::BottomRight, (-1, -1), (4, 3)),
    ] {
        processor
            .execute(
                RenderImage::new(&clear, &mut bytes).with_overlay(
                    Overlay::image(&logo)
                        .at(anchor)
                        .offset(offset.0, offset.1)
                        .with_opacity(0.5),
                ),
            )
            .await
            .unwrap();
        let actual = image::load_from_memory(&bytes).unwrap().into_rgba8();
        for (x, y, p) in actual.enumerate_pixels() {
            assert_eq!(
                p.0,
                if (x, y) == position {
                    [0, 255, 0, 64]
                } else {
                    [0; 4]
                }
            );
        }
    }
    processor
        .execute(
            RenderImage::new(&clear, &mut bytes)
                .with_encoding(ImageEncoding::Jpeg { quality: 100 }),
        )
        .await
        .unwrap();
    assert!(
        image::load_from_memory(&bytes)
            .unwrap()
            .into_rgb8()
            .pixels()
            .all(|p| p.0 == [255; 3])
    );
}

/// Malformed source, truncated PNG, invalid crop/encoding and broken watermark preserve the caller's output.
#[tokio::test]
async fn failures_preserve_destinations() {
    let processor = ImageProcessor::new();
    let source = png(RgbaImage::new(4, 4));
    let sentinel = b"original".to_vec();
    let mut buffer = sentinel.clone();
    let bad_logo = b"invalid watermark";
    let err = processor
        .execute(RenderImage::new(&source, &mut buffer).with_overlay(Overlay::image(bad_logo)))
        .await
        .unwrap_err();
    let d = err.local_media().unwrap();
    assert_eq!(
        (err.operation(), d.stage, d.input_index, d.tool),
        (Some("render_image"), LocalStage::Validation, Some(1), None)
    );
    assert_eq!(buffer, sentinel);
    let truncated = &source[..source.len() - 12];
    let err = processor
        .execute(RenderImage::new(truncated, &mut buffer))
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().input_index, Some(0));
    assert_eq!(buffer, sentinel);
    let err = processor
        .execute(RenderImage::new(&source, &mut buffer).with_crop(CropRect::new(u32::MAX, 1, 4, 4)))
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::InvalidRequest);
    let err = processor
        .execute(
            RenderImage::new(&source, &mut buffer)
                .with_encoding(ImageEncoding::Jpeg { quality: 0 }),
        )
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::InvalidRequest);
    assert_eq!(buffer, sentinel);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("exists");
    std::fs::write(&dest, &sentinel).unwrap();
    let err = processor
        .execute(RenderImage::new(&source, &dest))
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::TargetExists);
    assert_eq!(std::fs::read(&dest).unwrap(), sentinel);
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

/// A consumer can substitute one typed image operation, including a borrowed buffer destination.
#[tokio::test]
async fn image_consumer_can_mock_execute() {
    struct Fake;
    impl ExecuteLocal<RenderImage<'_>> for Fake {
        async fn execute(&self, req: RenderImage<'_>) -> Result<(), RathError> {
            assert!(matches!(req.input, ImageInput::Buffer(b"input")));
            assert_eq!(req.encoding, ImageEncoding::WebP);
            let ImageOutput::Buffer(out) = req.output else {
                panic!("expected buffer")
            };
            *out = b"verified".to_vec();
            Ok(())
        }
    }
    async fn convert<'a>(
        processor: &impl ExecuteLocal<RenderImage<'a>>,
        image: &'a [u8],
        out: &'a mut Vec<u8>,
    ) -> Result<(), RathError> {
        processor
            .execute(RenderImage::new(image, out).with_encoding(ImageEncoding::WebP))
            .await
    }
    let mut out = Vec::new();
    convert(&Fake, b"input", &mut out).await.unwrap();
    assert_eq!(out, b"verified");
}

/// A broken entropy stream or RIFF payload must never replace an existing buffer with a plausible partial decode.
#[tokio::test]
async fn rejects_truncated_jpeg_and_webp() {
    let processor = ImageProcessor::new();
    let source = png(RgbaImage::from_fn(64, 64, |x, y| {
        Rgba([(x * y) as u8, (x + y) as u8, y as u8, 255])
    }));
    for encoding in [ImageEncoding::Jpeg { quality: 94 }, ImageEncoding::WebP] {
        let mut data = Vec::new();
        processor
            .execute(RenderImage::new(&source, &mut data).with_encoding(encoding))
            .await
            .unwrap();
        let mut result = vec![23];
        for length in [data.len() / 2, data.len() - 2] {
            let err = processor
                .execute(RenderImage::new(&data[..length], &mut result))
                .await
                .expect_err("truncated source");
            assert_eq!(err.local_media().unwrap().input_index, Some(0));
            assert_eq!(result, [23]);
        }
    }
}

/// Grayscale JPEG and lossy VP8 WebP inputs convert to RGBA through the same buffer API.
#[tokio::test]
async fn grayscale_jpeg_and_lossy_webp() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let mut gray = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut gray, 100)
        .encode(&[90; 48], 8, 6, image::ExtendedColorType::L8)
        .unwrap();
    let processor = ImageProcessor::new();
    let mut encoded = Vec::new();
    processor
        .execute(RenderImage::new(&gray, &mut encoded))
        .await
        .unwrap();
    let pixels = image::load_from_memory(&encoded).unwrap().into_rgba8();
    assert_eq!(pixels.dimensions(), (8, 6));
    assert!(pixels.pixels().all(|p| p.0 == [90, 90, 90, 255]));
    // cwebp's lossy encoding of a solid 16x12 red picture.
    let webp = STANDARD.decode("UklGRjwAAABXRUJQVlA4IDAAAADQAQCdASoQAAwAAgA0JaACdLoB+AADsAD+8Oj3/yC5YXXI1/8gP+QH/ID/+PIAAAA=").unwrap();
    processor
        .execute(RenderImage::new(&webp, &mut encoded))
        .await
        .unwrap();
    let pixels = image::load_from_memory(&encoded).unwrap().into_rgba8();
    assert_eq!(pixels.dimensions(), (16, 12));
    assert!(
        pixels
            .pixels()
            .all(|p| p[0] > 245 && p[1] < 10 && p[2] < 10 && p[3] == 255)
    );
}

/// SOF3 probes require a complete frame header with consistent length and usable dimensions.
#[tokio::test]
async fn rejects_malformed_lossless_frame_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.image");
    let complete = [
        0xff, 0xd8, 0xff, 0xc3, 0, 11, 8, 0, 19, 0, 17, 1, 1, 0x11, 0,
    ];
    let mut cases = vec![complete[..11].to_vec(), complete[..14].to_vec()];
    for (offset, value) in [(8, 0), (10, 0), (11, 0), (5, 14)] {
        let mut invalid = complete.to_vec();
        invalid[offset] = value;
        cases.push(invalid);
    }
    for bytes in cases {
        std::fs::write(&path, bytes).unwrap();
        let err = ImageProcessor::new()
            .execute(ProbeMedia::new(&path))
            .await
            .unwrap_err();
        let diagnostic = err.local_media().unwrap();
        assert_eq!(diagnostic.stage, LocalStage::Probe);
        assert_eq!(diagnostic.issue, LocalIssue::InvalidMedia);
    }
}
