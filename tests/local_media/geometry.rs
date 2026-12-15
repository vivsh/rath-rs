use super::*;

/// Encodes a synthetic fixture using the supplied FFmpeg generator and output controls.
async fn generate(output: &Path, generator: &str, options: &[&str]) {
    fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", generator])
            .args(options)
            .arg(output),
    )
    .await;
}

/// Reads the first displayed frame for independent pixel checks.
async fn pixels(input: &Path, format: &str) -> Vec<u8> {
    fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(input)
            .args(["-frames:v", "1", "-pix_fmt", format, "-f", "rawvideo", "-"]),
    )
    .await
}

/// The fitted white picture rounds to 58 rows and the remaining rows are black padding.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn video_contain_rounds_to_nearest_even_size() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("white.mp4");
    let output = dir.path().join("fit.mp4");
    generate(
        &source,
        "color=white:s=80x46:r=24:d=0.25",
        &["-c:v", "libx264"],
    )
    .await;
    let client = MediaProcessorOptions::default().create().await.unwrap();
    client
        .execute(
            TrimVideo::new(&source, &output, 1)
                .with_fit(Fit::new(Canvas::exact(100, 100), Framing::Contain)),
        )
        .await
        .unwrap();
    let gray = pixels(&output, "gray").await;
    assert_eq!(gray.len(), 100 * 100);
    let active: Vec<_> = gray
        .as_chunks::<100>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, row)| row[50] > 128)
        .map(|(y, _)| y)
        .collect();
    // FFmpeg aligns the centered pad origin to the 4:2:0 chroma grid.
    assert_eq!(active, (20..78).collect::<Vec<_>>());
}

/// A two-to-one pixel aspect changes the visible logo height on the final square-pixel canvas.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn anamorphic_watermark_uses_display_aspect() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("base.png");
    let logo = dir.path().join("logo.png");
    let output = dir.path().join("marked.png");
    generate(&source, "color=black:s=100x100", &["-frames:v", "1"]).await;
    generate(&logo, "color=white:s=80x40,setsar=2", &["-frames:v", "1"]).await;
    let client = MediaProcessorOptions::default().create().await.unwrap();
    client
        .execute(
            RenderImage::new(&source, &output).with_overlay(
                Overlay::image(&logo)
                    .at(Anchor::BottomRight)
                    .with_width(Size::pixels(80)),
            ),
        )
        .await
        .unwrap();
    let gray = pixels(&output, "gray").await;
    assert_eq!(gray.len(), 100 * 100);
    for (i, value) in gray.iter().enumerate() {
        assert_eq!(*value > 128, i % 100 >= 20 && i / 100 >= 80, "pixel {i}");
    }
}

/// Exercise both provider orientations, inclusive endpoints, native-size input, and failed preconditions.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn exact_frame_padding_preserves_the_picture_and_strips_audio() {
    let dir = tempfile::tempdir().unwrap();
    let client = MediaProcessorOptions::default().create().await.unwrap();
    for (width, height, output_w, output_h) in [
        (1280, 704, 1280, 720),
        (704, 1280, 720, 1280),
        (1280, 720, 1280, 720),
        (720, 1280, 720, 1280),
    ] {
        let source = dir.path().join(format!("input-{width}-{height}.mp4"));
        let output = dir.path().join(format!("output-{width}-{height}.mp4"));
        let generator = format!(
            "color=white:s={width}x{height}:r=24,drawbox=x=16:y=16:w=16:h=16:c=black:t=fill"
        );
        generate(
            &source,
            &generator,
            &[
                "-f",
                "lavfi",
                "-i",
                "sine=duration=1",
                "-frames:v",
                "25",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
            ],
        )
        .await;
        let canvas = Canvas::exact(output_w, output_h);
        let allowed = [Canvas::exact(width, height), canvas];
        let trim = TrimVideoFrames::new(&source, &output, 24, 24)
            .with_padding(canvas)
            .with_allowed_input_sizes(&allowed);
        client.execute(trim).await.unwrap();
        let info = client.execute(ProbeMedia::new(&output)).await.unwrap();
        let picture = info.picture().unwrap();
        assert_eq!(picture.canvas, Some(canvas));
        assert_eq!(picture.frame_count, Some(24));
        assert!(info.audio().is_none());
        let gray = pixels(&output, "gray").await;
        let (left, top) = ((output_w - width) / 2, (output_h - height) / 2);
        for y in 0..output_h {
            for x in 0..output_w {
                let inside = (left..left + width).contains(&x) && (top..top + height).contains(&y);
                let marker =
                    (left + 16..left + 32).contains(&x) && (top + 16..top + 32).contains(&y);
                assert_eq!(
                    gray[(y * output_w + x) as usize] > 128,
                    inside && !marker,
                    "pixel {x},{y}"
                );
            }
        }
        let rejected = dir.path().join("rejected");
        for invalid in [
            TrimVideoFrames::new(&source, &rejected, 24, 24).with_padding(Canvas::exact(32, 32)),
            TrimVideoFrames::new(&source, &rejected, 24, 24)
                .with_allowed_input_sizes(&[Canvas::exact(32, 32)]),
        ] {
            assert_eq!(
                client
                    .execute(invalid)
                    .await
                    .unwrap_err()
                    .local_media()
                    .unwrap()
                    .issue,
                LocalIssue::InvalidRequest
            );
            assert!(!rejected.exists());
        }
        let early_eof = TrimVideoFrames::new(&source, &rejected, 26, 24).with_padding(canvas);
        assert_eq!(
            client
                .execute(early_eof)
                .await
                .unwrap_err()
                .local_media()
                .unwrap()
                .issue,
            LocalIssue::FrameCountMismatch {
                expected: 26,
                actual: 25
            }
        );
        assert!(!rejected.exists());
    }
}

/// MP4 display matrices rotate the final displayed frame exactly once, while probing retains encoded dimensions.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn last_frame_honors_display_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("encoded.mp4");
    generate(
        &source,
        "testsrc2=s=80x46:r=12:d=1",
        &["-c:v", "libx264", "-bf", "3"],
    )
    .await;
    let processor = MediaProcessorOptions::default().create().await.unwrap();
    for (degrees, w, h) in [
        ("90", 46, 80),
        ("-90", 46, 80),
        ("180", 80, 46),
        ("89.6", 46, 80),
        ("45", 80, 46),
    ] {
        let clip = dir.path().join(format!("rotated-{degrees}.mp4"));
        fixture(
            Command::new("ffmpeg")
                .args(["-v", "error", "-display_rotation", degrees, "-i"])
                .arg(&source)
                .args(["-c", "copy"])
                .arg(&clip),
        )
        .await;
        let info = processor.execute(ProbeMedia::new(&clip)).await.unwrap();
        assert_eq!(info.picture().unwrap().canvas, Some(Canvas::exact(80, 46)));
        let frames = fixture(
            Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&clip)
                .args([
                    "-map",
                    "0:V:0",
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
        let dest = dir.path().join(format!("last-{degrees}"));
        processor
            .execute(ExtractLastFrame::new(&clip, &dest))
            .await
            .unwrap();
        let actual = image::load_from_memory(&std::fs::read(dest).unwrap())
            .unwrap()
            .into_rgb8();
        assert_eq!(actual.dimensions(), (w, h));
        let frame_len = (w * h * 3) as usize;
        assert_eq!(frames.len(), 12 * frame_len);
        assert_eq!(actual.as_raw(), &frames[11 * frame_len..]);
    }
}

/// A rotated VFR thumbnail selects the held picture at playback time, relative to a nonzero stream start.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn video_thumbnails_select_displayed_frames() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("colors.mp4");
    generate(
        &source,
        r"nullsrc=s=64x40:r=4:d=1,format=gbrp,geq=r='N*60':g=60:b=0,setpts=(N+gte(N\,2))/(4*TB)",
        &["-fps_mode", "vfr", "-pix_fmt", "yuv420p", "-c:v", "libx264"],
    )
    .await;
    let clip = dir.path().join("rotated.mp4");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-display_rotation",
                "90",
                "-itsoffset",
                "2",
                "-i",
            ])
            .arg(&source)
            .args(["-c", "copy"])
            .arg(&clip),
    )
    .await;
    let media = MediaProcessorOptions::default().create().await.unwrap();
    let file = dir.path().join("poster");
    media
        .execute(
            VideoThumbnail::new(&clip, &file, 24, 32)
                .with_encoding(ImageEncoding::Jpeg { quality: 95 }),
        )
        .await
        .unwrap();
    let first = std::fs::read(&file).unwrap();
    assert_eq!(
        image::guess_format(&first).unwrap(),
        image::ImageFormat::Jpeg
    );
    let pixels = image::load_from_memory(&first).unwrap().into_rgb8();
    assert_eq!(pixels.dimensions(), (20, 32));
    assert!(pixels.get_pixel(10, 10)[0] < 8);
    let mut buffer = Vec::new();
    for (nanos, red) in [
        (249_999_999, 0),
        (250_000_000, 60),
        (749_999_999, 60),
        (750_000_000, 120),
        (1_249_999_999, 180),
    ] {
        media
            .execute(
                VideoThumbnail::new(&clip, &mut buffer, 128, 128)
                    .with_timestamp(Duration::from_nanos(nanos)),
            )
            .await
            .unwrap();
        let pixels = image::load_from_memory(&buffer).unwrap().into_rgb8();
        assert_eq!(pixels.dimensions(), (40, 64));
        assert!(
            pixels.get_pixel(10, 10)[0].abs_diff(red) < 6,
            "wrong frame at {nanos}"
        );
    }
    let saved = buffer.clone();
    for stamp in [Duration::from_millis(1250), Duration::MAX] {
        let error = media
            .execute(VideoThumbnail::new(&clip, &mut buffer, 40, 64).with_timestamp(stamp))
            .await
            .unwrap_err();
        assert_eq!(error.operation(), Some("video_thumbnail"));
        assert_eq!(
            error.local_media().unwrap().issue,
            LocalIssue::InvalidRequest
        );
        assert_eq!(buffer, saved);
    }
}
