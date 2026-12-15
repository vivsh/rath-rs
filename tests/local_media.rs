#![cfg(feature = "local-media")]
#[path = "local_media/geometry.rs"]
mod geometry;
#[path = "local_media/native_stills.rs"]
mod native_stills;
#[path = "local_media/overlays.rs"]
mod overlays;
#[path = "local_media/video_edits.rs"]
mod video_edits;

use rath::{RathError, images::Canvas, processing::*};
use std::{path::Path, time::Duration};
use tokio::process::Command;

/// The mix delay is silence, capped dialogue cannot overrun a copied picture, and silence has a typed measurement.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_audio_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let tone = dir.path().join("tone.wav");
    let clip = dir.path().join("clip.mp4");
    make_sources(&tone, &clip).await;
    let c = MediaProcessorOptions::default().create().await.unwrap();
    let wav = dir.path().join("mix");
    c.execute(MixAudio::new(
        &wav,
        [MixTrack::new(&tone)
            .with_start_ms(100)
            .with_max_samples(4800)],
    ))
    .await
    .unwrap();
    let pcm = fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&wav)
            .args(["-ac", "1", "-ar", "48000", "-f", "s16le", "-"]),
    )
    .await;
    assert_eq!(pcm.len(), 9600 * 2);
    assert!(pcm[..4700 * 2].iter().all(|b| *b == 0));
    assert!(pcm[5000 * 2..].iter().any(|b| *b != 0));
    let tiny = dir.path().join("tiny");
    c.execute(TrimVideoFrames::new(&clip, &tiny, 2, 24))
        .await
        .unwrap();
    let target = dir.path().join("overrun");
    let err = c
        .execute(CopyVideoStream::new(
            &tiny,
            &target,
            AudioMux::Replace {
                input: &wav,
                overrun: AudioOverrun::Reject,
            },
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(err.local_media().unwrap().issue,LocalIssue::AudioOverrun{audio,picture} if audio==Duration::from_millis(200) && picture<audio)
    );
    assert!(!target.exists());
    let silent = dir.path().join("silence.wav");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=8000:cl=mono",
                "-t",
                "0.2",
            ])
            .arg(&silent),
    )
    .await;
    assert_eq!(
        c.execute(DetectAudibleSpan::new(&silent, Duration::from_secs(1)))
            .await
            .unwrap(),
        AudibleSpan::NoSustainedAudio
    );
}

/// A delayed embedded track starts at its source offset, and a following silent clip retains its timeline.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_sequence_audio_offset() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("tone.wav");
    let silent = dir.path().join("silent.mp4");
    make_sources(&audio, &silent).await;
    let delayed = dir.path().join("delayed.mp4");
    fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&silent)
            .args(["-itsoffset", "0.25", "-i"])
            .arg(&audio)
            .args([
                "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            ])
            .arg(&delayed),
    )
    .await;
    let c = MediaProcessorOptions::default().create().await.unwrap();
    let movie = dir.path().join("movie");
    c.execute(RenderSequence::new(
        [delayed.as_path(), silent.as_path()],
        &movie,
    ))
    .await
    .unwrap();
    let pcm = fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&movie)
            .args([
                "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-",
            ]),
    )
    .await;
    let peak = |from: usize, to: usize| {
        pcm[from * 2..to * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| i16::from_le_bytes(*s).unsigned_abs())
            .max()
            .unwrap()
    };
    assert!(peak(1000, 6000) < 10);
    assert!(peak(15000, 20000) > 100);
    assert!(peak(49500, 90000) < 10);
}

#[tokio::test]
/// Missing executables have a typed discovery error with a concrete remedy.
async fn missing_tools() {
    let d = tempfile::tempdir().unwrap();
    let e = MediaProcessorOptions::default()
        .with_tools(d.path().join("absent"), d.path().join("absent-probe"))
        .create()
        .await
        .unwrap_err();
    assert_eq!(e.local_media().unwrap().issue, LocalIssue::MissingTool);
    assert_eq!(e.local_media().unwrap().tool, Some(Tool::Ffmpeg));
}
/// A truncated fast-start MP4 with decodable early frames must never publish a stale final picture.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_damaged_tail() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("damaged.mp4");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=96x64:r=24:d=2",
                "-c:v",
                "libx264",
                "-movflags",
                "+faststart",
            ])
            .arg(&clip),
    )
    .await;
    let file = std::fs::OpenOptions::new().write(true).open(&clip).unwrap();
    file.set_len(file.metadata().unwrap().len() * 3 / 4)
        .unwrap();
    drop(file);
    let c = MediaProcessorOptions::default().create().await.unwrap();
    let target = dir.path().join("last");
    let err = c
        .execute(ExtractLastFrame::new(&clip, &target))
        .await
        .unwrap_err();
    assert_eq!(err.operation(), Some("extract_last_frame"));
    assert!(!target.exists());
}
/// Concurrent renders publish one complete destination with an explicit collision for the other writer.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_competing_renders() {
    let d = tempfile::tempdir().unwrap();
    let clip = d.path().join("single.mp4");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=32x32",
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
            ])
            .arg(&clip),
    )
    .await;
    let c = MediaProcessorOptions::default().create().await.unwrap();
    let out = d.path().join("frame");
    let req = ExtractLastFrame::new(&clip, &out);
    let (a, b) = tokio::join!(c.execute(req), c.execute(req));
    assert_ne!(a.is_ok(), b.is_ok());
    let e = a.and(b).unwrap_err();
    assert_eq!(e.local_media().unwrap().issue, LocalIssue::TargetExists);
    c.execute(ValidateMedia::new(&out, MediaProfile::Png))
        .await
        .unwrap();
}

/// Exercises still processing, sound mixing, probes, both trims, picture copy and a scored sequence through the public API.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_media_operations() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let audio = path("tone.wav");
    let clip = path("clip.mp4");
    make_sources(&audio, &clip).await;
    let c = MediaProcessorOptions::default().create().await.unwrap();
    verify_audio_and_image(&c, dir.path(), &audio, &clip).await;
    let wav = path("mix");
    let trimmed = path("trimmed");
    c.execute(TrimVideoFrames::new(&clip, &trimmed, 12, 24))
        .await
        .unwrap();
    let timing = c
        .execute(MeasurePictureTiming::new(&trimmed))
        .await
        .unwrap();
    assert!(timing.duration.abs_diff(Duration::from_millis(500)) <= Duration::from_micros(2));
    let too_short = path("short");
    let error = c
        .execute(TrimVideoFrames::new(&clip, &too_short, 25, 24))
        .await
        .unwrap_err();
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::FrameCountMismatch {
            expected: 25,
            actual: 24
        }
    );
    assert!(!too_short.exists());
    let voiced = path("voiced");
    c.execute(CopyVideoStream::new(
        &trimmed,
        &voiced,
        AudioMux::Replace {
            input: &wav,
            overrun: AudioOverrun::Reject,
        },
    ))
    .await
    .unwrap();
    let stripped = path("stripped");
    c.execute(CopyVideoStream::new(&voiced, &stripped, AudioMux::Remove))
        .await
        .unwrap();
    let packets = async |p: &Path| {
        fixture(
            Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "V:0",
                    "-show_packets",
                    "-show_data_hash",
                    "sha256",
                    "-show_entries",
                    "packet=data_hash",
                    "-of",
                    "csv=p=0",
                ])
                .arg(p),
        )
        .await
    };
    assert_eq!(packets(&trimmed).await, packets(&voiced).await);
    assert_eq!(packets(&trimmed).await, packets(&stripped).await);
    let capped = path("capped");
    c.execute(TrimVideo::new(&voiced, &capped, 1))
        .await
        .unwrap();
    c.execute(ValidateMedia::new(&capped, MediaProfile::Mp4H264Aac))
        .await
        .unwrap();
    verify_assembly(&c, dir.path(), &trimmed, &voiced, &audio).await;
}

struct Fake;
impl ExecuteLocal<ProbeMedia<'_>> for Fake {
    async fn execute(&self, request: ProbeMedia<'_>) -> Result<MediaInfo, RathError> {
        assert_eq!(request.input, Path::new("previous.mp4"));
        let mut picture = StreamInfo::new(StreamKind::Video, "h264");
        picture.duration = Some(Duration::from_millis(500));
        Ok(MediaInfo::new(None, vec![picture]))
    }
}
impl ExecuteLocal<ExtractLastFrame<'_>> for Fake {
    async fn execute(&self, req: ExtractLastFrame<'_>) -> Result<(), RathError> {
        assert_eq!(req.input, Path::new("previous.mp4"));
        Err(
            RathError::new(rath::ErrorKind::InvalidResponse, "corrupt video").with_local_media(
                "extract_last_frame",
                LocalMediaDiagnostic::new(LocalStage::Render, LocalIssue::InvalidMedia),
            ),
        )
    }
}
/// Consumer code can receive typed measurements and classified render failures from the same fake.
#[tokio::test]
async fn typed_fake() {
    let clip = Path::new("previous.mp4");
    let metadata = Fake.execute(ProbeMedia::new(clip)).await.unwrap();
    assert_eq!(metadata.sequence_frame_count().unwrap(), 12);
    let err = Fake
        .execute(ExtractLastFrame::new(clip, Path::new("frame.png")))
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::InvalidMedia);
}
/// Runs a fixture command and reports its diagnostic on failure.
async fn fixture(c: &mut Command) -> Vec<u8> {
    let o = c.output().await.unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    o.stdout
}
/// Compares the PNG to the final decoded RGB frame of a reordered clip and verifies no-clobber behavior.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_last_frame() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("clip.mp4");
    let img = dir.path().join("opaque");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=48x32:rate=12:duration=1",
                "-vf",
                "select=not(eq(n\\,2))",
                "-fps_mode",
                "vfr",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-bf",
                "3",
                "-x264-params",
                "b-adapt=0:scenecut=0",
            ])
            .arg(&clip),
    )
    .await;
    let client = MediaProcessorOptions::default().create().await.unwrap();
    let req = ExtractLastFrame::new(&clip, &img);
    client.execute(req).await.unwrap();
    let rgb = async |path: &Path| {
        fixture(
            Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(path)
                .args([
                    "-map",
                    "0:v:0",
                    "-fps_mode",
                    "passthrough",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ]),
        )
        .await
    };
    let all = rgb(&clip).await;
    assert_eq!(all.len(), 48 * 32 * 3 * 11);
    assert_eq!(rgb(&img).await, all[all.len() - 48 * 32 * 3..]);
    let err = client.execute(req).await.unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::TargetExists);
}

/// Checks audio measurements, track placement, and still transforms on real input.
async fn verify_audio_and_image(c: &MediaProcessor, dir: &Path, audio: &Path, clip: &Path) {
    let count = c
        .execute(CountAudioSamples::new(audio, 48000))
        .await
        .unwrap();
    assert_eq!(count, 12000);
    assert_eq!(
        c.execute(AudioDuration::new(audio)).await.unwrap(),
        Duration::from_millis(250)
    );
    assert!(matches!(
        c.execute(DetectAudibleSpan::new(audio, Duration::from_secs(1)))
            .await
            .unwrap(),
        AudibleSpan::Found(_)
    ));
    assert_eq!(
        c.execute(DetectAudibleSpan::new(audio, Duration::from_millis(40)))
            .await
            .unwrap(),
        AudibleSpan::BeyondLimit
    );
    let still = dir.join("last");
    c.execute(ExtractLastFrame::new(clip, &still))
        .await
        .unwrap();
    let png = dir.join("transformed");
    c.execute(
        RenderImage::new(&still, &png)
            .with_crop(Rect::new(1, 2, 11, 9))
            .with_fit(Canvas::exact(24, 32), Framing::Contain)
            .with_overlay(
                Overlay::image(&still)
                    .at(Anchor::BottomRight)
                    .offset(-3, -3)
                    .with_width(Size::pixels(18))
                    .with_opacity(0.5),
            ),
    )
    .await
    .unwrap();
    let rgba = fixture(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&png)
            .args(["-pix_fmt", "rgba", "-f", "rawvideo", "-"]),
    )
    .await;
    assert_eq!(rgba.len(), 24 * 32 * 4);
    assert_eq!(rgba[3], 0);
    let wav = dir.join("mix");
    c.execute(MixAudio::new(
        &wav,
        [MixTrack::new(audio).with_start_ms(100).with_gain_db(-6.0)],
    ))
    .await
    .unwrap();
    assert_eq!(
        c.execute(CountAudioSamples::new(&wav, 48000))
            .await
            .unwrap(),
        16800
    );
}

/// Checks both picture-only assembly and scored sequence timing.
async fn verify_assembly(
    c: &MediaProcessor,
    dir: &Path,
    trimmed: &Path,
    voiced: &Path,
    audio: &Path,
) {
    let assembly = dir.join("assembly");
    let request = AssembleVideo::new([trimmed, trimmed], &assembly).with_soundtrack(audio);
    tokio::time::timeout(Duration::from_secs(60), c.execute(request))
        .await
        .expect("short soundtrack padding must stop at picture EOF")
        .unwrap();
    let info = c.execute(ProbeMedia::new(&assembly)).await.unwrap();
    let duration = info.audio().unwrap().duration.unwrap();
    assert!(
        duration.abs_diff(Duration::from_secs(1)) < Duration::from_millis(45),
        "{duration:?}"
    );
    let movie = dir.join("movie");
    let placement = AudioPlacement::new(audio, 0..24_000, 6000)
        .with_loop_samples(12_000)
        .with_fade_out_samples(1200)
        .with_gain_ramps(vec![GainRamp::new(0, 1200, -12.0, -6.0)]);
    c.execute(
        RenderSequence::new([trimmed, voiced], &movie).with_audio_placements(vec![placement]),
    )
    .await
    .unwrap();
    for output in [assembly, movie] {
        let info = c.execute(ProbeMedia::new(&output)).await.unwrap();
        assert_eq!(info.sequence_frame_count().unwrap(), 24);
        assert_eq!(info.picture().unwrap().frame_count, Some(24));
        assert_eq!(info.audio().unwrap().codec, "aac");
    }
}

/// Generates a short source tone and a 24 fps H.264 test pattern.
async fn make_sources(audio: &Path, clip: &Path) {
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=500:sample_rate=24000:duration=0.25",
            ])
            .arg(audio),
    )
    .await;
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=48x32:rate=24:duration=1",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
            ])
            .arg(clip),
    )
    .await;
}

/// Non-looping ranges must exist on the resampled clock, and only a complete loop can extend them.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn real_sequence_rejects_short_placement_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let tone = dir.path().join("tone.wav");
    let clip = dir.path().join("clip.mp4");
    make_sources(&tone, &clip).await;
    let c = MediaProcessorOptions::default().create().await.unwrap();
    let output = dir.path().join("movie.mp4");
    // The fixture has 6,000 samples at 24 kHz, equivalent to 12,000 sequence samples.
    for placement in [
        AudioPlacement::new(&tone, 0..48_000, 0),
        AudioPlacement::new(&tone, 12_000..12_001, 0),
        AudioPlacement::new(&tone, 0..48_000, 0).with_loop_samples(12_001),
    ] {
        let error = c
            .execute(
                RenderSequence::new([clip.as_path()], &output)
                    .with_audio_placements(vec![placement]),
            )
            .await
            .unwrap_err();
        let diagnostic = error.local_media().unwrap();
        assert_eq!(diagnostic.stage, LocalStage::Validation);
        assert_eq!(diagnostic.issue, LocalIssue::InvalidRequest);
        assert_eq!(diagnostic.input_index, Some(1));
        assert!(!output.exists());
    }
    c.execute(
        RenderSequence::new([clip.as_path()], &output)
            .with_audio_placements(vec![AudioPlacement::new(&tone, 0..12_000, 0)]),
    )
    .await
    .unwrap();
}

/// A valid SOF3 JPEG in an opaque file renders the same RGB samples as an independent decode.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn lossless_jpeg_pixels() {
    check_lossless_jpeg_pixels(32, 24).await;
}

/// The decoder may pad odd widths internally while the published raster keeps its encoded size.
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn odd_width_lossless_jpeg_pixels() {
    check_lossless_jpeg_pixels(17, 19).await;
}

/// Validate, probe, render and compare the full raster against an independent FFmpeg decode.
async fn check_lossless_jpeg_pixels(width: u32, height: u32) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.image");
    fixture(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc=s={width}x{height}"),
                "-frames:v",
                "1",
                "-c:v",
                "ljpeg",
                "-pix_fmt",
                "bgr24",
                "-f",
                "image2",
            ])
            .arg(&src),
    )
    .await;
    let processor = MediaProcessorOptions::default().create().await.unwrap();
    processor
        .execute(ValidateMedia::new(&src, MediaProfile::Image))
        .await
        .unwrap();
    assert_eq!(
        processor
            .execute(ProbeMedia::new(&src))
            .await
            .unwrap()
            .picture()
            .unwrap()
            .canvas,
        Some(Canvas::exact(width, height))
    );
    let dst = dir.path().join("out.image");
    processor
        .execute(RenderImage::new(&src, &dst))
        .await
        .unwrap();
    let mut frames = vec![];
    for path in [&src, &dst] {
        frames.push(
            fixture(
                Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(path)
                    .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]),
            )
            .await,
        );
    }
    assert_eq!(frames[0], frames[1]);
}
