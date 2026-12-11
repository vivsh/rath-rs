use super::*;

#[cfg(unix)]
/// Marks a mock executable containing only test-controlled shell commands.
fn script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(unix)]
/// Verifies cancellation removes partial output and terminates the running decoder.
#[tokio::test]
async fn cancelling_reaps_decoder() {
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let decoder = dir.path().join("ffmpeg");
    let probe = dir.path().join("ffprobe");
    script(
        &probe,
        r#"echo '{"format":{"format_name":"mov"},"streams":[{"codec_type":"video","codec_name":"h264","width":32,"height":32,"disposition":{"attached_pic":0}}]}'"#,
    );
    script(
        &decoder,
        r#"for last do :; done
echo partial > "$last"
echo $$ > "${0%/*}/pid"
exec sleep 60"#,
    );
    let target = dir.path().join("frame");
    let output = target.clone();
    let task = tokio::spawn(async move {
        MediaProcessor::with_pair(decoder, probe)
            .execute(ExtractLastFrame::new(Path::new("clip"), &output))
            .await
    });
    let pid_file = dir.path().join("pid");
    let pid = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(s) = tokio::fs::read_to_string(&pid_file).await
                && s.trim().parse::<u32>().is_ok()
            {
                break s.trim().to_owned();
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let status = tokio::process::Command::new("kill")
                .args(["-0", &pid])
                .output()
                .await
                .unwrap();
            if !status.status.success() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert!(!target.exists());
    assert!(!dir.path().read_dir().unwrap().any(|p| {
        p.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rath-")
    }));
}

#[cfg(unix)]
/// Exit zero with stderr is a failure. Sensitive data stays out of formatted errors and private excerpts are bounded.
#[tokio::test]
async fn preserves_bounded_private_tool_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let script_path = dir.path().join("ffmpeg");
    script(
        &script_path,
        r#"printf '%s\n' "input $1 token=PRIVATETOKEN" >&2
dd if=/dev/zero bs=18000 count=1 2>/dev/null | tr '\000' x >&2"#,
    );
    let c = MediaProcessor::with_pair(script_path.clone(), script_path);
    let mut command = Command::new("ffmpeg");
    command.arg(dir.path());
    let err = c
        .run("verify", LocalStage::Verification, Tool::Ffmpeg, command, 0)
        .await
        .unwrap_err();
    let d = err.local_media().unwrap();
    assert_eq!(d.exit_code, Some(0));
    assert_eq!(d.tool, Some(Tool::Ffmpeg));
    let raw = d.stderr().unwrap();
    assert!(!raw.is_complete());
    let text = String::from_utf8_lossy(raw.bytes());
    assert!(!text.contains("PRIVATETOKEN"));
    assert!(!text.contains(dir.path().to_str().unwrap()));
    assert!(!format!("{err:?}").contains("xxxx"));
    assert!(!err.to_string().contains("xxxx"));
}
use std::process::Command;

struct CorruptTail;
impl Runner for CorruptTail {
    async fn run(
        &self,
        op: &'static str,
        stage: LocalStage,
        tool: Tool,
        cmd: Command,
        _: usize,
    ) -> Result<Vec<u8>, RathError> {
        assert_eq!(tool, Tool::Ffmpeg);
        assert_eq!(stage, LocalStage::Render);
        let args: Vec<_> = cmd.get_args().collect();
        assert!(args.windows(2).any(|a| a == ["-fps_mode", "passthrough"]));
        tokio::fs::write(Path::new(args.last().unwrap()), b"earlier frame")
            .await
            .unwrap();
        Err(LocalMediaDiagnostic::new(stage, LocalIssue::ProcessFailure)
            .error(op, "decoder rejected final packet"))
    }
}
/// A failed decoder cannot publish even if it already wrote an earlier frame.
#[tokio::test]
async fn rejects_partial_render() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("result");
    let err = extract(
        &CorruptTail,
        ExtractLastFrame::new(Path::new("input.mp4"), &path),
    )
    .await
    .unwrap_err();
    assert_eq!(err.operation(), Some("extract_last_frame"));
    assert!(!path.exists());
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

/// Even a successful FFmpeg exit needs a valid displayed raster report matching the decoded PNG.
#[tokio::test]
async fn verifies_displayed_raster_before_publication() {
    struct Report(&'static [u8]);
    impl Runner for Report {
        async fn run(
            &self,
            _: &'static str,
            stage: LocalStage,
            tool: Tool,
            command: Command,
            _: usize,
        ) -> Result<Vec<u8>, RathError> {
            assert_eq!((stage, tool), (LocalStage::Render, Tool::Ffmpeg));
            let target = Path::new(command.get_args().last().unwrap());
            ::image::RgbImage::new(4, 2)
                .save_with_format(target, ::image::ImageFormat::Png)
                .unwrap();
            Ok(self.0.to_vec())
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("frame");
    for (report, issue) in [
        (&b"missing dimensions"[..], LocalIssue::MalformedProbe),
        (
            &b"#dimensions 0: 2x4\n"[..],
            LocalIssue::SizeMismatch {
                expected: Canvas::exact(2, 4),
                actual: Canvas::exact(4, 2),
            },
        ),
    ] {
        let error = extract(
            &Report(report),
            ExtractLastFrame::new(Path::new("mock.mp4"), &target),
        )
        .await
        .unwrap_err();
        assert_eq!(error.operation(), Some("extract_last_frame"));
        assert_eq!(error.local_media().unwrap().issue, issue);
        assert_eq!(error.local_media().unwrap().stage, LocalStage::Verification);
        assert!(!target.exists());
    }
}

/// Incomplete lossless JPEGs identify the original request input and preserve the destination.
#[tokio::test]
async fn corrupt_lossless_jpeg_identifies_source_or_watermark() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("base.png");
    ::image::RgbaImage::new(2, 2).save(&src).unwrap();
    let processor =
        MediaProcessor::with_pair(dir.path().join("ffmpeg"), dir.path().join("ffprobe"));
    let incomplete = [0xff, 0xd8, 0xff, 0xc3, 0, 11, 8, 0, 1, 0, 1, 1, 1, 0x11, 0];
    for index in [0, 1] {
        let mut output = vec![42];
        let request = if index == 0 {
            RenderImage::new(&incomplete, &mut output)
        } else {
            RenderImage::new(&src, &mut output).with_overlay(Overlay::image(&incomplete))
        };
        let err = processor.execute(request).await.unwrap_err();
        let diagnostic = err.local_media().unwrap();
        assert_eq!(diagnostic.issue, LocalIssue::InvalidMedia);
        assert_eq!(diagnostic.input_index, Some(index));
        assert_eq!(output, [42]);
    }
}
