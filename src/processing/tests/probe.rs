use super::*;
use std::process::Command;

struct Reply(&'static [u8]);
impl Runner for Reply {
    async fn run(
        &self,
        _: &'static str,
        _: LocalStage,
        tool: Tool,
        _: Command,
        _: usize,
    ) -> Result<Vec<u8>, RathError> {
        assert_eq!(tool, Tool::Ffprobe);
        Ok(self.0.to_vec())
    }
}
/// Corrupt JSON and malformed positive measurements have diagnostics instead of a plausible fallback.
#[tokio::test]
async fn rejects_malformed_evidence() {
    let file = Path::new("unused");
    let err = metadata(&Reply(b"{"), file, "probe_media")
        .await
        .unwrap_err();
    assert!(err.source().is_some());
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::MalformedProbe);
    let invalid=Reply(br#"{"format":{"duration":"2.0"},"streams":[{"codec_type":"audio","codec_name":"aac","disposition":{"attached_pic":0},"duration":"broken"}]}"#);
    let request = AudioDuration::new(file).with_basis(DurationBasis::StreamOrContainer);
    let err = duration(&invalid, request, "audio_duration")
        .await
        .unwrap_err();
    assert_eq!(err.local_media().unwrap().issue, LocalIssue::MalformedProbe);
}
/// Unavailable stream duration falls back to the positive container measurement.
#[tokio::test]
async fn unavailable_duration_can_fall_back() {
    let valid=Reply(br#"{"format":{"duration":"2.5"},"streams":[{"codec_type":"audio","codec_name":"aac","disposition":{"attached_pic":0},"duration":"N/A"}]}"#);
    let request =
        AudioDuration::new(Path::new("unused")).with_basis(DurationBasis::StreamOrContainer);
    assert_eq!(
        duration(&valid, request, "audio_duration").await.unwrap(),
        Duration::from_millis(2500)
    );
}

/// Native stream ticks distinguish adjacent nanosecond requests at a fractional frame boundary.
/// An unknown final duration and a stream without frame timestamps yield diagnostics.
#[tokio::test]
async fn thumbnail_uses_native_stream_ticks() {
    struct Clock(&'static str);
    impl Runner for Clock {
        async fn run(
            &self,
            _: &'static str,
            stage: LocalStage,
            tool: Tool,
            cmd: Command,
            _: usize,
        ) -> Result<Vec<u8>, RathError> {
            assert_eq!((stage, tool), (LocalStage::Probe, Tool::Ffprobe));
            let mut args = cmd.get_args();
            if let Some(path) = args.find(|arg| *arg == "-o").and_then(|_| args.next()) {
                tokio::fs::write(path, self.0).await.unwrap();
                return Ok(Vec::new());
            }
            Ok(b"time_base=1001/30000\n".to_vec())
        }
    }
    let frames = Clock("best_effort_timestamp=-3|duration=1\nbest_effort_timestamp=-2\n");
    let file = Path::new("stub");
    for (nanos, index) in [(33_366_666, 0), (33_366_667, 1)] {
        assert_eq!(
            frame_at(
                &frames,
                "video_thumbnail",
                file,
                Duration::from_nanos(nanos)
            )
            .await
            .unwrap(),
            index
        );
    }
    for (frames, at) in [
        (&frames, Duration::from_secs(1)),
        (&Clock("duration=2\n"), Duration::from_millis(1)),
    ] {
        let error = frame_at(frames, "video_thumbnail", file, at)
            .await
            .unwrap_err();
        assert_eq!(
            error.local_media().unwrap().issue,
            LocalIssue::MalformedProbe
        );
    }
}
