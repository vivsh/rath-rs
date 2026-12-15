#![cfg(all(
    feature = "downloads",
    feature = "local-media",
    any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")
    )
))]
use rath::{
    ErrorKind,
    downloads::{self, Package},
    processing::MediaProcessorOptions,
};

/// Explicit package installation supplies the executables needed with PATH empty.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned platform distribution"]
async fn downloaded_ffmpeg_runs_without_path() {
    const CHILD: &str = "RATH_DOWNLOADS_TEST_DIR";
    if let Some(dir) = std::env::var_os(CHILD) {
        let release = downloads::install(Package::Ffmpeg, &dir).await.unwrap();
        MediaProcessorOptions::default()
            .with_tools(release.join("ffmpeg"), release.join("ffprobe"))
            .create()
            .await
            .unwrap();
        assert_eq!(
            downloads::install(Package::Ffmpeg, &dir).await.unwrap(),
            release
        );
        tokio::fs::write(release.join("ffprobe"), b"tampered")
            .await
            .unwrap();
        let err = downloads::install(Package::Ffmpeg, &dir).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidResponse);
        assert!(err.to_string().contains("ffprobe"));
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let result = tokio::process::Command::new(std::env::current_exe().unwrap())
        .env("PATH", "")
        .env(CHILD, dir.path())
        .args([
            "--ignored",
            "--exact",
            "downloaded_ffmpeg_runs_without_path",
            "--nocapture",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}
