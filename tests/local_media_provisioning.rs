#![cfg(feature = "local-media-install")]
use rath::local::{LocalIssue, LocalMediaOptions};

/// Installs the real pinned pair with an empty PATH, then verifies tampering is diagnosed on reuse.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned platform distribution"]
async fn managed_install() {
    const CHILD: &str = "RATH_MANAGED_INSTALL_TEST_DIR";
    if let Some(dir) = std::env::var_os(CHILD) {
        let options = LocalMediaOptions::default().with_install_if_missing(&dir);
        options.clone().create().await.unwrap();
        options.clone().create().await.unwrap();
        let mut releases = tokio::fs::read_dir(&dir).await.unwrap();
        let release = releases.next_entry().await.unwrap().unwrap();
        tokio::fs::write(release.path().join("ffprobe"), b"tampered")
            .await
            .unwrap();
        let err = options.create().await.unwrap_err();
        assert_eq!(
            err.local_media().unwrap().issue,
            LocalIssue::IntegrityFailure
        );
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let result = tokio::process::Command::new(std::env::current_exe().unwrap())
        .env("PATH", "")
        .env(CHILD, dir.path())
        .args(["--ignored", "--exact", "managed_install", "--nocapture"])
        .output()
        .await
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
