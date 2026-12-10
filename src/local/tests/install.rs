use super::*;

#[cfg(unix)]
/// Two successful installers share a complete, verified winner without overwriting its files.
#[tokio::test]
async fn concurrent_installers_reuse_verified_pair() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("qualified");
    let mut script = String::from(
        "#!/bin/sh\nif [ \"$1\" = -version ]; then echo \"${0##*/} version fixture\"; exit 0; fi\n",
    );
    for (flag, items) in tools::REQUIREMENTS {
        script.push_str(&format!("if [ \"$2\" = {flag} ]; then\n"));
        for item in *items {
            script.push_str(&format!("echo 'X {item}'\n"));
        }
        script.push_str("fi\n");
    }
    let digest = format!("{:x}", Sha256::digest(script.as_bytes()));
    let hashes = [digest.as_str(); 2];
    let fetch = async |stage: &Path| {
        for name in ["ffmpeg", "ffprobe"] {
            tokio::fs::write(stage.join(name), &script)
                .await
                .map_err(io)?;
        }
        Ok(())
    };
    let (a, b) = tokio::join!(
        provision(dir.path(), &target, hashes, &fetch),
        provision(dir.path(), &target, hashes, &fetch)
    );
    assert_eq!(a.unwrap().ffmpeg, b.unwrap().ffmpeg);
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}
/// A clean install must resolve the versioned Linux asset and verify both executable pins on any host.
#[tokio::test]
#[ignore = "requires HTTPS access to the pinned Linux distribution"]
async fn versioned_linux_release_matches_all_pins() {
    assert!(
        LINUX_ORIGIN.starts_with("https://github.com/jellyfin/jellyfin-ffmpeg/releases/download/v")
    );
    let dir = tempfile::tempdir().unwrap();
    install_linux(&reqwest::Client::new(), dir.path())
        .await
        .unwrap();
    for (tool, digest) in [Tool::Ffmpeg, Tool::Ffprobe].into_iter().zip(LINUX_HASHES) {
        verify_file(&dir.path().join(tool.name()), digest)
            .await
            .unwrap();
    }
}

/// Even a member with an expected executable name cannot extract a link.
#[test]
fn archive_rejects_links() {
    let dir = tempfile::tempdir().unwrap();
    let mut archive = tar::Builder::new(Vec::new());
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Symlink);
    header.set_mode(0o755);
    header.set_size(0);
    archive
        .append_link(&mut header, "ffmpeg", "../../other")
        .unwrap();
    let error = extract_entries(dir.path(), &*archive.into_inner().unwrap()).unwrap_err();
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::IntegrityFailure
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

/// A partial download cannot displace an existing tool pair.
#[tokio::test]
async fn preserves_existing_release_on_partial_download() {
    let d = tempfile::tempdir().unwrap();
    let target = d.path().join("release");
    tokio::fs::create_dir(&target).await.unwrap();
    tokio::fs::write(target.join("ffprobe"), b"original")
        .await
        .unwrap();
    let bytes = b"ffmpeg";
    let hash = format!("{:x}", Sha256::digest(bytes));
    let err = provision(d.path(), &target, [&hash, &hash], async |stage| {
        tokio::fs::write(stage.join("ffmpeg"), bytes)
            .await
            .map_err(io)
    })
    .await
    .unwrap_err();
    assert!(matches!(
        err.local_media().unwrap().issue,
        LocalIssue::Io(io::ErrorKind::NotFound, _)
    ));
    assert_eq!(
        tokio::fs::read(target.join("ffprobe")).await.unwrap(),
        b"original"
    );
}
/// Untrusted bytes never become executable or visible as a managed installation.
#[tokio::test]
async fn rejects_bad_digest() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join(MAC_RELEASE);
    let error = provision(dir.path(), &target, ["bad", "hash"], async |p| {
        tokio::fs::write(p.join("ffmpeg"), b"wrong")
            .await
            .map_err(io)
    })
    .await
    .unwrap_err();
    assert_eq!(
        error.local_media().unwrap().issue,
        LocalIssue::IntegrityFailure
    );
    assert!(!target.exists());
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}
/// Download failures retain their diagnostic and cannot publish a partial pair.
#[tokio::test]
async fn propagates_download_error() {
    let dir = tempfile::tempdir().unwrap();
    let err = provision(
        dir.path(),
        &dir.path().join(MAC_RELEASE),
        ["", ""],
        async |_| Err(error(LocalIssue::DownloadFailure, "connection lost")),
    )
    .await
    .unwrap_err();
    assert_eq!(
        err.local_media().unwrap().issue,
        LocalIssue::DownloadFailure
    );
}
