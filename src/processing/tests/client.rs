use super::*;
use std::os::unix::fs::PermissionsExt;

/// A non-executable PATH entry cannot shadow a later executable or redirect an explicit path.
#[test]
fn skips_non_executable_path_candidate() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first");
    let second = dir.path().join("second");
    for (path, mode) in [(&first, 0o644), (&second, 0o755)] {
        std::fs::write(path, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }
    assert_eq!(
        find_tool(Tool::Ffmpeg, vec![first.clone(), second.clone()], true).unwrap(),
        second.canonicalize().unwrap()
    );
    let missing = find_tool(Tool::Ffmpeg, vec![first.clone()], true).unwrap_err();
    assert_eq!(
        missing.local_media().unwrap().issue,
        LocalIssue::MissingTool
    );
    assert_eq!(
        find_tool(Tool::Ffmpeg, vec![first.clone()], false).unwrap(),
        first.canonicalize().unwrap()
    );
}
