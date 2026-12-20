use super::{intersection, matches};

/// Checks every combination of short literal prefixes, suffixes and candidate separators.
/// The longest required intersection witness consists of two ends and two literals per end.
#[test]
fn wildcard_intersection_agrees_with_exhaustive_paths() {
    let mut paths = vec![String::new()];
    for length in 1..=4 {
        for bits in 0..1 << length {
            paths.push(
                (0..length)
                    .map(|i| if bits & (1 << i) == 0 { "a" } else { "b" })
                    .collect::<Vec<_>>()
                    .join("/"),
            );
        }
    }
    let mut patterns = paths[1..].to_vec();
    for head in &paths[..7] {
        for tail in &paths[..7] {
            patterns.push(format!("{head}/**/{tail}").trim_matches('/').to_owned());
        }
    }
    for a in &patterns {
        for b in &patterns {
            let example = intersection(a, b);
            let expected = paths[1..]
                .iter()
                .any(|path| matches(a, path) && matches(b, path));
            assert_eq!(example.is_some(), expected, "{a} and {b}");
            if let Some(example) = example {
                assert!(matches(a, &example) && matches(b, &example));
            }
        }
    }
}

/// Literal boundaries cannot be reused and matching is case sensitive.
#[test]
fn wildcard_consumes_only_whole_segments() {
    for (pattern, model, expected) in [
        ("a/**/a", "a", false),
        ("a/**/a", "a/a", true),
        ("a/**/b", "a/b", true),
        ("a/**/b", "a/x/y/b", true),
        ("**/b", "b", true),
        ("**/b", "ab", false),
        ("a/**", "a", true),
        ("a/**", "ab", false),
        ("**", "A", true),
        ("**", "", false),
        ("studio/**/frames", "studio/Frames", false),
    ] {
        assert_eq!(matches(pattern, model), expected, "{pattern} vs {model}");
    }
}

#[test]
fn preflight_checks_media_without_materializing_data_uris() {
    use crate::images::{ImageData, ImagePlan, ImageRequest, ImageTranslator};
    use crate::video::{VideoInput, VideoRequest, VideoTranslator};
    let image = ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "YWJj".into(),
    };
    let request = ImageRequest::new("Edit".into()).with_references(vec![image.clone()]);
    let plan = ImagePlan::Complete(&request);
    let fields = super::fields_with_mode(
        &ImageTranslator::edit("source"),
        "model",
        &plan,
        None,
        None,
        true,
    )
    .unwrap();
    assert_eq!(fields["source"], "");
    let fields = super::fields_with_mode(
        &ImageTranslator::edit("source"),
        "model",
        &plan,
        None,
        None,
        false,
    )
    .unwrap();
    assert_eq!(fields["source"], "data:image/png;base64,YWJj");
    let request = VideoRequest::new(
        "Animate".into(),
        VideoInput::ImageToVideo {
            start_image: image,
            end_image: None,
        },
    );
    let fields = super::fields_with_mode(
        &VideoTranslator::animate("start"),
        "model",
        &request,
        None,
        None,
        true,
    )
    .unwrap();
    assert_eq!(fields["start"], "");
    let invalid = ImageRequest::new("Edit".into()).with_references(vec![ImageData::Base64 {
        mime_type: "image/png".into(),
        data: "%%%".into(),
    }]);
    assert!(
        super::fields_with_mode(
            &ImageTranslator::edit("source"),
            "model",
            &ImagePlan::Complete(&invalid),
            None,
            None,
            true
        )
        .is_err()
    );
}
