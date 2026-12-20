//! Portable primary media and supplemental guidance through application-registered video routes.
use super::{body, http, isolated, locator, reply, serve};
use rath::audio::generation::AudioData;
use rath::images::ImageData;
use rath::registry::{InputFields, ProviderRegistry, Translator};
use rath::video::{
    VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest, VideoSettings,
    VideoTranslator,
};
use rath::{ErrorKind, JobStatus};
use serde_json::{Value, json};

fn photo(id: &str) -> ImageData {
    ImageData::Url {
        url: format!("https://media.example/{id}.png"),
    }
}

fn clip() -> VideoData {
    VideoData::Url {
        url: "https://media.example/clip.mp4".into(),
    }
}

fn speech() -> AudioData {
    AudioData::Base64 {
        mime_type: "audio/wav".into(),
        data: "YWJj".into(),
    }
}

fn map(translator: &VideoTranslator, request: &VideoRequest) -> Result<Value, rath::RathError> {
    let mut fields = InputFields::new(None, request.provider_config())?;
    translator.translate("fixture", request, &mut fields)?;
    Ok(Value::Object(fields.finish()?))
}

/// A registered speech route submits a portrait and recording once and retains the original job.
#[tokio::test]
async fn speech_to_video_uses_supplied_recording() {
    if !isolated("video::speech_to_video_uses_supplied_recording") {
        return;
    }
    let (base, wires) = serve(vec![
        reply(http::ack("fal-ai/kling-video")),
        reply(json!({"status":"COMPLETED"})),
        reply(json!({"video":{"url":"https://media.example/avatar.mp4"}})),
    ]);
    let model = "fal-ai/kling-video/ai-avatar/v2/pro";
    let url = locator("fal", &base, model);
    let client = ProviderRegistry::with_builtins()
        .with_video_translator(
            &format!("fal:///{model}"),
            VideoTranslator::speech("image_url", "audio_url"),
        )
        .unwrap()
        .video(&url, VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::new(
        String::new(),
        VideoInput::SpeechToVideo {
            image: Some(ImageData::Url {
                url: "https://media.example/face.jpg".into(),
            }),
            audio: AudioData::Url {
                url: "https://media.example/dialogue.wav".into(),
            },
        },
    );
    client.validate(&request).unwrap();
    let receipt = client
        .with_provider_header("X-Work", "one")
        .unwrap()
        .submit(&request)
        .await
        .unwrap();
    assert_eq!(receipt.provider_model, model);
    let restored = serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    let resumed = VideoOptions::default().create(&url).await.unwrap();
    assert!(matches!(
        resumed.poll(&restored).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].contains("x-work: one"));
    assert_eq!(
        body(&calls[0]),
        json!({"image_url":"https://media.example/face.jpg","audio_url":"https://media.example/dialogue.wav"})
    );
    assert!(
        calls[1..]
            .iter()
            .all(|call| call.starts_with("GET ") && !call.contains("x-work"))
    );
}

/// Source video and ordered image guidance map independently through both queue protocols.
#[tokio::test]
async fn edit_video_and_references_keep_their_roles() {
    if !isolated("video::edit_video_and_references_keep_their_roles") {
        return;
    }
    let registry = ProviderRegistry::with_builtins()
        .with_video_translator(
            "wavespeed:///kwaivgi/kling-video-o3-std/video-edit",
            VideoTranslator::edit("video").with_image_references("images"),
        )
        .unwrap()
        .with_video_translator(
            "fal:///fal-ai/kling-video/o3/pro/video-to-video/edit",
            VideoTranslator::edit("video_url").with_image_references("image_urls"),
        )
        .unwrap();
    let request = VideoRequest::new(
        "Match the lighting".into(),
        VideoInput::VideoToVideo {
            video: clip(),
            audio: None,
        },
    )
    .with_reference(VideoReference::Image(photo("scene")))
    .with_reference(VideoReference::Image(photo("costume")));
    let saved = serde_json::to_value(&request).unwrap();
    assert_eq!(saved["input"]["type"], "video_to_video");
    let restored: VideoRequest = serde_json::from_value(saved).unwrap();
    assert_eq!(restored.references().len(), 2);
    for (scheme, model, source, refs, ack) in [
        (
            "wavespeed",
            "kwaivgi/kling-video-o3-std/video-edit",
            "video",
            "images",
            json!({"code":200,"data":{"id":"edited","status":"created"}}),
        ),
        (
            "fal",
            "fal-ai/kling-video/o3/pro/video-to-video/edit",
            "video_url",
            "image_urls",
            http::ack("fal-ai/kling-video"),
        ),
    ] {
        let (base, wires) = serve(vec![reply(ack)]);
        let client = registry
            .video(&locator(scheme, &base, model), VideoOptions::default())
            .await
            .unwrap();
        client.validate(&restored).unwrap();
        let receipt = client.submit(&restored).await.unwrap();
        assert_eq!(receipt.provider_model, model);
        let sent = wires.try_recv().unwrap();
        assert_eq!(
            body(&sent),
            json!({"prompt":"Match the lighting",(source):"https://media.example/clip.mp4",
            (refs):["https://media.example/scene.png","https://media.example/costume.png"]})
        );
        assert!(wires.try_recv().is_err());
    }
}

/// Speech, frames, edits and text can all carry guidance distinct from their primary inputs.
#[test]
fn guidance_is_independent_of_the_primary_media() {
    let request = |input| {
        VideoRequest::new("Describe".into(), input)
            .with_reference(VideoReference::Image(photo("guide")))
    };
    let portrait = request(VideoInput::SpeechToVideo {
        image: Some(photo("face")),
        audio: speech(),
    });
    let saved = serde_json::to_value(&portrait).unwrap();
    assert_eq!(saved["input"]["type"], "speech_to_video");
    let portrait = serde_json::from_value(saved).unwrap();
    let speech_map = VideoTranslator::speech("portrait", "speech").with_image_references("refs");
    let fields = map(&speech_map, &portrait).unwrap();
    assert_eq!(
        fields,
        json!({"prompt":"Describe","portrait":"https://media.example/face.png","speech":"data:audio/wav;base64,YWJj","refs":["https://media.example/guide.png"]})
    );

    let frames = request(VideoInput::ImageToVideo {
        start_image: photo("opening"),
        end_image: Some(photo("closing")),
    });
    let frame_map = VideoTranslator::frames("first", "last").with_image_references("refs");
    assert_eq!(
        map(&frame_map, &frames).unwrap(),
        json!({"prompt":"Describe","first":"https://media.example/opening.png","last":"https://media.example/closing.png","refs":["https://media.example/guide.png"]})
    );

    let edit = VideoRequest::new(
        "Edit".into(),
        VideoInput::VideoToVideo {
            video: VideoData::Base64 {
                mime_type: "video/mp4".into(),
                data: "YQ==".into(),
            },
            audio: Some(speech()),
        },
    )
    .with_reference(VideoReference::Video(clip()))
    .with_settings(VideoSettings::default().with_generate_audio(false));
    let edit_map = VideoTranslator::edit("source")
        .with_audio("audio")
        .with_video_references("guides")
        .with_generate_audio("synthesize");
    assert_eq!(
        map(&edit_map, &edit).unwrap(),
        json!({"prompt":"Edit","source":"data:video/mp4;base64,YQ==","audio":"data:audio/wav;base64,YWJj","guides":["https://media.example/clip.mp4"],"synthesize":false})
    );

    let direct = VideoRequest::new(
        String::new(),
        VideoInput::SpeechToVideo {
            image: None,
            audio: speech(),
        },
    );
    assert_eq!(
        map(&VideoTranslator::generate().with_audio("audio"), &direct).unwrap(),
        json!({"audio":"data:audio/wav;base64,YWJj"})
    );
    let guidance = VideoRequest::new("Guide".into(), VideoInput::TextToVideo)
        .with_reference(VideoReference::Audio(speech()));
    assert_eq!(
        map(
            &VideoTranslator::generate().with_audio_references("sounds"),
            &guidance
        )
        .unwrap(),
        json!({"prompt":"Guide","sounds":["data:audio/wav;base64,YWJj"]})
    );
}

/// The original saved representation remains intact, including when the common builder appends.
#[test]
fn saved_references_have_one_authoritative_list() {
    let saved = json!({"prompt":"Look","input":{"type":"reference_to_video","references":[VideoReference::Image(photo("a"))]},"webhook_url":null,"provider_config":null});
    let legacy: VideoRequest = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(serde_json::to_value(&legacy).unwrap(), saved);
    let legacy = legacy.with_reference(VideoReference::Image(photo("b")));
    let current = VideoRequest::new("Look".into(), VideoInput::TextToVideo)
        .with_reference(VideoReference::Image(photo("a")))
        .with_reference(VideoReference::Image(photo("b")));
    let mapper = VideoTranslator::references("images");
    assert_eq!(
        map(&mapper, &legacy).unwrap(),
        map(&mapper, &current).unwrap()
    );
    let mut duplicate = serde_json::to_value(&legacy).unwrap();
    assert!(duplicate.get("references").is_none());
    duplicate["references"] = json!([VideoReference::Image(photo("other"))]);
    let malformed = serde_json::from_value(duplicate).unwrap();
    assert_eq!(
        map(&mapper, &malformed).unwrap_err().kind(),
        ErrorKind::Validation
    );
}

/// A mapping cannot ignore audio, reorder mixed guidance, overwrite a native setting or steal a transport field.
#[test]
fn flat_mappings_fail_closed() {
    let editing = VideoRequest::new(
        "Edit".into(),
        VideoInput::VideoToVideo {
            video: clip(),
            audio: Some(speech()),
        },
    );
    let mapper = VideoTranslator::edit("source");
    assert_eq!(
        map(&mapper, &editing).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    for key in ["source", "prompt", "webhook_url", ""] {
        assert_eq!(
            map(&mapper.clone().with_audio(key), &editing)
                .unwrap_err()
                .kind(),
            ErrorKind::Validation
        );
    }
    let mapper = mapper
        .with_audio("speech")
        .with_image_references("images")
        .with_video_references("clips");
    let collision = editing.clone().with_provider_config(json!({"speech":null}));
    assert_eq!(
        map(&mapper, &collision).unwrap_err().kind(),
        ErrorKind::Validation
    );
    let mixed = editing
        .with_reference(VideoReference::Image(photo("a")))
        .with_reference(VideoReference::Video(clip()));
    assert_eq!(
        map(&mapper, &mixed).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    let plain = VideoRequest::new("Describe".into(), VideoInput::TextToVideo);
    assert_eq!(
        map(&VideoTranslator::references("images"), &plain)
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    let missing = VideoRequest::new(
        String::new(),
        VideoInput::SpeechToVideo {
            image: None,
            audio: speech(),
        },
    );
    assert_eq!(
        map(&VideoTranslator::speech("face", "sound"), &missing)
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
}

/// Invalid media, native overrides and unsupported roles fail before either submission path reaches HTTP.
#[tokio::test]
async fn invalid_video_media_never_dispatches() {
    if !isolated("video::invalid_video_media_never_dispatches") {
        return;
    }
    let (base, wires) = serve(vec![reply(json!({}))]);
    let client = ProviderRegistry::with_builtins()
        .with_video_translator(
            "wavespeed:///studio/**",
            VideoTranslator::edit("clip").with_audio("sound"),
        )
        .unwrap()
        .video(
            &locator("wavespeed", &base, "studio/edit"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let edit =
        |video, audio| VideoRequest::new("Edit".into(), VideoInput::VideoToVideo { video, audio });
    let invalid = |mime: &str, data: &str| AudioData::Base64 {
        mime_type: mime.into(),
        data: data.into(),
    };
    for (request, kind) in [
        (
            edit(
                VideoData::Url {
                    url: "https://user:secret@media.example/clip".into(),
                },
                None,
            ),
            ErrorKind::Validation,
        ),
        (
            edit(
                VideoData::Base64 {
                    mime_type: "image/png".into(),
                    data: "YQ==".into(),
                },
                None,
            ),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), Some(invalid("audio/wav", "secret!"))),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), Some(invalid("audio/wav", "YQ==Yg=="))),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), Some(invalid("video/mp4", "YQ=="))),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), Some(invalid("audio/", "YQ=="))),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), Some(invalid("audio/wav", ""))),
            ErrorKind::Validation,
        ),
        (
            edit(clip(), None).with_reference(VideoReference::Image(photo("style"))),
            ErrorKind::UnsupportedCapability,
        ),
        (
            edit(clip(), None).with_provider_config(json!({"clip":null})),
            ErrorKind::Validation,
        ),
        (
            VideoRequest::new(String::new(), VideoInput::Native { payload: json!({}) })
                .with_reference(VideoReference::Video(clip())),
            ErrorKind::Validation,
        ),
    ] {
        for error in [
            client.validate(&request).unwrap_err(),
            client.submit(&request).await.unwrap_err(),
            client
                .with_provider_header("X-Work", "sensitive")
                .unwrap()
                .submit(&request)
                .await
                .unwrap_err(),
        ] {
            assert_eq!(error.kind(), kind, "{error}");
            assert!(!format!("{error:?}").contains("secret"));
        }
    }
    assert!(wires.try_recv().is_err());
}

/// An explicitly shared array retains interleaved guidance and keeps it separate from frames.
#[test]
fn mixed_guidance_preserves_order_when_mapped_to_one_array() {
    let request = VideoRequest::new(
        "Guide".into(),
        VideoInput::ImageToVideo {
            start_image: photo("first"),
            end_image: None,
        },
    )
    .with_reference(VideoReference::Image(photo("style")))
    .with_reference(VideoReference::Video(clip()))
    .with_reference(VideoReference::Audio(speech()))
    .with_reference(VideoReference::Image(photo("actor")));
    let mapping = VideoTranslator::animate("image")
        .with_image_references("guidance")
        .with_video_references("guidance")
        .with_audio_references("guidance");
    let restored = serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
    assert_eq!(
        map(&mapping, &restored).unwrap(),
        json!({
            "prompt":"Guide", "image":"https://media.example/first.png",
            "guidance":["https://media.example/style.png","https://media.example/clip.mp4",
                "data:audio/wav;base64,YWJj","https://media.example/actor.png"]
        })
    );
}
