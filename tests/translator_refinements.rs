//! Shared schema encodings and new media roles through public registry/client contracts.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;

use rath::audio::{
    generation::{AudioData, AudioInput},
    music::{MusicDuration, MusicOptions, MusicRequest, MusicSettings, MusicTranslator},
    sound::{SoundOptions, SoundRequest, SoundSettings, SoundTranslator},
    speech::{SpeechInput, SpeechOptions, SpeechRequest, SpeechSettings, SpeechTranslator},
    stt::{SttOptions, SttRequest, SttSettings, SttTranslator},
    voice::{Voice, VoiceData, VoiceSample},
};
use rath::images::{
    Canvas, ImageData, ImageOptions, ImagePlan, ImageRequest, ImageSettings, ImageTranslator,
    ResolutionTier,
};
use rath::registry::{
    CanvasMapping, DurationEncoding, DurationField, FieldPath, InputFields, PromptField,
    SizeEncoding, Translator,
};
use rath::video::{
    DialogueOrder, DialogueSource, ReferenceOrder, VideoData, VideoInput, VideoOptions,
    VideoReference, VideoRequest, VideoSettings, VideoTranslator,
};
use rath::{ErrorKind, RathError, Submission};
use serde_json::{Value, json};

const ENV: &str = "RATH_TRANSLATOR_REFINEMENT_FIXTURE";

fn isolated(name: &str) -> bool {
    if std::env::var(ENV).as_deref() == Ok("synthetic-refinement-credential") {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(ENV, "synthetic-refinement-credential")
            .status()
            .unwrap()
            .success()
    );
    false
}

fn route(scheme: &str, base: &str, model: &str) -> String {
    format!("{scheme}:///{model}?base_url={base}&api_key_env={ENV}")
}
fn img(name: &str) -> ImageData {
    ImageData::Url {
        url: format!("https://media.example/{name}.png"),
    }
}
fn vid(name: &str) -> VideoData {
    VideoData::Url {
        url: format!("https://media.example/{name}.mp4"),
    }
}
fn aud(name: &str) -> AudioData {
    AudioData::Url {
        url: format!("https://media.example/{name}.wav"),
    }
}
fn body(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}
fn map<R>(translator: &impl Translator<R>, req: &R) -> Result<Value, RathError> {
    let mut fields = InputFields::default();
    translator.translate("fixture", req, &mut fields)?;
    Ok(Value::Object(fields.finish()?))
}

#[test]
fn resolution_tiers_share_geometry_without_approximating_dimensions() {
    let geometry = CanvasMapping::default()
        .with_aspect_ratio("aspect_ratio")
        .with_exact_size("canvas_size", SizeEncoding::Array)
        .with_resolution_tiers(FieldPath::nested(["output", "tier"]), ["0.5K", "2K", "4K"]);
    let mapping = ImageTranslator::generate().with_canvas(geometry.clone());
    let request = ImageRequest::new("A bird".into()).with_settings(
        ImageSettings::default()
            .with_canvas(Canvas::aspect_ratio(8, 6))
            .with_resolution(ResolutionTier::new("2k").unwrap()),
    );
    assert_eq!(
        map(&mapping, &ImagePlan::Complete(&request)).unwrap(),
        json!({"prompt":"A bird","aspect_ratio":"4:3","output":{"tier":"2K"}})
    );
    let serialized = serde_json::to_value(&request).unwrap();
    assert_eq!(serialized["settings"]["resolution"], "2k");
    let restored: ImageRequest = serde_json::from_value(serialized).unwrap();
    assert_eq!(restored.settings().resolution().unwrap().as_str(), "2k");
    let old = json!({"canvas":{"type":"exact","width":640,"height":480}});
    let settings: ImageSettings = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(serde_json::to_value(&settings).unwrap(), old);
    let exact = ImageRequest::new("A bird".into()).with_settings(settings.clone());
    assert_eq!(
        map(&mapping, &ImagePlan::Complete(&exact)).unwrap()["canvas_size"],
        json!([640, 480])
    );
    let conflict = exact
        .clone()
        .with_settings(settings.with_resolution(ResolutionTier::new("2K").unwrap()));
    assert_eq!(
        map(&mapping, &ImagePlan::Complete(&conflict))
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    let unknown = request.clone().with_settings(
        ImageSettings::default().with_resolution(ResolutionTier::new("512").unwrap()),
    );
    assert_eq!(
        map(&mapping, &ImagePlan::Complete(&unknown))
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    for defaults in [
        json!({"output":{"tier":null}}),
        json!({"canvas_size":[1280,720]}),
    ] {
        let mut fields = InputFields::new(Some(&defaults), None).unwrap();
        assert_eq!(
            mapping
                .translate("model", &ImagePlan::Complete(&request), &mut fields)
                .unwrap_err()
                .kind(),
            ErrorKind::Validation
        );
    }
    let duplicate = ImageTranslator::generate()
        .with_canvas(CanvasMapping::default().with_resolution_tiers("resolution", ["2K", "2k"]));
    let tier_only = request.clone().with_settings(
        ImageSettings::default().with_resolution(ResolutionTier::new("2K").unwrap()),
    );
    assert_eq!(
        map(&duplicate, &ImagePlan::Complete(&tier_only))
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    assert!(ResolutionTier::new(" ").is_err());
    assert!(serde_json::from_value::<ResolutionTier>(json!("\n1080p")).is_err());
    let video = VideoRequest::new("A bird".into(), VideoInput::TextToVideo).with_settings(
        VideoSettings::default()
            .with_resolution(ResolutionTier::new("4k").unwrap())
            .with_canvas(Canvas::aspect_ratio(16, 9)),
    );
    assert_eq!(
        map(&VideoTranslator::generate().with_canvas(geometry), &video).unwrap()["output"]["tier"],
        "4K"
    );
    assert_eq!(
        map(&VideoTranslator::openrouter(), &video).unwrap()["resolution"],
        "4K"
    );
    assert_eq!(
        map(
            &ImageTranslator::openrouter(),
            &ImagePlan::Complete(&tier_only)
        )
        .unwrap()["resolution"],
        "2K"
    );
}

#[test]
fn typed_geometry_rejects_alternative_native_dimensions() {
    let exact = ImageRequest::new("image".into())
        .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1920, 1080)));
    let mut fields = InputFields::new(Some(&json!({"aspect_ratio":"9:16"})), None).unwrap();
    let error = ImageTranslator::openrouter()
        .translate("fixture", &ImagePlan::Complete(&exact), &mut fields)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("native aspect ratio"));

    let ratio = VideoRequest::new("video".into(), VideoInput::TextToVideo)
        .with_settings(VideoSettings::default().with_canvas(Canvas::aspect_ratio(16, 9)));
    let mut fields = InputFields::new(None, Some(&json!({"size":"1080x1920"}))).unwrap();
    let error = VideoTranslator::openrouter()
        .translate("fixture", &ratio, &mut fields)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Validation);
    assert!(error.message().contains("native exact dimensions"));

    let geometry = CanvasMapping::default()
        .with_ratio_presets("ratio", [(16, 9, "wide")])
        .with_dimensions(
            FieldPath::nested(["size", "width"]),
            FieldPath::nested(["size", "height"]),
        )
        .with_resolution_tiers("tier", ["2K"]);
    let translator = VideoTranslator::generate().with_canvas(geometry);
    let mut fields = InputFields::new(
        Some(&json!({"size":{"width":1080}})),
        Some(&json!({"size":{"mode":"auto"}})),
    )
    .unwrap();
    assert_eq!(
        translator
            .translate("fixture", &ratio, &mut fields)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    let mut fields = InputFields::new(None, Some(&json!({"tier":"2K"}))).unwrap();
    translator
        .translate("fixture", &ratio, &mut fields)
        .unwrap();
    assert_eq!(
        Value::Object(fields.finish().unwrap()),
        json!({"prompt":"video","ratio":"wide","tier":"2K"})
    );
    let tier = ratio.with_settings(
        VideoSettings::default().with_resolution(ResolutionTier::new("2K").unwrap()),
    );
    let mut fields = InputFields::new(Some(&json!({"ratio":"wide"})), None).unwrap();
    translator.translate("fixture", &tier, &mut fields).unwrap();
    assert_eq!(
        Value::Object(fields.finish().unwrap()),
        json!({"prompt":"video","ratio":"wide","tier":"2K"})
    );
}

#[tokio::test]
async fn native_krea_and_gemini_resolution_contracts() {
    if !isolated("native_krea_and_gemini_resolution_contracts") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(json!({"job_id":"krea-image","status":"backlogged"})),
        wire::json(json!({"job_id":"krea-video","status":"scheduled"})),
        wire::json(
            json!({"candidates":[{"finishReason":"STOP","content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a9N8AAAAASUVORK5CYII="}}]}}]}),
        ),
    ]);
    let image = ImageRequest::new("A bird".into()).with_settings(
        ImageSettings::default()
            .with_canvas(Canvas::aspect_ratio(16, 9))
            .with_resolution(ResolutionTier::new("2k").unwrap()),
    );
    let krea = ImageOptions::default()
        .create(&route("krea", &base, "image/krea/krea-3"))
        .await
        .unwrap();
    assert_eq!(
        krea.validate(
            &image
                .clone()
                .with_provider_config(json!({"width":1280,"height":720}))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Validation
    );
    assert!(matches!(
        krea.submit(&image).await.unwrap(),
        Submission::Queued(_)
    ));
    let hailuo = VideoOptions::default()
        .create(&route("krea", &base, "video/minimax/hailuo-02"))
        .await
        .unwrap();
    let video = VideoRequest::new(
        "A bird moves".into(),
        VideoInput::ImageToVideo {
            start_image: img("bird"),
            end_image: None,
        },
    );
    let settings = VideoSettings::default().with_resolution(ResolutionTier::new("1080P").unwrap());
    assert_eq!(
        hailuo
            .validate(
                &video
                    .clone()
                    .with_settings(settings.clone().with_duration_seconds(10))
            )
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    hailuo
        .submit(&video.with_settings(settings.with_duration_seconds(6)))
        .await
        .unwrap();
    let gemini = ImageOptions::default()
        .create(&route("gemini", &base, "gemini-3-pro-image"))
        .await
        .unwrap();
    assert_eq!(
        gemini
            .validate(&image.clone().with_provider_config(
                json!({"generationConfig":{"imageConfig":{"imageSize":"1K"}}})
            ))
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    let unsupported = ImageOptions::default()
        .create(&route("gemini", &base, "gemini-2.5-flash-image"))
        .await
        .unwrap();
    assert_eq!(
        unsupported.validate(&image).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    gemini.generate_image(&image).await.unwrap();
    let calls: Vec<_> = wires.try_iter().collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(body(&calls[0])["resolution"], "2K");
    assert_eq!(body(&calls[1])["resolution"], "1080p");
    assert_eq!(
        body(&calls[2])["generationConfig"]["imageConfig"],
        json!({"imageSize":"2K","aspectRatio":"16:9"})
    );
}

#[tokio::test]
async fn builtin_resolution_tiers_dispatch_verified_provider_spellings() {
    if !isolated("builtin_resolution_tiers_dispatch_verified_provider_spellings") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"wan","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"wan","status":"completed","outputs":["https://media.example/wan.mp4"]}}),
        ),
        wire::json(json!({"images":[{"url":"https://media.example/banana.png"}]})),
        wire::json(json!({"data":[{"url":"https://media.example/qwen.png"}]})),
        wire::json(json!({"id":"veo","status":"pending","polling_url":"/videos/veo"})),
    ]);
    let wan = VideoOptions::default()
        .create(&route(
            "wavespeed",
            &base,
            "wavespeed-ai/wan-2.2/image-to-video",
        ))
        .await
        .unwrap();
    let request = VideoRequest::new(
        "A bird moves".into(),
        VideoInput::ImageToVideo {
            start_image: img("source"),
            end_image: None,
        },
    )
    .with_settings(
        VideoSettings::default()
            .with_duration_seconds(5)
            .with_resolution(ResolutionTier::new("720P").unwrap()),
    );
    let invalid = request.clone().with_settings(
        VideoSettings::default().with_resolution(ResolutionTier::new("1080p").unwrap()),
    );
    assert_eq!(
        wan.validate(&invalid).unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert_eq!(
        wan.validate(
            &request
                .clone()
                .with_provider_config(json!({"resolution":null}))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Validation
    );
    let receipt = wan.submit(&request).await.unwrap();
    let restored = serde_json::from_value(serde_json::to_value(receipt).unwrap()).unwrap();
    assert!(matches!(
        wan.poll(&restored).await.unwrap(),
        rath::JobStatus::Succeeded(_)
    ));
    let banana = ImageOptions::default()
        .create(&route("fal", &base, "fal-ai/nano-banana-2"))
        .await
        .unwrap();
    let image = ImageRequest::new("A bird".into()).with_settings(
        ImageSettings::default()
            .with_resolution(ResolutionTier::new("2k").unwrap())
            .with_canvas(Canvas::aspect_ratio(16, 9)),
    );
    banana
        .generate_image(
            &image
                .clone()
                .with_provider_config(json!({"sync_mode":true})),
        )
        .await
        .unwrap();
    let qwen = ImageOptions::default()
        .create(&route("openrouter", &base, "qwen/qwen-image-3-pro"))
        .await
        .unwrap();
    assert_eq!(
        qwen.validate(
            &image
                .clone()
                .with_provider_config(json!({"size":"1280x720"}))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Validation
    );
    qwen.generate_image(&image).await.unwrap();
    let veo = VideoOptions::default()
        .create(&route("openrouter", &base, "google/veo-3.1"))
        .await
        .unwrap();
    let video = VideoRequest::new("A bird flies".into(), VideoInput::TextToVideo);
    let high_resolution = VideoSettings::default()
        .with_resolution(ResolutionTier::new("4k").unwrap())
        .with_canvas(Canvas::aspect_ratio(16, 9));
    assert_eq!(
        veo.validate(
            &video
                .clone()
                .with_settings(high_resolution.clone().with_duration_seconds(4))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::UnsupportedCapability
    );
    veo.submit(&video.with_settings(high_resolution.with_duration_seconds(8)))
        .await
        .unwrap();
    let wires: Vec<_> = wires.try_iter().collect();
    assert_eq!(wires.len(), 5);
    assert_eq!(body(&wires[0])["resolution"], "720p");
    assert_eq!(body(&wires[2])["resolution"], "2K");
    assert_eq!(body(&wires[2])["aspect_ratio"], "16:9");
    assert_eq!(body(&wires[3])["resolution"], "2K");
    assert_eq!(body(&wires[4])["resolution"], "4K");
}

#[tokio::test]
async fn verified_pilots_send_exact_geometry_and_duration() {
    if !isolated("verified_pilots_send_exact_geometry_and_duration") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(wire::ack("fal-ai/veo3.1")),
        wire::json(json!({"code":200,"data":{"id":"img","status":"created"}})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_video_translator(
            "fal:///fal-ai/veo3.1",
            VideoTranslator::generate()
                .with_duration(
                    DurationField::new("duration")
                        .with_encoding(DurationEncoding::SecondsWithUnit)
                        .with_allowed_values([4.0, 6.0, 8.0]),
                )
                .with_aspect_ratio("aspect_ratio"),
        )
        .unwrap()
        .with_image_translator(
            "wavespeed:///wavespeed-ai/z-image/turbo",
            ImageTranslator::generate().with_canvas(
                CanvasMapping::default().with_exact_size("size", SizeEncoding::TimesSeparated),
            ),
        )
        .unwrap();
    let video = registry
        .video(
            &route("fal", &base, "fal-ai/veo3.1"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let request = VideoRequest::new("A train".into(), VideoInput::TextToVideo);
    assert_eq!(
        video
            .validate(
                &request
                    .clone()
                    .with_settings(VideoSettings::default().with_duration_seconds(5))
            )
            .unwrap_err()
            .kind(),
        ErrorKind::UnsupportedCapability
    );
    video
        .submit(
            &request.with_settings(
                VideoSettings::default()
                    .with_duration_seconds(8)
                    .with_canvas(Canvas::aspect_ratio(32, 18)),
            ),
        )
        .await
        .unwrap();
    let image = registry
        .image(
            &route("wavespeed", &base, "wavespeed-ai/z-image/turbo"),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        image
            .submit(
                &ImageRequest::new("A train".into())
                    .with_settings(ImageSettings::default().with_canvas(Canvas::exact(1024, 768)))
            )
            .await
            .unwrap(),
        Submission::Queued(_)
    ));
    let calls: Vec<_> = wires.try_iter().map(|wire| body(&wire)).collect();
    assert_eq!(
        calls,
        vec![
            json!({"prompt":"A train","duration":"8s","aspect_ratio":"16:9"}),
            json!({"prompt":"A train","size":"1024*768"})
        ]
    );
}

#[test]
fn nested_fields_merge_siblings_and_reject_conflicts() {
    let defaults = json!({"voice_setting":{"emotion":"calm","pitch":2},"literal.key":0});
    let request = json!({"voice_setting":{"emotion":"sad"}});
    let mut fields = InputFields::new(Some(&defaults), Some(&request)).unwrap();
    fields
        .insert_path(
            &FieldPath::nested(["voice_setting", "voice_id"]),
            json!("speaker"),
        )
        .unwrap();
    fields
        .insert_path(&FieldPath::nested(["voice_setting", "speed"]), json!(0.9))
        .unwrap();
    assert!(
        fields
            .insert_path(
                &FieldPath::nested(["voice_setting", "emotion"]),
                json!("calm")
            )
            .is_err()
    );
    assert!(
        fields
            .insert_path(
                &FieldPath::nested(["voice_setting", "speed", "value"]),
                json!(1)
            )
            .is_err()
    );
    assert!(fields.insert("voice_setting", json!({})).is_err());
    assert_eq!(
        Value::Object(fields.finish().unwrap()),
        json!({"voice_setting":{"emotion":"sad","voice_id":"speaker","speed":0.9},"literal.key":0})
    );
    let mut fields = InputFields::default();
    fields.insert("a", json!({})).unwrap();
    assert!(
        fields
            .insert_path(&FieldPath::nested(["a", "b"]), json!(1))
            .is_err()
    );
    let mut fields = InputFields::new(Some(&json!({"a":1})), None).unwrap();
    assert!(
        fields
            .insert_path(&FieldPath::nested(["a", "b"]), json!(1))
            .is_err()
    );
    assert!(
        fields
            .insert_path(&FieldPath::nested([""]), json!(1))
            .is_err()
    );
    let mut fields = InputFields::default();
    fields
        .insert_path(&FieldPath::nested(["model", "id"]), json!("x"))
        .unwrap();
    assert!(fields.finish().is_err());
}

#[test]
fn nested_typed_fields_detect_shadowed_defaults() {
    let overrides = json!({"voice_setting":{"emotion":"happy"}});
    let request =
        SpeechRequest::new("hello".into()).with_settings(SpeechSettings::default().with_speed(0.9));
    let path = FieldPath::nested(["voice_setting", "speed"]);
    let translator = SpeechTranslator::synthesize("text").with_speed(path.clone());
    for defaults in [
        json!({"voice_setting":{"speed":1.7,"emotion":"sad"}}),
        json!({"voice_setting":{"speed":null}}),
        json!({"voice_setting":false}),
    ] {
        let mut fields = InputFields::new(Some(&defaults), Some(&overrides)).unwrap();
        let error = translator
            .translate("fixture", &request, &mut fields)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
        assert!(error.message().contains("voice_setting.speed"));

        let mut fields = InputFields::new(Some(&defaults), Some(&overrides)).unwrap();
        assert_eq!(
            fields.take_native("voice_setting"),
            Some(overrides["voice_setting"].clone())
        );
        translator
            .translate("fixture", &request, &mut fields)
            .unwrap();
        assert_eq!(
            Value::Object(fields.finish().unwrap()),
            json!({"text":"hello","voice_setting":{"speed":0.9}})
        );
    }
}

#[test]
fn duration_and_canvas_controls_do_not_change_semantics() {
    use DurationEncoding::*;
    let req = VideoRequest::new("A train".into(), VideoInput::TextToVideo)
        .with_settings(VideoSettings::default().with_duration_seconds(5));
    for (encoding, expected) in [
        (Seconds, json!(5)),
        (SecondsString, json!("5")),
        (SecondsWithUnit, json!("5s")),
        (Milliseconds, json!(5000)),
    ] {
        let mapper = VideoTranslator::generate().with_duration(
            DurationField::new("length")
                .with_encoding(encoding)
                .with_range(1.0, 5.0),
        );
        assert_eq!(map(&mapper, &req).unwrap()["length"], expected);
    }
    let sound = SoundRequest::new("rain".into())
        .with_settings(SoundSettings::default().with_duration_seconds(1.25));
    assert_eq!(
        map(
            &SoundTranslator::generate("text")
                .with_duration(DurationField::new("length").with_encoding(Milliseconds)),
            &sound
        )
        .unwrap()["length"],
        1250
    );
    let song = MusicRequest::new("piano".into())
        .with_settings(MusicSettings::default().with_duration(MusicDuration::MaxSeconds(12.0)));
    assert!(
        map(
            &MusicTranslator::generate("prompt").with_duration("length"),
            &song
        )
        .is_err()
    );
    let canvas = CanvasMapping::default()
        .with_ratio_presets("image_size", [(16, 9, "landscape_16_9")])
        .with_exact_size("image_size", SizeEncoding::Object);
    let mapper = ImageTranslator::generate().with_canvas(canvas);
    for (value, expected) in [
        (Canvas::aspect_ratio(32, 18), json!("landscape_16_9")),
        (Canvas::exact(1024, 768), json!({"width":1024,"height":768})),
    ] {
        let request = ImageRequest::new("A train".into())
            .with_settings(ImageSettings::default().with_canvas(value));
        assert_eq!(
            map(&mapper, &ImagePlan::Complete(&request)).unwrap()["image_size"],
            expected
        );
    }
    let req = ImageRequest::new("A train".into())
        .with_settings(ImageSettings::default().with_canvas(Canvas::aspect_ratio(3, 2)));
    assert!(map(&mapper, &ImagePlan::Complete(&req)).is_err());
}

#[test]
fn image_roles_and_pending_validation() {
    let mapper = ImageTranslator::masked_edit("image_url", "mask_url");
    let masked =
        ImageRequest::new("Paint the sky".into()).with_masked_edit(img("source"), img("mask"));
    assert_eq!(
        map(&mapper, &ImagePlan::Complete(&masked)).unwrap(),
        json!({"prompt":"Paint the sky","image_url":"https://media.example/source.png","mask_url":"https://media.example/mask.png"})
    );
    assert!(
        map(
            &mapper,
            &ImagePlan::Complete(&masked.with_references(vec![img("extra")]))
        )
        .is_err()
    );
    let mapper = ImageTranslator::edit("image_url").with_prompt(PromptField::Forbidden);
    let source = ImageRequest::new("".into()).with_references(vec![img("source")]);
    assert_eq!(
        map(&mapper, &ImagePlan::Complete(&source)).unwrap(),
        json!({"image_url":"https://media.example/source.png"})
    );
    assert!(
        map(
            &mapper,
            &ImagePlan::Complete(
                &ImageRequest::new("ignore me".into()).with_references(vec![img("source")])
            )
        )
        .is_err()
    );
    let pending = ImageRequest::new("paint".into());
    assert!(
        map(
            &ImageTranslator::edit("source"),
            &ImagePlan::Pending {
                request: &pending,
                reference_count: 1
            }
        )
        .is_ok()
    );
    assert!(
        map(
            &ImageTranslator::edit("source"),
            &ImagePlan::Pending {
                request: &pending,
                reference_count: 2
            }
        )
        .is_err()
    );
    assert!(
        map(
            &ImageTranslator::edit("source"),
            &ImagePlan::Pending {
                request: &source,
                reference_count: 0
            }
        )
        .is_err()
    );
    let router = ImageTranslator::openrouter();
    assert_eq!(
        map(
            &router,
            &ImagePlan::Complete(
                &ImageRequest::new("Edit".into()).with_references(vec![img("source")])
            )
        )
        .unwrap()["input_references"],
        json!([{"type":"image_url","image_url":{"url":"https://media.example/source.png"}}])
    );
}

#[test]
fn mixed_reference_order_is_explicit_and_round_trips() {
    let request = VideoRequest::new("A train".into(), VideoInput::TextToVideo)
        .with_reference(VideoReference::Image(img("one")))
        .with_reference(VideoReference::Audio(aud("two")))
        .with_reference(VideoReference::Image(img("three")));
    let legacy = serde_json::to_value(&request).unwrap();
    assert!(legacy.get("reference_order").is_none());
    let restored: VideoRequest = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(restored.reference_order(), ReferenceOrder::Ordered);
    assert_eq!(serde_json::to_value(&restored).unwrap(), legacy);
    let mapper = VideoTranslator::generate()
        .with_image_references("images")
        .with_audio_references("audios");
    assert!(map(&mapper, &restored).is_err());
    let grouped = restored.with_reference_order(ReferenceOrder::PerKind);
    let grouped: VideoRequest =
        serde_json::from_value(serde_json::to_value(grouped).unwrap()).unwrap();
    assert_eq!(
        map(&mapper, &grouped).unwrap(),
        json!({"prompt":"A train","images":["https://media.example/one.png","https://media.example/three.png"],"audios":["https://media.example/two.wav"]})
    );
    assert!(
        map(
            &VideoTranslator::generate()
                .with_image_reference("img")
                .with_audio_references("audios"),
            &grouped
        )
        .is_err()
    );
    assert_eq!(
        map(
            &VideoTranslator::generate()
                .with_image_references("refs")
                .with_audio_references("refs"),
            &request
        )
        .unwrap()["refs"],
        json!([
            "https://media.example/one.png",
            "https://media.example/two.wav",
            "https://media.example/three.png"
        ])
    );
}

#[tokio::test]
async fn motion_extension_and_dialogue_use_distinct_roles() {
    if !isolated("motion_extension_and_dialogue_use_distinct_roles") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"motion","status":"created"}})),
        wire::json(json!({"code":200,"data":{"id":"extension","status":"created"}})),
        wire::json(json!({"code":200,"data":{"id":"dialogue","status":"created"}})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_video_translator(
            "wavespeed:///kwaivgi/kling-v2.6-pro/motion-control",
            VideoTranslator::motion_transfer("image", "video")
                .with_prompt(PromptField::Required("prompt".into())),
        )
        .unwrap()
        .with_video_translator(
            "wavespeed:///alibaba/wan-2.7/video-extend",
            VideoTranslator::extend("video").with_duration("duration"),
        )
        .unwrap()
        .with_video_translator(
            "wavespeed:///wavespeed-ai/infinitetalk/multi",
            VideoTranslator::dialogue_image("image", ["left_audio", "right_audio"])
                .with_dialogue_order(
                    "order",
                    [
                        (DialogueOrder::Simultaneous, "meanwhile"),
                        (DialogueOrder::Sequential, "left_right"),
                    ],
                ),
        )
        .unwrap();
    let motion = VideoRequest::new(
        "Dance".into(),
        VideoInput::MotionTransfer {
            character_image: img("character"),
            driving_video: vid("performance"),
        },
    );
    let extend = VideoRequest::new(
        "Continue".into(),
        VideoInput::ExtendVideo {
            video: vid("source"),
        },
    )
    .with_settings(VideoSettings::default().with_duration_seconds(5));
    let dialogue = VideoRequest::new(
        "".into(),
        VideoInput::DialogueToVideo {
            source: DialogueSource::Image(img("portrait")),
            tracks: vec![aud("left"), aud("right")],
            order: DialogueOrder::Sequential,
        },
    );
    for (model, req) in [
        ("kwaivgi/kling-v2.6-pro/motion-control", motion),
        ("alibaba/wan-2.7/video-extend", extend),
        ("wavespeed-ai/infinitetalk/multi", dialogue),
    ] {
        let req: VideoRequest = serde_json::from_value(serde_json::to_value(req).unwrap()).unwrap();
        registry
            .video(&route("wavespeed", &base, model), VideoOptions::default())
            .await
            .unwrap()
            .submit(&req)
            .await
            .unwrap();
    }
    let calls: Vec<_> = wires.try_iter().map(|wire| body(&wire)).collect();
    assert_eq!(
        calls,
        vec![
            json!({"image":"https://media.example/character.png","video":"https://media.example/performance.mp4","prompt":"Dance"}),
            json!({"prompt":"Continue","video":"https://media.example/source.mp4","duration":5}),
            json!({"image":"https://media.example/portrait.png","left_audio":"https://media.example/left.wav","right_audio":"https://media.example/right.wav","order":"left_right"})
        ]
    );
    let mapper = VideoTranslator::dialogue_video("video", ["left", "right"])
        .with_dialogue_order("order", [(DialogueOrder::Simultaneous, "meanwhile")]);
    let req = VideoRequest::new(
        "".into(),
        VideoInput::DialogueToVideo {
            source: DialogueSource::Video(vid("source")),
            tracks: vec![aud("left")],
            order: DialogueOrder::Simultaneous,
        },
    );
    assert!(map(&mapper, &req).is_err());
    let req = VideoRequest::new(
        "".into(),
        VideoInput::DialogueToVideo {
            source: DialogueSource::Video(vid("source")),
            tracks: vec![aud("left"), aud("right")],
            order: DialogueOrder::Simultaneous,
        },
    );
    assert_eq!(
        map(&mapper, &req).unwrap(),
        json!({"video":"https://media.example/source.mp4","left":"https://media.example/left.wav","right":"https://media.example/right.wav","order":"meanwhile"})
    );
}

#[tokio::test]
async fn audio_roles_and_nested_voice_fields_reach_fal() {
    if !isolated("audio_roles_and_nested_voice_fields_reach_fal") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(wire::ack("fixture/speech")),
        wire::json(wire::ack("fixture/convert")),
        wire::json(wire::ack("fixture/sound")),
        wire::json(wire::ack("fixture/music")),
        wire::json(wire::ack("fixture/stt")),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_speech_translator(
            "fal:///fixture/speech",
            SpeechTranslator::synthesize("text")
                .with_voice(FieldPath::nested(["voice_setting", "voice_id"]))
                .with_speed(FieldPath::nested(["voice_setting", "speed"])),
        )
        .unwrap()
        .with_speech_translator(
            "fal:///fixture/convert",
            SpeechTranslator::convert("source_audio_url")
                .with_voice_reference("target_voice_audio_url")
                .with_reference_text("ref_text"),
        )
        .unwrap()
        .with_sound_translator(
            "fal:///fixture/sound",
            SoundTranslator::from_video(PromptField::Forbidden, "video_url"),
        )
        .unwrap()
        .with_music_translator(
            "fal:///fixture/music",
            MusicTranslator::from_image("prompt", "image_url").with_lyrics("lyrics"),
        )
        .unwrap()
        .with_stt_translator(
            "fal:///fixture/stt",
            SttTranslator::transcribe("audio_url")
                .with_language_map("language_code", [("hi", "hin")]),
        )
        .unwrap();
    let speech = registry
        .speech(
            &route("fal", &base, "fixture/speech"),
            SpeechOptions::default()
                .with_provider_config(json!({"voice_setting":{"emotion":"sad"}})),
        )
        .await
        .unwrap();
    speech
        .submit(
            &SpeechRequest::new("hello".into())
                .with_voice(Voice::id("fal/fixture/speech", "speaker"))
                .with_settings(SpeechSettings::default().with_speed(0.9)),
        )
        .await
        .unwrap();
    let conversion = registry
        .speech(
            &route("fal", &base, "fixture/convert"),
            SpeechOptions::default(),
        )
        .await
        .unwrap();
    let voice = Voice::new(
        "fal/fixture/convert".into(),
        VoiceData::ReferenceAudio {
            samples: vec![
                VoiceSample::new(rath::audio::generation::AudioData::Bytes {
                    mime_type: "audio/wav".into(),
                    data: vec![1, 2, 3],
                })
                .with_transcript("नमस्ते"),
            ],
        },
    );
    conversion
        .submit(
            &SpeechRequest::new(SpeechInput::SpeechToSpeech {
                audio: aud("source"),
            })
            .with_voice(voice),
        )
        .await
        .unwrap();
    registry
        .sound(
            &route("fal", &base, "fixture/sound"),
            SoundOptions::default(),
        )
        .await
        .unwrap()
        .submit(
            &SoundRequest::new("".into()).with_input(AudioInput::VideoToAudio {
                video: vid("scene"),
            }),
        )
        .await
        .unwrap();
    registry
        .music(
            &route("fal", &base, "fixture/music"),
            MusicOptions::default(),
        )
        .await
        .unwrap()
        .submit(
            &MusicRequest::new("piano".into())
                .with_input(AudioInput::ImageToAudio {
                    image: img("scene"),
                })
                .with_lyrics("रात\nढले"),
        )
        .await
        .unwrap();
    registry
        .stt(&route("fal", &base, "fixture/stt"), SttOptions::default())
        .await
        .unwrap()
        .submit(
            &SttRequest::new("audio/wav".into(), vec![1, 2, 3])
                .with_settings(SttSettings::default().with_language("hi")),
        )
        .await
        .unwrap();
    let calls: Vec<_> = wires.try_iter().map(|wire| body(&wire)).collect();
    assert_eq!(
        calls,
        vec![
            json!({"text":"hello","voice_setting":{"emotion":"sad","voice_id":"speaker","speed":0.9}}),
            json!({"source_audio_url":"https://media.example/source.wav","target_voice_audio_url":"data:audio/wav;base64,AQID","ref_text":"नमस्ते"}),
            json!({"video_url":"https://media.example/scene.mp4"}),
            json!({"prompt":"piano","image_url":"https://media.example/scene.png","lyrics":"रात\nढले"}),
            json!({"audio_url":"data:audio/wav;base64,AQID","language_code":"hin"}),
        ]
    );
}

#[test]
fn openrouter_normalized_new_roles() {
    let mapper = VideoTranslator::openrouter();
    let source = VideoRequest::new(
        "Continue".into(),
        VideoInput::ExtendVideo { video: vid("a") },
    )
    .with_settings(VideoSettings::default().with_duration_seconds(5));
    assert_eq!(
        map(&mapper, &source).unwrap(),
        json!({"prompt":"Continue","task":"extend","duration":5,"input_references":[{"type":"video_url","video_url":{"url":"https://media.example/a.mp4"}}]})
    );
    let speech = VideoRequest::new(
        "".into(),
        VideoInput::SpeechToVideo {
            image: Some(img("a")),
            audio: aud("voice"),
        },
    );
    assert_eq!(
        map(&mapper, &speech).unwrap(),
        json!({"input_references":[{"type":"image_url","image_url":{"url":"https://media.example/a.png"}},{"type":"audio_url","audio_url":{"url":"https://media.example/voice.wav"}}]})
    );
    let image_only = VideoRequest::new(
        "".into(),
        VideoInput::ImageToVideo {
            start_image: img("portrait"),
            end_image: None,
        },
    );
    let payload = map(&mapper, &image_only).unwrap();
    assert!(payload.get("prompt").is_none());
    assert!(payload.get("frame_images").is_some());
    let edit = VideoRequest::new(
        "Fix it".into(),
        VideoInput::VideoToVideo {
            video: vid("a"),
            audio: None,
        },
    );
    assert_eq!(map(&mapper, &edit).unwrap()["task"], "edit");
    let no_prompt = VideoRequest::new(
        "".into(),
        VideoInput::VideoToVideo {
            video: vid("a"),
            audio: None,
        },
    );
    assert_eq!(
        map(&VideoTranslator::openrouter_upscale(), &no_prompt).unwrap(),
        json!({"input_references":[{"type":"video_url","video_url":{"url":"https://media.example/a.mp4"}}]})
    );
    assert!(map(&VideoTranslator::openrouter_upscale(), &edit).is_err());
}

#[tokio::test]
async fn normalized_openrouter_extension_and_upscale_submit() {
    if !isolated("normalized_openrouter_extension_and_upscale_submit") {
        return;
    }
    let (base, wires) = wire::serve(vec![
        wire::json(json!({"id":"extend","polling_url":"/videos/extend","status":"pending"})),
        wire::json(json!({"id":"upscale","polling_url":"/videos/upscale","status":"pending"})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_video_translator(
            "openrouter:///x-ai/grok-imagine-video",
            VideoTranslator::openrouter(),
        )
        .unwrap()
        .with_video_translator(
            "openrouter:///black-forest-labs/flux-video-upscale",
            VideoTranslator::openrouter_upscale(),
        )
        .unwrap();
    let extension = registry
        .video(
            &route("openrouter", &base, "x-ai/grok-imagine-video"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let req = VideoRequest::new(
        "Continue".into(),
        VideoInput::ExtendVideo {
            video: vid("source"),
        },
    )
    .with_settings(VideoSettings::default().with_duration_seconds(5));
    assert_eq!(extension.submit(&req).await.unwrap().id, "extend");
    let upscale = registry
        .video(
            &route("openrouter", &base, "black-forest-labs/flux-video-upscale"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let req = VideoRequest::new(
        "".into(),
        VideoInput::VideoToVideo {
            video: vid("source"),
            audio: None,
        },
    );
    assert_eq!(upscale.submit(&req).await.unwrap().id, "upscale");
    let calls: Vec<_> = wires.try_iter().map(|wire| body(&wire)).collect();
    assert_eq!(
        calls,
        vec![
            json!({"model":"x-ai/grok-imagine-video","prompt":"Continue","task":"extend","duration":5,"input_references":[{"type":"video_url","video_url":{"url":"https://media.example/source.mp4"}}]}),
            json!({"model":"black-forest-labs/flux-video-upscale","input_references":[{"type":"video_url","video_url":{"url":"https://media.example/source.mp4"}}]}),
        ]
    );
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
