//! Real application-style handoffs and recovery using the scripted capability boundary.
#![cfg(feature = "testing")]

use base64::{Engine, engine::general_purpose::STANDARD};
use rath::{
    ErrorKind, GenerationMetadata, JobOperation, JobReceipt, JobStatus, Provider, ProviderCost,
    RathError, Submission,
    audio::{
        generation::{AudioData, AudioResponse},
        music::{MusicOptions, MusicRequest, MusicSettings},
        speech::{SpeechOptions, SpeechRequest, SpeechResponse},
        voice::VoiceSample,
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest},
    },
    images::{ImageData, ImageOptions, ImagePlan, ImageRequest, ImageResponse},
    llm::{LlmOptions, LlmOutput, LlmResponse, Message, Role, ToolCall, ToolDefinition},
    registry::{InputFields, ProviderRegistry},
    testing::{MockScenario, Reply},
    video::{VideoData, VideoInput, VideoOptions, VideoRequest, VideoResponse},
};
use serde_json::json;
use std::time::Duration;

const IMAGE: &str = "wavespeed:///studio/portrait";
const SPEECH: &str = "fal:///studio/speech";
const VIDEO: &str = "wavespeed:///studio/performance";
const MUSIC: &str = "fal:///studio/music";
const DESIGN: &str = "fal:///studio/design";
const CLONE: &str = "fal:///studio/clone";
const PRIMARY: &str = "openrouter:///studio/director";
const FALLBACK: &str = "openai:///studio/director";
const PNG: &[u8] = include_bytes!("mock_scenario/fixtures/portrait.png");
const WAV: &[u8] = include_bytes!("compatible_models/fixtures/namaste.wav");
const MP4: &[u8] = include_bytes!("mock_scenario/fixtures/shot.mp4");

fn fixture_image() -> ImageData {
    ImageData::Base64 {
        mime_type: "image/png".into(),
        data: STANDARD.encode(PNG),
    }
}
fn fixture_audio() -> AudioData {
    AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: WAV.to_vec(),
    }
}
fn fixture_video() -> VideoData {
    VideoData::Base64 {
        mime_type: "video/mp4".into(),
        data: STANDARD.encode(MP4),
    }
}
fn temporary() -> RathError {
    RathError::new(ErrorKind::Transport, "scripted outage")
}

#[tokio::test]
async fn pending_image_plans_and_real_translator_rules_share_the_validation_boundary() {
    fn mapping(
        model: &str,
        plan: &ImagePlan<'_>,
        fields: &mut InputFields,
    ) -> Result<(), RathError> {
        assert_eq!(model, "studio/portrait");
        assert_eq!(fields.get_native("quality"), Some(&json!("high")));
        match plan {
            ImagePlan::Pending {
                reference_count, ..
            } if *reference_count > 10 => Err(RathError::new(
                ErrorKind::Validation,
                "too many planned references",
            )),
            ImagePlan::Pending { .. } => Ok(()),
            ImagePlan::Complete(request) => fields.insert("prompt", json!(request.prompt())),
        }
    }

    let mock = MockScenario::builder()
        .image(IMAGE)
        .open(
            Reply::ok(()).matching("typed native defaults", |options: &ImageOptions| {
                options.provider_config == Some(json!({"quality":"high"}))
            }),
        )
        .image(IMAGE)
        .validate_with(|plan| {
            if matches!(
                plan,
                ImagePlan::Pending {
                    reference_count: 3,
                    ..
                }
            ) {
                return Err(RathError::new(ErrorKind::Validation, "three is reserved"));
            }
            Ok(())
        })
        .image(IMAGE)
        .generate_image(
            Reply::ok(ImageResponse::new(vec![fixture_image()]))
                .matching("uses the original prompt", |request: &ImageRequest| {
                    request.prompt() == "character"
                }),
        )
        .build()
        .unwrap();
    let registry = mock
        .registry()
        .unwrap()
        .with_image_translator(IMAGE, mapping)
        .unwrap();
    let client = registry
        .image(
            IMAGE,
            ImageOptions::default().with_provider_config(json!({"quality":"high"})),
        )
        .await
        .unwrap();
    let request = ImageRequest::new("character".into());
    client.validate_plan(&request, 2).unwrap();
    assert!(
        client
            .validate_plan(&request, 3)
            .unwrap_err()
            .to_string()
            .contains("three is reserved")
    );
    assert!(
        client
            .validate_plan(&request, 11)
            .unwrap_err()
            .to_string()
            .contains("too many")
    );
    assert_eq!(
        client.generate_image(&request).await.unwrap().images.len(),
        1
    );
    mock.verify().unwrap();
}

#[tokio::test]
async fn audio_receipts_restore_count_and_transcripts_and_reject_incomplete_music() {
    let mock = MockScenario::builder()
        .music(MUSIC)
        .job("music")
        .finish()
        .music(MUSIC)
        .poll(
            "music",
            JobStatus::Succeeded(AudioResponse::new(fixture_audio())),
        )
        .voice_design(DESIGN)
        .job("design")
        .finish()
        .voice_clone(CLONE)
        .job("clone")
        .finish()
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let music = registry
        .music(MUSIC, MusicOptions::default())
        .await
        .unwrap();
    let request =
        MusicRequest::new("score".into()).with_settings(MusicSettings::default().with_count(2));
    let Submission::Queued(receipt) = music.submit(&request).await.unwrap() else {
        panic!("expected music receipt")
    };
    assert!(matches!(
        receipt.operation,
        JobOperation::Music { count: Some(2) }
    ));
    let saved = serde_json::to_string(&receipt).unwrap();
    drop(registry);
    let registry = mock.registry().unwrap();
    let music = registry
        .music(MUSIC, MusicOptions::default())
        .await
        .unwrap();
    let restored: JobReceipt = serde_json::from_str(&saved).unwrap();
    let error = music.poll(&restored).await.unwrap_err();
    assert!(error.to_string().contains("output count"));
    let design = registry
        .voice_design(DESIGN, VoiceDesignOptions::default())
        .await
        .unwrap();
    let Submission::Queued(design) = design
        .submit(&VoiceDesignRequest::new("narrator".into(), "नमस्ते".into()))
        .await
        .unwrap()
    else {
        panic!("expected design receipt")
    };
    let clone = registry
        .voice_clone(CLONE, VoiceCloneOptions::default())
        .await
        .unwrap();
    let sample = VoiceSample::new(fixture_audio()).with_transcript("नमस्ते");
    let Submission::Queued(clone) = clone
        .submit(&VoiceCloneRequest::new(vec![sample]))
        .await
        .unwrap()
    else {
        panic!("expected clone receipt")
    };
    let design: JobReceipt = serde_json::from_slice(&serde_json::to_vec(&design).unwrap()).unwrap();
    let clone: JobReceipt = serde_json::from_slice(&serde_json::to_vec(&clone).unwrap()).unwrap();
    assert!(
        matches!(design.operation, JobOperation::VoiceDesign { transcript: Some(ref text) } if text == "नमस्ते")
    );
    assert!(
        matches!(clone.operation, JobOperation::VoiceClone { transcript: Some(ref text), .. } if text == "नमस्ते")
    );
    mock.verify().unwrap();
}

#[tokio::test(start_paused = true)]
async fn in_flight_timeout_retry_nested_fanout_and_cancellation() {
    let mock = MockScenario::builder()
        .unordered(|s| {
            s.branch(|b| {
                b.unordered(|g| {
                    g.video(VIDEO)
                        .job("slow")
                        .matching("slow scene", |r| r.prompt() == "slow")
                        .after(Duration::from_secs(9))
                        .finish()
                        .speech(SPEECH)
                        .submit(
                            Reply::ok(SpeechResponse::new("audio/wav".into(), WAV.to_vec()))
                                .after(Duration::from_secs(1)),
                        )
                })
                .video(VIDEO)
                .poll("slow", JobStatus::Running { retry_after: None })
            })
            .branch(|b| {
                b.video(VIDEO)
                    .job("second")
                    .matching("second scene", |r| r.prompt() == "second")
                    .finish()
                    .video(VIDEO)
                    .poll("second", Reply::cancelled())
                    .video(VIDEO)
                    .poll("second", Reply::error(temporary()))
                    .video(VIDEO)
                    .poll("second", JobStatus::Running { retry_after: None })
            })
        })
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let slow = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let cancelled = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let speech = registry
        .speech(SPEECH, SpeechOptions::default())
        .await
        .unwrap();
    let start = tokio::time::Instant::now();
    let slow_request = VideoRequest::new("slow".into(), VideoInput::TextToVideo);
    let second_request = VideoRequest::new("second".into(), VideoInput::TextToVideo);
    let speech_request = SpeechRequest::new("नमस्ते".into());
    let (slow_result, retry_result) = tokio::join!(
        async {
            let (job, sound) = tokio::join!(slow.submit(&slow_request), async {
                let result = speech.submit(&speech_request).await.unwrap();
                assert_eq!(start.elapsed(), Duration::from_secs(1));
                assert!(mock.verify().is_err());
                result
            },);
            assert!(matches!(sound, Submission::Complete(_)));
            let job = job.unwrap();
            assert_eq!(start.elapsed(), Duration::from_secs(9));
            slow.poll(&job).await
        },
        async {
            let receipt = cancelled.submit(&second_request).await.unwrap();
            assert!(
                tokio::time::timeout(Duration::from_secs(2), cancelled.poll(&receipt))
                    .await
                    .is_err()
            );
            assert!(cancelled.poll(&receipt).await.is_err());
            cancelled.poll(&receipt).await
        },
    );
    assert!(matches!(slow_result.unwrap(), JobStatus::Running { .. }));
    assert!(matches!(retry_result.unwrap(), JobStatus::Running { .. }));
    mock.verify().unwrap();
}

#[tokio::test(start_paused = true)]
async fn unexpected_cancellation_and_duplicate_submission_while_in_flight_are_reported() {
    let mock = MockScenario::builder()
        .video(VIDEO)
        .job("one")
        .after(Duration::from_secs(10))
        .finish()
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let client = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::default();
    let (timeout, duplicate) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(2), client.submit(&request)),
        async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            client.submit(&request).await
        },
    );
    assert!(timeout.is_err());
    assert!(duplicate.unwrap_err().to_string().contains("unexpected"));
    let error = mock.verify().unwrap_err().to_string();
    assert!(error.contains("cancelled") && error.contains("2 violation"));
    assert_eq!(
        mock.calls().unwrap().iter().filter(|x| x.matched).count(),
        1
    );
}

#[tokio::test]
async fn upload_is_registry_bound_and_reusable_for_following_speech_to_video() {
    let mock = MockScenario::builder()
        .upload_media(VIDEO, Reply::ok("https://example.test/speech.wav".to_owned()).matching_upload("exact speech bytes and MIME", |mime, bytes| mime == "audio/wav" && bytes == WAV))
        .video(VIDEO).job("shot").matching("hosted audio from previous upload", |request| {
            matches!(request.input(), VideoInput::SpeechToVideo { audio: AudioData::Url { url }, .. } if url == "https://example.test/speech.wav")
        }).finish()
        .build().unwrap();
    let registry = mock.registry().unwrap();
    assert!(
        registry
            .upload_media(VIDEO, "application/octet-stream", WAV)
            .await
            .is_err()
    );
    assert!(
        ProviderRegistry::new()
            .upload_media(VIDEO, "audio/wav", WAV)
            .await
            .is_err()
    );
    let url = registry
        .upload_media(VIDEO, "audio/wav", WAV)
        .await
        .unwrap();
    let request = VideoRequest::new(
        "narrate".into(),
        VideoInput::SpeechToVideo {
            image: None,
            audio: AudioData::Url { url },
        },
    );
    let client = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    assert_eq!(client.submit(&request).await.unwrap().id, "shot");
    mock.verify().unwrap();
}

#[tokio::test]
async fn director_to_tools_to_media_to_recovered_video_billing_and_final_movie() {
    #[cfg(feature = "local-media")]
    use rath::processing::{ImageInput, ImageProcessor, ProbeMedia, RenderImage, RenderSequence};
    #[cfg(feature = "local-media")]
    use rath::testing::{Fixture, LocalCall};
    // The workflow uses the injected registry for its normal client construction,
    // carries real media bytes through the handoffs, and saves the paid receipt once.
    let script = MockScenario::builder()
        .llm(PRIMARY).open(Reply::error(temporary()).matching("declared tool", |opts: &LlmOptions| opts.tools.iter().any(|t| t.name == "portrait")))
        .llm(FALLBACK).open(Reply::ok(()).matching_url("primary fallback locator", |url| url.model() == "studio/director" && url.provider() == &Provider::OpenAi).matching("resolved settings", |opts: &LlmOptions| opts.tools.len() == 1 && opts.max_output_tokens == Some(300)))
        .llm(FALLBACK).execute(LlmResponse::new(Provider::OpenAi, LlmOutput::ToolCalls {
            text: None,
            calls: vec![ToolCall::new("tool-01".into(), "portrait".into(), json!({"prompt":"hero"}))],
        }))
        .image(IMAGE).generate_image(Reply::ok(ImageResponse::new(vec![fixture_image()])).matching("tool prompt", |r: &ImageRequest| r.prompt() == "hero"))
        .llm(FALLBACK).execute(Reply::ok(LlmResponse::new(Provider::OpenAi, LlmOutput::Output(json!({"line":"नमस्ते"})))).matching("tool result follows matching call", |messages: &[Message]| {
            matches!(messages.last(), Some(message) if matches!(&message.role, Role::Tool { call_id } if call_id == "tool-01") && message.content == "portrait ready")
                && matches!(messages.get(1).map(|message| &message.role), Some(Role::AssistantToolCalls { calls }) if calls[0].id == "tool-01")
        }))
        .speech(SPEECH).submit(Reply::ok(SpeechResponse::new("audio/wav".into(), WAV.to_vec())).matching("director line", |r: &SpeechRequest| r.text_input().is_ok_and(|text| text == "नमस्ते")))
        .upload_media(VIDEO, Reply::ok("https://example.test/line.wav".to_owned()).matching_upload("narration bytes", |mime, bytes| mime == "audio/wav" && bytes == WAV))
        .video(VIDEO).job("shot-01").matching("portrait and hosted narration", |request| {
            matches!(request.input(), VideoInput::SpeechToVideo {
                image: Some(ImageData::Base64 { data, mime_type }),
                audio: AudioData::Url { url },
            } if STANDARD.decode(data).unwrap() == PNG && mime_type == "image/png" && url == "https://example.test/line.wav")
        }).finish()
        .webhook("shot-ready", Reply::ok("shot-01".to_owned()).matching("callback body", |body: &[u8]| body == b"ready"))
        .video(VIDEO).poll("shot-01", Reply::error(temporary()))
        .webhook("shot-ready", "shot-01")
        .video(VIDEO).poll("shot-01", JobStatus::Succeeded(VideoResponse::new(vec![fixture_video()])
            .with_provider(Provider::WaveSpeed).with_provider_request_id("shot-01")))
        .webhook("shot-ready", "shot-01")
        .billing(Provider::WaveSpeed, "shot-01", None)
        .billing(Provider::WaveSpeed, "shot-01", Some(ProviderCost::new("0.0123456789", "USD").unwrap()));
    #[cfg(feature = "local-media")]
    let script = script.local().render_image(Fixture::bytes(PNG))
        .local().render_sequence(Reply::ok(Fixture::bytes(MP4)).matching_local("assembled generated file", |call| {
            matches!(call, LocalCall::RenderSequence(req) if req.clips.len() == 1 && req.clips[0].file_name().is_some_and(|name| name == "shot.mp4"))
        }));
    let script = script.build().unwrap();

    let registry = script.registry().unwrap();
    let options = LlmOptions::default().with_max_output_tokens(300).with_tools(vec![
        ToolDefinition::new("portrait".into(), "Create a portrait".into(), json!({"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]})),
    ]);
    let director = match registry.llm(PRIMARY, options.clone()).await {
        Ok(client) => client,
        Err(_) => registry.llm(FALLBACK, options).await.unwrap(),
    };
    let mut messages = vec![Message::user("Design a shot")];
    let LlmOutput::ToolCalls { calls, .. } = director.execute(&messages).await.unwrap().output
    else {
        panic!("expected a tool call")
    };
    assert_eq!(calls[0].name, "portrait");
    let image = registry
        .image(IMAGE, ImageOptions::default())
        .await
        .unwrap();
    let prompt = calls[0].args["prompt"].as_str().unwrap();
    let portrait = image
        .generate_image(&ImageRequest::new(prompt.into()))
        .await
        .unwrap()
        .images
        .remove(0);
    let tool_id = calls[0].id.clone();
    messages.push(Message::new(
        Role::AssistantToolCalls { calls },
        String::new(),
    ));
    messages.push(Message::tool_output(tool_id, "portrait ready"));
    let LlmOutput::Output(plan) = director.execute(&messages).await.unwrap().output else {
        panic!("expected a plan")
    };
    let speech = registry
        .speech(SPEECH, SpeechOptions::default())
        .await
        .unwrap();
    let Submission::Complete(narration) = speech
        .submit(&SpeechRequest::new(plan["line"].as_str().unwrap().into()))
        .await
        .unwrap()
    else {
        panic!("expected immediate narration")
    };
    let audio_url = registry
        .upload_media(VIDEO, &narration.mime_type, &narration.data)
        .await
        .unwrap();
    let video = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let job = video
        .submit(&VideoRequest::new(
            "performance".into(),
            VideoInput::SpeechToVideo {
                image: Some(portrait.clone()),
                audio: AudioData::Url { url: audio_url },
            },
        ))
        .await
        .unwrap();
    let saved = serde_json::to_vec(&job).unwrap();
    drop(video);
    drop(registry);
    let registry = script.registry().unwrap();
    let video = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    let job: JobReceipt = serde_json::from_slice(&saved).unwrap();
    let mut completed = None;
    for _ in 0..3 {
        let id = registry
            .verify_webhook("shot-ready", &http::HeaderMap::new(), b"ready")
            .await
            .unwrap();
        assert_eq!(id, job.id);
        if completed.is_none() {
            match video.poll(&job).await {
                Err(error) => assert_eq!(error.kind(), ErrorKind::Transport),
                Ok(JobStatus::Succeeded(output)) => completed = Some(output),
                other => panic!("unexpected job result: {other:?}"),
            }
        }
    }
    let result = completed.unwrap();
    assert!(
        registry
            .fetch_provider_cost(&result)
            .await
            .unwrap()
            .is_none()
    );
    let charge = registry
        .fetch_provider_cost(&result)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(charge, ProviderCost::new("0.0123456789", "USD").unwrap());
    assert!(result.provider_cost().is_none());
    #[cfg(feature = "local-media")]
    {
        let directory = tempfile::tempdir().unwrap();
        let clip = directory.path().join("shot.mp4");
        let final_movie = directory.path().join("movie.mp4");
        let VideoData::Base64 { data, .. } = &result.videos[0] else {
            panic!("expected video bytes")
        };
        tokio::fs::write(&clip, STANDARD.decode(data).unwrap())
            .await
            .unwrap();
        let ImageData::Base64 { data, .. } = portrait else {
            panic!("expected portrait bytes")
        };
        let image = STANDARD.decode(data).unwrap();
        let mut thumbnail = Vec::new();
        let local = script.local();
        local
            .execute(RenderImage::new(ImageInput::Buffer(&image), &mut thumbnail))
            .await
            .unwrap();
        let thumbnail_path = directory.path().join("thumbnail.png");
        tokio::fs::write(&thumbnail_path, &thumbnail).await.unwrap();
        let info = ImageProcessor::new()
            .execute(ProbeMedia::new(&thumbnail_path))
            .await
            .unwrap();
        assert!(info.picture().is_some());
        local
            .execute(RenderSequence::new([clip.as_path()], &final_movie))
            .await
            .unwrap();
        assert_eq!(tokio::fs::read(&final_movie).await.unwrap(), MP4);
    }
    assert_eq!(
        script
            .calls()
            .unwrap()
            .iter()
            .filter(|call| call.operation == "video.submit")
            .count(),
        1
    );
    assert_eq!(
        script
            .calls()
            .unwrap()
            .iter()
            .filter(|call| call.operation == "video.poll")
            .count(),
        2
    );
    script.verify().unwrap();
}

#[tokio::test]
async fn wavespeed_clone_receipt_keeps_the_caller_selected_identity() {
    let model = "wavespeed:///studio/clone";
    let mock = MockScenario::builder()
        .voice_clone(model)
        .job("clone")
        .finish()
        .voice_clone(model)
        .poll(
            "clone",
            JobStatus::Succeeded(rath::audio::voice::Voice::id(
                "wavespeed/minimax",
                "voice1234",
            )),
        )
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    let clone = registry
        .voice_clone(
            model,
            VoiceCloneOptions::default()
                .with_provider_config(json!({"custom_voice_id":"voice1234"})),
        )
        .await
        .unwrap();
    let sample = VoiceSample::new(AudioData::Url {
        url: "https://example.test/input.wav".into(),
    });
    let Submission::Queued(receipt) = clone
        .submit(&VoiceCloneRequest::new(vec![sample]))
        .await
        .unwrap()
    else {
        panic!("expected queued clone")
    };
    let resumed: JobReceipt =
        serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
    assert!(
        matches!(&resumed.operation, JobOperation::VoiceClone { voice_id: Some(id), .. } if id == "voice1234")
    );
    assert!(matches!(
        clone.poll(&resumed).await.unwrap(),
        JobStatus::Succeeded(_)
    ));
    mock.verify().unwrap();
}

#[tokio::test]
async fn explicit_open_expectations_are_strict_for_the_capability() {
    let mock = MockScenario::builder()
        .llm(PRIMARY)
        .open(())
        .build()
        .unwrap();
    let registry = mock.registry().unwrap();
    assert!(registry.llm(FALLBACK, LlmOptions::default()).await.is_err());
    assert!(registry.llm(PRIMARY, LlmOptions::default()).await.is_ok());
    assert!(
        mock.verify()
            .unwrap_err()
            .to_string()
            .contains("unexpected")
    );
}

#[test]
fn invalid_timing_combinations_are_rejected_during_build() {
    assert!(
        MockScenario::builder()
            .llm(PRIMARY)
            .estimate_tokens(Reply::error(temporary()).after(Duration::from_secs(1)))
            .build()
            .is_err()
    );
    assert!(
        MockScenario::builder()
            .video(VIDEO)
            .submit(Reply::cancelled().after(Duration::from_secs(1)))
            .build()
            .is_err()
    );
}

#[cfg(feature = "local-media")]
#[tokio::test]
#[ignore = "requires FFmpeg and ffprobe"]
async fn prerecorded_workflow_media_is_accepted_by_real_processing() {
    use rath::processing::{ImageProcessor, MediaProcessorOptions, ProbeMedia};
    let directory = tempfile::tempdir().unwrap();
    let png = directory.path().join("portrait.png");
    let wav = directory.path().join("speech.wav");
    let mp4 = directory.path().join("shot.mp4");
    tokio::fs::write(&png, PNG).await.unwrap();
    tokio::fs::write(&wav, WAV).await.unwrap();
    tokio::fs::write(&mp4, MP4).await.unwrap();
    let still = ImageProcessor::new()
        .execute(ProbeMedia::new(&png))
        .await
        .unwrap();
    assert!(still.picture().is_some());
    let media = MediaProcessorOptions::default().create().await.unwrap();
    assert!(
        media
            .execute(ProbeMedia::new(&wav))
            .await
            .unwrap()
            .audio()
            .is_some()
    );
    assert!(
        media
            .execute(ProbeMedia::new(&mp4))
            .await
            .unwrap()
            .picture()
            .is_some()
    );
}

#[tokio::test]
async fn explicit_native_video_remains_usable_with_application_translator() {
    let mock = MockScenario::builder()
        .video(VIDEO).job("native").matching("unaltered native payload", |request| matches!(request.input(), VideoInput::Native { payload } if payload == &json!({"image":"https://example.test/frame.png"}))).finish()
        .build().unwrap();
    let registry = mock
        .registry()
        .unwrap()
        .with_video_translator(VIDEO, |_: &str, _: &VideoRequest, _: &mut InputFields| {
            Err(RathError::new(
                ErrorKind::UnsupportedCapability,
                "native only",
            ))
        })
        .unwrap();
    let client = registry
        .video(VIDEO, VideoOptions::default())
        .await
        .unwrap();
    assert!(
        client
            .validate(&VideoRequest::new(
                "portrait".into(),
                VideoInput::TextToVideo
            ))
            .is_err()
    );
    let request = VideoRequest::new(
        String::new(),
        VideoInput::Native {
            payload: json!({"image":"https://example.test/frame.png"}),
        },
    );
    client.validate(&request).unwrap();
    assert_eq!(client.submit(&request).await.unwrap().id, "native");
    mock.verify().unwrap();
}
