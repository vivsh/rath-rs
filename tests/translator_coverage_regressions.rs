//! Regression cases from provider-request and completion schemas inspected in the media audit.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;

use rath::{
    ErrorKind, GenerationMetadata, JobReceipt, JobStatus, Submission,
    audio::{
        generation::{AudioData, AudioFormat, AudioInput},
        sound::{SoundOptions, SoundRequest, SoundSettings, SoundTranslator},
        speech::{SpeechOptions, SpeechRequest, SpeechTranslator},
        stt::{SttOptions, SttRequest, SttSettings},
    },
    images::{ImageData, ImageFormat, ImageOptions, ImageRequest, ImageSettings, ImageTranslator},
    registry::PromptField,
    video::{VideoData, VideoInput, VideoOptions, VideoRequest, VideoTranslator},
};
use serde_json::{Value, json};

const ENV: &str = "RATH_COVERAGE_FIXTURE";
const KEY: &str = "synthetic-coverage-key";

fn isolated(name: &str) -> bool {
    if std::env::var(ENV).as_deref() == Ok(KEY) {
        return true;
    }
    assert!(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(ENV, KEY)
            .status()
            .unwrap()
            .success()
    );
    false
}
fn route(provider: &str, base: &str, model: &str) -> String {
    format!("{provider}:///{model}?base_url={base}&api_key_env={ENV}")
}
fn body(request: &str) -> Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}
fn audio() -> AudioData {
    AudioData::Url {
        url: "https://media.example/source.wav".into(),
    }
}
fn receipt<T>(value: Submission<T>) -> JobReceipt {
    match value {
        Submission::Queued(receipt) => receipt,
        _ => panic!("expected queue receipt"),
    }
}

#[tokio::test]
async fn wavespeed_scribe_preserves_diarized_transcript_on_restart() {
    if !isolated("wavespeed_scribe_preserves_diarized_transcript_on_restart") {
        return;
    }
    // Both live Scribe versions returned this one-object output shape, including word timing.
    let transcript = json!({"audio_duration_secs":11.0,"language_code":"eng","language_probability":0.99,
        "text":"A bird sings.","transcription_id":"transcript-1","words":[{"text":"A","type":"word","speaker_id":"speaker_0","start":0.0,"end":0.2,"logprob":-0.1}]});
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"scribe-v2","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"scribe-v2","status":"completed","outputs":[{"words":[]}]}}),
        ),
        wire::json(
            json!({"code":200,"data":{"id":"scribe-v2","status":"completed","outputs":[transcript.clone()]}}),
        ),
        wire::json(json!({"code":200,"data":{"id":"scribe-v3","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"scribe-v3","status":"completed","outputs":[transcript.clone()]}}),
        ),
    ]);
    for version in ["scribe-v2", "scribe-v3"] {
        let locator = route("wavespeed", &base, &format!("elevenlabs/{version}"));
        let client = SttOptions::default().create(&locator).await.unwrap();
        let request = SttRequest::from_audio(audio())
            .with_settings(SttSettings::default().with_language("en"))
            .with_provider_config(json!({"diarize":true}));
        assert_eq!(
            client
                .validate(
                    &request
                        .clone()
                        .with_provider_config(json!({"language_code":null}))
                )
                .unwrap_err()
                .kind(),
            ErrorKind::Validation
        );
        let submitted = receipt(client.submit(&request).await.unwrap());
        let saved = serde_json::to_string(&submitted).unwrap();
        drop(client);
        let restored = SttOptions::default().create(&locator).await.unwrap();
        let receipt = serde_json::from_str(&saved).unwrap();
        if version == "scribe-v2" {
            assert_eq!(
                restored.poll(&receipt).await.unwrap_err().kind(),
                ErrorKind::InvalidResponse
            );
        }
        let JobStatus::Succeeded(output) = restored.poll(&receipt).await.unwrap() else {
            panic!("expected transcript")
        };
        assert_eq!(output.text, "A bird sings.");
        assert_eq!(output.raw_metadata.unwrap()["outputs"][0], transcript);
    }
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 5);
    for index in [0, 3] {
        assert_eq!(
            body(&calls[index]),
            json!({"audio":"https://media.example/source.wav", "language_code":"en", "diarize":true})
        );
    }
}

#[tokio::test]
async fn wavespeed_public_whisper_and_lyrics_result_shapes() {
    if !isolated("wavespeed_public_whisper_and_lyrics_result_shapes") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"whisper","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"whisper","status":"completed","outputs":[{"text":"नमस्ते","words":[{"word":"नमस्ते","start":0.1}]}]}}),
        ),
        wire::json(json!({"code":200,"data":{"id":"turbo","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"turbo","status":"completed","outputs":[{"text":"selamat"}]}}),
        ),
        wire::json(json!({"code":200,"data":{"id":"lyrics","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"lyrics","status":"completed","outputs":[{"lyrics":"verse\nchorus"}]}}),
        ),
    ]);
    for (model, code, text, id, want) in [
        (
            "wavespeed-ai/openai-whisper",
            Some("hi"),
            "नमस्ते",
            "whisper",
            Some("hi"),
        ),
        (
            "wavespeed-ai/openai-whisper-turbo",
            Some("jv"),
            "selamat",
            "turbo",
            Some("jw"),
        ),
        (
            "wavespeed-ai/heartmula/transcribe-lyrics",
            None,
            "verse\nchorus",
            "lyrics",
            None,
        ),
    ] {
        let locator = route("wavespeed", &base, model);
        let client = SttOptions::default().create(&locator).await.unwrap();
        let request = SttRequest::from_audio(audio());
        assert!(
            client
                .validate(
                    &request
                        .clone()
                        .with_settings(SttSettings::default().with_language("zz"))
                )
                .is_err()
        );
        let request = match code {
            Some(code) => request.with_settings(SttSettings::default().with_language(code)),
            None => request,
        };
        let job = receipt(client.submit(&request).await.unwrap());
        let saved = serde_json::to_vec(&job).unwrap();
        drop(client);
        let restored = SttOptions::default().create(&locator).await.unwrap();
        let JobStatus::Succeeded(result) = restored
            .poll(&serde_json::from_slice(&saved).unwrap())
            .await
            .unwrap()
        else {
            panic!("expected transcript")
        };
        assert_eq!(result.text, text);
        assert_eq!(result.provider_request_id(), Some(id));
        let submit = calls.recv().unwrap();
        let payload = body(&submit);
        assert_eq!(payload["audio"], "https://media.example/source.wav");
        assert_eq!(payload.get("language").and_then(Value::as_str), want);
        assert!(calls.recv().unwrap().starts_with("GET /predictions/"));
        if id == "whisper" {
            assert_eq!(
                result.raw_metadata.unwrap()["outputs"][0]["words"][0]["start"],
                0.1
            );
            assert!(
                restored
                    .validate(&SttRequest::from_audio(AudioData::Url {
                        url: "http://media.example/a.wav".into()
                    }))
                    .is_err()
            );
        }
    }
    assert!(
        SttOptions::default()
            .create(&route(
                "wavespeed",
                &base,
                "elevenlabs/unverified-transcriber"
            ))
            .await
            .is_err()
    );
    assert!(calls.try_recv().is_err());
}

#[tokio::test]
async fn registered_fal_audio_file_and_inline_speech_results() {
    if !isolated("registered_fal_audio_file_and_inline_speech_results") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("fal-ai/deepfilternet3")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(
            json!({"audio_file":{"url":"https://media.example/clean.wav","content_type":"audio/wav"}}),
        ),
        wire::json(wire::ack("fal-ai/deepfilternet3")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(
            json!({"audio_file":{"url":"data:audio/wav;base64,d2F2ZQ==","content_type":"audio/wav"}}),
        ),
        wire::json(wire::ack("fal-ai/f5-tts")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(
            json!({"audio_url":{"url":"data:audio/wav;base64,d2F2ZQ==","content_type":"audio/wav"}}),
        ),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_sound_translator(
            "fal:///fal-ai/deepfilternet3",
            SoundTranslator::edit(PromptField::Forbidden, "audio_url").with_format("audio_format"),
        )
        .unwrap()
        .with_speech_translator(
            "fal:///fal-ai/f5-tts",
            SpeechTranslator::synthesize("gen_text"),
        )
        .unwrap();
    let sound = registry
        .sound(
            &route("fal", &base, "fal-ai/deepfilternet3"),
            SoundOptions::default(),
        )
        .await
        .unwrap();
    let request = SoundRequest::new(String::new())
        .with_input(AudioInput::AudioToAudio { audio: audio() })
        .with_settings(SoundSettings::default().with_format(AudioFormat::Wav));
    let JobStatus::Succeeded(output) = sound
        .poll(&receipt(sound.submit(&request).await.unwrap()))
        .await
        .unwrap()
    else {
        panic!("expected file")
    };
    assert_eq!(
        output.single_audio().unwrap(),
        &AudioData::Url {
            url: "https://media.example/clean.wav".into()
        }
    );
    let JobStatus::Succeeded(output) = sound
        .poll(&receipt(sound.submit(&request).await.unwrap()))
        .await
        .unwrap()
    else {
        panic!("expected inline file")
    };
    assert_eq!(
        output.single_audio().unwrap(),
        &AudioData::Base64 {
            mime_type: "audio/wav".into(),
            data: "d2F2ZQ==".into()
        }
    );
    // The registered F5 mapping uses the same response decoder as other translated speech routes.
    let speech = registry
        .speech(
            &route("fal", &base, "fal-ai/f5-tts"),
            SpeechOptions::default(),
        )
        .await
        .unwrap();
    let JobStatus::Succeeded(output) = speech
        .poll(&receipt(
            speech
                .submit(&SpeechRequest::new("hello".into()))
                .await
                .unwrap(),
        ))
        .await
        .unwrap()
    else {
        panic!("expected inline speech")
    };
    assert_eq!(output.data, b"wave");
    assert_eq!(output.mime_type, "audio/wav");
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 9);
    assert_eq!(
        body(&calls[0]),
        json!({"audio_url":"https://media.example/source.wav","audio_format":"wav"})
    );
    assert_eq!(body(&calls[6]), json!({"gen_text":"hello"}));
}

#[tokio::test]
async fn fal_media_results_validate_every_inline_and_hosted_file() {
    if !isolated("fal_media_results_validate_every_inline_and_hosted_file") {
        return;
    }
    let (base, calls) = wire::serve(vec![
        wire::json(
            json!({"images":[{"url":"data:image/jpeg;base64,/9j/","content_type":"image/jpeg"}]}),
        ),
        wire::json(
            json!({"images":[{"url":"https://media.example/ok.jpg"},{"url":"data:image/jpeg;base64,!"}]}),
        ),
        wire::json(json!({"images":[{"url":"https://media.example/synthetic-coverage-key.jpg"}]})),
        wire::json(wire::ack("fal-ai/film")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"video":{"url":"data:video/mp4;base64,dmlkZW8="}})),
        wire::json(wire::ack("fal-ai/film")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"videos":[{"url":"https://media.example/ok.mp4"},{"unknown":true}]})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_image_translator(
            "fal:///blackforestlabs/flux-3.1/text-to-image",
            ImageTranslator::generate().with_format("output_format"),
        )
        .unwrap()
        .with_video_translator(
            "fal:///fal-ai/film/video",
            VideoTranslator::edit("video_url").with_prompt(PromptField::Forbidden),
        )
        .unwrap();
    let image = registry
        .image(
            &route("fal", &base, "blackforestlabs/flux-3.1/text-to-image"),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    let request = ImageRequest::new("a photo".into())
        .with_settings(ImageSettings::default().with_format(ImageFormat::Jpeg))
        .with_provider_config(json!({"sync_mode":true}));
    let output = image.generate_image(&request).await.unwrap();
    assert!(
        matches!(&output.images[0],ImageData::Base64{mime_type,data} if mime_type=="image/jpeg" && data=="/9j/")
    );
    for _ in 0..2 {
        let err = image.generate_image(&request).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidResponse);
        assert!(!format!("{err:?}").contains(KEY));
    }
    let video = registry
        .video(
            &route("fal", &base, "fal-ai/film/video"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let request = VideoRequest::new(
        String::new(),
        VideoInput::VideoToVideo {
            video: VideoData::Url {
                url: "https://media.example/source.mp4".into(),
            },
            audio: None,
        },
    );
    let JobStatus::Succeeded(output) = video
        .poll(&video.submit(&request).await.unwrap())
        .await
        .unwrap()
    else {
        panic!("expected video")
    };
    assert!(
        matches!(&output.videos[0],VideoData::Base64{mime_type,data} if mime_type=="video/mp4" && data=="dmlkZW8=")
    );
    assert_eq!(
        video
            .poll(&video.submit(&request).await.unwrap())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidResponse
    );
    assert_eq!(calls.try_iter().count(), 9);
}

#[tokio::test]
async fn fal_hosted_media_checks_both_declared_mime_aliases() {
    if !isolated("fal_hosted_media_checks_both_declared_mime_aliases") {
        return;
    }
    let image_url = "https://media.example/file";
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"images":[{"url":image_url,"content_type":"audio/mpeg"}]})),
        wire::json(
            json!({"images":[{"url":image_url,"content_type":null,"mime_type":"video/mp4"}]}),
        ),
        wire::json(
            json!({"images":[{"url":image_url,"content_type":"image/jpeg","mime_type":"image/png"}]}),
        ),
        wire::json(json!({"images":[{"url":image_url,"content_type":"image/"}]})),
        wire::json(json!({"images":[{"url":image_url,"content_type":7}]})),
        wire::json(
            json!({"images":[{"url":"data:image/jpeg;base64,/9j/","content_type":"application/octet-stream"}]}),
        ),
        wire::json(
            json!({"images":[{"url":image_url,"content_type":"Image/PNG","mime_type":"image/png"},{"url":image_url,"content_type":"application/octet-stream"},{"url":image_url}]}),
        ),
        wire::json(wire::ack("fal-ai/fixture-video")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"video":{"url":"https://media.example/file","mime_type":"image/png"}})),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"video":{"url":"https://media.example/file","mime_type":"video/mp4"}})),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_image_translator("fal:///fal-ai/fixture-image", ImageTranslator::generate())
        .unwrap()
        .with_video_translator("fal:///fal-ai/fixture-video", VideoTranslator::generate())
        .unwrap();
    let image = registry
        .image(
            &route("fal", &base, "fal-ai/fixture-image"),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    let request = ImageRequest::new("photo".into());
    for _ in 0..6 {
        assert_eq!(
            image.generate_image(&request).await.unwrap_err().kind(),
            ErrorKind::InvalidResponse
        );
    }
    let output = image.generate_image(&request).await.unwrap();
    assert_eq!(output.images.len(), 3);
    assert!(
        output
            .images
            .iter()
            .all(|image| matches!(image, ImageData::Url {url} if url == image_url))
    );
    let video = registry
        .video(
            &route("fal", &base, "fal-ai/fixture-video"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let job = video
        .submit(&VideoRequest::new("video".into(), VideoInput::TextToVideo))
        .await
        .unwrap();
    assert_eq!(
        video.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let JobStatus::Succeeded(output) = video.poll(&job).await.unwrap() else {
        panic!("expected video")
    };
    assert!(matches!(output.videos.as_slice(), [VideoData::Url {url}] if url == image_url));
    assert_eq!(calls.try_iter().count(), 12);
}

#[tokio::test]
async fn fal_audio_array_checks_every_singular_alias_on_poll() {
    if !isolated("fal_audio_array_checks_every_singular_alias_on_poll") {
        return;
    }
    let first = "https://media.example/one.wav";
    let second = "https://media.example/two.wav";
    let tracks =
        json!([{"url":first,"content_type":"audio/wav"},{"url":second,"content_type":"audio/wav"}]);
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("fal-ai/fixture-sound")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"audios":tracks,"audio_file":{"url":second,"content_type":"audio/wav"}})),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"audios":tracks,"audio_url":second})),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"audios":tracks,"audio_url":{"unexpected":true}})),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(
            json!({"audios":tracks,"audio":{"url":first},"audio_file":{"url":first},"audio_url":first}),
        ),
    ]);
    let registry = crate::catalog_fixture::registry()
        .with_sound_translator(
            "fal:///fal-ai/fixture-sound",
            SoundTranslator::generate("prompt"),
        )
        .unwrap();
    let locator = route("fal", &base, "fal-ai/fixture-sound");
    let sound = registry
        .sound(&locator, SoundOptions::default())
        .await
        .unwrap();
    let job = receipt(
        sound
            .submit(&SoundRequest::new("sound".into()))
            .await
            .unwrap(),
    );
    for alias in ["audio_file", "audio_url"] {
        let error = sound.poll(&job).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidResponse);
        assert!(error.message().contains(alias));
    }
    assert_eq!(
        sound.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let saved = serde_json::to_vec(&job).unwrap();
    drop(sound);
    let sound = registry
        .sound(&locator, SoundOptions::default())
        .await
        .unwrap();
    let JobStatus::Succeeded(output) = sound
        .poll(&serde_json::from_slice(&saved).unwrap())
        .await
        .unwrap()
    else {
        panic!("expected tracks")
    };
    assert_eq!(
        output.audios(),
        &[
            AudioData::Url { url: first.into() },
            AudioData::Url { url: second.into() }
        ]
    );
    assert_eq!(calls.try_iter().count(), 9);
}

#[tokio::test]
async fn openrouter_reusable_image_preset_maps_documented_output_format() {
    if !isolated("openrouter_reusable_image_preset_maps_documented_output_format") {
        return;
    }
    let (base, calls) = wire::serve(vec![wire::json(
        json!({"data":[{"b64_json":"/9j/","media_type":"image/jpeg"}]}),
    )]);
    let registry = crate::catalog_fixture::registry()
        .with_image_translator(
            "openrouter:///black-forest-labs/flux-3-1-image",
            ImageTranslator::openrouter(),
        )
        .unwrap();
    let client = registry
        .image(
            &route("openrouter", &base, "black-forest-labs/flux-3-1-image"),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    let response = client
        .generate_image(
            &ImageRequest::new("A photo".into())
                .with_settings(ImageSettings::default().with_format(ImageFormat::Jpeg)),
        )
        .await
        .unwrap();
    assert!(
        matches!(&response.images[0],ImageData::Base64{mime_type,..} if mime_type=="image/jpeg")
    );
    assert_eq!(
        body(&calls.recv().unwrap()),
        json!({"model":"black-forest-labs/flux-3-1-image","prompt":"A photo","output_format":"jpeg"})
    );
}

#[tokio::test]
async fn openrouter_single_purpose_edit_omits_unsupported_task() {
    if !isolated("openrouter_single_purpose_edit_omits_unsupported_task") {
        return;
    }
    let (base, calls) = wire::serve(vec![wire::json(json!({
        "id":"editor","status":"pending","polling_url":"/videos/editor"
    }))]);
    let registry = crate::catalog_fixture::registry()
        .with_video_translator(
            "openrouter:///runway/aleph-2",
            VideoTranslator::openrouter_implicit_task(),
        )
        .unwrap();
    let client = registry
        .video(
            &route("openrouter", &base, "runway/aleph-2"),
            VideoOptions::default(),
        )
        .await
        .unwrap();
    let request = VideoRequest::new(
        "Change the scene to winter".into(),
        VideoInput::VideoToVideo {
            video: VideoData::Url {
                url: "https://media.example/source.mp4".into(),
            },
            audio: None,
        },
    );
    let _ = client.submit(&request).await.unwrap();
    assert_eq!(
        body(&calls.recv().unwrap()),
        json!({"model":"runway/aleph-2","prompt":"Change the scene to winter","input_references":[{"type":"video_url","video_url":{"url":"https://media.example/source.mp4"}}]})
    );
}

#[tokio::test]
async fn wavespeed_minimax_voice_id_survives_restart_and_is_usable_for_speech() {
    if !isolated("wavespeed_minimax_voice_id_survives_restart_and_is_usable_for_speech") {
        return;
    }
    use rath::{
        JobOperation,
        audio::{
            voice::{Voice, VoiceSample},
            voice_clone::{VoiceCloneOptions, VoiceCloneRequest, VoiceCloneSettings},
        },
    };
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"clone","status":"created"}})),
        wire::json(json!({"code":200,"data":{"id":"clone","status":"processing"}})),
        wire::json(json!({"code":200,"data":{"id":"clone","status":"completed","outputs":[]}})),
        wire::json(
            json!({"code":200,"data":{"id":"clone","status":"completed","outputs":["https://media.example/preview.mp3"]}}),
        ),
        wire::json(json!({"code":200,"data":{"id":"speech","status":"created"}})),
    ]);
    let locator = route("wavespeed", &base, "minimax/voice-clone");
    let client = VoiceCloneOptions::default().create(&locator).await.unwrap();
    let request = VoiceCloneRequest::new(vec![VoiceSample::new(audio())])
        .with_name("Narrator-123".into())
        .with_settings(VoiceCloneSettings::default().with_noise_reduction(true))
        .with_webhook_url("https://app.example/callback".into());
    let invalid = request.clone().with_name("invalid".into());
    assert!(client.validate(&invalid).is_err());
    assert!(
        client
            .validate(
                &request
                    .clone()
                    .with_provider_config(json!({"custom_voice_id":"Other123"}))
            )
            .is_err()
    );
    let job = receipt(
        client
            .with_provider_header("X-Work", "clone")
            .unwrap()
            .submit(&request)
            .await
            .unwrap(),
    );
    assert!(
        matches!(&job.operation,JobOperation::VoiceClone { voice_id:Some(id),transcript:None } if id=="Narrator-123")
    );
    let saved = serde_json::to_value(&job).unwrap();
    assert_eq!(
        saved["operation"],
        json!({"voice_clone":{"transcript":null,"voice_id":"Narrator-123"}})
    );
    let prior = json!({"voice_clone":{"transcript":"reference"}});
    let restored_prior: JobOperation = serde_json::from_value(prior.clone()).unwrap();
    assert_eq!(serde_json::to_value(restored_prior).unwrap(), prior);
    drop(client);
    let restored = VoiceCloneOptions::default().create(&locator).await.unwrap();
    let mut missing: JobReceipt = serde_json::from_value(saved.clone()).unwrap();
    missing.operation = JobOperation::VoiceClone {
        transcript: None,
        voice_id: None,
    };
    assert!(restored.poll(&missing).await.is_err());
    let job: JobReceipt = serde_json::from_value(saved).unwrap();
    assert!(matches!(
        restored.poll(&job).await.unwrap(),
        JobStatus::Running { .. }
    ));
    assert_eq!(
        restored.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let JobStatus::Succeeded(voice) = restored.poll(&job).await.unwrap() else {
        panic!("expected voice ID")
    };
    assert_eq!(voice, Voice::id("wavespeed/minimax", "Narrator-123"));
    let speech = SpeechOptions::default()
        .create(&route("wavespeed", &base, "minimax/speech-2.8-hd"))
        .await
        .unwrap();
    let _ = speech
        .submit(&SpeechRequest::new("Hello".into()).with_voice(voice.clone()))
        .await
        .unwrap();
    let unrelated = SpeechOptions::default()
        .create(&route("wavespeed", &base, "elevenlabs/voice-changer"))
        .await
        .unwrap();
    assert!(
        unrelated
            .validate(
                &SpeechRequest::new(rath::audio::speech::SpeechInput::SpeechToSpeech {
                    audio: audio()
                })
                .with_voice(voice)
            )
            .is_err()
    );
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 5);
    assert!(calls[0].starts_with("POST /minimax/voice-clone?standard_webhook="));
    assert!(calls[0].contains("x-work: clone"));
    assert_eq!(
        body(&calls[0]),
        json!({"audio":"https://media.example/source.wav","custom_voice_id":"Narrator-123","need_noise_reduction":true,"model":"speech-02-hd","text":"This is a preview of the cloned voice."})
    );
    assert_eq!(
        body(&calls[4]),
        json!({"text":"Hello","voice_id":"Narrator-123"})
    );
}

#[path = "support/catalog.rs"]
mod catalog_fixture;
