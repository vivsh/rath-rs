//! Application-owned model catalogues, precedence and shared result policies.
#[path = "../src/providers/fal/tests/http.rs"]
mod wire;
use rath::audio::{
    generation::AudioData,
    stt::{SttOptions, SttRequest, SttTranslator},
};
use rath::catalog::{Capability, ModelCatalog, ModelEntry};
use rath::images::{ImageOptions, ImageRequest, ImageTranslator};
use rath::registry::{ProviderRegistry, TextResult};
use rath::{ErrorKind, JobStatus, Submission};
use serde_json::{Value, json};

fn locator(model: &str, base: &str) -> String {
    format!("{model}?base_url={base}&api_key_env=CARGO_PKG_VERSION")
}
fn body(request: &str) -> Value {
    serde_json::from_str(request.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
fn accepts_external_serialized_catalogue_without_builtin_model_ids() {
    let catalog = ModelCatalog::from_json(
        r#"{
        "schema_version": 1,
        "translators": {"basic": {"capability":"image", "source":"prompt"}},
        "models": [{"url":"fal:///application/unknown", "translators":["basic"]}]
    }"#,
    )
    .unwrap();
    assert_eq!(
        catalog.models(Capability::Image).next().unwrap().url(),
        "fal:///application/unknown"
    );
    let encoded = serde_json::to_string(&catalog).unwrap();
    assert_eq!(
        ModelCatalog::from_json(&encoded)
            .unwrap()
            .models(Capability::Image)
            .count(),
        1
    );
    let duplicate = r#"{"schema_version":1,"translators":{"x":{"capability":"image"},"x":{"capability":"image"}},"models":[]}"#;
    assert_eq!(
        ModelCatalog::from_json(duplicate).unwrap_err().kind(),
        ErrorKind::Validation
    );
    assert!(ModelCatalog::from_json(r#"{"schema_version":2}"#).is_err());
    assert!(ModelCatalog::from_json(r#"{"schema_version":1,"models":[{"url":"fal:///owner/model","translators":["absent"]}]}"#).is_err());
}

#[tokio::test]
async fn later_catalogues_replace_exact_bindings_and_explicit_mappings_win() {
    let model = "fal:///application/unknown";
    let catalog = |field: &str| {
        ModelCatalog::new()
            .with_translator(
                "image",
                ImageTranslator::generate().with_prompt(field.into()),
            )
            .unwrap()
            .with_model(ModelEntry::new(model).with_translator("image"))
            .unwrap()
    };
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"images":[{"url":"https://media.example/result.png"}]})),
        wire::json(json!({"images":[{"url":"https://media.example/result.png"}]})),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog("old"))
        .unwrap()
        .with_catalog(&catalog("new"))
        .unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    client
        .generate_image(&ImageRequest::new("bird".into()))
        .await
        .unwrap();
    assert_eq!(body(&calls.recv().unwrap()), json!({"new":"bird"}));
    let registry = ProviderRegistry::with_builtins()
        .with_image_translator(
            "fal:///application/**",
            ImageTranslator::generate().with_prompt("override".into()),
        )
        .unwrap()
        .with_catalog(&catalog("unused"))
        .unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    client
        .generate_image(&ImageRequest::new("bird".into()))
        .await
        .unwrap();
    assert_eq!(body(&calls.recv().unwrap()), json!({"override":"bird"}));
}

#[tokio::test]
async fn catalogue_declares_transcript_projection_and_recovers_original_job() {
    let model = "wavespeed:///application/custom-transcriber";
    let catalog = ModelCatalog::new()
        .with_translator(
            "text",
            SttTranslator::transcribe("audio")
                .with_result(TextResult::single_item_field("outputs", "lyrics")),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("text"))
        .unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"catalogue-job","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"catalogue-job","status":"completed","outputs":[{"text":"wrong field"}]}}),
        ),
        wire::json(
            json!({"code":200,"data":{"id":"catalogue-job","status":"completed","outputs":[{"lyrics":"a verse"}]}}),
        ),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let client = registry
        .stt(&locator(model, &base), SttOptions::default())
        .await
        .unwrap();
    let Submission::Queued(job) = client
        .submit(&SttRequest::from_audio(AudioData::Url {
            url: "https://media.example/a.wav".into(),
        }))
        .await
        .unwrap()
    else {
        panic!("expected receipt")
    };
    assert_eq!(
        client.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let saved = serde_json::to_string(&job).unwrap();
    drop(client);
    let client = registry
        .stt(&locator(model, &base), SttOptions::default())
        .await
        .unwrap();
    let JobStatus::Succeeded(result) = client
        .poll(&serde_json::from_str(&saved).unwrap())
        .await
        .unwrap()
    else {
        panic!("expected transcript")
    };
    assert_eq!(result.text, "a verse");
    assert_eq!(calls.try_iter().count(), 3);
}

#[cfg(feature = "builtin-catalog")]
#[test]
fn legacy_catalogue_inventory_matches_frozen_media_bindings() {
    let catalog = ModelCatalog::builtin();
    // Two Replicate version pins are additional exact entries.
    for (capability, count) in [
        (Capability::Image, 22),
        (Capability::Video, 28),
        (Capability::Speech, 29),
        (Capability::Transcription, 8),
        (Capability::Sound, 5),
        (Capability::Music, 8),
    ] {
        assert_eq!(catalog.models(capability).count(), count, "{capability:?}");
    }
    assert_eq!(
        catalog.models(Capability::VoiceClone).count()
            + catalog.models(Capability::VoiceDesign).count(),
        8
    );
}

/// A custom model can select a native wire contract and explicitly supply its remote selectors.
#[tokio::test]
async fn catalogue_supplies_lip_sync_selectors() {
    use rath::catalog::{LipSyncSelectors, ProtocolBinding, ProtocolPreset};
    use rath::video::{
        LipSyncMode, LipSyncModel, VideoData, VideoInput, VideoOptions, VideoRequest,
    };

    let model = "fal:///application/lip-sync";
    let mut binding = ProtocolBinding::new(ProtocolPreset::FalVideo);
    binding.parameters.video = Some(rath::catalog::NativeVideoMapping {
        roles: rath::catalog::VideoRoles {
            lip_sync: true,
            ..Default::default()
        },
        ..Default::default()
    });
    binding.parameters.lip_sync = Some(LipSyncSelectors {
        standard: "standard-next".into(),
        pro: "pro-next".into(),
    });
    let catalog = ModelCatalog::new()
        .with_translator("lip", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("lip"))
        .unwrap();
    let catalog = ModelCatalog::from_json(&serde_json::to_string(&catalog).unwrap()).unwrap();
    let (base, calls) = wire::serve(vec![wire::json(wire::ack("application/lip-sync"))]);
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let client = registry
        .video(&locator(model, &base), VideoOptions::default())
        .await
        .unwrap();
    let request = VideoRequest::new(
        String::new(),
        VideoInput::LipSync {
            video: VideoData::Url {
                url: "https://assets.example/video.mp4".into(),
            },
            audio: AudioData::Url {
                url: "https://assets.example/audio.wav".into(),
            },
            model: LipSyncModel::Pro,
            sync_mode: LipSyncMode::CutOff,
        },
    );
    client.submit(&request).await.unwrap();
    assert_eq!(body(&calls.recv().unwrap())["model"], "pro-next");
}

/// Catalogue-owned embedding policies apply to arbitrary models and leave the original model ID in the envelope.
#[tokio::test]
async fn catalogue_embedding_retrieval_policy() {
    use rath::embeddings::{
        EmbedRequest, EmbedTaskType, EmbeddingOptions, EmbeddingTranslator, RetrievalFormat,
    };
    let model = "ollama:///application/custom-embedding";
    let catalog = ModelCatalog::new()
        .with_translator(
            "retrieval",
            EmbeddingTranslator::default()
                .with_retrieval(
                    RetrievalFormat::Unchanged,
                    RetrievalFormat::Prefix("query: ".into()),
                )
                .with_dimensions([2]),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("retrieval"))
        .unwrap();
    let (base, calls) = wire::serve(vec![wire::json(json!({"embeddings":[[1,2]]}))]);
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let client = registry
        .embeddings(
            &format!("{model}?base_url={base}"),
            EmbeddingOptions::default(),
        )
        .await
        .unwrap();
    let mut request =
        EmbedRequest::batch(["one".into()]).with_task_type(EmbedTaskType::RetrievalQuery);
    request.output_dimensionality = Some(3);
    assert_eq!(
        client.embed(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    request.output_dimensionality = Some(2);
    assert_eq!(
        client.embed(&request).await.unwrap().embeddings,
        vec![vec![1., 2.]]
    );
    let payload = body(&calls.recv().unwrap());
    assert_eq!(payload["input"], json!(["query: one"]));
    assert_eq!(payload["model"], "application/custom-embedding");
}

/// The application's LLM capability limits are applied before the transport is invoked.
#[tokio::test]
async fn catalogue_llm_output_limit() {
    use rath::llm::{LlmCapabilities, LlmOptions, LlmTranslator};
    let model = "ollama:///application/custom-llm";
    let catalog = ModelCatalog::new()
        .with_translator(
            "limited",
            LlmTranslator::default().with_capabilities(LlmCapabilities {
                max_output_tokens: Some(64),
                ..Default::default()
            }),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("limited"))
        .unwrap();
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let url = format!("{model}?base_url=http://127.0.0.1:1");
    let error = registry
        .llm(&url, LlmOptions::default().with_max_output_tokens(65))
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
    let client = registry
        .llm(&url, LlmOptions::default().with_max_output_tokens(64))
        .await
        .unwrap();
    assert_eq!(client.options().max_output_tokens, Some(64));
}

/// A raw model locator cannot impersonate one of Rath's internal protocol profile keys.
#[tokio::test]
async fn profile_names_do_not_activate_model_contracts() {
    let registry = ProviderRegistry::with_builtins();
    let model = "openrouter:///openrouter-image/references?api_key_env=CARGO_PKG_VERSION&base_url=http://127.0.0.1:1";
    let client = registry
        .image(model, ImageOptions::default())
        .await
        .unwrap();
    let reference = rath::images::ImageData::Url {
        url: "https://assets.example/reference.png".into(),
    };
    let request = ImageRequest::new("Bird".into()).with_references(vec![reference]);
    assert_eq!(
        client.generate_image(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
}

/// OpenRouter's JSON image transport uses an application-declared result layout.
#[tokio::test]
async fn catalogue_image_result_projection() {
    use rath::registry::FileResult;
    let model = "openrouter:///application/image";
    let catalogue = ModelCatalog::new()
        .with_translator(
            "image",
            ImageTranslator::generate().with_result(FileResult::single("artifact")),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("image"))
        .unwrap();
    let (base, calls) = wire::serve(vec![wire::json(
        json!({"artifact":"https://assets.example/result.png"}),
    )]);
    let providers = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue)
        .unwrap();
    let client = providers
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    let result = client
        .generate_image(&ImageRequest::new("Bird".into()))
        .await
        .unwrap();
    assert_eq!(result.images.len(), 1);
    assert!(
        matches!(&result.images[0], rath::images::ImageData::Url{url} if url == "https://assets.example/result.png")
    );
    assert_eq!(calls.try_iter().count(), 1);
}

/// A JSON projection on a binary speech response fails during client construction.
#[tokio::test]
async fn catalogue_binary_transport_rejects_json_projection() {
    use rath::audio::speech::{SpeechOptions, SpeechTranslator};
    use rath::registry::FileResult;
    let model = "openrouter:///application/speech";
    let catalogue = ModelCatalog::new()
        .with_translator(
            "speech",
            SpeechTranslator::synthesize("input").with_result(FileResult::single("audio")),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("speech"))
        .unwrap();
    let providers = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue)
        .unwrap();
    let error = providers
        .speech(
            &locator(model, "http://127.0.0.1:1"),
            SpeechOptions::default(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::UnsupportedCapability);
}

/// Fal speech can resume a job whose output uses a declared inline file field.
#[tokio::test]
async fn catalogue_fal_speech_result_projection() {
    use rath::audio::speech::{SpeechOptions, SpeechRequest, SpeechTranslator};
    use rath::registry::{FileEncoding, FileResult};
    let model = "fal:///application/speech";
    let catalogue = ModelCatalog::new()
        .with_translator(
            "speech",
            SpeechTranslator::synthesize("text").with_result(
                FileResult::single("artifact").with_encodings([FileEncoding::DataUri]),
            ),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("speech"))
        .unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("application/speech")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"artifact":"data:audio/wav;base64,AQID"})),
    ]);
    let providers = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue)
        .unwrap();
    let client = providers
        .speech(&locator(model, &base), SpeechOptions::default())
        .await
        .unwrap();
    let Submission::Queued(job) = client
        .submit(&SpeechRequest::new("Hello".into()))
        .await
        .unwrap()
    else {
        panic!("expected queued speech")
    };
    let saved = serde_json::to_string(&job).unwrap();
    drop(client);
    let client = providers
        .speech(&locator(model, &base), SpeechOptions::default())
        .await
        .unwrap();
    let JobStatus::Succeeded(result) = client
        .poll(&serde_json::from_str(&saved).unwrap())
        .await
        .unwrap()
    else {
        panic!("expected speech result")
    };
    assert_eq!(result.data, [1, 2, 3]);
    assert_eq!(result.mime_type, "audio/wav");
    assert_eq!(calls.try_iter().count(), 3);
}

/// Incomplete native profile declarations are rejected before client construction or billing.
#[test]
fn catalogue_requires_native_profile_parameters() {
    use rath::catalog::{ProtocolPreset, TranslatorDefinition};
    for preset in [
        ProtocolPreset::FalVideo,
        ProtocolPreset::FalVoiceDesign,
        ProtocolPreset::FalVoiceClone,
        ProtocolPreset::WaveSpeedVoiceClone,
    ] {
        let error = ModelCatalog::new()
            .with_translator("missing", TranslatorDefinition::preset(preset))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Validation);
    }
}

/// Tests a queued design and returned-ID clone on arbitrary application models.
#[tokio::test]
async fn native_voices_are_entirely_catalogue_configured() {
    use rath::audio::{
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest, VoiceCloneSettings},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest},
    };
    use rath::catalog::{
        ProtocolBinding, ProtocolPreset, VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping,
        VoiceDesignResult, VoiceNameMapping,
    };
    use rath::registry::{FieldPath, FileEncoding, FileResult};
    let mut design = ProtocolBinding::new(ProtocolPreset::FalVoiceDesign);
    let mut mapping = VoiceDesignMapping::new(
        "application/voices",
        "description",
        "sample",
        VoiceDesignResult::File {
            file: FileResult::single("preview").with_encodings([FileEncoding::DataUri]),
        },
    );
    mapping.description_length = Some(2..=10);
    mapping.languages = Some(("locale".into(), [("hi".into(), "hin".into())].into()));
    design.parameters.voice_design = Some(mapping);
    let mut clone = ProtocolBinding::new(ProtocolPreset::FalVoiceClone);
    let mut mapping = VoiceCloneMapping::single(
        "application/voices",
        "recordings",
        VoiceCloneResult::Id {
            field: FieldPath::nested(["result", "identifier"]),
        },
    );
    mapping.sample_array = true;
    mapping.name = Some(VoiceNameMapping::required("label"));
    mapping.noise_reduction = Some("denoise".into());
    clone.parameters.voice_clone = Some(mapping);
    let design_url = "fal:///application/design";
    let clone_url = "fal:///application/clone";
    let catalog = ModelCatalog::new()
        .with_translator("design", design)
        .unwrap()
        .with_translator("clone", clone)
        .unwrap()
        .with_model(ModelEntry::new(design_url).with_translator("design"))
        .unwrap()
        .with_model(ModelEntry::new(clone_url).with_translator("clone"))
        .unwrap();
    let catalog = ModelCatalog::from_json(&serde_json::to_string(&catalog).unwrap()).unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("application/design")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"preview":"data:audio/wav;base64,AQID"})),
        wire::json(wire::ack("application/clone")),
        wire::json(json!({"status":"COMPLETED"})),
        wire::json(json!({"result":{"identifier":"my-voice"}})),
    ]);
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let design = registry
        .voice_design(&locator(design_url, &base), VoiceDesignOptions::default())
        .await
        .unwrap();
    let request =
        VoiceDesignRequest::new("warm".into(), "Namaste".into()).with_language("hi".into());
    assert!(
        design
            .validate(&VoiceDesignRequest::new(
                "too long description".into(),
                "Test".into()
            ))
            .is_err()
    );
    assert!(
        design
            .validate(&request.clone().with_language("en".into()))
            .is_err()
    );
    let Submission::Queued(job) = design.submit(&request).await.unwrap() else {
        panic!("expected receipt")
    };
    let job = serde_json::from_value(serde_json::to_value(job).unwrap()).unwrap();
    let JobStatus::Succeeded(result) = design.poll(&job).await.unwrap() else {
        panic!("expected preview")
    };
    assert_eq!(result.previews[0].scope, "application/voices");
    assert_eq!(
        result.previews[0].sample.transcript.as_deref(),
        Some("Namaste")
    );
    let clone = registry
        .voice_clone(&locator(clone_url, &base), VoiceCloneOptions::default())
        .await
        .unwrap();
    let request = VoiceCloneRequest::new(vec![VoiceSample::new(AudioData::Url {
        url: "https://media.example/reference.wav".into(),
    })])
    .with_name("Narrator".into())
    .with_settings(VoiceCloneSettings::default().with_noise_reduction(true));
    let Submission::Queued(job) = clone.submit(&request).await.unwrap() else {
        panic!("expected receipt")
    };
    let fresh = registry
        .voice_clone(&locator(clone_url, &base), VoiceCloneOptions::default())
        .await
        .unwrap();
    let JobStatus::Succeeded(voice) = fresh.poll(&job).await.unwrap() else {
        panic!("expected voice")
    };
    assert_eq!(voice, Voice::id("application/voices", "my-voice"));
    let wires: Vec<_> = calls.try_iter().collect();
    assert_eq!(
        body(&wires[0]),
        json!({"description":"warm","sample":"Namaste","locale":"hin"})
    );
    assert_eq!(
        body(&wires[3]),
        json!({"recordings":["https://media.example/reference.wav"],"label":"Narrator","denoise":true})
    );
}

/// A caller-owned ID uses the declared receipt and result contract, independent of the model slug.
#[tokio::test]
async fn external_wavespeed_clone_preserves_identity_on_restart() {
    use rath::audio::{
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
    };
    use rath::catalog::{
        ProtocolBinding, ProtocolPreset, VoiceCloneMapping, VoiceCloneResult, VoiceNameMapping,
        VoiceSampleEncoding,
    };
    use rath::registry::FileResult;
    let model = "wavespeed:///application/clone";
    let mut binding = ProtocolBinding::new(ProtocolPreset::WaveSpeedVoiceClone);
    let mut mapping = VoiceCloneMapping::single(
        "project/voice",
        "recording",
        VoiceCloneResult::CallerId {
            preview: FileResult::array("files"),
            echo: Some("identifier".into()),
        },
    );
    mapping.sample_encoding = VoiceSampleEncoding::Https;
    mapping.name = Some(VoiceNameMapping::required("identifier"));
    binding.parameters.voice_clone = Some(mapping);
    let catalog = ModelCatalog::new()
        .with_translator("clone", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("clone"))
        .unwrap();
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(json!({"code":200,"data":{"id":"job","status":"created"}})),
        wire::json(
            json!({"code":200,"data":{"id":"job","status":"completed","files":["https://media.example/preview.wav"],"identifier":"different"}}),
        ),
        wire::json(
            json!({"code":200,"data":{"id":"job","status":"completed","files":["https://media.example/preview.wav"],"identifier":"custom"}}),
        ),
    ]);
    let url = locator(model, &base);
    let client = registry
        .voice_clone(&url, VoiceCloneOptions::default())
        .await
        .unwrap();
    let request = VoiceCloneRequest::new(vec![VoiceSample::new(AudioData::Url {
        url: "https://media.example/reference.wav".into(),
    })])
    .with_name("custom".into());
    let Submission::Queued(job) = client.submit(&request).await.unwrap() else {
        panic!("expected receipt")
    };
    let saved = serde_json::to_string(&job).unwrap();
    drop(client);
    let client = registry
        .voice_clone(&url, VoiceCloneOptions::default())
        .await
        .unwrap();
    let job = serde_json::from_str(&saved).unwrap();
    assert_eq!(
        client.poll(&job).await.unwrap_err().kind(),
        ErrorKind::InvalidResponse
    );
    let JobStatus::Succeeded(voice) = client.poll(&job).await.unwrap() else {
        panic!("expected voice")
    };
    assert_eq!(voice, Voice::id("project/voice", "custom"));
    let request = body(&calls.try_iter().next().unwrap());
    assert_eq!(request["recording"], "https://media.example/reference.wav");
    assert_eq!(request["identifier"], "custom");
    assert!(request.get("custom_voice_id").is_none());
}

/// External speech and image models use their own declared limits and wire fields.
#[tokio::test]
async fn application_can_define_native_limits_without_another_protocol_variant() {
    use rath::audio::speech::{SpeechOptions, SpeechRequest, SpeechSettings};
    use rath::catalog::{
        NativeImageMapping, NativeSpeechMapping, ProtocolBinding, ProtocolPreset, SpeechControls,
        SpeechSpeed,
    };
    use rath::images::{Canvas, ImageLimits, ImageSettings};
    use rath::registry::{CanvasMapping, ExactCanvasLimits, SizeEncoding};
    let mut speech = ProtocolBinding::new(ProtocolPreset::OpenAiSpeech);
    speech.parameters.speech = Some(NativeSpeechMapping {
        controls: SpeechControls {
            speed: Some(SpeechSpeed {
                field: "tempo".into(),
                range: 0.8..=1.5,
            }),
            formats: None,
        },
        ..Default::default()
    });
    let mut image = ProtocolBinding::new(ProtocolPreset::OpenRouterImage);
    image.parameters.image = Some(NativeImageMapping {
        limits: ImageLimits {
            max_count: Some(2),
            ..Default::default()
        },
        canvas: CanvasMapping::default()
            .with_exact_size("size", SizeEncoding::XSeparated)
            .with_exact_limits(ExactCanvasLimits {
                max_pixels: Some(4096),
                ..Default::default()
            }),
        count_field: Some("n".into()),
        ..Default::default()
    });
    let catalog = ModelCatalog::new()
        .with_translator("speech", speech)
        .unwrap()
        .with_translator("image", image)
        .unwrap()
        .with_model(ModelEntry::new("openai:///application-tts").with_translator("speech"))
        .unwrap()
        .with_model(ModelEntry::new("openrouter:///application/image").with_translator("image"))
        .unwrap();
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let (base, calls) = wire::serve(vec![
        (200, "audio/mpeg", "audio".into()),
        wire::json(json!({"data":[{"url":"https://media.example/image.png"}]})),
    ]);
    let client = registry
        .speech(
            &locator("openai:///application-tts", &base),
            SpeechOptions::default(),
        )
        .await
        .unwrap();
    let request = SpeechRequest::new("Test".into());
    assert!(
        client
            .validate(
                &request
                    .clone()
                    .with_settings(SpeechSettings::default().with_speed(2.0))
            )
            .is_err()
    );
    client
        .submit(&request.with_settings(SpeechSettings::default().with_speed(1.25)))
        .await
        .unwrap();
    let client = registry
        .image(
            &locator("openrouter:///application/image", &base),
            ImageOptions::default(),
        )
        .await
        .unwrap();
    let request = ImageRequest::new("Test".into());
    assert!(
        client
            .validate_plan(
                &request
                    .clone()
                    .with_settings(ImageSettings::default().with_canvas(Canvas::exact(128, 128))),
                0
            )
            .is_err()
    );
    client
        .generate_image(
            &request.with_settings(ImageSettings::default().with_canvas(Canvas::exact(64, 64))),
        )
        .await
        .unwrap();
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(body(&calls[0])["tempo"], 1.25);
    assert_eq!(body(&calls[1])["size"], "64x64");
}

/// Tests application-defined ElevenLabs preview, registration and multipart clone mappings.
#[tokio::test]
async fn external_elevenlabs_voice_mapping_and_explicit_registration() {
    use rath::audio::{
        speech::{SpeechFormat, SpeechOptions, SpeechRequest, SpeechSettings},
        voice::{Voice, VoiceSample},
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest},
    };
    use rath::catalog::{
        NativeSpeechMapping, ProtocolBinding, ProtocolPreset, VoiceCloneMapping, VoiceCloneResult,
        VoiceDesignMapping, VoiceDesignResult, VoiceNameMapping, VoiceSampleEncoding,
    };
    let mut design = ProtocolBinding::new(ProtocolPreset::ElevenLabsVoiceDesign);
    design.parameters.voice_design = Some(VoiceDesignMapping::new(
        "app/preview",
        "description",
        "sentence",
        VoiceDesignResult::Previews {
            array: "candidates".into(),
            transcript: "transcript".into(),
            token: "token".into(),
            audio: "data".into(),
            mime: "mime".into(),
            registered_scope: "app/registered".into(),
            registered_id: "identity".into(),
        },
    ));
    let mut clone = ProtocolBinding::new(ProtocolPreset::ElevenLabsVoiceClone);
    let mut mapping = VoiceCloneMapping::single(
        "app/registered",
        "recordings",
        VoiceCloneResult::Id {
            field: "identity".into(),
        },
    );
    mapping.sample_encoding = VoiceSampleEncoding::Multipart;
    mapping.name = Some(VoiceNameMapping::required("label"));
    clone.parameters.voice_clone = Some(mapping);
    let design_url = "elevenlabs:///new-design";
    let clone_url = "elevenlabs:///new-clone";
    let speech_url = "elevenlabs:///new-speech";
    let mut speech = ProtocolBinding::new(ProtocolPreset::ElevenLabsSpeech);
    speech.parameters.speech = Some(NativeSpeechMapping {
        voice_scope: Some("app/registered".into()),
        query_formats: vec![(SpeechFormat::Mp3, "mp3_22050_32".into())],
        default_format: Some("mp3_44100_128".into()),
        legacy_formats: vec!["mp3_44100_128".into(), "mp3_22050_32".into()],
        ..Default::default()
    });
    let catalog = ModelCatalog::new()
        .with_translator("speech", speech)
        .unwrap()
        .with_model(ModelEntry::new(speech_url).with_translator("speech"))
        .unwrap()
        .with_translator("design", design)
        .unwrap()
        .with_translator("clone", clone)
        .unwrap()
        .with_model(ModelEntry::new(design_url).with_translator("design"))
        .unwrap()
        .with_model(ModelEntry::new(clone_url).with_translator("clone"))
        .unwrap();
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalog)
        .unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(
            json!({"transcript":"Hello","candidates":[{"token":"candidate","data":"AQID","mime":"audio/wav"}]}),
        ),
        wire::json(json!({"identity":"registered"})),
        wire::json(json!({"identity":"cloned","requires_verification":false})),
        (200, "audio/mpeg", "audio".into()),
    ]);
    let client = registry
        .voice_design(&locator(design_url, &base), VoiceDesignOptions::default())
        .await
        .unwrap();
    let Submission::Complete(previews) = client
        .submit(&VoiceDesignRequest::new("Warm".into(), "Hello".into()))
        .await
        .unwrap()
    else {
        panic!("expected previews")
    };
    assert_eq!(previews.previews[0].scope, "app/preview");
    assert_eq!(
        previews.previews[0].registration_token.as_deref(),
        Some("candidate")
    );
    let voice = client
        .register_voice(
            &previews.previews[0],
            "Speaker",
            Some(&json!({"description":"Warm"})),
        )
        .await
        .unwrap();
    assert_eq!(voice, Voice::id("app/registered", "registered"));
    let client = registry
        .voice_clone(&locator(clone_url, &base), VoiceCloneOptions::default())
        .await
        .unwrap();
    let request = VoiceCloneRequest::new(vec![VoiceSample::new(AudioData::Bytes {
        mime_type: "audio/wav".into(),
        data: vec![1, 2, 3],
    })])
    .with_name("Speaker".into());
    let Submission::Complete(voice) = client.submit(&request).await.unwrap() else {
        panic!("expected cloned voice")
    };
    assert_eq!(voice, Voice::id("app/registered", "cloned"));
    let client = registry
        .speech(&locator(speech_url, &base), SpeechOptions::default())
        .await
        .unwrap();
    let request = SpeechRequest::new("Hello".into())
        .with_voice(voice)
        .with_settings(SpeechSettings::default().with_format(SpeechFormat::Mp3));
    client.submit(&request).await.unwrap();
    let calls: Vec<_> = calls.try_iter().collect();
    assert_eq!(calls.len(), 4);
    assert!(calls[3].starts_with("POST /text-to-speech/cloned?output_format=mp3_22050_32 "));

    assert_eq!(body(&calls[0])["sentence"], "Hello");
    assert_eq!(body(&calls[1])["generated_voice_id"], "candidate");
    assert!(calls[2].contains("name=\"recordings\""));
    assert!(calls[2].contains("name=\"label\""));
}

/// Invalid layouts must fail at registration, before an identity can be created remotely.
#[test]
fn voice_mappings_reject_ambiguous_or_missing_fields() {
    use rath::catalog::{
        ProtocolBinding, ProtocolPreset, VoiceCloneMapping, VoiceCloneResult, VoiceDesignMapping,
        VoiceDesignResult, VoiceNameMapping,
    };
    use rath::registry::FileResult;
    let mut clone = ProtocolBinding::new(ProtocolPreset::FalVoiceClone);
    let mut mapping =
        VoiceCloneMapping::single("app", "sample", VoiceCloneResult::Id { field: "id".into() });
    mapping.name = Some(VoiceNameMapping::required("sample"));
    clone.parameters.voice_clone = Some(mapping);
    assert_eq!(
        ModelCatalog::new()
            .with_translator("clone", clone)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
    let mut design = ProtocolBinding::new(ProtocolPreset::FalVoiceDesign);
    design.parameters.voice_design = Some(VoiceDesignMapping::new(
        "app",
        "prompt",
        "text",
        VoiceDesignResult::File {
            file: FileResult::ProviderDefault,
        },
    ));
    assert_eq!(
        ModelCatalog::new()
            .with_translator("design", design)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation
    );
}

/// A catalogue cannot claim fields and roles the selected protocol would ignore or misencode.
#[test]
fn malformed_native_contracts_fail_before_client_construction() {
    use rath::catalog::{
        NativeImageMapping, NativeVideoMapping, ProtocolBinding, ProtocolPreset, VideoRoles,
    };
    let mut image = ProtocolBinding::new(ProtocolPreset::GeminiImage);
    image.parameters.image = Some(NativeImageMapping {
        masked_edit: true,
        ..Default::default()
    });
    let err = ModelCatalog::new()
        .with_translator("image", image)
        .unwrap_err();
    assert!(err.message().contains("masked editing"));
    let mut unrelated = ProtocolBinding::new(ProtocolPreset::FalImage);
    unrelated.parameters.image = Some(NativeImageMapping::default());
    unrelated.parameters.video = Some(NativeVideoMapping::default());
    let err = ModelCatalog::new()
        .with_translator("image", unrelated)
        .unwrap_err();
    assert!(err.message().contains("unexpected video mapping"));
    let mut mixed = ProtocolBinding::new(ProtocolPreset::FalVideo);
    mixed.parameters.video = Some(NativeVideoMapping {
        roles: VideoRoles {
            image_references: 2,
            video_references: 2,
            mixed_references: true,
            ..Default::default()
        },
        ..Default::default()
    });
    let err = ModelCatalog::new()
        .with_translator("video", mixed)
        .unwrap_err();
    assert!(err.message().contains("mixed ordered references"));
    let err = ModelCatalog::from_json(r#"{"schema_version":1,"translators":{"x":{"capability":"preset","preset":"gemini_image","parameters":{"image":{"masked_edit":true}}}}}"#).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Validation);
    assert!(err.message().contains("masked editing"));
}

/// Native and generic catalogue entries are alternative contracts in the same priority order.
#[tokio::test]
async fn protocol_binding_can_replace_and_be_replaced_by_a_translator() {
    use rath::catalog::{NativeImageMapping, ProtocolBinding, ProtocolPreset};
    let model = "fal:///application/unknown";
    let mut binding = ProtocolBinding::new(ProtocolPreset::FalImage);
    binding.parameters.image = Some(NativeImageMapping::default());
    let native = ModelCatalog::new()
        .with_translator("native", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("native"))
        .unwrap();
    let generic = ModelCatalog::new()
        .with_translator(
            "generic",
            ImageTranslator::generate().with_prompt("description".into()),
        )
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("generic"))
        .unwrap();
    let (base, calls) = wire::serve(
        (0..3)
            .map(|_| wire::json(json!({"images":[{"url":"https://media.example/result.png"}]})))
            .collect(),
    );
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&generic)
        .unwrap()
        .with_catalog(&native)
        .unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    client
        .generate_image(&ImageRequest::new("bird".into()))
        .await
        .unwrap();
    assert_eq!(
        body(&calls.recv().unwrap()),
        json!({"model":"application/unknown","prompt":"bird"})
    );
    let registry = registry.with_catalog(&generic).unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    client
        .generate_image(&ImageRequest::new("bird".into()))
        .await
        .unwrap();
    assert_eq!(body(&calls.recv().unwrap()), json!({"description":"bird"}));
    let registry = registry
        .with_catalog(&native)
        .unwrap()
        .with_image_translator(
            "fal:///application/**",
            ImageTranslator::generate().with_prompt("explicit".into()),
        )
        .unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    client
        .generate_image(&ImageRequest::new("bird".into()))
        .await
        .unwrap();
    assert_eq!(body(&calls.recv().unwrap()), json!({"explicit":"bird"}));
}

/// A newly catalogued fal endpoint can spell motion and reference fields differently.
#[tokio::test]
async fn catalogue_controls_flat_video_roles_and_required_values() {
    use rath::catalog::{
        MotionTransferFields, NativeVideoMapping, ProtocolBinding, ProtocolPreset,
        VideoReferenceFields, VideoRoles,
    };
    use rath::images::ImageData;
    use rath::video::{VideoData, VideoInput, VideoOptions, VideoReference, VideoRequest};
    let model = "fal:///application/custom-video";
    let mut binding = ProtocolBinding::new(ProtocolPreset::FalVideo);
    binding.parameters.video = Some(NativeVideoMapping {
        roles: VideoRoles {
            image_references: 2,
            motion: true,
            ..Default::default()
        },
        reference_fields: Some(VideoReferenceFields {
            images: Some("references".into()),
            videos: None,
            task: Some(("mode".into(), json!("guidance"))),
        }),
        motion_fields: Some(MotionTransferFields {
            image: "portrait".into(),
            video: "performance".into(),
            required_controls: vec![("view".into(), vec![json!("front")])],
        }),
        ..Default::default()
    });
    let cat = ModelCatalog::new()
        .with_translator("video", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("video"))
        .unwrap();
    let cat = ModelCatalog::from_json(&serde_json::to_string(&cat).unwrap()).unwrap();
    let (base, calls) = wire::serve(vec![
        wire::json(wire::ack("application/custom-video")),
        wire::json(wire::ack("application/custom-video")),
    ]);
    let client = ProviderRegistry::with_builtins()
        .with_catalog(&cat)
        .unwrap()
        .video(&locator(model, &base), VideoOptions::default())
        .await
        .unwrap();
    let still = ImageData::Url {
        url: "https://example.com/character.png".into(),
    };
    let motion = VideoRequest::new(
        "dance".into(),
        VideoInput::MotionTransfer {
            character_image: still.clone(),
            driving_video: VideoData::Url {
                url: "https://example.com/performance.mp4".into(),
            },
        },
    );
    assert!(client.submit(&motion).await.is_err());
    assert!(calls.try_recv().is_err());
    let motion = motion.with_provider_config(json!({"view":"front"}));
    client.submit(&motion).await.unwrap();
    assert_eq!(
        body(&calls.recv().unwrap()),
        json!({"prompt":"dance","portrait":"https://example.com/character.png","performance":"https://example.com/performance.mp4","view":"front"})
    );
    let reference = VideoRequest::new("dance".into(), VideoInput::TextToVideo)
        .with_reference(VideoReference::Image(still));
    client.submit(&reference).await.unwrap();
    assert_eq!(
        body(&calls.recv().unwrap()),
        json!({"prompt":"dance","references":["https://example.com/character.png"],"mode":"guidance"})
    );
}

/// Flat image mappings expose custom count and encoding fields and never drop requested controls.
#[tokio::test]
async fn catalogue_image_output_controls_are_explicit() {
    use rath::catalog::{NativeImageMapping, ProtocolBinding, ProtocolPreset};
    use rath::images::{ImageFormat, ImageLimits, ImageSettings};
    let model = "fal:///application/custom-image";
    let mut binding = ProtocolBinding::new(ProtocolPreset::FalImage);
    binding.parameters.image = Some(NativeImageMapping {
        limits: ImageLimits {
            max_count: Some(3),
            formats: vec![ImageFormat::Jpeg],
            ..Default::default()
        },
        count_field: Some("copies".into()),
        format_field: Some("encoding".into()),
        format_aliases: vec![(ImageFormat::Jpeg, "jpg".into())],
        ..Default::default()
    });
    let catalogue = ModelCatalog::new()
        .with_translator("image", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("image"))
        .unwrap();
    let (base, calls) = wire::serve(vec![wire::json(
        json!({"images":[{"url":"https://example.com/result.jpg"}]}),
    )]);
    let client = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue)
        .unwrap()
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    let request = ImageRequest::new("bird".into()).with_settings(
        ImageSettings::default()
            .with_count(1)
            .with_format(ImageFormat::Jpeg),
    );
    client.generate_image(&request).await.unwrap();
    let sent = body(&calls.recv().unwrap());
    assert_eq!(sent["copies"], 1);
    assert_eq!(sent["encoding"], "jpg");
    assert!(sent.get("num_images").is_none());
    assert!(sent.get("output_format").is_none());

    let model = "openrouter:///application/custom-image";
    let mut binding = ProtocolBinding::new(ProtocolPreset::OpenRouterImage);
    binding.parameters.image = Some(NativeImageMapping::default());
    let catalogue = ModelCatalog::new()
        .with_translator("image", binding)
        .unwrap()
        .with_model(ModelEntry::new(model).with_translator("image"))
        .unwrap();
    let (base, calls) = wire::serve(vec![wire::json(json!({}))]);
    let client = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue)
        .unwrap()
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    let request = ImageRequest::new("bird".into())
        .with_settings(ImageSettings::default().with_format(ImageFormat::Jpeg));
    assert_eq!(
        client.generate_image(&request).await.unwrap_err().kind(),
        ErrorKind::UnsupportedCapability
    );
    assert!(calls.try_recv().is_err());
}

/// Local runtime locators work independently of catalogue definitions.
#[test]
fn local_model_constants_are_excluded_from_catalogue() {
    use rath::catalog::CatalogRule;
    use rath::local_models::*;
    let locators = [
        YUNET,
        ANIME_FACE,
        SIXDREPNET,
        YOLOX_POSE,
        SUPERTONIC_3,
        KOKORO,
        WHISPER_TURBO,
    ];
    for locator in locators {
        let catalogue = ModelCatalog::new()
            .with_translator("image", ImageTranslator::generate())
            .unwrap();
        let error = catalogue
            .clone()
            .with_model(ModelEntry::new(locator).with_translator("image"))
            .unwrap_err();
        assert!(error.message().contains("local model locators"));
        let error = catalogue
            .with_rule(CatalogRule::new(locator, "image"))
            .unwrap_err();
        assert!(error.message().contains("local model locators"));
        #[cfg(feature = "builtin-catalog")]
        assert!(
            ModelCatalog::builtin()
                .entries()
                .iter()
                .all(|entry| entry.url() != locator)
        );
    }
}

/// Zero-reference generation and reference-based editing have independent lower and upper bounds.
#[tokio::test]
async fn fal_image_reference_cardinality_is_explicit_and_consistent() {
    use rath::catalog::{NativeImageMapping, ProtocolBinding, ProtocolPreset};
    use rath::images::{ImageData, ImageLimits, ImageSettings};
    let model = "fal:///application/optional-references";
    let catalogue = |min, max| {
        let mut binding = ProtocolBinding::new(ProtocolPreset::FalImage);
        binding.parameters.image = Some(NativeImageMapping {
            limits: ImageLimits {
                min_references: min,
                max_references: Some(max),
                ..Default::default()
            },
            count_field: Some("num_images".into()),
            ..Default::default()
        });
        ModelCatalog::new()
            .with_translator("image", binding)
            .and_then(|cat| cat.with_model(ModelEntry::new(model).with_translator("image")))
    };
    assert!(catalogue(4, 3).is_err());
    let (base, calls) = wire::serve(
        (0..4)
            .map(|_| wire::json(json!({"images":[{"url":"https://example.com/result.png"}]})))
            .collect(),
    );
    let registry = ProviderRegistry::with_builtins()
        .with_catalog(&catalogue(0, 3).unwrap())
        .unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    let plain = ImageRequest::new("bird".into());
    let count = plain
        .clone()
        .with_settings(ImageSettings::default().with_count(1));
    client.generate_image(&plain).await.unwrap();
    client.generate_image(&count).await.unwrap();
    let reference = ImageData::Url {
        url: "https://example.com/character.png".into(),
    };
    client
        .generate_image(&plain.clone().with_references(vec![reference.clone()]))
        .await
        .unwrap();
    let first_three: Vec<_> = (0..3).map(|_| body(&calls.recv().unwrap())).collect();
    assert!(first_three[0].get("image_urls").is_none());
    assert_eq!(first_three[1]["num_images"], 1);
    assert_eq!(
        first_three[2]["image_urls"],
        json!(["https://example.com/character.png"])
    );
    let registry = registry.with_catalog(&catalogue(1, 3).unwrap()).unwrap();
    let client = registry
        .image(&locator(model, &base), ImageOptions::default())
        .await
        .unwrap();
    for invalid in [
        plain.clone(),
        count,
        plain.clone().with_provider_config(json!({"image_urls":[]})),
        plain.clone().with_references(vec![reference; 4]),
    ] {
        assert!(client.generate_image(&invalid).await.is_err());
    }
    assert!(calls.try_recv().is_err());
    client
        .generate_image(
            &plain.with_provider_config(json!({"image_urls":["https://example.com/native.png"]})),
        )
        .await
        .unwrap();
    assert_eq!(
        body(&calls.recv().unwrap())["image_urls"],
        json!(["https://example.com/native.png"])
    );
}
