//! Thin implementations of Rath's remote capability interfaces.

use super::{
    MockScenario,
    operation::Operation,
    reply::{ScriptedStream, StreamEnd},
    scenario::mismatch,
    script::{Input, Invocation, Key, model_identity, provider, validate_job_id},
};
use crate::{
    JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, ProviderCost, RathError, Submission,
    audio::{
        generation::AudioResponse, music::*, sound::*, speech::*, stt::*, voice::Voice,
        voice_clone::*, voice_design::*,
    },
    embeddings::*,
    images::*,
    llm::*,
    registry::{
        BillingBackend, MediaUploadBackend, ProviderFactory, ProviderRegistry, WebhookVerifier,
    },
    video::*,
};
use http::HeaderMap;
use serde_json::Value;

struct Factory(MockScenario);

type Mapping = dyn for<'a> Fn(&ModelUrl, &Input<'a>, Option<&Value>, bool) -> Result<(), RathError>
    + Send
    + Sync;

pub(super) struct Bound {
    pub(super) scenario: MockScenario,
    url: ModelUrl,
    mapping: Option<Box<Mapping>>,
    defaults: Option<Value>,
}

impl Bound {
    fn new(scenario: MockScenario, url: &ModelUrl) -> Self {
        Self {
            scenario,
            url: url.clone(),
            mapping: None,
            defaults: None,
        }
    }
    pub(super) fn target(&self) -> String {
        format!("{}:///{}", self.url.provider().as_str(), self.url.model())
    }
    pub(super) fn invocation<'a>(
        &'a self,
        input: Input<'a>,
        headers: Option<&'a HeaderMap>,
    ) -> Invocation<'a> {
        Invocation::new(input, headers).with_url(&self.url)
    }

    fn run<T: Send + 'static>(
        &self,
        operation: Operation,
        input: Input<'_>,
        headers: Option<&HeaderMap>,
    ) -> Result<T, RathError> {
        self.scenario.run(
            &Key::new(self.target(), operation),
            &self.invocation(input, headers),
        )
    }

    async fn run_async<T: Send + 'static>(
        &self,
        operation: Operation,
        input: Input<'_>,
        headers: Option<&HeaderMap>,
    ) -> Result<T, RathError> {
        self.map(&input, false)?;
        self.scenario
            .run_async(
                &Key::new(self.target(), operation),
                &self.invocation(input, headers),
            )
            .await
    }

    fn map(&self, input: &Input<'_>, validation_only: bool) -> Result<(), RathError> {
        match &self.mapping {
            Some(mapping) => mapping(&self.url, input, self.defaults.as_ref(), validation_only),
            None => Ok(()),
        }
    }

    fn validate(&self, operation: Operation, input: Input<'_>) -> Result<(), RathError> {
        self.map(&input, true)?;
        self.scenario.validate(
            &Key::new(self.target(), operation),
            &self.invocation(input, None),
        )
    }

    async fn open<O: Sync + 'static>(
        &self,
        operation: Operation,
        options: &O,
    ) -> Result<(), RathError> {
        let key = Key::new(self.target(), operation);
        if self.scenario.has_operation(operation) {
            self.scenario
                .run_async(&key, &self.invocation(Input::Open(options), None))
                .await
        } else {
            Ok(())
        }
    }

    fn receipt(
        &self,
        receipt: &JobReceipt,
        operation: Operation,
        kind: &JobOperation,
    ) -> Result<(), RathError> {
        validate_job_id(&receipt.id)
            .and_then(|()| receipt.validate(self.url.provider().clone(), self.url.model(), kind))
            .map_err(|error| {
                self.scenario
                    .unexpected(
                        &Key::new(self.target(), operation).job(&receipt.id),
                        format!("mock receipt binding mismatch for {operation}"),
                    )
                    .with_source(error)
            })
    }

    async fn poll<T: Send + 'static>(
        &self,
        operation: Operation,
        kind: &JobOperation,
        receipt: &JobReceipt,
        headers: Option<&HeaderMap>,
    ) -> Result<JobStatus<T>, RathError> {
        self.receipt(receipt, operation, kind)?;
        let missing_context = matches!(
            (&receipt.operation, self.url.provider()),
            (
                JobOperation::VoiceDesign { transcript: None },
                Provider::Fal
            ) | (
                JobOperation::VoiceClone { voice_id: None, .. },
                Provider::WaveSpeed
            )
        );
        if missing_context {
            return Err(self.scenario.unexpected(
                &Key::new(self.target(), operation).job(&receipt.id),
                "mock receipt is missing required voice recovery context".into(),
            ));
        }
        self.scenario
            .run_async(
                &Key::new(self.target(), operation).job(&receipt.id),
                &self.invocation(Input::Poll(receipt), headers),
            )
            .await
    }

    async fn submit<T: Send + 'static>(
        &self,
        operation: Operation,
        kind: &JobOperation,
        input: Input<'_>,
        headers: Option<&HeaderMap>,
    ) -> Result<Submission<T>, RathError> {
        let mut output = self.run_async(operation, input, headers).await?;
        if let Submission::Queued(receipt) = &mut output {
            self.receipt(receipt, operation, kind)?;
            if !receipt_context(
                &mut receipt.operation,
                &input,
                self.url.provider(),
                self.defaults.as_ref(),
            ) {
                return Err(self.scenario.unexpected(
                    &Key::new(self.target(), operation).job(&receipt.id),
                    "mock receipt conflicts with request-derived recovery context".into(),
                ));
            }
        }
        Ok(output)
    }
}

// Preserve request-derived context required to decode and verify a restored result.
fn receipt_context(
    operation: &mut JobOperation,
    input: &Input<'_>,
    provider: &Provider,
    defaults: Option<&Value>,
) -> bool {
    fn merge<T: PartialEq>(current: &mut Option<T>, expected: Option<T>) -> bool {
        if current.is_some() {
            *current == expected
        } else {
            *current = expected;
            true
        }
    }
    match (operation, input) {
        (JobOperation::Image { count, format }, Input::Image(request)) => {
            merge(count, request.settings().count()) && merge(format, request.settings().format())
        }
        (JobOperation::Music { count }, Input::Music(request)) => {
            merge(count, request.settings().count())
        }
        (JobOperation::VoiceDesign { transcript }, Input::VoiceDesign(request))
            if provider == &Provider::Fal =>
        {
            merge(transcript, Some(request.text.clone()))
        }
        (JobOperation::VoiceClone { transcript, .. }, Input::VoiceClone(request))
            if provider == &Provider::Fal && request.samples.len() == 1 =>
        {
            merge(transcript, request.samples[0].transcript.clone())
        }
        (JobOperation::VoiceClone { voice_id, .. }, Input::VoiceClone(request))
            if provider == &Provider::WaveSpeed =>
        {
            let id = request.name.as_deref().or_else(|| {
                request
                    .provider_config
                    .as_ref()
                    .and_then(|value| value.get("custom_voice_id"))
                    .or_else(|| defaults.and_then(|value| value.get("custom_voice_id")))
                    .and_then(Value::as_str)
            });
            match id {
                Some(id) => merge(voice_id, Some(id.to_owned())),
                None => voice_id.is_some(),
            }
        }
        _ => true,
    }
}

impl MockScenario {
    /// Builds an empty registry with only scripted provider factories and callback bindings.
    /// Registry reconstruction retains the scenario's existing execution progress.
    pub fn registry(&self) -> Result<ProviderRegistry, RathError> {
        let mut registry = ProviderRegistry::new();
        let mut providers: Vec<Provider> = Provider::builtins().collect();
        let mut callbacks = Vec::new();
        for key in self.keys() {
            if key.operation == Operation::WebhookVerify {
                if !callbacks.contains(&key.target) {
                    callbacks.push(key.target.clone());
                }
            } else if key.operation == Operation::BillingFetch {
                let value = provider(&key.target);
                if !providers.contains(&value) {
                    providers.push(value);
                }
            } else if key.target.contains(":///") {
                let (value, _) = model_identity(&key.target)?;
                if !providers.contains(&value) {
                    providers.push(value);
                }
            }
        }
        for provider in providers {
            registry = registry
                .with_llm_factory(provider.clone(), Factory(self.clone()))?
                .with_embeddings_factory(provider.clone(), Factory(self.clone()))?
                .with_image_factory(provider.clone(), Factory(self.clone()))?
                .with_video_factory(provider.clone(), Factory(self.clone()))?
                .with_speech_factory(provider.clone(), Factory(self.clone()))?
                .with_stt_factory(provider.clone(), Factory(self.clone()))?
                .with_sound_factory(provider.clone(), Factory(self.clone()))?
                .with_music_factory(provider.clone(), Factory(self.clone()))?
                .with_voice_design_factory(provider.clone(), Factory(self.clone()))?
                .with_voice_clone_factory(provider.clone(), Factory(self.clone()))?;
            #[cfg(feature = "local-face-detection")]
            {
                registry = registry
                    .with_face_detection_factory(provider.clone(), Factory(self.clone()))?;
            }
            #[cfg(feature = "local-pose")]
            {
                registry = registry
                    .with_head_pose_factory(provider.clone(), Factory(self.clone()))?
                    .with_body_pose_factory(provider.clone(), Factory(self.clone()))?;
            }
            #[cfg(feature = "local-object-detection")]
            {
                registry = registry
                    .with_object_detection_factory(provider.clone(), Factory(self.clone()))?;
            }
            if provider == Provider::WaveSpeed
                || self.keys().any(|key| {
                    key.operation == Operation::MediaUpload
                        && model_identity(&key.target).is_ok_and(|(value, _)| value == provider)
                })
            {
                registry =
                    registry.with_media_upload_backend(provider.clone(), Factory(self.clone()))?;
            }
            // Providers with no billing lookup still return absence under the normal metadata
            // contract, unless the scenario explicitly scripts their billing operation.
            if matches!(provider, Provider::Fal | Provider::WaveSpeed)
                || self.keys().any(|key| {
                    key.operation == Operation::BillingFetch && key.target == provider.as_str()
                })
            {
                registry = registry.with_billing_backend(
                    provider.clone(),
                    Billing {
                        scenario: self.clone(),
                        provider,
                    },
                )?;
            }
        }
        for binding in callbacks {
            registry = registry.with_webhook_binding(
                &binding,
                Webhook {
                    scenario: self.clone(),
                    binding: binding.clone(),
                },
            )?;
        }
        Ok(registry)
    }
}

macro_rules! factory {
    ($options:ty, $client:ty, $open:ident) => {
        impl ProviderFactory<$options> for Factory {
            type Client = $client;
            async fn create(
                &self,
                url: &ModelUrl,
                options: $options,
            ) -> Result<Self::Client, RathError> {
                let bound = Bound::new(self.0.clone(), url);
                bound.open(Operation::$open, &options).await?;
                Ok(<$client>::from_backend(bound))
            }
        }
    };
}

fn translate<R>(
    translator: &(impl crate::registry::Translator<R> + ?Sized),
    url: &ModelUrl,
    request: &R,
    defaults: Option<&Value>,
    overrides: Option<&Value>,
    validation: bool,
) -> Result<(), RathError> {
    crate::registry::translation::fields_with_mode(
        translator,
        url.model(),
        request,
        defaults,
        overrides,
        validation,
    )
    .map(drop)
}

macro_rules! mapped_factory {
    ($options:ty, $client:ty, $open:ident, $mapping:expr) => {
        impl ProviderFactory<$options> for Factory {
            const ACCEPTS_TRANSLATORS: bool = true;
            type Client = $client;
            async fn create(
                &self,
                url: &ModelUrl,
                options: $options,
            ) -> Result<Self::Client, RathError> {
                let mut bound = Bound::new(self.0.clone(), url);
                bound.open(Operation::$open, &options).await?;
                let (defaults, translator) = options.into_parts();
                bound.defaults = defaults;
                if let Some(translator) = translator {
                    bound.mapping = Some(Box::new(move |url, input, defaults, validation| {
                        ($mapping)(translator.as_ref(), url, input, defaults, validation)
                    }));
                }
                Ok(<$client>::from_backend(bound))
            }
        }
    };
}

macro_rules! request_mapping {
    ($name:ident, $request_ty:ty, $input:ident, $request:ident, $config:expr, $native:expr) => {
        fn $name(
            translator: &(dyn crate::registry::Translator<$request_ty> + 'static),
            url: &ModelUrl,
            input: &Input<'_>,
            defaults: Option<&Value>,
            validation: bool,
        ) -> Result<(), RathError> {
            match input {
                Input::$input($request) if !($native) => {
                    translate(translator, url, *$request, defaults, $config, validation)
                }
                _ => Ok(()),
            }
        }
    };
}

fn image_mapping(
    translator: &crate::registry::translation::ImageMapping,
    url: &ModelUrl,
    input: &Input<'_>,
    defaults: Option<&Value>,
    validation: bool,
) -> Result<(), RathError> {
    let plan = match input {
        Input::ImagePlan(plan) => *plan,
        Input::Image(request) => ImagePlan::Complete(request),
        _ => return Ok(()),
    };
    let (request, _) = plan.parts();
    translate(
        translator,
        url,
        &plan,
        defaults,
        request.provider_config(),
        validation,
    )
}

mapped_factory!(ImageOptions, ImageClient, ImageOpen, image_mapping);
request_mapping!(
    video_mapping,
    VideoRequest,
    Video,
    r,
    r.provider_config(),
    matches!(r.input(), VideoInput::Native { .. })
);
request_mapping!(
    speech_mapping,
    SpeechRequest,
    Speech,
    r,
    r.provider_config(),
    false
);
request_mapping!(
    stt_mapping,
    SttRequest,
    Stt,
    r,
    r.provider_config.as_ref(),
    false
);
request_mapping!(
    sound_mapping,
    SoundRequest,
    Sound,
    r,
    r.provider_config.as_ref(),
    false
);
request_mapping!(
    music_mapping,
    MusicRequest,
    Music,
    r,
    r.provider_config.as_ref(),
    false
);
mapped_factory!(VideoOptions, VideoClient, VideoOpen, video_mapping);
mapped_factory!(SpeechOptions, SpeechClient, SpeechOpen, speech_mapping);
mapped_factory!(SttOptions, SttClient, SttOpen, stt_mapping);
mapped_factory!(SoundOptions, SoundClient, SoundOpen, sound_mapping);
mapped_factory!(MusicOptions, MusicClient, MusicOpen, music_mapping);
factory!(EmbeddingOptions, EmbeddingClient, EmbeddingsOpen);
factory!(VoiceDesignOptions, VoiceDesignClient, VoiceDesignOpen);
impl ProviderFactory<VoiceCloneOptions> for Factory {
    type Client = VoiceCloneClient;
    async fn create(
        &self,
        url: &ModelUrl,
        options: VoiceCloneOptions,
    ) -> Result<VoiceCloneClient, RathError> {
        let mut bound = Bound::new(self.0.clone(), url);
        bound.open(Operation::VoiceCloneOpen, &options).await?;
        bound.defaults = options.provider_config;
        Ok(VoiceCloneClient::from_backend(bound))
    }
}
#[cfg(feature = "local-face-detection")]
factory!(
    crate::vision::FaceDetectionOptions,
    crate::vision::FaceDetector,
    FaceDetectionOpen
);
#[cfg(feature = "local-pose")]
factory!(
    crate::vision::HeadPoseOptions,
    crate::vision::HeadPoseEstimator,
    HeadPoseOpen
);
#[cfg(feature = "local-pose")]
factory!(
    crate::vision::BodyPoseOptions,
    crate::vision::BodyPoseDetector,
    BodyPoseOpen
);

#[cfg(feature = "local-object-detection")]
factory!(
    crate::vision::ObjectDetectionOptions,
    crate::vision::ObjectDetector,
    ObjectDetectionOpen
);

struct Llm {
    bound: Bound,
    options: LlmOptions,
}
impl ProviderFactory<LlmOptions> for Factory {
    type Client = LlmClient;
    async fn create(&self, url: &ModelUrl, options: LlmOptions) -> Result<LlmClient, RathError> {
        let bound = Bound::new(self.0.clone(), url);
        bound.open(Operation::LlmOpen, &options).await?;
        Ok(LlmClient::from_backend(Llm { bound, options }))
    }
}

impl Llm {
    async fn stream(
        &self,
        messages: &[Message],
        headers: Option<&HeaderMap>,
    ) -> Result<LlmStream<'_>, RathError> {
        let mut claim = self.bound.scenario.claim::<ScriptedStream>(
            &Key::new(self.bound.target(), Operation::LlmStream),
            &self.bound.invocation(Input::Llm(messages), headers),
        )?;
        claim.wait().await;
        let script = match claim
            .result
            .take()
            .ok_or_else(|| mismatch("missing mock stream"))?
        {
            Ok(events) => events,
            Err(error) => {
                claim.complete()?;
                return Err(error);
            }
        };
        let scenario = self.bound.scenario.clone();
        let key = Key::new(self.bound.target(), Operation::LlmStream);
        let expects_drop = !matches!(script.end, StreamEnd::Terminal);
        if expects_drop && script.events.is_empty() {
            claim.expect_cancel = true;
        }
        Ok(Box::pin(async_stream::stream! {
            let length = script.events.len();
            for (index, event) in script.events.into_iter().enumerate() {
                if matches!(event, Ok(LlmEvent::Completed { .. }) | Err(_)) {
                    if let Err(error) = claim.complete() { yield Err(error); return; }
                    yield event;
                    return;
                }
                if expects_drop && index + 1 == length { claim.expect_cancel = true; }
                yield event;
            }
            if matches!(script.end, StreamEnd::Stall) {
                std::future::pending::<()>().await;
            }
            claim.expect_cancel = false;
            let error = scenario.unexpected(&key, "mock stream was polled beyond its expected cancellation".into());
            if let Err(completion) = claim.complete() { yield Err(completion.with_source(error)); return; }
            yield Err(error);
        }))
    }
}
impl LlmBackend for Llm {
    fn model_url(&self) -> &ModelUrl {
        &self.bound.url
    }
    fn options(&self) -> &LlmOptions {
        &self.options
    }
    fn estimate_tokens(&self, messages: &[Message]) -> Result<TokenCount, RathError> {
        self.bound
            .run(Operation::LlmEstimateTokens, Input::Llm(messages), None)
    }
    fn estimate_content_tokens(&self, content: &str) -> Result<TokenCount, RathError> {
        self.bound.run(
            Operation::LlmEstimateContentTokens,
            Input::Content(content),
            None,
        )
    }
    async fn count_tokens(&self, messages: &[Message]) -> Result<TokenCount, RathError> {
        self.bound
            .run_async(Operation::LlmCountTokens, Input::Llm(messages), None)
            .await
    }
    async fn count_tokens_with_headers(
        &self,
        messages: &[Message],
        headers: &HeaderMap,
    ) -> Result<TokenCount, RathError> {
        self.bound
            .run_async(
                Operation::LlmCountTokens,
                Input::Llm(messages),
                Some(headers),
            )
            .await
    }
    async fn count_content_tokens(&self, content: &str) -> Result<TokenCount, RathError> {
        self.bound
            .run_async(
                Operation::LlmCountContentTokens,
                Input::Content(content),
                None,
            )
            .await
    }
    async fn count_content_tokens_with_headers(
        &self,
        content: &str,
        headers: &HeaderMap,
    ) -> Result<TokenCount, RathError> {
        self.bound
            .run_async(
                Operation::LlmCountContentTokens,
                Input::Content(content),
                Some(headers),
            )
            .await
    }
    async fn execute(&self, messages: &[Message]) -> Result<LlmResponse, RathError> {
        self.bound
            .run_async(Operation::LlmExecute, Input::Llm(messages), None)
            .await
    }
    async fn execute_with_headers(
        &self,
        messages: &[Message],
        headers: &HeaderMap,
    ) -> Result<LlmResponse, RathError> {
        self.bound
            .run_async(Operation::LlmExecute, Input::Llm(messages), Some(headers))
            .await
    }
    async fn execute_stream<'a>(
        &'a self,
        messages: &[Message],
    ) -> Result<LlmStream<'a>, RathError> {
        self.stream(messages, None).await
    }
    async fn execute_stream_with_headers<'a>(
        &'a self,
        messages: &[Message],
        headers: &HeaderMap,
    ) -> Result<LlmStream<'a>, RathError> {
        self.stream(messages, Some(headers)).await
    }
}
impl EmbeddingBackend for Bound {
    async fn embed(&self, request: &EmbedRequest) -> Result<EmbedResponse, RathError> {
        self.run_async(Operation::EmbeddingsEmbed, Input::Embed(request), None)
            .await
    }
    async fn embed_with_headers(
        &self,
        request: &EmbedRequest,
        headers: &HeaderMap,
    ) -> Result<EmbedResponse, RathError> {
        self.run_async(
            Operation::EmbeddingsEmbed,
            Input::Embed(request),
            Some(headers),
        )
        .await
    }
}

macro_rules! audio_backend {
    ($backend:ident, $input:ident, $request:ty, $response:ty, $validate:ident, $submit:ident, $poll:ident, $operation:expr $(, $extra:item)*) => {
        impl $backend for Bound {
            fn validate(&self, request: &$request) -> Result<(), RathError> { Bound::validate(self, Operation::$validate, Input::$input(request)) }
            fn supports_webhook_url(&self) -> bool { true }
            async fn submit(&self, request: &$request) -> Result<Submission<$response>, RathError> {
                self.submit(Operation::$submit, &$operation, Input::$input(request), None).await
            }
            async fn submit_with_headers(&self, request: &$request, headers: &HeaderMap) -> Result<Submission<$response>, RathError> {
                self.submit(Operation::$submit, &$operation, Input::$input(request), Some(headers)).await
            }
            async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<$response>, RathError> {
                self.poll(Operation::$poll, &$operation, receipt, None).await
            }
            async fn poll_with_headers(&self, receipt: &JobReceipt, headers: &HeaderMap) -> Result<JobStatus<$response>, RathError> {
                self.poll(Operation::$poll, &$operation, receipt, Some(headers)).await
            }
            $($extra)*
        }
    }
}

audio_backend!(
    SpeechBackend,
    Speech,
    SpeechRequest,
    SpeechResponse,
    SpeechValidate,
    SpeechSubmit,
    SpeechPoll,
    JobOperation::Speech
);
audio_backend!(
    SttBackend,
    Stt,
    SttRequest,
    SttResponse,
    SttValidate,
    SttSubmit,
    SttPoll,
    JobOperation::Transcription
);
audio_backend!(
    SoundBackend,
    Sound,
    SoundRequest,
    AudioResponse,
    SoundValidate,
    SoundSubmit,
    SoundPoll,
    JobOperation::Sound
);
impl Bound {
    async fn submit_music(
        &self,
        request: &MusicRequest,
        headers: Option<&HeaderMap>,
    ) -> Result<Submission<AudioResponse>, RathError> {
        let result: Submission<AudioResponse> = self
            .submit(
                Operation::MusicSubmit,
                &JobOperation::Music { count: None },
                Input::Music(request),
                headers,
            )
            .await?;
        if let Submission::Complete(output) = &result {
            output.check_count(request.settings().count())?;
        }
        Ok(result)
    }
    async fn poll_music(
        &self,
        receipt: &JobReceipt,
        headers: Option<&HeaderMap>,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        let result: JobStatus<AudioResponse> = self
            .poll(
                Operation::MusicPoll,
                &JobOperation::Music { count: None },
                receipt,
                headers,
            )
            .await?;
        if let (JobOperation::Music { count }, JobStatus::Succeeded(output)) =
            (&receipt.operation, &result)
        {
            output.check_count(*count)?;
        }
        Ok(result)
    }
}
impl MusicBackend for Bound {
    fn validate(&self, request: &MusicRequest) -> Result<(), RathError> {
        Bound::validate(self, Operation::MusicValidate, Input::Music(request))
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }
    async fn submit(&self, request: &MusicRequest) -> Result<Submission<AudioResponse>, RathError> {
        self.submit_music(request, None).await
    }
    async fn submit_with_headers(
        &self,
        request: &MusicRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<AudioResponse>, RathError> {
        self.submit_music(request, Some(headers)).await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<AudioResponse>, RathError> {
        self.poll_music(receipt, None).await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<AudioResponse>, RathError> {
        self.poll_music(receipt, Some(headers)).await
    }
}

audio_backend!(
    VoiceCloneBackend,
    VoiceClone,
    VoiceCloneRequest,
    Voice,
    VoiceCloneValidate,
    VoiceCloneSubmit,
    VoiceClonePoll,
    JobOperation::VoiceClone {
        transcript: None,
        voice_id: None
    }
);
audio_backend!(
    VoiceDesignBackend,
    VoiceDesign,
    VoiceDesignRequest,
    VoiceDesignResponse,
    VoiceDesignValidate,
    VoiceDesignSubmit,
    VoiceDesignPoll,
    JobOperation::VoiceDesign { transcript: None },
    async fn register_voice(
        &self,
        preview: &VoicePreview,
        name: &str,
        config: Option<&serde_json::Value>,
    ) -> Result<Voice, RathError> {
        self.run_async(
            Operation::VoiceDesignRegister,
            Input::VoiceRegister {
                preview,
                name,
                config,
            },
            None,
        )
        .await
    },
    async fn register_voice_with_headers(
        &self,
        preview: &VoicePreview,
        name: &str,
        config: Option<&serde_json::Value>,
        headers: &HeaderMap,
    ) -> Result<Voice, RathError> {
        self.run_async(
            Operation::VoiceDesignRegister,
            Input::VoiceRegister {
                preview,
                name,
                config,
            },
            Some(headers),
        )
        .await
    }
);

impl VideoBackend for Bound {
    fn validate(&self, request: &VideoRequest) -> Result<(), RathError> {
        Bound::validate(self, Operation::VideoValidate, Input::Video(request))
    }
    fn supports_webhook_url(&self) -> bool {
        true
    }
    async fn submit(&self, request: &VideoRequest) -> Result<JobReceipt, RathError> {
        let receipt = self
            .run_async(Operation::VideoSubmit, Input::Video(request), None)
            .await?;
        self.receipt(&receipt, Operation::VideoSubmit, &JobOperation::Video)?;
        Ok(receipt)
    }
    async fn submit_with_headers(
        &self,
        request: &VideoRequest,
        headers: &HeaderMap,
    ) -> Result<JobReceipt, RathError> {
        let receipt = self
            .run_async(Operation::VideoSubmit, Input::Video(request), Some(headers))
            .await?;
        self.receipt(&receipt, Operation::VideoSubmit, &JobOperation::Video)?;
        Ok(receipt)
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<VideoResponse>, RathError> {
        self.poll(Operation::VideoPoll, &JobOperation::Video, receipt, None)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<VideoResponse>, RathError> {
        self.poll(
            Operation::VideoPoll,
            &JobOperation::Video,
            receipt,
            Some(headers),
        )
        .await
    }
    async fn parse_webhook(
        &self,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<VideoEvent, RathError> {
        self.run_async(Operation::VideoWebhook, Input::Webhook(body), Some(headers))
            .await
    }
}

const IMAGE_JOB: JobOperation = JobOperation::Image {
    count: None,
    format: None,
};
impl ImageBackend for Bound {
    fn validate_plan(
        &self,
        request: &ImageRequest,
        reference_count: usize,
    ) -> Result<(), RathError> {
        Bound::validate(
            self,
            Operation::ImageValidate,
            Input::ImagePlan(ImagePlan::new(request, reference_count)),
        )
    }
    async fn generate_image(&self, request: &ImageRequest) -> Result<ImageResponse, RathError> {
        self.run_async(Operation::ImageGenerate, Input::Image(request), None)
            .await
    }
    async fn generate_image_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<ImageResponse, RathError> {
        self.run_async(
            Operation::ImageGenerate,
            Input::Image(request),
            Some(headers),
        )
        .await
    }
    async fn submit(&self, request: &ImageRequest) -> Result<Submission<ImageResponse>, RathError> {
        self.submit(
            Operation::ImageSubmit,
            &IMAGE_JOB,
            Input::Image(request),
            None,
        )
        .await
    }
    async fn submit_with_headers(
        &self,
        request: &ImageRequest,
        headers: &HeaderMap,
    ) -> Result<Submission<ImageResponse>, RathError> {
        self.submit(
            Operation::ImageSubmit,
            &IMAGE_JOB,
            Input::Image(request),
            Some(headers),
        )
        .await
    }
    async fn poll(&self, receipt: &JobReceipt) -> Result<JobStatus<ImageResponse>, RathError> {
        self.poll(Operation::ImagePoll, &IMAGE_JOB, receipt, None)
            .await
    }
    async fn poll_with_headers(
        &self,
        receipt: &JobReceipt,
        headers: &HeaderMap,
    ) -> Result<JobStatus<ImageResponse>, RathError> {
        self.poll(Operation::ImagePoll, &IMAGE_JOB, receipt, Some(headers))
            .await
    }
}

impl MediaUploadBackend for Factory {
    async fn upload(
        &self,
        url: &ModelUrl,
        mime_type: &str,
        bytes: &[u8],
    ) -> Result<String, RathError> {
        if url.provider() == &Provider::WaveSpeed {
            crate::providers::queued_media::upload::validate_upload(url, mime_type, bytes)?;
        }
        Bound::new(self.0.clone(), url)
            .run_async(
                Operation::MediaUpload,
                Input::Upload { mime_type, bytes },
                None,
            )
            .await
    }
}

struct Billing {
    scenario: MockScenario,
    provider: Provider,
}
impl BillingBackend for Billing {
    async fn fetch(&self, id: &str) -> Result<Option<ProviderCost>, RathError> {
        self.scenario
            .run_async(
                &Key::new(self.provider.as_str(), Operation::BillingFetch).job(id),
                &Invocation::new(Input::Billing(id), None),
            )
            .await
    }
}
struct Webhook {
    scenario: MockScenario,
    binding: String,
}
impl WebhookVerifier for Webhook {
    async fn verify(&self, headers: &HeaderMap, body: &[u8]) -> Result<String, RathError> {
        self.scenario
            .run_async(
                &Key::new(&self.binding, Operation::WebhookVerify),
                &Invocation::new(Input::Webhook(body), Some(headers)),
            )
            .await
    }
}
