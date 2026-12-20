//! Typed workflow builders. Only the private dispatch storage erases result types.

use super::{
    MockScenario,
    job::{JobScript, poll_receipt},
    operation::Operation,
    reply::{Project, Reply, ScriptedStream},
    scenario::mismatch,
};
use crate::{
    JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, ProviderCost, RathError, Submission,
    audio::{
        generation::AudioResponse,
        music::{MusicOptions, MusicRequest},
        sound::{SoundOptions, SoundRequest},
        speech::{SpeechOptions, SpeechRequest, SpeechResponse},
        stt::{SttOptions, SttRequest, SttResponse},
        voice::Voice,
        voice_clone::{VoiceCloneOptions, VoiceCloneRequest},
        voice_design::{VoiceDesignOptions, VoiceDesignRequest, VoiceDesignResponse, VoicePreview},
    },
    embeddings::{EmbedRequest, EmbedResponse, EmbeddingOptions},
    images::{ImageOptions, ImagePlan, ImageRequest, ImageResponse},
    llm::{LlmOptions, LlmResponse, Message, TokenCount},
    video::{VideoEvent, VideoOptions, VideoRequest, VideoResponse},
};
use http::HeaderMap;
use std::{any::Any, fmt, time::Duration};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Key {
    pub target: String,
    pub operation: Operation,
    pub job_id: Option<String>,
}

impl Key {
    pub(super) fn new(target: impl Into<String>, operation: Operation) -> Self {
        Self {
            target: target.into(),
            operation,
            job_id: None,
        }
    }
    pub(super) fn job(mut self, id: &str) -> Self {
        self.job_id = Some(id.into());
        self
    }
}

impl fmt::Display for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.target, self.operation)?;
        if let Some(id) = &self.job_id {
            write!(formatter, " ({id})")?;
        }
        Ok(())
    }
}

pub(super) fn provider(scheme: &str) -> Provider {
    crate::core::builtin(scheme).unwrap_or_else(|| Provider::External(scheme.into()))
}

pub(super) fn target(raw: &str) -> Result<String, RathError> {
    if raw.contains(['?', '#']) {
        return Err(mismatch(
            "expected bare mock model URL without query or fragment",
        ));
    }
    let url = crate::registry::parse_mock_model(raw, false)
        .map_err(|_| mismatch("expected a valid bare mock model URL"))?;
    Ok(format!("{}:///{}", url.provider().as_str(), url.model()))
}

pub(super) fn validate_job_id(id: &str) -> Result<(), RathError> {
    if id.trim().is_empty() {
        return Err(mismatch("mock job or request ID must not be empty"));
    }
    Ok(())
}

pub(super) fn model_identity(target: &str) -> Result<(Provider, &str), RathError> {
    let (scheme, model) = target
        .split_once(":///")
        .ok_or_else(|| mismatch("invalid mock model binding"))?;
    Ok((provider(scheme), model))
}

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Open(&'a (dyn Any + Sync)),
    Llm(&'a [Message]),
    Content(&'a str),
    Embed(&'a EmbedRequest),
    Image(&'a ImageRequest),
    ImagePlan(ImagePlan<'a>),
    Video(&'a VideoRequest),
    Speech(&'a SpeechRequest),
    Stt(&'a SttRequest),
    Sound(&'a SoundRequest),
    Music(&'a MusicRequest),
    VoiceDesign(&'a VoiceDesignRequest),
    VoiceClone(&'a VoiceCloneRequest),
    VoiceRegister {
        preview: &'a VoicePreview,
        name: &'a str,
        config: Option<&'a serde_json::Value>,
    },
    Poll(&'a JobReceipt),
    Webhook(&'a [u8]),
    Billing(&'a str),
    Upload {
        mime_type: &'a str,
        bytes: &'a [u8],
    },
    #[cfg(any(
        feature = "local-media",
        feature = "local-face-detection",
        feature = "local-pose"
    ))]
    Local(&'a super::LocalCall<'a>),
}

pub(super) struct Invocation<'a> {
    pub input: Input<'a>,
    pub headers: Option<&'a HeaderMap>,
    pub url: Option<&'a ModelUrl>,
}

impl<'a> Invocation<'a> {
    pub(super) fn new(input: Input<'a>, headers: Option<&'a HeaderMap>) -> Self {
        Self {
            input,
            headers,
            url: None,
        }
    }

    pub(super) fn with_url(mut self, url: &'a ModelUrl) -> Self {
        self.url = Some(url);
        self
    }
}

pub(super) struct Predicate {
    pub description: String,
    pub check: Box<dyn for<'a> Fn(&Invocation<'a>) -> bool + Send + Sync>,
}

type Validate = dyn for<'a> Fn(&Invocation<'a>) -> Result<(), RathError> + Send + Sync;
pub(super) struct ValidationRule {
    pub key: Key,
    pub check: Box<Validate>,
}

pub(super) struct Step {
    pub key: Key,
    pub predicates: Vec<Predicate>,
    pub delay: Duration,
    pub cancelled: bool,
}

pub(super) type Draft = (Step, Box<dyn Any + Send>);
pub(super) enum Plan<T> {
    Step(T),
    Parallel(Vec<Vec<Plan<T>>>),
}

/// Builds typed expectations, ordered by default.
#[derive(Default)]
pub struct ScenarioBuilder {
    pub(super) segments: Vec<Vec<Plan<Draft>>>,
    pub(super) errors: Vec<String>,
    pub(super) validation: Vec<ValidationRule>,
    unordered: bool,
}

impl ScenarioBuilder {
    /// Finalizes an independent, single-use scenario.
    pub fn build(self) -> Result<MockScenario, RathError> {
        if self.unordered {
            return Err(mismatch("cannot build a nested unordered group"));
        }
        MockScenario::from_builder(self)
    }

    /// Permits independent calls or ordered branches to interleave.
    pub fn unordered(mut self, build: impl FnOnce(Self) -> Self) -> Self {
        let group = build(Self {
            unordered: true,
            ..Self::default()
        });
        self.errors.extend(group.errors);
        self.validation.extend(group.validation);
        if !group.segments.is_empty() {
            self.segments.push(vec![Plan::Parallel(group.segments)]);
        }
        self
    }

    /// Defines an ordered chain within an unordered group.
    pub fn branch(mut self, build: impl FnOnce(Self) -> Self) -> Self {
        if !self.unordered {
            self.errors
                .push("branch must be inside an unordered group".into());
            return self;
        }
        let branch = build(Self::default());
        self.errors.extend(branch.errors);
        self.validation.extend(branch.validation);
        let steps: Vec<_> = branch.segments.into_iter().flatten().collect();
        if !steps.is_empty() {
            self.segments.push(steps);
        }
        self
    }

    pub(super) fn expect<R: ?Sized + 'static, T: Send + 'static>(
        mut self,
        key: Key,
        project: Project<R>,
        reply: impl Into<Reply<R, T>>,
    ) -> Self {
        if let Some(id) = &key.job_id
            && let Err(error) = validate_job_id(id)
        {
            self.errors.push(error.to_string());
        }
        let draft = reply.into().draft(key, project, &mut self.errors);
        self.segments.push(vec![Plan::Step(draft)]);
        self
    }

    /// Scripts a billing lookup for one exact provider request identifier.
    pub fn billing(
        mut self,
        provider: Provider,
        request_id: &str,
        reply: impl Into<Reply<str, Option<ProviderCost>>>,
    ) -> Self {
        if !crate::registry::valid_registration_provider(&provider) {
            self.errors
                .push("invalid or reserved external mock billing provider".into());
        }
        self.expect(
            Key::new(provider.as_str(), Operation::BillingFetch).job(request_id),
            |input| {
                if let Input::Billing(value) = input {
                    Some(*value)
                } else {
                    None
                }
            },
            reply,
        )
    }

    /// Scripts an explicit upload through the provider registry.
    pub fn upload_media(mut self, model: &str, reply: impl Into<Reply<[u8], String>>) -> Self {
        let target = match target(model) {
            Ok(value) => value,
            Err(error) => {
                self.errors.push(error.to_string());
                String::new()
            }
        };
        self.expect(
            Key::new(target, Operation::MediaUpload),
            |input| {
                if let Input::Upload { bytes, .. } = input {
                    Some(*bytes)
                } else {
                    None
                }
            },
            reply,
        )
    }

    /// Scripts authentication of a callback under the application's registered binding name.
    pub fn webhook(self, binding: &str, reply: impl Into<Reply<[u8], String>>) -> Self {
        self.expect(
            Key::new(binding, Operation::WebhookVerify),
            |input| {
                if let Input::Webhook(value) = input {
                    Some(*value)
                } else {
                    None
                }
            },
            reply,
        )
    }
}

macro_rules! model_script {
    ($selector:ident, $script:ident, $options:ty, $open:ident) => {
        #[doc = concat!("Model-specific ", stringify!($selector), " expectations.")]
        pub struct $script {
            builder: ScenarioBuilder,
            target: String,
        }
        impl $script {
            /// Expects an explicit client construction with the resolved typed options.
            pub fn open(self, reply: impl Into<Reply<$options, ()>>) -> ScenarioBuilder {
                self.builder.expect(
                    Key::new(self.target, Operation::$open),
                    |input| {
                        if let Input::Open(options) = input {
                            (*options as &dyn Any).downcast_ref::<$options>()
                        } else {
                            None
                        }
                    },
                    reply,
                )
            }
        }
        impl ScenarioBuilder {
            #[doc = concat!("Selects a model for ", stringify!($selector), " expectations.")]
            pub fn $selector(mut self, model: &str) -> $script {
                let target = match target(model) {
                    Ok(value) => value,
                    Err(error) => {
                        self.errors.push(error.to_string());
                        String::new()
                    }
                };
                $script {
                    builder: self,
                    target,
                }
            }
        }
    };
}

macro_rules! expectation {
    ($method:ident, $operation:expr, $input:ident, $request:ty, $output:ty) => {
        #[doc = concat!("Expects ", stringify!($method), ".")]
        pub fn $method(self, reply: impl Into<Reply<$request, $output>>) -> ScenarioBuilder {
            self.builder.expect(
                Key::new(self.target, $operation),
                |input| {
                    if let Input::$input(value) = input {
                        Some(*value)
                    } else {
                        None
                    }
                },
                reply,
            )
        }
    };
}

model_script!(llm, LlmScript, LlmOptions, LlmOpen);
impl LlmScript {
    expectation!(execute, Operation::LlmExecute, Llm, [Message], LlmResponse);
    expectation!(
        execute_stream,
        Operation::LlmStream,
        Llm,
        [Message],
        ScriptedStream
    );
    expectation!(
        estimate_tokens,
        Operation::LlmEstimateTokens,
        Llm,
        [Message],
        TokenCount
    );
    expectation!(
        count_tokens,
        Operation::LlmCountTokens,
        Llm,
        [Message],
        TokenCount
    );
    expectation!(
        estimate_content_tokens,
        Operation::LlmEstimateContentTokens,
        Content,
        str,
        TokenCount
    );
    expectation!(
        count_content_tokens,
        Operation::LlmCountContentTokens,
        Content,
        str,
        TokenCount
    );
}
model_script!(
    embeddings,
    EmbeddingScript,
    EmbeddingOptions,
    EmbeddingsOpen
);
impl EmbeddingScript {
    expectation!(
        embed,
        Operation::EmbeddingsEmbed,
        Embed,
        EmbedRequest,
        EmbedResponse
    );
}

macro_rules! validate_script {
    (Image, $request:ty, $validate:ident) => {
        /// Installs a non-consuming rule for complete or pending image plans.
        pub fn validate_with(
            mut self,
            check: impl for<'a> Fn(&ImagePlan<'a>) -> Result<(), RathError> + Send + Sync + 'static,
        ) -> ScenarioBuilder {
            self.builder.validation.push(ValidationRule {
                key: Key::new(self.target, Operation::$validate),
                check: Box::new(move |invocation| match &invocation.input {
                    Input::ImagePlan(plan) => check(plan),
                    _ => Err(mismatch("invalid typed mock image plan")),
                }),
            });
            self.builder
        }
    };
    ($input:ident, $request:ty, $validate:ident) => {
        /// Installs a non-consuming local validation rule for this model.
        pub fn validate_with(
            mut self,
            check: impl Fn(&$request) -> Result<(), RathError> + Send + Sync + 'static,
        ) -> ScenarioBuilder {
            self.builder.validation.push(ValidationRule {
                key: Key::new(self.target, Operation::$validate),
                check: Box::new(move |invocation| match &invocation.input {
                    Input::$input(request) => check(request),
                    _ => Err(mismatch("invalid typed mock validation input")),
                }),
            });
            self.builder
        }
    };
}

macro_rules! submission_methods {
    (Video, $request:ty, $response:ty, $submit:ident, $poll:ident, $kind:expr) => {
        /// Expects an explicit queued submission receipt.
        pub fn submit(self, reply: impl Into<Reply<$request, JobReceipt>>) -> ScenarioBuilder {
            self.builder.expect(
                Key::new(self.target, Operation::$submit),
                Self::request,
                reply,
            )
        }
        /// Begins an ordered acknowledgement-and-poll script.
        pub fn job(self, id: &str) -> JobScript<$request, $response, JobReceipt> {
            JobScript::new(
                self.builder,
                self.target,
                id,
                (Operation::$submit, Operation::$poll),
                $kind,
                Self::request,
                |receipt| receipt,
            )
        }
    };
    ($input:ident, $request:ty, $response:ty, $submit:ident, $poll:ident, $kind:expr) => {
        /// Scripts an immediate result or submission error.
        pub fn submit(self, reply: impl Into<Reply<$request, $response>>) -> ScenarioBuilder {
            self.builder.expect::<$request, Submission<$response>>(
                Key::new(self.target, Operation::$submit),
                Self::request,
                reply.into().map(Submission::Complete),
            )
        }
        /// Scripts an explicit queued receipt without any implicit polls.
        pub fn submit_receipt(
            self,
            reply: impl Into<Reply<$request, JobReceipt>>,
        ) -> ScenarioBuilder {
            self.builder.expect::<$request, Submission<$response>>(
                Key::new(self.target, Operation::$submit),
                Self::request,
                reply.into().map(Submission::<$response>::Queued),
            )
        }
        /// Begins an ordered acknowledgement-and-poll script.
        pub fn job(self, id: &str) -> JobScript<$request, $response, Submission<$response>> {
            JobScript::new(
                self.builder,
                self.target,
                id,
                (Operation::$submit, Operation::$poll),
                $kind,
                Self::request,
                Submission::Queued,
            )
        }
    };
}

macro_rules! queued_script {
    ($selector:ident, $script:ident, $input:ident, $request:ty, $response:ty, $kind:expr, $options:ty, $open:ident, $validate:ident, $submit:ident, $poll:ident) => {
        model_script!($selector, $script, $options, $open);
        impl $script {
            validate_script!($input, $request, $validate);
            fn request<'a>(input: &'a Input<'a>) -> Option<&'a $request> {
                if let Input::$input(request) = input {
                    Some(*request)
                } else {
                    None
                }
            }
            submission_methods!($input, $request, $response, $submit, $poll, $kind);
            /// Expects one observation of an already known job (for example after restore).
            pub fn poll(
                self,
                job: &str,
                reply: impl Into<Reply<JobReceipt, JobStatus<$response>>>,
            ) -> ScenarioBuilder {
                self.builder.expect(
                    Key::new(self.target, Operation::$poll).job(job),
                    poll_receipt,
                    reply,
                )
            }
        }
    };
}
queued_script!(
    image,
    ImageScript,
    Image,
    ImageRequest,
    ImageResponse,
    JobOperation::Image {
        count: None,
        format: None
    },
    ImageOptions,
    ImageOpen,
    ImageValidate,
    ImageSubmit,
    ImagePoll
);
impl ImageScript {
    expectation!(
        generate_image,
        Operation::ImageGenerate,
        Image,
        ImageRequest,
        ImageResponse
    );
}
queued_script!(
    video,
    VideoScript,
    Video,
    VideoRequest,
    VideoResponse,
    JobOperation::Video,
    VideoOptions,
    VideoOpen,
    VideoValidate,
    VideoSubmit,
    VideoPoll
);
impl VideoScript {
    expectation!(
        parse_webhook,
        Operation::VideoWebhook,
        Webhook,
        [u8],
        VideoEvent
    );
}
queued_script!(
    speech,
    SpeechScript,
    Speech,
    SpeechRequest,
    SpeechResponse,
    JobOperation::Speech,
    SpeechOptions,
    SpeechOpen,
    SpeechValidate,
    SpeechSubmit,
    SpeechPoll
);
queued_script!(
    stt,
    SttScript,
    Stt,
    SttRequest,
    SttResponse,
    JobOperation::Transcription,
    SttOptions,
    SttOpen,
    SttValidate,
    SttSubmit,
    SttPoll
);
queued_script!(
    sound,
    SoundScript,
    Sound,
    SoundRequest,
    AudioResponse,
    JobOperation::Sound,
    SoundOptions,
    SoundOpen,
    SoundValidate,
    SoundSubmit,
    SoundPoll
);
queued_script!(
    music,
    MusicScript,
    Music,
    MusicRequest,
    AudioResponse,
    JobOperation::Music { count: None },
    MusicOptions,
    MusicOpen,
    MusicValidate,
    MusicSubmit,
    MusicPoll
);
queued_script!(
    voice_design,
    VoiceDesignScript,
    VoiceDesign,
    VoiceDesignRequest,
    VoiceDesignResponse,
    JobOperation::VoiceDesign { transcript: None },
    VoiceDesignOptions,
    VoiceDesignOpen,
    VoiceDesignValidate,
    VoiceDesignSubmit,
    VoiceDesignPoll
);
impl VoiceDesignScript {
    /// Expects native voice registration from a preview.
    pub fn register_voice(self, reply: impl Into<Reply<VoicePreview, Voice>>) -> ScenarioBuilder {
        self.builder.expect(
            Key::new(self.target, Operation::VoiceDesignRegister),
            |input| {
                if let Input::VoiceRegister { preview, .. } = input {
                    Some(*preview)
                } else {
                    None
                }
            },
            reply,
        )
    }
}
queued_script!(
    voice_clone,
    VoiceCloneScript,
    VoiceClone,
    VoiceCloneRequest,
    Voice,
    JobOperation::VoiceClone {
        transcript: None,
        voice_id: None
    },
    VoiceCloneOptions,
    VoiceCloneOpen,
    VoiceCloneValidate,
    VoiceCloneSubmit,
    VoiceClonePoll
);
