//! Model-bound queued generation scripts.
use super::{
    operation::Operation,
    reply::{Project, Reply},
    script::{Input, Key, Plan, ScenarioBuilder, model_identity, validate_job_id},
};
use crate::{
    GenerationMetadata, JobOperation, JobReceipt, JobStatus, ModelUrl, Provider, RathError,
    audio::{
        generation::AudioResponse, speech::SpeechResponse, stt::SttResponse, voice::Voice,
        voice_design::VoiceDesignResponse,
    },
    images::ImageResponse,
    video::VideoResponse,
};
use http::HeaderMap;
use std::{sync::Arc, time::Duration};

type UrlCheck = (String, Arc<dyn Fn(&ModelUrl) -> bool + Send + Sync>);
type Completion<T> = fn(T, Provider, &str, &str) -> T;

/// A queued submission followed by ordered status observations.
/// The entire job is one ordered branch when used inside an unordered group.
pub struct JobScript<R: ?Sized, T, S> {
    builder: ScenarioBuilder,
    submit_key: Key,
    poll_key: Key,
    project: Project<R>,
    submission: Reply<R, S>,
    polls: Vec<Reply<JobReceipt, JobStatus<T>>>,
    url_checks: Vec<UrlCheck>,
    completion: Completion<T>,
}

impl<R: ?Sized + 'static, T: Send + 'static, S: Send + 'static> JobScript<R, T, S> {
    pub(super) fn new(
        mut builder: ScenarioBuilder,
        target: String,
        id: &str,
        operations: (Operation, Operation),
        operation: JobOperation,
        project: Project<R>,
        wrap: fn(JobReceipt) -> S,
    ) -> Self
    where
        T: QueuedMetadata,
    {
        let submit_key = Key::new(&target, operations.0);
        let poll_key = Key::new(target, operations.1).job(id);
        let receipt = receipt(&submit_key.target, id, operation);
        let submission = match receipt {
            Ok(receipt) => Reply::ok(wrap(receipt)),
            Err(error) => {
                builder.errors.push(error.to_string());
                Reply::error(error)
            }
        };
        Self {
            builder,
            submit_key,
            poll_key,
            project,
            submission,
            polls: Vec::new(),
            url_checks: Vec::new(),
            completion: T::with_job_metadata,
        }
    }

    /// Checks the typed submission request.
    pub fn matching(
        mut self,
        description: impl Into<String>,
        check: impl Fn(&R) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.submission = self.submission.matching(description, check);
        self
    }

    /// Checks headers on the submission.
    pub fn matching_headers(
        mut self,
        description: impl Into<String>,
        check: impl Fn(&HeaderMap) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.submission = self.submission.matching_headers(description, check);
        self
    }

    /// Requires the resolved locator to match on the submission and every scripted poll.
    /// This can distinguish otherwise identical model calls using different accounts or endpoints.
    pub fn matching_url(
        mut self,
        description: impl Into<String>,
        check: impl Fn(&ModelUrl) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.url_checks.push((description.into(), Arc::new(check)));
        self
    }

    /// Delays the submission acknowledgement.
    pub fn after(mut self, duration: Duration) -> Self {
        self.submission = self.submission.after(duration);
        self
    }

    /// Scripts a single running observation with no retry hint.
    pub fn running(self) -> Self {
        self.poll(JobStatus::Running { retry_after: None })
    }

    /// Scripts one poll, with optional matching, timing, or transport failure.
    pub fn poll(mut self, reply: impl Into<Reply<JobReceipt, JobStatus<T>>>) -> Self {
        self.polls.push(reply.into());
        self
    }

    /// Scripts a final successful poll, filling known missing provider metadata.
    /// Use an explicit poll with a typed response to retain its metadata exactly.
    pub fn succeeds(mut self, value: T) -> ScenarioBuilder {
        let (provider, model) = match model_identity(&self.poll_key.target) {
            Ok(identity) => identity,
            Err(error) => {
                self.builder.errors.push(error.to_string());
                return self.finish();
            }
        };
        let Some(id) = self.poll_key.job_id.as_deref() else {
            self.builder
                .errors
                .push("mock queued job is missing its ID".into());
            return self.finish();
        };
        let value = (self.completion)(value, provider, model, id);
        self.poll(JobStatus::Succeeded(value)).finish()
    }

    /// Scripts a final provider-reported failure and returns the scenario builder.
    pub fn failed(self, error: RathError) -> ScenarioBuilder {
        self.poll(JobStatus::Failed(error)).finish()
    }

    /// Completes the script with the acknowledgement and any polls already supplied.
    /// With no polls this scripts submission only.
    pub fn finish(mut self) -> ScenarioBuilder {
        let submission = apply_url_checks(self.submission, &self.url_checks);
        let mut sequence = vec![Plan::Step(submission.draft(
            self.submit_key,
            self.project,
            &mut self.builder.errors,
        ))];
        for poll in self.polls {
            let poll = apply_url_checks(poll, &self.url_checks);
            sequence.push(Plan::Step(poll.draft(
                self.poll_key.clone(),
                poll_receipt,
                &mut self.builder.errors,
            )));
        }
        self.builder.segments.push(sequence);
        self.builder
    }
}

fn apply_url_checks<R: ?Sized + 'static, T: Send + 'static>(
    mut reply: Reply<R, T>,
    checks: &[UrlCheck],
) -> Reply<R, T> {
    for (description, check) in checks {
        let check = Arc::clone(check);
        reply = reply.matching_url(description.clone(), move |url| check(url));
    }
    reply
}

// Only the compact successful job reply supplies known/omitted metadata. Explicit poll
// values keep their exact contents, including deliberately absent or malformed metadata.
pub(super) trait QueuedMetadata {
    fn with_job_metadata(self, provider: Provider, model: &str, id: &str) -> Self;
}

macro_rules! media_job_metadata {
    ($($ty:ty),+ $(,)?) => {
        $(impl QueuedMetadata for $ty {
            fn with_job_metadata(mut self, provider: Provider, model: &str, id: &str) -> Self {
                // The queued-media backends attach their bound model and prediction ID;
                // fal attaches the job ID but may omit the model in its result.
                let queued_media = matches!(provider, Provider::WaveSpeed | Provider::Krea | Provider::Replicate);
                if self.provider_model().is_none() && queued_media {
                    self = self.with_provider_model(model);
                }
                if self.provider_request_id().is_none() && (queued_media || provider == Provider::Fal) {
                    self = self.with_provider_request_id(id);
                }
                if self.provider().is_none() {
                    self = self.with_provider(provider);
                }
                self
            }
        })+
    };
}
media_job_metadata!(
    ImageResponse,
    VideoResponse,
    AudioResponse,
    SpeechResponse,
    SttResponse,
    VoiceDesignResponse
);

impl QueuedMetadata for Voice {
    fn with_job_metadata(self, _: Provider, _: &str, _: &str) -> Self {
        // Voice is an identity, rather than a generation metadata response.
        self
    }
}

fn receipt(target: &str, id: &str, operation: JobOperation) -> Result<JobReceipt, RathError> {
    let (provider, model) = model_identity(target)?;
    validate_job_id(id)?;
    Ok(JobReceipt::new(
        id.into(),
        provider,
        model.into(),
        operation,
    ))
}

pub(super) fn poll_receipt<'a>(input: &'a Input<'a>) -> Option<&'a JobReceipt> {
    if let Input::Poll(receipt) = input {
        Some(*receipt)
    } else {
        None
    }
}
