//! Typed replies shared by single-operation and queued-job scripts.
use super::scenario::mismatch;
use super::script::{Draft, Input, Invocation, Key, Predicate, Step};
use crate::{
    ModelUrl, RathError, audio::voice::Voice, audio::voice_design::VoicePreview, llm::LlmEvent,
};
use http::HeaderMap;
use std::time::Duration;

pub(super) type Project<R> = for<'a> fn(&'a Input<'a>) -> Option<&'a R>;
type Check<R> = dyn for<'a> Fn(&Invocation<'a>, Project<R>) -> bool + Send + Sync;
struct ReplyPredicate<R: ?Sized> {
    description: String,
    check: Box<Check<R>>,
}

/// A typed operation response with optional request checks and timing controls.
/// Plain result values can be passed directly to the mock operation builders.
/// A detailed reply can annotate its request predicate with the corresponding request type.
///
/// ```compile_fail
/// use rath::{images::ImageResponse, testing::{MockScenario, Reply}, video::VideoRequest};
/// let wrong = Reply::ok(ImageResponse::new(vec![]))
///     .matching("wrong request type", |_: &VideoRequest| true);
/// let _ = MockScenario::builder().image("fal:///fixture").generate_image(wrong);
/// ```
pub struct Reply<R: ?Sized, T> {
    result: Result<T, RathError>,
    predicates: Vec<ReplyPredicate<R>>,
    delay: Duration,
    cancelled: bool,
}

impl<R: ?Sized + 'static, T: Send + 'static> Reply<R, T> {
    /// Returns a successful response.
    pub fn ok(value: T) -> Self {
        Self::from_result(Ok(value))
    }

    /// Returns a scripted operation failure.
    pub fn error(error: RathError) -> Self {
        Self::from_result(Err(error))
    }

    /// Expects an asynchronous operation to remain pending until dropped.
    pub fn cancelled() -> Self {
        let mut reply = Self::error(mismatch("cancelled mock operation has no result"));
        reply.cancelled = true;
        reply
    }

    fn from_result(result: Result<T, RathError>) -> Self {
        Self {
            result,
            predicates: Vec::new(),
            delay: Duration::ZERO,
            cancelled: false,
        }
    }

    /// Requires a pure predicate on the typed request to match.
    pub fn matching(
        mut self,
        description: impl Into<String>,
        check: impl Fn(&R) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.predicates.push(ReplyPredicate {
            description: description.into(),
            check: Box::new(move |invocation, project| {
                project(&invocation.input).is_some_and(&check)
            }),
        });
        self
    }

    /// Requires a caller-supplied header predicate. Header values are never logged.
    pub fn matching_headers(
        self,
        description: impl Into<String>,
        check: impl Fn(&HeaderMap) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| {
            invocation.headers.is_some_and(&check)
        })
    }

    /// Checks the resolved locator of a model-bound call. The locator is borrowed only
    /// during matching and its credentials are excluded from the call trace.
    pub fn matching_url(
        self,
        description: impl Into<String>,
        check: impl Fn(&ModelUrl) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| {
            invocation.url.is_some_and(&check)
        })
    }

    /// Delays completion of an asynchronous invocation after reservation.
    pub fn after(mut self, duration: Duration) -> Self {
        self.delay = duration;
        self
    }

    pub(super) fn matching_invocation(
        mut self,
        description: impl Into<String>,
        check: impl for<'a> Fn(&Invocation<'a>) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.predicates.push(ReplyPredicate {
            description: description.into(),
            check: Box::new(move |invocation, _| check(invocation)),
        });
        self
    }

    pub(super) fn map<U: Send + 'static>(self, transform: impl FnOnce(T) -> U) -> Reply<R, U> {
        Reply {
            result: self.result.map(transform),
            predicates: self.predicates,
            delay: self.delay,
            cancelled: self.cancelled,
        }
    }

    pub(super) fn draft(self, key: Key, project: Project<R>, errors: &mut Vec<String>) -> Draft {
        if key.operation.is_synchronous() && (self.cancelled || !self.delay.is_zero()) {
            errors.push(format!(
                "{key} is synchronous and cannot be delayed or cancelled"
            ));
        }
        if self.cancelled && !self.delay.is_zero() {
            errors.push(format!(
                "{key} cannot combine after() with indefinite cancellation"
            ));
        }
        let predicates = self
            .predicates
            .into_iter()
            .map(|predicate| Predicate {
                description: predicate.description,
                check: Box::new(move |invocation| (predicate.check)(invocation, project)),
            })
            .collect();
        (
            Step {
                key,
                predicates,
                delay: self.delay,
                cancelled: self.cancelled,
            },
            Box::new(self.result),
        )
    }
}

impl<R: ?Sized + 'static, T: Send + 'static> From<T> for Reply<R, T> {
    fn from(value: T) -> Self {
        Self::ok(value)
    }
}

impl<R: ?Sized + 'static> From<&str> for Reply<R, String> {
    fn from(value: &str) -> Self {
        Self::ok(value.to_owned())
    }
}

impl Reply<[u8], String> {
    /// Checks the MIME type and bytes of an upload.
    pub fn matching_upload(
        self,
        description: impl Into<String>,
        check: impl Fn(&str, &[u8]) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| {
            matches!(&invocation.input, Input::Upload { mime_type, bytes } if check(mime_type, bytes))
        })
    }
}

impl Reply<VoicePreview, Voice> {
    /// Checks the preview, requested voice name and native registration controls.
    pub fn matching_registration(
        self,
        description: impl Into<String>,
        check: impl Fn(&VoicePreview, &str, Option<&serde_json::Value>) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.matching_invocation(description, move |invocation| {
            matches!(&invocation.input, Input::VoiceRegister { preview, name, config } if check(preview, name, *config))
        })
    }
}

/// Owned script for a pull-driven LLM stream.
pub struct ScriptedStream {
    pub(super) events: Vec<Result<LlmEvent, RathError>>,
    pub(super) end: StreamEnd,
}

pub(super) enum StreamEnd {
    Terminal,
    Drop,
    Stall,
}

impl ScriptedStream {
    /// Creates a stream with exactly one terminal success or failure as its final event.
    pub fn new(
        events: impl IntoIterator<Item = Result<LlmEvent, RathError>>,
    ) -> Result<Self, RathError> {
        let events: Vec<_> = events.into_iter().collect();
        let terminal = |event: &Result<LlmEvent, RathError>| {
            matches!(event, Ok(LlmEvent::Completed { .. }) | Err(_))
        };
        if events
            .split_last()
            .is_none_or(|(last, prior)| !terminal(last) || prior.iter().any(terminal))
        {
            return Err(mismatch(
                "mock stream requires exactly one final terminal event",
            ));
        }
        Ok(Self {
            events,
            end: StreamEnd::Terminal,
        })
    }

    /// Expects cancellation after the listed provisional events have been read.
    pub fn cancelled(events: impl IntoIterator<Item = LlmEvent>) -> Result<Self, RathError> {
        Self::provisional(events, StreamEnd::Drop)
    }

    /// Yields the supplied provisional events, then remains pending until the stream is dropped.
    /// Useful for testing a timeout while awaiting the next event.
    pub fn stalled(events: impl IntoIterator<Item = LlmEvent>) -> Result<Self, RathError> {
        Self::provisional(events, StreamEnd::Stall)
    }

    fn provisional(
        events: impl IntoIterator<Item = LlmEvent>,
        end: StreamEnd,
    ) -> Result<Self, RathError> {
        let events: Vec<_> = events.into_iter().map(Ok).collect();
        if events
            .iter()
            .any(|event| matches!(event, Ok(LlmEvent::Completed { .. })))
        {
            return Err(mismatch(
                "nonterminal mock streams cannot contain a terminal event",
            ));
        }
        Ok(Self { events, end })
    }
}
