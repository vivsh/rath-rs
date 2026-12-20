//! Ordered expectation matching and operation-local execution claims.

use crate::{ErrorKind, RathError};
use std::{
    any::Any,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use super::script::{
    Draft, Invocation, Key, Plan, Predicate, ScenarioBuilder, Step, ValidationRule,
};

type Outcome = Box<dyn Any + Send>;

pub(super) fn mismatch(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

/// One invocation of the scenario. Payloads and credentials are excluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockCall {
    /// Bare model locator or non-model binding.
    pub target: String,
    /// Invoked capability operation.
    pub operation: &'static str,
    /// Job identifier for polls and billing.
    pub job_id: Option<String>,
    /// Whether an expectation was reserved.
    pub matched: bool,
}

impl From<&Key> for MockCall {
    fn from(key: &Key) -> Self {
        Self {
            target: key.target.clone(),
            operation: key.operation.name(),
            job_id: key.job_id.clone(),
            matched: true,
        }
    }
}

enum Slot {
    Ready(Outcome),
    InFlight,
    Finished,
}

struct Progress {
    slots: Vec<Slot>,
    calls: Vec<MockCall>,
    violations: Vec<String>,
    violation_count: usize,
}

impl Progress {
    // Retain a bounded amount of failure evidence, even when an application retries.
    fn violation(&mut self, detail: String) {
        self.violation_count = self.violation_count.saturating_add(1);
        if self.violations.len() < 32 {
            self.violations.push(detail);
        }
    }
}

struct Scenario {
    plan: Vec<Plan<usize>>,
    steps: Vec<Step>,
    validation: Vec<ValidationRule>,
    progress: Mutex<Progress>,
}

fn index_plan(node: Plan<Draft>, steps: &mut Vec<Step>, slots: &mut Vec<Slot>) -> Plan<usize> {
    match node {
        Plan::Step((step, outcome)) => {
            let id = steps.len();
            steps.push(step);
            slots.push(Slot::Ready(outcome));
            Plan::Step(id)
        }
        Plan::Parallel(branches) => Plan::Parallel(
            branches
                .into_iter()
                .map(|branch| {
                    branch
                        .into_iter()
                        .map(|node| index_plan(node, steps, slots))
                        .collect()
                })
                .collect(),
        ),
    }
}

// Returns whether the sequence is unfinished, including a branch waiting on an in-flight call.
fn collect_heads(sequence: &[Plan<usize>], slots: &[Slot], eligible: &mut Vec<usize>) -> bool {
    for node in sequence {
        match node {
            Plan::Step(id) => match &slots[*id] {
                Slot::Ready(_) => {
                    eligible.push(*id);
                    return true;
                }
                Slot::InFlight => return true,
                Slot::Finished => {}
            },
            Plan::Parallel(branches) => {
                let mut pending = false;
                for branch in branches {
                    pending |= collect_heads(branch, slots, eligible);
                }
                if pending {
                    return true;
                }
            }
        }
    }
    false
}

/// Shared, single-use workflow script. Each client and registry shares its progress.
#[derive(Clone)]
pub struct MockScenario {
    inner: Arc<Scenario>,
}

impl MockScenario {
    /// Starts a new, empty scripted workflow.
    pub fn builder() -> ScenarioBuilder {
        ScenarioBuilder::default()
    }

    pub(super) fn from_builder(builder: ScenarioBuilder) -> Result<Self, RathError> {
        if !builder.errors.is_empty() {
            return Err(mismatch(builder.errors.join("; ")));
        }
        for (index, rule) in builder.validation.iter().enumerate() {
            if builder.validation[..index]
                .iter()
                .any(|previous| previous.key == rule.key)
            {
                return Err(mismatch(format!(
                    "duplicate mock validation rule for {}",
                    rule.key
                )));
            }
        }
        let mut steps = Vec::new();
        let mut slots = Vec::new();
        let plan = builder
            .segments
            .into_iter()
            .flatten()
            .map(|node| index_plan(node, &mut steps, &mut slots))
            .collect();
        Ok(Self {
            inner: Arc::new(Scenario {
                plan,
                steps,
                validation: builder.validation,
                progress: Mutex::new(Progress {
                    slots,
                    calls: Vec::new(),
                    violations: Vec::new(),
                    violation_count: 0,
                }),
            }),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, Progress>, RathError> {
        self.inner
            .progress
            .lock()
            .map_err(|_| mismatch("mock scenario progress mutex was poisoned"))
    }

    fn eligible(&self, progress: &Progress) -> Vec<usize> {
        let mut eligible = Vec::new();
        collect_heads(&self.inner.plan, &progress.slots, &mut eligible);
        eligible
    }

    /// Fails if any scripted operation was pending, cancelled unexpectedly, or unmatched.
    pub fn verify(&self) -> Result<(), RathError> {
        let progress = self.lock()?;
        let pending: Vec<_> = progress
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| !matches!(slot, Slot::Finished))
            .map(|(id, _)| format!("#{} {}", id + 1, self.inner.steps[id].key))
            .collect();
        if pending.is_empty() && progress.violation_count == 0 {
            return Ok(());
        }
        Err(mismatch(format!(
            "mock verification failed: {} violation(s) [{}]; unfinished [{}]",
            progress.violation_count,
            progress.violations.join("; "),
            pending.join("; ")
        )))
    }

    /// Returns a snapshot of matched and unexpected invocations without request payloads.
    pub fn calls(&self) -> Result<Vec<MockCall>, RathError> {
        Ok(self.lock()?.calls.clone())
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &Key> {
        self.inner
            .steps
            .iter()
            .map(|step| &step.key)
            .chain(self.inner.validation.iter().map(|rule| &rule.key))
    }

    pub(super) fn validate(&self, key: &Key, invocation: &Invocation<'_>) -> Result<(), RathError> {
        match self.inner.validation.iter().find(|rule| rule.key == *key) {
            Some(rule) => (rule.check)(invocation),
            None => Ok(()),
        }
    }

    pub(super) fn unexpected(&self, key: &Key, detail: String) -> RathError {
        match self.lock() {
            Ok(mut progress) => Self::record_unexpected(&mut progress, key, &detail),
            Err(error) => return error.with_source(mismatch(detail)),
        }
        mismatch(detail)
    }

    fn record_unexpected(progress: &mut Progress, key: &Key, detail: &str) {
        if progress.violation_count < 32 {
            progress.calls.push(MockCall {
                matched: false,
                ..MockCall::from(key)
            });
        }
        progress.violation(detail.to_owned());
    }

    /// Evaluate user predicates outside the lock, then reserve one eligible result atomically.
    pub(super) fn claim<T: Send + 'static>(
        &self,
        key: &Key,
        invocation: &Invocation<'_>,
    ) -> Result<Claim<T>, RathError> {
        loop {
            let eligible = {
                let progress = self.lock()?;
                self.eligible(&progress)
            };
            let matches: Vec<_> = eligible
                .iter()
                .copied()
                .filter(|id| {
                    let step = &self.inner.steps[*id];
                    step.key == *key
                        && step
                            .predicates
                            .iter()
                            .all(|predicate: &Predicate| (predicate.check)(invocation))
                })
                .collect();
            let mut progress = self.lock()?;
            if self.eligible(&progress) != eligible {
                continue;
            }
            let [id] = matches.as_slice() else {
                let detail = if matches.is_empty() {
                    let expected = eligible
                        .iter()
                        .map(|id| {
                            let step = &self.inner.steps[*id];
                            format!(
                                "{} [{}]",
                                step.key,
                                step.predicates
                                    .iter()
                                    .map(|p| p.description.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    format!("unexpected {key}; eligible expectations: [{expected}]")
                } else {
                    format!("ambiguous {key}; matching steps: {matches:?}")
                };
                Self::record_unexpected(&mut progress, key, &detail);
                return Err(mismatch(detail));
            };
            let id = *id;
            let Slot::Ready(outcome) = std::mem::replace(&mut progress.slots[id], Slot::InFlight)
            else {
                return Err(mismatch("mock expectation lost its available result"));
            };
            progress.calls.push(MockCall::from(key));
            drop(progress);
            let mut claim = Claim {
                scenario: self.clone(),
                id: Some(id),
                result: None,
                expect_cancel: self.inner.steps[id].cancelled,
                delay: self.inner.steps[id].delay,
            };
            return match outcome.downcast::<Result<T, RathError>>() {
                Ok(result) => {
                    claim.result = Some(*result);
                    Ok(claim)
                }
                Err(_) => Err(mismatch("mock expectation result type was inconsistent")),
            };
        }
    }

    pub(super) fn run<T: Send + 'static>(
        &self,
        key: &Key,
        invocation: &Invocation<'_>,
    ) -> Result<T, RathError> {
        self.claim::<T>(key, invocation)?.finish()
    }

    pub(super) async fn run_async<T: Send + 'static>(
        &self,
        key: &Key,
        invocation: &Invocation<'_>,
    ) -> Result<T, RathError> {
        let mut claim = self.claim::<T>(key, invocation)?;
        claim.wait().await;
        claim.finish()
    }

    pub(super) fn has_operation(&self, operation: super::operation::Operation) -> bool {
        self.inner
            .steps
            .iter()
            .any(|step| step.key.operation == operation)
    }

    fn complete(&self, id: usize, cancellation: bool) -> Result<(), RathError> {
        let mut progress = self.lock()?;
        progress.slots[id] = Slot::Finished;
        if cancellation {
            progress.violation(format!(
                "operation cancelled before completion: {}",
                self.inner.steps[id].key
            ));
        }
        Ok(())
    }
}

pub(super) struct Claim<T> {
    scenario: MockScenario,
    id: Option<usize>,
    pub(super) result: Option<Result<T, RathError>>,
    pub(super) expect_cancel: bool,
    delay: Duration,
}

impl<T> Claim<T> {
    pub(super) async fn wait(&mut self) {
        if self.expect_cancel {
            std::future::pending::<()>().await;
        }
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
    }

    pub(super) fn finish(mut self) -> Result<T, RathError> {
        self.complete()?;
        self.result
            .take()
            .ok_or_else(|| mismatch("mock result was already consumed"))?
    }

    pub(super) fn complete(&mut self) -> Result<(), RathError> {
        if let Some(id) = self.id {
            self.scenario.complete(id, false)?;
            self.id = None;
        }
        Ok(())
    }
}

impl<T> Drop for Claim<T> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take()
            && let Err(error) = self.scenario.complete(id, !self.expect_cancel)
        {
            tracing::error!(%error, "could not record cancelled mock invocation");
        }
    }
}
