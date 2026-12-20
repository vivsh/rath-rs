//! Feature-gated, deterministic backend scripts for application workflow tests.
mod fixture;
mod job;
mod operation;
mod remote;
mod reply;
mod scenario;
mod script;
pub use fixture::Fixture;
pub use job::JobScript;
pub use reply::{Reply, ScriptedStream};
pub use scenario::{MockCall, MockScenario};
pub use script::*;

#[cfg(feature = "local-media")]
mod local;
#[cfg(feature = "local-media")]
pub use local::*;
