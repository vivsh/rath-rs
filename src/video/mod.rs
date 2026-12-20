//! URL-routed asynchronous video generation and authenticated completion events.
mod client;

pub(crate) mod translator;
pub use translator::VideoTranslator;
mod types;
pub use crate::images::{Canvas, ResolutionTier};
pub use client::VideoOptions;
mod backend;
pub use backend::{VideoBackend, VideoClient};
pub use types::{
    DialogueOrder, DialogueSource, LipSyncMode, LipSyncModel, ReferenceOrder, VideoData,
    VideoEvent, VideoInput, VideoJobStatus, VideoReference, VideoRequest, VideoResponse,
    VideoSettings,
};

#[cfg(test)]
#[path = "tests/fixture.rs"]
pub(crate) mod tests_support;
