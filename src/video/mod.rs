//! URL-routed asynchronous video generation and authenticated completion events.
mod client;
mod types;
pub use client::VideoOptions;
mod backend;
pub use backend::{VideoBackend, VideoClient};
pub use types::{
    LipSyncMode, LipSyncModel, VideoData, VideoEvent, VideoInput, VideoJobStatus, VideoRequest,
    VideoResponse,
};

#[cfg(test)]
#[path = "tests/fixture.rs"]
pub(crate) mod tests_support;
