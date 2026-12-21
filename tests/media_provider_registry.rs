//! External adapters exercised strictly through Rath's public extension API.
#[path = "media_provider_registry/builtins.rs"]
mod builtins;
#[path = "media_provider_registry/diagnostics.rs"]
mod diagnostics;
#[path = "media_provider_registry/http.rs"]
mod http;
#[path = "media_provider_registry/media.rs"]
mod media;
#[path = "media_provider_registry/tts.rs"]
mod tts;
#[path = "media_provider_registry/video.rs"]
mod video;

use ::rath;
#[path = "../src/tests/media_jobs.rs"]
mod media_jobs;

#[path = "support/catalog.rs"]
mod catalog_fixture;
