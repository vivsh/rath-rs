//! CPU inference using pinned local speech packages and the ordinary speech clients.
mod decode;
mod synthesizer;
mod transcription;

use crate::{
    ErrorKind, Provider, RathError,
    downloads::{Package, verify_installed},
};
use serde_json::Value;
use std::path::{Path, PathBuf};

pub(super) use synthesizer::speech;
pub(super) use transcription::transcription;

fn invalid(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::Validation, message)
}

fn failed(message: impl Into<String>) -> RathError {
    RathError::new(ErrorKind::Other, message)
}

fn unsupported(provider: Provider, message: &str) -> RathError {
    RathError::unsupported(provider, message)
}

/// Resolve and verify a caller-provisioned model package before opening its native runtime.
async fn setup(
    package: Package,
    directory: Option<PathBuf>,
    config: Option<&Value>,
) -> Result<(PathBuf, i32), RathError> {
    let threads = threads(config)?;
    let directory = directory.ok_or_else(|| invalid("local speech requires an installed package directory; use downloads::install and with_model_dir"))?;
    let directory = std::path::absolute(directory)
        .map_err(|e| RathError::from_native_error(ErrorKind::Validation, &e))?;
    verify_installed(package, &directory).await?;
    Ok((directory, threads))
}

fn threads(config: Option<&Value>) -> Result<i32, RathError> {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let default = available.min(4) as i32;
    let Some(value) = config else {
        return Ok(default);
    };
    let config = value
        .as_object()
        .ok_or_else(|| invalid("local speech provider_config must be an object"))?;
    if config.keys().any(|key| key != "threads") {
        return Err(invalid("local model provider_config accepts only threads"));
    }
    match config.get("threads") {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| i32::try_from(n).ok())
            .filter(|n| *n > 0 && *n as usize <= available)
            .ok_or_else(|| {
                invalid(format!(
                    "local speech threads must be an integer from 1 to {available}"
                ))
            }),
    }
}

fn no_request_config(config: Option<&Value>) -> Result<(), RathError> {
    if config.is_some_and(|config| !config.as_object().is_some_and(|map| map.is_empty())) {
        return Err(invalid(
            "local speech does not accept native per-request configuration",
        ));
    }
    Ok(())
}

fn native_path(directory: &Path, file: &str) -> Result<String, RathError> {
    let path = directory.join(file);
    path.to_str()
        .filter(|v| !v.contains('\0'))
        .map(str::to_owned)
        .ok_or_else(|| {
            invalid("local speech model path must be valid UTF-8 without NUL characters")
        })
}

fn worker_failed(error: tokio::task::JoinError) -> RathError {
    failed("local speech inference worker failed")
        .with_source(RathError::from_native_error(ErrorKind::Other, &error))
}

#[cfg(test)]
#[path = "local_speech/tests.rs"]
mod tests;
