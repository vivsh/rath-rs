//! Downloads supported packages into an application-owned directory.
mod catalog;
mod install;

pub use catalog::Package;
pub use install::install;

#[cfg(feature = "local-speech")]
pub(crate) use install::verify_installed;
