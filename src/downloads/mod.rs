//! Downloads supported packages into an application-owned directory.
mod catalog;
mod install;

pub use catalog::Package;
pub use install::install;
