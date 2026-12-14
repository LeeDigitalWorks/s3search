#![forbid(unsafe_code)]
//! Shared typed identity, persisted record, snapshot and lifecycle contracts.
//!
//! This crate intentionally contains data contracts, not storage, query,
//! security or transport implementations. Generated wire types can be added
//! later without duplicating these canonical Rust types.

pub mod control;
pub mod jitter;
pub mod model;
pub mod slot;
pub use control::*;
pub use jitter::*;
pub use model::*;
pub use slot::*;
