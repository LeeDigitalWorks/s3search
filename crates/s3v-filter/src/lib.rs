#![forbid(unsafe_code)]
//! Shared metadata-key and filter semantics for exact and vector-index queries.
//!
//! This crate has no engine, storage or scoring dependencies. Callers validate
//! request-boundary filters with [`validate_filter`] and retain [`matches`] as
//! the authoritative metadata predicate after pruning candidate blocks.

mod filter;

pub use filter::{
    Filter, MAX_FILTER_DEPTH, MAX_FILTER_LIST_LEN, MAX_FILTER_NODES, MAX_ID_BYTES,
    MAX_METADATA_BYTES, ValidationError, compare_numbers, is_finite_scalar, matches,
    matches_field_value, scalar_equals, validate_filter, validate_key,
};
