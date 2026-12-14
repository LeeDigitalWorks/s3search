#![forbid(unsafe_code)]
//! Deterministic centroid indexing and derived candidate-page codecs.
//!
//! This crate owns no durable manifest, object store, or exact-query scoring.
//! Checkpoint identity and aggregate record verification remain engine concerns.

pub mod candidate_bundles;
pub mod centroid_blocks;
mod centroids;
pub mod compact_candidates;
mod error;
pub mod exrabitq;
pub mod rabitq;
mod training;

pub use candidate_bundles::{Bundle, BundleProfile, OVERHEAD as BUNDLE_OVERHEAD};
#[doc(hidden)]
pub use centroids::dot_f32_4x8;
pub use centroids::{Centroids, FlatCentersF32, MIN_RECORDS, coordinates, squared_distance};
pub use compact_candidates::{Encoding, Page as CompactPage};
pub(crate) use error::corrupt;
pub use error::{Error, Result};
pub use s3v_format::layout::{MAX_CLUSTERS, MAX_PACKED_CENTROID_PAGES};
pub use training::{
    FlatCentroids, FlatSample, FlatTrainingOptions, FlatTrainingPlan, HierarchicalCentroids,
    HierarchicalTrainingOptions, TrainingPass, rank_centers, rank_centers_with_distances,
    training_charge,
};
