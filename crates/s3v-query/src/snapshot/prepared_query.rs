//! Task-local precomputed query transforms shared across concurrent shard searches.

use s3v_proto::Metric;
use std::sync::{Arc, OnceLock};

/// Precomputed query coordinates and lazy RaBitQ Walsh-Hadamard rotation shared across shards.
#[derive(Debug)]
pub struct PreparedVectorQuery {
    metric: Metric,
    dimension: usize,
    vector: Arc<[f32]>,
    coordinates: Arc<[f64]>,
    q_rot: OnceLock<Option<Arc<[f64]>>>,
}

impl PreparedVectorQuery {
    /// Compute normalized/Euclidean coordinates once; RaBitQ rotation is deferred until needed.
    pub fn new(metric: Metric, dimension: usize, vector: &[f32]) -> Self {
        Self {
            metric,
            dimension,
            vector: Arc::from(vector),
            coordinates: Arc::from(s3v_index::coordinates(metric, vector)),
            q_rot: OnceLock::new(),
        }
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn vector_arc(&self) -> Arc<[f32]> {
        Arc::clone(&self.vector)
    }

    pub fn coordinates(&self) -> &[f64] {
        &self.coordinates
    }

    pub fn coordinates_arc(&self) -> Arc<[f64]> {
        Arc::clone(&self.coordinates)
    }

    /// Return the lazily rotated RaBitQ query vector, computing FWHT at most once.
    pub fn rotated_query(&self) -> Option<&[f64]> {
        self.q_rot_slot().as_deref()
    }

    /// Return a shared handle to the lazily rotated RaBitQ query vector.
    pub fn rotated_query_arc(&self) -> Option<Arc<[f64]>> {
        self.q_rot_slot().as_ref().map(Arc::clone)
    }

    pub(crate) fn matches(&self, metric: Metric, dimension: usize, vector_len: usize) -> bool {
        self.metric == metric && self.dimension == dimension && self.coordinates.len() == vector_len
    }

    #[cfg(test)]
    pub(crate) fn is_rotated_initialized(&self) -> bool {
        self.q_rot.get().is_some()
    }

    fn q_rot_slot(&self) -> &Option<Arc<[f64]>> {
        self.q_rot.get_or_init(|| {
            s3v_index::rabitq::rotate(self.dimension, &self.coordinates)
                .ok()
                .map(Arc::from)
        })
    }
}

tokio::task_local! {
    static PREPARED_VECTOR_QUERY: Arc<PreparedVectorQuery>;
}

tokio::task_local! {
    static SKIP_MATCHED_RECORDS: bool;
}

/// Scope a precomputed query transform for shard snapshot searches on the current task.
pub async fn with_prepared_vector_query<F>(
    prepared: Arc<PreparedVectorQuery>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    PREPARED_VECTOR_QUERY.scope(prepared, future).await
}

/// Scope whether compact snapshot searches can omit building matched `Records`.
pub async fn with_skip_matched_records<F>(skip: bool, future: F) -> F::Output
where
    F: std::future::Future,
{
    SKIP_MATCHED_RECORDS.scope(skip, future).await
}

/// Return whether the current task requested skipping matched `Records` materialization.
pub(crate) fn skip_matched_records() -> bool {
    SKIP_MATCHED_RECORDS.try_with(|v| *v).unwrap_or(false)
}

/// Return the active [`PreparedVectorQuery`] only if its `(metric, dimension, vector_len)` matches.
pub(crate) fn active_prepared_query(
    metric: Metric,
    dimension: usize,
    vector_len: usize,
) -> Option<Arc<PreparedVectorQuery>> {
    PREPARED_VECTOR_QUERY
        .try_with(|prepared| {
            prepared
                .matches(metric, dimension, vector_len)
                .then(|| Arc::clone(prepared))
        })
        .ok()
        .flatten()
}
