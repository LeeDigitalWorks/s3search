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
    coordinates_f32: Option<Arc<[f32]>>,
    query_norm: Option<f64>,
    inv_query_norm: f64,
    valid_query: bool,
    q_rot: OnceLock<Option<Arc<[f64]>>>,
    q_rot_f32: OnceLock<Option<Arc<[f32]>>>,
}

impl PreparedVectorQuery {
    /// Compute normalized/Euclidean coordinates once; RaBitQ rotation is deferred until needed.
    pub fn new(metric: Metric, dimension: usize, vector: &[f32]) -> Self {
        let vector_arc: Arc<[f32]> = Arc::from(vector);
        let all_finite = (1..=s3v_format::MAX_DIMENSION).contains(&dimension)
            && vector.len() == dimension
            && vector.iter().all(|v| v.is_finite());
        let (valid_query, query_norm, inv_query_norm, coordinates_f32) = if !all_finite {
            (false, None, 1.0, None)
        } else {
            match metric {
                Metric::Euclidean => (true, None, 1.0, Some(Arc::clone(&vector_arc))),
                Metric::Cosine => {
                    let norm = crate::vector_l2_norm(vector);
                    let inv_norm = 1.0 / norm;
                    if !norm.is_finite() || norm <= 0.0 || !inv_norm.is_finite() {
                        (false, None, 1.0, None)
                    } else {
                        let mut unit_f32 = Vec::with_capacity(vector.len());
                        let mut unit_ok = true;
                        for &x in vector {
                            let f = (f64::from(x) / norm) as f32;
                            if !f.is_finite() {
                                unit_ok = false;
                                break;
                            }
                            unit_f32.push(f);
                        }
                        (
                            true,
                            Some(norm),
                            inv_norm,
                            unit_ok.then(|| Arc::from(unit_f32)),
                        )
                    }
                }
            }
        };
        Self {
            metric,
            dimension,
            vector: vector_arc,
            coordinates: Arc::from(s3v_index::coordinates(metric, vector)),
            coordinates_f32,
            query_norm,
            inv_query_norm,
            valid_query,
            q_rot: OnceLock::new(),
            q_rot_f32: OnceLock::new(),
        }
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn vector(&self) -> &[f32] {
        &self.vector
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

    pub fn coordinates_f32(&self) -> Option<&[f32]> {
        self.coordinates_f32.as_deref()
    }

    pub fn query_norm(&self) -> Option<f64> {
        self.query_norm
    }

    pub fn inv_query_norm(&self) -> f64 {
        self.inv_query_norm
    }

    pub fn is_valid_query(&self) -> bool {
        self.valid_query
    }

    /// Return the precomputed inverse query norm only when the query was already validated,
    /// matches `schema`, and `vector` aliases `self.vector`.
    pub(crate) fn prevalidated_inv_norm_for(
        &self,
        schema: &s3v_proto::IndexSchema,
        vector: &[f32],
    ) -> Option<f64> {
        (self.valid_query
            && s3v_format::validate_schema(schema).is_ok()
            && self.metric == schema.metric
            && self.dimension == schema.dimension
            && vector.len() == self.dimension
            && std::ptr::eq(vector.as_ptr(), self.vector.as_ptr()))
        .then_some(self.inv_query_norm)
    }

    /// Return the lazily rotated RaBitQ query vector, computing FWHT at most once.
    pub fn rotated_query(&self) -> Option<&[f64]> {
        self.q_rot_slot().as_deref()
    }

    /// Return a shared handle to the lazily rotated RaBitQ query vector.
    pub fn rotated_query_arc(&self) -> Option<Arc<[f64]>> {
        self.q_rot_slot().as_ref().map(Arc::clone)
    }

    /// Return the lazily rotated RaBitQ query vector narrowed to `f32`, computing FWHT at most once.
    pub fn rotated_query_f32(&self) -> Option<&[f32]> {
        self.q_rot_f32_slot().as_deref()
    }

    /// Return a shared handle to the lazily rotated RaBitQ query vector narrowed to `f32`.
    pub fn rotated_query_f32_arc(&self) -> Option<Arc<[f32]>> {
        self.q_rot_f32_slot().as_ref().map(Arc::clone)
    }

    pub(crate) fn matches(&self, metric: Metric, dimension: usize, vector: &[f32]) -> bool {
        self.metric == metric
            && self.dimension == dimension
            && self.coordinates.len() == vector.len()
            && self.vector.len() == vector.len()
            && (std::ptr::eq(self.vector.as_ptr(), vector.as_ptr())
                || self.vector.as_ref() == vector)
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

    fn q_rot_f32_slot(&self) -> &Option<Arc<[f32]>> {
        self.q_rot_f32.get_or_init(|| {
            let q = self.rotated_query()?;
            let mut out = Vec::with_capacity(q.len());
            for &v in q {
                let f = v as f32;
                if !f.is_finite() {
                    return None;
                }
                out.push(f);
            }
            Some(Arc::from(out))
        })
    }
}

/// Per-shard virtual-partition key ownership predicate scoped across async and blocking
/// search execution so donor shards never admit moved/unowned keys into shard-local top-k.
#[derive(Clone, Debug)]
pub struct ShardKeyOwnership {
    map: Arc<s3v_format::VirtualPartitionMap>,
    shard_idx: usize,
}

impl ShardKeyOwnership {
    pub fn new(map: Arc<s3v_format::VirtualPartitionMap>, shard_idx: usize) -> Self {
        Self { map, shard_idx }
    }

    #[inline]
    pub fn owns_key(&self, key: &str) -> bool {
        self.map.shard_for_key(key) == self.shard_idx
    }
}

tokio::task_local! {
    static PREPARED_VECTOR_QUERY: Arc<PreparedVectorQuery>;
}

tokio::task_local! {
    static SKIP_MATCHED_RECORDS: bool;
}

tokio::task_local! {
    static SHARD_KEY_OWNERSHIP: Option<ShardKeyOwnership>;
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

/// Scope key ownership filtering for shard vector/lexical candidate selection.
pub async fn with_shard_key_ownership<F>(
    ownership: Option<ShardKeyOwnership>,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    SHARD_KEY_OWNERSHIP.scope(ownership, future).await
}

/// Propagate key ownership filtering into synchronous `spawn_blocking` workers.
pub fn with_shard_key_ownership_sync<F, R>(ownership: Option<ShardKeyOwnership>, f: F) -> R
where
    F: FnOnce() -> R,
{
    match ownership {
        Some(owner) => SHARD_KEY_OWNERSHIP.sync_scope(Some(owner), f),
        None => f(),
    }
}

/// Return any active [`ShardKeyOwnership`] scoped to the current task.
pub fn current_shard_key_ownership() -> Option<ShardKeyOwnership> {
    SHARD_KEY_OWNERSHIP.try_with(Clone::clone).ok().flatten()
}

/// Return whether the current task's shard owns `key` (`true` when unscoped).
#[inline]
pub fn shard_owns_key(key: &str) -> bool {
    SHARD_KEY_OWNERSHIP
        .try_with(|owner| owner.as_ref().is_none_or(|check| check.owns_key(key)))
        .unwrap_or(true)
}

/// Return whether the current task requested skipping matched `Records` materialization.
pub fn skip_matched_records() -> bool {
    SKIP_MATCHED_RECORDS.try_with(|v| *v).unwrap_or(false)
}

/// Return the active [`PreparedVectorQuery`] only if its `(metric, dimension, vector)` matches.
pub(crate) fn active_prepared_query(
    metric: Metric,
    dimension: usize,
    vector: &[f32],
) -> Option<Arc<PreparedVectorQuery>> {
    PREPARED_VECTOR_QUERY
        .try_with(|prepared| {
            prepared
                .matches(metric, dimension, vector)
                .then(|| Arc::clone(prepared))
        })
        .ok()
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_query_f32_caches_narrowed_rotation_and_handles_overflow() {
        let query: Vec<f32> = (0..12).map(|i| ((i as f32) - 5.0) * 0.25).collect();
        let prepared = PreparedVectorQuery::new(Metric::Euclidean, 12, &query);
        assert!(prepared.q_rot_f32.get().is_none());
        assert!(!prepared.is_rotated_initialized());

        let rot_f32_arc_1 = prepared
            .rotated_query_f32_arc()
            .expect("valid f32 rotation");
        let rot_f32_arc_2 = prepared
            .rotated_query_f32_arc()
            .expect("cached f32 rotation");
        assert!(Arc::ptr_eq(&rot_f32_arc_1, &rot_f32_arc_2));
        assert!(prepared.is_rotated_initialized());

        let rot_f64 = prepared.rotated_query().expect("f64 rotation initialized");
        let rot_f32 = prepared.rotated_query_f32().expect("f32 rotation slice");
        let expected: Vec<f32> = rot_f64.iter().map(|&v| v as f32).collect();
        assert_eq!(rot_f32, expected.as_slice());

        // Non-finite f32 narrowing returns None cleanly (dim=8 guarantees |max(q_rot)| >= sqrt(2) * f32::MAX).
        let huge = vec![f32::MAX; 8];
        let huge_prepared = PreparedVectorQuery::new(Metric::Euclidean, 8, &huge);
        assert!(huge_prepared.rotated_query().is_some());
        assert!(huge_prepared.rotated_query_f32().is_none());
        assert!(huge_prepared.rotated_query_f32_arc().is_none());

        // Invalid dimension returns None cleanly.
        let invalid = PreparedVectorQuery::new(Metric::Euclidean, 0, &[]);
        assert!(invalid.rotated_query_f32().is_none());
    }
}
