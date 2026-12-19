use super::{
    GlobalReadTreeHead, GlobalReadTreeManifest,
    codec::{decode_global_tree_manifest, fetch_and_decode_global_centers, validate_tree_manifest},
};
use crate::{
    Error, Result,
    checkpoint::{checked_reference, corrupt, decode},
    model::Metric,
    storage::BlobStore,
};
use s3v_format::ShardBitSet;

#[derive(Clone, Debug, PartialEq)]
pub struct LoadedGlobalReadTree {
    pub manifest: GlobalReadTreeManifest,
    pub l0_centers: Vec<Vec<f64>>,
    pub l0_centers_f32: Option<s3v_index::FlatCentersF32>,
}

pub const DEFAULT_ROUTE_DISTANCE_RATIO: f64 = 1.6;

impl LoadedGlobalReadTree {
    pub(super) fn l0_count(&self) -> usize {
        self.l0_centers_f32
            .as_ref()
            .map_or(self.l0_centers.len(), s3v_index::FlatCentersF32::len)
    }
}

pub(super) enum RankedL0Groups {
    F32(Vec<(usize, f32)>),
    F64(Vec<(usize, f64)>),
}

impl RankedL0Groups {
    pub(super) fn best_dist(&self) -> Option<f64> {
        match self {
            Self::F32(rows) => rows.first().map(|&(_, dist)| f64::from(dist)),
            Self::F64(rows) => rows.first().map(|&(_, dist)| dist),
        }
    }
}

impl LoadedGlobalReadTree {
    /// Score global coarse `L0` centroids against `query` in RAM and collect the
    /// union of `coarse_shard_routing[g]` in ascending centroid distance order
    /// until `max_shards` unique shard ordinals are gathered, applying adaptive
    /// distance-ratio pruning past bounded min-probes so separated clusters
    /// avoid tail-shard fanout while tight clusters preserve recall.
    pub fn route_shards(&self, metric: Metric, query: &[f32], max_shards: usize) -> Vec<usize> {
        self.route_shards_with_ratio(metric, query, max_shards, DEFAULT_ROUTE_DISTANCE_RATIO)
    }

    /// Adaptive distance-ratio variant of [`Self::route_shards`]; pass
    /// `f64::INFINITY` to disable pruning and always fill up to `max_shards`.
    pub fn route_shards_with_ratio(
        &self,
        metric: Metric,
        query: &[f32],
        max_shards: usize,
        distance_ratio: f64,
    ) -> Vec<usize> {
        self.route_shards_with_filter(metric, query, max_shards, distance_ratio, |_| true)
    }

    /// Filter-aware variant of [`Self::route_shards_with_ratio`]; only shards where
    /// `allow_shard(shard_idx)` returns `true` count toward `max_shards`. When
    /// `distance_ratio` is non-finite and fewer than `max_shards` eligible shards were
    /// found in `coarse_shard_routing`, falls back in ascending ordinal order across
    /// remaining eligible shards so no uncovered eligible shard is dropped.
    pub fn route_shards_with_filter(
        &self,
        metric: Metric,
        query: &[f32],
        max_shards: usize,
        distance_ratio: f64,
        mut allow_shard: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let shard_count = self.manifest.shard_count;
        let l0_count = self.l0_count();
        if max_shards == 0 || shard_count == 0 || l0_count == 0 {
            return Vec::new();
        }
        let cap = max_shards.min(shard_count);
        let top_l0_bound = (cap * 4).max(16).min(l0_count);
        let ranked = self.rank_l0_groups(metric, query, top_l0_bound);
        let Some(best_dist) = ranked.best_dist() else {
            return Vec::new();
        };
        let min_probes = if cap >= 4 { 2 } else { 1 };
        let cutoff = if distance_ratio.is_finite() && distance_ratio >= 1.0 && best_dist.is_finite()
        {
            Some(if best_dist <= 1e-6 {
                1e-4 * distance_ratio
            } else {
                best_dist * distance_ratio
            })
        } else {
            None
        };
        let mut seen = ShardBitSet::new(shard_count);
        let mut out = if let Some(out) = self.collect_ranked_shards(
            &ranked,
            cap,
            min_probes,
            cutoff,
            &mut seen,
            &mut allow_shard,
        ) {
            out
        } else if top_l0_bound < l0_count {
            // Only if partial top_l0_bound had high shard overlap (or filtered pruning) and did
            // not hit cap or cutoff, rank all remaining L0 centroids cleanly.
            let full = self.rank_l0_groups(metric, query, l0_count);
            seen = ShardBitSet::new(shard_count);
            self.collect_ranked_shards(&full, cap, min_probes, cutoff, &mut seen, &mut allow_shard)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if cutoff.is_none() && out.len() < cap {
            for shard_idx in 0..shard_count {
                if seen.insert(shard_idx) && allow_shard(shard_idx) {
                    out.push(shard_idx);
                    if out.len() == cap {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Return all shards not in `already_probed`, ordered by descending `GlobalReadTree`
    /// centroid proximity, followed deterministically by any uncovered shard ordinals in ascending order.
    pub fn route_remaining_shards(
        &self,
        metric: Metric,
        query: &[f32],
        already_probed: &[usize],
    ) -> Vec<usize> {
        self.route_remaining_shards_with_distances(metric, query, already_probed)
            .into_iter()
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Return all shards not in `already_probed` paired with their minimum `L0` centroid
    /// distance in ascending proximity order, followed deterministically by any uncovered shard
    /// ordinals in ascending order with `f64::INFINITY`.
    pub fn route_remaining_shards_with_distances(
        &self,
        metric: Metric,
        query: &[f32],
        already_probed: &[usize],
    ) -> Vec<(usize, f64)> {
        let shard_count = self.manifest.shard_count;
        if shard_count == 0 {
            return Vec::new();
        }
        let mut seen = ShardBitSet::new(shard_count);
        for &idx in already_probed {
            seen.insert(idx);
        }
        let mut remaining =
            Vec::with_capacity(shard_count.saturating_sub(already_probed.len().min(shard_count)));
        let l0_count = self.l0_count();
        if l0_count > 0 {
            let ranked = self.rank_l0_groups(metric, query, l0_count);
            match ranked {
                RankedL0Groups::F32(rows) => {
                    self.collect_remaining_with_distances(
                        &rows,
                        shard_count,
                        &mut seen,
                        &mut remaining,
                    );
                }
                RankedL0Groups::F64(rows) => {
                    self.collect_remaining_with_distances(
                        &rows,
                        shard_count,
                        &mut seen,
                        &mut remaining,
                    );
                }
            }
        }
        for idx in 0..shard_count {
            if seen.insert(idx) {
                remaining.push((idx, f64::INFINITY));
            }
        }
        remaining
    }

    fn collect_remaining_with_distances<D: Copy + Into<f64>>(
        &self,
        ranked: &[(usize, D)],
        shard_count: usize,
        seen: &mut ShardBitSet,
        remaining: &mut Vec<(usize, f64)>,
    ) {
        for &(group, dist) in ranked {
            let dist = dist.into();
            let Some(shards) = self.manifest.coarse_shard_routing.get(group) else {
                continue;
            };
            for &shard_idx in shards {
                if shard_idx < shard_count && seen.insert(shard_idx) {
                    remaining.push((shard_idx, dist));
                }
            }
        }
    }

    pub(super) fn rank_l0_groups(
        &self,
        metric: Metric,
        query: &[f32],
        top_k: usize,
    ) -> RankedL0Groups {
        if let Some(flat) = self.l0_centers_f32.as_ref() {
            let limit = top_k.min(flat.len());
            if let Some(rows) = flat.rank_with_distances(metric, query, limit) {
                return RankedL0Groups::F32(rows);
            }
            return RankedL0Groups::F64(
                flat.rank_f64_fallback_with_distances(metric, query, limit),
            );
        }
        RankedL0Groups::F64(s3v_index::rank_centers_with_distances(
            metric,
            &self.l0_centers,
            query,
            top_k,
        ))
    }

    fn collect_ranked_shards(
        &self,
        ranked: &RankedL0Groups,
        cap: usize,
        min_probes: usize,
        cutoff: Option<f64>,
        seen: &mut ShardBitSet,
        allow_shard: &mut impl FnMut(usize) -> bool,
    ) -> Option<Vec<usize>> {
        match ranked {
            RankedL0Groups::F32(rows) => {
                self.collect_routed_shards(rows, cap, min_probes, cutoff, seen, allow_shard)
            }
            RankedL0Groups::F64(rows) => {
                self.collect_routed_shards(rows, cap, min_probes, cutoff, seen, allow_shard)
            }
        }
    }

    fn collect_routed_shards<D: Copy + Into<f64>>(
        &self,
        ranked: &[(usize, D)],
        cap: usize,
        min_probes: usize,
        cutoff: Option<f64>,
        seen: &mut ShardBitSet,
        allow_shard: &mut impl FnMut(usize) -> bool,
    ) -> Option<Vec<usize>> {
        let shard_count = seen.len();
        let mut out = Vec::with_capacity(cap);
        for &(group, dist) in ranked {
            let dist = dist.into();
            if out.len() >= min_probes
                && let Some(limit) = cutoff
                && dist > limit
            {
                return Some(out);
            }
            let Some(shards) = self.manifest.coarse_shard_routing.get(group) else {
                continue;
            };
            for &shard_idx in shards {
                if shard_idx < shard_count && seen.insert(shard_idx) && allow_shard(shard_idx) {
                    out.push(shard_idx);
                    if out.len() == cap {
                        return Some(out);
                    }
                }
            }
        }
        if ranked.len() >= self.l0_count() {
            Some(out)
        } else {
            None
        }
    }
}

pub async fn load_global_read_tree(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
) -> Result<Option<LoadedGlobalReadTree>> {
    if tenant.is_empty() || logical_index.is_empty() {
        return Err(Error::Invalid(
            "global read tree tenant and index required".into(),
        ));
    }
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let Some((head_bytes, _)) = blobs.read_global_tree_head(&head_key).await? else {
        return Ok(None);
    };
    let head: GlobalReadTreeHead = decode(&head_bytes)?;
    if uuid::Uuid::parse_str(&head.tree_uuid)
        .ok()
        .is_none_or(|parsed| parsed.to_string() != head.tree_uuid)
    {
        return Err(corrupt("global read tree head UUID invalid"));
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    checked_reference(&head.manifest, &expected_manifest_key)?;

    let manifest_payload = blobs.get(&head.manifest).await?;
    let manifest = decode_global_tree_manifest(&manifest_payload)?;
    if head.shard_count != manifest.shard_count {
        return Err(corrupt("global read tree head shard_count mismatch"));
    }
    validate_tree_manifest(&manifest, tenant, logical_index, &head.tree_uuid)?;
    let l0_centers =
        fetch_and_decode_global_centers(blobs, &manifest.l0_centers, manifest.l0_count).await?;
    let l0_centers_f32 = s3v_index::FlatCentersF32::from_f64_rows(&l0_centers);
    let l0_centers = if l0_centers_f32.is_some() {
        Vec::new()
    } else {
        l0_centers
    };
    Ok(Some(LoadedGlobalReadTree {
        manifest,
        l0_centers,
        l0_centers_f32,
    }))
}
