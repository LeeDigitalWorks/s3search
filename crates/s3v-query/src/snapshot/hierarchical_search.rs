//! Protected 2-level hierarchical IVF query execution over lazy L1 partitions.
use super::{
    CheckpointKey, HierarchicalL1Partition, ProtectedCheckpointView, Records, SnapshotCache,
    SnapshotReadRef, compact_search, compact_workspace, replay_cache::ReplayOverlay, route_plan,
};
use crate::{CentroidQuery, Result, SearchHit, snapshot::MaterializationTiming};
use futures::{FutureExt, StreamExt, TryStreamExt};
use s3v_index::centroid_blocks::Cluster;
use s3v_proto::{IndexId, Snapshot};
use std::sync::Arc;
use tokio::sync::Semaphore;

pub const DEFAULT_HIERARCHICAL_L0_PROBES: usize = 4;
const L1_PARTITION_FETCH_WIDTH: usize = 8;

tokio::task_local! {
    static HIERARCHICAL_L0_PROBES: usize;
}

tokio::task_local! {
    static COMPACT_RERANK_OVERRIDE: usize;
}

/// Scope an explicit hierarchical `L0` probe count for `search_centroid_snapshot*` calls.
pub async fn with_hierarchical_l0_probes<F>(l0_probes: usize, future: F) -> F::Output
where
    F: std::future::Future,
{
    HIERARCHICAL_L0_PROBES.scope(l0_probes, future).await
}

/// Scope an explicit unfiltered `compact_rerank` limit for hierarchical snapshot searches.
pub async fn with_compact_rerank_override<F>(rerank: usize, future: F) -> F::Output
where
    F: std::future::Future,
{
    COMPACT_RERANK_OVERRIDE.scope(rerank, future).await
}

fn active_l0_probes(explicit: Option<usize>) -> usize {
    explicit
        .or_else(|| HIERARCHICAL_L0_PROBES.try_with(|v| *v).ok())
        .unwrap_or(DEFAULT_HIERARCHICAL_L0_PROBES)
        .max(1)
}

#[allow(clippy::too_many_arguments)]
pub async fn search_hierarchical_snapshot(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: CentroidQuery<'_>,
    l0_probes: usize,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<SearchHit>, Arc<Records>)>> {
    let Some(manifest) = snapshot.manifest.clone() else {
        return Ok(None);
    };
    crate::validate_snapshot_membership(snapshot)?;
    let key = CheckpointKey {
        index: id.clone(),
        schema: snapshot.schema.clone(),
        manifest,
    };
    let directory = cache.centroid_directory(blobs, &key).await?;
    let Some(l0_centers) = directory.hierarchical_l0_centers() else {
        return Ok(None);
    };
    search_hierarchical_snapshot_observed(
        blobs,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        &key,
        directory.as_ref().as_ref(),
        l0_centers,
        request,
        Some(l0_probes),
        timing,
    )
    .await
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_hierarchical_snapshot_observed(
    blobs: SnapshotReadRef<'_>,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
    l0_centers: &[Vec<f64>],
    request: CentroidQuery<'_>,
    l0_probes_override: Option<usize>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<SearchHit>, Arc<Records>)> {
    let route = match request.filter {
        Some(_) => "ann_filtered_checkpoint",
        None => "ann_checkpoint",
    };
    cache.metrics.observe_centroid_query_route(route);

    let prepared = super::active_prepared_query(
        key.schema.metric,
        snapshot.schema.dimension,
        request.vector.len(),
    );
    let prepared_f32 = prepared.as_deref().and_then(|p| p.coordinates_f32());
    let initial_l0 = active_l0_probes(l0_probes_override).min(l0_centers.len());
    let l0_rank_cap = if request.filter.is_some() {
        l0_centers.len()
    } else {
        initial_l0
    };
    let l0_order = if l0_centers.is_empty() {
        Vec::new()
    } else {
        directory
            .hierarchical_l0_centers_f32()
            .and_then(|flat| {
                prepared_f32
                    .and_then(|pf32| flat.rank_prepared(pf32, l0_rank_cap))
                    .or_else(|| flat.rank(key.schema.metric, request.vector, l0_rank_cap))
            })
            .unwrap_or_else(|| {
                s3v_index::rank_centers(key.schema.metric, l0_centers, request.vector, l0_rank_cap)
            })
    };
    let initial_l0 = initial_l0.min(l0_order.len());
    let mut next_l0 = initial_l0;
    let overlay_fut = async {
        let wal_overlay = cache
            .ann_overlay(blobs, key, snapshot, budget, timing.as_deref_mut())
            .await?;
        compact_search::merge_delta_and_wal_overlay(blobs, cache, key, directory, wal_overlay).await
    };
    let (overlay, initial_partitions) = tokio::try_join!(
        overlay_fut.boxed(),
        load_l1_partitions(blobs, cache, directory, key, &l0_order[..initial_l0]).boxed(),
    )?;

    let encoding = directory.compact_encoding().or_else(|| {
        initial_partitions
            .iter()
            .find_map(|partition| partition.compact_encoding)
    });

    if let Some(encoding) = encoding {
        let owned_coordinates;
        let coordinates: &[f64] = match prepared.as_deref() {
            Some(prepared) => prepared.coordinates(),
            None => {
                owned_coordinates = s3v_index::coordinates(key.schema.metric, request.vector);
                &owned_coordinates
            }
        };
        let rot_dim = if matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) {
            snapshot.schema.dimension
        } else {
            0
        };
        let (initial_clusters, initial_rotations, initial_centers, initial_distances) =
            collect_eligible_clusters_with_rotations(
                &initial_partitions,
                rot_dim,
                coordinates,
                prepared_f32,
                request.filter,
            );
        let max_candidates = compact_workspace::max_selected_candidates_for_budget(
            workspace,
            snapshot.schema.dimension,
        );
        let default_rerank = match encoding {
            s3v_index::Encoding::Int8 => 32,
            s3v_index::Encoding::OneBit => 512,
            s3v_index::Encoding::RaBitQ => 128,
            s3v_index::Encoding::ExRaBitQ2 => 32,
            s3v_index::Encoding::ExRaBitQ4 => 16,
        };
        let base_rerank = if request.filter.is_none() {
            COMPACT_RERANK_OVERRIDE
                .try_with(|v| *v)
                .ok()
                .or(compact_rerank)
        } else {
            compact_rerank
        };
        let rerank_limit = if request.filter.is_some() {
            Some(
                base_rerank
                    .unwrap_or(default_rerank)
                    .max(request.top_k.saturating_mul(4))
                    .min(max_candidates)
                    .max(request.top_k),
            )
        } else {
            base_rerank
        };
        let (mut best_hits, mut best_records) = compact_search::search_compact_pages_timed(
            blobs,
            cache,
            cpu.clone(),
            workspace,
            key,
            directory,
            encoding,
            &initial_clusters,
            &initial_rotations,
            &initial_centers,
            initial_distances.as_deref().unwrap_or(&[]),
            request,
            rerank_limit,
            Arc::clone(&overlay),
            timing.as_deref_mut(),
        )
        .await?;

        if request.filter.is_some() && best_hits.len() < request.top_k {
            let expanded_rerank = Some(
                rerank_limit
                    .unwrap_or(default_rerank)
                    .saturating_mul(4)
                    .clamp(256, 2048)
                    .min(max_candidates)
                    .max(request.top_k),
            );
            if !initial_clusters.is_empty() && expanded_rerank != rerank_limit {
                let (retry_hits, retry_records) = compact_search::search_compact_pages_timed(
                    blobs,
                    cache,
                    cpu.clone(),
                    workspace,
                    key,
                    directory,
                    encoding,
                    &initial_clusters,
                    &initial_rotations,
                    &initial_centers,
                    initial_distances.as_deref().unwrap_or(&[]),
                    request,
                    expanded_rerank,
                    Arc::clone(&overlay),
                    timing.as_deref_mut(),
                )
                .await?;
                merge_search_results(
                    &mut best_hits,
                    &mut best_records,
                    retry_hits,
                    &retry_records,
                    request.top_k,
                );
            }
            if best_hits.len() < request.top_k && next_l0 < l0_order.len() {
                let empty_overlay = Arc::new(ReplayOverlay {
                    changed: overlay.changed.clone(),
                    records: Records::new(),
                });
                while best_hits.len() < request.top_k && next_l0 < l0_order.len() {
                    let end_l0 = (next_l0 + L1_PARTITION_FETCH_WIDTH).min(l0_order.len());
                    let wave_partitions = load_l1_partitions(
                        blobs,
                        cache,
                        directory,
                        key,
                        &l0_order[next_l0..end_l0],
                    )
                    .await?;
                    next_l0 = end_l0;
                    let (wave_clusters, wave_rotations, wave_centers, wave_distances) =
                        collect_eligible_clusters_with_rotations(
                            &wave_partitions,
                            rot_dim,
                            coordinates,
                            prepared_f32,
                            request.filter,
                        );
                    if wave_clusters.is_empty() {
                        continue;
                    }
                    let wave_request = CentroidQuery {
                        probes: request.probes.max(request.top_k),
                        ..request
                    };
                    let (wave_hits, wave_records) = compact_search::search_compact_pages_timed(
                        blobs,
                        cache,
                        cpu.clone(),
                        workspace,
                        key,
                        directory,
                        encoding,
                        &wave_clusters,
                        &wave_rotations,
                        &wave_centers,
                        wave_distances.as_deref().unwrap_or(&[]),
                        wave_request,
                        expanded_rerank,
                        Arc::clone(&empty_overlay),
                        timing.as_deref_mut(),
                    )
                    .await?;
                    merge_search_results(
                        &mut best_hits,
                        &mut best_records,
                        wave_hits,
                        &wave_records,
                        request.top_k,
                    );
                }
            }
        }
        return Ok((best_hits, best_records));
    }

    let mut initial_clusters = collect_eligible_clusters(&initial_partitions, request.filter);
    route_plan::rank_postings(
        key.schema.metric,
        request.vector,
        &mut initial_clusters,
        |cluster| &cluster.center,
    );
    let (mut best_hits, mut best_records) = compact_search::search_centroid_pages_overlay(
        blobs,
        cache,
        key,
        directory,
        cpu.clone(),
        &initial_clusters,
        request,
        Arc::clone(&overlay),
        timing.as_deref_mut(),
    )
    .await?;

    if request.filter.is_some() && best_hits.len() < request.top_k && next_l0 < l0_order.len() {
        let empty_overlay = Arc::new(ReplayOverlay {
            changed: overlay.changed.clone(),
            records: Records::new(),
        });
        while best_hits.len() < request.top_k && next_l0 < l0_order.len() {
            let end_l0 = (next_l0 + L1_PARTITION_FETCH_WIDTH).min(l0_order.len());
            let wave_partitions =
                load_l1_partitions(blobs, cache, directory, key, &l0_order[next_l0..end_l0])
                    .await?;
            next_l0 = end_l0;
            let mut wave_clusters = collect_eligible_clusters(&wave_partitions, request.filter);
            if wave_clusters.is_empty() {
                continue;
            }
            route_plan::rank_postings(
                key.schema.metric,
                request.vector,
                &mut wave_clusters,
                |cluster| &cluster.center,
            );
            let wave_request = CentroidQuery {
                probes: request.probes.max(request.top_k),
                ..request
            };
            let (wave_hits, wave_records) = compact_search::search_centroid_pages_overlay(
                blobs,
                cache,
                key,
                directory,
                cpu.clone(),
                &wave_clusters,
                wave_request,
                Arc::clone(&empty_overlay),
                timing.as_deref_mut(),
            )
            .await?;
            merge_search_results(
                &mut best_hits,
                &mut best_records,
                wave_hits,
                &wave_records,
                request.top_k,
            );
        }
    }

    Ok((best_hits, best_records))
}

async fn load_l1_partitions(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    directory: &dyn ProtectedCheckpointView,
    key: &CheckpointKey,
    ordinals: &[usize],
) -> Result<Vec<Arc<HierarchicalL1Partition>>> {
    if ordinals.is_empty() {
        return Ok(Vec::new());
    }
    let mut cached = Vec::with_capacity(ordinals.len());
    let mut all_hit = true;
    for &l0 in ordinals {
        if let Some(partition) = cache.cached_hierarchical_l1_partition(key, l0) {
            cached.push(partition);
        } else {
            all_hit = false;
            break;
        }
    }
    if all_hit {
        return Ok(cached);
    }
    futures::stream::iter(ordinals.iter().copied())
        .map(|l0| cache.hierarchical_l1_partition(blobs, directory, key, l0))
        .buffered(L1_PARTITION_FETCH_WIDTH)
        .try_collect()
        .await
}

type EligibleClusterSelection<'a> = (
    Vec<&'a Cluster>,
    Vec<Option<&'a Arc<[f32]>>>,
    Vec<&'a Arc<[f64]>>,
    Option<Vec<f64>>,
);

fn collect_eligible_clusters<'a>(
    partitions: &'a [Arc<HierarchicalL1Partition>],
    filter: Option<&s3v_filter::Filter>,
) -> Vec<&'a Cluster> {
    let total_clusters: usize = partitions.iter().map(|p| p.clusters.len()).sum();
    let mut clusters = Vec::with_capacity(total_clusters);
    for partition in partitions {
        for cluster in &partition.clusters {
            if filter.is_none_or(|f| cluster.may_match(f)) {
                clusters.push(cluster);
            }
        }
    }
    clusters
}

fn collect_eligible_clusters_with_rotations<'a>(
    partitions: &'a [Arc<HierarchicalL1Partition>],
    rotation_dim: usize,
    coordinates: &[f64],
    prepared_f32: Option<&[f32]>,
    filter: Option<&s3v_filter::Filter>,
) -> EligibleClusterSelection<'a> {
    let total_clusters: usize = partitions.iter().map(|p| p.clusters.len()).sum();
    let mut clusters = Vec::with_capacity(total_clusters);
    let mut rotations = if rotation_dim > 0 {
        Vec::with_capacity(total_clusters)
    } else {
        Vec::new()
    };
    let mut centers = if rotation_dim == 0 {
        Vec::with_capacity(total_clusters)
    } else {
        Vec::new()
    };
    let mut flat_distances = Vec::new();
    let mut all_flat_ok = true;
    for partition in partitions {
        let rots = (rotation_dim > 0)
            .then(|| partition.rotated_centers_f32(rotation_dim))
            .flatten();
        let shared = (rotation_dim == 0).then(|| partition.shared_centers());
        let part_dists = if all_flat_ok && !partition.clusters.is_empty() {
            match partition.flat_centers().and_then(|flat| {
                prepared_f32
                    .and_then(|pf32| flat.squared_distances_for_f32(pf32))
                    .or_else(|| flat.squared_distances_for_coordinates(coordinates))
            }) {
                Some(dists) if dists.len() == partition.clusters.len() => Some(dists),
                _ => {
                    all_flat_ok = false;
                    None
                }
            }
        } else {
            None
        };
        for (idx, cluster) in partition.clusters.iter().enumerate() {
            if filter.is_none_or(|f| cluster.may_match(f)) {
                clusters.push(cluster);
                if let Some(dists) = &part_dists {
                    if flat_distances.capacity() == 0 {
                        flat_distances.reserve(total_clusters);
                    }
                    flat_distances.push(dists[idx]);
                }
                if rotation_dim > 0 {
                    rotations.push(rots.and_then(|slice| slice.get(idx)));
                } else if let Some(shared_slice) = shared {
                    centers.push(&shared_slice[idx]);
                }
            }
        }
    }
    let distances = all_flat_ok.then_some(flat_distances);
    (clusters, rotations, centers, distances)
}

fn merge_search_results(
    best_hits: &mut Vec<SearchHit>,
    best_records: &mut Arc<Records>,
    extra_hits: Vec<SearchHit>,
    extra_records: &Records,
    top_k: usize,
) {
    if extra_hits.is_empty() {
        return;
    }
    let best_len = best_hits.len();
    // Preserve exact provenance parity with `BTreeMap`: `best_hits` wins over
    // `extra_hits` (last duplicate within `best_hits` wins; first within `extra_hits` wins).
    let mut merged: Vec<(SearchHit, usize)> = Vec::with_capacity(best_len + extra_hits.len());
    for (idx, hit) in best_hits.drain(..).enumerate() {
        merged.push((hit, best_len - 1 - idx));
    }
    for (idx, hit) in extra_hits.into_iter().enumerate() {
        merged.push((hit, best_len + idx));
    }
    let merged_hits =
        crate::dedup_and_select_top_hits(merged, top_k, crate::SearchHitDedupOrder::ByRank);
    best_hits.extend(merged_hits);
    if super::prepared_query::skip_matched_records() {
        if !best_records.is_empty() {
            *best_records = Arc::clone(&compact_search::EMPTY_RECORDS);
        }
        return;
    }
    if best_records.is_empty() && extra_records.is_empty() {
        return;
    }
    let mut records = Records::new();
    for hit in best_hits.iter() {
        if let Some(record) = best_records
            .get(&hit.key)
            .or_else(|| extra_records.get(&hit.key))
        {
            records.insert(hit.key.clone(), record.clone());
        }
    }
    *best_records = Arc::new(records);
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::{Document, VersionedDocument};
    use std::collections::{BTreeMap, BTreeSet};

    fn merge_search_results_reference(
        best_hits: &mut Vec<SearchHit>,
        best_records: &mut Arc<Records>,
        extra_hits: Vec<SearchHit>,
        extra_records: &Records,
        top_k: usize,
    ) {
        if extra_hits.is_empty() {
            return;
        }
        let mut by_key: BTreeMap<String, SearchHit> = BTreeMap::new();
        for hit in std::mem::take(best_hits) {
            by_key.insert(hit.key.clone(), hit);
        }
        for hit in extra_hits {
            by_key.entry(hit.key.clone()).or_insert(hit);
        }
        let mut merged: Vec<SearchHit> = by_key.into_values().collect();
        merged.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.key.cmp(&b.key))
        });
        merged.truncate(top_k);
        *best_hits = merged;
        if super::super::prepared_query::skip_matched_records() {
            if !best_records.is_empty() {
                *best_records = Arc::clone(&compact_search::EMPTY_RECORDS);
            }
            return;
        }
        if best_records.is_empty() && extra_records.is_empty() {
            return;
        }
        let kept: BTreeSet<&str> = best_hits.iter().map(|h| h.key.as_str()).collect();
        let mut records = Records::new();
        for key in kept {
            if let Some(record) = best_records.get(key).or_else(|| extra_records.get(key)) {
                records.insert(key.to_owned(), record.clone());
            }
        }
        *best_records = Arc::new(records);
    }

    fn hit(key: &str, distance: f64, sequence: u64) -> SearchHit {
        SearchHit {
            key: key.to_owned(),
            distance,
            sequence,
        }
    }

    fn record(key: &str, sequence: u64, marker: f32) -> VersionedDocument {
        VersionedDocument {
            sequence,
            document: Document {
                key: key.to_owned(),
                vector: vec![marker, sequence as f32],
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    #[test]
    fn merge_search_results_matches_reference_for_ties_dedup_and_provenance() {
        let cases = [
            (
                "tie_breaking_and_shard_provenance",
                vec![
                    hit("k-b", 1.0, 10),
                    hit("k-dup-best", 2.0, 11),
                    hit("k-dup-best", 1.5, 12),
                    hit("k-shared", 3.0, 13),
                    hit("k-neg-zero", -0.0, 14),
                ],
                vec![
                    hit("k-a", 1.0, 20),
                    hit("k-shared", 0.1, 21), // worse provenance, smaller dist: must NOT overwrite
                    hit("k-dup-extra", 1.0, 22),
                    hit("k-dup-extra", 0.5, 23), // second in extra: first extra must win
                    hit("k-pos-zero", 0.0, 24),
                ],
                5,
            ),
            (
                "empty_best_hits",
                vec![],
                vec![
                    hit("z", 0.5, 1),
                    hit("a", 0.5, 2),
                    hit("m", 0.25, 3),
                    hit("a", 0.1, 4),
                ],
                3,
            ),
            (
                "empty_extra_hits_noop",
                vec![hit("only", 4.2, 7), hit("second", 1.1, 8)],
                vec![],
                1,
            ),
            (
                "top_k_zero_truncates_all",
                vec![hit("a", 0.1, 1)],
                vec![hit("b", 0.2, 2)],
                0,
            ),
            (
                "top_k_larger_than_merged",
                vec![hit("c", 2.0, 1), hit("a", 1.0, 2)],
                vec![hit("b", 1.0, 3), hit("a", 0.5, 4)],
                16,
            ),
        ];

        let mut base_records = Records::new();
        for (k, seq, marker) in [
            ("k-b", 10, 1.0),
            ("k-dup-best", 12, 2.0),
            ("k-shared", 13, 3.0),
            ("k-neg-zero", 14, 4.0),
            ("only", 7, 5.0),
            ("a", 2, 6.0),
        ] {
            base_records.insert(k.to_owned(), record(k, seq, marker));
        }
        let mut extra_records = Records::new();
        for (k, seq, marker) in [
            ("k-a", 20, 10.0),
            ("k-shared", 21, 11.0),
            ("k-dup-extra", 22, 12.0),
            ("k-pos-zero", 24, 13.0),
            ("z", 1, 14.0),
            ("m", 3, 15.0),
            ("b", 3, 16.0),
            ("a", 4, 17.0),
        ] {
            extra_records.insert(k.to_owned(), record(k, seq, marker));
        }

        for (name, best_init, extra, top_k) in cases {
            let mut actual_hits = best_init.clone();
            let mut actual_records = Arc::new(base_records.clone());
            merge_search_results(
                &mut actual_hits,
                &mut actual_records,
                extra.clone(),
                &extra_records,
                top_k,
            );

            let mut expected_hits = best_init;
            let mut expected_records = Arc::new(base_records.clone());
            merge_search_results_reference(
                &mut expected_hits,
                &mut expected_records,
                extra,
                &extra_records,
                top_k,
            );

            assert_eq!(actual_hits, expected_hits, "case {name}: hits mismatch");
            assert_eq!(
                actual_records.as_ref(),
                expected_records.as_ref(),
                "case {name}: records mismatch"
            );
        }

        // Verify specific provenance and tie-breaking outcomes on case 0.
        let mut hits = vec![hit("k-b", 1.0, 10), hit("k-shared", 3.0, 13)];
        let mut recs = Arc::new(base_records);
        merge_search_results(
            &mut hits,
            &mut recs,
            vec![hit("k-a", 1.0, 20), hit("k-shared", 0.1, 21)],
            &extra_records,
            10,
        );
        assert_eq!(
            hits,
            vec![
                hit("k-a", 1.0, 20),
                hit("k-b", 1.0, 10),
                hit("k-shared", 3.0, 13),
            ]
        );
        assert_eq!(recs.get("k-shared").unwrap().sequence, 13);
        assert_eq!(recs.get("k-shared").unwrap().document.vector[0], 3.0);
        // Verify partial selection when merged unique keys exceed top_k.
        let mut many_best: Vec<SearchHit> = (0..12)
            .map(|i| hit(&format!("b-{i:02}"), (12 - i) as f64, i as u64 + 1))
            .collect();
        let many_extra: Vec<SearchHit> = (6..18)
            .map(|i| hit(&format!("b-{i:02}"), 0.01, i as u64 + 100))
            .collect();
        let mut expected_many_best = many_best.clone();
        let mut many_recs = Arc::new(Records::new());
        let mut expected_many_recs = Arc::new(Records::new());
        let empty_recs = Records::new();
        merge_search_results(
            &mut many_best,
            &mut many_recs,
            many_extra.clone(),
            &empty_recs,
            5,
        );
        merge_search_results_reference(
            &mut expected_many_best,
            &mut expected_many_recs,
            many_extra,
            &empty_recs,
            5,
        );
        assert_eq!(many_best, expected_many_best);
    }

    #[tokio::test]
    async fn merge_search_results_respects_skip_matched_records() {
        let mut best_records_map = Records::new();
        best_records_map.insert("a".to_owned(), record("a", 1, 1.0));
        let mut extra_records = Records::new();
        extra_records.insert("b".to_owned(), record("b", 2, 2.0));

        let best_init = vec![hit("a", 1.0, 1)];
        let extra = vec![hit("b", 0.5, 2), hit("a", 0.1, 9)];

        let (actual_hits, actual_records) =
            super::super::prepared_query::with_skip_matched_records(true, async {
                let mut hits = best_init.clone();
                let mut recs = Arc::new(best_records_map.clone());
                merge_search_results(&mut hits, &mut recs, extra.clone(), &extra_records, 5);
                (hits, recs)
            })
            .await;

        let (expected_hits, expected_records) =
            super::super::prepared_query::with_skip_matched_records(true, async {
                let mut hits = best_init;
                let mut recs = Arc::new(best_records_map);
                merge_search_results_reference(&mut hits, &mut recs, extra, &extra_records, 5);
                (hits, recs)
            })
            .await;

        assert_eq!(actual_hits, expected_hits);
        assert!(actual_records.is_empty());
        assert_eq!(actual_records.as_ref(), expected_records.as_ref());
    }
}
