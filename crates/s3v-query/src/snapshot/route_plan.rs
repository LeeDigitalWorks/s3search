use super::{
    CheckpointKey, ProtectedCheckpointView, ProtectedView, SnapshotCache, SnapshotReadRef,
};
use crate::{CentroidQuery, Result};
use s3v_filter::Filter;
use s3v_index::{centroid_blocks::Cluster, coordinates, squared_distance};
use s3v_proto::{IndexId, MAX_BATCH_BYTES, Snapshot};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct QueryRouteEstimate {
    /// Upper bound on eligible rows in the estimated pages and the live WAL tail.
    /// Page summaries cannot give the actual number of rows matching a filter.
    pub eligible_rows_upper_bound: u64,
    pub pages: usize,
    pub bytes: u64,
    /// Cold reads for the estimated data pages and WAL, after opening the directory.
    pub object_gets: usize,
    pub object_bytes: u64,
}

#[derive(Serialize)]
pub struct FilteredQueryPlan<'query> {
    pub packed: Option<QueryRouteEstimate>,
    /// Initial ANN probe window. Empty-group replacement and underfill can add work.
    pub ann: Option<QueryRouteEstimate>,
    #[serde(skip)]
    view: Option<(CheckpointKey, ProtectedView)>,
    #[serde(skip)]
    chosen_without_ranking: bool,
    #[serde(skip)]
    ranking: Option<(CentroidQuery<'query>, Vec<usize>)>,
}

impl FilteredQueryPlan<'_> {
    /// Prefer packed when its cost dominates the initial ANN window or a
    /// proven lower bound on every possible initial window.
    pub fn prefer_packed(&self) -> bool {
        self.chosen_without_ranking
            || self
                .packed
                .zip(self.ann)
                .is_some_and(|(packed, ann)| cheaper_packed(packed, ann.pages, ann.bytes))
    }

    pub(super) fn view(&self, key: &CheckpointKey) -> Option<&ProtectedView> {
        self.view
            .as_ref()
            .filter(|(planned, _)| planned == key)
            .map(|(_, view)| view)
    }

    pub(super) fn centroid_view(&self, key: &CheckpointKey) -> Option<&ProtectedView> {
        if self.chosen_without_ranking {
            return None;
        }
        self.view(key)
    }

    pub(super) fn ranked_ordinals(
        &self,
        key: &CheckpointKey,
        request: CentroidQuery<'_>,
    ) -> Option<&[usize]> {
        self.view(key)?;
        let (planned, ordinals) = self.ranking.as_ref()?;
        let (Some(planned_filter), Some(filter)) = (planned.filter, request.filter) else {
            return None;
        };
        // Ordinals index the retained directory, and their order was computed
        // from these immutable query inputs. Require their original borrows.
        (std::ptr::eq(planned.vector, request.vector)
            && std::ptr::eq(planned_filter, filter)
            && planned.probes == request.probes
            && planned.top_k == request.top_k)
            .then_some(ordinals.as_slice())
    }
}

fn cheaper_packed(packed: QueryRouteEstimate, ann_pages: usize, ann_bytes: u64) -> bool {
    packed.pages <= ann_pages
        && packed.bytes <= ann_bytes
        && (packed.pages < ann_pages || packed.bytes < ann_bytes)
}

fn initial_postings_lower_bound(
    clusters: &[Cluster],
    filter: &Filter,
    probes: usize,
) -> (usize, usize, u64) {
    // The first window reads every page in min(probes, eligible groups).
    // Independently summing the cheapest groups in each dimension bounds
    // every possible ranking. Ignore coordinates and equal WAL costs.
    let mut groups: Vec<_> = clusters
        .iter()
        .filter(|cluster| cluster.may_match(filter))
        .map(|cluster| {
            (
                cluster.pages.len(),
                cluster.pages.iter().map(|page| page.bytes).sum::<u64>(),
            )
        })
        .collect();
    groups.sort_unstable_by_key(|&(pages, _)| pages);
    let pages = groups.iter().take(probes).map(|&(pages, _)| pages).sum();
    groups.sort_unstable_by_key(|&(_, bytes)| bytes);
    let bytes = groups.iter().take(probes).map(|&(_, bytes)| bytes).sum();
    (groups.len(), pages, bytes)
}

fn clusters_eligible_rows_upper_bound<'a>(
    clusters: impl IntoIterator<Item = &'a Cluster>,
    filter: &Filter,
) -> Option<u64> {
    clusters.into_iter().try_fold(0_u64, |acc, cluster| {
        Some(acc.saturating_add(cluster.eligible_rows_upper_bound(filter)?))
    })
}

pub(super) fn rank_postings<T>(
    metric: s3v_proto::Metric,
    vector: &[f32],
    clusters: &mut [T],
    center: impl Fn(&T) -> &[f64],
) {
    let vector = coordinates(metric, vector);
    clusters.sort_by_cached_key(|cluster| squared_distance(center(cluster), &vector).to_bits());
}

pub(super) fn clamp_probes(directory: &dyn ProtectedCheckpointView, probes: usize) -> usize {
    probes.min(if directory.scaled_flat() {
        s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS
    } else {
        s3v_index::MAX_CLUSTERS
    })
}

/// Inspect only the already bounded, authenticated metadata associated with
/// the caller's pinned cut. Keep the open directory for the selected reader.
pub async fn plan_filtered_query<'query>(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    request: CentroidQuery<'query>,
) -> Result<FilteredQueryPlan<'query>> {
    crate::validate_snapshot_membership(snapshot)?;
    let mut plan = FilteredQueryPlan {
        packed: None,
        ann: None,
        view: None,
        chosen_without_ranking: false,
        ranking: None,
    };
    let (Some(manifest), Some(filter)) = (&snapshot.manifest, request.filter) else {
        return Ok(plan);
    };
    let key = CheckpointKey::new(id.clone(), snapshot.schema.clone(), manifest.clone());
    let directory = match cache.centroid_directories.get(&key) {
        Some(directory) => directory.as_ref().clone(),
        None => match cache
            .packed_manifests
            .get(&key)
            .and_then(|manifest| manifest.as_ref().clone())
        {
            Some(directory) => directory,
            None => {
                cache
                    .factory
                    .open_canonical_view(blobs, id, &snapshot.schema, manifest)
                    .await?
            }
        },
    };
    let mut wal_gets = 0;
    let mut wal_bytes = 0_u64;
    for wal in snapshot
        .wal
        .iter()
        .filter(|wal| wal.token.last_sequence > manifest.indexed_through)
    {
        wal_gets += 1;
        wal_bytes = wal_bytes.saturating_add(wal.object.bytes);
    }
    let wal_rows = snapshot.cursor.saturating_sub(manifest.indexed_through);
    // A frame must contain all its float32 values, even if its header is
    // ignored. The resulting row count deliberately overestimates eligibility.
    let minimum_row_bytes = (snapshot.schema.dimension as u64)
        .saturating_mul(size_of::<f32>() as u64)
        .max(1);
    let estimate = |pages: usize, bytes: u64, row_bytes: u64| QueryRouteEstimate {
        eligible_rows_upper_bound: (row_bytes / minimum_row_bytes)
            .saturating_add(wal_rows)
            .min(snapshot.cursor),
        pages,
        bytes,
        object_gets: pages + wal_gets,
        object_bytes: bytes.saturating_add(wal_bytes),
    };
    let estimate_ann = |directory: &dyn ProtectedCheckpointView,
                        pages: usize,
                        bytes: u64,
                        hinted_rows: Option<u64>| {
        // Stored posting bytes may be compressed. Bound plaintext using the
        // decoder's per-page limit and the reader's aggregate byte limit.
        let plaintext = (pages as u64)
            .saturating_mul(MAX_BATCH_BYTES as u64)
            .min(directory.full_precision_posting_byte_limit());
        let mut route = estimate(pages, bytes, plaintext);
        if let Some(rows) = hinted_rows {
            route.eligible_rows_upper_bound = route
                .eligible_rows_upper_bound
                .min(rows.saturating_add(wal_rows))
                .min(snapshot.cursor);
        }
        route
    };
    if directory.packed() {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        let packed = if compiled.is_always_true() {
            directory.packed_totals().or_else(|| {
                (0..directory.page_count()).try_fold(
                    (0, 0_u64, 0_u64),
                    |(pages, bytes, plaintext), ordinal| {
                        let page = directory.page_identity(ordinal);
                        page.summary?;
                        Some((
                            pages + 1,
                            bytes.saturating_add(page.object.bytes),
                            plaintext.saturating_add(page.bytes),
                        ))
                    },
                )
            })
        } else if directory
            .aggregate_page_filter()
            .is_some_and(|agg| !compiled.may_match(agg))
        {
            Some((0, 0_u64, 0_u64))
        } else {
            (0..directory.page_count()).try_fold(
                (0, 0_u64, 0_u64),
                |(pages, bytes, plaintext), ordinal| {
                    let page = directory.page_identity(ordinal);
                    let may_match = if let Some(bits) = directory.page_filter_bits(ordinal) {
                        compiled.may_match(bits)
                    } else {
                        page.summary?;
                        directory.page_may_match(ordinal, filter)
                    };
                    if may_match {
                        Some((
                            pages + 1,
                            bytes.saturating_add(page.object.bytes),
                            plaintext.saturating_add(page.bytes),
                        ))
                    } else {
                        Some((pages, bytes, plaintext))
                    }
                },
            )
        };
        plan.packed = packed.map(|(pages, bytes, plaintext)| estimate(pages, bytes, plaintext));
    }
    if request.probes > 0
        && directory.scaled_flat()
        && directory.clusters().is_none()
        && let (Some(packed), Some(clusters)) = (plan.packed, directory.posting_metadata())
    {
        let probes = clamp_probes(directory.as_ref(), request.probes);
        let (groups, pages, bytes) = initial_postings_lower_bound(clusters, filter, probes);
        if cheaper_packed(packed, pages, bytes) {
            // When the window contains every eligible group, the bound is its
            // exact footprint even though no distance ranking was needed.
            let hinted_rows = (groups <= probes)
                .then(|| {
                    clusters_eligible_rows_upper_bound(
                        clusters.iter().filter(|cluster| cluster.may_match(filter)),
                        filter,
                    )
                })
                .flatten();
            plan.ann = (groups <= probes)
                .then(|| estimate_ann(directory.as_ref(), pages, bytes, hinted_rows));
            plan.chosen_without_ranking = true;
            plan.view = Some((key, directory));
            return Ok(plan);
        }
    }
    if request.probes > 0
        && let Some(packed) = plan.packed
    {
        let l0_centers = directory.hierarchical_l0_centers();
        let l0_count = l0_centers.map_or_else(|| directory.hierarchical_l0_count(), |c| c.len());
        if (l0_centers.is_some() || l0_count > 0)
            && (packed.pages == 0 || (packed.pages <= 2 && l0_count > packed.pages))
        {
            plan.chosen_without_ranking = true;
            plan.view = Some((key, directory));
            return Ok(plan);
        }
    }
    let directory = cache
        .centroid_directory_from_view(blobs, &key, Some(directory))
        .await?;
    let directory = directory.as_ref();
    if request.probes > 0
        && directory.compact_encoding().is_none()
        && let Some(clusters) = directory.clusters()
    {
        let mut ranked: Vec<_> = clusters
            .iter()
            .enumerate()
            .filter(|(_, cluster)| cluster.may_match(filter))
            .collect();
        rank_postings(
            snapshot.schema.metric,
            request.vector,
            &mut ranked,
            |(_, cluster)| &cluster.center,
        );
        let probe_limit = clamp_probes(directory.as_ref(), request.probes);
        let hinted_rows = clusters_eligible_rows_upper_bound(
            ranked.iter().take(probe_limit).map(|&(_, cluster)| cluster),
            filter,
        );
        let (pages, bytes) = ranked
            .iter()
            .take(probe_limit)
            .flat_map(|(_, cluster)| &cluster.pages)
            .fold((0, 0_u64), |(pages, bytes), page| {
                (pages + 1, bytes.saturating_add(page.bytes))
            });
        plan.ann = Some(estimate_ann(directory.as_ref(), pages, bytes, hinted_rows));
        plan.ranking = Some((
            request,
            ranked.into_iter().map(|(ordinal, _)| ordinal).collect(),
        ));
    }
    plan.view = Some((key, directory.clone()));
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::ObjectRef;

    #[test]
    fn posting_distance_ties_keep_directory_order() {
        let mut postings = [(4, [-2.0]), (2, [2.0]), (5, [0.0]), (1, [-2.0])];
        rank_postings(
            s3v_proto::Metric::Euclidean,
            &[0.0],
            &mut postings,
            |(_, center)| center,
        );
        assert_eq!(postings.map(|(ordinal, _)| ordinal), [5, 4, 2, 1]);
    }

    #[test]
    fn initial_ann_bounds_never_exceed_any_small_initial_window() {
        let shapes = [(0_usize, 0_u64), (1, 9), (3, 24)];
        let filter = Filter::Eq {
            field: "absent".into(),
            value: true.into(),
        };
        for encoded in 0..shapes.len().pow(4) {
            let mut selector = encoded;
            let footprints: Vec<_> = (0..4)
                .map(|_| {
                    let footprint = shapes[selector % shapes.len()];
                    selector /= shapes.len();
                    footprint
                })
                .collect();
            let clusters: Vec<_> = footprints
                .iter()
                .map(|&(page_count, bytes)| Cluster {
                    center: Vec::new(),
                    encoding: None,
                    rerank_pages: Vec::new(),
                    pages: (0..page_count)
                        .map(|page| ObjectRef {
                            key: format!("page-{page}"),
                            sha256: "0".repeat(64),
                            bytes: bytes / page_count.max(1) as u64,
                        })
                        .collect(),
                    filter_terms: None,
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                })
                .collect();
            for probes in 0..=clusters.len() + 1 {
                let (groups, pages, bytes) =
                    initial_postings_lower_bound(&clusters, &filter, probes);
                assert_eq!(groups, clusters.len());
                let selected = probes.min(clusters.len());
                for mask in 0_u32..1 << clusters.len() {
                    if mask.count_ones() as usize != selected {
                        continue;
                    }
                    let (actual_pages, actual_bytes) = clusters.iter().enumerate().fold(
                        (0_usize, 0_u64),
                        |(pages, bytes), (ordinal, cluster)| {
                            if mask & (1 << ordinal) == 0 {
                                (pages, bytes)
                            } else {
                                (
                                    pages + cluster.pages.len(),
                                    bytes
                                        + cluster
                                            .pages
                                            .iter()
                                            .map(|object| object.bytes)
                                            .sum::<u64>(),
                                )
                            }
                        },
                    );
                    assert!(
                        pages <= actual_pages,
                        "page bound {pages} exceeded {actual_pages}: {footprints:?}, probes={probes}, mask={mask}"
                    );
                    assert!(
                        bytes <= actual_bytes,
                        "byte bound {bytes} exceeded {actual_bytes}: {footprints:?}, probes={probes}, mask={mask}"
                    );
                }
            }
        }
    }

    #[test]
    fn cheaper_packed_plan_requires_a_known_improvement_without_a_regression() {
        let estimate = |pages, bytes| QueryRouteEstimate {
            eligible_rows_upper_bound: 10,
            pages,
            bytes,
            object_gets: pages + 1,
            object_bytes: bytes + 100,
        };
        let ann = Some(estimate(4, 1200));
        for (packed, ann, prefer_packed) in [
            (Some(estimate(2, 600)), ann, true),
            (Some(estimate(4, 600)), ann, true),
            (Some(estimate(2, 1200)), ann, true),
            (Some(estimate(4, 1200)), ann, false),
            (Some(estimate(1, 2400)), ann, false),
            (Some(estimate(8, 100)), ann, false),
            (None, ann, false),
            (Some(estimate(1, 100)), None, false),
        ] {
            assert_eq!(
                FilteredQueryPlan {
                    packed,
                    ann,
                    view: None,
                    chosen_without_ranking: false,
                    ranking: None,
                }
                .prefer_packed(),
                prefer_packed
            );
        }
    }

    #[test]
    fn filter_hints_prune_lower_bounds_and_tighten_cardinality_estimates() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::collections::BTreeMap;

        let make_cluster =
            |pages_count: usize, bytes_per_page: u64, min: i64, max: i64, rows: u64| {
                let hints = ClusterFilterHints {
                    row_count: rows,
                    fields: BTreeMap::from([(
                        "score".into(),
                        ClusterFieldHint {
                            present_count: rows,
                            numeric_count: rows,
                            min_number: Some(serde_json::Number::from(min)),
                            max_number: Some(serde_json::Number::from(max)),
                        },
                    )]),
                    fields_truncated: false,
                };
                Cluster {
                    center: vec![0.0],
                    pages: (0..pages_count)
                        .map(|page| ObjectRef {
                            key: format!("p-{page}"),
                            sha256: "0".repeat(64),
                            bytes: bytes_per_page,
                        })
                        .collect(),
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: Some(hints),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                }
            };

        let clusters = vec![
            make_cluster(2, 100, 0, 50, 20),
            make_cluster(3, 150, 51, 200, 35),
            make_cluster(1, 80, 300, 400, 12),
        ];
        let gt_filter = Filter::Gt {
            field: "score".into(),
            value: serde_json::Number::from(250),
        };
        let (groups, pages, bytes) = initial_postings_lower_bound(&clusters, &gt_filter, 2);
        assert_eq!((groups, pages, bytes), (1, 1, 80));

        let hinted = clusters_eligible_rows_upper_bound(
            clusters.iter().filter(|c| c.may_match(&gt_filter)),
            &gt_filter,
        );
        assert_eq!(hinted, Some(12));

        let legacy = [Cluster {
            filter_hints: None,
            ..clusters[0].clone()
        }];
        assert_eq!(
            clusters_eligible_rows_upper_bound(legacy.iter(), &gt_filter),
            None
        );
    }

    #[tokio::test]
    async fn hierarchical_packed_preference_skips_l1_for_small_packed_and_keeps_ann_for_large_packed()
     {
        use super::super::{
            CanonicalPageIdentity, CentroidPageData, CompactPageRecords, HierarchicalL1Partition,
            ProtectedCandidateBatch, ProtectedCheckpointFactory, ProtectedView,
            SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget, SnapshotRead,
            TextArchiveData, UnitObserver,
        };
        use bytes::Bytes;
        use s3v_index::Encoding;
        use s3v_proto::{IndexSchema, ManifestRef, Metric, VersionedDocument};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct NoopRead;

        #[async_trait::async_trait]
        impl SnapshotRead for NoopRead {
            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                Err(crate::QueryError::Dependency(format!(
                    "unexpected read for {}",
                    reference.key
                )))
            }
        }

        struct HierarchicalTestView {
            pages: Vec<ObjectRef>,
            matching_pages: usize,
            l0_centers: Option<Vec<Vec<f64>>>,
            l0_count: usize,
            hydrated_l0: Vec<Vec<f64>>,
            coordinate_loads: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for HierarchicalTestView {
            fn packed(&self) -> bool {
                true
            }

            fn page_count(&self) -> usize {
                self.pages.len()
            }

            fn page_may_match(&self, ordinal: usize, _: &Filter) -> bool {
                ordinal < self.matching_pages
            }

            fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: &self.pages[ordinal],
                    watermark: 100,
                    first: "a",
                    last: "z",
                    bytes: 4096,
                    summary: Some([1, 2, 3, 4]),
                }
            }

            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }

            async fn with_centroid_coordinates(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<ProtectedView>> {
                self.coordinate_loads.fetch_add(1, Ordering::SeqCst);
                if self.l0_centers.is_some() {
                    return Ok(None);
                }
                Ok(Some(Arc::new(Self {
                    pages: self.pages.clone(),
                    matching_pages: self.matching_pages,
                    l0_centers: Some(self.hydrated_l0.clone()),
                    l0_count: self.l0_count,
                    hydrated_l0: self.hydrated_l0.clone(),
                    coordinate_loads: Arc::clone(&self.coordinate_loads),
                })))
            }

            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                self.l0_centers.as_deref()
            }

            fn hierarchical_l0_count(&self) -> usize {
                self.l0_count
            }

            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                unreachable!("route planner must not open L1 partitions")
            }

            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::RaBitQ)
            }

            async fn read_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<super::super::Records> {
                unreachable!()
            }

            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }

            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }

            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }

            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }

            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }

            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct TestFactory {
            view: ProtectedView,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for TestFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(BTreeMap<String, VersionedDocument>, Option<TextArchiveData>)>
            {
                unreachable!()
            }

            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(BTreeMap<String, VersionedDocument>, u64)> {
                unreachable!()
            }

            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<BTreeMap<String, VersionedDocument>> {
                unreachable!()
            }

            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<BTreeMap<String, VersionedDocument>> {
                unreachable!()
            }

            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.view))
            }
        }

        let pages: Vec<ObjectRef> = (0..10)
            .map(|i| ObjectRef {
                key: format!("packed-page-{i}"),
                sha256: "a".repeat(64),
                bytes: 2048,
            })
            .collect();
        let l0_centers = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
        ];
        let id = IndexId {
            tenant: "t-route".into(),
            index: "idx-route".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("x".into()),
        };
        let query_vec = [0.0_f32, 0.0];

        let cases = [
            // (name, matching_pages, warm_l0_centers, probes, expect_prefer_packed, expect_coord_loads)
            ("warm_zero_pages", 0, true, 2, true, 0),
            ("warm_one_page_lt_l0", 1, true, 2, true, 0),
            ("warm_two_pages_lt_l0", 2, true, 2, true, 0),
            ("warm_ten_pages_prefers_ann", 10, true, 2, false, 1),
            ("cold_one_page_skips_coord_hydration", 1, false, 2, true, 0),
            (
                "cold_ten_pages_hydrates_and_prefers_ann",
                10,
                false,
                2,
                false,
                1,
            ),
            (
                "zero_probes_keeps_prefer_packed_false",
                1,
                true,
                0,
                false,
                1,
            ),
        ];

        for (name, matching_pages, warm_l0, probes, expect_prefer_packed, expect_coord_loads) in
            cases
        {
            let coordinate_loads = Arc::new(AtomicUsize::new(0));
            let view: ProtectedView = Arc::new(HierarchicalTestView {
                pages: pages.clone(),
                matching_pages,
                l0_centers: warm_l0.then(|| l0_centers.clone()),
                l0_count: l0_centers.len(),
                hydrated_l0: l0_centers.clone(),
                coordinate_loads: Arc::clone(&coordinate_loads),
            });
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(TestFactory { view }),
                Arc::new(UnitObserver),
            );
            let snapshot = Snapshot {
                wal_floor: 100,
                schema: schema.clone(),
                manifest: Some(ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 100,
                    object: ObjectRef {
                        key: format!("manifest-{name}"),
                        sha256: "b".repeat(64),
                        bytes: 64,
                    },
                }),
                wal: Vec::new(),
                cursor: 100,
                slot_cut: None,
            };
            let request = CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes,
                filter: Some(&filter),
            };
            let plan = plan_filtered_query(&NoopRead, &id, &snapshot, &cache, request)
                .await
                .unwrap();
            assert_eq!(plan.prefer_packed(), expect_prefer_packed, "case {name}");
            assert_eq!(
                plan.chosen_without_ranking, expect_prefer_packed,
                "case {name}"
            );
            assert_eq!(
                plan.packed.expect("packed estimate").pages,
                matching_pages,
                "case {name}"
            );
            assert!(plan.ann.is_none(), "case {name}");
            assert_eq!(
                coordinate_loads.load(Ordering::SeqCst),
                expect_coord_loads,
                "case {name}"
            );
        }
    }
}
