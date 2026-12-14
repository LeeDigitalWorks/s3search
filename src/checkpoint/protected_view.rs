//! Trusted checkpoint implements the query crate's protected read ports.
//!
//! A view grants reads from one validated manifest; it grants no pin, retention,
//! deletion, publication, or encryption-key authority. Only this module's factory
//! constructs an owned view, after the existing complete manifest validation.

use super::{
    Checkpoint, PageSelection, RecordSelection, candidate_bundles, corrupt, is_candidate_bundle,
    load_checkpoint_keys, load_checkpoint_page, load_checkpoint_records,
    load_checkpoint_with_optional_text, read_centroid_page, read_centroid_page_with_budget,
    read_manifest, read_record_pages, read_record_pages_with_workspace, read_rerank_page,
    read_rerank_page_selected_with_workspace, read_rerank_page_with_workspace,
};
use crate::{
    model::{IndexId, IndexSchema, ManifestRef, ObjectRef, VersionedDocument},
    storage::query::QueryStore,
};
use bytes::Bytes;
use s3v_filter::Filter;
use s3v_query::{
    QueryError,
    snapshot::{
        CandidateFrame, CanonicalPageIdentity, CentroidPageData, CompactPageRecords,
        ProtectedCandidateBatch, ProtectedCheckpointFactory, ProtectedCheckpointView, Records,
        Result as QueryResult, SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
        SnapshotReadRef, TextArchiveData, TextFileData,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

/// Root composition hook for the protected snapshot executor.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootCheckpointFactory;

struct RootCheckpointView(
    Checkpoint,
    std::sync::OnceLock<Option<s3v_index::FlatCentersF32>>,
);

impl RootCheckpointView {
    fn new(checkpoint: Checkpoint) -> Self {
        Self(checkpoint, std::sync::OnceLock::new())
    }

    fn needs_coordinates(&self) -> bool {
        if self.0.centroid_directory.is_some() && self.0.centroids.is_none() {
            return true;
        }
        if self.0.hierarchical_ivf.is_some() {
            return self.0.l0_centers_cache.is_none();
        }
        self.0.scaled_flat.is_some()
            && self
                .0
                .centroids
                .as_deref()
                .and_then(|clusters| clusters.first())
                .is_some_and(|cluster| cluster.center.is_empty())
    }
}

async fn read_record_only_manifest(
    store: &QueryStore<'_>,
    id: &IndexId,
    schema: &IndexSchema,
    manifest: &ManifestRef,
) -> QueryResult<Checkpoint> {
    crate::query::validate_id(id).map_err(QueryError::backend)?;
    crate::query::validate_schema(schema).map_err(QueryError::backend)?;
    let prefix = super::manifest_prefix(id, &manifest.object).map_err(QueryError::backend)?;
    let payload = crate::storage::BlobStore::get(store, &manifest.object)
        .await
        .map_err(QueryError::backend)?;
    let mut checkpoint: Checkpoint = super::decode(&payload).map_err(QueryError::backend)?;
    if checkpoint.format_version == super::TREE_MANIFEST_VERSION {
        super::tree_manifest::validate_root_shape(
            &checkpoint,
            id,
            schema,
            manifest.indexed_through,
            &prefix,
        )
        .map_err(QueryError::backend)?;
        if checkpoint.scaled_flat.is_some() {
            super::tree_manifest::hydrate_checkpoint(store, &mut checkpoint)
                .await
                .map_err(QueryError::backend)?;
        } else {
            super::tree_manifest::hydrate_checkpoint_records_only(store, &mut checkpoint)
                .await
                .map_err(QueryError::backend)?;
        }
    } else if checkpoint.record_directory.is_some()
        || checkpoint.centroid_directory.is_some()
        || checkpoint.lexical_packs.is_some()
        || checkpoint.hierarchical_ivf.is_some()
    {
        return Err(QueryError::backend(corrupt(
            "legacy manifest cannot carry tree directory fields",
        )));
    }
    super::validate_checkpoint(&checkpoint, id, schema, manifest.indexed_through, &prefix)
        .map_err(QueryError::backend)?;
    Ok(checkpoint)
}

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for RootCheckpointFactory {
    async fn original(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> QueryResult<(Records, Option<TextArchiveData>)> {
        let store = QueryStore::new(store);
        let (records, archive) = load_checkpoint_with_optional_text(
            &store,
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .map_err(QueryError::backend)?;
        let archive = archive.map(|archive| TextArchiveData {
            format_version: archive.format_version,
            files: archive
                .files
                .into_iter()
                .map(|file| TextFileData {
                    name: file.name,
                    bytes: file.bytes,
                })
                .collect(),
        });
        Ok((records, archive))
    }

    async fn records(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> QueryResult<(Records, u64)> {
        let store = QueryStore::new(store);
        load_checkpoint_records(
            &store,
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .map_err(QueryError::backend)
    }

    async fn keys(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        keys: &BTreeSet<&str>,
    ) -> QueryResult<Records> {
        let store = QueryStore::new(store);
        load_checkpoint_keys(
            &store,
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
            keys,
        )
        .await
        .map_err(QueryError::backend)
    }

    async fn page(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        after: &str,
        limit: usize,
        changed: &BTreeSet<&str>,
    ) -> QueryResult<Records> {
        let store = QueryStore::new(store);
        load_checkpoint_page(
            &store,
            id,
            schema,
            manifest,
            PageSelection {
                after,
                limit,
                changed,
            },
        )
        .await
        .map_err(QueryError::backend)
    }

    async fn open_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> QueryResult<Arc<dyn ProtectedCheckpointView>> {
        let store = QueryStore::new(store);
        let mut checkpoint = read_manifest(
            &store,
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .map_err(QueryError::backend)?;
        checkpoint
            .load_scaled_centers(&store)
            .await
            .map_err(QueryError::backend)?;
        Ok(Arc::new(RootCheckpointView::new(checkpoint)))
    }

    async fn open_canonical_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> QueryResult<Arc<dyn ProtectedCheckpointView>> {
        let checkpoint = read_manifest(
            &QueryStore::new(store),
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .map_err(QueryError::backend)?;
        Ok(Arc::new(RootCheckpointView::new(checkpoint)))
    }

    async fn open_record_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> QueryResult<Arc<dyn ProtectedCheckpointView>> {
        let checkpoint =
            read_record_only_manifest(&QueryStore::new(store), id, schema, manifest).await?;
        Ok(Arc::new(RootCheckpointView::new(checkpoint)))
    }
}

macro_rules! impl_protected_view {
    ($owner:ty) => {
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for $owner {
            fn packed(&self) -> bool {
                self.0.packed()
            }

            fn page_count(&self) -> usize {
                self.0.records_pages.len()
            }

            fn page_may_match(&self, ordinal: usize, filter: &Filter) -> bool {
                self.0.record_page_ranges.as_ref().expect("packed ranges")[ordinal]
                    .may_match(filter)
            }

            fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
                let range = &self.0.record_page_ranges.as_ref().expect("packed ranges")[ordinal];
                let watermark =
                    self.0.page_watermarks.as_ref().expect("packed watermarks")[ordinal];
                CanonicalPageIdentity {
                    object: &self.0.records_pages[ordinal],
                    watermark,
                    first: range.first(),
                    last: range.last(),
                    bytes: range.plaintext_bytes(),
                    summary: range.filter_summary(),
                }
            }

            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                if self.needs_coordinates() {
                    return None;
                }
                self.0.centroids.as_deref()
            }

            fn posting_metadata(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                self.0.centroids.as_deref()
            }

            async fn with_centroid_coordinates(
                &self,
                store: SnapshotReadRef<'_>,
            ) -> QueryResult<Option<Arc<dyn ProtectedCheckpointView>>> {
                if !self.needs_coordinates() {
                    return Ok(None);
                }
                let store = QueryStore::new(store);
                let mut checkpoint = self.0.clone();
                if checkpoint.centroid_directory.is_some() && checkpoint.centroids.is_none() {
                    super::tree_manifest::hydrate_checkpoint(&store, &mut checkpoint)
                        .await
                        .map_err(QueryError::backend)?;
                    if let Some(prefix) = checkpoint
                        .centroid_directory
                        .as_deref()
                        .and_then(|refs| refs.first())
                        .and_then(|reference| reference.key.strip_suffix("/centroid-dir/0"))
                    {
                        super::validate_checkpoint(
                            &checkpoint,
                            &checkpoint.index,
                            &checkpoint.schema,
                            checkpoint.indexed_through,
                            prefix,
                        )
                        .map_err(QueryError::backend)?;
                    }
                }
                checkpoint
                    .load_scaled_centers(&store)
                    .await
                    .map_err(QueryError::backend)?;
                Ok(Some(Arc::new(RootCheckpointView::new(checkpoint))))
            }

            fn external_centroid_bytes(&self) -> usize {
                if self.0.hierarchical_ivf.is_some() {
                    return self
                        .0
                        .l0_centers_cache
                        .iter()
                        .flatten()
                        .map(|center| center.capacity() * size_of::<f64>())
                        .sum();
                }
                if self.0.scaled_flat.is_none() {
                    return 0;
                }
                self.0
                    .centroids
                    .iter()
                    .flatten()
                    .map(|cluster| cluster.center.capacity() * size_of::<f64>())
                    .sum()
            }

            fn scaled_flat(&self) -> bool {
                self.0.scaled_flat.is_some()
            }

            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                self.0.l0_centers_cache.as_deref()
            }

            fn hierarchical_l0_centers_f32(&self) -> Option<&s3v_index::FlatCentersF32> {
                let rows = self.0.l0_centers_cache.as_deref()?;
                self.1
                    .get_or_init(|| s3v_index::FlatCentersF32::from_f64_rows(rows))
                    .as_ref()
            }

            fn hierarchical_l0_count(&self) -> usize {
                self.0
                    .hierarchical_ivf
                    .as_ref()
                    .map_or(0, |directory| directory.l0_count)
            }

            async fn load_hierarchical_l1_partition(
                &self,
                store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> QueryResult<Arc<s3v_query::snapshot::HierarchicalL1Partition>> {
                let directory = self.0.hierarchical_ivf.as_ref().ok_or_else(|| {
                    QueryError::backend(corrupt("checkpoint lacks hierarchical L1 partitions"))
                })?;
                let store = QueryStore::new(store);
                super::hierarchical_ivf::load_l1_partition(&store, &self.0.schema, directory, l0)
                    .await
                    .map(Arc::new)
                    .map_err(QueryError::backend)
            }

            fn has_delta_overlay(&self) -> bool {
                self.0
                    .delta_segments
                    .as_deref()
                    .is_some_and(|deltas| !deltas.is_empty())
            }

            async fn load_delta_overlay(
                &self,
                store: SnapshotReadRef<'_>,
            ) -> QueryResult<(BTreeSet<String>, Records)> {
                let Some(deltas) = self.0.delta_segments.as_deref() else {
                    return Ok((BTreeSet::new(), std::collections::BTreeMap::new()));
                };
                let store = QueryStore::new(store);
                super::delta_segments::load_delta_overlay(
                    &store,
                    &self.0.index,
                    &self.0.schema,
                    deltas,
                )
                .await
                .map_err(QueryError::backend)
            }

            async fn load_delta_overlay_for_keys(
                &self,
                store: SnapshotReadRef<'_>,
                keys: &BTreeSet<&str>,
            ) -> QueryResult<(BTreeSet<String>, Records)> {
                let Some(deltas) = self.0.delta_segments.as_deref() else {
                    return Ok((BTreeSet::new(), std::collections::BTreeMap::new()));
                };
                let store = QueryStore::new(store);
                super::delta_segments::load_delta_overlay_for_keys(
                    &store,
                    &self.0.index,
                    &self.0.schema,
                    deltas,
                    keys,
                )
                .await
                .map_err(QueryError::backend)
            }

            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                self.0.compact_encoding()
            }

            async fn read_page(
                &self,
                store: SnapshotReadRef<'_>,
                ordinal: usize,
            ) -> QueryResult<Records> {
                let store = QueryStore::new(store);
                let checkpoint = &self.0;
                let (records, _) = read_record_pages(
                    &store,
                    &checkpoint.index,
                    &checkpoint.schema,
                    checkpoint.indexed_through,
                    checkpoint,
                    RecordSelection::Ordinal(ordinal),
                )
                .await
                .map_err(QueryError::backend)?;
                Ok(records)
            }

            async fn read_page_keys(
                &self,
                store: SnapshotReadRef<'_>,
                ordinal: usize,
                keys: &BTreeSet<&str>,
            ) -> QueryResult<Records> {
                let checkpoint = &self.0;
                let Some(reference) = checkpoint.records_pages.get(ordinal) else {
                    return Err(QueryError::backend(corrupt(
                        "record page ordinal out of bounds",
                    )));
                };
                if !super::is_packed_page(reference) {
                    let mut records = self.read_page(store, ordinal).await?;
                    records.retain(|key, _| keys.contains(key.as_str()));
                    return Ok(records);
                }
                let query_store = QueryStore::new(store);
                let range = checkpoint
                    .record_page_ranges
                    .as_ref()
                    .map(|ranges| &ranges[ordinal]);
                let payload = crate::storage::BlobStore::get(&query_store, reference)
                    .await
                    .map_err(QueryError::backend)?;
                if range.is_some_and(|range| range.plaintext_bytes() != payload.len() as u64) {
                    return Err(QueryError::backend(corrupt(
                        "record page length disagrees with manifest",
                    )));
                }
                if payload.len() as u64 > checkpoint.record_limits().1 {
                    return Err(QueryError::backend(corrupt("canonical byte limit")));
                }
                let watermark = checkpoint
                    .page_watermarks
                    .as_ref()
                    .map_or(checkpoint.indexed_through, |watermarks| watermarks[ordinal]);
                let selected = super::packed_vectors::decode_packed_selected_keys(
                    &payload,
                    &checkpoint.index,
                    &checkpoint.schema,
                    watermark,
                    keys,
                )
                .map_err(QueryError::backend)?;
                let mut records = BTreeMap::new();
                let mut last_key: Option<String> = None;
                let mut sequences = BTreeSet::new();
                for record in selected {
                    super::validate_record(&checkpoint.schema, watermark, &record)
                        .map_err(|_| QueryError::backend(corrupt("invalid canonical record")))?;
                    if range.is_some_and(|range| {
                        record.document.key.as_str() < range.first()
                            || record.document.key.as_str() > range.last()
                    }) {
                        return Err(QueryError::backend(corrupt(
                            "record page range disagrees with contents",
                        )));
                    }
                    if last_key
                        .as_ref()
                        .is_some_and(|key| key >= &record.document.key)
                        || !sequences.insert(record.sequence)
                    {
                        return Err(QueryError::backend(corrupt(
                            "canonical keys or sequences are not unique/ordered",
                        )));
                    }
                    last_key = Some(record.document.key.clone());
                    records.insert(record.document.key.clone(), record);
                }
                Ok(records)
            }

            async fn read_centroid_page(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
            ) -> QueryResult<CentroidPageData> {
                require_centroid_reference(&self.0, reference, false)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.0;
                let page = read_centroid_page(
                    &store,
                    &checkpoint.index,
                    &checkpoint.schema,
                    checkpoint.centroid_page_watermark(reference),
                    reference,
                )
                .await
                .map_err(QueryError::backend)?;
                Ok(CentroidPageData::from_records(
                    page.records,
                    page.encoded_bytes,
                ))
            }

            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                budget: &SharedDecodedCentroidPageBudget,
            ) -> QueryResult<CentroidPageData> {
                require_centroid_reference(&self.0, reference, false)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.0;
                let page = read_centroid_page_with_budget(
                    &store,
                    &checkpoint.index,
                    &checkpoint.schema,
                    checkpoint.centroid_page_watermark(reference),
                    reference,
                    budget,
                    #[cfg(test)]
                    false,
                )
                .await
                .map_err(QueryError::backend)?;
                Ok(CentroidPageData::from_reserved_records(
                    page.records,
                    page.encoded_bytes,
                    page._reservation
                        .expect("budget-backed centroid reads own a reservation"),
                ))
            }

            async fn read_rerank_page(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
            ) -> QueryResult<Vec<VersionedDocument>> {
                require_centroid_reference(&self.0, reference, true)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.0;
                read_rerank_page(
                    &store,
                    &checkpoint.index,
                    &checkpoint.schema,
                    checkpoint.centroid_page_watermark(reference),
                    reference,
                )
                .await
                .map_err(QueryError::backend)
            }

            async fn read_page_with_workspace(
                &self,
                store: SnapshotReadRef<'_>,
                ordinal: usize,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> QueryResult<CompactPageRecords> {
                let store = QueryStore::new(store);
                let checkpoint = &self.0;
                let (records, _, reservation) = read_record_pages_with_workspace(
                    &store,
                    &checkpoint.index,
                    &checkpoint.schema,
                    checkpoint.indexed_through,
                    checkpoint,
                    RecordSelection::Ordinal(ordinal),
                    Some(workspace),
                    #[cfg(test)]
                    false,
                )
                .await
                .map_err(QueryError::backend)?;
                let reservation =
                    reservation.expect("compact ordinal reads own one canonical page reservation");
                Ok(CompactPageRecords::new(records, reservation))
            }

            async fn read_rerank_page_with_workspace(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> QueryResult<CompactPageRecords> {
                require_centroid_reference(&self.0, reference, true)?;
                let store = QueryStore::new(store);
                read_rerank_page_with_workspace(
                    &store,
                    &self.0.index,
                    &self.0.schema,
                    self.0.centroid_page_watermark(reference),
                    reference,
                    workspace,
                )
                .await
                .map_err(QueryError::backend)
            }

            async fn read_selected_rerank_page_with_workspace(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                request: s3v_query::snapshot::SelectedRerankRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> QueryResult<CompactPageRecords> {
                require_centroid_reference(&self.0, reference, true)?;
                let store = QueryStore::new(store);
                let prefer_columnar = self.rerank_page_prefers_selective(reference);
                read_rerank_page_selected_with_workspace(
                    &store,
                    &self.0.index,
                    &self.0.schema,
                    self.0.centroid_page_watermark(reference),
                    reference,
                    prefer_columnar,
                    request,
                    workspace,
                )
                .await
                .map_err(QueryError::backend)
            }

            fn rerank_page_prefers_selective(&self, reference: &ObjectRef) -> bool {
                self.0
                    .hierarchical_ivf
                    .as_ref()
                    .is_some_and(|dir| dir.columnar_rerank.is_some() && dir.local_rerank)
                    && (reference.key.contains("/l1-rerank/")
                        || reference.key.contains("/l1-postings/"))
            }

            async fn read_candidate_batch(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                encoding: s3v_index::Encoding,
            ) -> QueryResult<Arc<dyn ProtectedCandidateBatch>> {
                let checkpoint = &self.0;
                require_centroid_reference(checkpoint, reference, false)?;
                if checkpoint.compact_encoding() != Some(encoding) {
                    return Err(QueryError::backend(corrupt("candidate encoding mismatch")));
                }
                let bundled = is_candidate_bundle(reference);
                let store_adapter = QueryStore::new(store);
                let payload = crate::storage::BlobStore::get(&store_adapter, reference)
                    .await
                    .map_err(QueryError::backend)?;
                let (payload, colocated_rerank) =
                    if !bundled && payload.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
                        let (postings_range, rerank_range) =
                            s3v_format::decode_colocated_cluster_block(&payload)
                                .map_err(crate::Error::from)
                                .map_err(QueryError::backend)?;
                        (
                            payload.slice(postings_range),
                            Some(payload.slice(rerank_range)),
                        )
                    } else {
                        (payload, None)
                    };
                Ok(Arc::new(RootCandidateBatch {
                    payload,
                    encoding,
                    dimension: checkpoint.schema.dimension,
                    bundled,
                    colocated_rerank,
                    decoded: std::sync::OnceLock::new(),
                }))
            }
        }
    };
}

impl_protected_view!(RootCheckpointView);

fn parse_canonical_ordinal(segment: &str, limit: usize) -> Option<usize> {
    let value = segment.parse::<usize>().ok()?;
    (value < limit && segment == value.to_string()).then_some(value)
}

fn require_centroid_reference(
    checkpoint: &Checkpoint,
    reference: &ObjectRef,
    rerank: bool,
) -> QueryResult<()> {
    if let Some(dir) = &checkpoint.hierarchical_ivf {
        if rerank
            && (!dir.local_rerank
                || !matches!(
                    dir.recipe,
                    super::hierarchical_ivf::RECIPE_COMPACT_INT8
                        | super::hierarchical_ivf::RECIPE_COMPACT_RABITQ
                        | super::hierarchical_ivf::RECIPE_COMPACT_EXRABITQ2
                        | super::hierarchical_ivf::RECIPE_COMPACT_EXRABITQ4
                ))
        {
            return Err(QueryError::backend(corrupt("unreferenced centroid object")));
        }
        let valid = super::hierarchical_ivf::parse_l1_page_key(&reference.key).is_some_and(
            |(key_prefix, family, l0, l1, page)| {
                let family_ok = if rerank {
                    family == "l1-rerank"
                        || (dir.columnar_rerank.is_some() && family == "l1-postings")
                } else {
                    family == "l1-postings"
                };
                if !family_ok {
                    return false;
                }
                let Some(l0_idx) = parse_canonical_ordinal(l0, dir.l0_count) else {
                    return false;
                };
                let Some(part_ref) = dir.l1_partitions.get(l0_idx) else {
                    return false;
                };
                let Ok(part_prefix) = super::hierarchical_ivf::partition_prefix(part_ref) else {
                    return false;
                };
                key_prefix == part_prefix
                    && reference.key.starts_with(part_prefix)
                    && parse_canonical_ordinal(l1, s3v_format::layout::MAX_HIERARCHICAL_L1_PER_L0)
                        .is_some()
                    && parse_canonical_ordinal(
                        page,
                        s3v_format::layout::MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
                    )
                    .is_some()
                    && super::checked_reference(reference, &reference.key).is_ok()
            },
        );
        return valid
            .then_some(())
            .ok_or_else(|| QueryError::backend(corrupt("unreferenced centroid object")));
    }
    checkpoint
        .centroids
        .iter()
        .flatten()
        .find(|cluster| {
            let pages = if rerank {
                &cluster.rerank_pages
            } else {
                &cluster.pages
            };
            pages.contains(reference)
        })
        .map(|_| ())
        .ok_or_else(|| QueryError::backend(corrupt("unreferenced centroid object")))
}

fn candidate_frames(payload: &[u8]) -> QueryResult<Vec<(usize, Range<usize>)>> {
    candidate_bundles::decode(payload)
        .map(|frames| {
            frames
                .into_iter()
                .map(|(member, frame)| {
                    // Bundle decoding borrowed this exact payload and checked all bounds.
                    let start = frame.as_ptr() as usize - payload.as_ptr() as usize;
                    (member, start..start + frame.len())
                })
                .collect()
        })
        .map_err(QueryError::backend)
}

type DecodedBatchFrames<'a> = std::result::Result<
    &'a [(usize, s3v_index::compact_candidates::OwnedPage)],
    Vec<(usize, Range<usize>)>,
>;

struct RootCandidateBatch {
    payload: Bytes,
    encoding: s3v_index::Encoding,
    dimension: usize,
    bundled: bool,
    colocated_rerank: Option<Bytes>,
    decoded: std::sync::OnceLock<Vec<(usize, s3v_index::compact_candidates::OwnedPage)>>,
}

impl RootCandidateBatch {
    fn decoded_frames(&self, single_member: usize) -> QueryResult<DecodedBatchFrames<'_>> {
        // This synchronous entry point runs under the query's existing CPU permit.
        // Cache decoded & validated OwnedPages after the first load while keeping malformed
        // compact frames deferred to scoring, preserving the bundle-only framing error boundary.
        if let Some(cached) = self.decoded.get() {
            return Ok(Ok(cached.as_slice()));
        }
        let frames = if self.bundled {
            candidate_frames(&self.payload)?
        } else {
            vec![(single_member, 0..self.payload.len())]
        };
        if self.dimension > 0 {
            let mut decoded_pages = Vec::with_capacity(frames.len());
            let mut all_ok = true;
            for &(member, ref range) in &frames {
                if let Ok(page) = s3v_index::compact_candidates::decode_owned(
                    &self.payload[range.clone()],
                    self.encoding,
                    self.dimension,
                ) {
                    decoded_pages.push((member, page));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let _ = self.decoded.set(decoded_pages);
                if let Some(cached) = self.decoded.get() {
                    return Ok(Ok(cached.as_slice()));
                }
            }
        }
        Ok(Err(frames))
    }
}

impl ProtectedCandidateBatch for RootCandidateBatch {
    fn supports_prepared_rabitq(&self) -> bool {
        matches!(
            self.encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) && self.dimension > 0
    }

    fn colocated_rerank_slice(&self) -> Option<Bytes> {
        self.colocated_rerank.clone()
    }

    fn resident_bytes_estimate(&self) -> usize {
        let base = std::mem::size_of::<Self>()
            .saturating_add(self.payload.len())
            .saturating_add(self.colocated_rerank.as_ref().map_or(0, Bytes::len));
        let decoded_bytes = if let Some(cached) = self.decoded.get() {
            cached.iter().fold(
                cached.capacity().saturating_mul(std::mem::size_of::<(
                    usize,
                    s3v_index::compact_candidates::OwnedPage,
                )>()),
                |acc, (_, page)| acc.saturating_add(page.resident_bytes()),
            )
        } else if self.dimension == 0 {
            0
        } else if self.bundled {
            match candidate_frames(&self.payload) {
                Ok(frames) => frames.iter().fold(
                    frames.len().saturating_mul(std::mem::size_of::<(
                        usize,
                        s3v_index::compact_candidates::OwnedPage,
                    )>()),
                    |acc, (_, range)| {
                        acc.saturating_add(s3v_index::compact_candidates::estimate_decoded_bytes(
                            &self.payload[range.clone()],
                            self.encoding,
                            self.dimension,
                        ))
                    },
                ),
                Err(_) => self.payload.len().saturating_mul(4),
            }
        } else {
            std::mem::size_of::<(usize, s3v_index::compact_candidates::OwnedPage)>().saturating_add(
                s3v_index::compact_candidates::estimate_decoded_bytes(
                    &self.payload,
                    self.encoding,
                    self.dimension,
                ),
            )
        };
        base.saturating_add(decoded_bytes)
    }

    fn frame_for_member(&self, member: usize) -> QueryResult<Option<CandidateFrame<'_>>> {
        match self.decoded_frames(member)? {
            Ok(cached) => Ok(if self.bundled {
                cached
                    .iter()
                    .find(|(frame_member, _)| *frame_member == member)
                    .map(|(_, page)| CandidateFrame::from_decoded(page))
            } else {
                cached
                    .first()
                    .map(|(_, page)| CandidateFrame::from_decoded(page))
            }),
            Err(frames) => Ok(frames
                .into_iter()
                .find(|(frame_member, _)| *frame_member == member)
                .map(|(_, range)| {
                    CandidateFrame::from_plaintext(&self.payload[range], self.encoding)
                })),
        }
    }

    fn frames(&self, single_member: usize) -> QueryResult<Vec<(usize, CandidateFrame<'_>)>> {
        match self.decoded_frames(single_member)? {
            Ok(cached) => Ok(if self.bundled {
                cached
                    .iter()
                    .map(|(member, page)| (*member, CandidateFrame::from_decoded(page)))
                    .collect()
            } else {
                cached
                    .first()
                    .map(|(_, page)| vec![(single_member, CandidateFrame::from_decoded(page))])
                    .unwrap_or_default()
            }),
            Err(frames) => Ok(frames
                .into_iter()
                .map(|(member, range)| {
                    (
                        member,
                        CandidateFrame::from_plaintext(&self.payload[range], self.encoding),
                    )
                })
                .collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Error,
        checkpoint::{save_checkpoint, save_vector_checkpoint},
        model::{Document, Metric, Snapshot},
        storage::{BlobStore, ObjectStoreBlob, query::RootQueryStore},
        text::TextArchive,
    };
    use std::collections::BTreeMap;

    fn record(key: &str, sequence: u64) -> VersionedDocument {
        VersionedDocument {
            sequence,
            document: Document {
                key: key.into(),
                vector: vec![sequence as f32],
                metadata: BTreeMap::from([("n".into(), serde_json::json!(7))]),
                text: None,
            },
        }
    }

    fn test_manifest(object: ObjectRef) -> ManifestRef {
        ManifestRef {
            format_version: crate::model::FORMAT_VERSION,
            generation: 1,
            indexed_through: 2,
            object,
        }
    }

    fn assert_backend_corrupt(error: QueryError, expected: &str) {
        let QueryError::Backend(source) = error else {
            panic!("expected a backend source error");
        };
        match source.downcast_ref::<Error>() {
            Some(Error::Corrupt(message)) if message == expected => {}
            other => panic!("unexpected checkpoint error source: {other:?}"),
        }
    }

    fn assert_backend_capacity(error: QueryError) {
        let QueryError::Backend(source) = error else {
            panic!("expected a backend source error");
        };
        match source.downcast_ref::<Error>() {
            Some(Error::Capacity(message)) if message == "compact ANN workspace" => {}
            other => panic!("unexpected checkpoint error source: {other:?}"),
        }
    }

    fn assert_workspace_capacity(error: QueryError) {
        match error {
            QueryError::Capacity(message) if message == "compact ANN workspace" => {}
            other => panic!("unexpected workspace error: {other:?}"),
        }
    }

    #[tokio::test]
    async fn protected_factory_preserves_validated_reads_and_manifest_scope() {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let store = RootQueryStore::new(&blobs);
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "protected".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = BTreeMap::from([
            ("first".into(), record("first", 1)),
            ("last".into(), record("last", 2)),
        ]);
        let object = save_vector_checkpoint(
            &blobs,
            &id,
            &Snapshot {
                wal_floor: 0,
                schema: schema.clone(),
                cursor: 2,
                wal: vec![],
                manifest: None,
                slot_cut: None,
            },
            &BTreeSet::new(),
            records.clone(),
            &crate::checkpoint::BuildPageBudget::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let manifest = test_manifest(object);
        let factory = RootCheckpointFactory;
        let view = factory
            .open_view(&store, &id, &schema, &manifest)
            .await
            .unwrap();
        assert!(view.packed());
        assert_eq!(view.page_count(), 1);
        assert!(view.clusters().is_none());
        assert!(view.compact_encoding().is_none());
        let identity = view.page_identity(0);
        assert_eq!(identity.watermark, 2);
        assert_eq!(identity.first, "first");
        assert_eq!(identity.last, "last");
        assert!(identity.summary.is_some());
        assert!(identity.bytes > 0);
        assert!(view.page_may_match(
            0,
            &Filter::Eq {
                field: "n".into(),
                value: serde_json::json!(7),
            }
        ));
        assert_eq!(view.read_page(&store, 0).await.unwrap(), records);
        let (all, encoded_bytes) = factory
            .records(&store, &id, &schema, &manifest)
            .await
            .unwrap();
        assert_eq!(all, records);
        assert!(encoded_bytes > 0);
        assert_eq!(
            factory
                .original(&store, &id, &schema, &manifest)
                .await
                .unwrap()
                .1,
            None
        );
        assert_eq!(
            factory
                .keys(&store, &id, &schema, &manifest, &BTreeSet::from(["last"]))
                .await
                .unwrap(),
            BTreeMap::from([("last".into(), records["last"].clone())])
        );
        assert_eq!(
            factory
                .page(
                    &store,
                    &id,
                    &schema,
                    &manifest,
                    "",
                    10,
                    &BTreeSet::from(["first"])
                )
                .await
                .unwrap(),
            BTreeMap::from([("last".into(), records["last"].clone())])
        );

        let legacy = IndexId {
            index: "legacy".into(),
            ..id.clone()
        };
        let archive = TextArchive {
            format_version: crate::model::FORMAT_VERSION,
            files: vec![],
        };
        let legacy_manifest = test_manifest(
            save_checkpoint(&blobs, &legacy, &schema, 2, &records, &archive)
                .await
                .unwrap(),
        );
        let legacy_view = factory
            .open_view(&store, &legacy, &schema, &legacy_manifest)
            .await
            .unwrap();
        assert!(!legacy_view.packed());
        let (_, archive) = factory
            .original(&store, &legacy, &schema, &legacy_manifest)
            .await
            .unwrap();
        let archive = archive.expect("canonical checkpoint text archive");
        assert_eq!(archive.format_version, crate::model::FORMAT_VERSION);
        assert!(archive.files.is_empty());

        let wrong = IndexId {
            index: "other".into(),
            ..id
        };
        let Err(error) = factory.open_view(&store, &wrong, &schema, &manifest).await else {
            panic!("cross-index manifest must not produce a trusted view");
        };
        assert_backend_corrupt(error, "checkpoint manifest scope mismatch");
    }

    #[tokio::test]
    async fn compact_canonical_page_workspace_orders_validation_and_recovers() {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let store = RootQueryStore::new(&blobs);
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "page-workspace".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = BTreeMap::from([
            ("first".into(), record("first", 1)),
            ("last".into(), record("last", 2)),
        ]);
        let object = save_vector_checkpoint(
            &blobs,
            &id,
            &Snapshot {
                wal_floor: 0,
                schema: schema.clone(),
                cursor: 2,
                wal: vec![],
                manifest: None,
                slot_cut: None,
            },
            &BTreeSet::new(),
            records.clone(),
            &crate::checkpoint::BuildPageBudget::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let checkpoint = read_manifest(&blobs, &id, &schema, 2, &object)
            .await
            .unwrap();
        assert_eq!(checkpoint.records_pages.len(), 1);
        let source_key = checkpoint.records_pages[0].key.clone();
        let source = blobs.get(&checkpoint.records_pages[0]).await.unwrap();
        let stats =
            s3v_format::checkpoint::inspect_packed_records(&source, &id, &schema, 2).unwrap();
        let workspace = crate::query::snapshot::compact_workspace_budget(
            4096,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();

        // Fill the tiny real workspace through its production admission API.
        // Two records and the canonical last-key allowance make every charge nonzero.
        let mut held = Vec::new();
        for _ in 0..16 {
            match workspace.retain_page_records(
                stats,
                schema.dimension,
                s3v_query::snapshot::CompactPageKind::Canonical,
            ) {
                Ok(reservation) => held.push(reservation),
                Err(error) => {
                    assert_workspace_capacity(error);
                    break;
                }
            }
        }
        assert!(!held.is_empty());
        let view = RootCheckpointView::new(checkpoint);
        let error = match view.read_page_with_workspace(&store, 0, &workspace).await {
            Ok(_) => panic!("a fully occupied page budget must reject"),
            Err(error) => error,
        };
        assert_backend_capacity(error);
        assert!(workspace.reserved_bytes() > 0);

        // Releasing all exterior holds recovers this same owner. Selected records
        // move out before the source page and its private reservation are dropped.
        held.clear();
        assert_eq!(workspace.reserved_bytes(), 0);
        let mut page = view
            .read_page_with_workspace(&store, 0, &workspace)
            .await
            .unwrap();
        assert!(workspace.reserved_bytes() > 0);
        let selected = [
            ("first".into(), page.select_record("first", 1).unwrap()),
            ("last".into(), page.select_record("last", 2).unwrap()),
        ]
        .into_iter()
        .collect::<Records>();
        assert_eq!(selected, records);
        assert_eq!(page.record_count(), 0);
        drop(page);
        assert_eq!(workspace.reserved_bytes(), 0);

        // Use authenticated immutable replacements in a private fixture to reach
        // existing corruption branches. These preserve every non-page manifest
        // field; no manifest-validation bypass is added to the production path.
        let wrong_scope =
            s3v_format::checkpoint::encode_packed_pages(&id, &schema, 3, records.values())
                .unwrap()
                .remove(0)
                .0;
        // Scope and lengths originally differ by only the one-digit cursor.
        assert_eq!(wrong_scope.len(), source.len());
        let mut invalid_json = source.to_vec();
        let scope_bytes = u32::from_le_bytes(source[5..9].try_into().unwrap()) as usize;
        let header_start = 9 + scope_bytes + 4;
        assert_eq!(invalid_json[header_start], b'{');
        invalid_json[header_start] = b'!';
        let mut invalid_sequence = source.to_vec();
        let sequence = b"\"sequence\":2";
        let sequence_start = invalid_sequence
            .windows(sequence.len())
            .position(|window| window == sequence)
            .unwrap()
            + sequence.len()
            - 1;
        invalid_sequence[sequence_start] = b'3';
        for (name, payload, framing_error, decoding_error) in [
            (
                "scope",
                wrong_scope,
                Some("checkpoint packed vector page scope"),
                None,
            ),
            (
                "json",
                Bytes::from(invalid_json),
                None,
                Some("checkpoint invalid JSON encoding"),
            ),
            (
                "sequence",
                Bytes::from(invalid_sequence),
                None,
                Some("checkpoint invalid canonical record"),
            ),
        ] {
            let replacement = blobs
                .put(&format!("{source_key}-{name}"), payload)
                .await
                .unwrap();
            let mut checkpoint = read_manifest(&blobs, &id, &schema, 2, &object)
                .await
                .unwrap();
            assert_eq!(checkpoint.records_pages.len(), 1);
            checkpoint.records_pages[0] = replacement;
            let mut view = RootCheckpointView::new(checkpoint);
            let tiny = crate::query::snapshot::compact_workspace_budget(
                1,
                Arc::new(crate::metrics::Metrics::default()),
            )
            .unwrap();
            let error = match view.read_page_with_workspace(&store, 0, &tiny).await {
                Ok(_) => panic!("a one-byte page budget must reject valid framing"),
                Err(error) => error,
            };
            if let Some(expected) = framing_error {
                assert_backend_corrupt(error, expected);
            } else {
                assert_backend_capacity(error);
            }
            assert_eq!(tiny.reserved_bytes(), 0);
            if let Some(expected) = decoding_error {
                let workspace = crate::query::snapshot::compact_workspace_budget(
                    4096,
                    Arc::new(crate::metrics::Metrics::default()),
                )
                .unwrap();
                let error = match view.read_page_with_workspace(&store, 0, &workspace).await {
                    Ok(_) => panic!("document corruption must not return materialized records"),
                    Err(error) => error,
                };
                assert_backend_corrupt(error, expected);
                assert_eq!(workspace.reserved_bytes(), 0);
                if name != "sequence" {
                    continue;
                }

                // A late validation failure has already inserted the first record.
                // Both representations must keep the guard through body teardown.
                let result = read_record_pages_with_workspace(
                    &blobs,
                    &id,
                    &schema,
                    2,
                    &view.0,
                    RecordSelection::Ordinal(0),
                    Some(&workspace),
                    true,
                )
                .await;
                assert!(
                    matches!(result, Err(Error::Corrupt(message)) if message == expected),
                    "packed cleanup must preserve the existing corruption"
                );
                assert_eq!(workspace.reserved_bytes(), 0);

                assert!(source_key.contains("/packed-records/"));
                let legacy_key = source_key.replace("/packed-records/", "/records/") + "-json";
                let legacy =
                    s3v_format::checkpoint::encode_canonical_pages(&id, &schema, 2, &records, &[])
                        .unwrap()
                        .remove(0)
                        .0
                        .to_vec();
                let sequence = b"\"sequence\":2";
                let sequence_start = legacy
                    .windows(sequence.len())
                    .position(|window| window == sequence)
                    .unwrap()
                    + sequence.len()
                    - 1;
                let mut invalid_legacy = legacy.clone();
                invalid_legacy[sequence_start] = b'3';
                assert_eq!(legacy.len(), invalid_legacy.len());
                view.0.records_pages[0] =
                    blobs.put(&legacy_key, invalid_legacy.into()).await.unwrap();
                view.0.record_page_ranges.as_mut().unwrap()[0]
                    .set_plaintext_bytes(legacy.len() as u64);
                let result = read_record_pages_with_workspace(
                    &blobs,
                    &id,
                    &schema,
                    2,
                    &view.0,
                    RecordSelection::Ordinal(0),
                    Some(&workspace),
                    true,
                )
                .await;
                assert!(
                    matches!(result, Err(Error::Corrupt(message)) if message == expected),
                    "legacy JSON cleanup must preserve the existing corruption"
                );
                assert_eq!(workspace.reserved_bytes(), 0);
            }
        }
    }

    fn decoded_centroid_test_budget(
        bytes: u64,
        shared: bool,
    ) -> (
        Arc<crate::metrics::Metrics>,
        SharedDecodedCentroidPageBudget,
    ) {
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let budget = if shared {
            let (owner, _wal) = crate::query::snapshot::shared_decoded_value_budget(
                bytes as usize,
                metrics.clone(),
            )
            .unwrap();
            let budget = crate::query::snapshot::shared_decoded_centroid_page_budget(
                owner.clone(),
                metrics.clone(),
            );
            assert!(budget.shares_decoded_value_budget(&owner));
            metrics.set_decoded_value_budget(owner);
            budget
        } else {
            crate::query::snapshot::decoded_centroid_page_budget(bytes, metrics.clone()).unwrap()
        };
        (metrics, budget)
    }

    fn assert_decoded_aggregate(
        metrics: &crate::metrics::Metrics,
        budget: &SharedDecodedCentroidPageBudget,
    ) {
        assert!(budget.has_shared_budget());
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for (kind, value) in [
            ("capacity_bytes", budget.capacity_bytes()),
            ("reserved_bytes", budget.reserved_bytes()),
        ] {
            assert!(text.contains(&format!(
                "s3search_decoded_value_bytes{{kind=\"{kind}\"}} {value}\n"
            )));
        }
        assert!(text.contains("s3search_decoded_centroid_page_bytes{kind=\"capacity_bytes\"} 0\n"));
    }

    fn assert_decoded_backend_capacity(error: QueryError) {
        let QueryError::Backend(source) = &error else {
            panic!("decoded-page capacity must preserve its Root source: {error:?}");
        };
        assert!(
            matches!(
                source.downcast_ref::<Error>(),
                Some(Error::Capacity(message)) if message == "decoded centroid page"
            ),
            "unexpected decoded-page error source: {source:?}"
        );
    }

    fn assert_decoded_reservations(
        metrics: &crate::metrics::Metrics,
        admitted: u64,
        rejected: u64,
    ) {
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for (outcome, count) in [("admitted", admitted), ("rejected", rejected)] {
            assert!(
                text.contains(&format!(
                    "s3search_decoded_centroid_page_reservations_total{{outcome=\"{outcome}\"}} {count}\n"
                )),
                "missing {outcome} count {count}"
            );
        }
    }

    fn expect_decoded_error<T>(result: QueryResult<T>) -> QueryError {
        match result {
            Ok(_) => panic!("expected the guarded centroid read to fail"),
            Err(error) => error,
        }
    }

    async fn check_decoded_centroid_reads_preserve_admission_and_cleanup_order(shared_owner: bool) {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let store = RootQueryStore::new(&blobs);
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "decoded-centroids".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = BTreeMap::from([
            ("first".into(), record("first", 1)),
            ("last".into(), record("last", 2)),
        ]);
        let object = save_vector_checkpoint(
            &blobs,
            &id,
            &Snapshot {
                wal_floor: 0,
                schema: schema.clone(),
                cursor: 2,
                wal: vec![],
                manifest: None,
                slot_cut: None,
            },
            &BTreeSet::new(),
            records.clone(),
            &crate::checkpoint::BuildPageBudget::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let base = read_manifest(&blobs, &id, &schema, 2, &object)
            .await
            .unwrap();
        let source_key = base.records_pages[0]
            .key
            .replace("/packed-records/", "/packed-centroids/");
        assert!(source_key.contains("/packed-centroids/"));
        let source = s3v_format::checkpoint::encode_packed_pages(&id, &schema, 2, records.values())
            .unwrap()
            .remove(0)
            .0;
        let reference = blobs.put(&source_key, source.clone()).await.unwrap();
        assert_eq!(
            s3v_format::checkpoint::inspect_packed_records(&source, &id, &schema, 2)
                .unwrap()
                .record_count,
            2
        );
        let cluster = |pages| s3v_index::centroid_blocks::Cluster {
            center: vec![1.0],
            encoding: None,
            rerank_pages: Vec::new(),
            pages,
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };
        let mut view = RootCheckpointView::new(base);
        view.0.centroids = Some(vec![cluster(vec![reference.clone()])]);

        let (metrics, budget) = decoded_centroid_test_budget(8192, shared_owner);
        let page = view
            .read_centroid_page_with_budget(&store, &reference, &budget)
            .await
            .unwrap();
        assert_eq!(page.records, records.values().cloned().collect::<Vec<_>>());
        assert!(budget.reserved_bytes() > 0);
        if shared_owner {
            assert_decoded_aggregate(&metrics, &budget);
        }
        let shared = Arc::new(page);
        let shared_again = shared.clone();
        drop(shared);
        assert!(budget.reserved_bytes() > 0);
        drop(shared_again);
        assert_eq!(budget.reserved_bytes(), 0);
        if shared_owner {
            assert_decoded_aggregate(&metrics, &budget);
        }

        let mut unreferenced = reference.clone();
        unreferenced.key.push_str("-unreferenced");
        let (metrics, tiny) = decoded_centroid_test_budget(1, shared_owner);
        let error = expect_decoded_error(
            view.read_centroid_page_with_budget(&store, &unreferenced, &tiny)
                .await,
        );
        assert_backend_corrupt(error, "checkpoint unreferenced centroid object");
        assert_eq!(tiny.reserved_bytes(), 0);
        assert_decoded_reservations(&metrics, 0, 0);

        let wrong_scope =
            s3v_format::checkpoint::encode_packed_pages(&id, &schema, 3, records.values())
                .unwrap()
                .remove(0)
                .0;
        assert_eq!(wrong_scope.len(), source.len());
        let sequence = b"\"sequence\":2";
        let sequence_start = source
            .windows(sequence.len())
            .position(|window| window == sequence)
            .unwrap();
        let scope_bytes = u32::from_le_bytes(source[5..9].try_into().unwrap()) as usize;
        let header_start = 9 + scope_bytes + 4;
        assert_eq!(source[header_start], b'{');
        let mut invalid_json = source.to_vec();
        let second_header = invalid_json[..sequence_start]
            .iter()
            .rposition(|byte| *byte == b'{')
            .unwrap();
        invalid_json[second_header] = b'!';
        let mut invalid_sequence = source.to_vec();
        invalid_sequence[sequence_start + sequence.len() - 1] = b'3';

        for (name, payload, expected_scope_error, expected_document_error) in [
            (
                "scope",
                wrong_scope,
                Some("checkpoint packed vector page scope"),
                None,
            ),
            (
                "json",
                invalid_json.into(),
                None,
                Some("checkpoint invalid JSON encoding"),
            ),
            (
                "sequence",
                invalid_sequence.into(),
                None,
                Some("checkpoint invalid centroid record"),
            ),
        ] {
            let replacement = blobs
                .put(&format!("{source_key}-{name}"), payload)
                .await
                .unwrap();
            let mut checkpoint = read_manifest(&blobs, &id, &schema, 2, &object)
                .await
                .unwrap();
            checkpoint.centroids = Some(vec![cluster(vec![replacement.clone()])]);
            let view = RootCheckpointView::new(checkpoint);
            let (metrics, tiny) = decoded_centroid_test_budget(1, shared_owner);
            let error = expect_decoded_error(
                view.read_centroid_page_with_budget(&store, &replacement, &tiny)
                    .await,
            );
            if let Some(expected) = expected_scope_error {
                assert_backend_corrupt(error, expected);
                assert_decoded_reservations(&metrics, 0, 0);
                assert_eq!(tiny.reserved_bytes(), 0);
                continue;
            }
            assert_decoded_backend_capacity(error);
            assert_decoded_reservations(&metrics, 0, 1);
            assert_eq!(tiny.reserved_bytes(), 0);

            let expected_document_error = expected_document_error.unwrap();
            let (metrics, budget) = decoded_centroid_test_budget(8192, shared_owner);
            // Membership was already checked through the protected view above.
            // Use Root's own test flag only for the late-validation drop witness.
            let result = if name == "sequence" {
                read_centroid_page_with_budget(&blobs, &id, &schema, 2, &replacement, &budget, true)
                    .await
                    .map(|_| ())
                    .map_err(QueryError::backend)
            } else {
                view.read_centroid_page_with_budget(&store, &replacement, &budget)
                    .await
                    .map(|_| ())
            };
            let error = expect_decoded_error(result);
            assert_backend_corrupt(error, expected_document_error);
            assert_decoded_reservations(&metrics, 1, 0);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn decoded_centroid_reads_preserve_admission_and_cleanup_order() {
        for shared in [false, true] {
            check_decoded_centroid_reads_preserve_admission_and_cleanup_order(shared).await;
        }
    }

    #[test]
    fn candidate_frames_defer_bundle_decoding_and_use_selected_single_member() {
        let unbundled = RootCandidateBatch {
            payload: Bytes::from_static(b"framed later by the query"),
            encoding: s3v_index::Encoding::Int8,
            dimension: 0,
            bundled: false,
            colocated_rerank: None,
            decoded: std::sync::OnceLock::new(),
        };
        let frames = unbundled.frames(41).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].0, 41);
        drop(frames);

        let bundled = RootCandidateBatch {
            payload: Bytes::from_static(b"S3CB\x01\x00"),
            encoding: s3v_index::Encoding::Int8,
            dimension: 0,
            bundled: true,
            colocated_rerank: None,
            decoded: std::sync::OnceLock::new(),
        };
        let Err(error) = bundled.frames(0) else {
            panic!("malformed bundle must fail during synchronous frame decoding");
        };
        assert_backend_corrupt(error, "checkpoint invalid candidate bundle frame");
    }

    #[tokio::test]
    async fn read_page_keys_decodes_only_requested_keys_and_validates_bounds() {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let store = RootQueryStore::new(&blobs);
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "page-keys".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = BTreeMap::from([
            ("a".into(), record("a", 1)),
            ("m".into(), record("m", 2)),
            ("z".into(), record("z", 3)),
        ]);
        let object = save_vector_checkpoint(
            &blobs,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: 3,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
            },
            &BTreeSet::new(),
            records.clone(),
            &Default::default(),
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let manifest = ManifestRef {
            format_version: crate::model::FORMAT_VERSION,
            generation: 1,
            indexed_through: 3,
            object,
        };
        let view = RootCheckpointFactory
            .open_record_view(&store, &id, &schema, &manifest)
            .await
            .unwrap();
        let selected: BTreeSet<&str> = ["a", "z"].into_iter().collect();
        let page = view.read_page_keys(&store, 0, &selected).await.unwrap();
        assert_eq!(page.len(), 2);
        assert_eq!(page.get("a"), records.get("a"));
        assert_eq!(page.get("z"), records.get("z"));
        assert!(!page.contains_key("m"));

        let empty = view
            .read_page_keys(&store, 0, &BTreeSet::new())
            .await
            .unwrap();
        assert!(empty.is_empty());

        let Err(error) = view.read_page_keys(&store, 9, &selected).await else {
            panic!("out-of-bounds page ordinal must fail closed");
        };
        assert_backend_corrupt(error, "checkpoint record page ordinal out of bounds");
    }

    #[tokio::test]
    async fn open_record_view_skips_centroid_directory_chunks_while_open_canonical_view_requires_them()
     {
        use crate::{
            checkpoint::{
                BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
                save_vector_checkpoint_with_options,
            },
            metrics::Metrics,
        };

        let inner = Arc::new(object_store::memory::InMemory::new());
        let blobs = ObjectStoreBlob::new(inner.clone());
        let store = RootQueryStore::new(&blobs);
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "tree-record-view".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let mut records = BTreeMap::new();
        for i in 0..1024u64 {
            let key = format!("k-{i:04}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: i + 1,
                    document: Document {
                        key,
                        vector: vec![i as f32, 1.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }
        let page_budget =
            BuildPageBudget::new(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let training_budget =
            BuildCentroidTrainingBudget::new(8 * 1024 * 1024, Arc::new(Metrics::default()))
                .unwrap();
        let manifest_ref = save_vector_checkpoint_with_options(
            &blobs,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: 1024,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
            },
            &BTreeSet::new(),
            records.clone(),
            &page_budget,
            Some(CentroidBuild {
                cpu: Arc::new(tokio::sync::Semaphore::new(2)),
                training_budget,
                encoding: Some(CompactEncoding::Int8),
                local_rerank: false,
                bundle_profile: None,
                scaled: None,
                hierarchical_ivf: None,
            }),
            true,
        )
        .await
        .unwrap()
        .unwrap();

        let payload = blobs.get(&manifest_ref).await.unwrap();
        let raw: Checkpoint = super::super::decode(&payload).unwrap();
        let centroid_chunk = raw.centroid_directory.as_ref().unwrap()[0].clone();
        // Delete centroid directory chunk from the store: open_canonical_view must fail,
        // while open_record_view + read_page_keys must succeed cleanly!
        object_store::ObjectStoreExt::delete(
            inner.as_ref(),
            &object_store::path::Path::from(centroid_chunk.key.as_str()),
        )
        .await
        .unwrap();

        let manifest = ManifestRef {
            format_version: crate::model::FORMAT_VERSION,
            generation: 1,
            indexed_through: 1024,
            object: manifest_ref,
        };
        assert!(
            RootCheckpointFactory
                .open_canonical_view(&store, &id, &schema, &manifest)
                .await
                .is_err()
        );
        let record_view = RootCheckpointFactory
            .open_record_view(&store, &id, &schema, &manifest)
            .await
            .unwrap();
        let selected: BTreeSet<&str> = ["k-0000", "k-1023"].into_iter().collect();
        let loaded = record_view
            .read_page_keys(&store, 0, &selected)
            .await
            .unwrap();
        assert_eq!(loaded.get("k-0000"), records.get("k-0000"));
        assert_eq!(loaded.get("k-1023"), records.get("k-1023"));
    }

    #[test]
    fn candidate_batch_frame_for_member_matches_frames_for_bundled_and_unbundled() {
        let doc = |key: &str, seq: u64, vector: Vec<f32>| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let r0 = doc("a", 1, vec![1.0, 0.0]);
        let r1 = doc("b", 2, vec![0.0, 1.0]);
        let f0 = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::Int8,
            Metric::Euclidean,
            &[1.0, 0.0],
            2,
            [(0u32, &r0)],
        )
        .unwrap();
        let f1 = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::Int8,
            Metric::Euclidean,
            &[0.0, 1.0],
            2,
            [(1u32, &r1)],
        )
        .unwrap();
        let mut clusters = vec![
            s3v_index::centroid_blocks::PlannedCluster {
                center: vec![1.0, 0.0],
                pages: vec![f0.clone()],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            },
            s3v_index::centroid_blocks::PlannedCluster {
                center: vec![0.0, 1.0],
                pages: vec![f1],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            },
        ];
        let bundles = crate::checkpoint::candidate_bundles::pack(
            &mut clusters,
            crate::checkpoint::BundleProfile::Standard,
        );
        let (bundled_payload, _) = bundles.into_iter().next().unwrap().into_parts();

        let bundled = RootCandidateBatch {
            payload: bundled_payload,
            encoding: s3v_index::Encoding::Int8,
            dimension: 2,
            bundled: true,
            colocated_rerank: None,
            decoded: std::sync::OnceLock::new(),
        };
        assert!(bundled.frame_for_member(0).unwrap().is_some());
        assert!(bundled.frame_for_member(1).unwrap().is_some());
        assert!(bundled.frame_for_member(99).unwrap().is_none());
        assert_eq!(bundled.frames(0).unwrap().len(), 2);

        let unbundled = RootCandidateBatch {
            payload: f0,
            encoding: s3v_index::Encoding::Int8,
            dimension: 2,
            bundled: false,
            colocated_rerank: None,
            decoded: std::sync::OnceLock::new(),
        };
        assert!(unbundled.frame_for_member(7).unwrap().is_some());
        assert_eq!(unbundled.frames(7).unwrap().len(), 1);
    }

    #[test]
    fn root_candidate_batch_resident_estimate_bounds_decoded_and_compressible_payloads() {
        let dim = 64usize;
        let repeated_vec = vec![0.125_f32; dim];
        let docs: Vec<VersionedDocument> = (0..64u64)
            .map(|i| VersionedDocument {
                sequence: i + 1,
                document: Document {
                    key: format!("compressible-{i:04}"),
                    vector: repeated_vec.clone(),
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let center = vec![0.125_f64; dim];
        for encoding in [
            s3v_index::Encoding::Int8,
            s3v_index::Encoding::RaBitQ,
            s3v_index::Encoding::ExRaBitQ4,
        ] {
            let payload = crate::checkpoint::compact_candidates::encode_with_metric(
                encoding,
                Metric::Cosine,
                &center,
                dim,
                docs.iter()
                    .enumerate()
                    .map(|(ordinal, doc)| (ordinal as u32, doc)),
            )
            .unwrap();
            let batch = RootCandidateBatch {
                payload: payload.clone(),
                encoding,
                dimension: dim,
                bundled: false,
                colocated_rerank: Some(Bytes::from(vec![0u8; 256])),
                decoded: std::sync::OnceLock::new(),
            };
            let pre_estimate = batch.resident_bytes_estimate();
            assert_eq!(batch.frames(0).unwrap().len(), 1);
            let actual = batch.resident_bytes_estimate();
            assert!(
                pre_estimate >= actual,
                "pre-decode estimate {pre_estimate} must cover post-decode resident {actual} for {encoding:?} (payload={})",
                payload.len()
            );
        }

        // Bundled multi-frame batch estimate before and after decode.
        let p0 = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::ExRaBitQ4,
            Metric::Cosine,
            &center,
            dim,
            docs[..32]
                .iter()
                .enumerate()
                .map(|(ordinal, doc)| (ordinal as u32, doc)),
        )
        .unwrap();
        let p1 = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::ExRaBitQ4,
            Metric::Cosine,
            &center,
            dim,
            docs[32..]
                .iter()
                .enumerate()
                .map(|(ordinal, doc)| (ordinal as u32, doc)),
        )
        .unwrap();
        let mut clusters = vec![
            s3v_index::centroid_blocks::PlannedCluster {
                center: center.clone(),
                pages: vec![p0],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            },
            s3v_index::centroid_blocks::PlannedCluster {
                center,
                pages: vec![p1],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            },
        ];
        let bundles = crate::checkpoint::candidate_bundles::pack(
            &mut clusters,
            crate::checkpoint::BundleProfile::Standard,
        );
        let (bundled_payload, _) = bundles.into_iter().next().unwrap().into_parts();
        let bundled = RootCandidateBatch {
            payload: bundled_payload,
            encoding: s3v_index::Encoding::ExRaBitQ4,
            dimension: dim,
            bundled: true,
            colocated_rerank: None,
            decoded: std::sync::OnceLock::new(),
        };
        let pre_bundled = bundled.resident_bytes_estimate();
        assert_eq!(bundled.frames(0).unwrap().len(), 2);
        let actual_bundled = bundled.resident_bytes_estimate();
        assert!(
            pre_bundled >= actual_bundled,
            "bundled pre-decode estimate {pre_bundled} must cover actual {actual_bundled}"
        );
    }
}
