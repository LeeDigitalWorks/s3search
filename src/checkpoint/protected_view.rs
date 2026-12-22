//! Trusted checkpoint implements the query crate's protected read ports.
//!
//! A view grants reads from one validated manifest; it grants no pin, retention,
//! deletion, publication, or encryption-key authority. Only this module's factory
//! constructs an owned view, after the existing complete manifest validation.

use super::{
    Checkpoint, PageSelection, RecordPageSpec, RecordSelection, candidate_bundles, corrupt,
    is_candidate_bundle, load_checkpoint_keys, load_checkpoint_page, load_checkpoint_records,
    load_checkpoint_with_optional_text, read_centroid_page, read_centroid_page_with_budget,
    read_manifest, read_record_pages, read_record_pages_with_workspace, read_rerank_page,
    read_rerank_page_selected_with_workspace, read_rerank_page_with_workspace,
    read_single_record_page_with_workspace,
};
use crate::{
    model::{IndexId, IndexSchema, ManifestRef, ObjectRef, VersionedDocument},
    storage::query::QueryStore,
};
use bytes::Bytes;
use s3v_filter::Filter;
use s3v_format::checkpoint::{PageFilter, RecordPageRange};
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
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
    sync::Arc,
};

/// Root composition hook for the protected snapshot executor.
#[derive(Clone, Default)]
pub struct RootCheckpointFactory {
    metrics: Option<Arc<crate::metrics::Metrics>>,
}

impl std::fmt::Debug for RootCheckpointFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RootCheckpointFactory")
            .field("has_metrics", &self.metrics.is_some())
            .finish()
    }
}

impl RootCheckpointFactory {
    pub(crate) fn with_metrics(metrics: Arc<crate::metrics::Metrics>) -> Self {
        Self {
            metrics: Some(metrics),
        }
    }

    fn wrap_view(&self, checkpoint: Checkpoint) -> RootCheckpointView {
        let view = RootCheckpointView::new(checkpoint);
        match self.metrics.as_ref() {
            Some(metrics) => view.with_metrics(Arc::clone(metrics)),
            None => view,
        }
    }
}

struct CompactRecordPageEntry {
    sha256: [u8; 32],
    object_bytes: u64,
    plaintext_bytes: u64,
    watermark: u64,
    first_off: u32,
    last_off: u32,
    key_ordinal_or_off: u32,
    prefix_idx: u16,
    first_len: u16,
    last_len: u16,
    fallback_key_len: u16,
}

struct CompactRecordPages {
    prefixes: Vec<String>,
    entries: Vec<CompactRecordPageEntry>,
    key_arena: Vec<u8>,
    all_filter_bits: Option<Vec<PageFilter>>,
    sparse_filter_bits: Option<Vec<Option<PageFilter>>>,
}

fn push_key_arena(arena: &mut Vec<u8>, value: &str) -> Option<(u32, u16)> {
    let off = u32::try_from(arena.len()).ok()?;
    let len = u16::try_from(value.len()).ok()?;
    arena.extend_from_slice(value.as_bytes());
    Some((off, len))
}

fn intern_record_dir_prefix<'a>(
    prefixes: &mut Vec<String>,
    prefix_map: &mut HashMap<&'a str, u16>,
    key: &'a str,
) -> Option<(u16, u32)> {
    let (dir, ordinal_str) = key.rsplit_once('/')?;
    if !dir.ends_with("/records") && !dir.ends_with("/packed-records") {
        return None;
    }
    if ordinal_str.is_empty()
        || (ordinal_str.len() > 1 && ordinal_str.starts_with('0'))
        || !ordinal_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let ordinal = ordinal_str.parse::<u32>().ok()?;
    if let Some(&idx) = prefix_map.get(dir) {
        return Some((idx, ordinal));
    }
    let next_idx = u16::try_from(prefixes.len())
        .ok()
        .filter(|&idx| idx != u16::MAX)?;
    prefixes.push(dir.to_owned());
    prefix_map.insert(dir, next_idx);
    Some((next_idx, ordinal))
}

impl CompactRecordPages {
    fn try_from_checkpoint(checkpoint: &Checkpoint) -> Option<Self> {
        if checkpoint.records_pages.is_empty() {
            return None;
        }
        let ranges = checkpoint.record_page_ranges.as_ref()?;
        let watermarks = checkpoint.page_watermarks.as_ref()?;
        if ranges.len() != checkpoint.records_pages.len()
            || watermarks.len() != checkpoint.records_pages.len()
        {
            return None;
        }
        // Unhydrated tree manifests with centroid_directory may later re-run checkpoint validation.
        if checkpoint.centroid_directory.is_some() && checkpoint.centroids.is_none() {
            return None;
        }

        let count = checkpoint.records_pages.len();
        let mut prefixes = Vec::new();
        let mut prefix_map = HashMap::new();
        let mut entries = Vec::with_capacity(count);
        let mut key_arena = Vec::with_capacity(count.saturating_mul(32));
        let all_have_filters = ranges.iter().all(|range| range.filter_bits().is_some());
        let mut all_filter_bits = all_have_filters.then(|| Vec::with_capacity(count));
        let mut sparse_filter_bits = (!all_have_filters).then(|| Vec::with_capacity(count));

        for ((object, range), &watermark) in
            checkpoint.records_pages.iter().zip(ranges).zip(watermarks)
        {
            let sha256 = s3v_format::decode_lower_hex_sha256(&object.sha256)?;
            let (first_off, first_len) = push_key_arena(&mut key_arena, range.first())?;
            let (last_off, last_len) = push_key_arena(&mut key_arena, range.last())?;
            let (prefix_idx, key_ordinal_or_off, fallback_key_len) = if let Some((idx, ord)) =
                intern_record_dir_prefix(&mut prefixes, &mut prefix_map, &object.key)
            {
                (idx, ord, 0)
            } else {
                let (off, len) = push_key_arena(&mut key_arena, &object.key)?;
                (u16::MAX, off, len)
            };
            entries.push(CompactRecordPageEntry {
                sha256,
                object_bytes: object.bytes,
                plaintext_bytes: range.plaintext_bytes(),
                watermark,
                first_off,
                last_off,
                key_ordinal_or_off,
                prefix_idx,
                first_len,
                last_len,
                fallback_key_len,
            });
            if let Some(filters) = &mut all_filter_bits {
                filters.push(range.filter_bits().cloned()?);
            } else if let Some(filters) = &mut sparse_filter_bits {
                filters.push(range.filter_bits().cloned());
            }
        }

        prefixes.shrink_to_fit();
        entries.shrink_to_fit();
        key_arena.shrink_to_fit();
        if let Some(filters) = &mut all_filter_bits {
            filters.shrink_to_fit();
        }
        if let Some(filters) = &mut sparse_filter_bits {
            filters.shrink_to_fit();
        }

        Some(Self {
            prefixes,
            entries,
            key_arena,
            all_filter_bits,
            sparse_filter_bits,
        })
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn arena_str(&self, off: u32, len: u16) -> &str {
        let start = off as usize;
        let end = start + usize::from(len);
        std::str::from_utf8(&self.key_arena[start..end]).expect("validated UTF-8 key arena slice")
    }

    fn filter_bits(&self, ordinal: usize) -> Option<&PageFilter> {
        if let Some(filters) = &self.all_filter_bits {
            filters.get(ordinal)
        } else {
            self.sparse_filter_bits
                .as_ref()
                .and_then(|filters| filters.get(ordinal))
                .and_then(Option::as_ref)
        }
    }

    fn may_match(&self, ordinal: usize, filter: &Filter) -> bool {
        self.filter_bits(ordinal)
            .is_none_or(|bits| bits.may_match(filter))
    }

    fn key_bounds(&self, ordinal: usize) -> (&str, &str) {
        let entry = &self.entries[ordinal];
        (
            self.arena_str(entry.first_off, entry.first_len),
            self.arena_str(entry.last_off, entry.last_len),
        )
    }

    fn object_ref(&self, ordinal: usize) -> ObjectRef {
        let entry = &self.entries[ordinal];
        let key = if entry.prefix_idx != u16::MAX {
            format!(
                "{}/{}",
                self.prefixes[usize::from(entry.prefix_idx)],
                entry.key_ordinal_or_off
            )
        } else {
            self.arena_str(entry.key_ordinal_or_off, entry.fallback_key_len)
                .to_owned()
        };
        ObjectRef {
            key,
            sha256: s3v_format::encode_hex_32(&entry.sha256),
            bytes: entry.object_bytes,
        }
    }

    fn identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
        let entry = &self.entries[ordinal];
        CanonicalPageIdentity {
            object: Cow::Owned(self.object_ref(ordinal)),
            watermark: entry.watermark,
            first: self.arena_str(entry.first_off, entry.first_len),
            last: self.arena_str(entry.last_off, entry.last_len),
            bytes: entry.plaintext_bytes,
            summary: self.filter_bits(ordinal).map(PageFilter::summary_words),
        }
    }

    fn heap_bytes(&self) -> usize {
        let prefixes_bytes = self.prefixes.iter().fold(
            self.prefixes.capacity().saturating_mul(size_of::<String>()),
            |acc, prefix| acc.saturating_add(prefix.capacity()),
        );
        let entries_bytes = self
            .entries
            .capacity()
            .saturating_mul(size_of::<CompactRecordPageEntry>());
        let arena_bytes = self.key_arena.capacity();
        let filter_bytes = self
            .all_filter_bits
            .as_ref()
            .map_or(0, |bits| {
                bits.capacity().saturating_mul(size_of::<PageFilter>())
            })
            .saturating_add(self.sparse_filter_bits.as_ref().map_or(0, |bits| {
                bits.capacity()
                    .saturating_mul(size_of::<Option<PageFilter>>())
            }));
        size_of::<Self>()
            .saturating_add(prefixes_bytes)
            .saturating_add(entries_bytes)
            .saturating_add(arena_bytes)
            .saturating_add(filter_bytes)
    }
}

struct RootCheckpointView {
    checkpoint: Checkpoint,
    compact_records: Option<Arc<CompactRecordPages>>,
    l0_centers_f32: Option<s3v_index::FlatCentersF32>,
    aggregate_page_filter: Option<PageFilter>,
    packed_totals: Option<(usize, u64, u64)>,
    resident_bytes: usize,
    metrics: Option<Arc<crate::metrics::Metrics>>,
}

fn object_ref_heap_bytes(reference: &ObjectRef) -> usize {
    reference
        .key
        .capacity()
        .saturating_add(reference.sha256.capacity())
}

fn object_vec_bytes(refs: &[ObjectRef], capacity: usize) -> usize {
    refs.iter().fold(
        capacity.saturating_mul(size_of::<ObjectRef>()),
        |acc, reference| acc.saturating_add(object_ref_heap_bytes(reference)),
    )
}

fn file_ref_heap_bytes(file: &super::FileRef) -> usize {
    file.name
        .capacity()
        .saturating_add(file.sha256.capacity())
        .saturating_add(object_vec_bytes(&file.chunks, file.chunks.capacity()))
}

fn lexical_pack_heap_bytes(pack: &super::LexicalCheckpointPack) -> usize {
    let files_bytes = pack.files.iter().fold(
        pack.files
            .capacity()
            .saturating_mul(size_of::<super::FileRef>()),
        |acc, file| acc.saturating_add(file_ref_heap_bytes(file)),
    );
    files_bytes
        .saturating_add(object_ref_heap_bytes(&pack.members))
        .saturating_add(object_vec_bytes(
            &pack.members_extra_chunks,
            pack.members_extra_chunks.capacity(),
        ))
        .saturating_add(pack.members_sha256.as_ref().map_or(0, String::capacity))
}

fn record_page_ranges_bytes(ranges: &[RecordPageRange], capacity: usize) -> usize {
    ranges.iter().fold(
        capacity.saturating_mul(size_of::<RecordPageRange>()),
        |acc, range| acc.saturating_add(range.key_buffer_bytes()),
    )
}

fn cluster_heap_bytes(cluster: &s3v_index::centroid_blocks::Cluster) -> usize {
    let hints_bytes = cluster.filter_hints.as_ref().map_or(0, |hints| {
        hints.fields.iter().fold(
            hints.fields.len().saturating_mul(
                size_of::<(String, s3v_index::centroid_blocks::ClusterFieldHint)>()
                    .saturating_add(16),
            ),
            |acc, (name, _)| acc.saturating_add(name.capacity()),
        )
    });
    let descriptors_bytes = cluster.rerank_range_descriptors.iter().fold(
        cluster
            .rerank_range_descriptors
            .capacity()
            .saturating_mul(size_of::<Option<s3v_format::EnvelopeRangeDescriptor>>()),
        |acc, slot| {
            acc.saturating_add(
                slot.as_ref()
                    .map_or(0, s3v_format::EnvelopeRangeDescriptor::heap_bytes),
            )
        },
    );
    cluster
        .center
        .capacity()
        .saturating_mul(size_of::<f64>())
        .saturating_add(object_vec_bytes(&cluster.pages, cluster.pages.capacity()))
        .saturating_add(object_vec_bytes(
            &cluster.rerank_pages,
            cluster.rerank_pages.capacity(),
        ))
        .saturating_add(
            cluster
                .filter_terms
                .as_ref()
                .map_or(0, |terms| terms.capacity().saturating_mul(size_of::<u64>())),
        )
        .saturating_add(hints_bytes)
        .saturating_add(
            cluster
                .columnar_rerank_meta
                .capacity()
                .saturating_mul(size_of::<s3v_format::ColumnarRerankPageMeta>()),
        )
        .saturating_add(
            cluster
                .posting_row_offsets
                .capacity()
                .saturating_mul(size_of::<u32>()),
        )
        .saturating_add(descriptors_bytes)
}

fn checkpoint_resident_bytes(checkpoint: &Checkpoint) -> usize {
    let base = size_of::<Checkpoint>().saturating_add(1024);
    let records_pages = object_vec_bytes(
        &checkpoint.records_pages,
        checkpoint.records_pages.capacity(),
    );
    let record_page_ranges = checkpoint.record_page_ranges.as_ref().map_or(0, |ranges| {
        record_page_ranges_bytes(ranges, ranges.capacity())
    });
    let page_watermarks = checkpoint
        .page_watermarks
        .as_ref()
        .map_or(0, |wm| wm.capacity().saturating_mul(size_of::<u64>()));
    let record_directory = checkpoint.record_directory.as_ref().map_or(0, |dir| {
        dir.iter().fold(
            dir.capacity()
                .saturating_mul(size_of::<super::tree_manifest::RecordDirChunkRef>()),
            |acc, entry| {
                acc.saturating_add(object_ref_heap_bytes(&entry.object))
                    .saturating_add(entry.first_key.capacity())
                    .saturating_add(entry.last_key.capacity())
            },
        )
    });
    let centroid_directory = checkpoint
        .centroid_directory
        .as_ref()
        .map_or(0, |dir| object_vec_bytes(dir, dir.capacity()));
    let scaled_flat = checkpoint.scaled_flat.as_ref().map_or(0, |dir| {
        object_vec_bytes(&dir.centers, dir.centers.capacity())
    });
    let hierarchical_ivf = checkpoint.hierarchical_ivf.as_ref().map_or(0, |dir| {
        object_vec_bytes(&dir.l0_centers, dir.l0_centers.capacity())
            .saturating_add(object_vec_bytes(
                &dir.l1_partitions,
                dir.l1_partitions.capacity(),
            ))
            .saturating_add(
                dir.l1_partition_watermarks
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                dir.l1_partition_leaf_counts
                    .capacity()
                    .saturating_mul(size_of::<u32>()),
            )
    });
    let delta_segments = checkpoint.delta_segments.as_ref().map_or(0, |deltas| {
        deltas.iter().fold(
            deltas
                .capacity()
                .saturating_mul(size_of::<super::delta_segments::DeltaSegmentRef>()),
            |acc, seg| {
                acc.saturating_add(object_vec_bytes(
                    &seg.records_pages,
                    seg.records_pages.capacity(),
                ))
                .saturating_add(record_page_ranges_bytes(
                    &seg.record_page_ranges,
                    seg.record_page_ranges.capacity(),
                ))
                .saturating_add(seg.tombstones.as_ref().map_or(0, object_ref_heap_bytes))
            },
        )
    });
    let text_files = checkpoint.text_files.iter().fold(
        checkpoint
            .text_files
            .capacity()
            .saturating_mul(size_of::<super::FileRef>()),
        |acc, file| acc.saturating_add(file_ref_heap_bytes(file)),
    );
    let lexical_pack = checkpoint
        .lexical_pack
        .as_ref()
        .map_or(0, lexical_pack_heap_bytes);
    let lexical_packs = checkpoint.lexical_packs.as_ref().map_or(0, |packs| {
        packs.iter().fold(
            packs
                .capacity()
                .saturating_mul(size_of::<super::tree_manifest::LexicalShardPack>()),
            |acc, entry| acc.saturating_add(lexical_pack_heap_bytes(&entry.pack)),
        )
    });
    let centroids = checkpoint.centroids.as_ref().map_or(0, |clusters| {
        clusters.iter().fold(
            clusters
                .capacity()
                .saturating_mul(size_of::<s3v_index::centroid_blocks::Cluster>()),
            |acc, cluster| acc.saturating_add(cluster_heap_bytes(cluster)),
        )
    });
    let l0_centers_cache = checkpoint.l0_centers_cache.as_ref().map_or(0, |cache| {
        cache.iter().fold(
            cache.capacity().saturating_mul(size_of::<Vec<f64>>()),
            |acc, center| acc.saturating_add(center.capacity().saturating_mul(size_of::<f64>())),
        )
    });

    base.saturating_add(records_pages)
        .saturating_add(record_page_ranges)
        .saturating_add(page_watermarks)
        .saturating_add(record_directory)
        .saturating_add(centroid_directory)
        .saturating_add(scaled_flat)
        .saturating_add(hierarchical_ivf)
        .saturating_add(delta_segments)
        .saturating_add(text_files)
        .saturating_add(lexical_pack)
        .saturating_add(lexical_packs)
        .saturating_add(centroids)
        .saturating_add(l0_centers_cache)
}

fn compute_packed_summaries(
    checkpoint: &Checkpoint,
) -> (Option<PageFilter>, Option<(usize, u64, u64)>) {
    if !checkpoint.packed() {
        return (None, None);
    }
    let Some(ranges) = checkpoint.record_page_ranges.as_ref() else {
        return (None, None);
    };
    if ranges.len() != checkpoint.records_pages.len() {
        return (None, None);
    }
    let mut aggregate = PageFilter::default();
    let mut total_object_bytes = 0u64;
    let mut total_plaintext_bytes = 0u64;
    for (object, range) in checkpoint.records_pages.iter().zip(ranges) {
        let Some(bits) = range.filter_bits() else {
            return (None, None);
        };
        aggregate.union_assign(bits);
        total_object_bytes = total_object_bytes.saturating_add(object.bytes);
        total_plaintext_bytes = total_plaintext_bytes.saturating_add(range.plaintext_bytes());
    }
    (
        Some(aggregate),
        Some((
            checkpoint.records_pages.len(),
            total_object_bytes,
            total_plaintext_bytes,
        )),
    )
}

impl RootCheckpointView {
    fn new(checkpoint: Checkpoint) -> Self {
        Self::from_parts(checkpoint, None, None, None)
    }

    fn with_metrics(mut self, metrics: Arc<crate::metrics::Metrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    fn from_parts(
        mut checkpoint: Checkpoint,
        existing_compact: Option<Arc<CompactRecordPages>>,
        existing_agg: Option<PageFilter>,
        existing_totals: Option<(usize, u64, u64)>,
    ) -> Self {
        let (aggregate_page_filter, packed_totals, compact_records) =
            if let Some(compact) = existing_compact {
                (existing_agg, existing_totals, Some(compact))
            } else {
                let (agg, totals) = compute_packed_summaries(&checkpoint);
                let compact = CompactRecordPages::try_from_checkpoint(&checkpoint).map(Arc::new);
                if compact.is_some() {
                    checkpoint.records_pages = Vec::new();
                    checkpoint.record_page_ranges = None;
                    checkpoint.page_watermarks = None;
                }
                (agg, totals, compact)
            };
        let l0_centers_f32 = checkpoint
            .l0_centers_cache
            .as_deref()
            .and_then(s3v_index::FlatCentersF32::from_f64_rows);
        if l0_centers_f32.is_some() {
            checkpoint.l0_centers_cache = None;
        }
        let resident_bytes = checkpoint_resident_bytes(&checkpoint)
            .saturating_add(
                compact_records
                    .as_ref()
                    .map_or(0, |compact| compact.heap_bytes()),
            )
            .saturating_add(
                l0_centers_f32
                    .as_ref()
                    .map_or(0, s3v_index::FlatCentersF32::heap_bytes),
            );
        Self {
            checkpoint,
            compact_records,
            l0_centers_f32,
            aggregate_page_filter,
            packed_totals,
            resident_bytes,
            metrics: None,
        }
    }

    fn needs_coordinates(&self) -> bool {
        if self.checkpoint.centroid_directory.is_some() && self.checkpoint.centroids.is_none() {
            return true;
        }
        if self.checkpoint.hierarchical_ivf.is_some() {
            return self.l0_centers_f32.is_none() && self.checkpoint.l0_centers_cache.is_none();
        }
        self.checkpoint.scaled_flat.is_some()
            && self
                .checkpoint
                .centroids
                .as_deref()
                .and_then(|clusters| clusters.first())
                .is_some_and(|cluster| cluster.center.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn load_winner_metadata_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        meta: &s3v_format::ColumnarRerankPageMeta,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        base_offset: u64,
        colocated_bytes: Option<&Bytes>,
        rows: &[super::centroid_blocks::WinnerMetadataRow<'_>],
        workspace: &SharedCompactWorkspaceBudget,
    ) -> QueryResult<Vec<s3v_format::ColumnarRowMetadata>> {
        require_centroid_reference(&self.checkpoint, reference, true)?;
        meta.validate(
            self.checkpoint.schema.dimension,
            super::centroid_blocks::max_rerank_block_bytes(reference) as u64,
        )
        .map_err(crate::Error::from)
        .map_err(QueryError::backend)?;
        let store = QueryStore::new(store);
        super::centroid_blocks::read_columnar_winner_metadata_with_workspace(
            &store,
            &self.checkpoint.index,
            &self.checkpoint.schema,
            self.checkpoint.centroid_page_watermark(reference),
            reference,
            meta,
            descriptor,
            base_offset,
            colocated_bytes,
            rows,
            workspace,
        )
        .await
        .map_err(QueryError::backend)
    }
}

fn sum_object_bytes(refs: &[ObjectRef]) -> usize {
    refs.iter().fold(0usize, |acc, reference| {
        acc.saturating_add(usize::try_from(reference.bytes).unwrap_or(usize::MAX))
    })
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
        Ok(Arc::new(self.wrap_view(checkpoint)))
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
        Ok(Arc::new(self.wrap_view(checkpoint)))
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
        Ok(Arc::new(self.wrap_view(checkpoint)))
    }
}

macro_rules! impl_protected_view {
    ($owner:ty) => {
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for $owner {
            fn packed(&self) -> bool {
                self.checkpoint.packed()
            }

            fn page_count(&self) -> usize {
                self.compact_records
                    .as_ref()
                    .map_or(self.checkpoint.records_pages.len(), |compact| compact.len())
            }

            fn page_may_match(&self, ordinal: usize, filter: &Filter) -> bool {
                if let Some(compact) = &self.compact_records {
                    return compact.may_match(ordinal, filter);
                }
                self.checkpoint
                    .record_page_ranges
                    .as_ref()
                    .expect("packed ranges")[ordinal]
                    .may_match(filter)
            }

            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                self.aggregate_page_filter.as_ref()
            }

            fn packed_totals(&self) -> Option<(usize, u64, u64)> {
                self.packed_totals
            }

            fn page_filter_bits(&self, ordinal: usize) -> Option<&PageFilter> {
                if let Some(compact) = &self.compact_records {
                    return compact.filter_bits(ordinal);
                }
                self.checkpoint
                    .record_page_ranges
                    .as_ref()
                    .and_then(|ranges| ranges.get(ordinal))
                    .and_then(|range| range.filter_bits())
            }

            fn resident_bytes_estimate(&self) -> usize {
                self.resident_bytes
            }

            fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
                if let Some(compact) = &self.compact_records {
                    return compact.identity(ordinal);
                }
                let range = &self
                    .checkpoint
                    .record_page_ranges
                    .as_ref()
                    .expect("packed ranges")[ordinal];
                let watermark = self
                    .checkpoint
                    .page_watermarks
                    .as_ref()
                    .expect("packed watermarks")[ordinal];
                CanonicalPageIdentity {
                    object: Cow::Borrowed(&self.checkpoint.records_pages[ordinal]),
                    watermark,
                    first: range.first(),
                    last: range.last(),
                    bytes: range.plaintext_bytes(),
                    summary: range.filter_summary(),
                }
            }

            fn page_key_bounds(&self, ordinal: usize) -> (&str, &str) {
                if let Some(compact) = &self.compact_records {
                    return compact.key_bounds(ordinal);
                }
                let range = &self
                    .checkpoint
                    .record_page_ranges
                    .as_ref()
                    .expect("packed ranges")[ordinal];
                (range.first(), range.last())
            }

            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                if self.needs_coordinates() {
                    return None;
                }
                self.checkpoint.centroids.as_deref()
            }

            fn posting_metadata(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                self.checkpoint.centroids.as_deref()
            }

            async fn with_centroid_coordinates(
                &self,
                store: SnapshotReadRef<'_>,
            ) -> QueryResult<Option<Arc<dyn ProtectedCheckpointView>>> {
                if !self.needs_coordinates() {
                    return Ok(None);
                }
                let store = QueryStore::new(store);
                let mut checkpoint = self.checkpoint.clone();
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
                let preserve_compact = self.compact_records.clone();
                let mut view = RootCheckpointView::from_parts(
                    checkpoint,
                    preserve_compact,
                    self.aggregate_page_filter.clone(),
                    self.packed_totals,
                );
                view.metrics = self.metrics.clone();
                Ok(Some(Arc::new(view)))
            }

            fn external_centroid_bytes(&self) -> usize {
                if self.checkpoint.hierarchical_ivf.is_some() {
                    let f32_bytes = self
                        .l0_centers_f32
                        .as_ref()
                        .map_or(0, s3v_index::FlatCentersF32::heap_bytes);
                    let f64_bytes: usize = self
                        .checkpoint
                        .l0_centers_cache
                        .iter()
                        .flatten()
                        .map(|center| center.capacity() * size_of::<f64>())
                        .sum();
                    return f32_bytes.saturating_add(f64_bytes);
                }
                if self.checkpoint.scaled_flat.is_none() {
                    return 0;
                }
                self.checkpoint
                    .centroids
                    .iter()
                    .flatten()
                    .map(|cluster| cluster.center.capacity() * size_of::<f64>())
                    .sum()
            }

            fn scaled_flat(&self) -> bool {
                self.checkpoint.scaled_flat.is_some()
            }

            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                self.checkpoint.l0_centers_cache.as_deref()
            }

            fn hierarchical_l0_centers_f32(&self) -> Option<&s3v_index::FlatCentersF32> {
                self.l0_centers_f32.as_ref()
            }

            fn hierarchical_l0_count(&self) -> usize {
                self.checkpoint
                    .hierarchical_ivf
                    .as_ref()
                    .map_or(0, |directory| directory.l0_count)
            }

            fn hierarchical_l1_encoded_bytes(&self, l0: usize) -> Option<usize> {
                self.checkpoint
                    .hierarchical_ivf
                    .as_ref()
                    .and_then(|directory| directory.l1_partitions.get(l0))
                    .map(|reference| usize::try_from(reference.bytes).unwrap_or(usize::MAX))
            }

            fn delta_overlay_encoded_bytes(&self) -> usize {
                self.checkpoint
                    .delta_segments
                    .as_deref()
                    .map_or(0, |deltas| {
                        deltas.iter().fold(0usize, |acc, seg| {
                            let tomb = seg.tombstones.as_ref().map_or(0usize, |reference| {
                                usize::try_from(reference.bytes).unwrap_or(usize::MAX)
                            });
                            let pages = sum_object_bytes(&seg.records_pages);
                            acc.saturating_add(tomb).saturating_add(pages)
                        })
                    })
            }

            fn checkpoint_directory_objects_bytes(&self) -> usize {
                let centroid_dir = if self.checkpoint.centroids.is_none() {
                    self.checkpoint
                        .centroid_directory
                        .as_deref()
                        .map_or(0usize, sum_object_bytes)
                } else {
                    0
                };
                let scaled_centers = self
                    .checkpoint
                    .scaled_flat
                    .as_ref()
                    .filter(|_| {
                        self.checkpoint.centroids.is_none()
                            || self
                                .checkpoint
                                .centroids
                                .as_deref()
                                .and_then(|clusters| clusters.first())
                                .is_some_and(|cluster| cluster.center.is_empty())
                    })
                    .map_or(0usize, |dir| sum_object_bytes(&dir.centers));
                let l0_centers = self
                    .checkpoint
                    .hierarchical_ivf
                    .as_ref()
                    .filter(|_| {
                        self.l0_centers_f32.is_none() && self.checkpoint.l0_centers_cache.is_none()
                    })
                    .map_or(0usize, |dir| sum_object_bytes(&dir.l0_centers));
                let l0_filter_hints = self
                    .checkpoint
                    .hierarchical_ivf
                    .as_ref()
                    .and_then(|dir| dir.l0_filter_hints.as_ref())
                    .map_or(0usize, |reference| {
                        usize::try_from(reference.bytes).unwrap_or(usize::MAX)
                    });
                centroid_dir
                    .saturating_add(scaled_centers)
                    .saturating_add(l0_centers)
                    .saturating_add(l0_filter_hints)
            }

            fn has_l0_filter_hints(&self) -> bool {
                self.checkpoint
                    .hierarchical_ivf
                    .as_ref()
                    .is_some_and(|dir| dir.l0_filter_hints.is_some())
            }

            async fn load_l0_filter_hints(
                &self,
                store: SnapshotReadRef<'_>,
            ) -> QueryResult<Option<Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>>>
            {
                let Some(directory) = self.checkpoint.hierarchical_ivf.as_ref() else {
                    return Ok(None);
                };
                if directory.l0_filter_hints.is_none() {
                    return Ok(None);
                }
                let store = QueryStore::new(store);
                super::hierarchical_ivf::load_l0_filter_hints(&store, directory)
                    .await
                    .map_err(|err| match err {
                        crate::Error::Corrupt(msg) => QueryError::Corrupt(msg),
                        other => QueryError::backend(other),
                    })
            }

            async fn load_hierarchical_l1_partition(
                &self,
                store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> QueryResult<Arc<s3v_query::snapshot::HierarchicalL1Partition>> {
                let directory = self.checkpoint.hierarchical_ivf.as_ref().ok_or_else(|| {
                    QueryError::backend(corrupt("checkpoint lacks hierarchical L1 partitions"))
                })?;
                let store = QueryStore::new(store);
                super::hierarchical_ivf::load_l1_partition(
                    &store,
                    &self.checkpoint.schema,
                    directory,
                    l0,
                )
                .await
                .map(Arc::new)
                .map_err(QueryError::backend)
            }

            async fn load_posting_filters(
                &self,
                store: SnapshotReadRef<'_>,
                partition: &s3v_query::snapshot::HierarchicalL1Partition,
            ) -> QueryResult<Option<Arc<s3v_format::PostingFilterIndex>>> {
                let Some(pf_ref) = partition.posting_filters.as_ref() else {
                    return Ok(None);
                };
                let dir = self.checkpoint.hierarchical_ivf.as_ref().ok_or_else(|| {
                    QueryError::Corrupt(
                        "checkpoint lacks hierarchical IVF directory for posting filters".into(),
                    )
                })?;
                let part_ref = dir.l1_partitions.get(partition.l0).ok_or_else(|| {
                    QueryError::Corrupt(
                        "hierarchical L0 partition out of bounds for posting filters".into(),
                    )
                })?;
                let expected_prefix = super::hierarchical_ivf::partition_prefix(part_ref)
                    .map_err(|err| QueryError::Corrupt(err.to_string()))?;
                let expected_key = format!("{expected_prefix}/l1-filters/{}", partition.l0);
                super::checked_reference(&pf_ref.object, &expected_key)
                    .map_err(|err| QueryError::Corrupt(err.to_string()))?;
                if pf_ref.plaintext_bytes == 0
                    || (pf_ref.plaintext_bytes as usize) > s3v_format::MAX_POSTING_FILTER_BYTES
                    || pf_ref.row_count == 0
                {
                    return Err(QueryError::Corrupt(
                        "hierarchical L1 posting filter metadata bounds invalid".into(),
                    ));
                }
                let expected_watermark = self.checkpoint.hierarchical_l0_watermark(partition.l0);

                let mut expected_cluster_rows = Vec::with_capacity(partition.clusters.len());
                let mut cluster_bindings = Vec::with_capacity(partition.clusters.len());
                let mut total_rows = 0u32;
                for cluster in &partition.clusters {
                    let row_count = super::hierarchical_ivf::cluster_columnar_row_count(cluster)
                        .map_err(|err| QueryError::Corrupt(err.to_string()))?;
                    total_rows = total_rows.checked_add(row_count).ok_or_else(|| {
                        QueryError::Corrupt(
                            "hierarchical L1 posting filter row count overflow".into(),
                        )
                    })?;
                    expected_cluster_rows.push(row_count);
                    cluster_bindings.push(s3v_format::PostingFilterClusterBinding {
                        row_count,
                        posting_pages: &cluster.pages,
                        posting_row_offsets: &cluster.posting_row_offsets,
                    });
                }
                if total_rows != pf_ref.row_count {
                    return Err(QueryError::Corrupt(
                        "hierarchical L1 posting filter row count mismatch".into(),
                    ));
                }
                let expected_layout_sha256 = s3v_format::compute_posting_filter_layout_sha256(
                    &s3v_format::PostingFilterLayoutBinding {
                        index: &self.checkpoint.index,
                        schema: &self.checkpoint.schema,
                        l0: partition.l0,
                        watermark: expected_watermark,
                        clusters: &cluster_bindings,
                    },
                );
                if expected_layout_sha256 != pf_ref.layout_sha256 {
                    return Err(QueryError::Corrupt(
                        "hierarchical L1 posting filter layout digest mismatch".into(),
                    ));
                }

                let payload = store.get(&pf_ref.object).await?;
                if payload.len() != pf_ref.plaintext_bytes as usize {
                    return Err(QueryError::Corrupt(
                        "hierarchical L1 posting filter plaintext length mismatch".into(),
                    ));
                }
                let index = s3v_format::decode_posting_filter_index(
                    payload,
                    partition.l0,
                    expected_watermark,
                    expected_layout_sha256,
                )
                .map_err(|err| QueryError::Corrupt(err.to_string()))?;
                if index.row_count() != pf_ref.row_count
                    || index.cluster_count() != partition.clusters.len()
                {
                    return Err(QueryError::Corrupt(
                        "decoded posting filter index disagrees with directory metadata".into(),
                    ));
                }
                for (idx, (cluster, expected_rows)) in partition
                    .clusters
                    .iter()
                    .zip(expected_cluster_rows)
                    .enumerate()
                {
                    if index.cluster_row_count(idx) != Some(expected_rows)
                        || index.cluster_page_count(idx) != Some(cluster.pages.len())
                    {
                        return Err(QueryError::Corrupt(
                            "decoded posting filter cluster layout disagrees with directory".into(),
                        ));
                    }
                }
                Ok(Some(Arc::new(index)))
            }

            fn has_delta_overlay(&self) -> bool {
                self.checkpoint
                    .delta_segments
                    .as_deref()
                    .is_some_and(|deltas| !deltas.is_empty())
            }

            async fn load_delta_overlay(
                &self,
                store: SnapshotReadRef<'_>,
            ) -> QueryResult<(BTreeSet<String>, Records)> {
                let Some(deltas) = self.checkpoint.delta_segments.as_deref() else {
                    return Ok((BTreeSet::new(), std::collections::BTreeMap::new()));
                };
                let store = QueryStore::new(store);
                super::delta_segments::load_delta_overlay(
                    &store,
                    &self.checkpoint.index,
                    &self.checkpoint.schema,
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
                let Some(deltas) = self.checkpoint.delta_segments.as_deref() else {
                    return Ok((BTreeSet::new(), std::collections::BTreeMap::new()));
                };
                let store = QueryStore::new(store);
                super::delta_segments::load_delta_overlay_for_keys(
                    &store,
                    &self.checkpoint.index,
                    &self.checkpoint.schema,
                    deltas,
                    keys,
                )
                .await
                .map_err(QueryError::backend)
            }

            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                self.checkpoint.compact_encoding()
            }

            async fn read_page(
                &self,
                store: SnapshotReadRef<'_>,
                ordinal: usize,
            ) -> QueryResult<Records> {
                let store = QueryStore::new(store);
                let checkpoint = &self.checkpoint;
                if let Some(compact) = &self.compact_records {
                    if ordinal >= compact.len() {
                        return Err(QueryError::backend(corrupt(
                            "record page ordinal out of bounds",
                        )));
                    }
                    let identity = compact.identity(ordinal);
                    let (records, _, _) = read_single_record_page_with_workspace(
                        &store,
                        RecordPageSpec {
                            id: &checkpoint.index,
                            schema: &checkpoint.schema,
                            reference: identity.object.as_ref(),
                            range: Some((
                                identity.first,
                                identity.last,
                                identity.bytes,
                                compact.filter_bits(ordinal),
                            )),
                            watermark: identity.watermark,
                            max_canonical_bytes: checkpoint.record_limits().1,
                        },
                        None,
                        #[cfg(test)]
                        false,
                    )
                    .await
                    .map_err(QueryError::backend)?;
                    return Ok(records);
                }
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
                let checkpoint = &self.checkpoint;
                let (owned_reference, borrowed_reference, first_last_bytes, watermark) =
                    if let Some(compact) = &self.compact_records {
                        if ordinal >= compact.len() {
                            return Err(QueryError::backend(corrupt(
                                "record page ordinal out of bounds",
                            )));
                        }
                        let identity = compact.identity(ordinal);
                        let first_last_bytes = Some((
                            identity.first.to_owned(),
                            identity.last.to_owned(),
                            identity.bytes,
                        ));
                        let watermark = identity.watermark;
                        (
                            Some(identity.object.into_owned()),
                            None,
                            first_last_bytes,
                            watermark,
                        )
                    } else {
                        let Some(reference) = checkpoint.records_pages.get(ordinal) else {
                            return Err(QueryError::backend(corrupt(
                                "record page ordinal out of bounds",
                            )));
                        };
                        let range = checkpoint
                            .record_page_ranges
                            .as_ref()
                            .map(|ranges| &ranges[ordinal])
                            .map(|r| {
                                (
                                    r.first().to_owned(),
                                    r.last().to_owned(),
                                    r.plaintext_bytes(),
                                )
                            });
                        let watermark = checkpoint
                            .page_watermarks
                            .as_ref()
                            .map_or(checkpoint.indexed_through, |watermarks| watermarks[ordinal]);
                        (None, Some(reference), range, watermark)
                    };
                let reference = owned_reference
                    .as_ref()
                    .or(borrowed_reference)
                    .expect("record page reference");
                if !super::is_packed_page(reference) {
                    let mut records = self.read_page(store, ordinal).await?;
                    records.retain(|key, _| keys.contains(key.as_str()));
                    return Ok(records);
                }
                let query_store = QueryStore::new(store);
                let payload = crate::storage::BlobStore::get(&query_store, reference)
                    .await
                    .map_err(QueryError::backend)?;
                if first_last_bytes
                    .as_ref()
                    .is_some_and(|(_, _, bytes)| *bytes != payload.len() as u64)
                {
                    return Err(QueryError::backend(corrupt(
                        "record page length disagrees with manifest",
                    )));
                }
                if payload.len() as u64 > checkpoint.record_limits().1 {
                    return Err(QueryError::backend(corrupt("canonical byte limit")));
                }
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
                    if first_last_bytes.as_ref().is_some_and(|(first, last, _)| {
                        record.document.key.as_str() < first.as_str()
                            || record.document.key.as_str() > last.as_str()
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
                require_centroid_reference(&self.checkpoint, reference, false)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.checkpoint;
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
                require_centroid_reference(&self.checkpoint, reference, false)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.checkpoint;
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
                require_centroid_reference(&self.checkpoint, reference, true)?;
                let store = QueryStore::new(store);
                let checkpoint = &self.checkpoint;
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
                let checkpoint = &self.checkpoint;
                let (records, _, reservation) = if let Some(compact) = &self.compact_records {
                    if ordinal >= compact.len() {
                        return Err(QueryError::backend(corrupt(
                            "record page ordinal out of bounds",
                        )));
                    }
                    let identity = compact.identity(ordinal);
                    read_single_record_page_with_workspace(
                        &store,
                        RecordPageSpec {
                            id: &checkpoint.index,
                            schema: &checkpoint.schema,
                            reference: identity.object.as_ref(),
                            range: Some((
                                identity.first,
                                identity.last,
                                identity.bytes,
                                compact.filter_bits(ordinal),
                            )),
                            watermark: identity.watermark,
                            max_canonical_bytes: checkpoint.record_limits().1,
                        },
                        Some(workspace),
                        #[cfg(test)]
                        false,
                    )
                    .await
                    .map_err(QueryError::backend)?
                } else {
                    read_record_pages_with_workspace(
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
                    .map_err(QueryError::backend)?
                };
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
                require_centroid_reference(&self.checkpoint, reference, true)?;
                let store = QueryStore::new(store);
                read_rerank_page_with_workspace(
                    &store,
                    &self.checkpoint.index,
                    &self.checkpoint.schema,
                    self.checkpoint.centroid_page_watermark(reference),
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
                require_centroid_reference(&self.checkpoint, reference, true)?;
                let store = QueryStore::new(store);
                let prefer_columnar = self.rerank_page_prefers_selective(reference);
                read_rerank_page_selected_with_workspace(
                    &store,
                    &self.checkpoint.index,
                    &self.checkpoint.schema,
                    self.checkpoint.centroid_page_watermark(reference),
                    reference,
                    prefer_columnar,
                    request,
                    workspace,
                )
                .await
                .map_err(QueryError::backend)
            }

            async fn read_selected_rerank_page_mixed_with_workspace(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                request: s3v_query::snapshot::SelectedRerankRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> QueryResult<CompactPageRecords> {
                let Some(flags) = request.per_row_metadata else {
                    return self
                        .read_selected_rerank_page_with_workspace(
                            store, reference, request, workspace,
                        )
                        .await;
                };
                require_centroid_reference(&self.checkpoint, reference, true)?;
                let store = QueryStore::new(store);
                let prefer_columnar = self.rerank_page_prefers_selective(reference);
                super::centroid_blocks::read_rerank_page_selected_mixed_with_workspace(
                    &store,
                    &self.checkpoint.index,
                    &self.checkpoint.schema,
                    self.checkpoint.centroid_page_watermark(reference),
                    reference,
                    prefer_columnar,
                    request,
                    flags,
                    workspace,
                )
                .await
                .map_err(QueryError::backend)
            }

            async fn read_winner_metadata_with_workspace(
                &self,
                store: SnapshotReadRef<'_>,
                request: s3v_query::snapshot::WinnerMetadataRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> QueryResult<Vec<s3v_format::ColumnarRowMetadata>> {
                let rows: Vec<super::centroid_blocks::WinnerMetadataRow<'_>> = request
                    .rows
                    .iter()
                    .map(|row| super::centroid_blocks::WinnerMetadataRow {
                        key: row.key,
                        expected_sequence: row.expected_sequence,
                        row_in_page: row.row_in_page,
                    })
                    .collect();
                self.load_winner_metadata_with_workspace(
                    store,
                    request.reference,
                    request.meta,
                    request.range_descriptor,
                    request.base_offset,
                    request.colocated_rerank,
                    &rows,
                    workspace,
                )
                .await
            }

            fn rerank_page_prefers_selective(&self, reference: &ObjectRef) -> bool {
                self.checkpoint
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
                self.read_candidate_batch_with_cpu(store, reference, encoding, None)
                    .await
            }

            async fn read_candidate_batch_with_cpu(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                encoding: s3v_index::Encoding,
                cpu: Option<s3v_query::snapshot::CandidateDecodeBudget>,
            ) -> QueryResult<Arc<dyn ProtectedCandidateBatch>> {
                self.read_candidate_batch_with_cpu_and_read_permit(
                    store, reference, encoding, cpu, None,
                )
                .await
            }

            async fn read_candidate_batch_with_cpu_and_read_permit(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                encoding: s3v_index::Encoding,
                cpu: Option<s3v_query::snapshot::CandidateDecodeBudget>,
                read_permit: Option<tokio::sync::SemaphorePermit<'_>>,
            ) -> QueryResult<Arc<dyn ProtectedCandidateBatch>> {
                let checkpoint = &self.checkpoint;
                require_centroid_reference(checkpoint, reference, false)?;
                if checkpoint.compact_encoding() != Some(encoding) {
                    return Err(QueryError::backend(corrupt("candidate encoding mismatch")));
                }
                let bundled = is_candidate_bundle(reference);
                let store_adapter = QueryStore::new(store);
                let payload = crate::storage::BlobStore::get(&store_adapter, reference)
                    .await
                    .map_err(QueryError::backend)?;
                // Release the storage read concurrency permit before waiting on CPU decode.
                drop(read_permit);
                let full_len = payload.len();
                let (payload, colocated_rerank, colocated_backing_bytes) =
                    if !bundled && payload.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
                        let (postings_range, rerank_range) =
                            s3v_format::decode_colocated_cluster_block(&payload)
                                .map_err(crate::Error::from)
                                .map_err(QueryError::backend)?;
                        (
                            payload.slice(postings_range),
                            Some(payload.slice(rerank_range)),
                            full_len,
                        )
                    } else {
                        (payload, None, 0)
                    };
                let batch = decode_candidate_batch_with_cpu_hook(
                    payload,
                    encoding,
                    checkpoint.schema.dimension,
                    bundled,
                    colocated_rerank,
                    colocated_backing_bytes,
                    cpu,
                    self.metrics.as_deref(),
                    || {},
                )
                .await?;
                Ok(Arc::new(batch))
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

enum CandidateBatchData {
    Raw(Bytes),
    Decoded(Vec<(usize, s3v_index::compact_candidates::OwnedPage)>),
}

struct RootCandidateBatch {
    data: CandidateBatchData,
    encoding: s3v_index::Encoding,
    dimension: usize,
    bundled: bool,
    colocated_rerank: Option<Bytes>,
    // Full allocation size when `colocated_rerank` aliases a colocated block buffer, so
    // `resident_bytes_estimate` accounts for retained backing memory after `payload` drops.
    colocated_backing_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
async fn decode_candidate_batch_with_cpu_hook(
    payload: Bytes,
    encoding: s3v_index::Encoding,
    dimension: usize,
    bundled: bool,
    colocated_rerank: Option<Bytes>,
    colocated_backing_bytes: usize,
    cpu: Option<s3v_query::snapshot::CandidateDecodeBudget>,
    metrics: Option<&crate::metrics::Metrics>,
    on_decode: impl FnOnce() + Send + 'static,
) -> QueryResult<RootCandidateBatch> {
    if dimension == 0 {
        return Ok(RootCandidateBatch::from_payload(
            payload,
            encoding,
            dimension,
            bundled,
            colocated_rerank,
            colocated_backing_bytes,
        ));
    }
    let Some(budget) = cpu else {
        on_decode();
        return Ok(RootCandidateBatch::from_payload(
            payload,
            encoding,
            dimension,
            bundled,
            colocated_rerank,
            colocated_backing_bytes,
        ));
    };
    let query_permit = if let Some(gate) = budget.query_gate {
        Some(gate.acquire_owned().await.map_err(|_| {
            if let Some(metrics) = metrics {
                metrics.observe_cpu_permit_event("candidate_decode", "closed");
            }
            QueryError::Capacity("candidate decode CPU operations".into())
        })?)
    } else {
        None
    };
    let fair = s3v_query::snapshot::current_cpu_tenant()
        .zip(s3v_query::snapshot::lookup_cpu_fairness(&budget.shared));
    let (raw_permit, tenant_slot) = if budget.wait.is_zero() {
        match s3v_query::snapshot::try_acquire_fair_cpu(&budget.shared) {
            Ok((permit, slot)) => {
                s3v_query::snapshot::record_active_cpu_queue_wait(std::time::Duration::ZERO);
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "immediate");
                }
                (permit, slot)
            }
            Err(s3v_query::snapshot::CpuFairAcquireError::TenantCapacity) => {
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "tenant_capacity");
                }
                return Err(QueryError::Capacity(
                    "tenant candidate decode CPU operations".into(),
                ));
            }
            Err(s3v_query::snapshot::CpuFairAcquireError::Closed) => {
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "closed");
                }
                return Err(QueryError::Capacity(
                    "candidate decode CPU operations".into(),
                ));
            }
            Err(s3v_query::snapshot::CpuFairAcquireError::GlobalCapacity) => {
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "zero_wait_rejected");
                }
                return Err(QueryError::Capacity(
                    "candidate decode CPU operations".into(),
                ));
            }
            Err(_) => {
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "zero_wait_rejected");
                }
                return Err(QueryError::Capacity(
                    "candidate decode CPU operations".into(),
                ));
            }
        }
    } else if let Some((ref tenant, ref fairness)) = fair {
        let fast = if let Ok(slot) = fairness.try_acquire(tenant) {
            budget
                .shared
                .clone()
                .try_acquire_owned()
                .ok()
                .map(|p| (p, slot))
        } else {
            None
        };
        if let Some((permit, slot)) = fast {
            s3v_query::snapshot::record_active_cpu_queue_wait(std::time::Duration::ZERO);
            if let Some(metrics) = metrics {
                metrics.observe_cpu_permit_event("candidate_decode", "immediate");
            }
            (permit, slot)
        } else {
            let wait_started = tokio::time::Instant::now();
            let res = s3v_query::snapshot::acquire_fair_cpu(
                &budget.shared,
                budget.wait,
                s3v_query::snapshot::checkpoint_cpu_trace::acquire(
                    budget.shared.clone(),
                    "candidate_decode",
                    s3v_objstore::cpu_owner_label,
                ),
            )
            .await;
            s3v_query::snapshot::record_active_cpu_queue_wait(wait_started.elapsed());
            match res {
                Ok((permit, slot)) => {
                    if let Some(metrics) = metrics {
                        metrics.observe_cpu_permit_event("candidate_decode", "waited");
                    }
                    (permit, slot)
                }
                Err(s3v_query::snapshot::CpuFairAcquireError::TenantCapacity) => {
                    if let Some(metrics) = metrics {
                        metrics.observe_cpu_permit_event("candidate_decode", "tenant_capacity");
                    }
                    return Err(QueryError::Capacity(
                        "tenant candidate decode CPU operations".into(),
                    ));
                }
                Err(s3v_query::snapshot::CpuFairAcquireError::Closed) => {
                    if let Some(metrics) = metrics {
                        metrics.observe_cpu_permit_event("candidate_decode", "closed");
                    }
                    return Err(QueryError::Capacity(
                        "candidate decode CPU operations".into(),
                    ));
                }
                Err(
                    s3v_query::snapshot::CpuFairAcquireError::Timeout
                    | s3v_query::snapshot::CpuFairAcquireError::GlobalCapacity,
                ) => {
                    if let Some(metrics) = metrics {
                        metrics.observe_cpu_permit_event("candidate_decode", "timeout");
                    }
                    return Err(QueryError::Capacity(
                        "candidate decode CPU operations".into(),
                    ));
                }
            }
        }
    } else {
        match budget.shared.clone().try_acquire_owned() {
            Ok(permit) => {
                s3v_query::snapshot::record_active_cpu_queue_wait(std::time::Duration::ZERO);
                if let Some(metrics) = metrics {
                    metrics.observe_cpu_permit_event("candidate_decode", "immediate");
                }
                (permit, None)
            }
            Err(_) => {
                let wait_started = tokio::time::Instant::now();
                let res = tokio::time::timeout(
                    budget.wait,
                    s3v_query::snapshot::checkpoint_cpu_trace::acquire(
                        budget.shared,
                        "candidate_decode",
                        s3v_objstore::cpu_owner_label,
                    ),
                )
                .await;
                s3v_query::snapshot::record_active_cpu_queue_wait(wait_started.elapsed());
                match res {
                    Ok(Ok(permit)) => {
                        if let Some(metrics) = metrics {
                            metrics.observe_cpu_permit_event("candidate_decode", "waited");
                        }
                        (permit, None)
                    }
                    Ok(Err(_)) => {
                        if let Some(metrics) = metrics {
                            metrics.observe_cpu_permit_event("candidate_decode", "closed");
                        }
                        return Err(QueryError::Capacity(
                            "candidate decode CPU operations".into(),
                        ));
                    }
                    Err(_) => {
                        if let Some(metrics) = metrics {
                            metrics.observe_cpu_permit_event("candidate_decode", "timeout");
                        }
                        return Err(QueryError::Capacity(
                            "candidate decode CPU operations".into(),
                        ));
                    }
                }
            }
        }
    };
    let permit = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
        raw_permit,
        "candidate_decode",
        s3v_objstore::cpu_owner_label,
    );
    if payload.len() > 64 * 1024 {
        tokio::task::spawn_blocking(move || {
            let _query_permit = query_permit;
            // Drop global semaphore permit BEFORE releasing per-tenant fair slot.
            let _tenant_slot = tenant_slot;
            let _permit = permit;
            on_decode();
            RootCandidateBatch::from_payload(
                payload,
                encoding,
                dimension,
                bundled,
                colocated_rerank,
                colocated_backing_bytes,
            )
        })
        .await
        .map_err(|err| {
            QueryError::backend(std::io::Error::other(format!(
                "candidate batch decode task failed: {err}"
            )))
        })
    } else {
        let _query_permit = query_permit;
        // Drop global semaphore permit BEFORE releasing per-tenant fair slot.
        let _tenant_slot = tenant_slot;
        let _permit = permit;
        on_decode();
        Ok(RootCandidateBatch::from_payload(
            payload,
            encoding,
            dimension,
            bundled,
            colocated_rerank,
            colocated_backing_bytes,
        ))
    }
}

impl RootCandidateBatch {
    fn from_payload(
        payload: Bytes,
        encoding: s3v_index::Encoding,
        dimension: usize,
        bundled: bool,
        colocated_rerank: Option<Bytes>,
        colocated_backing_bytes: usize,
    ) -> Self {
        let data = if dimension > 0 {
            let decoded = if bundled {
                candidate_frames(&payload).ok().and_then(|frames| {
                    frames
                        .into_iter()
                        .map(|(member, range)| {
                            s3v_index::compact_candidates::decode_owned(
                                &payload[range],
                                encoding,
                                dimension,
                            )
                            .ok()
                            .map(|page| (member, page))
                        })
                        .collect::<Option<Vec<_>>>()
                })
            } else {
                s3v_index::compact_candidates::decode_owned(&payload, encoding, dimension)
                    .ok()
                    .map(|page| vec![(0, page)])
            };
            match decoded {
                Some(pages) => CandidateBatchData::Decoded(pages),
                None => CandidateBatchData::Raw(payload),
            }
        } else {
            CandidateBatchData::Raw(payload)
        };
        Self {
            data,
            encoding,
            dimension,
            bundled,
            colocated_rerank,
            colocated_backing_bytes,
        }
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
        let rerank_bytes = if self.colocated_backing_bytes > 0 {
            self.colocated_backing_bytes
        } else {
            self.colocated_rerank.as_ref().map_or(0, Bytes::len)
        };
        let raw_payload_bytes = match &self.data {
            CandidateBatchData::Raw(payload) if self.colocated_backing_bytes == 0 => payload.len(),
            CandidateBatchData::Raw(_) | CandidateBatchData::Decoded(_) => 0,
        };
        let decoded_bytes = match &self.data {
            CandidateBatchData::Decoded(cached) => cached.iter().fold(
                cached.capacity().saturating_mul(std::mem::size_of::<(
                    usize,
                    s3v_index::compact_candidates::OwnedPage,
                )>()),
                |acc, (_, page)| acc.saturating_add(page.heap_bytes()),
            ),
            // Immutable Raw batches never decode later, so charge only retained raw backing.
            CandidateBatchData::Raw(_) => 0,
        };
        std::mem::size_of::<Self>()
            .saturating_add(rerank_bytes)
            .saturating_add(raw_payload_bytes)
            .saturating_add(decoded_bytes)
    }

    fn frame_for_member(&self, member: usize) -> QueryResult<Option<CandidateFrame<'_>>> {
        match &self.data {
            CandidateBatchData::Decoded(cached) => Ok(if self.bundled {
                cached
                    .iter()
                    .find(|(frame_member, _)| *frame_member == member)
                    .map(|(_, page)| CandidateFrame::from_decoded(page))
            } else {
                cached
                    .first()
                    .map(|(_, page)| CandidateFrame::from_decoded(page))
            }),
            CandidateBatchData::Raw(payload) => {
                let frames = if self.bundled {
                    candidate_frames(payload)?
                } else {
                    vec![(member, 0..payload.len())]
                };
                Ok(frames
                    .into_iter()
                    .find(|(frame_member, _)| *frame_member == member)
                    .map(|(_, range)| {
                        CandidateFrame::from_plaintext(&payload[range], self.encoding)
                    }))
            }
        }
    }

    fn frames(&self, single_member: usize) -> QueryResult<Vec<(usize, CandidateFrame<'_>)>> {
        match &self.data {
            CandidateBatchData::Decoded(cached) => Ok(if self.bundled {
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
            CandidateBatchData::Raw(payload) => {
                let frames = if self.bundled {
                    candidate_frames(payload)?
                } else {
                    vec![(single_member, 0..payload.len())]
                };
                Ok(frames
                    .into_iter()
                    .map(|(member, range)| {
                        (
                            member,
                            CandidateFrame::from_plaintext(&payload[range], self.encoding),
                        )
                    })
                    .collect())
            }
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
        let factory = RootCheckpointFactory::default();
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
            let mut raw_checkpoint = checkpoint.clone();
            let view = RootCheckpointView::new(checkpoint);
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
                    &raw_checkpoint,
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
                raw_checkpoint.records_pages[0] =
                    blobs.put(&legacy_key, invalid_legacy.into()).await.unwrap();
                raw_checkpoint.record_page_ranges.as_mut().unwrap()[0]
                    .set_plaintext_bytes(legacy.len() as u64);
                let result = read_record_pages_with_workspace(
                    &blobs,
                    &id,
                    &schema,
                    2,
                    &raw_checkpoint,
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
            rerank_range_descriptors: Vec::new(),
        };
        let mut view = RootCheckpointView::new(base);
        view.checkpoint.centroids = Some(vec![cluster(vec![reference.clone()])]);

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
        let unbundled = RootCandidateBatch::from_payload(
            Bytes::from_static(b"framed later by the query"),
            s3v_index::Encoding::Int8,
            0,
            false,
            None,
            0,
        );
        let frames = unbundled.frames(41).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].0, 41);
        drop(frames);

        let bundled = RootCandidateBatch::from_payload(
            Bytes::from_static(b"S3CB\x01\x00"),
            s3v_index::Encoding::Int8,
            0,
            true,
            None,
            0,
        );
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
        let view = RootCheckpointFactory::default()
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
            RootCheckpointFactory::default()
                .open_canonical_view(&store, &id, &schema, &manifest)
                .await
                .is_err()
        );
        let record_view = RootCheckpointFactory::default()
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

        let bundled = RootCandidateBatch::from_payload(
            bundled_payload,
            s3v_index::Encoding::Int8,
            2,
            true,
            None,
            0,
        );
        assert!(bundled.frame_for_member(0).unwrap().is_some());
        assert!(bundled.frame_for_member(1).unwrap().is_some());
        assert!(bundled.frame_for_member(99).unwrap().is_none());
        assert_eq!(bundled.frames(0).unwrap().len(), 2);

        let unbundled =
            RootCandidateBatch::from_payload(f0, s3v_index::Encoding::Int8, 2, false, None, 0);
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
            let batch = RootCandidateBatch::from_payload(
                payload.clone(),
                encoding,
                dim,
                false,
                Some(Bytes::from(vec![0u8; 256])),
                0,
            );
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
        let bundled = RootCandidateBatch::from_payload(
            bundled_payload,
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            true,
            None,
            0,
        );
        let pre_bundled = bundled.resident_bytes_estimate();
        assert_eq!(bundled.frames(0).unwrap().len(), 2);
        let actual_bundled = bundled.resident_bytes_estimate();
        assert!(
            pre_bundled >= actual_bundled,
            "bundled pre-decode estimate {pre_bundled} must cover actual {actual_bundled}"
        );
    }

    #[tokio::test]
    async fn root_checkpoint_view_precomputes_packed_summaries_and_resident_bytes() {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "precomputed-view".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let mut records = BTreeMap::new();
        // Create enough records across multiple packed pages with distinct metadata.
        for i in 0..80u64 {
            let key = format!("key-{i:04}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: i + 1,
                    document: Document {
                        key,
                        vector: vec![i as f32, (i % 7) as f32],
                        metadata: BTreeMap::from([
                            (
                                "tier".into(),
                                serde_json::json!(if i < 40 { "gold" } else { "silver" }),
                            ),
                            ("idx".into(), serde_json::json!(i)),
                        ]),
                        text: None,
                    },
                },
            );
        }
        let object = save_vector_checkpoint(
            &blobs,
            &id,
            &Snapshot {
                wal_floor: 0,
                schema: schema.clone(),
                cursor: 80,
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
        let mut checkpoint = read_manifest(&blobs, &id, &schema, 80, &object)
            .await
            .unwrap();
        // Force at least two pages by cloning/adjusting if encoded into 1, or verify with real pages.
        let base_view = RootCheckpointView::new(checkpoint.clone());
        assert!(base_view.packed());
        let expected_obj_bytes: u64 = checkpoint.records_pages.iter().map(|o| o.bytes).sum();
        let expected_plain_bytes: u64 = checkpoint
            .record_page_ranges
            .as_ref()
            .unwrap()
            .iter()
            .map(RecordPageRange::plaintext_bytes)
            .sum();
        assert_eq!(
            base_view.packed_totals(),
            Some((
                checkpoint.records_pages.len(),
                expected_obj_bytes,
                expected_plain_bytes
            ))
        );
        let mut expected_agg = PageFilter::default();
        for ordinal in 0..checkpoint.records_pages.len() {
            let bits = base_view
                .page_filter_bits(ordinal)
                .expect("packed page has filter_bits");
            expected_agg.union_assign(bits);
        }
        assert_eq!(base_view.aggregate_page_filter(), Some(&expected_agg));
        assert!(
            base_view
                .page_filter_bits(checkpoint.records_pages.len())
                .is_none()
        );
        assert!(base_view.resident_bytes_estimate() > size_of::<Checkpoint>() + 1024);

        // Resident bytes grow proportionally when hydrated pages and centroids are added.
        let mut expanded = checkpoint.clone();
        let page0 = expanded.records_pages[0].clone();
        let range0 = expanded.record_page_ranges.as_ref().unwrap()[0].clone();
        for _ in 0..16 {
            expanded.records_pages.push(page0.clone());
            expanded
                .record_page_ranges
                .as_mut()
                .unwrap()
                .push(range0.clone());
            expanded.page_watermarks.as_mut().unwrap().push(80);
        }
        expanded.centroids = Some(
            (0..8)
                .map(|i| s3v_index::centroid_blocks::Cluster {
                    center: vec![i as f64; 32],
                    pages: vec![page0.clone()],
                    encoding: Some(s3v_index::Encoding::Int8),
                    rerank_pages: Vec::new(),
                    filter_terms: Some(vec![1, 2, 3, 4]),
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: vec![0],
                    rerank_range_descriptors: Vec::new(),
                })
                .collect(),
        );
        let expanded_view = RootCheckpointView::new(expanded);
        assert!(
            expanded_view.resident_bytes_estimate() > base_view.resident_bytes_estimate() + 2048
        );

        // Missing filter_bits on any page makes both aggregate_page_filter and packed_totals None.
        let mut partial = checkpoint.clone();
        let ranges = partial.record_page_ranges.as_mut().unwrap();
        let second = ranges[0].clone();
        partial.records_pages.push(partial.records_pages[0].clone());
        ranges.push(second);
        partial.page_watermarks.as_mut().unwrap().push(80);
        partial.record_page_ranges.as_mut().unwrap()[0].set_filter_bits(None);
        let partial_view = RootCheckpointView::new(partial);
        assert!(partial_view.aggregate_page_filter().is_none());
        assert!(partial_view.packed_totals().is_none());
        assert!(partial_view.page_filter_bits(0).is_none());
        assert!(partial_view.page_filter_bits(1).is_some());

        // Zero-page packed checkpoint yields empty PageFilter and zero totals.
        checkpoint.records_pages.clear();
        checkpoint.record_page_ranges.as_mut().unwrap().clear();
        checkpoint.page_watermarks.as_mut().unwrap().clear();
        let empty_packed_view = RootCheckpointView::new(checkpoint);
        let empty_pf = PageFilter::default();
        assert_eq!(empty_packed_view.aggregate_page_filter(), Some(&empty_pf));
        assert_eq!(empty_packed_view.packed_totals(), Some((0, 0, 0)));

        // Non-packed checkpoint yields None for packed summaries.
        let legacy_id = IndexId {
            tenant: "synthetic".into(),
            index: "legacy-precomputed".into(),
        };
        let archive = TextArchive {
            format_version: crate::model::FORMAT_VERSION,
            files: vec![],
        };
        let legacy_obj = save_checkpoint(&blobs, &legacy_id, &schema, 80, &records, &archive)
            .await
            .unwrap();
        let legacy_ckpt = read_manifest(&blobs, &legacy_id, &schema, 80, &legacy_obj)
            .await
            .unwrap();
        let legacy_view = RootCheckpointView::new(legacy_ckpt);
        assert!(!legacy_view.packed());
        assert!(legacy_view.aggregate_page_filter().is_none());
        assert!(legacy_view.packed_totals().is_none());
        assert!(legacy_view.page_filter_bits(0).is_none());
        assert!(legacy_view.resident_bytes_estimate() > size_of::<Checkpoint>() + 1024);
    }

    #[tokio::test]
    async fn compact_record_pages_preserves_multi_prefix_and_fallback_behavior_with_lower_memory() {
        let blobs = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "compact-view".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p0_records: Records = BTreeMap::from([
            (
                "doc-00".to_owned(),
                VersionedDocument {
                    sequence: 1,
                    document: Document {
                        key: "doc-00".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::from([("shard".into(), serde_json::json!(0))]),
                        text: None,
                    },
                },
            ),
            (
                "doc-01".to_owned(),
                VersionedDocument {
                    sequence: 2,
                    document: Document {
                        key: "doc-01".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::from([("shard".into(), serde_json::json!(1))]),
                        text: None,
                    },
                },
            ),
        ]);
        let p1_records: Records = BTreeMap::from([(
            "doc-02".to_owned(),
            VersionedDocument {
                sequence: 3,
                document: Document {
                    key: "doc-02".into(),
                    vector: vec![1.0, 1.0],
                    metadata: BTreeMap::from([("shard".into(), serde_json::json!(2))]),
                    text: None,
                },
            },
        )]);
        let mut pf0 = PageFilter::from_records(p0_records.values());
        let pf1 = PageFilter::from_records(p1_records.values());
        let (encoded0, range0) = s3v_format::checkpoint::encode_packed_pages_with_limit(
            &id,
            &schema,
            2,
            p0_records.values(),
            crate::model::MAX_BATCH_BYTES,
        )
        .unwrap()
        .remove(0);
        let (encoded1, range1) = s3v_format::checkpoint::encode_packed_pages_with_limit(
            &id,
            &schema,
            3,
            p1_records.values(),
            crate::model::MAX_BATCH_BYTES,
        )
        .unwrap()
        .remove(0);
        let ref0 = blobs
            .put(
                "v1/tenants/synthetic/indexes/compact-view/checkpoints/c1/packed-records/0",
                encoded0,
            )
            .await
            .unwrap();
        let ref1 = blobs
            .put(
                "v1/tenants/synthetic/indexes/compact-view/checkpoints/c2/packed-records/1",
                encoded1,
            )
            .await
            .unwrap();
        pf0.union_assign(&pf1);
        let expected_agg = pf0;
        let large_page_count = 4096usize;
        let mut big_pages = Vec::with_capacity(large_page_count);
        let mut big_ranges = Vec::with_capacity(large_page_count);
        let mut big_watermarks = Vec::with_capacity(large_page_count);
        for ord in 0..large_page_count {
            let src_ref = if ord % 2 == 0 { &ref0 } else { &ref1 };
            let prefix = if ord % 2 == 0 {
                "v1/tenants/synthetic/indexes/compact-view/checkpoints/c1/packed-records"
            } else {
                "v1/tenants/synthetic/indexes/compact-view/checkpoints/c2/packed-records"
            };
            let mut key = format!("{prefix}/{ord}");
            key.reserve(32);
            let mut sha = src_ref.sha256.clone();
            sha.reserve(16);
            big_pages.push(ObjectRef {
                key,
                sha256: sha,
                bytes: src_ref.bytes,
            });
            let src_range = if ord % 2 == 0 { &range0 } else { &range1 };
            big_ranges.push(src_range.clone());
            big_watermarks.push(if ord % 2 == 0 { 2 } else { 3 });
        }
        let raw_checkpoint = Checkpoint {
            format_version: crate::checkpoint::PACKED_MANIFEST_VERSION,
            index: id.clone(),
            schema: schema.clone(),
            indexed_through: 3,
            records_pages: big_pages,
            record_page_ranges: Some(big_ranges),
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: Some(big_watermarks),
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let uncompacted_bytes = checkpoint_resident_bytes(&raw_checkpoint);
        let expected_identity0 = (
            raw_checkpoint.records_pages[0].clone(),
            raw_checkpoint.page_watermarks.as_ref().unwrap()[0],
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[0]
                .first()
                .to_owned(),
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[0]
                .last()
                .to_owned(),
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[0].plaintext_bytes(),
        );
        let expected_identity1 = (
            raw_checkpoint.records_pages[1].clone(),
            raw_checkpoint.page_watermarks.as_ref().unwrap()[1],
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[1]
                .first()
                .to_owned(),
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[1]
                .last()
                .to_owned(),
            raw_checkpoint.record_page_ranges.as_ref().unwrap()[1].plaintext_bytes(),
        );
        let compact_view = RootCheckpointView::new(raw_checkpoint);
        assert!(compact_view.compact_records.is_some());
        assert_eq!(compact_view.page_count(), large_page_count);
        assert_eq!(compact_view.aggregate_page_filter(), Some(&expected_agg));
        assert!(
            compact_view.resident_bytes_estimate() * 2 <= uncompacted_bytes,
            "compacted view ({}) must save >=50% vs uncompacted ({uncompacted_bytes})",
            compact_view.resident_bytes_estimate()
        );
        for (ord, expected) in [(0usize, expected_identity0), (1usize, expected_identity1)] {
            let id_view = compact_view.page_identity(ord);
            assert_eq!(id_view.object.as_ref(), &expected.0);
            assert_eq!(id_view.watermark, expected.1);
            assert_eq!(id_view.first, expected.2);
            assert_eq!(id_view.last, expected.3);
            assert_eq!(id_view.bytes, expected.4);
            assert_eq!(
                id_view.summary,
                compact_view
                    .page_filter_bits(ord)
                    .map(PageFilter::summary_words)
            );
        }

        // Round-trip read_page and read_page_keys on a 2-page compacted view with standard keys.
        let two_page_ckpt = Checkpoint {
            format_version: crate::checkpoint::PACKED_MANIFEST_VERSION,
            index: id.clone(),
            schema: schema.clone(),
            indexed_through: 3,
            records_pages: vec![ref0.clone(), ref1.clone()],
            record_page_ranges: Some(vec![range0.clone(), range1.clone()]),
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: Some(vec![2, 3]),
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let two_view = RootCheckpointView::new(two_page_ckpt);
        let qstore = crate::storage::query::RootQueryStore::new(&blobs);
        assert_eq!(two_view.read_page(&qstore, 0).await.unwrap(), p0_records);
        assert_eq!(two_view.read_page(&qstore, 1).await.unwrap(), p1_records);
        let subset = BTreeSet::from(["doc-01"]);
        let key_hits = two_view.read_page_keys(&qstore, 0, &subset).await.unwrap();
        assert_eq!(key_hits.len(), 1);
        assert!(key_hits.contains_key("doc-01"));

        // Verify compacted view also round-trips canonical JSON `/records/` pages cleanly.
        let (canon_bytes, canon_range) =
            s3v_format::checkpoint::encode_canonical_pages(&id, &schema, 3, &p1_records, &[])
                .unwrap()
                .remove(0);
        let canon_ref = blobs
            .put(
                "v1/tenants/synthetic/indexes/compact-view/checkpoints/c3/records/0",
                canon_bytes,
            )
            .await
            .unwrap();
        let canon_view = RootCheckpointView::new(Checkpoint {
            format_version: crate::model::FORMAT_VERSION,
            index: id.clone(),
            schema: schema.clone(),
            indexed_through: 3,
            records_pages: vec![canon_ref],
            record_page_ranges: Some(vec![canon_range]),
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: Some(vec![3]),
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        });
        assert!(canon_view.compact_records.is_some());
        assert_eq!(canon_view.read_page(&qstore, 0).await.unwrap(), p1_records);

        // Eager FlatCentersF32 conversion drops f64 l0_centers_cache without losing L0 readiness.
        let l0_rows = vec![vec![0.0_f64; 16], vec![1.0_f64; 16]];
        let hier_ckpt = Checkpoint {
            format_version: crate::checkpoint::TREE_MANIFEST_VERSION,
            index: id.clone(),
            schema: IndexSchema {
                version: 1,
                dimension: 16,
                metric: Metric::Euclidean,
            },
            indexed_through: 3,
            records_pages: vec![ref0.clone(), ref1.clone()],
            record_page_ranges: Some(vec![range0.clone(), range1.clone()]),
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: Some(vec![2, 3]),
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: Some(
                crate::checkpoint::hierarchical_ivf::HierarchicalIvfDirectory {
                    recipe: crate::checkpoint::hierarchical_ivf::RECIPE_COMPACT_INT8,
                    training: s3v_index::HierarchicalTrainingOptions::default(),
                    compact_encoding: Some(s3v_index::Encoding::Int8),
                    local_rerank: true,
                    columnar_rerank: None,
                    center_f32: false,
                    l0_count: 2,
                    l0_centers: vec![ref0.clone()],
                    l1_partitions: vec![ref0.clone(), ref1.clone()],
                    l1_partition_watermarks: Vec::new(),
                    l1_partition_leaf_counts: Vec::new(),
                    l0_filter_hints: None,
                },
            ),
            delta_segments: None,
            l0_centers_cache: Some(l0_rows.clone()),
        };
        let f64_plus_lazy_bytes = checkpoint_resident_bytes(&hier_ckpt)
            + s3v_index::FlatCentersF32::from_f64_rows(&l0_rows)
                .unwrap()
                .heap_bytes();
        let hier_view = RootCheckpointView::new(hier_ckpt);
        assert!(!hier_view.needs_coordinates());
        assert!(hier_view.hierarchical_l0_centers().is_none());
        assert_eq!(
            hier_view
                .hierarchical_l0_centers_f32()
                .map(|f| (f.len(), f.dimension())),
            Some((2, 16))
        );
        assert!(hier_view.has_hierarchical_l0_centers());
        assert!(hier_view.resident_bytes_estimate() < f64_plus_lazy_bytes);

        // Fallback cases table: non-hex sha256, non-standard key path, missing filter_bits.
        struct FallbackCase {
            name: &'static str,
            sha: String,
            key: String,
            clear_first_filter: bool,
            expect_compacted: bool,
        }
        for case in [
            FallbackCase {
                name: "non_hex_sha256_falls_back_to_raw_checkpoint",
                sha: "not-hex".into(),
                key: ref0.key.clone(),
                clear_first_filter: false,
                expect_compacted: false,
            },
            FallbackCase {
                name: "non_standard_key_compacts_via_fallback_arena",
                sha: ref0.sha256.clone(),
                key: "v1/tenants/synthetic/indexes/compact-view/custom/alpha".into(),
                clear_first_filter: false,
                expect_compacted: true,
            },
            FallbackCase {
                name: "partial_filter_bits_preserves_sparse_filter_slots",
                sha: ref0.sha256.clone(),
                key: ref0.key.clone(),
                clear_first_filter: true,
                expect_compacted: true,
            },
        ] {
            let mut r0 = range0.clone();
            if case.clear_first_filter {
                r0.set_filter_bits(None);
            }
            let ckpt = Checkpoint {
                format_version: crate::checkpoint::PACKED_MANIFEST_VERSION,
                index: id.clone(),
                schema: schema.clone(),
                indexed_through: 3,
                records_pages: vec![
                    ObjectRef {
                        key: case.key.clone(),
                        sha256: case.sha.clone(),
                        bytes: ref0.bytes,
                    },
                    ref1.clone(),
                ],
                record_page_ranges: Some(vec![r0, range1.clone()]),
                text_files: Vec::new(),
                centroids: None,
                scaled_flat: None,
                page_watermarks: Some(vec![2, 3]),
                lexical_pack: None,
                record_directory: None,
                centroid_directory: None,
                lexical_packs: None,
                hierarchical_ivf: None,
                delta_segments: None,
                l0_centers_cache: None,
            };
            let view = RootCheckpointView::new(ckpt);
            assert_eq!(
                view.compact_records.is_some(),
                case.expect_compacted,
                "case {}",
                case.name
            );
            assert_eq!(view.page_count(), 2, "case {}", case.name);
            assert_eq!(
                view.page_identity(0).object.key,
                case.key,
                "case {}",
                case.name
            );
            assert_eq!(
                view.page_identity(0).object.sha256,
                case.sha,
                "case {}",
                case.name
            );
            assert_eq!(
                view.page_filter_bits(0).is_some(),
                !case.clear_first_filter,
                "case {}",
                case.name
            );
            assert!(view.page_filter_bits(1).is_some(), "case {}", case.name);
            assert_eq!(
                view.page_key_bounds(0),
                ("doc-00", "doc-01"),
                "case {}",
                case.name
            );
        }
    }

    #[tokio::test]
    async fn scaled_flat_tree_with_centroid_coordinates_preserves_compacted_canonical_pages() {
        use crate::{
            engine::{Engine, FlatCutTrainingOptions, Principal},
            metadata::object::ObjectMetadata,
            model::{Document, FORMAT_VERSION, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use s3v_query::snapshot::ProtectedCheckpointFactory as _;
        use std::sync::Arc;

        let backend = Arc::new(object_store::memory::InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata = Arc::new(ObjectMetadata::new(backend, "scaled_flat_h1_test", None).unwrap());
        let mut flat = FlatCutTrainingOptions::default();
        flat.trainer.target_posting_bytes = 64 * 1024;
        let engine = crate::object_runtime::configure_int8_compact_candidates(
            Engine::new(metadata.clone(), store.clone())
                .with_vector_only_checkpoints(true)
                .with_tree_manifest(true)
                .with_scaled_flat_centroids(flat)
                .unwrap()
                .with_centroid_probes(6)
                .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
                .with_shared_checkpoint_loads(true)
                .with_centroid_training_budget(32 * 1024 * 1024)
                .unwrap(),
            Some(64),
            true,
        );
        let id = IndexId {
            tenant: "tenant".into(),
            index: "scaled-flat-tree-h1".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 32,
            metric: Metric::Cosine,
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .ensure_api_writer(&principal, &id, "writer")
            .await
            .unwrap();

        let count = s3v_index::MIN_RECORDS;
        let mut docs = Vec::with_capacity(count);
        for i in 0..count {
            let mut vector = vec![0.05_f32; schema.dimension];
            vector[i % 16] = 1.0;
            vector[(i * 7 + 3) % schema.dimension] += 0.35;
            let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in &mut vector {
                *v /= norm;
            }
            docs.push(Mutation::Upsert {
                document: Document {
                    key: format!("doc-{i:05}"),
                    vector,
                    text: None,
                    metadata: BTreeMap::from([("shard".into(), serde_json::json!(i % 8))]),
                },
            });
        }
        for (chunk_idx, chunk) in docs.chunks(256).enumerate() {
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("seed-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        let manifest_ref = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        let raw_bytes = store.get(&manifest_ref.object).await.unwrap();
        let raw_ckpt: Checkpoint = super::super::decode(&raw_bytes).unwrap();
        assert_eq!(
            raw_ckpt.format_version,
            crate::checkpoint::TREE_MANIFEST_VERSION
        );
        assert!(raw_ckpt.centroid_directory.is_some());

        let qstore = crate::storage::query::RootQueryStore::new(store.as_ref());
        let canonical = RootCheckpointFactory::default()
            .open_canonical_view(&qstore, &id, &schema, &manifest_ref)
            .await
            .unwrap();
        assert!(canonical.scaled_flat());
        let expected_pages = canonical.page_count();
        assert!(expected_pages > 0);
        assert!(canonical.clusters().is_none());
        let expected_bounds = canonical.page_key_bounds(0);
        let expected_id = canonical.page_identity(0);
        let expected_bits = canonical.page_filter_bits(0).cloned();
        assert_eq!(expected_bounds, (expected_id.first, expected_id.last));

        let hydrated = canonical
            .with_centroid_coordinates(&qstore)
            .await
            .unwrap()
            .expect("scaled-flat canonical view must hydrate external coordinates");
        assert!(hydrated.clusters().is_some());
        assert_eq!(hydrated.page_count(), expected_pages);
        assert_eq!(hydrated.page_key_bounds(0), expected_bounds);
        let hydrated_id = hydrated.page_identity(0);
        assert_eq!(hydrated_id.object.as_ref(), expected_id.object.as_ref());
        assert_eq!(hydrated_id.watermark, expected_id.watermark);
        assert_eq!(hydrated.page_filter_bits(0), expected_bits.as_ref());
        let sample_key = expected_bounds.0;
        let expected_docs = canonical
            .read_page_keys(&qstore, 0, &BTreeSet::from([sample_key]))
            .await
            .unwrap();
        let hydrated_docs = hydrated
            .read_page_keys(&qstore, 0, &BTreeSet::from([sample_key]))
            .await
            .unwrap();
        assert_eq!(hydrated_docs, expected_docs);
        assert!(!hydrated_docs.is_empty());
    }

    #[test]
    fn candidate_batch_concurrent_reads_of_eagerly_decoded_and_raw_fallback_frames() {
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
                pages: vec![f0],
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

        let batch = Arc::new(RootCandidateBatch::from_payload(
            bundled_payload,
            s3v_index::Encoding::Int8,
            2,
            true,
            None,
            0,
        ));

        let threads = 8usize;
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let batch = Arc::clone(&batch);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let frames = batch.frames(0).unwrap();
                assert_eq!(frames.len(), 2);
                assert_eq!(frames[0].0, 0);
                assert_eq!(frames[1].0, 1);
                let single = batch.frame_for_member(tid % 2).unwrap();
                assert!(single.is_some());
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let CandidateBatchData::Decoded(ref cached) = batch.data else {
            panic!("valid bundled payload must decode eagerly");
        };
        assert_eq!(cached.len(), 2);

        // Malformed compact frames fall back to Raw so scoring preserves the error boundary.
        let malformed = Arc::new(RootCandidateBatch::from_payload(
            Bytes::from_static(b"not-a-valid-compact-frame"),
            s3v_index::Encoding::Int8,
            2,
            false,
            None,
            0,
        ));
        let barrier2 = Arc::new(std::sync::Barrier::new(4));
        let mut bad_handles = Vec::with_capacity(4);
        for _ in 0..4 {
            let malformed = Arc::clone(&malformed);
            let barrier2 = Arc::clone(&barrier2);
            bad_handles.push(std::thread::spawn(move || {
                barrier2.wait();
                let frames = malformed.frames(3).unwrap();
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0].0, 3);
            }));
        }
        for handle in bad_handles {
            handle.join().unwrap();
        }
        assert!(matches!(malformed.data, CandidateBatchData::Raw(_)));
    }

    #[test]
    fn root_candidate_batch_eager_decode_drops_raw_payload_and_tracks_colocated_backing() {
        let dim = 16usize;
        let docs: Vec<VersionedDocument> = (0..16u64)
            .map(|i| VersionedDocument {
                sequence: i + 1,
                document: Document {
                    key: format!("doc-{i:04}"),
                    vector: vec![(i as f32) * 0.25 + 1.0; dim],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let center = vec![0.5_f64; dim];
        let payload = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::ExRaBitQ4,
            Metric::Cosine,
            &center,
            dim,
            docs.iter()
                .enumerate()
                .map(|(ordinal, doc)| (ordinal as u32, doc)),
        )
        .unwrap();
        let payload_len = payload.len();
        let non_colocated = RootCandidateBatch::from_payload(
            payload.clone(),
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            false,
            None,
            0,
        );
        let CandidateBatchData::Decoded(ref pages) = non_colocated.data else {
            panic!("valid compact payload must decode eagerly");
        };
        let independent_heap_sum: usize = pages
            .iter()
            .map(|(_, p)| {
                p.resident_bytes() - std::mem::size_of::<s3v_index::compact_candidates::OwnedPage>()
            })
            .sum();
        let expected_decoded_only = std::mem::size_of::<RootCandidateBatch>()
            + pages.capacity()
                * std::mem::size_of::<(usize, s3v_index::compact_candidates::OwnedPage)>()
            + independent_heap_sum;
        assert_eq!(
            non_colocated.resident_bytes_estimate(),
            expected_decoded_only
        );
        assert!(
            non_colocated.resident_bytes_estimate()
                < std::mem::size_of::<RootCandidateBatch>()
                    + pages.capacity()
                        * std::mem::size_of::<(usize, s3v_index::compact_candidates::OwnedPage)>()
                    + pages.iter().map(|(_, p)| p.resident_bytes()).sum::<usize>(),
            "must not double-count inline OwnedPage struct size"
        );

        let raw_fallback = RootCandidateBatch::from_payload(
            Bytes::from_static(b"invalid-compact-payload"),
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            false,
            None,
            0,
        );
        assert!(matches!(raw_fallback.data, CandidateBatchData::Raw(_)));
        assert_eq!(
            raw_fallback.resident_bytes_estimate(),
            std::mem::size_of::<RootCandidateBatch>() + b"invalid-compact-payload".len()
        );

        let full_backing_len = payload_len + 512;
        let colocated = RootCandidateBatch::from_payload(
            payload,
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            false,
            Some(Bytes::from(vec![1u8; 512])),
            full_backing_len,
        );
        assert_eq!(
            colocated.resident_bytes_estimate(),
            expected_decoded_only + full_backing_len
        );
        assert_eq!(colocated.colocated_rerank_slice().unwrap().len(), 512);
    }

    #[tokio::test]
    async fn candidate_batch_decode_holds_cpu_permit_across_async_cancellation_and_rejects_saturation()
     {
        let dim = 64usize;
        let docs: Vec<VersionedDocument> = (0..1536u64)
            .map(|i| VersionedDocument {
                sequence: i + 1,
                document: Document {
                    key: format!("large-cancel-doc-{i:04}"),
                    vector: vec![(i as f32) * 0.01 + 1.0; dim],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let center = vec![0.5_f64; dim];
        let payload = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::ExRaBitQ4,
            Metric::Cosine,
            &center,
            dim,
            docs.iter()
                .enumerate()
                .map(|(ordinal, doc)| (ordinal as u32, doc)),
        )
        .unwrap();
        assert!(
            payload.len() > 64 * 1024,
            "payload must exceed inline decode threshold to exercise spawn_blocking permit ownership"
        );

        let cpu = Arc::new(tokio::sync::Semaphore::new(1));
        let metrics = crate::metrics::Metrics::default();
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let blocking_task = tokio::spawn({
            let payload = payload.clone();
            let cpu = Arc::clone(&cpu);
            let metrics = metrics.clone();
            async move {
                decode_candidate_batch_with_cpu_hook(
                    payload,
                    s3v_index::Encoding::ExRaBitQ4,
                    dim,
                    false,
                    None,
                    0,
                    Some(s3v_query::snapshot::CandidateDecodeBudget {
                        shared: cpu,
                        wait: std::time::Duration::from_millis(50),
                        query_gate: None,
                    }),
                    Some(&metrics),
                    move || {
                        entered_tx.send(()).unwrap();
                        release_rx
                            .recv_timeout(std::time::Duration::from_secs(5))
                            .unwrap();
                    },
                )
                .await
            }
        });

        tokio::task::spawn_blocking(move || {
            entered_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("blocking decode entered worker hook");
        })
        .await
        .unwrap();
        assert_eq!(cpu.available_permits(), 0);

        blocking_task.abort();
        let _ = blocking_task.await;
        // Cancelled async caller dropped its handle, but the worker still owns the CPU permit.
        assert_eq!(cpu.available_permits(), 0);

        let err = match decode_candidate_batch_with_cpu_hook(
            payload.clone(),
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            false,
            None,
            0,
            Some(s3v_query::snapshot::CandidateDecodeBudget {
                shared: Arc::clone(&cpu),
                wait: std::time::Duration::ZERO,
                query_gate: None,
            }),
            Some(&metrics),
            || {},
        )
        .await
        {
            Ok(_) => panic!("zero-wait saturated decode must fail with CPU capacity"),
            Err(err) => err,
        };
        assert!(
            matches!(err, QueryError::Capacity(ref msg) if msg == "candidate decode CPU operations"),
            "expected QueryError::Capacity(\"candidate decode CPU operations\"), got {err:?}"
        );

        release_tx.send(()).unwrap();
        // Wait for the blocking worker closure (which drops the Permit after on_decode) to return the permit.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if cpu.available_permits() == 1 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("CPU permit returned after cancelled worker exited");

        let recovered = decode_candidate_batch_with_cpu_hook(
            payload,
            s3v_index::Encoding::ExRaBitQ4,
            dim,
            false,
            None,
            0,
            Some(s3v_query::snapshot::CandidateDecodeBudget {
                shared: Arc::clone(&cpu),
                wait: std::time::Duration::ZERO,
                query_gate: None,
            }),
            Some(&metrics),
            || {},
        )
        .await
        .unwrap();
        assert_eq!(recovered.frames(0).unwrap().len(), 1);
        assert_eq!(cpu.available_permits(), 1);
        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(rendered.contains(
            "s3search_cpu_permit_events_total{outcome=\"immediate\",stage=\"candidate_decode\"} 2\n"
        ));
        assert!(rendered.contains(
            "s3search_cpu_permit_events_total{outcome=\"zero_wait_rejected\",stage=\"candidate_decode\"} 1\n"
        ));
    }

    #[test]
    fn root_checkpoint_view_exposes_cold_hydration_encoded_byte_sizes() {
        let id = IndexId {
            tenant: "t-bytes".into(),
            index: "idx-bytes".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 4,
            metric: crate::model::Metric::Cosine,
        };
        let obj = |name: &str, bytes: u64| ObjectRef {
            key: format!("v1/tenants/t-bytes/indexes/idx-bytes/checkpoints/c1/{name}"),
            sha256: "a".repeat(64),
            bytes,
        };
        let checkpoint = super::super::Checkpoint {
            format_version: super::super::TREE_MANIFEST_VERSION,
            index: id,
            schema,
            indexed_through: 10,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: None,
            lexical_pack: None,
            record_directory: None,
            centroid_directory: Some(vec![obj("centroid-dir/0", 700), obj("centroid-dir/1", 300)]),
            lexical_packs: None,
            hierarchical_ivf: Some(super::super::hierarchical_ivf::HierarchicalIvfDirectory {
                recipe: 1,
                training: Default::default(),
                l0_centers: vec![obj("l0-centers/0", 450)],
                l0_count: 2,
                l1_partitions: vec![obj("l1/0", 1_200), obj("l1/1", 1_500)],
                center_f32: true,
                compact_encoding: None,
                local_rerank: false,
                columnar_rerank: None,
                l1_partition_watermarks: Vec::new(),
                l1_partition_leaf_counts: Vec::new(),
                l0_filter_hints: None,
            }),
            delta_segments: Some(vec![super::super::delta_segments::DeltaSegmentRef {
                segment: 0,
                base_through: 8,
                through: 10,
                records_pages: vec![obj("delta/p0", 220), obj("delta/p1", 180)],
                record_page_ranges: Vec::new(),
                tombstones: Some(obj("delta/tomb", 90)),
                record_count: 2,
                tombstone_count: 1,
            }]),
            l0_centers_cache: None,
        };
        let view = RootCheckpointView::new(checkpoint.clone());
        assert_eq!(view.hierarchical_l1_encoded_bytes(0), Some(1_200));
        assert_eq!(view.hierarchical_l1_encoded_bytes(1), Some(1_500));
        assert_eq!(view.hierarchical_l1_encoded_bytes(2), None);
        assert_eq!(view.delta_overlay_encoded_bytes(), 490);
        assert_eq!(view.checkpoint_directory_objects_bytes(), 1_450);

        let training = serde_json::to_value(s3v_index::FlatTrainingOptions {
            target_posting_bytes: 1024,
            samples_per_centroid: 4,
            max_distance_coordinates: 1024,
            seed: 1,
        })
        .unwrap();
        let mut scaled_checkpoint = checkpoint;
        scaled_checkpoint.scaled_flat = Some(
            serde_json::from_value(serde_json::json!({
                "recipe": 2,
                "training": training,
                "centers": [obj("scaled/centers-0", 600)],
            }))
            .unwrap(),
        );
        let scaled_view = RootCheckpointView::new(scaled_checkpoint);
        assert_eq!(scaled_view.checkpoint_directory_objects_bytes(), 2_050);
    }

    #[tokio::test]
    async fn load_winner_metadata_enforces_reference_scope_and_meta_validation() {
        use crate::storage::{BlobStore, ObjectStoreBlob, query::RootQueryStore};

        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "t-win".into(),
            index: "idx-win".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 8,
            metric: crate::model::Metric::Cosine,
        };
        let mut docs = Vec::with_capacity(4);
        for idx in 0..4usize {
            let mut vector = vec![0.0_f32; schema.dimension];
            vector[idx] = 1.0;
            docs.push(VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key: format!("pv-win-{idx}"),
                    vector,
                    text: Some(format!("pv-text-{idx}")),
                    metadata: BTreeMap::from([("k".into(), serde_json::json!(idx))]),
                },
            });
        }
        let encoded = s3v_format::encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            4,
            s3v_format::VectorStoragePrecision::F32,
            docs.iter(),
            super::super::centroid_blocks::SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        let (page_bytes, _range, meta) = &encoded[0];
        let part_prefix = "v1/tenants/t-win/indexes/idx-win/checkpoints/c1";
        let part_ref = store
            .put(
                &format!("{part_prefix}/l1-dir/0"),
                Bytes::from_static(b"part"),
            )
            .await
            .unwrap();
        let rerank_key = format!("{part_prefix}/l1-rerank/0/0/0");
        let rerank_ref = store.put(&rerank_key, page_bytes.clone()).await.unwrap();
        let bogus_ref = ObjectRef {
            key: "v1/tenants/t-win/indexes/idx-win/checkpoints/c1/l1-rerank/1/0/0".into(),
            sha256: rerank_ref.sha256.clone(),
            bytes: rerank_ref.bytes,
        };

        let checkpoint = super::super::Checkpoint {
            format_version: super::super::TREE_MANIFEST_VERSION,
            index: id,
            schema,
            indexed_through: 4,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: None,
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: Some(super::super::hierarchical_ivf::HierarchicalIvfDirectory {
                recipe: super::super::hierarchical_ivf::RECIPE_COMPACT_RABITQ,
                training: Default::default(),
                l0_centers: Vec::new(),
                l0_count: 1,
                l1_partitions: vec![part_ref],
                center_f32: true,
                compact_encoding: Some(super::super::CompactEncoding::RaBitQ),
                local_rerank: true,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F32),
                l1_partition_watermarks: vec![4],
                l1_partition_leaf_counts: Vec::new(),
                l0_filter_hints: None,
            }),
            delta_segments: None,
            l0_centers_cache: None,
        };
        let view = RootCheckpointView::new(checkpoint);
        let root_store = RootQueryStore::new(&store);
        let read_ref: SnapshotReadRef<'_> = &root_store;
        let workspace = crate::query::snapshot::compact_workspace_budget(
            1024 * 1024,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let rows = [super::super::centroid_blocks::WinnerMetadataRow {
            key: "pv-win-2",
            expected_sequence: 3,
            row_in_page: 2,
        }];

        // Unreferenced object must fail closed.
        let err = view
            .load_winner_metadata_with_workspace(
                read_ref, &bogus_ref, meta, None, 0, None, &rows, &workspace,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, QueryError::Backend(_)));

        // Corrupt meta fails validation before remote reads.
        let mut bad_meta = meta.clone();
        bad_meta.row_count = 0;
        let err = view
            .load_winner_metadata_with_workspace(
                read_ref,
                &rerank_ref,
                &bad_meta,
                None,
                0,
                None,
                &rows,
                &workspace,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, QueryError::Backend(_)));

        // Valid reference + valid meta loads exact winner metadata.
        let got = view
            .load_winner_metadata_with_workspace(
                read_ref,
                &rerank_ref,
                meta,
                None,
                0,
                None,
                &rows,
                &workspace,
            )
            .await
            .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].text.as_deref(), Some("pv-text-2"));
        assert_eq!(got[0].metadata, docs[2].document.metadata);

        // ProtectedCheckpointView trait method delegates cleanly as well.
        let trait_rows = [s3v_query::snapshot::WinnerMetadataRow {
            key: "pv-win-2",
            expected_sequence: 3,
            row_in_page: 2,
        }];
        let trait_got = view
            .read_winner_metadata_with_workspace(
                read_ref,
                s3v_query::snapshot::WinnerMetadataRequest {
                    reference: &rerank_ref,
                    meta,
                    range_descriptor: None,
                    base_offset: 0,
                    colocated_rerank: None,
                    rows: &trait_rows,
                },
                &workspace,
            )
            .await
            .unwrap();
        assert_eq!(trait_got, got);
    }

    #[tokio::test]
    async fn read_candidate_batch_with_cpu_records_permit_metrics() {
        use crate::storage::{BlobStore, ObjectStoreBlob, query::RootQueryStore};

        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let dim = 4usize;
        let id = IndexId {
            tenant: "t-cpu-metrics".into(),
            index: "idx-cpu-metrics".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let docs = [VersionedDocument {
            sequence: 1,
            document: Document {
                key: "cpu-doc-0".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }];
        let center = vec![1.0_f64, 0.0, 0.0, 0.0];
        let payload = crate::checkpoint::compact_candidates::encode_with_metric(
            s3v_index::Encoding::ExRaBitQ4,
            Metric::Cosine,
            &center,
            dim,
            docs.iter()
                .enumerate()
                .map(|(ordinal, doc)| (ordinal as u32, doc)),
        )
        .unwrap();
        let part_prefix = "v1/tenants/t-cpu-metrics/indexes/idx-cpu-metrics/checkpoints/c1";
        let part_ref = store
            .put(
                &format!("{part_prefix}/l1-dir/0"),
                Bytes::from_static(b"part"),
            )
            .await
            .unwrap();
        let postings_ref = store
            .put(&format!("{part_prefix}/l1-postings/0/0/0"), payload)
            .await
            .unwrap();
        let checkpoint = super::super::Checkpoint {
            format_version: super::super::TREE_MANIFEST_VERSION,
            index: id,
            schema,
            indexed_through: 1,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: None,
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: Some(super::super::hierarchical_ivf::HierarchicalIvfDirectory {
                recipe: super::super::hierarchical_ivf::RECIPE_COMPACT_EXRABITQ4,
                training: Default::default(),
                l0_centers: Vec::new(),
                l0_count: 1,
                l1_partitions: vec![part_ref],
                center_f32: true,
                compact_encoding: Some(super::super::CompactEncoding::ExRaBitQ4),
                local_rerank: false,
                columnar_rerank: None,
                l1_partition_watermarks: vec![1],
                l1_partition_leaf_counts: Vec::new(),
                l0_filter_hints: None,
            }),
            delta_segments: None,
            l0_centers_cache: None,
        };
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let view = RootCheckpointView::new(checkpoint).with_metrics(Arc::clone(&metrics));
        let root_store = RootQueryStore::new(&store);
        let read_ref: SnapshotReadRef<'_> = &root_store;

        let cpu = Arc::new(tokio::sync::Semaphore::new(1));
        let batch = view
            .read_candidate_batch_with_cpu(
                read_ref,
                &postings_ref,
                s3v_index::Encoding::ExRaBitQ4,
                Some(s3v_query::snapshot::CandidateDecodeBudget {
                    shared: Arc::clone(&cpu),
                    wait: std::time::Duration::ZERO,
                    query_gate: None,
                }),
            )
            .await
            .unwrap();
        assert_eq!(batch.frames(0).unwrap().len(), 1);

        let held = Arc::clone(&cpu).try_acquire_owned().unwrap();
        let err = match view
            .read_candidate_batch_with_cpu(
                read_ref,
                &postings_ref,
                s3v_index::Encoding::ExRaBitQ4,
                Some(s3v_query::snapshot::CandidateDecodeBudget {
                    shared: Arc::clone(&cpu),
                    wait: std::time::Duration::ZERO,
                    query_gate: None,
                }),
            )
            .await
        {
            Ok(_) => panic!("expected zero-wait saturated decode to fail with capacity"),
            Err(err) => err,
        };
        drop(held);
        assert!(
            matches!(err, QueryError::Capacity(ref msg) if msg == "candidate decode CPU operations"),
            "unexpected error: {err:?}"
        );

        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(rendered.contains(
            "s3search_cpu_permit_events_total{outcome=\"immediate\",stage=\"candidate_decode\"} 1\n"
        ));
        assert!(rendered.contains(
            "s3search_cpu_permit_events_total{outcome=\"zero_wait_rejected\",stage=\"candidate_decode\"} 1\n"
        ));

        // Prove `read_permit` is released BEFORE waiting on a saturated `candidate_decode` CPU permit.
        let read_sem = tokio::sync::Semaphore::new(1);
        let held_cpu = Arc::clone(&cpu).try_acquire_owned().unwrap();
        let read_permit = read_sem.acquire().await.unwrap();
        let mut fut = std::pin::pin!(view.read_candidate_batch_with_cpu_and_read_permit(
            read_ref,
            &postings_ref,
            s3v_index::Encoding::ExRaBitQ4,
            Some(s3v_query::snapshot::CandidateDecodeBudget {
                shared: Arc::clone(&cpu),
                wait: std::time::Duration::from_secs(2),
                query_gate: None,
            }),
            Some(read_permit),
        ));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut fut,)
                .await
                .is_err(),
            "decode should still be waiting on saturated CPU permit"
        );
        assert_eq!(
            read_sem.available_permits(),
            1,
            "centroid_reads permit must be released before waiting on candidate_decode CPU permit"
        );
        drop(held_cpu);
        let batch_after = fut.await.unwrap();
        assert_eq!(batch_after.frames(0).unwrap().len(), 1);
    }
}
