//! Format 16 tree-structured checkpoint manifests and chunked metadata directories.
use super::{
    Checkpoint, LexicalCheckpointPack, MAX_BATCH_BYTES, centroid_blocks, checked_reference,
    corrupt, decode, fetch_refs_bounded, validate_file_refs, validate_lexical_pack,
};
use crate::{
    Error, Result,
    model::{IndexId, IndexSchema, ObjectRef},
    query::{
        self,
        snapshot::{SharedWalBatchBudget, WalBatchReservation},
    },
    storage::BlobStore,
};
use bytes::Bytes;
use futures::stream::{FuturesUnordered, StreamExt};
use s3v_format::{
    checkpoint::RecordPageRange,
    layout::{
        MAX_CENTROID_DIR_CHUNKS, MAX_LEXICAL_PACK_SHARDS, MAX_RECORD_DIR_CHUNKS,
        MAX_TREE_CANONICAL_BYTES, MAX_TREE_PACKED_RECORD_PAGES,
    },
};
use serde::{Deserialize, Serialize};

pub(crate) const TREE_MANIFEST_VERSION: u32 = 16;
const TREE_DIR_UPLOAD_WIDTH: usize = 4;
const TREE_DIR_FETCH_WINDOW: usize = 4;
const TARGET_DIR_CHUNK_JSON_BYTES: usize = 768 * 1024;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RecordDirChunkRef {
    pub(super) object: ObjectRef,
    pub(super) page_count: usize,
    pub(super) first_key: String,
    pub(super) last_key: String,
    pub(super) plaintext_bytes: u64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RecordDirChunk {
    pub(super) pages: Vec<ObjectRef>,
    pub(super) ranges: Vec<RecordPageRange>,
    pub(super) watermarks: Vec<u64>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CentroidDirChunk {
    pub(super) clusters: Vec<centroid_blocks::Cluster>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LexicalShardPack {
    pub(super) shard: usize,
    pub(super) pack: LexicalCheckpointPack,
}

pub(super) fn validate_root_shape(
    checkpoint: &Checkpoint,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    prefix: &str,
) -> Result<()> {
    if checkpoint.format_version != TREE_MANIFEST_VERSION
        || checkpoint.index != *id
        || checkpoint.schema != *schema
        || checkpoint.indexed_through != cursor
    {
        return Err(corrupt("tree manifest identity/schema/watermark mismatch"));
    }
    if !checkpoint.records_pages.is_empty()
        || checkpoint.record_page_ranges.is_some()
        || checkpoint.page_watermarks.is_some()
        || !checkpoint.text_files.is_empty()
        || checkpoint.lexical_pack.is_some()
        || (checkpoint.centroid_directory.is_some() && checkpoint.centroids.is_some())
        || (checkpoint.hierarchical_ivf.is_some()
            && (checkpoint.scaled_flat.is_some()
                || checkpoint.centroids.is_some()
                || checkpoint.centroid_directory.is_some()))
        || (checkpoint.scaled_flat.is_some()
            && checkpoint.centroid_directory.is_none()
            && checkpoint.centroids.is_none())
    {
        return Err(corrupt("tree manifest root structure invalid"));
    }
    if let Some(dir) = &checkpoint.hierarchical_ivf {
        dir.validate(
            id,
            schema,
            cursor,
            prefix,
            checkpoint.delta_segments.is_some() || !dir.l1_partition_watermarks.is_empty(),
        )?;
        // Incremental rewrites regenerate l0_filter_hints at the current checkpoint prefix;
        // only delta-segment checkpoints may reuse an unchanged directory's prior sidecar.
        if checkpoint.delta_segments.is_none()
            && let Some(hints_ref) = &dir.l0_filter_hints
            && hints_ref.key.strip_suffix("/l0-filter-hints") != Some(prefix)
        {
            return Err(corrupt("hierarchical L0 filter hints prefix mismatch"));
        }
    } else if checkpoint.delta_segments.is_some() {
        return Err(corrupt("delta_segments require hierarchical_ivf"));
    }
    if let Some(deltas) = &checkpoint.delta_segments {
        super::delta_segments::validate_delta_segments(id, cursor, deltas)?;
    }

    let Some(record_dir) = &checkpoint.record_directory else {
        return Err(corrupt("tree manifest missing record_directory"));
    };
    if record_dir.len() > MAX_RECORD_DIR_CHUNKS {
        return Err(corrupt("tree record_directory chunk limit exceeded"));
    }

    let expected_tenant_prefix =
        format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
    let record_dir_prefix = if checkpoint.delta_segments.is_some() {
        record_dir
            .first()
            .and_then(|first| first.object.key.rsplit_once("/record-dir/").map(|(p, _)| p))
            .unwrap_or(prefix)
    } else {
        prefix
    };
    if !record_dir_prefix.starts_with(&expected_tenant_prefix)
        || (record_dir_prefix != prefix
            && (checkpoint.delta_segments.is_none()
                || record_dir
                    .first()
                    .is_none_or(|first| crate::storage::deletion_path(id, &first.object).is_err())))
    {
        return Err(corrupt("tree record_directory prefix invalid"));
    }

    let mut prev_last: Option<&str> = None;
    let mut total_pages: usize = 0;
    let mut total_bytes: u64 = 0;
    for (chunk_idx, entry) in record_dir.iter().enumerate() {
        checked_reference(
            &entry.object,
            &format!("{record_dir_prefix}/record-dir/{chunk_idx}"),
        )?;
        if entry.page_count == 0
            || entry.page_count > MAX_TREE_PACKED_RECORD_PAGES
            || query::validate_key(&entry.first_key).is_err()
            || query::validate_key(&entry.last_key).is_err()
            || entry.first_key > entry.last_key
            || prev_last.is_some_and(|last| last >= entry.first_key.as_str())
            || entry.plaintext_bytes == 0
            || entry.plaintext_bytes > entry.page_count as u64 * MAX_BATCH_BYTES as u64
        {
            return Err(corrupt("invalid tree record_directory chunk entry"));
        }
        total_pages = total_pages
            .checked_add(entry.page_count)
            .ok_or_else(|| corrupt("tree record page count overflow"))?;
        total_bytes = total_bytes
            .checked_add(entry.plaintext_bytes)
            .ok_or_else(|| corrupt("tree canonical byte count overflow"))?;
        prev_last = Some(&entry.last_key);
    }
    if total_pages > MAX_TREE_PACKED_RECORD_PAGES || total_bytes > MAX_TREE_CANONICAL_BYTES {
        return Err(corrupt("tree manifest record bounds exceeded"));
    }

    if let Some(centroid_dir) = &checkpoint.centroid_directory {
        if centroid_dir.len() > MAX_CENTROID_DIR_CHUNKS {
            return Err(corrupt("tree centroid_directory chunk limit exceeded"));
        }
        for (chunk_idx, reference) in centroid_dir.iter().enumerate() {
            checked_reference(reference, &format!("{prefix}/centroid-dir/{chunk_idx}"))?;
        }
    }

    if let Some(packs) = &checkpoint.lexical_packs {
        if packs.is_empty() || packs.len() > MAX_LEXICAL_PACK_SHARDS {
            return Err(corrupt("tree manifest lexical_packs bounds invalid"));
        }
        for (idx, entry) in packs.iter().enumerate() {
            if entry.shard != idx {
                return Err(corrupt("tree manifest lexical shard ordinal mismatch"));
            }
            validate_lexical_pack(
                &entry.pack,
                prefix,
                &format!("lexical/packs/{}", entry.shard),
            )?;
        }
    } else {
        validate_file_refs(&checkpoint.text_files, prefix, "text")?;
    }

    Ok(())
}

pub(super) async fn hydrate_checkpoint(
    store: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
) -> Result<()> {
    hydrate_checkpoint_with_options(store, checkpoint, true).await
}

pub(super) async fn hydrate_checkpoint_records_only(
    store: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
) -> Result<()> {
    hydrate_checkpoint_with_options(store, checkpoint, false).await
}

pub(super) async fn hydrate_checkpoint_budgeted(
    store: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
    hydrate_centroids: bool,
    wal_budget: &SharedWalBatchBudget,
) -> Result<WalBatchReservation> {
    let record_refs = checkpoint
        .record_directory
        .as_ref()
        .ok_or_else(|| corrupt("tree manifest missing record_directory"))?;
    let total_pages: usize = record_refs
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.page_count))
        .ok_or_else(|| corrupt("tree manifest record page count overflow"))?;
    let mut retained_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut retained_bytes = 0_u64;

    let initial_table_bytes = (total_pages as u64).saturating_mul(
        (size_of::<ObjectRef>() + size_of::<RecordPageRange>() + size_of::<u64>()) as u64,
    );
    super::adjust_wal_reservation(
        wal_budget,
        &mut retained_res,
        &mut retained_bytes,
        initial_table_bytes,
    )?;
    let mut pages = Vec::with_capacity(total_pages);
    let mut ranges = Vec::with_capacity(total_pages);
    let mut watermarks = Vec::with_capacity(total_pages);

    let max_window_bytes =
        ((wal_budget.capacity_bytes() as u64) / 4).clamp(1, MAX_BATCH_BYTES as u64);
    let mut cursor = 0usize;
    while cursor < record_refs.len() {
        let mut window_end = cursor + 1;
        let mut window_declared = record_refs[cursor].object.bytes;
        while window_end < record_refs.len() && (window_end - cursor) < TREE_DIR_FETCH_WINDOW {
            let next_bytes = record_refs[window_end].object.bytes;
            if window_declared.saturating_add(next_bytes) > max_window_bytes {
                break;
            }
            window_declared = window_declared.saturating_add(next_bytes);
            window_end += 1;
        }
        let window = &record_refs[cursor..window_end];
        let mut window_res = wal_budget
            .try_reserve_bytes(window_declared)
            .map_err(Error::from)?;
        let tasks: Vec<(usize, usize, &ObjectRef)> = window
            .iter()
            .enumerate()
            .map(|(idx, entry)| (0usize, idx, &entry.object))
            .collect();
        let mut payloads: Vec<Option<Bytes>> = vec![None; window.len()];
        for (_, idx, payload) in fetch_refs_bounded(store, tasks).await? {
            payloads[idx] = Some(payload);
        }
        for (entry, maybe_payload) in window.iter().zip(payloads) {
            let payload = maybe_payload.ok_or_else(|| corrupt("missing record directory chunk"))?;
            let actual_len = payload.len() as u64;
            if actual_len > entry.object.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - entry.object.bytes)
                    .map_err(Error::from)?;
                window_res.absorb(extra);
            }
            let decode_res = wal_budget
                .try_reserve_bytes(actual_len.saturating_mul(8))
                .map_err(Error::from)?;
            let chunk: RecordDirChunk = decode(&payload)?;
            drop(payload);
            if chunk.pages.len() != entry.page_count
                || chunk.ranges.len() != entry.page_count
                || chunk.watermarks.len() != entry.page_count
            {
                return Err(corrupt("record directory chunk count mismatch"));
            }
            let first = chunk
                .ranges
                .first()
                .map(RecordPageRange::first)
                .ok_or_else(|| corrupt("empty record directory chunk"))?;
            let last = chunk
                .ranges
                .last()
                .map(RecordPageRange::last)
                .ok_or_else(|| corrupt("empty record directory chunk"))?;
            let sum: u64 = chunk
                .ranges
                .iter()
                .try_fold(0_u64, |acc, r| acc.checked_add(r.plaintext_bytes()))
                .ok_or_else(|| corrupt("record directory plaintext byte sum overflow"))?;
            if first != entry.first_key || last != entry.last_key || sum != entry.plaintext_bytes {
                return Err(corrupt("record directory chunk summary mismatch"));
            }
            let added_heap: u64 = chunk
                .pages
                .iter()
                .map(super::object_ref_heap_bytes)
                .sum::<u64>()
                .saturating_add(
                    chunk
                        .ranges
                        .iter()
                        .map(super::record_page_range_heap_bytes)
                        .sum::<u64>(),
                );
            let next_retained = retained_bytes.saturating_add(added_heap);
            super::adjust_wal_reservation(
                wal_budget,
                &mut retained_res,
                &mut retained_bytes,
                next_retained,
            )?;
            pages.extend(chunk.pages);
            ranges.extend(chunk.ranges);
            watermarks.extend(chunk.watermarks);
            drop(decode_res);
        }
        drop(window_res);
        cursor = window_end;
    }

    checkpoint.records_pages = pages;
    checkpoint.record_page_ranges = Some(ranges);
    checkpoint.page_watermarks = Some(watermarks);

    if hydrate_centroids && let Some(centroid_refs) = checkpoint.centroid_directory.as_ref() {
        let mut clusters: Vec<centroid_blocks::Cluster> = Vec::new();
        let mut c_cursor = 0usize;
        while c_cursor < centroid_refs.len() {
            let mut window_end = c_cursor + 1;
            let mut window_declared = centroid_refs[c_cursor].bytes;
            while window_end < centroid_refs.len()
                && (window_end - c_cursor) < TREE_DIR_FETCH_WINDOW
            {
                let next_bytes = centroid_refs[window_end].bytes;
                if window_declared.saturating_add(next_bytes) > max_window_bytes {
                    break;
                }
                window_declared = window_declared.saturating_add(next_bytes);
                window_end += 1;
            }
            let window = &centroid_refs[c_cursor..window_end];
            let mut window_res = wal_budget
                .try_reserve_bytes(window_declared)
                .map_err(Error::from)?;
            let tasks: Vec<(usize, usize, &ObjectRef)> = window
                .iter()
                .enumerate()
                .map(|(idx, reference)| (1usize, idx, reference))
                .collect();
            let mut payloads: Vec<Option<Bytes>> = vec![None; window.len()];
            for (_, idx, payload) in fetch_refs_bounded(store, tasks).await? {
                payloads[idx] = Some(payload);
            }
            for (reference, maybe_payload) in window.iter().zip(payloads) {
                let payload =
                    maybe_payload.ok_or_else(|| corrupt("missing centroid directory chunk"))?;
                let actual_len = payload.len() as u64;
                if actual_len > reference.bytes {
                    let extra = wal_budget
                        .try_reserve_bytes(actual_len - reference.bytes)
                        .map_err(Error::from)?;
                    window_res.absorb(extra);
                }
                let decode_res = wal_budget
                    .try_reserve_bytes(actual_len.saturating_mul(8))
                    .map_err(Error::from)?;
                let chunk: CentroidDirChunk = decode(&payload)?;
                drop(payload);
                if chunk.clusters.is_empty() {
                    return Err(corrupt("empty centroid directory chunk"));
                }
                let old_cap = clusters.capacity();
                let needed_len = clusters.len().saturating_add(chunk.clusters.len());
                let next_outer_cap = if needed_len > old_cap {
                    needed_len.max(old_cap.saturating_mul(2))
                } else {
                    old_cap
                };
                let outer_delta = (next_outer_cap.saturating_sub(old_cap) as u64)
                    .saturating_mul(size_of::<centroid_blocks::Cluster>() as u64);
                let clusters_bytes: u64 = chunk
                    .clusters
                    .iter()
                    .map(super::cluster_retained_bytes)
                    .sum();
                let next_retained = retained_bytes
                    .saturating_add(outer_delta)
                    .saturating_add(clusters_bytes);
                super::adjust_wal_reservation(
                    wal_budget,
                    &mut retained_res,
                    &mut retained_bytes,
                    next_retained,
                )?;
                if next_outer_cap > old_cap {
                    clusters.reserve_exact(next_outer_cap - clusters.len());
                }
                clusters.extend(chunk.clusters);
                drop(decode_res);
            }
            drop(window_res);
            c_cursor = window_end;
        }
        checkpoint.centroids = Some(clusters);
    }

    Ok(retained_res)
}

async fn hydrate_checkpoint_with_options(
    store: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
    hydrate_centroids: bool,
) -> Result<()> {
    let record_refs = checkpoint
        .record_directory
        .as_ref()
        .ok_or_else(|| corrupt("tree manifest missing record_directory"))?;
    let centroid_refs = if hydrate_centroids {
        checkpoint.centroid_directory.as_deref().unwrap_or(&[])
    } else {
        &[]
    };

    let mut tasks = Vec::with_capacity(record_refs.len() + centroid_refs.len());
    for (idx, entry) in record_refs.iter().enumerate() {
        tasks.push((0usize, idx, &entry.object));
    }
    for (idx, reference) in centroid_refs.iter().enumerate() {
        tasks.push((1usize, idx, reference));
    }

    let mut record_payloads: Vec<Option<Bytes>> = vec![None; record_refs.len()];
    let mut centroid_payloads: Vec<Option<Bytes>> = vec![None; centroid_refs.len()];
    for (kind, idx, payload) in fetch_refs_bounded(store, tasks).await? {
        if kind == 0 {
            record_payloads[idx] = Some(payload);
        } else {
            centroid_payloads[idx] = Some(payload);
        }
    }

    let total_pages: usize = record_refs.iter().map(|r| r.page_count).sum();
    let mut pages = Vec::with_capacity(total_pages);
    let mut ranges = Vec::with_capacity(total_pages);
    let mut watermarks = Vec::with_capacity(total_pages);

    for (entry, maybe_payload) in record_refs.iter().zip(record_payloads) {
        let payload = maybe_payload.ok_or_else(|| corrupt("missing record directory chunk"))?;
        let chunk: RecordDirChunk = decode(&payload)?;
        if chunk.pages.len() != entry.page_count
            || chunk.ranges.len() != entry.page_count
            || chunk.watermarks.len() != entry.page_count
        {
            return Err(corrupt("record directory chunk count mismatch"));
        }
        let first = chunk
            .ranges
            .first()
            .map(RecordPageRange::first)
            .ok_or_else(|| corrupt("empty record directory chunk"))?;
        let last = chunk
            .ranges
            .last()
            .map(RecordPageRange::last)
            .ok_or_else(|| corrupt("empty record directory chunk"))?;
        let sum: u64 = chunk
            .ranges
            .iter()
            .try_fold(0_u64, |acc, r| acc.checked_add(r.plaintext_bytes()))
            .ok_or_else(|| corrupt("record directory plaintext byte sum overflow"))?;
        if first != entry.first_key || last != entry.last_key || sum != entry.plaintext_bytes {
            return Err(corrupt("record directory chunk summary mismatch"));
        }
        pages.extend(chunk.pages);
        ranges.extend(chunk.ranges);
        watermarks.extend(chunk.watermarks);
    }

    checkpoint.records_pages = pages;
    checkpoint.record_page_ranges = Some(ranges);
    checkpoint.page_watermarks = Some(watermarks);

    if hydrate_centroids && checkpoint.centroid_directory.is_some() {
        let mut clusters = Vec::new();
        for maybe_payload in centroid_payloads {
            let payload =
                maybe_payload.ok_or_else(|| corrupt("missing centroid directory chunk"))?;
            let chunk: CentroidDirChunk = decode(&payload)?;
            if chunk.clusters.is_empty() {
                return Err(corrupt("empty centroid directory chunk"));
            }
            clusters.extend(chunk.clusters);
        }
        checkpoint.centroids = Some(clusters);
    }

    Ok(())
}

fn estimate_range_json_bytes(range: &RecordPageRange) -> usize {
    240 + range.filter_bits().map_or(0, |_| 2304)
}

fn estimate_cluster_json_bytes(cluster: &centroid_blocks::Cluster) -> usize {
    256 + cluster.center.len() * 12
        + (cluster.pages.len() + cluster.rerank_pages.len()) * 160
        + cluster
            .filter_terms
            .as_ref()
            .map_or(0, |terms| terms.len() * 32)
        + cluster
            .filter_hints
            .as_ref()
            .map_or(0, |hints| hints.fields.len() * 64)
}

fn build_record_dir_chunks(
    pages: &[ObjectRef],
    ranges: &[RecordPageRange],
    watermarks: &[u64],
) -> Result<Vec<(RecordDirChunk, Bytes)>> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < pages.len() {
        let mut est = 64usize;
        let mut end = start;
        while end < pages.len() {
            let item_est = estimate_range_json_bytes(&ranges[end]);
            if end > start && est + item_est > TARGET_DIR_CHUNK_JSON_BYTES {
                break;
            }
            est += item_est;
            end += 1;
        }
        loop {
            let chunk = RecordDirChunk {
                pages: pages[start..end].to_vec(),
                ranges: ranges[start..end].to_vec(),
                watermarks: watermarks[start..end].to_vec(),
            };
            let encoded = serde_json::to_vec(&chunk)?;
            if encoded.len() <= MAX_BATCH_BYTES {
                chunks.push((chunk, Bytes::from(encoded)));
                start = end;
                break;
            }
            if end - start <= 1 {
                return Err(Error::Capacity(
                    "single record directory entry exceeds 1 MiB".into(),
                ));
            }
            end = start + (end - start) / 2;
        }
    }
    Ok(chunks)
}

fn build_centroid_dir_chunks(clusters: &[centroid_blocks::Cluster]) -> Result<Vec<Bytes>> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < clusters.len() {
        let mut est = 64usize;
        let mut end = start;
        while end < clusters.len() {
            let item_est = estimate_cluster_json_bytes(&clusters[end]);
            if end > start && est + item_est > TARGET_DIR_CHUNK_JSON_BYTES {
                break;
            }
            est += item_est;
            end += 1;
        }
        loop {
            let chunk = CentroidDirChunk {
                clusters: clusters[start..end].to_vec(),
            };
            let encoded = serde_json::to_vec(&chunk)?;
            if encoded.len() <= MAX_BATCH_BYTES {
                chunks.push(Bytes::from(encoded));
                start = end;
                break;
            }
            if end - start <= 1 {
                return Err(Error::Capacity(
                    "single centroid cluster entry exceeds 1 MiB".into(),
                ));
            }
            end = start + (end - start) / 2;
        }
    }
    Ok(chunks)
}

/// Spill record and centroid arrays out of a Format 16 checkpoint into bounded directory chunks.
pub(super) async fn emit_tree_directory_chunks(
    store: &dyn BlobStore,
    prefix: &str,
    checkpoint: &mut Checkpoint,
) -> Result<()> {
    let pages = std::mem::take(&mut checkpoint.records_pages);
    let mut ranges = checkpoint
        .record_page_ranges
        .take()
        .ok_or_else(|| corrupt("tree checkpoint missing record_page_ranges"))?;
    let watermarks = checkpoint
        .page_watermarks
        .take()
        .ok_or_else(|| corrupt("tree checkpoint missing page_watermarks"))?;
    if pages.len() != ranges.len() || pages.len() != watermarks.len() {
        return Err(corrupt("tree checkpoint page array mismatch"));
    }

    let mut record_chunks = build_record_dir_chunks(&pages, &ranges, &watermarks)?;
    if record_chunks.len() > MAX_RECORD_DIR_CHUNKS {
        for range in &mut ranges {
            range.set_filter_bits(None);
        }
        record_chunks = build_record_dir_chunks(&pages, &ranges, &watermarks)?;
    }
    if record_chunks.len() > MAX_RECORD_DIR_CHUNKS {
        return Err(Error::Capacity(
            "tree record directory exceeds chunk limit".into(),
        ));
    }

    let mut centroid_payloads: Option<Vec<Bytes>> = None;
    let had_centroids = checkpoint.centroids.is_some();
    if let Some(mut clusters) = checkpoint.centroids.take() {
        let mut chunks = build_centroid_dir_chunks(&clusters)?;
        if chunks.len() > MAX_CENTROID_DIR_CHUNKS {
            for cluster in &mut clusters {
                cluster.filter_hints = None;
            }
            chunks = build_centroid_dir_chunks(&clusters)?;
        }
        if chunks.len() > MAX_CENTROID_DIR_CHUNKS {
            return Err(Error::Capacity(
                "tree centroid directory exceeds chunk limit".into(),
            ));
        }
        centroid_payloads = Some(chunks);
    }

    enum DirUploadKind {
        Record(usize),
        Centroid(usize),
    }

    let mut upload_tasks =
        Vec::with_capacity(record_chunks.len() + centroid_payloads.as_ref().map_or(0, Vec::len));
    let mut record_meta = Vec::with_capacity(record_chunks.len());
    for (idx, (chunk, encoded)) in record_chunks.into_iter().enumerate() {
        let first_key = chunk
            .ranges
            .first()
            .expect("non-empty chunk")
            .first()
            .to_owned();
        let last_key = chunk
            .ranges
            .last()
            .expect("non-empty chunk")
            .last()
            .to_owned();
        let plaintext_bytes = chunk
            .ranges
            .iter()
            .map(RecordPageRange::plaintext_bytes)
            .sum();
        record_meta.push((chunk.pages.len(), first_key, last_key, plaintext_bytes));
        upload_tasks.push((
            DirUploadKind::Record(idx),
            format!("{prefix}/record-dir/{idx}"),
            encoded,
        ));
    }

    let centroid_count = centroid_payloads.as_ref().map_or(0, Vec::len);
    if let Some(chunks) = centroid_payloads {
        for (idx, encoded) in chunks.into_iter().enumerate() {
            upload_tasks.push((
                DirUploadKind::Centroid(idx),
                format!("{prefix}/centroid-dir/{idx}"),
                encoded,
            ));
        }
    }

    let mut uploaded_records: Vec<Option<ObjectRef>> = vec![None; record_meta.len()];
    let mut uploaded_centroids: Vec<Option<ObjectRef>> = vec![None; centroid_count];
    let mut in_flight = FuturesUnordered::new();
    for (kind, key, payload) in upload_tasks {
        if in_flight.len() >= TREE_DIR_UPLOAD_WIDTH {
            let (done_kind, reference) = in_flight
                .next()
                .await
                .expect("bounded directory upload queue non-empty")?;
            match done_kind {
                DirUploadKind::Record(idx) => uploaded_records[idx] = Some(reference),
                DirUploadKind::Centroid(idx) => uploaded_centroids[idx] = Some(reference),
            }
        }
        in_flight.push(async move {
            let reference = store.put(&key, payload).await?;
            checked_reference(&reference, &key)?;
            Ok::<_, Error>((kind, reference))
        });
    }
    while let Some(done) = in_flight.next().await {
        let (done_kind, reference) = done?;
        match done_kind {
            DirUploadKind::Record(idx) => uploaded_records[idx] = Some(reference),
            DirUploadKind::Centroid(idx) => uploaded_centroids[idx] = Some(reference),
        }
    }

    let mut record_directory = Vec::with_capacity(record_meta.len());
    for ((page_count, first_key, last_key, plaintext_bytes), slot) in
        record_meta.into_iter().zip(uploaded_records)
    {
        let object = slot.ok_or_else(|| Error::Dependency("missing record-dir upload".into()))?;
        record_directory.push(RecordDirChunkRef {
            object,
            page_count,
            first_key,
            last_key,
            plaintext_bytes,
        });
    }
    checkpoint.record_directory = Some(record_directory);

    if !uploaded_centroids.is_empty() {
        let refs = uploaded_centroids
            .into_iter()
            .map(|slot| slot.ok_or_else(|| Error::Dependency("missing centroid-dir upload".into())))
            .collect::<Result<Vec<_>>>()?;
        checkpoint.centroid_directory = Some(refs);
    } else if had_centroids {
        checkpoint.centroid_directory = Some(Vec::new());
    }

    Ok(())
}
