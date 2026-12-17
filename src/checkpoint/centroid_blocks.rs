use super::*;
use s3v_query::snapshot::{
    CachedColumnarRerankIndex, ColumnarRerankIndexCache, CompactPageKind, CompactPageRecords,
    CompactWorkspaceReservation, SelectedRerankCandidate, SelectedRerankRequest,
    SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
};

pub(super) const MANIFEST_VERSION: u32 = 3;
pub(crate) const MAX_PAGES: usize = s3v_format::layout::MAX_CENTROID_PAGES;
pub(crate) const MAX_BYTES: u64 = s3v_format::layout::MAX_CENTROID_BYTES;
pub(super) const RERANK_BLOCK_BYTES: usize = 128 * 1024;
pub(super) const SCALED_RERANK_BLOCK_BYTES: usize = s3v_format::layout::MAX_BATCH_BYTES;
const COLUMNAR_RERANK_PREFIX_PROBE_BYTES: u64 = 64 * 1024;
pub(super) const DIRECT_ORDINAL_FULL_GET_THRESHOLD: u64 = 64 * 1024;
const SMALL_RERANK_FULL_GET_THRESHOLD: u64 = 256 * 1024;

fn max_rerank_block_bytes(reference: &ObjectRef) -> usize {
    if reference.key.contains("/scaled-rerank/")
        || reference.key.contains("/l1-rerank/")
        || reference.key.contains("/l1-postings/")
    {
        SCALED_RERANK_BLOCK_BYTES
    } else {
        RERANK_BLOCK_BYTES
    }
}

pub(crate) use s3v_index::centroid_blocks::Cluster;
use s3v_index::centroid_blocks::{MAX_FILTER_TERMS, PlannedCluster};
pub(super) use s3v_index::centroid_blocks::{PlannedClusters, summarize, summarize_hints};

pub(super) fn eligible(schema: &IndexSchema, record_count: usize) -> bool {
    s3v_index::centroid_blocks::eligible(schema, record_count)
}

pub(super) fn eligible_for_compact(
    schema: &IndexSchema,
    record_count: usize,
    encoding: CompactEncoding,
) -> bool {
    s3v_index::centroid_blocks::eligible_for_compact(schema, record_count, encoding)
}

pub(super) fn plan(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<Option<PlannedClusters>> {
    s3v_index::centroid_blocks::plan(id, schema, cursor, records).map_err(Error::from)
}

pub(super) fn plan_packed(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<Option<PlannedClusters>> {
    s3v_index::centroid_blocks::plan_packed(id, schema, cursor, records).map_err(Error::from)
}

fn canonical_ordinal(checkpoint: &Checkpoint, key: &str) -> Option<u32> {
    let ranges = checkpoint.record_page_ranges.as_ref()?;
    let ordinal = ranges.partition_point(|range| range.last() < key);
    (ranges.get(ordinal)?.first() <= key).then_some(ordinal as u32)
}

pub(super) fn plan_compact(
    checkpoint: &Checkpoint,
    encoding: CompactEncoding,
    local_rerank: bool,
    packed_candidates: bool,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<Option<PlannedClusters>> {
    let schema = &checkpoint.schema;
    if !encoding.supported(schema) || !eligible_for_compact(schema, records.len(), encoding) {
        return Ok(None);
    }
    let index = s3v_index::Centroids::build(schema, records)?;
    let (centers, keys) = index.into_parts();
    let mut clusters = Vec::new();
    let mut page_count = 0;
    let mut rerank_count = 0;
    for (center, keys) in centers.into_iter().zip(keys) {
        if keys.is_empty() {
            continue;
        }
        let rerank = if local_rerank {
            match packed_vectors::encode_pages_with_limit(
                &checkpoint.index,
                schema,
                checkpoint.indexed_through,
                keys.iter().map(|key| &records[key]),
                RERANK_BLOCK_BYTES,
            ) {
                Ok(blocks) => blocks,
                Err(Error::Capacity(_)) => return Ok(None),
                Err(error) => return Err(error),
            }
        } else {
            Vec::new()
        };
        rerank_count += rerank.len();
        if rerank_count > MAX_PACKED_CENTROID_PAGES {
            return Ok(None);
        }
        let mut pages = Vec::new();
        let rows_per_page = if packed_candidates {
            encoding.max_bundled_page_rows(schema.dimension)
        } else {
            encoding.max_page_rows(schema.dimension)
        };
        for chunk in keys.chunks(rows_per_page) {
            let rows = chunk
                .iter()
                .map(|key| {
                    let ordinal = if local_rerank {
                        let ordinal =
                            rerank.partition_point(|(_, range)| range.last() < key.as_str());
                        rerank
                            .get(ordinal)
                            .filter(|(_, range)| range.first() <= key.as_str())
                            .map(|_| ordinal as u32)
                    } else {
                        canonical_ordinal(checkpoint, key)
                    };
                    ordinal
                        .map(|ordinal| (ordinal, &records[key]))
                        .ok_or_else(|| corrupt("missing compact rerank page"))
                })
                .collect::<Result<Vec<_>>>()?;
            pages.push(compact_candidates::encode_with_metric(
                encoding,
                schema.metric,
                &center,
                schema.dimension,
                rows,
            )?);
        }
        page_count += pages.len();
        if page_count > MAX_PACKED_CENTROID_PAGES
            || (local_rerank
                && 1 + checkpoint.records_pages.len() + page_count + rerank_count
                    > crate::lifecycle::MAX_RETIREMENT_OBJECTS)
        {
            return Ok(None);
        }
        let cluster_records = keys.iter().map(|key| &records[key]);
        clusters.push(PlannedCluster {
            center,
            pages,
            rerank_pages: rerank.into_iter().map(|(page, _)| page).collect(),
            filter_terms: summarize(cluster_records.clone()),
            filter_hints: Some(summarize_hints(cluster_records)),
        });
    }
    Ok(Some(clusters))
}

pub(super) async fn verify_compact(
    store: &dyn BlobStore,
    checkpoint: &Checkpoint,
    clusters: &[Cluster],
    encoding: CompactEncoding,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    let dimension = checkpoint.schema.dimension;
    for (cluster_index, cluster) in clusters.iter().enumerate() {
        let mut local = BTreeMap::new();
        for (ordinal, reference) in cluster.rerank_pages.iter().enumerate() {
            for record in read_rerank_page(
                store,
                &checkpoint.index,
                &checkpoint.schema,
                checkpoint.indexed_through,
                reference,
            )
            .await?
            {
                let key = &record.document.key;
                if records.get(key) != Some(&record)
                    || local.insert(key.clone(), ordinal as u32).is_some()
                {
                    return Err(corrupt("rerank records disagree with canonical checkpoint"));
                }
            }
        }
        for reference in &cluster.pages {
            let payload = store.get(reference).await?;
            let pages = if is_candidate_bundle(reference) {
                let frames = candidate_bundles::decode(&payload)?;
                let members: BTreeSet<_> = frames.iter().map(|(member, _)| *member).collect();
                let expected: BTreeSet<_> = clusters
                    .iter()
                    .enumerate()
                    .filter(|(_, cluster)| cluster.pages.contains(reference))
                    .map(|(index, _)| index)
                    .collect();
                if members != expected {
                    return Err(corrupt("candidate bundle membership mismatch"));
                }
                frames
                    .into_iter()
                    .filter(|(member, _)| *member == cluster_index)
                    .map(|(_, page)| page)
                    .collect()
            } else {
                vec![payload.as_ref()]
            };
            for payload in pages {
                let page = compact_candidates::decode(payload, encoding, dimension)?;
                let mut rows = Vec::new();
                for (ordinal, sequence, key) in page.rows() {
                    let record = records
                        .get(key)
                        .filter(|record| record.sequence == sequence)
                        .filter(|_| {
                            if cluster.rerank_pages.is_empty() {
                                canonical_ordinal(checkpoint, key) == Some(ordinal)
                            } else {
                                local.remove(key) == Some(ordinal)
                            }
                        })
                        .filter(|_| seen.insert(key.to_owned()))
                        .ok_or_else(|| corrupt("invalid compact candidate identity"))?;
                    rows.push((ordinal, record));
                }
                if compact_candidates::encode_with_metric(
                    encoding,
                    checkpoint.schema.metric,
                    &cluster.center,
                    dimension,
                    rows,
                )? != payload
                {
                    return Err(corrupt("compact codes disagree with canonical checkpoint"));
                }
            }
        }
        if !local.is_empty() {
            return Err(corrupt("unreferenced rerank records"));
        }
    }
    if seen.len() != records.len() {
        return Err(corrupt("incomplete compact candidate coverage"));
    }
    Ok(())
}

pub(crate) fn is_candidate_bundle(reference: &ObjectRef) -> bool {
    reference.key.rsplit('/').nth(1) == Some("candidate-bundles")
}

pub(super) async fn upload(
    store: &dyn BlobStore,
    prefix: &str,
    kind: &str,
    encoding: Option<CompactEncoding>,
    bundle_profile: Option<BundleProfile>,
    mut clusters: PlannedClusters,
) -> Result<Vec<Cluster>> {
    #[cfg(test)]
    if encoding.is_none()
        && bundle_profile.is_none()
        && SHARED_POSTING_UPLOAD_WINDOW
            .try_with(|enabled| *enabled)
            .unwrap_or(false)
        && clusters.iter().all(|c| c.rerank_pages.is_empty())
    {
        return upload_across_clusters(store, prefix, kind, clusters).await;
    }
    let bundles = if let Some(profile) = bundle_profile {
        candidate_bundles::pack(&mut clusters, profile)
    } else {
        Vec::new()
    };
    let mut entries = Vec::with_capacity(clusters.len());
    for (cluster, block) in clusters.into_iter().enumerate() {
        let pages = upload_pages(store, &format!("{prefix}/{kind}/{cluster}"), block.pages).await?;
        let rerank_pages = upload_pages(
            store,
            &format!("{prefix}/centroid-rerank/{cluster}"),
            block.rerank_pages,
        )
        .await?;
        entries.push(Cluster {
            center: block.center,
            pages,
            rerank_pages,
            encoding,
            filter_terms: block.filter_terms,
            filter_hints: block.filter_hints,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
    }
    let (payloads, members): (Vec<_>, Vec<_>) = bundles
        .into_iter()
        .map(|bundle| bundle.into_parts())
        .unzip();
    let references = upload_pages(store, &format!("{prefix}/candidate-bundles"), payloads).await?;
    for (reference, members) in references.into_iter().zip(members) {
        for member in members {
            entries[member].pages.push(reference.clone());
        }
    }
    Ok(entries)
}

const POSTING_UPLOAD_WIDTH: usize = 4;

#[cfg(test)]
async fn upload_across_clusters(
    store: &dyn BlobStore,
    prefix: &str,
    kind: &str,
    mut clusters: PlannedClusters,
) -> Result<Vec<Cluster>> {
    use futures::{StreamExt, TryStreamExt};
    let mut entries = Vec::with_capacity(clusters.len());
    for block in &mut clusters {
        entries.push(Cluster {
            center: std::mem::take(&mut block.center),
            pages: Vec::with_capacity(block.pages.len()),
            rerank_pages: Vec::new(),
            encoding: None,
            filter_terms: block.filter_terms.take(),
            filter_hints: block.filter_hints.take(),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
    }
    let pages = clusters
        .into_iter()
        .enumerate()
        .flat_map(|(cluster, block)| {
            block
                .pages
                .into_iter()
                .enumerate()
                .map(move |(page, payload)| (cluster, page, payload))
        });
    let mut uploads = futures::stream::iter(pages)
        .map(|(cluster, page, payload)| async move {
            let key = format!("{prefix}/{kind}/{cluster}/{page}");
            let reference = store.put(&key, payload).await?;
            checked_reference(&reference, &key)?;
            Ok::<_, Error>((cluster, reference))
        })
        .buffered(POSTING_UPLOAD_WIDTH);
    while let Some((cluster, page)) = uploads.try_next().await? {
        entries[cluster].pages.push(page);
    }
    Ok(entries)
}

async fn upload_pages(
    store: &dyn BlobStore,
    prefix: &str,
    pages: Vec<Bytes>,
) -> Result<Vec<ObjectRef>> {
    use futures::{StreamExt, TryStreamExt};
    #[cfg(test)]
    let width = if SERIAL_POSTING_UPLOADS
        .try_with(|serial| *serial)
        .unwrap_or(false)
    {
        1
    } else {
        POSTING_UPLOAD_WIDTH
    };
    #[cfg(not(test))]
    let width = POSTING_UPLOAD_WIDTH;
    futures::stream::iter(pages.into_iter().enumerate())
        .map(|(page, payload)| async move {
            let key = format!("{prefix}/{page}");
            let reference = store.put(&key, payload).await?;
            checked_reference(&reference, &key)?;
            Ok::<_, Error>(reference)
        })
        .buffered(width)
        .try_collect()
        .await
}

pub(crate) async fn read_rerank_page(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
) -> Result<Vec<VersionedDocument>> {
    let (records, _) = read_rerank_page_impl(store, id, schema, cursor, reference, None).await?;
    Ok(records)
}

fn validate_rerank_records_unique(
    schema: &IndexSchema,
    cursor: u64,
    records: &[VersionedDocument],
) -> Result<()> {
    let mut strictly_increasing = true;
    let mut prev_sequence = 0u64;
    for (idx, record) in records.iter().enumerate() {
        validate_record(schema, cursor, record).map_err(|_| corrupt("invalid rerank record"))?;
        if idx > 0 && record.sequence <= prev_sequence {
            strictly_increasing = false;
        }
        prev_sequence = record.sequence;
    }
    if !strictly_increasing {
        let mut sequences: Vec<u64> = records.iter().map(|record| record.sequence).collect();
        sequences.sort_unstable();
        if sequences.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(corrupt("duplicate rerank record sequence"));
        }
    }
    Ok(())
}

fn columnar_header_stats(
    header: &s3v_format::ColumnarRerankHeader,
) -> Result<s3v_format::checkpoint::PackedRecordsStats> {
    let header_bytes = usize::try_from(
        header
            .sorted_keys_len
            .checked_add(header.metadata_blob_len)
            .ok_or_else(|| corrupt("columnar rerank header bytes overflow"))?,
    )
    .map_err(|_| corrupt("columnar rerank header bytes overflow"))?;
    Ok(s3v_format::checkpoint::PackedRecordsStats {
        record_count: header.row_count as usize,
        header_bytes,
    })
}

async fn read_rerank_page_impl(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    workspace: Option<&SharedCompactWorkspaceBudget>,
) -> Result<(Vec<VersionedDocument>, Option<CompactWorkspaceReservation>)> {
    let raw_payload = store.get(reference).await?;
    if raw_payload.len() > max_rerank_block_bytes(reference) {
        return Err(corrupt("rerank page exceeds block limit"));
    }
    let (payload, from_colocated) = if raw_payload.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
        let (_, rerank_range) =
            s3v_format::decode_colocated_cluster_block(&raw_payload).map_err(Error::from)?;
        (raw_payload.slice(rerank_range), true)
    } else {
        (raw_payload, false)
    };
    if from_colocated && !payload.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
        return Err(corrupt("colocated rerank block missing columnar header"));
    }
    let (records, reservation) = if payload.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
        let header =
            s3v_format::ColumnarRerankHeader::parse_prefix_for_scope(&payload, id, schema, cursor)
                .map_err(Error::from)?;
        if header.total_bytes > max_rerank_block_bytes(reference) as u64 {
            return Err(corrupt("columnar rerank page exceeds block limit"));
        }
        let reservation = workspace
            .map(|workspace| {
                let stats = columnar_header_stats(&header)?;
                workspace
                    .retain_page_records(stats, schema.dimension, CompactPageKind::LocalRerank)
                    .map_err(Error::from)
            })
            .transpose()?;
        let records = s3v_format::decode_columnar_rerank_page(&payload, id, schema, cursor)
            .map_err(Error::from)?;
        (records, reservation)
    } else {
        let reservation = workspace
            .map(|workspace| {
                let stats = packed_vectors::inspect_packed_records(&payload, id, schema, cursor)?;
                workspace
                    .retain_page_records(stats, schema.dimension, CompactPageKind::LocalRerank)
                    .map_err(Error::from)
            })
            .transpose()?;
        let records = packed_vectors::decode_packed_records(&payload, id, schema, cursor)?;
        (records, reservation)
    };
    if records
        .windows(2)
        .any(|pair| pair[0].document.key >= pair[1].document.key)
    {
        return Err(corrupt("rerank records are not unique and ordered"));
    }
    validate_rerank_records_unique(schema, cursor, &records)?;
    Ok((records, reservation))
}

pub(crate) async fn read_rerank_page_with_workspace(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let (records, reservation) =
        read_rerank_page_impl(store, id, schema, cursor, reference, Some(workspace)).await?;
    let records = records
        .into_iter()
        .map(|record| (record.document.key.clone(), record))
        .collect();
    Ok(CompactPageRecords::new(
        records,
        reservation.expect("workspace-backed rerank reads own a reservation"),
    ))
}

fn reserve_empty_rerank_records(
    schema: &IndexSchema,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let reservation = workspace
        .retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: 0,
                header_bytes: 0,
            },
            schema.dimension,
            CompactPageKind::LocalRerank,
        )
        .map_err(Error::from)?;
    Ok(CompactPageRecords::new(BTreeMap::new(), reservation))
}

fn shift_range(range: std::ops::Range<u64>, base_offset: u64) -> Result<std::ops::Range<u64>> {
    if base_offset == 0 {
        return Ok(range);
    }
    let start = range
        .start
        .checked_add(base_offset)
        .ok_or_else(|| corrupt("columnar shifted range start overflow"))?;
    let end = range
        .end
        .checked_add(base_offset)
        .ok_or_else(|| corrupt("columnar shifted range end overflow"))?;
    Ok(start..end)
}

async fn fetch_range_batch(
    store: &dyn BlobStore,
    target: crate::storage::PlaintextRangeTarget<'_>,
    chunk: &[std::ops::Range<u64>],
) -> Result<Vec<Bytes>> {
    let batch = store
        .get_plaintext_ranges_with_descriptor(target, chunk)
        .await?;
    if batch.len() != chunk.len() {
        return Err(corrupt("columnar range response count mismatch"));
    }
    Ok(batch)
}

async fn fetch_ranges_chunked(
    store: &dyn BlobStore,
    target: crate::storage::PlaintextRangeTarget<'_>,
    ranges: &[std::ops::Range<u64>],
) -> Result<Vec<Bytes>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    if ranges.len() <= 512 {
        return fetch_range_batch(store, target, ranges).await;
    }
    let batch_futs: Vec<_> = ranges
        .chunks(512)
        .map(|chunk| fetch_range_batch(store, target, chunk))
        .collect();
    let mut out = Vec::with_capacity(ranges.len());
    let concurrency = store.max_concurrent_range_batches().clamp(1, 4);
    let mut batches = futures::stream::iter(batch_futs).buffered(concurrency);
    while let Some(batch) = batches.next().await {
        out.extend(batch?);
    }
    Ok(out)
}

fn lookup_columnar_rerank_index(
    cache: &ColumnarRerankIndexCache,
    reference: &ObjectRef,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Option<std::sync::Arc<CachedColumnarRerankIndex>> {
    let entry = cache.get(&reference.sha256)?;
    if entry.header.index == *id
        && entry.header.schema == *schema
        && entry.header.cursor == cursor
        && entry.header.total_bytes <= max_rerank_block_bytes(reference) as u64
    {
        Some(entry)
    } else {
        None
    }
}

fn build_columnar_index(
    header: s3v_format::ColumnarRerankHeader,
    ks_slice: &[u8],
) -> Result<std::sync::Arc<CachedColumnarRerankIndex>> {
    let pairs =
        s3v_format::decode_columnar_keys_and_sequences(&header, ks_slice).map_err(Error::from)?;
    if pairs.len() != header.row_count as usize {
        return Err(corrupt("columnar rerank key count mismatch"));
    }
    let mut keys = Vec::with_capacity(pairs.len());
    let mut sequences = Vec::with_capacity(pairs.len());
    for (k, s) in pairs {
        keys.push(k);
        sequences.push(s);
    }
    Ok(std::sync::Arc::new(CachedColumnarRerankIndex {
        header,
        keys,
        sequences,
    }))
}

fn cache_columnar_index(
    cache: &ColumnarRerankIndexCache,
    reference: &ObjectRef,
    header: s3v_format::ColumnarRerankHeader,
    ks_slice: &[u8],
    store_in_cache: bool,
) -> Result<std::sync::Arc<CachedColumnarRerankIndex>> {
    let entry = build_columnar_index(header, ks_slice)?;
    if store_in_cache {
        cache.put(reference.sha256.clone(), std::sync::Arc::clone(&entry));
    }
    Ok(entry)
}

fn locate_selected_columnar_rows(
    index: &CachedColumnarRerankIndex,
    selected: &[SelectedRerankCandidate<'_>],
) -> Result<Vec<usize>> {
    let mut rows = Vec::with_capacity(selected.len());
    for cand in selected {
        if let Ok(idx) = index.keys.binary_search_by(|k| k.as_str().cmp(cand.key)) {
            if index.sequences[idx] != cand.sequence {
                return Err(corrupt("columnar rerank sequence mismatch"));
            }
            rows.push(idx);
        }
    }
    rows.sort_unstable();
    if rows.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(corrupt("duplicate selected rerank candidate"));
    }
    Ok(rows)
}

fn decode_packed_selected_with_workspace(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    selected: &[SelectedRerankCandidate<'_>],
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let selected_keys: BTreeSet<&str> = selected.iter().map(|c| c.key).collect();
    let (records, reservation) = s3v_format::checkpoint::decode_packed_selected_keys_with_admit(
        payload,
        id,
        schema,
        cursor,
        &selected_keys,
        |stats| {
            workspace
                .retain_page_records(stats, schema.dimension, CompactPageKind::LocalRerank)
                .map_err(Error::from)
        },
    )?;
    if records
        .windows(2)
        .any(|pair| pair[0].document.key >= pair[1].document.key)
    {
        return Err(corrupt("rerank records are not unique and ordered"));
    }
    validate_rerank_records_unique(schema, cursor, &records)?;
    let records = records
        .into_iter()
        .map(|record| (record.document.key.clone(), record))
        .collect();
    Ok(CompactPageRecords::new(records, reservation))
}

fn materialize_columnar_rows(
    schema: &IndexSchema,
    cursor: u64,
    precision: s3v_format::VectorStoragePrecision,
    row_identities: &[(&str, u64)],
    vec_slices: &[&[u8]],
    meta_slices: Option<&[&[u8]]>,
    reservation: CompactWorkspaceReservation,
) -> Result<CompactPageRecords> {
    if row_identities.len() != vec_slices.len()
        || meta_slices.is_some_and(|m| m.len() != row_identities.len())
    {
        return Err(corrupt("columnar selected row slice count mismatch"));
    }
    let mut records = BTreeMap::new();
    let mut prev_key: Option<&str> = None;
    let mut seen_seq = BTreeSet::new();
    for (idx, (&(key, sequence), &vec_slice)) in
        row_identities.iter().zip(vec_slices.iter()).enumerate()
    {
        if prev_key.is_some_and(|prev| prev >= key) || !seen_seq.insert(sequence) {
            return Err(corrupt("rerank records are not unique and ordered"));
        }
        prev_key = Some(key);
        let vector =
            s3v_format::decode_columnar_vector_slice(vec_slice, schema.dimension, precision)
                .map_err(Error::from)?;
        let (text, metadata) = match meta_slices {
            Some(slices) => {
                let row_meta =
                    s3v_format::decode_columnar_metadata_slice(slices[idx]).map_err(Error::from)?;
                (row_meta.text, row_meta.metadata)
            }
            None => (None, BTreeMap::new()),
        };
        let record = VersionedDocument {
            sequence,
            document: crate::model::Document {
                key: key.to_owned(),
                vector,
                text,
                metadata,
            },
        };
        validate_record(schema, cursor, &record).map_err(|_| corrupt("invalid rerank record"))?;
        records.insert(record.document.key.clone(), record);
    }
    Ok(CompactPageRecords::new(records, reservation))
}

fn extract_columnar_key_at<'a>(
    header: &s3v_format::ColumnarRerankHeader,
    page: &'a [u8],
    row_idx: usize,
) -> Result<&'a str> {
    if row_idx >= header.row_count as usize {
        return Err(corrupt("columnar colocated row_idx out of bounds"));
    }
    let off_pos = usize::try_from(header.key_offsets_offset)
        .ok()
        .and_then(|base| base.checked_add(row_idx.checked_mul(4)?))
        .ok_or_else(|| corrupt("columnar key offset position overflow"))?;
    let off_bytes = page
        .get(off_pos..off_pos + 8)
        .ok_or_else(|| corrupt("columnar key_offsets entry out of bounds"))?;
    let rel_start = u32::from_le_bytes([off_bytes[0], off_bytes[1], off_bytes[2], off_bytes[3]]);
    let rel_end = u32::from_le_bytes([off_bytes[4], off_bytes[5], off_bytes[6], off_bytes[7]]);
    if rel_start > rel_end || u64::from(rel_end) > header.sorted_keys_len {
        return Err(corrupt("columnar key offset bounds invalid"));
    }
    let abs_start = usize::try_from(
        header
            .sorted_keys_offset
            .checked_add(u64::from(rel_start))
            .ok_or_else(|| corrupt("columnar key start overflow"))?,
    )
    .map_err(|_| corrupt("columnar key start overflow"))?;
    let abs_end = usize::try_from(
        header
            .sorted_keys_offset
            .checked_add(u64::from(rel_end))
            .ok_or_else(|| corrupt("columnar key end overflow"))?,
    )
    .map_err(|_| corrupt("columnar key end overflow"))?;
    let key_bytes = page
        .get(abs_start..abs_end)
        .ok_or_else(|| corrupt("columnar key slice out of bounds"))?;
    std::str::from_utf8(key_bytes).map_err(|_| corrupt("columnar key is not valid UTF-8"))
}

fn extract_columnar_seq_at(
    header: &s3v_format::ColumnarRerankHeader,
    page: &[u8],
    row_idx: usize,
) -> Result<u64> {
    let range = header
        .page_meta(0)
        .sequence_row_range(row_idx)
        .map_err(Error::from)?;
    let slice = page
        .get(range.start as usize..range.end as usize)
        .ok_or_else(|| corrupt("columnar sequence slice out of bounds"))?;
    if slice.len() != 8 {
        return Err(corrupt("columnar sequence slice length mismatch"));
    }
    Ok(u64::from_le_bytes(slice.try_into().expect("8 bytes")))
}

fn meta_matches_header(
    meta: &s3v_format::ColumnarRerankPageMeta,
    header: &s3v_format::ColumnarRerankHeader,
) -> bool {
    meta.row_count == header.row_count
        && meta.precision == header.precision
        && meta.sequences_offset == header.sequences_offset
        && meta.vectors_offset == header.vectors_offset
        && meta.metadata_offsets_offset == header.metadata_offsets_offset
        && meta.metadata_blob_offset == header.metadata_blob_offset
        && meta.metadata_blob_len == header.metadata_blob_len
        && meta.total_plaintext_bytes == header.total_bytes
}

#[allow(clippy::too_many_arguments)]
fn read_columnar_in_memory_selected(
    rerank_bytes: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    request: &SelectedRerankRequest<'_>,
    workspace: &SharedCompactWorkspaceBudget,
    cache_if_uncolocated: bool,
) -> Result<CompactPageRecords> {
    if rerank_bytes.len() > max_rerank_block_bytes(reference) {
        return Err(corrupt("columnar rerank page exceeds block limit"));
    }
    let header =
        s3v_format::ColumnarRerankHeader::parse_prefix_for_scope(rerank_bytes, id, schema, cursor)
            .map_err(Error::from)?;
    if header.total_bytes > max_rerank_block_bytes(reference) as u64
        || rerank_bytes.len() as u64 != header.total_bytes
    {
        return Err(corrupt("columnar rerank page length mismatch"));
    }

    let can_use_direct_ordinals = request.columnar_meta.is_some_and(|meta| {
        meta_matches_header(meta, &header)
            && request.selected.iter().all(|cand| {
                cand.cluster_row.is_some_and(|row| {
                    row >= meta.first_cluster_row
                        && row < meta.first_cluster_row.saturating_add(meta.row_count)
                })
            })
    });

    let mut matched: Vec<(usize, &str, u64)> = Vec::with_capacity(request.selected.len());
    if can_use_direct_ordinals {
        let meta = request.columnar_meta.expect("checked Some(meta)");
        for cand in request.selected {
            let cluster_row = cand.cluster_row.expect("checked Some(cluster_row)");
            let local_row = (cluster_row - meta.first_cluster_row) as usize;
            let actual_key = extract_columnar_key_at(&header, rerank_bytes, local_row)?;
            let actual_seq = extract_columnar_seq_at(&header, rerank_bytes, local_row)?;
            if actual_key != cand.key || actual_seq != cand.sequence {
                return Err(corrupt("columnar colocated candidate mismatch"));
            }
            matched.push((local_row, cand.key, actual_seq));
        }
        matched.sort_unstable_by_key(|(row_idx, _, _)| *row_idx);
        if matched.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(corrupt("duplicate selected rerank candidate"));
        }
    } else {
        if let Some(meta) = request.columnar_meta
            && !meta_matches_header(meta, &header)
        {
            return Err(corrupt("columnar rerank metadata disagrees with header"));
        }
        let ks_range = header.keys_and_sequences_range();
        let ks_slice = rerank_bytes
            .get(ks_range.start as usize..ks_range.end as usize)
            .ok_or_else(|| corrupt("columnar keys_and_sequences out of bounds"))?;
        let index = cache_columnar_index(
            request.index_cache,
            reference,
            header.clone(),
            ks_slice,
            cache_if_uncolocated,
        )?;
        let rows = locate_selected_columnar_rows(&index, request.selected)?;
        for row_idx in rows {
            let key_ref = request
                .selected
                .iter()
                .find(|c| c.key == index.keys[row_idx].as_str())
                .map(|c| c.key)
                .ok_or_else(|| corrupt("selected candidate missing"))?;
            matched.push((row_idx, key_ref, index.sequences[row_idx]));
        }
    }

    if matched.is_empty() {
        return reserve_empty_rerank_records(schema, workspace);
    }

    let need_meta = request.include_metadata && header.metadata_blob_len > 0;
    let meta_offsets = if need_meta {
        let meta_offsets_range = header.metadata_offsets_range();
        Some(
            rerank_bytes
                .get(meta_offsets_range.start as usize..meta_offsets_range.end as usize)
                .ok_or_else(|| corrupt("columnar metadata_offsets out of bounds"))?,
        )
    } else {
        None
    };

    let mut row_identities = Vec::with_capacity(matched.len());
    let mut vec_refs = Vec::with_capacity(matched.len());
    let mut meta_refs = if need_meta {
        Some(Vec::with_capacity(matched.len()))
    } else {
        None
    };
    let mut key_bytes = 0usize;
    let mut meta_bytes = 0usize;
    for &(row_idx, key, seq) in &matched {
        let v_range = header.vector_row_range(row_idx).map_err(Error::from)?;
        let v_slice = rerank_bytes
            .get(v_range.start as usize..v_range.end as usize)
            .ok_or_else(|| corrupt("columnar vector slice out of bounds"))?;
        key_bytes = key_bytes
            .checked_add(key.len())
            .ok_or_else(|| corrupt("columnar key size overflow"))?;
        if let (Some(offsets), Some(collected_meta)) = (meta_offsets, meta_refs.as_mut()) {
            let m_range = header
                .metadata_row_range(row_idx, offsets)
                .map_err(Error::from)?;
            let m_slice = rerank_bytes
                .get(m_range.start as usize..m_range.end as usize)
                .ok_or_else(|| corrupt("columnar metadata slice out of bounds"))?;
            meta_bytes = meta_bytes
                .checked_add(m_slice.len())
                .ok_or_else(|| corrupt("columnar metadata size overflow"))?;
            collected_meta.push(m_slice);
        }
        row_identities.push((key, seq));
        vec_refs.push(v_slice);
    }

    let header_bytes = key_bytes
        .checked_add(meta_bytes)
        .ok_or_else(|| corrupt("columnar selected header_bytes overflow"))?;
    let reservation = workspace
        .retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: matched.len(),
                header_bytes,
            },
            schema.dimension,
            CompactPageKind::LocalRerank,
        )
        .map_err(Error::from)?;
    materialize_columnar_rows(
        schema,
        cursor,
        header.precision,
        &row_identities,
        &vec_refs,
        meta_refs.as_deref(),
        reservation,
    )
}

#[allow(clippy::too_many_arguments)]
async fn read_direct_ordinal_columnar(
    store: &dyn BlobStore,
    schema: &IndexSchema,
    cursor: u64,
    target: crate::storage::PlaintextRangeTarget<'_>,
    meta: &s3v_format::ColumnarRerankPageMeta,
    base_offset: u64,
    selected: &[SelectedRerankCandidate<'_>],
    include_metadata: bool,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let mut rows: Vec<(usize, &str, u64)> = Vec::with_capacity(selected.len());
    for cand in selected {
        let cluster_row = cand
            .cluster_row
            .ok_or_else(|| corrupt("direct-ordinal read missing cluster_row"))?;
        if cluster_row < meta.first_cluster_row
            || cluster_row >= meta.first_cluster_row.saturating_add(meta.row_count)
        {
            return Err(corrupt("direct-ordinal cluster_row out of page bounds"));
        }
        let local_row = (cluster_row - meta.first_cluster_row) as usize;
        rows.push((local_row, cand.key, cand.sequence));
    }
    rows.sort_unstable_by_key(|(local_row, _, _)| *local_row);
    if rows.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(corrupt("duplicate selected rerank candidate"));
    }
    if rows.is_empty() {
        return reserve_empty_rerank_records(schema, workspace);
    }

    let n = rows.len();
    let need_meta = include_metadata && meta.metadata_blob_len > 0;
    let meta_tail_len = meta
        .total_plaintext_bytes
        .saturating_sub(meta.metadata_offsets_offset);
    let inline_meta_tail =
        need_meta && meta_tail_len <= COLUMNAR_RERANK_PREFIX_PROBE_BYTES && 2 * n < 512;
    let inline_meta_entries = need_meta && !inline_meta_tail && n * 3 <= 512;

    let mut batch_ranges = Vec::with_capacity(n * 3);
    for &(local_row, _, _) in &rows {
        batch_ranges.push(shift_range(
            meta.sequence_row_range(local_row).map_err(Error::from)?,
            base_offset,
        )?);
    }
    for &(local_row, _, _) in &rows {
        batch_ranges.push(shift_range(
            meta.vector_row_range(local_row, schema.dimension)
                .map_err(Error::from)?,
            base_offset,
        )?);
    }
    if inline_meta_tail {
        batch_ranges.push(shift_range(
            meta.metadata_offsets_offset..meta.total_plaintext_bytes,
            base_offset,
        )?);
    } else if inline_meta_entries {
        for &(local_row, _, _) in &rows {
            batch_ranges.push(shift_range(
                meta.metadata_offset_entry_range(local_row)
                    .map_err(Error::from)?,
                base_offset,
            )?);
        }
    }

    let mut fetched = fetch_ranges_chunked(store, target, &batch_ranges).await?;
    let seq_slices = &fetched[..n];
    let vec_slices = &fetched[n..2 * n];
    for (&(_, _, expected_seq), seq_bytes) in rows.iter().zip(seq_slices.iter()) {
        if seq_bytes.len() != 8 {
            return Err(corrupt("columnar sequence slice length mismatch"));
        }
        let actual_seq = u64::from_le_bytes(seq_bytes.as_ref().try_into().expect("8 bytes"));
        if actual_seq != expected_seq {
            return Err(corrupt("columnar rerank sequence mismatch"));
        }
    }

    let key_bytes: usize = rows.iter().try_fold(0usize, |acc, (_, key, _)| {
        acc.checked_add(key.len())
            .ok_or_else(|| corrupt("columnar key size overflow"))
    })?;
    let row_identities: Vec<(&str, u64)> = rows.iter().map(|&(_, key, seq)| (key, seq)).collect();

    if !need_meta {
        let reservation = workspace
            .retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: n,
                    header_bytes: key_bytes,
                },
                schema.dimension,
                CompactPageKind::LocalRerank,
            )
            .map_err(Error::from)?;
        let vec_refs: Vec<&[u8]> = vec_slices.iter().map(Bytes::as_ref).collect();
        return materialize_columnar_rows(
            schema,
            cursor,
            meta.precision,
            &row_identities,
            &vec_refs,
            None,
            reservation,
        );
    }

    if inline_meta_tail {
        let meta_tail = fetched
            .pop()
            .ok_or_else(|| corrupt("missing columnar metadata tail slice"))?;
        let meta_offsets_len = usize::try_from(
            (u64::from(meta.row_count).saturating_add(1)).saturating_mul(size_of::<u32>() as u64),
        )
        .map_err(|_| corrupt("columnar metadata_offsets length overflow"))?;
        let meta_offsets = meta_tail
            .get(..meta_offsets_len)
            .ok_or_else(|| corrupt("truncated columnar metadata_offsets tail"))?;
        let mut meta_slices = Vec::with_capacity(n);
        let mut meta_bytes = 0usize;
        for &(local_row, _, _) in &rows {
            let m_range = meta
                .metadata_row_range(local_row, meta_offsets)
                .map_err(Error::from)?;
            let rel_start = usize::try_from(
                m_range
                    .start
                    .checked_sub(meta.metadata_offsets_offset)
                    .ok_or_else(|| corrupt("columnar metadata slice underflow"))?,
            )
            .map_err(|_| corrupt("columnar metadata slice offset overflow"))?;
            let rel_end = usize::try_from(
                m_range
                    .end
                    .checked_sub(meta.metadata_offsets_offset)
                    .ok_or_else(|| corrupt("columnar metadata slice underflow"))?,
            )
            .map_err(|_| corrupt("columnar metadata slice offset overflow"))?;
            let m_slice = meta_tail
                .get(rel_start..rel_end)
                .ok_or_else(|| corrupt("columnar metadata slice out of tail bounds"))?;
            meta_bytes = meta_bytes
                .checked_add(m_slice.len())
                .ok_or_else(|| corrupt("columnar metadata size overflow"))?;
            meta_slices.push(m_slice);
        }
        let header_bytes = key_bytes
            .checked_add(meta_bytes)
            .ok_or_else(|| corrupt("columnar selected header_bytes overflow"))?;
        let reservation = workspace
            .retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: n,
                    header_bytes,
                },
                schema.dimension,
                CompactPageKind::LocalRerank,
            )
            .map_err(Error::from)?;
        let vec_refs: Vec<&[u8]> = fetched[n..2 * n].iter().map(Bytes::as_ref).collect();
        return materialize_columnar_rows(
            schema,
            cursor,
            meta.precision,
            &row_identities,
            &vec_refs,
            Some(&meta_slices),
            reservation,
        );
    }

    let meta_ranges = if inline_meta_entries {
        let mut ranges = Vec::with_capacity(n);
        for entry_slice in &fetched[2 * n..] {
            ranges.push(
                meta.metadata_row_range_from_entry(entry_slice)
                    .map_err(Error::from)?,
            );
        }
        ranges
    } else {
        let offsets_range = shift_range(meta.metadata_offsets_range(), base_offset)?;
        let mut offsets_slices = store
            .get_plaintext_ranges_with_descriptor(target, &[offsets_range])
            .await?;
        let meta_offsets = offsets_slices
            .pop()
            .ok_or_else(|| corrupt("missing columnar metadata_offsets slice"))?;
        let mut ranges = Vec::with_capacity(n);
        for &(local_row, _, _) in &rows {
            ranges.push(
                meta.metadata_row_range(local_row, &meta_offsets)
                    .map_err(Error::from)?,
            );
        }
        ranges
    };

    let meta_bytes: usize = meta_ranges.iter().try_fold(0usize, |acc, r| {
        let span = usize::try_from(r.end.saturating_sub(r.start))
            .map_err(|_| corrupt("columnar metadata slice size overflow"))?;
        acc.checked_add(span)
            .ok_or_else(|| corrupt("columnar metadata total size overflow"))
    })?;
    let header_bytes = key_bytes
        .checked_add(meta_bytes)
        .ok_or_else(|| corrupt("columnar selected header_bytes overflow"))?;
    let reservation = workspace
        .retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: n,
                header_bytes,
            },
            schema.dimension,
            CompactPageKind::LocalRerank,
        )
        .map_err(Error::from)?;

    let mut meta_slices = vec![Bytes::new(); n];
    let mut non_empty_positions = Vec::new();
    let mut non_empty_ranges = Vec::new();
    for (pos, r) in meta_ranges.iter().enumerate() {
        if r.start < r.end {
            non_empty_positions.push(pos);
            non_empty_ranges.push(shift_range(r.clone(), base_offset)?);
        }
    }
    let fetched_meta = fetch_ranges_chunked(store, target, &non_empty_ranges).await?;
    for (pos, slice) in non_empty_positions.into_iter().zip(fetched_meta) {
        meta_slices[pos] = slice;
    }

    let vec_refs: Vec<&[u8]> = fetched[n..2 * n].iter().map(Bytes::as_ref).collect();
    let meta_refs: Vec<&[u8]> = meta_slices.iter().map(Bytes::as_ref).collect();
    materialize_columnar_rows(
        schema,
        cursor,
        meta.precision,
        &row_identities,
        &vec_refs,
        Some(&meta_refs),
        reservation,
    )
}

#[allow(clippy::too_many_arguments)]
async fn fetch_selected_columnar_rows(
    store: &dyn BlobStore,
    schema: &IndexSchema,
    cursor: u64,
    target: crate::storage::PlaintextRangeTarget<'_>,
    index: &CachedColumnarRerankIndex,
    base_offset: u64,
    selected: &[SelectedRerankCandidate<'_>],
    include_metadata: bool,
    workspace: &SharedCompactWorkspaceBudget,
    cold_prefix: Option<&Bytes>,
) -> Result<CompactPageRecords> {
    let matched_rows = locate_selected_columnar_rows(index, selected)?;
    if matched_rows.is_empty() {
        return reserve_empty_rerank_records(schema, workspace);
    }

    let header = &index.header;
    let prefix_len = cold_prefix.map_or(0_u64, |p| p.len() as u64);
    let mut vec_ranges = Vec::with_capacity(matched_rows.len());
    let mut preloaded_vecs: Vec<Option<Bytes>> = Vec::with_capacity(matched_rows.len());
    let mut missing_vec_positions = Vec::new();
    for &row_idx in &matched_rows {
        let shifted = shift_range(
            header.vector_row_range(row_idx).map_err(Error::from)?,
            base_offset,
        )?;
        if let Some(prefix) = cold_prefix
            && shifted.end <= prefix_len
        {
            preloaded_vecs.push(Some(
                prefix.slice(shifted.start as usize..shifted.end as usize),
            ));
        } else {
            missing_vec_positions.push(preloaded_vecs.len());
            preloaded_vecs.push(None);
            vec_ranges.push(shifted);
        }
    }

    let row_identities: Vec<(&str, u64)> = matched_rows
        .iter()
        .map(|&idx| (index.keys[idx].as_str(), index.sequences[idx]))
        .collect();
    let key_bytes: usize = matched_rows.iter().map(|&idx| index.keys[idx].len()).sum();

    if !include_metadata || header.metadata_blob_len == 0 {
        let fetched_vecs = fetch_ranges_chunked(store, target, &vec_ranges).await?;
        for (pos, vec_bytes) in missing_vec_positions.into_iter().zip(fetched_vecs) {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        let reservation = workspace
            .retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: matched_rows.len(),
                    header_bytes: key_bytes,
                },
                schema.dimension,
                CompactPageKind::LocalRerank,
            )
            .map_err(Error::from)?;
        let vec_refs: Vec<&[u8]> = preloaded_vecs
            .iter()
            .map(|opt| opt.as_ref().expect("populated vector slice").as_ref())
            .collect();
        return materialize_columnar_rows(
            schema,
            cursor,
            header.precision,
            &row_identities,
            &vec_refs,
            None,
            reservation,
        );
    }

    let meta_tail_len = header
        .total_bytes
        .saturating_sub(header.metadata_offsets_offset);
    if meta_tail_len <= COLUMNAR_RERANK_PREFIX_PROBE_BYTES && vec_ranges.len() < 512 {
        let mut batch_ranges = vec_ranges;
        batch_ranges.push(shift_range(
            header.metadata_offsets_offset..header.total_bytes,
            base_offset,
        )?);
        let mut fetched = store
            .get_plaintext_ranges_with_descriptor(target, &batch_ranges)
            .await?;
        let meta_tail = fetched
            .pop()
            .ok_or_else(|| corrupt("missing columnar metadata tail slice"))?;
        if fetched.len() != missing_vec_positions.len() {
            return Err(corrupt("columnar range response count mismatch"));
        }
        for (pos, vec_bytes) in missing_vec_positions.into_iter().zip(fetched) {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        let meta_offsets_len = usize::try_from(header.metadata_offsets_len)
            .map_err(|_| corrupt("columnar metadata_offsets length overflow"))?;
        let meta_offsets = meta_tail
            .get(..meta_offsets_len)
            .ok_or_else(|| corrupt("truncated columnar metadata_offsets tail"))?;
        let mut meta_slices = Vec::with_capacity(matched_rows.len());
        let mut meta_bytes = 0usize;
        for &row_idx in &matched_rows {
            let m_range = header
                .metadata_row_range(row_idx, meta_offsets)
                .map_err(Error::from)?;
            let rel_start = usize::try_from(
                m_range
                    .start
                    .checked_sub(header.metadata_offsets_offset)
                    .ok_or_else(|| corrupt("columnar metadata slice underflow"))?,
            )
            .map_err(|_| corrupt("columnar metadata slice offset overflow"))?;
            let rel_end = usize::try_from(
                m_range
                    .end
                    .checked_sub(header.metadata_offsets_offset)
                    .ok_or_else(|| corrupt("columnar metadata slice underflow"))?,
            )
            .map_err(|_| corrupt("columnar metadata slice offset overflow"))?;
            let m_slice = meta_tail
                .get(rel_start..rel_end)
                .ok_or_else(|| corrupt("columnar metadata slice out of tail bounds"))?;
            meta_bytes = meta_bytes
                .checked_add(m_slice.len())
                .ok_or_else(|| corrupt("columnar metadata size overflow"))?;
            meta_slices.push(m_slice);
        }
        let header_bytes = key_bytes
            .checked_add(meta_bytes)
            .ok_or_else(|| corrupt("columnar selected header_bytes overflow"))?;
        let reservation = workspace
            .retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: matched_rows.len(),
                    header_bytes,
                },
                schema.dimension,
                CompactPageKind::LocalRerank,
            )
            .map_err(Error::from)?;
        let vec_refs: Vec<&[u8]> = preloaded_vecs
            .iter()
            .map(|opt| opt.as_ref().expect("populated vector slice").as_ref())
            .collect();
        return materialize_columnar_rows(
            schema,
            cursor,
            header.precision,
            &row_identities,
            &vec_refs,
            Some(&meta_slices),
            reservation,
        );
    }

    let meta_ranges = if matched_rows.len() <= 256 && vec_ranges.len() + matched_rows.len() <= 512 {
        let mut batch_ranges = vec_ranges;
        let vec_count = batch_ranges.len();
        for &row_idx in &matched_rows {
            batch_ranges.push(shift_range(
                header
                    .metadata_offset_entry_range(row_idx)
                    .map_err(Error::from)?,
                base_offset,
            )?);
        }
        let fetched = store
            .get_plaintext_ranges_with_descriptor(target, &batch_ranges)
            .await?;
        if fetched.len() != batch_ranges.len() {
            return Err(corrupt("columnar range response count mismatch"));
        }
        let mut meta_ranges = Vec::with_capacity(matched_rows.len());
        for entry_slice in &fetched[vec_count..] {
            meta_ranges.push(
                header
                    .metadata_row_range_from_entry(entry_slice)
                    .map_err(Error::from)?,
            );
        }
        for (pos, vec_bytes) in missing_vec_positions
            .into_iter()
            .zip(fetched.into_iter().take(vec_count))
        {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        meta_ranges
    } else {
        let mut meta_offsets_slice = store
            .get_plaintext_ranges_with_descriptor(
                target,
                &[shift_range(header.metadata_offsets_range(), base_offset)?],
            )
            .await?;
        let meta_offsets = meta_offsets_slice
            .pop()
            .ok_or_else(|| corrupt("missing columnar metadata_offsets slice"))?;
        let mut meta_ranges = Vec::with_capacity(matched_rows.len());
        for &row_idx in &matched_rows {
            meta_ranges.push(
                header
                    .metadata_row_range(row_idx, &meta_offsets)
                    .map_err(Error::from)?,
            );
        }
        let fetched_vecs = fetch_ranges_chunked(store, target, &vec_ranges).await?;
        for (pos, vec_bytes) in missing_vec_positions.into_iter().zip(fetched_vecs) {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        meta_ranges
    };

    let meta_bytes: usize = meta_ranges.iter().try_fold(0usize, |acc, r| {
        let span = usize::try_from(r.end.saturating_sub(r.start))
            .map_err(|_| corrupt("columnar metadata slice size overflow"))?;
        acc.checked_add(span)
            .ok_or_else(|| corrupt("columnar metadata total size overflow"))
    })?;
    let header_bytes = key_bytes
        .checked_add(meta_bytes)
        .ok_or_else(|| corrupt("columnar selected header_bytes overflow"))?;
    let reservation = workspace
        .retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: matched_rows.len(),
                header_bytes,
            },
            schema.dimension,
            CompactPageKind::LocalRerank,
        )
        .map_err(Error::from)?;

    let mut meta_slices = vec![Bytes::new(); meta_ranges.len()];
    let mut non_empty_positions = Vec::new();
    let mut non_empty_ranges = Vec::new();
    for (pos, r) in meta_ranges.iter().enumerate() {
        if r.start < r.end {
            non_empty_positions.push(pos);
            non_empty_ranges.push(shift_range(r.clone(), base_offset)?);
        }
    }
    let fetched_meta = fetch_ranges_chunked(store, target, &non_empty_ranges).await?;
    for (pos, slice) in non_empty_positions.into_iter().zip(fetched_meta) {
        meta_slices[pos] = slice;
    }

    let vec_refs: Vec<&[u8]> = preloaded_vecs
        .iter()
        .map(|opt| opt.as_ref().expect("populated vector slice").as_ref())
        .collect();
    let meta_refs: Vec<&[u8]> = meta_slices.iter().map(Bytes::as_ref).collect();
    materialize_columnar_rows(
        schema,
        cursor,
        header.precision,
        &row_identities,
        &vec_refs,
        Some(&meta_refs),
        reservation,
    )
}

#[allow(clippy::too_many_arguments)]
async fn read_colocated_evicted_fallback(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    target: crate::storage::PlaintextRangeTarget<'_>,
    prefix: &Bytes,
    request: &SelectedRerankRequest<'_>,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let reference = target.reference;
    if prefix.len() < 13
        || &prefix[..s3v_format::COLOCATED_BLOCK_MAGIC.len()] != s3v_format::COLOCATED_BLOCK_MAGIC
    {
        return Err(corrupt("invalid colocated cluster block magic"));
    }
    let postings_len = u64::from(u32::from_le_bytes([
        prefix[5], prefix[6], prefix[7], prefix[8],
    ]));
    let rerank_len = u64::from(u32::from_le_bytes([
        prefix[9], prefix[10], prefix[11], prefix[12],
    ]));
    if postings_len == 0 || rerank_len == 0 {
        return Err(corrupt(
            "colocated cluster block section length must be non-zero",
        ));
    }
    let base_offset = 13u64
        .checked_add(postings_len)
        .ok_or_else(|| corrupt("colocated cluster block postings offset overflow"))?;
    let rerank_end = base_offset
        .checked_add(rerank_len)
        .ok_or_else(|| corrupt("colocated cluster block total length overflow"))?;
    if rerank_end > max_rerank_block_bytes(reference) as u64 {
        return Err(corrupt("colocated cluster block exceeds block limit"));
    }

    if let Some(meta) = request.columnar_meta {
        if meta.total_plaintext_bytes != rerank_len {
            return Err(corrupt("colocated columnar rerank length mismatch"));
        }
        if request.selected.iter().all(|c| {
            c.cluster_row.is_some_and(|row| {
                row >= meta.first_cluster_row
                    && row < meta.first_cluster_row.saturating_add(meta.row_count)
            })
        }) {
            return read_direct_ordinal_columnar(
                store,
                schema,
                cursor,
                target,
                meta,
                base_offset,
                request.selected,
                request.include_metadata,
                workspace,
            )
            .await;
        }
    }

    let probe_end = base_offset
        .saturating_add(COLUMNAR_RERANK_PREFIX_PROBE_BYTES)
        .min(rerank_end);
    let rerank_prefix = if probe_end <= prefix.len() as u64 {
        prefix.slice(base_offset as usize..probe_end as usize)
    } else {
        let mut slices = store
            .get_plaintext_ranges_with_descriptor(
                target,
                std::slice::from_ref(&(base_offset..probe_end)),
            )
            .await?;
        slices
            .pop()
            .ok_or_else(|| corrupt("missing colocated columnar rerank prefix"))?
    };
    let header = s3v_format::ColumnarRerankHeader::parse_prefix_for_scope(
        &rerank_prefix,
        id,
        schema,
        cursor,
    )
    .map_err(Error::from)?;
    if header.total_bytes != rerank_len {
        return Err(corrupt("colocated columnar rerank header length mismatch"));
    }
    let ks_range = header.keys_and_sequences_range();
    let index = if ks_range.end <= rerank_prefix.len() as u64 {
        let ks_slice = rerank_prefix
            .get(ks_range.start as usize..ks_range.end as usize)
            .ok_or_else(|| corrupt("columnar keys_and_sequences out of bounds"))?;
        build_columnar_index(header, ks_slice)?
    } else {
        let abs_start = base_offset + rerank_prefix.len() as u64;
        let abs_end = base_offset + ks_range.end;
        let mut tail_slices = store
            .get_plaintext_ranges_with_descriptor(
                target,
                std::slice::from_ref(&(abs_start..abs_end)),
            )
            .await?;
        let tail = tail_slices
            .pop()
            .ok_or_else(|| corrupt("missing columnar directory tail slice"))?;
        let mut combined = Vec::with_capacity((ks_range.end - ks_range.start) as usize);
        combined.extend_from_slice(
            rerank_prefix
                .get(ks_range.start as usize..)
                .ok_or_else(|| corrupt("columnar keys_and_sequences prefix out of bounds"))?,
        );
        combined.extend_from_slice(&tail);
        build_columnar_index(header, &combined)?
    };
    fetch_selected_columnar_rows(
        store,
        schema,
        cursor,
        target,
        &index,
        base_offset,
        request.selected,
        request.include_metadata,
        workspace,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn read_rerank_page_selected_with_workspace(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    prefer_columnar: bool,
    request: SelectedRerankRequest<'_>,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    if request.selected.is_empty() {
        return reserve_empty_rerank_records(schema, workspace);
    }

    if let Some(meta) = request.columnar_meta {
        meta.validate(schema.dimension, max_rerank_block_bytes(reference) as u64)
            .map_err(Error::from)?;
    }

    // 1. Colocated in-memory fast path (0 S3 GETs).
    if let Some(rerank_bytes) = request.colocated_rerank {
        return read_columnar_in_memory_selected(
            rerank_bytes,
            id,
            schema,
            cursor,
            reference,
            &request,
            workspace,
            false,
        );
    }

    // 2. Non-columnar S3VP direct path (skip wasted 0..64 KiB prefix probe).
    if !prefer_columnar {
        let payload = store.get(reference).await?;
        if payload.len() > max_rerank_block_bytes(reference) {
            return Err(corrupt("rerank page exceeds block limit"));
        }
        if payload.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
            let (_, rerank_range) =
                s3v_format::decode_colocated_cluster_block(&payload).map_err(Error::from)?;
            return read_columnar_in_memory_selected(
                &payload[rerank_range],
                id,
                schema,
                cursor,
                reference,
                &request,
                workspace,
                false,
            );
        }
        if payload.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
            return read_columnar_in_memory_selected(
                &payload, id, schema, cursor, reference, &request, workspace, true,
            );
        }
        return decode_packed_selected_with_workspace(
            &payload,
            id,
            schema,
            cursor,
            request.selected,
            workspace,
        );
    }

    let is_colocated_key = reference.key.contains("/l1-postings/");
    let range_target = crate::storage::PlaintextRangeTarget::with_checkpoint_descriptor(
        reference,
        request.range_descriptor,
    );

    // 3. Direct-ordinal S3VR\x01 fast path (skip 0..64 KiB prefix probe completely).
    if !is_colocated_key
        && let Some(meta) = request.columnar_meta
        && meta.total_plaintext_bytes > DIRECT_ORDINAL_FULL_GET_THRESHOLD
        && request.selected.len().saturating_mul(4) < meta.row_count as usize
        && request.selected.iter().all(|c| {
            c.cluster_row.is_some_and(|row| {
                row >= meta.first_cluster_row
                    && row < meta.first_cluster_row.saturating_add(meta.row_count)
            })
        })
    {
        return read_direct_ordinal_columnar(
            store,
            schema,
            cursor,
            range_target,
            meta,
            0,
            request.selected,
            request.include_metadata,
            workspace,
        )
        .await;
    }

    // 4. Legacy/unannotated S3VR\x01 fallback (index cache hit or 0..64 KiB prefix probe).
    if !is_colocated_key
        && let Some(index) =
            lookup_columnar_rerank_index(request.index_cache, reference, id, schema, cursor)
    {
        return fetch_selected_columnar_rows(
            store,
            schema,
            cursor,
            range_target,
            &index,
            0,
            request.selected,
            request.include_metadata,
            workspace,
            None,
        )
        .await;
    }

    if reference.bytes <= SMALL_RERANK_FULL_GET_THRESHOLD {
        let payload = store.get(reference).await?;
        if payload.len() > max_rerank_block_bytes(reference) {
            return Err(corrupt("rerank page exceeds block limit"));
        }
        if payload.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
            let (_, rerank_range) =
                s3v_format::decode_colocated_cluster_block(&payload).map_err(Error::from)?;
            return read_columnar_in_memory_selected(
                &payload[rerank_range],
                id,
                schema,
                cursor,
                reference,
                &request,
                workspace,
                false,
            );
        }
        if !payload.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
            return decode_packed_selected_with_workspace(
                &payload,
                id,
                schema,
                cursor,
                request.selected,
                workspace,
            );
        }
        return read_columnar_in_memory_selected(
            &payload,
            id,
            schema,
            cursor,
            reference,
            &request,
            workspace,
            !is_colocated_key,
        );
    }

    let prefix_probe = reference.bytes.min(COLUMNAR_RERANK_PREFIX_PROBE_BYTES);
    let mut prefix_slices = store
        .get_plaintext_ranges_with_descriptor(
            range_target,
            std::slice::from_ref(&(0..prefix_probe)),
        )
        .await?;
    let prefix = prefix_slices
        .pop()
        .ok_or_else(|| corrupt("missing columnar rerank prefix slice"))?;
    if prefix.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
        return read_colocated_evicted_fallback(
            store,
            id,
            schema,
            cursor,
            range_target,
            &prefix,
            &request,
            workspace,
        )
        .await;
    }
    if !prefix.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
        if is_colocated_key {
            return Err(corrupt("colocated rerank block missing magic header"));
        }
        let payload = store.get(reference).await?;
        if payload.len() > max_rerank_block_bytes(reference) {
            return Err(corrupt("rerank page exceeds block limit"));
        }
        return decode_packed_selected_with_workspace(
            &payload,
            id,
            schema,
            cursor,
            request.selected,
            workspace,
        );
    }

    let header =
        s3v_format::ColumnarRerankHeader::parse_prefix_for_scope(&prefix, id, schema, cursor)
            .map_err(Error::from)?;
    if header.total_bytes > max_rerank_block_bytes(reference) as u64 {
        return Err(corrupt("columnar rerank page exceeds block limit"));
    }
    let ks_range = header.keys_and_sequences_range();
    let index = if ks_range.end <= prefix.len() as u64 {
        let ks_slice = prefix
            .get(ks_range.start as usize..ks_range.end as usize)
            .ok_or_else(|| corrupt("columnar keys_and_sequences out of bounds"))?;
        cache_columnar_index(
            request.index_cache,
            reference,
            header,
            ks_slice,
            !is_colocated_key,
        )?
    } else {
        let fetched_end = prefix.len() as u64;
        let mut tail_slices = store
            .get_plaintext_ranges_with_descriptor(
                range_target,
                std::slice::from_ref(&(fetched_end..ks_range.end)),
            )
            .await?;
        let tail = tail_slices
            .pop()
            .ok_or_else(|| corrupt("missing columnar directory tail slice"))?;
        let mut combined = Vec::with_capacity((ks_range.end - ks_range.start) as usize);
        combined.extend_from_slice(
            prefix
                .get(ks_range.start as usize..)
                .ok_or_else(|| corrupt("columnar keys_and_sequences prefix out of bounds"))?,
        );
        combined.extend_from_slice(&tail);
        cache_columnar_index(
            request.index_cache,
            reference,
            header,
            &combined,
            !is_colocated_key,
        )?
    };

    fetch_selected_columnar_rows(
        store,
        schema,
        cursor,
        range_target,
        &index,
        0,
        request.selected,
        request.include_metadata,
        workspace,
        Some(&prefix),
    )
    .await
}

pub(super) fn validate(
    clusters: &[Cluster],
    schema: &IndexSchema,
    prefix: &str,
    packed: bool,
    encoding: Option<CompactEncoding>,
    local_rerank: bool,
    packed_candidates: bool,
) -> Result<()> {
    if clusters.is_empty()
        || clusters.len() > s3v_format::layout::MAX_CLUSTERS
        || (encoding.is_none() && schema.dimension > 256)
    {
        return Err(corrupt("centroid directory bounds"));
    }
    let (kind, max_pages) = if let Some(encoding) = encoding {
        if !packed || !encoding.supported(schema) {
            return Err(corrupt("compact centroid schema"));
        }
        ("compact-centroids", MAX_PACKED_CENTROID_PAGES)
    } else if packed {
        ("packed-centroids", MAX_PACKED_CENTROID_PAGES)
    } else {
        ("centroids", MAX_PAGES)
    };
    let mut total = 0;
    let mut bundles = BTreeMap::new();
    let mut rerank_total = 0;
    for (cluster, block) in clusters.iter().enumerate() {
        if block.center.len() != schema.dimension
            || block
                .center
                .iter()
                .any(|value| !value.is_finite() || value.abs() > f64::from(f32::MAX))
            || block.encoding != encoding
            || block.pages.is_empty()
            || local_rerank == block.rerank_pages.is_empty()
            || block.filter_terms.as_ref().is_some_and(|terms| {
                terms.len() > MAX_FILTER_TERMS || terms.windows(2).any(|pair| pair[0] >= pair[1])
            })
            || block
                .filter_hints
                .as_ref()
                .is_some_and(|hints| !hints.is_valid())
        {
            return Err(corrupt("invalid centroid block"));
        }
        if !packed_candidates {
            total += block.pages.len();
        }
        if total > max_pages {
            return Err(corrupt("centroid page limit"));
        }
        rerank_total += block.rerank_pages.len();
        if rerank_total > MAX_PACKED_CENTROID_PAGES {
            return Err(corrupt("rerank page limit"));
        }
        for (page, reference) in block.rerank_pages.iter().enumerate() {
            checked_reference(
                reference,
                &format!("{prefix}/centroid-rerank/{cluster}/{page}"),
            )?;
        }
        for (page, reference) in block.pages.iter().enumerate() {
            if packed_candidates {
                let ordinal = reference
                    .key
                    .rsplit('/')
                    .next()
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|ordinal| *ordinal < max_pages)
                    .ok_or_else(|| corrupt("invalid candidate bundle ordinal"))?;
                checked_reference(reference, &format!("{prefix}/candidate-bundles/{ordinal}"))?;
                if bundles
                    .insert(ordinal, reference)
                    .is_some_and(|old| old != reference)
                {
                    return Err(corrupt("candidate bundle reference mismatch"));
                }
                if block.pages[..page]
                    .iter()
                    .any(|old| old.key == reference.key)
                {
                    return Err(corrupt("duplicate candidate bundle in cluster"));
                }
            } else {
                checked_reference(reference, &format!("{prefix}/{kind}/{cluster}/{page}"))?;
            }
        }
    }
    Ok(())
}

struct CentroidPageBody {
    records: Vec<VersionedDocument>,
    #[cfg(test)]
    _drop_probe: Option<CentroidPageDropProbe>,
}

#[cfg(test)]
struct CentroidPageDropProbe(SharedDecodedCentroidPageBudget);

#[cfg(test)]
impl Drop for CentroidPageDropProbe {
    fn drop(&mut self) {
        // Records are destroyed first within CentroidPageBody. The outer
        // reservation must still hold while that body is being destroyed.
        assert!(self.0.reserved_bytes() > 0);
    }
}

pub(crate) struct CentroidPage {
    pub records: Vec<VersionedDocument>,
    pub encoded_bytes: usize,
    pub _reservation: Option<crate::query::snapshot::DecodedCentroidPageReservation>,
}

pub(crate) async fn read_page(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
) -> Result<CentroidPage> {
    read_page_impl(
        store,
        id,
        schema,
        cursor,
        reference,
        None,
        #[cfg(test)]
        false,
    )
    .await
}

pub(crate) async fn read_page_with_budget(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    budget: &SharedDecodedCentroidPageBudget,
    #[cfg(test)] drop_probe: bool,
) -> Result<CentroidPage> {
    read_page_impl(
        store,
        id,
        schema,
        cursor,
        reference,
        Some(budget),
        #[cfg(test)]
        drop_probe,
    )
    .await
}

async fn read_page_impl(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    budget: Option<&SharedDecodedCentroidPageBudget>,
    #[cfg(test)] drop_probe: bool,
) -> Result<CentroidPage> {
    let payload = store.get(reference).await?;
    // The reservation is declared before the decoded records. Any complete or
    // partial decode/validation error destroys those records before its release.
    let reservation = budget
        .map(|budget| {
            let stats = packed_vectors::inspect_packed_records(&payload, id, schema, cursor)?;
            budget
                .retain_records(stats, schema.dimension)
                .map_err(Error::from)
        })
        .transpose()?;
    let records = packed_vectors::decode_packed_records(&payload, id, schema, cursor)?;
    #[cfg(test)]
    let drop_probe = drop_probe.then(|| {
        CentroidPageDropProbe(
            budget
                .expect("the centroid body-drop probe requires a reservation owner")
                .clone(),
        )
    });
    let body = CentroidPageBody {
        records,
        #[cfg(test)]
        _drop_probe: drop_probe,
    };
    for record in &body.records {
        validate_record(schema, cursor, record).map_err(|_| corrupt("invalid centroid record"))?;
    }
    Ok(CentroidPage {
        records: body.records,
        encoded_bytes: payload.len(),
        _reservation: reservation,
    })
}

pub(super) async fn verify(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    watermark: impl Fn(&ObjectRef) -> u64,
    clusters: &[Cluster],
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    let mut bytes = 0;
    for cluster in clusters {
        let mut cluster_records = Vec::new();
        for page in &cluster.pages {
            let max_bytes = match (page.key.rsplit('/').nth(2), page.key.rsplit('/').nth(3)) {
                (Some("scaled-postings" | "scaled-rerank"), _)
                | (_, Some("l1-postings" | "l1-rerank")) => {
                    s3v_format::layout::MAX_SCALED_FLAT_BYTES
                }
                (Some("packed-centroids"), _) => MAX_PACKED_CENTROID_BYTES,
                _ => MAX_BYTES,
            };
            let page = read_page(store, id, schema, watermark(page), page).await?;
            bytes += page.encoded_bytes as u64;
            if bytes > max_bytes {
                return Err(corrupt("centroid byte limit"));
            }
            for record in page.records {
                let canonical = records
                    .get(&record.document.key)
                    .filter(|entry| **entry == record);
                if let Some(canonical) = canonical.filter(|_| seen.insert(record.document.key)) {
                    cluster_records.push(canonical);
                } else {
                    return Err(corrupt(
                        "centroid records disagree with canonical checkpoint",
                    ));
                }
            }
        }
        if let Some(terms) = &cluster.filter_terms
            && summarize(cluster_records.clone()).as_ref() != Some(terms)
        {
            return Err(corrupt(
                "centroid filter terms disagree with canonical checkpoint",
            ));
        }
        if let Some(hints) = &cluster.filter_hints
            && summarize_hints(cluster_records) != *hints
        {
            return Err(corrupt(
                "centroid filter hints disagree with canonical checkpoint",
            ));
        }
    }
    if seen.len() != records.len() {
        return Err(corrupt("incomplete centroid record coverage"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn full_verification_rejects_a_missing_filter_term() {
        let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
            object_store::memory::InMemory::new(),
        ));
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: crate::model::Metric::Euclidean,
        };
        let records = BTreeMap::from([(
            "key".into(),
            VersionedDocument {
                sequence: 1,
                document: crate::model::Document {
                    key: "key".into(),
                    vector: vec![1.0],
                    text: None,
                    metadata: BTreeMap::from([("group".into(), json!("rare"))]),
                },
            },
        )]);
        let payload =
            s3v_format::checkpoint::encode_packed_pages(&id, &schema, 1, records.values())
                .unwrap()
                .remove(0)
                .0;
        let page = store.put("page", payload).await.unwrap();
        let mut cluster = Cluster {
            center: vec![1.0],
            encoding: None,
            rerank_pages: Vec::new(),
            pages: vec![page],
            filter_terms: Some(vec![]),
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        assert!(matches!(
            verify(
                &store,
                &id,
                &schema,
                |_| 1,
                std::slice::from_ref(&cluster),
                &records
            )
            .await,
            Err(Error::Corrupt(_))
        ));
        cluster.filter_terms = None;
        verify(&store, &id, &schema, |_| 1, &[cluster], &records)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn scaled_rerank_page_allows_1mib_while_legacy_centroid_rerank_caps_at_128kib() {
        let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
            object_store::memory::InMemory::new(),
        ));
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 768,
            metric: crate::model::Metric::Cosine,
        };
        let mut records = BTreeMap::new();
        for idx in 0..64usize {
            let key = format!("doc-{idx:03}");
            let mut vector = vec![0.0_f32; schema.dimension];
            vector[idx % schema.dimension] = 1.0;
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: (idx + 1) as u64,
                    document: crate::model::Document {
                        key,
                        vector,
                        text: None,
                        metadata: BTreeMap::new(),
                    },
                },
            );
        }
        let mut encoded = s3v_format::checkpoint::encode_packed_pages_with_limit(
            &id,
            &schema,
            64,
            records.values(),
            SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        assert_eq!(encoded.len(), 1);
        let (payload, _range) = encoded.remove(0);
        assert!(
            payload.len() > RERANK_BLOCK_BYTES && payload.len() <= SCALED_RERANK_BLOCK_BYTES,
            "expected encoded page size between 128 KiB and 1 MiB, got {}",
            payload.len()
        );

        let scaled_ref = store
            .put("checkpoints/epoch/scaled-rerank/65/0", payload.clone())
            .await
            .unwrap();
        let legacy_ref = store
            .put("checkpoints/epoch/centroid-rerank/0/0", payload)
            .await
            .unwrap();
        let workspace = crate::query::snapshot::compact_workspace_budget(
            16 * 1024 * 1024,
            std::sync::Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let index_cache = ColumnarRerankIndexCache::new();
        let selected_keys: [&str; 3] = ["doc-000", "doc-017", "doc-063"];
        let selected: Vec<SelectedRerankCandidate<'_>> = selected_keys
            .iter()
            .map(|&key| SelectedRerankCandidate {
                key,
                sequence: records[key].sequence,
                cluster_row: None,
            })
            .collect();
        let request = SelectedRerankRequest {
            selected: &selected,
            include_metadata: true,
            colocated_rerank: None,
            columnar_meta: None,
            range_descriptor: None,
            index_cache: &index_cache,
        };

        let full_scaled =
            read_rerank_page_with_workspace(&store, &id, &schema, 64, &scaled_ref, &workspace)
                .await
                .unwrap();
        assert_eq!(full_scaled.record_count(), records.len());

        let selected_scaled = read_rerank_page_selected_with_workspace(
            &store,
            &id,
            &schema,
            64,
            &scaled_ref,
            false,
            request,
            &workspace,
        )
        .await
        .unwrap();
        assert_eq!(selected_scaled.record_count(), selected.len());

        assert!(matches!(
            read_rerank_page_with_workspace(&store, &id, &schema, 64, &legacy_ref, &workspace)
                .await,
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            read_rerank_page_selected_with_workspace(
                &store,
                &id,
                &schema,
                64,
                &legacy_ref,
                false,
                request,
                &workspace
            )
            .await,
            Err(Error::Corrupt(_))
        ));
    }

    #[derive(Debug)]
    struct CountingObjectStore {
        inner: std::sync::Arc<object_store::memory::InMemory>,
        get_calls: std::sync::atomic::AtomicUsize,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        bytes_read: std::sync::atomic::AtomicUsize,
    }

    impl CountingObjectStore {
        fn new(inner: std::sync::Arc<object_store::memory::InMemory>) -> Self {
            Self {
                inner,
                get_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                bytes_read: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_calls.store(0, SeqCst);
            self.get_ranges_calls.store(0, SeqCst);
            self.bytes_read.store(0, SeqCst);
        }
    }

    impl std::fmt::Display for CountingObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingObjectStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for CountingObjectStore {
        async fn put_opts(
            &self,
            l: &object_store::path::Path,
            p: object_store::PutPayload,
            o: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }

        async fn put_multipart_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }

        async fn get_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use std::sync::atomic::Ordering::SeqCst;
            let is_head = o.head;
            let res = self.inner.get_opts(l, o).await?;
            if !is_head {
                self.get_calls.fetch_add(1, SeqCst);
                self.bytes_read
                    .fetch_add((res.range.end - res.range.start) as usize, SeqCst);
            }
            Ok(res)
        }

        async fn get_ranges(
            &self,
            l: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_ranges_calls.fetch_add(1, SeqCst);
            let chunks = self.inner.get_ranges(l, ranges).await?;
            let bytes: usize = chunks.iter().map(Bytes::len).sum();
            self.bytes_read.fetch_add(bytes, SeqCst);
            Ok(chunks)
        }

        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locs)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            p: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(p).await
        }

        async fn copy_opts(
            &self,
            f: &object_store::path::Path,
            t: &object_store::path::Path,
            o: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    #[tokio::test]
    async fn columnar_rerank_s3se_selective_range_read_and_index_cache() {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use std::sync::Arc;
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(object_store::memory::InMemory::new());
        let counting = Arc::new(CountingObjectStore::new(Arc::clone(&mem)));
        let id = IndexId {
            tenant: "tenant-col".into(),
            index: "index-col".into(),
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([3; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = crate::storage::ObjectStoreBlob::new(counting.clone()).with_encryption(codec);

        let schema = IndexSchema {
            version: 1,
            dimension: 768,
            metric: crate::model::Metric::Cosine,
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut records = BTreeMap::new();
        for idx in 0..240usize {
            let key = format!("col-doc-{idx:04}");
            let mut vector = Vec::with_capacity(schema.dimension);
            for _ in 0..schema.dimension {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let u = ((z ^ (z >> 31)) >> 40) as f32 / (1_u32 << 24) as f32;
                vector.push(u * 2.0 - 1.0);
            }
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: (idx + 1) as u64,
                    document: crate::model::Document {
                        key,
                        vector,
                        text: Some(format!("doc-text-{idx}")),
                        metadata: BTreeMap::from([("bucket".into(), json!(idx % 8))]),
                    },
                },
            );
        }

        let workspace = crate::query::snapshot::compact_workspace_budget(
            16 * 1024 * 1024,
            std::sync::Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let index_cache = ColumnarRerankIndexCache::new();

        for precision in [
            s3v_format::VectorStoragePrecision::F32,
            s3v_format::VectorStoragePrecision::F16,
        ] {
            index_cache.evict_tenant(&id.tenant);
            let doc_list: Vec<VersionedDocument> = records.values().cloned().collect();
            let page =
                s3v_format::encode_columnar_rerank_page(&id, &schema, 240, precision, &doc_list)
                    .unwrap();
            let key = format!(
                "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000002/l1-rerank/0/0/{}",
                id.tenant,
                id.index,
                if precision == s3v_format::VectorStoragePrecision::F32 {
                    0
                } else {
                    1
                }
            );
            let reference = store.put(&key, page).await.unwrap();

            // 1. Cold selective read: 1 header+chunk0 prefix GET + 1 batched range GET (< 75% of full page).
            counting.reset();
            let selected_first_keys = ["col-doc-0001", "col-doc-0199"];
            let selected_first: Vec<SelectedRerankCandidate<'_>> = selected_first_keys
                .iter()
                .map(|&key| SelectedRerankCandidate {
                    key,
                    sequence: records[key].sequence,
                    cluster_row: None,
                })
                .collect();
            let mut got_first = read_rerank_page_selected_with_workspace(
                &store,
                &id,
                &schema,
                240,
                &reference,
                true,
                SelectedRerankRequest {
                    selected: &selected_first,
                    include_metadata: true,
                    colocated_rerank: None,
                    columnar_meta: None,
                    range_descriptor: None,
                    index_cache: &index_cache,
                },
                &workspace,
            )
            .await
            .unwrap();
            assert_eq!(got_first.record_count(), 2);
            let cold_bytes = counting.bytes_read.load(SeqCst);
            let cold_get_calls = counting.get_calls.load(SeqCst);
            let cold_ranges_calls = counting.get_ranges_calls.load(SeqCst);
            assert!(
                cold_get_calls <= 1 && cold_ranges_calls >= 1,
                "expected 1 header+chunk0 GET + >=1 get_ranges call ({precision:?}), got get={cold_get_calls} ranges={cold_ranges_calls}"
            );
            assert!(
                cold_bytes < reference.bytes as usize * 3 / 4,
                "expected cold selective read ({precision:?}) to read much less than full object: read={cold_bytes} full={}",
                reference.bytes
            );

            let full_decoded = read_rerank_page(&store, &id, &schema, 240, &reference)
                .await
                .unwrap();
            let full_map: BTreeMap<String, VersionedDocument> = full_decoded
                .into_iter()
                .map(|r| (r.document.key.clone(), r))
                .collect();
            for key in &selected_first_keys {
                let expected = &full_map[*key];
                let actual = got_first.select_record(key, expected.sequence).unwrap();
                assert_eq!(actual, *expected);
            }

            // 2. Second selective read hits ColumnarRerankIndexCache + VerifiedEnvelopeHeaderCache:
            //    0 header GETs, 0 directory fetches, even fewer bytes!
            counting.reset();
            let selected_second = [SelectedRerankCandidate {
                key: "col-doc-0042",
                sequence: records["col-doc-0042"].sequence,
                cluster_row: None,
            }];
            let mut got_second = read_rerank_page_selected_with_workspace(
                &store,
                &id,
                &schema,
                240,
                &reference,
                true,
                SelectedRerankRequest {
                    selected: &selected_second,
                    include_metadata: true,
                    colocated_rerank: None,
                    columnar_meta: None,
                    range_descriptor: None,
                    index_cache: &index_cache,
                },
                &workspace,
            )
            .await
            .unwrap();
            assert_eq!(got_second.record_count(), 1);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert!(
                counting.bytes_read.load(SeqCst) < cold_bytes,
                "expected cached directory selective read to transfer fewer bytes than cold miss"
            );
            let expected_second = &full_map["col-doc-0042"];
            assert_eq!(
                got_second
                    .select_record("col-doc-0042", expected_second.sequence)
                    .unwrap(),
                *expected_second
            );
        }
    }

    struct PlaintextRangeRecorder<'a> {
        inner: &'a dyn BlobStore,
        get_calls: std::sync::atomic::AtomicUsize,
        range_calls: std::sync::atomic::AtomicUsize,
        recorded_ranges: parking_lot::Mutex<Vec<std::ops::Range<u64>>>,
    }

    impl<'a> PlaintextRangeRecorder<'a> {
        fn new(inner: &'a dyn BlobStore) -> Self {
            Self {
                inner,
                get_calls: std::sync::atomic::AtomicUsize::new(0),
                range_calls: std::sync::atomic::AtomicUsize::new(0),
                recorded_ranges: parking_lot::Mutex::new(Vec::new()),
            }
        }

        fn reset(&self) {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_calls.store(0, SeqCst);
            self.range_calls.store(0, SeqCst);
            self.recorded_ranges.lock().clear();
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for PlaintextRangeRecorder<'_> {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.get_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.get(reference).await
        }

        async fn get_plaintext_ranges(
            &self,
            reference: &ObjectRef,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            self.range_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.recorded_ranges.lock().extend(ranges.iter().cloned());
            self.inner.get_plaintext_ranges(reference, ranges).await
        }

        async fn get_plaintext_ranges_with_descriptor(
            &self,
            target: crate::storage::PlaintextRangeTarget<'_>,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            self.range_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.recorded_ranges.lock().extend(ranges.iter().cloned());
            self.inner
                .get_plaintext_ranges_with_descriptor(target, ranges)
                .await
        }
    }

    #[tokio::test]
    async fn direct_ordinal_s3vr_f16_2048_vectors_skips_prefix_and_metadata_and_rejects_seq_mismatch()
     {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use std::sync::Arc;
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(object_store::memory::InMemory::new());
        let counting = Arc::new(CountingObjectStore::new(Arc::clone(&mem)));
        let id = IndexId {
            tenant: "tenant-ord".into(),
            index: "index-ord".into(),
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([7; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = crate::storage::ObjectStoreBlob::new(counting.clone()).with_encryption(codec);
        let recorder = PlaintextRangeRecorder::new(&store);

        let schema = IndexSchema {
            version: 1,
            dimension: 208,
            metric: crate::model::Metric::Cosine,
        };
        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let mut docs = Vec::with_capacity(2048);
        for idx in 0..2048usize {
            let mut vector = Vec::with_capacity(schema.dimension);
            for _ in 0..schema.dimension {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let u = ((z ^ (z >> 31)) >> 40) as f32 / (1_u32 << 24) as f32;
                vector.push(u * 2.0 - 1.0);
            }
            docs.push(VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key: format!("ord-doc-{idx:04}"),
                    vector,
                    text: None,
                    metadata: BTreeMap::from([("b".into(), json!(idx % 16))]),
                },
            });
        }

        let encoded = s3v_format::encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            2048,
            s3v_format::VectorStoragePrecision::F16,
            docs.iter(),
            SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        assert_eq!(encoded.len(), 1);
        let (page_bytes, _range, meta) = &encoded[0];
        assert_eq!(meta.row_count, 2048);
        assert!(meta.total_plaintext_bytes > SMALL_RERANK_FULL_GET_THRESHOLD);

        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000009/l1-rerank/0/0/0",
            id.tenant, id.index
        );
        let reference = store.put(&key, page_bytes.clone()).await.unwrap();
        let workspace = crate::query::snapshot::compact_workspace_budget(
            16 * 1024 * 1024,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let index_cache = ColumnarRerankIndexCache::new();

        // Select 2 candidates spread across the 2,048-vector page with include_metadata=false.
        let picked = [12usize, 1024];
        let selected: Vec<SelectedRerankCandidate<'_>> = picked
            .iter()
            .map(|&idx| SelectedRerankCandidate {
                key: docs[idx].document.key.as_str(),
                sequence: docs[idx].sequence,
                cluster_row: Some(idx as u32),
            })
            .collect();

        counting.reset();
        recorder.reset();
        let mut got = read_rerank_page_selected_with_workspace(
            &recorder,
            &id,
            &schema,
            2048,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &selected,
                include_metadata: false,
                colocated_rerank: None,
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();

        assert_eq!(got.record_count(), picked.len());
        assert_eq!(recorder.get_calls.load(SeqCst), 0);
        assert_eq!(recorder.range_calls.load(SeqCst), 1);
        let ranges = recorder.recorded_ranges.lock().clone();
        assert_eq!(ranges.len(), picked.len() * 2);
        for range in &ranges {
            // Assert 0 prefix probes and 0 metadata ranges requested.
            assert!(range.start >= meta.sequences_offset);
            assert!(range.end <= meta.metadata_offsets_offset);
        }
        let bytes_read = counting.bytes_read.load(SeqCst);
        assert!(
            bytes_read * 4 < reference.bytes as usize,
            "expected >75% byte savings vs full page: read={bytes_read} full={}",
            reference.bytes
        );

        let full_decoded = read_rerank_page(&store, &id, &schema, 2048, &reference)
            .await
            .unwrap();
        for &idx in &picked {
            let record = got
                .select_record(docs[idx].document.key.as_str(), docs[idx].sequence)
                .unwrap();
            assert_eq!(record.document.vector, full_decoded[idx].document.vector);
            assert!(record.document.text.is_none());
            assert!(record.document.metadata.is_empty());
        }

        // Sequence mismatch must fail closed with Error::Corrupt.
        let bad_selected = [SelectedRerankCandidate {
            key: docs[12].document.key.as_str(),
            sequence: docs[12].sequence + 999,
            cluster_row: Some(12),
        }];
        let err = read_rerank_page_selected_with_workspace(
            &recorder,
            &id,
            &schema,
            2048,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &bad_selected,
                include_metadata: false,
                colocated_rerank: None,
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await;
        assert!(matches!(err, Err(Error::Corrupt(_))));
    }

    #[tokio::test]
    async fn direct_ordinal_medium_columnar_page_uses_ranges_under_quarter_and_full_get_above() {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use std::sync::Arc;
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(object_store::memory::InMemory::new());
        let counting = Arc::new(CountingObjectStore::new(Arc::clone(&mem)));
        let id = IndexId {
            tenant: "tenant-med".into(),
            index: "index-med".into(),
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([11; 32]))
                .unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = crate::storage::ObjectStoreBlob::new(counting.clone()).with_encryption(codec);
        let recorder = PlaintextRangeRecorder::new(&store);

        let schema = IndexSchema {
            version: 1,
            dimension: 208,
            metric: crate::model::Metric::Cosine,
        };
        let row_count = 280usize;
        let mut docs = Vec::with_capacity(row_count);
        for idx in 0..row_count {
            let vector = vec![((idx % 32) as f32) * 0.25_f32 + 1.0_f32; schema.dimension];
            docs.push(VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key: format!("med-doc-{idx:04}"),
                    vector,
                    text: None,
                    metadata: BTreeMap::from([("b".into(), json!(idx % 8))]),
                },
            });
        }

        let encoded = s3v_format::encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            row_count as u64,
            s3v_format::VectorStoragePrecision::F16,
            docs.iter(),
            SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        assert_eq!(encoded.len(), 1);
        let (page_bytes, _range, meta) = &encoded[0];
        assert_eq!(meta.row_count as usize, row_count);
        assert!(
            meta.total_plaintext_bytes > DIRECT_ORDINAL_FULL_GET_THRESHOLD
                && meta.total_plaintext_bytes <= SMALL_RERANK_FULL_GET_THRESHOLD,
            "expected ~128 KiB page in (64 KiB, 256 KiB], got {} bytes",
            meta.total_plaintext_bytes
        );

        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000010/l1-rerank/0/0/0",
            id.tenant, id.index
        );
        let reference = store.put(&key, page_bytes.clone()).await.unwrap();
        assert!(reference.bytes <= SMALL_RERANK_FULL_GET_THRESHOLD);

        let workspace = crate::query::snapshot::compact_workspace_budget(
            16 * 1024 * 1024,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let index_cache = ColumnarRerankIndexCache::new();
        let full_decoded = read_rerank_page(&store, &id, &schema, row_count as u64, &reference)
            .await
            .unwrap();

        // 1. Small candidate set (< 25% of rows) uses direct-ordinal get_plaintext_ranges.
        let small_picked = [3usize, 211];
        let small_selected: Vec<SelectedRerankCandidate<'_>> = small_picked
            .iter()
            .map(|&idx| SelectedRerankCandidate {
                key: docs[idx].document.key.as_str(),
                sequence: docs[idx].sequence,
                cluster_row: Some(idx as u32),
            })
            .collect();
        counting.reset();
        recorder.reset();
        let mut small_got = read_rerank_page_selected_with_workspace(
            &recorder,
            &id,
            &schema,
            row_count as u64,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &small_selected,
                include_metadata: false,
                colocated_rerank: None,
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
        assert_eq!(small_got.record_count(), small_picked.len());
        assert_eq!(recorder.get_calls.load(SeqCst), 0);
        assert_eq!(recorder.range_calls.load(SeqCst), 1);
        for &idx in &small_picked {
            let record = small_got
                .select_record(docs[idx].document.key.as_str(), docs[idx].sequence)
                .unwrap();
            assert_eq!(record.document.vector, full_decoded[idx].document.vector);
        }

        // 2. Selecting >= row_count / 4 rows falls back to a single whole-object get().
        let quarter_count = row_count / 4;
        let large_selected: Vec<SelectedRerankCandidate<'_>> = (0..quarter_count)
            .map(|idx| SelectedRerankCandidate {
                key: docs[idx].document.key.as_str(),
                sequence: docs[idx].sequence,
                cluster_row: Some(idx as u32),
            })
            .collect();
        counting.reset();
        recorder.reset();
        let mut large_got = read_rerank_page_selected_with_workspace(
            &recorder,
            &id,
            &schema,
            row_count as u64,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &large_selected,
                include_metadata: false,
                colocated_rerank: None,
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
        assert_eq!(large_got.record_count(), quarter_count);
        assert_eq!(recorder.get_calls.load(SeqCst), 1);
        assert_eq!(recorder.range_calls.load(SeqCst), 0);
        for idx in 0..quarter_count {
            let record = large_got
                .select_record(docs[idx].document.key.as_str(), docs[idx].sequence)
                .unwrap();
            assert_eq!(record.document.vector, full_decoded[idx].document.vector);
        }
    }

    #[tokio::test]
    async fn colocated_s3cb_roundtrip_cold_zero_rerank_gets_evicted_fallback_and_malformed_rejection()
     {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use std::sync::Arc;
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(object_store::memory::InMemory::new());
        let counting = Arc::new(CountingObjectStore::new(Arc::clone(&mem)));
        let id = IndexId {
            tenant: "tenant-s3cb".into(),
            index: "index-s3cb".into(),
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([9; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = crate::storage::ObjectStoreBlob::new(counting.clone()).with_encryption(codec);

        let schema = IndexSchema {
            version: 1,
            dimension: 256,
            metric: crate::model::Metric::Cosine,
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut docs = Vec::with_capacity(1280);
        for idx in 0..1280usize {
            let mut vector = Vec::with_capacity(schema.dimension);
            for _ in 0..schema.dimension {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let u = ((z ^ (z >> 31)) >> 40) as f32 / (1_u32 << 24) as f32;
                vector.push(u * 2.0 - 1.0);
            }
            docs.push(VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key: format!("cb-doc-{idx:04}"),
                    vector,
                    text: Some(format!("cb-text-{idx}")),
                    metadata: BTreeMap::from([("g".into(), json!(idx % 4))]),
                },
            });
        }

        let center = vec![0.0_f64; schema.dimension];
        let posting = compact_candidates::encode_with_metric(
            CompactEncoding::ExRaBitQ4,
            schema.metric,
            &center,
            schema.dimension,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let encoded_rerank = s3v_format::encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            1280,
            s3v_format::VectorStoragePrecision::F16,
            docs.iter(),
            SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        assert_eq!(encoded_rerank.len(), 1);
        let (rerank_bytes, _, meta) = &encoded_rerank[0];
        let colocated = s3v_format::encode_colocated_cluster_block(
            &posting,
            rerank_bytes,
            SCALED_RERANK_BLOCK_BYTES,
        )
        .unwrap();
        assert!(colocated.len() > SMALL_RERANK_FULL_GET_THRESHOLD as usize);

        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000010/l1-postings/0/0/0",
            id.tenant, id.index
        );
        let reference = store.put(&key, colocated.clone()).await.unwrap();

        let workspace = crate::query::snapshot::compact_workspace_budget(
            16 * 1024 * 1024,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let index_cache = ColumnarRerankIndexCache::new();
        let picked = [5usize, 640, 1250];
        let selected: Vec<SelectedRerankCandidate<'_>> = picked
            .iter()
            .map(|&idx| SelectedRerankCandidate {
                key: docs[idx].document.key.as_str(),
                sequence: docs[idx].sequence,
                cluster_row: Some(idx as u32),
            })
            .collect();

        // 1. Cold colocated in-memory read: 0 S3 GETs!
        let (_, rerank_range) = s3v_format::decode_colocated_cluster_block(&colocated).unwrap();
        let rerank_slice = colocated.slice(rerank_range);
        counting.reset();
        let mut cold_got = read_rerank_page_selected_with_workspace(
            &store,
            &id,
            &schema,
            1280,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &selected,
                include_metadata: false,
                colocated_rerank: Some(&rerank_slice),
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert_eq!(cold_got.record_count(), picked.len());
        for &idx in &picked {
            let rec = cold_got
                .select_record(docs[idx].document.key.as_str(), docs[idx].sequence)
                .unwrap();
            assert_eq!(rec.sequence, docs[idx].sequence);
        }

        // 2. Warm-evicted rerank fallback (colocated_rerank = None) unwraps S3CB\x01 via ranges.
        let recorder = PlaintextRangeRecorder::new(&store);
        counting.reset();
        recorder.reset();
        let mut evicted_got = read_rerank_page_selected_with_workspace(
            &recorder,
            &id,
            &schema,
            1280,
            &reference,
            true,
            SelectedRerankRequest {
                selected: &selected,
                include_metadata: true,
                colocated_rerank: None,
                columnar_meta: Some(meta),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
        assert_eq!(recorder.get_calls.load(SeqCst), 0);
        assert!(counting.get_calls.load(SeqCst) <= 1);
        assert!(counting.get_ranges_calls.load(SeqCst) >= 1);
        assert!(counting.bytes_read.load(SeqCst) < reference.bytes as usize);
        for &idx in &picked {
            let rec = evicted_got
                .select_record(docs[idx].document.key.as_str(), docs[idx].sequence)
                .unwrap();
            assert_eq!(rec.document.text, docs[idx].document.text);
        }

        // Full rerank read fallback on S3CB\x01 also unwraps cleanly.
        let full_unwrapped = read_rerank_page(&store, &id, &schema, 1280, &reference)
            .await
            .unwrap();
        assert_eq!(full_unwrapped.len(), docs.len());

        // 3. Malformed S3CB\x01 fails closed.
        let mut bad_colocated = colocated.to_vec();
        bad_colocated[6] ^= 0xff;
        let bad_key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000010/l1-postings/0/1/0",
            id.tenant, id.index
        );
        let bad_ref = store
            .put(&bad_key, Bytes::from(bad_colocated))
            .await
            .unwrap();
        assert!(matches!(
            read_rerank_page(&store, &id, &schema, 1280, &bad_ref).await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn fetch_ranges_chunked_executes_large_batches_concurrently_preserves_order_and_propagates_errors()
     {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering::SeqCst},
        };

        struct MockChunkedRangeStore {
            batches: parking_lot::Mutex<Vec<(u64, usize)>>,
            calls: AtomicUsize,
            in_flight: AtomicUsize,
            max_in_flight: AtomicUsize,
            hold_first_four: bool,
            fail_on_call: Option<usize>,
            gate_tx: tokio::sync::watch::Sender<bool>,
            gate_rx: tokio::sync::watch::Receiver<bool>,
        }

        impl MockChunkedRangeStore {
            fn new(hold_first_four: bool, fail_on_call: Option<usize>) -> Self {
                let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
                Self {
                    batches: parking_lot::Mutex::new(Vec::new()),
                    calls: AtomicUsize::new(0),
                    in_flight: AtomicUsize::new(0),
                    max_in_flight: AtomicUsize::new(0),
                    hold_first_four,
                    fail_on_call,
                    gate_tx,
                    gate_rx,
                }
            }
        }

        #[async_trait::async_trait]
        impl BlobStore for MockChunkedRangeStore {
            async fn put(&self, _key: &str, _bytes: Bytes) -> Result<ObjectRef> {
                unreachable!("put unused in MockChunkedRangeStore")
            }

            async fn get(&self, _reference: &ObjectRef) -> Result<Bytes> {
                unreachable!("get unused in MockChunkedRangeStore")
            }

            async fn get_plaintext_ranges(
                &self,
                _reference: &ObjectRef,
                ranges: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                let call_idx = self.calls.fetch_add(1, SeqCst);
                self.batches
                    .lock()
                    .push((ranges.first().map_or(0, |r| r.start), ranges.len()));

                let active = self.in_flight.fetch_add(1, SeqCst) + 1;
                self.max_in_flight.fetch_max(active, SeqCst);

                struct InFlightGuard<'a>(&'a AtomicUsize);
                impl Drop for InFlightGuard<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, SeqCst);
                    }
                }
                let _guard = InFlightGuard(&self.in_flight);

                if self.fail_on_call == Some(call_idx) {
                    return Err(Error::Dependency(format!(
                        "injected range batch failure at call {call_idx}"
                    )));
                }

                // Hold the first 4 batches behind an async release gate until released,
                // proving `buffered(4)` dispatches 4 concurrently while holding back the
                // 5th batch until a slot opens.
                if self.hold_first_four && call_idx < 4 {
                    let mut rx = self.gate_rx.clone();
                    tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        rx.wait_for(|&ready| ready),
                    )
                    .await
                    .unwrap_or_else(|e| {
                        panic!(
                            "expected release gate for held batch {call_idx}: {e} (calls={}, in_flight={}, max_in_flight={})",
                            self.calls.load(SeqCst),
                            self.in_flight.load(SeqCst),
                            self.max_in_flight.load(SeqCst)
                        )
                    })
                    .expect("watch channel open");
                }

                Ok(ranges
                    .iter()
                    .map(|r| Bytes::copy_from_slice(&r.start.to_le_bytes()))
                    .collect())
            }
        }

        let reference = ObjectRef {
            key: "v1/tenants/t/indexes/i/checkpoints/c/col.s3vr".into(),
            bytes: 1_000_000,
            sha256: "0".repeat(64),
        };
        let ranges: Vec<std::ops::Range<u64>> =
            (0..2_124_u64).map(|i| (i * 8)..(i * 8 + 8)).collect();

        // 1. Multi-batch path (> 512): 5 batches (512 * 4 + 76 = 2,124), concurrency capped at 4, exact order.
        let store = Arc::new(MockChunkedRangeStore::new(true, None));
        let target = crate::storage::PlaintextRangeTarget::new(&reference);
        let fut = fetch_ranges_chunked(store.as_ref(), target, &ranges);
        tokio::pin!(fut);

        assert!(futures::poll!(&mut fut).is_pending());
        assert!(futures::poll!(&mut fut).is_pending());
        assert_eq!(
            store.calls.load(SeqCst),
            4,
            "5th batch must not start while 4 batches are in flight"
        );
        assert_eq!(store.in_flight.load(SeqCst), 4);
        assert_eq!(store.max_in_flight.load(SeqCst), 4);

        let _ = store.gate_tx.send(true);
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), fut)
            .await
            .expect("timed out waiting for fetch_ranges_chunked completion")
            .unwrap();
        assert_eq!(got.len(), ranges.len());
        for (i, bytes) in got.iter().enumerate() {
            assert_eq!(bytes.as_ref(), &(i as u64 * 8).to_le_bytes());
        }
        assert_eq!(store.calls.load(SeqCst), 5);
        assert_eq!(store.in_flight.load(SeqCst), 0);
        assert_eq!(store.max_in_flight.load(SeqCst), 4);
        let mut recorded_batches = store.batches.lock().clone();
        recorded_batches.sort_by_key(|(start, _)| *start);
        assert_eq!(
            recorded_batches,
            vec![
                (0, 512),
                (512 * 8, 512),
                (1024 * 8, 512),
                (1536 * 8, 512),
                (2048 * 8, 76),
            ]
        );

        // 2. Single-batch fast path (<= 512) and empty path.
        assert!(
            fetch_ranges_chunked(store.as_ref(), target, &[])
                .await
                .unwrap()
                .is_empty()
        );
        let small_store = MockChunkedRangeStore::new(false, None);
        let small_got = fetch_ranges_chunked(&small_store, target, &ranges[..512])
            .await
            .unwrap();
        assert_eq!(small_got.len(), 512);
        assert_eq!(small_store.calls.load(SeqCst), 1);

        // 3. Error propagation when one chunk batch fails.
        let failing_store = MockChunkedRangeStore::new(false, Some(1));
        let err = fetch_ranges_chunked(&failing_store, target, &ranges)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Dependency(ref msg) if msg.contains("injected range batch failure at call 1")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn fetch_ranges_chunked_single_crypto_permit_serializes_without_capacity_error() {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use crate::storage::query::{DeadlineQueryStore, QueryStore, RootQueryStore};
        use object_store::ObjectStore;
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering::SeqCst},
        };

        #[derive(Debug)]
        struct BarrierRangeStore {
            inner: Arc<object_store::memory::InMemory>,
            get_ranges_calls: AtomicUsize,
            in_flight: AtomicUsize,
            max_in_flight: AtomicUsize,
            entered: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            release: tokio::sync::Notify,
        }

        impl std::fmt::Display for BarrierRangeStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "BarrierRangeStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for BarrierRangeStore {
            async fn put_opts(
                &self,
                l: &object_store::path::Path,
                p: object_store::PutPayload,
                o: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(l, p, o).await
            }

            async fn put_multipart_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(l, o).await
            }

            async fn get_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                self.inner.get_opts(l, o).await
            }

            async fn get_ranges(
                &self,
                l: &object_store::path::Path,
                ranges: &[std::ops::Range<u64>],
            ) -> object_store::Result<Vec<Bytes>> {
                struct InFlightGuard<'a>(&'a AtomicUsize);
                impl Drop for InFlightGuard<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, SeqCst);
                    }
                }
                let call = self.get_ranges_calls.fetch_add(1, SeqCst);
                let active = self.in_flight.fetch_add(1, SeqCst) + 1;
                let _guard = InFlightGuard(&self.in_flight);
                let mut prev = self.max_in_flight.load(SeqCst);
                while active > prev {
                    match self
                        .max_in_flight
                        .compare_exchange_weak(prev, active, SeqCst, SeqCst)
                    {
                        Ok(_) => break,
                        Err(actual) => prev = actual,
                    }
                }
                if call == 0 {
                    let notified = self.release.notified();
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    notified.await;
                }
                self.inner.get_ranges(l, ranges).await
            }

            fn delete_stream(
                &self,
                locs: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locs)
            }

            fn list(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                p: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(p).await
            }

            async fn copy_opts(
                &self,
                f: &object_store::path::Path,
                t: &object_store::path::Path,
                o: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(f, t, o).await
            }
        }

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let barrier = Arc::new(BarrierRangeStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            get_ranges_calls: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            entered: std::sync::Mutex::new(Some(entered_tx)),
            release: tokio::sync::Notify::new(),
        });
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([31; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys).with_operation_limit(1));
        let store = crate::storage::ObjectStoreBlob::new(barrier.clone()).with_encryption(codec);

        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut raw = Vec::with_capacity(256 * 1024);
        while raw.len() < 256 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            raw.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload = Bytes::from(raw);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000007/l1-rerank/0/0/0";
        let reference = store.put(key, payload.clone()).await.unwrap();

        let deadline_store = DeadlineQueryStore {
            store: &store,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(10),
            posting_wait: std::time::Duration::ZERO,
        };
        let root_query_store = RootQueryStore::new(&deadline_store);
        let query_store = QueryStore::new(&root_query_store);
        assert_eq!(store.max_concurrent_range_batches(), 1);
        assert_eq!(deadline_store.max_concurrent_range_batches(), 1);
        assert_eq!(query_store.max_concurrent_range_batches(), 1);

        // 514 ranges across 2 batches (512 + 2) spanning bytes >= 80 KiB (past chunk 0 prefetch)
        // so batch 1 hits `BarrierRangeStore::get_ranges` while holding the sole crypto permit.
        let base = 80 * 1024_u64;
        let ranges: Vec<std::ops::Range<u64>> = (0..514_u64)
            .map(|i| (base + i * 8)..(base + i * 8 + 8))
            .collect();

        let read_fut = fetch_ranges_chunked(
            &query_store,
            crate::storage::PlaintextRangeTarget::new(&reference),
            &ranges,
        );
        let coord = async {
            entered_rx
                .await
                .expect("first batch must reach BarrierRangeStore::get_ranges");
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert_eq!(barrier.in_flight.load(SeqCst), 1);
            assert_eq!(barrier.max_in_flight.load(SeqCst), 1);
            assert_eq!(barrier.get_ranges_calls.load(SeqCst), 1);
            barrier.release.notify_waiters();
        };

        let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(read_fut, coord)
        })
        .await
        .expect("single-permit fetch_ranges_chunked timed out");
        let slices = result.expect("single crypto permit must serialize without capacity error");
        assert_eq!(slices.len(), ranges.len());
        for (range, got) in ranges.iter().zip(slices.iter()) {
            assert_eq!(
                got.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(barrier.max_in_flight.load(SeqCst), 1);
        assert_eq!(barrier.get_ranges_calls.load(SeqCst), 2);
    }

    #[tokio::test]
    async fn fetch_ranges_chunked_single_kms_permit_serializes_without_capacity_error() {
        use crate::crypto::EnvelopeCodec;
        use crate::kms::{DecryptedKey, GeneratedKey, KmsClient, KmsFailure, KmsKeyManager};
        use crate::storage::query::{DeadlineQueryStore, QueryStore, RootQueryStore};
        use aes_gcm::{
            Aes256Gcm, KeyInit, Nonce,
            aead::{Aead, Payload},
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering::SeqCst},
        };

        struct BarrierKmsClient {
            kek: [u8; 32],
            decrypt_calls: AtomicUsize,
            in_flight: AtomicUsize,
            max_in_flight: AtomicUsize,
            entered: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            release: tokio::sync::Notify,
        }

        impl BarrierKmsClient {
            fn aad(context: &std::collections::BTreeMap<String, String>) -> Vec<u8> {
                let mut aad = Vec::new();
                for (k, v) in context {
                    aad.extend_from_slice(&(k.len() as u32).to_le_bytes());
                    aad.extend_from_slice(k.as_bytes());
                    aad.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    aad.extend_from_slice(v.as_bytes());
                }
                aad
            }
        }

        #[async_trait::async_trait]
        impl KmsClient for BarrierKmsClient {
            async fn generate(
                &self,
                key_arn: &str,
                context: std::collections::BTreeMap<String, String>,
            ) -> std::result::Result<GeneratedKey, KmsFailure> {
                let dek = [0x42u8; 32];
                let cipher = Aes256Gcm::new_from_slice(&self.kek).unwrap();
                let nonce = [0x11u8; 12];
                let ct = cipher
                    .encrypt(
                        (&nonce).into(),
                        Payload {
                            msg: &dek,
                            aad: &Self::aad(&context),
                        },
                    )
                    .map_err(|_| KmsFailure::Unavailable)?;
                let mut wrapped = nonce.to_vec();
                wrapped.extend_from_slice(&ct);
                Ok(GeneratedKey {
                    key_id: key_arn.to_string(),
                    plaintext: zeroize::Zeroizing::new(dek.to_vec()),
                    ciphertext: wrapped,
                })
            }

            async fn decrypt(
                &self,
                key_arn: &str,
                ciphertext: &[u8],
                context: std::collections::BTreeMap<String, String>,
            ) -> std::result::Result<DecryptedKey, KmsFailure> {
                struct Guard<'a>(&'a AtomicUsize);
                impl Drop for Guard<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, SeqCst);
                    }
                }
                let call = self.decrypt_calls.fetch_add(1, SeqCst);
                let active = self.in_flight.fetch_add(1, SeqCst) + 1;
                let _guard = Guard(&self.in_flight);
                let mut prev = self.max_in_flight.load(SeqCst);
                while active > prev {
                    match self
                        .max_in_flight
                        .compare_exchange_weak(prev, active, SeqCst, SeqCst)
                    {
                        Ok(_) => break,
                        Err(actual) => prev = actual,
                    }
                }
                if call == 0 {
                    let notified = self.release.notified();
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    notified.await;
                }
                let cipher = Aes256Gcm::new_from_slice(&self.kek).unwrap();
                let nonce = Nonce::try_from(&ciphertext[..12]).map_err(|_| KmsFailure::Denied)?;
                let pt = cipher
                    .decrypt(
                        &nonce,
                        Payload {
                            msg: &ciphertext[12..],
                            aad: &Self::aad(&context),
                        },
                    )
                    .map_err(|_| KmsFailure::Denied)?;
                Ok(DecryptedKey {
                    key_id: key_arn.to_string(),
                    plaintext: zeroize::Zeroizing::new(pt),
                })
            }
        }

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let kms_client = Arc::new(BarrierKmsClient {
            kek: [0x5Au8; 32],
            decrypt_calls: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            entered: std::sync::Mutex::new(Some(entered_tx)),
            release: tokio::sync::Notify::new(),
        });
        let key_arn = "arn:aws:kms:us-east-1:123456789012:key/00000000-0000-4000-8000-000000000001";
        let kms = Arc::new(
            KmsKeyManager::new(
                "tenant".into(),
                key_arn.into(),
                vec![key_arn.into()],
                kms_client.clone(),
            )
            .unwrap()
            .with_admission_limit(1),
        );
        let codec = Arc::new(EnvelopeCodec::new(kms).with_operation_limit(4));
        let mem = Arc::new(object_store::memory::InMemory::new());
        let store = crate::storage::ObjectStoreBlob::new(mem).with_encryption(codec);

        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let mut raw = Vec::with_capacity(256 * 1024);
        while raw.len() < 256 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            raw.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload = Bytes::from(raw);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000008/l1-rerank/0/0/0";
        let reference = store.put(key, payload.clone()).await.unwrap();

        let deadline_store = DeadlineQueryStore {
            store: &store,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(10),
            posting_wait: std::time::Duration::ZERO,
        };
        let root_query_store = RootQueryStore::new(&deadline_store);
        let query_store = QueryStore::new(&root_query_store);
        assert_eq!(store.max_concurrent_range_batches(), 1);
        assert_eq!(query_store.max_concurrent_range_batches(), 1);

        let base = 80 * 1024_u64;
        let ranges: Vec<std::ops::Range<u64>> = (0..514_u64)
            .map(|i| (base + i * 8)..(base + i * 8 + 8))
            .collect();

        let read_fut = fetch_ranges_chunked(
            &query_store,
            crate::storage::PlaintextRangeTarget::new(&reference),
            &ranges,
        );
        let coord = async {
            entered_rx
                .await
                .expect("first batch must enter KMS decrypt barrier");
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert_eq!(kms_client.in_flight.load(SeqCst), 1);
            assert_eq!(kms_client.max_in_flight.load(SeqCst), 1);
            kms_client.release.notify_waiters();
        };

        let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(read_fut, coord)
        })
        .await
        .expect("single-KMS-permit fetch_ranges_chunked timed out");
        let slices = result.expect("single KMS permit must serialize without Capacity(KMS calls)");
        assert_eq!(slices.len(), ranges.len());
        for (range, got) in ranges.iter().zip(slices.iter()) {
            assert_eq!(
                got.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(kms_client.max_in_flight.load(SeqCst), 1);
        assert_eq!(kms_client.decrypt_calls.load(SeqCst), 2);
    }

    #[tokio::test]
    async fn fetch_ranges_chunked_single_disk_permit_serves_locally_without_remote_fallback() {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
        use crate::storage::query::{DeadlineQueryStore, QueryStore, RootQueryStore};
        use object_store::ObjectStore;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        };

        #[derive(Debug)]
        struct ToggleRemoteStore {
            inner: Arc<object_store::memory::InMemory>,
            fail_reads: AtomicBool,
            get_calls: AtomicUsize,
            get_ranges_calls: AtomicUsize,
        }

        impl std::fmt::Display for ToggleRemoteStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "ToggleRemoteStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for ToggleRemoteStore {
            async fn put_opts(
                &self,
                l: &object_store::path::Path,
                p: object_store::PutPayload,
                o: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(l, p, o).await
            }

            async fn put_multipart_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(l, o).await
            }

            async fn get_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                self.get_calls.fetch_add(1, SeqCst);
                if self.fail_reads.load(SeqCst) {
                    return Err(object_store::Error::Generic {
                        store: "toggle_remote",
                        source: "remote unavailable".into(),
                    });
                }
                self.inner.get_opts(l, o).await
            }

            async fn get_ranges(
                &self,
                l: &object_store::path::Path,
                ranges: &[std::ops::Range<u64>],
            ) -> object_store::Result<Vec<Bytes>> {
                self.get_ranges_calls.fetch_add(1, SeqCst);
                if self.fail_reads.load(SeqCst) {
                    return Err(object_store::Error::Generic {
                        store: "toggle_remote",
                        source: "remote unavailable".into(),
                    });
                }
                self.inner.get_ranges(l, ranges).await
            }

            fn delete_stream(
                &self,
                locs: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locs)
            }

            fn list(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                p: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(p).await
            }

            async fn copy_opts(
                &self,
                f: &object_store::path::Path,
                t: &object_store::path::Path,
                o: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(f, t, o).await
            }
        }

        let remote = Arc::new(ToggleRemoteStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            fail_reads: AtomicBool::new(false),
            get_calls: AtomicUsize::new(0),
            get_ranges_calls: AtomicUsize::new(0),
        });
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([39; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys).with_operation_limit(4));
        let disk_dir = tempfile::tempdir().unwrap();
        let store = crate::storage::ObjectStoreBlob::new(remote.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_concurrency(1)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits {
                    capacity_bytes: 8 * 1024 * 1024,
                    minimum_available_bytes: 0,
                },
            )
            .unwrap();

        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut raw = Vec::with_capacity(256 * 1024);
        while raw.len() < 256 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            raw.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload = Bytes::from(raw);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000009/l1-rerank/0/0/0";
        let reference = store.put(key, payload.clone()).await.unwrap();
        assert_eq!(store.get(&reference).await.unwrap(), payload);
        store.checkpoint_disk_cache_idle().await;
        assert!(store.checkpoint_cached_on_disk(&reference));

        remote.fail_reads.store(true, SeqCst);
        remote.get_calls.store(0, SeqCst);
        remote.get_ranges_calls.store(0, SeqCst);

        let deadline_store = DeadlineQueryStore {
            store: &store,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(10),
            posting_wait: std::time::Duration::ZERO,
        };
        let root_query_store = RootQueryStore::new(&deadline_store);
        let query_store = QueryStore::new(&root_query_store);
        assert_eq!(store.max_concurrent_range_batches(), 1);
        assert_eq!(query_store.max_concurrent_range_batches(), 1);

        let base = 80 * 1024_u64;
        let ranges: Vec<std::ops::Range<u64>> = (0..514_u64)
            .map(|i| (base + i * 8)..(base + i * 8 + 8))
            .collect();
        let slices = fetch_ranges_chunked(
            &query_store,
            crate::storage::PlaintextRangeTarget::new(&reference),
            &ranges,
        )
        .await
        .expect("single disk permit must serialize locally without remote fallback");
        assert_eq!(slices.len(), ranges.len());
        for (range, got) in ranges.iter().zip(slices.iter()) {
            assert_eq!(
                got.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(remote.get_calls.load(SeqCst), 0);
        assert_eq!(remote.get_ranges_calls.load(SeqCst), 0);
    }
}

#[cfg(test)]
mod upload_window_tests;
