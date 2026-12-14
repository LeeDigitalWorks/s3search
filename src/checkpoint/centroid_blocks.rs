use super::*;
use s3v_query::snapshot::{
    CompactPageKind, CompactPageRecords, CompactWorkspaceReservation, SharedCompactWorkspaceBudget,
    SharedDecodedCentroidPageBudget,
};

pub(super) const MANIFEST_VERSION: u32 = 3;
pub(crate) const MAX_PAGES: usize = s3v_format::layout::MAX_CENTROID_PAGES;
pub(crate) const MAX_BYTES: u64 = s3v_format::layout::MAX_CENTROID_BYTES;
pub(super) const RERANK_BLOCK_BYTES: usize = 128 * 1024;
pub(super) const SCALED_RERANK_BLOCK_BYTES: usize = s3v_format::layout::MAX_BATCH_BYTES;
const COLUMNAR_RERANK_PREFIX_PROBE_BYTES: u64 = 64 * 1024;
const SMALL_RERANK_FULL_GET_THRESHOLD: u64 = 256 * 1024;
const MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES: usize = 4_096;

struct CachedColumnarRerankIndex {
    header: s3v_format::ColumnarRerankHeader,
    keys: Vec<String>,
    sequences: Vec<u64>,
}

fn columnar_rerank_index_cache()
-> &'static parking_lot::Mutex<lru::LruCache<String, std::sync::Arc<CachedColumnarRerankIndex>>> {
    static CACHE: std::sync::OnceLock<
        parking_lot::Mutex<lru::LruCache<String, std::sync::Arc<CachedColumnarRerankIndex>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        parking_lot::Mutex::new(lru::LruCache::new(
            std::num::NonZeroUsize::new(MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES)
                .expect("non-zero columnar index cache capacity"),
        ))
    })
}

pub(crate) fn evict_columnar_rerank_index_cache_for_tenant(tenant: &str) {
    let mut cache = columnar_rerank_index_cache().lock();
    let keys: Vec<String> = cache
        .iter()
        .filter(|&(_key, entry)| entry.header.index.tenant == tenant)
        .map(|(key, _)| key.clone())
        .collect();
    for key in keys {
        cache.pop(&key);
    }
}

fn max_rerank_block_bytes(reference: &ObjectRef) -> usize {
    if reference.key.contains("/scaled-rerank/") || reference.key.contains("/l1-rerank/") {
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
    let payload = store.get(reference).await?;
    if payload.len() > max_rerank_block_bytes(reference) {
        return Err(corrupt("rerank page exceeds block limit"));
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

fn lookup_columnar_rerank_index(
    reference: &ObjectRef,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Option<std::sync::Arc<CachedColumnarRerankIndex>> {
    let mut cache = columnar_rerank_index_cache().lock();
    let entry = cache.get(&reference.sha256)?;
    if entry.header.index == *id
        && entry.header.schema == *schema
        && entry.header.cursor == cursor
        && entry.header.total_bytes <= max_rerank_block_bytes(reference) as u64
    {
        Some(std::sync::Arc::clone(entry))
    } else {
        None
    }
}

fn build_and_cache_columnar_index(
    reference: &ObjectRef,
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
    let entry = std::sync::Arc::new(CachedColumnarRerankIndex {
        header,
        keys,
        sequences,
    });
    columnar_rerank_index_cache()
        .lock()
        .put(reference.sha256.clone(), std::sync::Arc::clone(&entry));
    Ok(entry)
}

fn locate_selected_columnar_rows(keys: &[String], selected_keys: &BTreeSet<&str>) -> Vec<usize> {
    let mut rows = Vec::with_capacity(selected_keys.len());
    for &key in selected_keys {
        if let Ok(idx) = keys.binary_search_by(|k| k.as_str().cmp(key)) {
            rows.push(idx);
        }
    }
    rows
}

fn decode_packed_selected_with_workspace(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    selected_keys: &BTreeSet<&str>,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let (records, reservation) = s3v_format::checkpoint::decode_packed_selected_keys_with_admit(
        payload,
        id,
        schema,
        cursor,
        selected_keys,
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

fn materialize_selected_columnar_rows(
    schema: &IndexSchema,
    cursor: u64,
    index: &CachedColumnarRerankIndex,
    matched_rows: &[usize],
    vec_slices: &[&[u8]],
    meta_slices: &[&[u8]],
    reservation: CompactWorkspaceReservation,
) -> Result<CompactPageRecords> {
    if matched_rows.len() != vec_slices.len() || matched_rows.len() != meta_slices.len() {
        return Err(corrupt("columnar selected row slice count mismatch"));
    }
    let mut records = BTreeMap::new();
    let mut prev_key: Option<&str> = None;
    let mut seen_seq = BTreeSet::new();
    for ((&row_idx, &vec_slice), &meta_slice) in matched_rows
        .iter()
        .zip(vec_slices.iter())
        .zip(meta_slices.iter())
    {
        let key = index.keys[row_idx].as_str();
        let sequence = index.sequences[row_idx];
        if prev_key.is_some_and(|prev| prev >= key) || !seen_seq.insert(sequence) {
            return Err(corrupt("rerank records are not unique and ordered"));
        }
        prev_key = Some(key);
        let vector = s3v_format::decode_columnar_vector_slice(
            vec_slice,
            index.header.schema.dimension,
            index.header.precision,
        )
        .map_err(Error::from)?;
        let row_meta =
            s3v_format::decode_columnar_metadata_slice(meta_slice).map_err(Error::from)?;
        let record = VersionedDocument {
            sequence,
            document: crate::model::Document {
                key: key.to_owned(),
                vector,
                text: row_meta.text,
                metadata: row_meta.metadata,
            },
        };
        validate_record(schema, cursor, &record).map_err(|_| corrupt("invalid rerank record"))?;
        records.insert(record.document.key.clone(), record);
    }
    Ok(CompactPageRecords::new(records, reservation))
}

#[allow(clippy::too_many_arguments)]
async fn fetch_selected_columnar_rows(
    store: &dyn BlobStore,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    index: &CachedColumnarRerankIndex,
    selected_keys: &BTreeSet<&str>,
    workspace: &SharedCompactWorkspaceBudget,
    cold_prefix: Option<&Bytes>,
) -> Result<CompactPageRecords> {
    let matched_rows = locate_selected_columnar_rows(&index.keys, selected_keys);
    if matched_rows.is_empty() {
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
        return Ok(CompactPageRecords::new(BTreeMap::new(), reservation));
    }

    let header = &index.header;
    let prefix_len = cold_prefix.map_or(0_u64, |p| p.len() as u64);
    let mut vec_ranges = Vec::with_capacity(matched_rows.len());
    let mut preloaded_vecs: Vec<Option<Bytes>> = Vec::with_capacity(matched_rows.len());
    let mut missing_vec_positions = Vec::new();
    for &row_idx in &matched_rows {
        let range = header.vector_row_range(row_idx).map_err(Error::from)?;
        if let Some(prefix) = cold_prefix
            && range.end <= prefix_len
        {
            preloaded_vecs.push(Some(prefix.slice(range.start as usize..range.end as usize)));
        } else {
            missing_vec_positions.push(preloaded_vecs.len());
            preloaded_vecs.push(None);
            vec_ranges.push(range);
        }
    }

    if header.metadata_blob_len == 0 {
        let mut fetched_vecs = Vec::with_capacity(vec_ranges.len());
        for chunk in vec_ranges.chunks(512) {
            fetched_vecs.extend(store.get_plaintext_ranges(reference, chunk).await?);
        }
        if fetched_vecs.len() != missing_vec_positions.len() {
            return Err(corrupt("columnar vector range count mismatch"));
        }
        for (pos, vec_bytes) in missing_vec_positions.into_iter().zip(fetched_vecs) {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        let key_bytes: usize = matched_rows.iter().map(|&idx| index.keys[idx].len()).sum();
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
        let empty_meta: Vec<&[u8]> = vec![b"{}"; matched_rows.len()];
        return materialize_selected_columnar_rows(
            schema,
            cursor,
            index,
            &matched_rows,
            &vec_refs,
            &empty_meta,
            reservation,
        );
    }

    let meta_tail_len = header
        .total_bytes
        .saturating_sub(header.metadata_offsets_offset);
    if meta_tail_len <= COLUMNAR_RERANK_PREFIX_PROBE_BYTES && vec_ranges.len() < 512 {
        let mut batch_ranges = vec_ranges;
        batch_ranges.push(header.metadata_offsets_offset..header.total_bytes);
        let mut fetched = store.get_plaintext_ranges(reference, &batch_ranges).await?;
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
        let mut key_bytes = 0usize;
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
            key_bytes = key_bytes
                .checked_add(index.keys[row_idx].len())
                .ok_or_else(|| corrupt("columnar key size overflow"))?;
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
        return materialize_selected_columnar_rows(
            schema,
            cursor,
            index,
            &matched_rows,
            &vec_refs,
            &meta_slices,
            reservation,
        );
    }

    let meta_ranges = if matched_rows.len() <= 256 && vec_ranges.len() + matched_rows.len() <= 512 {
        let mut batch_ranges = vec_ranges;
        let vec_count = batch_ranges.len();
        for &row_idx in &matched_rows {
            batch_ranges.push(
                header
                    .metadata_offset_entry_range(row_idx)
                    .map_err(Error::from)?,
            );
        }
        let fetched = store.get_plaintext_ranges(reference, &batch_ranges).await?;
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
            .get_plaintext_ranges(reference, &[header.metadata_offsets_range()])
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
        let mut fetched_vecs = Vec::with_capacity(vec_ranges.len());
        for chunk in vec_ranges.chunks(512) {
            fetched_vecs.extend(store.get_plaintext_ranges(reference, chunk).await?);
        }
        if fetched_vecs.len() != missing_vec_positions.len() {
            return Err(corrupt("columnar vector range count mismatch"));
        }
        for (pos, vec_bytes) in missing_vec_positions.into_iter().zip(fetched_vecs) {
            preloaded_vecs[pos] = Some(vec_bytes);
        }
        meta_ranges
    };

    let key_bytes: usize = matched_rows.iter().map(|&idx| index.keys[idx].len()).sum();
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
            non_empty_ranges.push(r.clone());
        }
    }
    let mut fetched_meta = Vec::with_capacity(non_empty_ranges.len());
    for chunk in non_empty_ranges.chunks(512) {
        fetched_meta.extend(store.get_plaintext_ranges(reference, chunk).await?);
    }
    if fetched_meta.len() != non_empty_positions.len() {
        return Err(corrupt("columnar metadata range count mismatch"));
    }
    for (pos, slice) in non_empty_positions.into_iter().zip(fetched_meta) {
        meta_slices[pos] = slice;
    }

    let vec_refs: Vec<&[u8]> = preloaded_vecs
        .iter()
        .map(|opt| opt.as_ref().expect("populated vector slice").as_ref())
        .collect();
    let meta_refs: Vec<&[u8]> = meta_slices.iter().map(Bytes::as_ref).collect();
    materialize_selected_columnar_rows(
        schema,
        cursor,
        index,
        &matched_rows,
        &vec_refs,
        &meta_refs,
        reservation,
    )
}

pub(crate) async fn read_rerank_page_selected_with_workspace(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    selected_keys: &BTreeSet<&str>,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    if let Some(index) = lookup_columnar_rerank_index(reference, id, schema, cursor) {
        return fetch_selected_columnar_rows(
            store,
            schema,
            cursor,
            reference,
            &index,
            selected_keys,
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
        if !payload.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
            return decode_packed_selected_with_workspace(
                &payload,
                id,
                schema,
                cursor,
                selected_keys,
                workspace,
            );
        }
        let header =
            s3v_format::ColumnarRerankHeader::parse_prefix_for_scope(&payload, id, schema, cursor)
                .map_err(Error::from)?;
        if header.total_bytes > max_rerank_block_bytes(reference) as u64
            || payload.len() as u64 != header.total_bytes
        {
            return Err(corrupt("columnar rerank page length mismatch"));
        }
        let ks_range = header.keys_and_sequences_range();
        let ks_slice = payload
            .get(ks_range.start as usize..ks_range.end as usize)
            .ok_or_else(|| corrupt("columnar keys_and_sequences out of bounds"))?;
        let index = build_and_cache_columnar_index(reference, header, ks_slice)?;
        let matched_rows = locate_selected_columnar_rows(&index.keys, selected_keys);
        let meta_offsets_range = index.header.metadata_offsets_range();
        let meta_offsets = payload
            .get(meta_offsets_range.start as usize..meta_offsets_range.end as usize)
            .ok_or_else(|| corrupt("columnar metadata_offsets out of bounds"))?;
        let mut vec_refs = Vec::with_capacity(matched_rows.len());
        let mut meta_refs = Vec::with_capacity(matched_rows.len());
        let mut key_bytes = 0usize;
        let mut meta_bytes = 0usize;
        for &row_idx in &matched_rows {
            let v_range = index
                .header
                .vector_row_range(row_idx)
                .map_err(Error::from)?;
            let v_slice = payload
                .get(v_range.start as usize..v_range.end as usize)
                .ok_or_else(|| corrupt("columnar vector slice out of bounds"))?;
            let m_range = index
                .header
                .metadata_row_range(row_idx, meta_offsets)
                .map_err(Error::from)?;
            let m_slice = payload
                .get(m_range.start as usize..m_range.end as usize)
                .ok_or_else(|| corrupt("columnar metadata slice out of bounds"))?;
            key_bytes = key_bytes
                .checked_add(index.keys[row_idx].len())
                .ok_or_else(|| corrupt("columnar key size overflow"))?;
            meta_bytes = meta_bytes
                .checked_add(m_slice.len())
                .ok_or_else(|| corrupt("columnar metadata size overflow"))?;
            vec_refs.push(v_slice);
            meta_refs.push(m_slice);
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
        return materialize_selected_columnar_rows(
            schema,
            cursor,
            &index,
            &matched_rows,
            &vec_refs,
            &meta_refs,
            reservation,
        );
    }

    let prefix_probe = reference.bytes.min(COLUMNAR_RERANK_PREFIX_PROBE_BYTES);
    let mut prefix_slices = store
        .get_plaintext_ranges(reference, std::slice::from_ref(&(0..prefix_probe)))
        .await?;
    let prefix = prefix_slices
        .pop()
        .ok_or_else(|| corrupt("missing columnar rerank prefix slice"))?;
    if !prefix.starts_with(s3v_format::COLUMNAR_RERANK_MAGIC) {
        let payload = store.get(reference).await?;
        if payload.len() > max_rerank_block_bytes(reference) {
            return Err(corrupt("rerank page exceeds block limit"));
        }
        return decode_packed_selected_with_workspace(
            &payload,
            id,
            schema,
            cursor,
            selected_keys,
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
        build_and_cache_columnar_index(reference, header, ks_slice)?
    } else {
        let fetched_end = prefix.len() as u64;
        let mut tail_slices = store
            .get_plaintext_ranges(
                reference,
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
        build_and_cache_columnar_index(reference, header, &combined)?
    };

    fetch_selected_columnar_rows(
        store,
        schema,
        cursor,
        reference,
        &index,
        selected_keys,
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
        let selected: BTreeSet<&str> = ["doc-000", "doc-017", "doc-063"].into_iter().collect();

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
            &selected,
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
                &selected,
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
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();

        for precision in [
            s3v_format::VectorStoragePrecision::F32,
            s3v_format::VectorStoragePrecision::F16,
        ] {
            evict_columnar_rerank_index_cache_for_tenant(&id.tenant);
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
            let selected_first: BTreeSet<&str> =
                ["col-doc-0001", "col-doc-0199"].into_iter().collect();
            let mut got_first = read_rerank_page_selected_with_workspace(
                &store,
                &id,
                &schema,
                240,
                &reference,
                &selected_first,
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
            for key in &selected_first {
                let expected = &full_map[*key];
                let actual = got_first.select_record(key, expected.sequence).unwrap();
                assert_eq!(actual, *expected);
            }

            // 2. Second selective read hits ColumnarRerankIndexCache + VerifiedEnvelopeHeaderCache:
            //    0 header GETs, 0 directory fetches, even fewer bytes!
            counting.reset();
            let selected_second: BTreeSet<&str> = ["col-doc-0042"].into_iter().collect();
            let mut got_second = read_rerank_page_selected_with_workspace(
                &store,
                &id,
                &schema,
                240,
                &reference,
                &selected_second,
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
}

#[cfg(test)]
mod upload_window_tests;
