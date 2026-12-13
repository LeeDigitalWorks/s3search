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
    let reservation = workspace
        .map(|workspace| {
            let stats = packed_vectors::inspect_packed_records(&payload, id, schema, cursor)?;
            workspace
                .retain_page_records(stats, schema.dimension, CompactPageKind::LocalRerank)
                .map_err(Error::from)
        })
        .transpose()?;
    let records = packed_vectors::decode_packed_records(&payload, id, schema, cursor)?;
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

pub(crate) async fn read_rerank_page_selected_with_workspace(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    reference: &ObjectRef,
    selected_keys: &BTreeSet<&str>,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<CompactPageRecords> {
    let payload = store.get(reference).await?;
    if payload.len() > max_rerank_block_bytes(reference) {
        return Err(corrupt("rerank page exceeds block limit"));
    }
    let (records, reservation) = s3v_format::checkpoint::decode_packed_selected_keys_with_admit(
        &payload,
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
}

#[cfg(test)]
mod upload_window_tests;
