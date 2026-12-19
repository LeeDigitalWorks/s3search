//! Bounded `K`-shard fan-out and deterministic merge helpers for logical indexes.
//!
//! Single-shard indexes (`!record.is_sharded()`) never enter this module.
use super::{
    Api, ApiResult,
    native::{
        NativeQueryHit, NativeQueryMode, NativeQueryRequest, NativeQueryResponse, QueryMeterStats,
        compute_facets,
    },
    s3vectors::{chunk_request_id, key_in_segment, plan_mutation_chunks},
};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    engine::{
        Engine, EngineVectorOutcome, Principal, ReadConsistency, VectorReadStage,
        vector_read_deadline,
    },
    model::{IndexId, MAX_MUTATIONS, Mutation, Snapshot, VersionedDocument},
    query::{Filter, SearchHit},
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
    time::Duration,
};

fn lookup_shard_doc<'a>(
    maps: &'a [Arc<BTreeMap<String, VersionedDocument>>],
    key: &str,
) -> Option<&'a VersionedDocument> {
    if maps.len() == 1 {
        return maps[0].get(key);
    }
    maps.iter()
        .filter_map(|map| map.get(key))
        .max_by_key(|doc| doc.sequence)
}

#[inline]
fn should_use_global_rerank(target_len: usize) -> bool {
    target_len > 2
}

pub(super) const SHARD_FANOUT_CONCURRENCY: usize = 64;

fn shard_cpu_fanout(engine: &Engine) -> usize {
    engine.cpu_tasks().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_engine_op_fanout(engine: &Engine) -> usize {
    engine.max_operations().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_snapshot_fanout(engine: &Engine) -> usize {
    engine.max_operations().clamp(SHARD_FANOUT_CONCURRENCY, 128)
}

fn shard_target_indices(shard_count: usize, allowed_shards: Option<&[usize]>) -> Vec<usize> {
    match allowed_shards {
        None => (0..shard_count).collect(),
        Some(allowed) => {
            let mut out: Vec<usize> = allowed
                .iter()
                .copied()
                .filter(|&idx| idx < shard_count)
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        }
    }
}

#[derive(Clone, Copy)]
struct ShardOwnership<'a> {
    record: &'a IndexRecord,
    shard_idx: usize,
}

impl<'a> ShardOwnership<'a> {
    fn new(record: &'a IndexRecord, shard_idx: usize) -> Self {
        Self { record, shard_idx }
    }

    fn owns_key(self, key: &str) -> bool {
        self.record.shard_for_key(key) == self.shard_idx
    }
}

struct ShardOwnershipMap<'a> {
    record: &'a IndexRecord,
    map: Arc<s3v_format::VirtualPartitionMap>,
    index_by_shard: std::collections::HashMap<&'a IndexId, usize>,
}

impl<'a> ShardOwnershipMap<'a> {
    fn new(record: &'a IndexRecord) -> Option<Self> {
        let map = Arc::new(record.virtual_partition_map.as_ref()?.clone());
        let index_by_shard = record
            .effective_shards()
            .iter()
            .enumerate()
            .map(|(idx, shard_id)| (shard_id, idx))
            .collect();
        Some(Self {
            record,
            map,
            index_by_shard,
        })
    }

    fn owns_key(&self, shard_id: &IndexId, key: &str) -> bool {
        match self.index_by_shard.get(shard_id) {
            Some(&shard_idx) => self.record.shard_for_key(key) == shard_idx,
            None => true,
        }
    }

    fn ownership_for_shard(
        &self,
        shard_id: &IndexId,
    ) -> Option<s3v_query::snapshot::ShardKeyOwnership> {
        self.index_by_shard
            .get(shard_id)
            .map(|&idx| s3v_query::snapshot::ShardKeyOwnership::new(Arc::clone(&self.map), idx))
    }
}

const MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS: usize = 8;
const MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LogicalIdempotencyReceipt {
    digest: String,
    #[serde(default)]
    completed: bool,
    attempts: Vec<LogicalIdempotencyAttempt>,
}

fn decode_logical_receipt(raw: &[u8]) -> Result<LogicalIdempotencyReceipt> {
    if raw.len() > MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES {
        return Err(Error::Corrupt(
            "idempotency receipt exceeds maximum size".into(),
        ));
    }
    let parsed: LogicalIdempotencyReceipt = serde_json::from_slice(raw)
        .map_err(|_| Error::Corrupt("corrupt idempotency receipt".into()))?;
    if parsed.attempts.len() > MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS {
        return Err(Error::Corrupt(
            "idempotency receipt exceeds maximum attempts".into(),
        ));
    }
    Ok(parsed)
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl std::io::Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "buffer limit exceeded",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn encode_logical_receipt(receipt: &LogicalIdempotencyReceipt) -> Result<bytes::Bytes> {
    if receipt.attempts.len() > MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS {
        return Err(Error::Invalid(
            "idempotency receipt exceeds maximum attempts".into(),
        ));
    }
    let mut writer = BoundedVecWriter {
        buf: Vec::new(),
        max_bytes: MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES,
    };
    if let Err(err) = serde_json::to_writer(&mut writer, receipt) {
        if err.io_error_kind() == Some(std::io::ErrorKind::WriteZero) {
            return Err(Error::Invalid(
                "idempotency receipt exceeds maximum size".into(),
            ));
        }
        return Err(err.into());
    }
    Ok(bytes::Bytes::from(writer.buf))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LogicalIdempotencyAttempt {
    map_version: u64,
    chunks: Vec<LogicalIdempotencyChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct LogicalIdempotencyChunk {
    shard_id: IndexId,
    write_id: String,
    digest: String,
    keys: Vec<String>,
}

fn logical_request_payload_digest(
    record: &IndexRecord,
    upsert: bool,
    mutations: &[Mutation],
) -> Result<String> {
    let encoded = serde_json::to_vec(mutations)?;
    let mut hash = Sha256::new();
    hash.update(b"s3search/logical-idempotency/v1");
    hash.update((record.id.tenant.len() as u64).to_le_bytes());
    hash.update(record.id.tenant.as_bytes());
    hash.update((record.id.index.len() as u64).to_le_bytes());
    hash.update(record.id.index.as_bytes());
    hash.update(record.schema.version.to_le_bytes());
    hash.update([u8::from(upsert)]);
    hash.update((encoded.len() as u64).to_le_bytes());
    hash.update(&encoded);
    Ok(s3v_format::encode_hex_lower(&hash.finalize()))
}

fn logical_idempotency_receipt_key(record: &IndexRecord, write_id: &str) -> String {
    format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    )
}

fn stable_chunk_write_id(
    write_id: &str,
    shard_id: &IndexId,
    mutations: &[Mutation],
) -> Result<String> {
    let encoded = serde_json::to_vec(mutations)?;
    let mut hash = Sha256::new();
    hash.update(b"s3search/stable-chunk-write-id/v1");
    hash.update((write_id.len() as u64).to_le_bytes());
    hash.update(write_id.as_bytes());
    hash.update((shard_id.tenant.len() as u64).to_le_bytes());
    hash.update(shard_id.tenant.as_bytes());
    hash.update((shard_id.index.len() as u64).to_le_bytes());
    hash.update(shard_id.index.as_bytes());
    hash.update((encoded.len() as u64).to_le_bytes());
    hash.update(&encoded);
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(uuid::Uuid::from_bytes(bytes).to_string())
}

fn mutation_key(mutation: &Mutation) -> &str {
    match mutation {
        Mutation::Upsert { document } => &document.key,
        Mutation::Delete { key } => key,
    }
}

/// Partition validated `mutations` by `IndexRecord::shard_for_key`, plan chunk boundaries upfront
/// before committing any shard, and submit non-empty shards with bounded concurrency.
pub(super) async fn write_mutations_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    write_id: &str,
    mutations: Vec<Mutation>,
    fresh_server_id: bool,
    upsert: bool,
) -> std::result::Result<(u64, u64), super::group_commit::WriteError> {
    use super::group_commit::WriteError;
    const MAX_REBALANCE_FENCE_RETRIES: usize = 3;
    let engine_err = |err| WriteError::from_engine(&api.engine, "sharded_write", err);
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    let initial_record = {
        let _guard = fence.read_owned().await;
        api.resolve_fenced_record(&fence, record)
            .await
            .map_err(engine_err)?
    };

    let total_bytes = if upsert {
        plan_mutation_chunks(&initial_record.schema, &mutations)
            .map_err(engine_err)?
            .into_iter()
            .fold(0u64, |acc, (_, bytes)| acc.saturating_add(bytes as u64))
    } else {
        0
    };
    let total_vectors = mutations.len() as u64;

    let mut already_committed_keys = HashSet::new();
    let mut final_receipt_ctx: Option<(String, String)> = None;
    for retry in 0..=MAX_REBALANCE_FENCE_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let active_record = api
            .resolve_fenced_record(&fence, record)
            .await
            .map_err(engine_err)?;
        let active = active_record.as_ref();
        let shards = active.effective_shards();
        let min_fence_epoch = (active.write_fence_epoch > 0).then_some(active.write_fence_epoch);

        let mut receipt_ctx: Option<(String, String, u64)> = None;
        if !fresh_server_id && let Some(map) = &active.virtual_partition_map {
            let map_version = map.map_version();
            let receipt_key = logical_idempotency_receipt_key(active, write_id);
            let payload_digest =
                logical_request_payload_digest(active, upsert, &mutations).map_err(engine_err)?;
            if let Some((raw, _etag)) = api
                .engine
                .blob_store()
                .read_cas_bytes(&receipt_key)
                .await
                .map_err(engine_err)?
            {
                let receipt = decode_logical_receipt(&raw).map_err(engine_err)?;
                if receipt.digest != payload_digest {
                    return Err(engine_err(Error::IdempotencyConflict));
                }
                if receipt.completed {
                    return Ok((total_bytes, total_vectors));
                }
                for attempt in &receipt.attempts {
                    if attempt.map_version <= map_version {
                        for chunk in &attempt.chunks {
                            if api
                                .engine
                                .lookup_request_committed(
                                    &chunk.shard_id,
                                    &chunk.write_id,
                                    &chunk.digest,
                                )
                                .await
                                .map_err(engine_err)?
                            {
                                for key in &chunk.keys {
                                    already_committed_keys.insert(key.clone());
                                }
                            }
                        }
                    }
                }
            }
            receipt_ctx = Some((receipt_key, payload_digest, map_version));
        }

        let mut per_shard: BTreeMap<usize, Vec<Mutation>> = BTreeMap::new();
        for mutation in &mutations {
            let idx = active.shard_for_key(mutation_key(mutation));
            per_shard.entry(idx).or_default().push(mutation.clone());
        }

        let mut plans = Vec::with_capacity(per_shard.len());
        let mut attempt_chunks = Vec::new();
        for (shard_idx, shard_mutations) in per_shard {
            let shard_write_id = s3v_format::shard_idempotency_token(write_id, shard_idx);
            let shard_id = shards[shard_idx].clone();
            let mut planned_chunks = Vec::new();
            let ranges: Vec<(std::ops::Range<usize>, Option<usize>)> = if upsert {
                plan_mutation_chunks(&active.schema, &shard_mutations)
                    .map_err(WriteError::from_error)?
                    .into_iter()
                    .map(|(range, bytes)| (range, Some(bytes)))
                    .collect()
            } else {
                let mut offset = 0usize;
                shard_mutations
                    .chunks(MAX_MUTATIONS)
                    .map(|chunk| {
                        let start = offset;
                        offset += chunk.len();
                        (start..offset, None)
                    })
                    .collect()
            };
            for (chunk_idx, (range, bytes)) in ranges.into_iter().enumerate() {
                let orig_len = range.len();
                let remaining: Vec<Mutation> = shard_mutations[range]
                    .iter()
                    .filter(|m| !already_committed_keys.contains(mutation_key(m)))
                    .cloned()
                    .collect();
                if remaining.is_empty() {
                    continue;
                }
                let effective_bytes = if upsert {
                    if remaining.len() == orig_len {
                        bytes
                    } else {
                        Some(
                            plan_mutation_chunks(&active.schema, &remaining)
                                .map_err(WriteError::from_error)?
                                .into_iter()
                                .map(|(_, chunk_bytes)| chunk_bytes)
                                .sum(),
                        )
                    }
                } else {
                    None
                };
                let chunk_write_id = if receipt_ctx.is_some() {
                    stable_chunk_write_id(write_id, &shard_id, &remaining)
                        .map_err(WriteError::from_error)?
                } else {
                    chunk_request_id(&shard_write_id, chunk_idx)
                };
                let chunk_keys: Vec<String> = remaining
                    .iter()
                    .map(|m| mutation_key(m).to_owned())
                    .collect();
                if receipt_ctx.is_some() {
                    let (_, _, chunk_digest) = s3v_ingest::prepare_batch(
                        &shard_id,
                        &active.schema,
                        &chunk_write_id,
                        remaining.clone(),
                    )
                    .map_err(|err| WriteError::from_error(Error::from(err)))?
                    .into_parts();
                    attempt_chunks.push(LogicalIdempotencyChunk {
                        shard_id: shard_id.clone(),
                        write_id: chunk_write_id.clone(),
                        digest: chunk_digest,
                        keys: chunk_keys.clone(),
                    });
                }
                planned_chunks.push((chunk_write_id, remaining, effective_bytes, chunk_keys));
            }
            if !planned_chunks.is_empty() {
                plans.push((shard_id, planned_chunks));
            }
        }

        if plans.is_empty() {
            final_receipt_ctx = receipt_ctx.map(|(key, digest, _)| (key, digest));
            break;
        }

        if let Some((receipt_key, payload_digest, map_version)) = receipt_ctx.as_ref() {
            const RECEIPT_CAS_ATTEMPTS: usize = 8;
            let mut recorded = false;
            for _ in 0..RECEIPT_CAS_ATTEMPTS {
                let current = api
                    .engine
                    .blob_store()
                    .read_cas_bytes(receipt_key)
                    .await
                    .map_err(WriteError::from_error)?;
                let (mut receipt, etag) = match current {
                    Some((raw, etag)) => {
                        let parsed =
                            decode_logical_receipt(&raw).map_err(WriteError::from_error)?;
                        if parsed.digest != *payload_digest {
                            return Err(WriteError::from_error(Error::IdempotencyConflict));
                        }
                        if parsed.completed {
                            return Ok((total_bytes, total_vectors));
                        }
                        (parsed, Some(etag))
                    }
                    None => (
                        LogicalIdempotencyReceipt {
                            digest: payload_digest.clone(),
                            completed: false,
                            attempts: Vec::new(),
                        },
                        None,
                    ),
                };
                if let Some(existing) = receipt
                    .attempts
                    .iter_mut()
                    .find(|a| a.map_version == *map_version)
                {
                    for chunk in &attempt_chunks {
                        if !existing.chunks.contains(chunk) {
                            existing.chunks.push(chunk.clone());
                        }
                    }
                } else {
                    receipt.attempts.push(LogicalIdempotencyAttempt {
                        map_version: *map_version,
                        chunks: attempt_chunks.clone(),
                    });
                }
                let encoded = encode_logical_receipt(&receipt).map_err(WriteError::from_error)?;
                let expected_etag = etag.as_ref().and_then(|opt| opt.as_deref());
                match api
                    .engine
                    .blob_store()
                    .cas_put_bytes(receipt_key, encoded, expected_etag)
                    .await
                {
                    Ok(()) => {
                        recorded = true;
                        break;
                    }
                    Err(Error::GenerationConflict) => continue,
                    Err(err) => return Err(WriteError::from_error(err)),
                }
            }
            if !recorded {
                return Err(WriteError::from_error(Error::GenerationConflict));
            }
        }

        let mut stream = futures::stream::iter(plans.into_iter().map(|(shard_id, chunks)| {
            let guard = Arc::clone(&rebalance_guard);
            async move {
                let mut committed_keys = Vec::new();
                for (chunk_write_id, chunk, bytes, chunk_keys) in chunks {
                    if let Err(err) = api
                        .write_raw(
                            principal,
                            &shard_id,
                            &chunk_write_id,
                            chunk,
                            bytes,
                            fresh_server_id,
                            min_fence_epoch,
                            Some(Arc::clone(&guard)),
                        )
                        .await
                    {
                        return (committed_keys, Some(err));
                    }
                    committed_keys.extend(chunk_keys);
                }
                (committed_keys, None)
            }
        }))
        .buffer_unordered(shard_engine_op_fanout(&api.engine));

        let mut saw_fenced = false;
        while let Some((committed_keys, shard_err)) = stream.next().await {
            already_committed_keys.extend(committed_keys);
            if let Some(err) = shard_err {
                if matches!(err.error.as_ref(), Error::Fenced) {
                    saw_fenced = true;
                } else {
                    return Err(err);
                }
            }
        }
        drop(stream);
        if saw_fenced {
            if active.virtual_partition_map.is_some() && retry < MAX_REBALANCE_FENCE_RETRIES {
                drop(rebalance_guard);
                let fresh = api
                    .catalog
                    .get_index(&active.id.tenant, &active.bucket, &active.name)
                    .await
                    .map_err(|err| engine_err(super::catalog_error_to_engine_error(err)))?;
                if fresh.id != active.id {
                    return Err(engine_err(Error::NotFound));
                }
                if fresh.write_fence_epoch > active.write_fence_epoch
                    || fresh.virtual_partition_map != active.virtual_partition_map
                {
                    api.refresh_index_after_rebalance(
                        &active.id.tenant,
                        &active.bucket,
                        &active.name,
                        Arc::new(fresh),
                    );
                    continue;
                }
            }
            return Err(engine_err(Error::Fenced));
        }

        final_receipt_ctx = receipt_ctx.map(|(key, digest, _)| (key, digest));
        break;
    }

    if let Some((receipt_key, payload_digest)) = final_receipt_ctx {
        const RECEIPT_CAS_ATTEMPTS: usize = 8;
        let mut completed_ok = false;
        for _ in 0..RECEIPT_CAS_ATTEMPTS {
            let Some((raw, etag)) =
                (match api.engine.blob_store().read_cas_bytes(&receipt_key).await {
                    Ok(current) => current,
                    Err(
                        Error::Dependency(_) | Error::ObjectStorage { .. } | Error::LeaseExpired,
                    ) => {
                        return Err(engine_err(Error::UnknownOutcome));
                    }
                    Err(err) => return Err(engine_err(err)),
                })
            else {
                break;
            };
            let mut parsed = decode_logical_receipt(&raw).map_err(engine_err)?;
            if parsed.digest != payload_digest {
                return Err(engine_err(Error::IdempotencyConflict));
            }
            if parsed.completed {
                completed_ok = true;
                break;
            }
            parsed.completed = true;
            parsed.attempts.clear();
            let encoded = encode_logical_receipt(&parsed).map_err(engine_err)?;
            match api
                .engine
                .blob_store()
                .cas_put_bytes(&receipt_key, encoded, etag.as_deref())
                .await
            {
                Ok(()) => {
                    completed_ok = true;
                    break;
                }
                Err(Error::GenerationConflict) => {
                    if let Ok(Some((check_raw, _))) =
                        api.engine.blob_store().read_cas_bytes(&receipt_key).await
                        && let Ok(check_parsed) = decode_logical_receipt(&check_raw)
                    {
                        if check_parsed.digest != payload_digest {
                            return Err(engine_err(Error::IdempotencyConflict));
                        }
                        if check_parsed.completed {
                            completed_ok = true;
                            break;
                        }
                    }
                }
                Err(Error::Dependency(_) | Error::ObjectStorage { .. } | Error::LeaseExpired) => {
                    return Err(engine_err(Error::UnknownOutcome));
                }
                Err(err) => return Err(engine_err(err)),
            }
        }
        if !completed_ok {
            return Err(engine_err(Error::UnknownOutcome));
        }
    }

    Ok((total_bytes, total_vectors))
}

/// Partition point-lookup `keys` via `IndexRecord::shard_for_key`, fetch only matching shards in
/// parallel (`<= 64`, bounded by `engine.max_operations()`), and merge the resulting records.
pub(super) async fn get_vectors_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    keys: &[String],
    stage: &mut VectorReadStage,
) -> Result<BTreeMap<String, VersionedDocument>> {
    const MAX_REBALANCE_READ_RETRIES: usize = 3;
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    for retry in 0..=MAX_REBALANCE_READ_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let resolved = api.resolve_fenced_record(&fence, record).await?;
        let active = resolved.as_ref();
        let engine = &api.engine;
        let shards = active.effective_shards();
        let mut per_shard: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for key in keys {
            let idx = active.shard_for_key(key);
            per_shard.entry(idx).or_default().push(key.clone());
        }

        let targets: Vec<(IndexId, Vec<String>)> = per_shard
            .into_iter()
            .map(|(idx, shard_keys)| (shards[idx].clone(), shard_keys))
            .collect();
        let mut stream = futures::stream::iter(targets.into_iter().map(
            |(shard_id, shard_keys)| async move {
                let mut local_stage = VectorReadStage::default();
                let snapshot = engine
                    .read_vector_keys(principal, &shard_id, &shard_keys, &mut local_stage)
                    .await?;
                Ok::<_, Error>((snapshot.records, local_stage))
            },
        ))
        .buffer_unordered(shard_engine_op_fanout(engine));

        let mut merged = BTreeMap::new();
        while let Some((records, local_stage)) = stream.try_next().await? {
            *stage = local_stage;
            merged.extend(records);
        }
        if api.revalidate_sharded_read_routing(active).await?.is_some() {
            drop(rebalance_guard);
            if retry < MAX_REBALANCE_READ_RETRIES {
                continue;
            }
            return Err(Error::Fenced);
        }
        return Ok(merged);
    }
    Err(Error::Fenced)
}

fn remaining_shard_indices(shard_count: usize, probed: &[usize]) -> Vec<usize> {
    let mut inline = [0u64; 8];
    let mut heap = if shard_count > inline.len() * 64 {
        vec![0u64; shard_count.div_ceil(64)]
    } else {
        Vec::new()
    };
    let words: &mut [u64] = if heap.is_empty() {
        &mut inline
    } else {
        &mut heap
    };
    for &idx in probed {
        if idx < shard_count {
            words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    let mut out = Vec::with_capacity(shard_count.saturating_sub(probed.len().min(shard_count)));
    for idx in 0..shard_count {
        if (words[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            out.push(idx);
        }
    }
    out
}

const FILTERED_HIGH_SATURATION_THRESHOLD: f64 = 0.75;
const FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES: usize = 1;
const FILTERED_HIGH_SATURATION_IMPROVE_RATIO: f64 = 0.90;
const FILTERED_SPARSE_SEPARATION_RATIO: f64 = 0.45;

#[inline]
fn normalize_l0_centroid_distance(metric: crate::model::Metric, l0_dist: f64) -> f64 {
    match metric {
        crate::model::Metric::Cosine if l0_dist.is_finite() => 0.5 * l0_dist,
        _ => l0_dist,
    }
}

#[allow(clippy::too_many_arguments)]
fn should_expand_filtered_wave(
    merged_len: usize,
    top_k: usize,
    has_remaining: bool,
    round_probed: usize,
    round_raw_hits: usize,
    high_sat_expansions: usize,
    prev_kth_dist: Option<f64>,
    curr_kth_dist: Option<f64>,
    next_shard_dist: Option<f64>,
) -> bool {
    if top_k == 0 || !has_remaining {
        return false;
    }
    if merged_len < top_k {
        return true;
    }
    let Some(kth_dist) = curr_kth_dist.filter(|d| d.is_finite()) else {
        return false;
    };
    let Some(next_dist) = next_shard_dist.filter(|d| d.is_finite()) else {
        return false;
    };
    let capacity = round_probed.saturating_mul(top_k);
    let saturation = if capacity == 0 {
        1.0
    } else {
        (round_raw_hits as f64) / (capacity as f64)
    };
    let scale = kth_dist.abs().max(1.0);
    let eps = 1e-6 * scale;
    let kth_improved = match prev_kth_dist {
        None => true,
        Some(prev) if prev.is_finite() => kth_dist < prev - eps,
        Some(_) => true,
    };
    let relative_gap = (next_dist - kth_dist) / scale;
    if saturation >= FILTERED_HIGH_SATURATION_THRESHOLD {
        return high_sat_expansions < FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES
            && kth_improved
            && next_dist < kth_dist * FILTERED_HIGH_SATURATION_IMPROVE_RATIO - eps;
    }
    let expansion_improved = prev_kth_dist.is_some() && kth_improved && round_raw_hits > 0;
    relative_gap <= FILTERED_SPARSE_SEPARATION_RATIO || expansion_improved
}

fn remaining_shards_with_tree_distances(
    tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
    shards: &[IndexId],
    metric: crate::model::Metric,
    vector: &[f32],
    routed: &[usize],
) -> Vec<(usize, f64)> {
    if let Some(tree) = tree
        && tree.manifest.shard_count == shards.len()
        && tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return tree
            .route_remaining_shards_with_distances(metric, vector, routed)
            .into_iter()
            .map(|(idx, dist)| (idx, normalize_l0_centroid_distance(metric, dist)))
            .collect();
    }
    remaining_shard_indices(shards.len(), routed)
        .into_iter()
        .map(|idx| (idx, f64::INFINITY))
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn resolve_progressive_remaining_shards_with_distances(
    api: &Api,
    record: &IndexRecord,
    cached_tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
    vector: &[f32],
    routed: &[usize],
    filter: Option<&Filter>,
    eligibility: Option<&ShardFilterEligibility>,
    consistency: ReadConsistency,
    snapshot_age_ms: &mut u64,
) -> Result<Vec<(usize, f64)>> {
    let shards = record.effective_shards();
    let owned_tree;
    let tree = match cached_tree {
        Some(tree) => Some(tree),
        None => {
            owned_tree = api
                .load_cached_global_tree(&record.id.tenant, &record.id.index)
                .await?;
            owned_tree.as_deref()
        }
    };
    let mut remaining =
        remaining_shards_with_tree_distances(tree, shards, record.schema.metric, vector, routed);
    if let Some(eligibility_mask) = eligibility {
        remaining.retain(|&(idx, _)| eligibility_mask.allows(idx));
    } else if let (Some(active_filter), ReadConsistency::Eventual { max_staleness_ms }) =
        (filter, consistency)
    {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        remaining.retain(|&(idx, _)| {
            match api
                .engine
                .shard_filter_definitely_empty_cached_eventual_compiled(
                    &shards[idx],
                    max_staleness_ms,
                    &compiled,
                    active_filter,
                ) {
                Some(skipped_age) => {
                    *snapshot_age_ms = (*snapshot_age_ms).max(skipped_age);
                    false
                }
                None => true,
            }
        });
    }
    Ok(remaining)
}

struct FilteredExpansionPlanner {
    remaining: Vec<(usize, f64)>,
    offset: usize,
    next_probe_width: usize,
    metadata_verify_width: usize,
    last_round_all_pruned: bool,
    prev_kth_dist: Option<f64>,
    curr_kth_dist: Option<f64>,
    round_probed: usize,
    round_raw_hits: usize,
    high_sat_expansions: usize,
}

impl FilteredExpansionPlanner {
    #[allow(clippy::too_many_arguments)]
    async fn new(
        api: &Api,
        record: &IndexRecord,
        cached_tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
        vector: &[f32],
        routed: &[usize],
        filter: Option<&Filter>,
        eligibility: Option<&ShardFilterEligibility>,
        consistency: ReadConsistency,
        snapshot_age_ms: &mut u64,
        initial_probed: usize,
        initial_raw_hits: usize,
    ) -> Result<Self> {
        let remaining = resolve_progressive_remaining_shards_with_distances(
            api,
            record,
            cached_tree,
            vector,
            routed,
            filter,
            eligibility,
            consistency,
            snapshot_age_ms,
        )
        .await?;
        let next_probe_width = initial_probed.clamp(8, SHARD_FANOUT_CONCURRENCY);
        let metadata_verify_width = shard_snapshot_fanout(&api.engine);
        Ok(Self {
            remaining,
            offset: 0,
            next_probe_width,
            metadata_verify_width,
            last_round_all_pruned: false,
            prev_kth_dist: None,
            curr_kth_dist: None,
            round_probed: initial_probed,
            round_raw_hits: initial_raw_hits,
            high_sat_expansions: 0,
        })
    }

    fn next_batch(
        &mut self,
        merged_payloads: &[ShardHitPayload],
        top_k: usize,
    ) -> Option<Vec<usize>> {
        let curr_kth_dist = merged_payloads.last().map(|p| p.search_hit().distance);
        let next_shard_dist = self.remaining.get(self.offset).map(|&(_, d)| d);
        let has_remaining = self.offset < self.remaining.len();
        if !should_expand_filtered_wave(
            merged_payloads.len(),
            top_k,
            has_remaining,
            self.round_probed,
            self.round_raw_hits,
            self.high_sat_expansions,
            self.prev_kth_dist,
            curr_kth_dist,
            next_shard_dist,
        ) {
            return None;
        }
        let capacity = self.round_probed.saturating_mul(top_k);
        if capacity == 0
            || (self.round_raw_hits as f64) / (capacity as f64)
                >= FILTERED_HIGH_SATURATION_THRESHOLD
        {
            self.high_sat_expansions += 1;
        }
        let remaining_left = self.remaining.len().saturating_sub(self.offset);
        if remaining_left == 0 {
            return None;
        }
        let batch_len = if self.last_round_all_pruned {
            self.metadata_verify_width.min(remaining_left)
        } else {
            let take = self.next_probe_width.min(remaining_left);
            self.next_probe_width = (self.next_probe_width * 2).min(SHARD_FANOUT_CONCURRENCY);
            take
        };
        let end = self.offset + batch_len;
        let indices: Vec<usize> = self.remaining[self.offset..end]
            .iter()
            .map(|&(idx, _)| idx)
            .collect();
        self.offset = end;
        self.curr_kth_dist = curr_kth_dist;
        Some(indices)
    }

    fn record_round(
        &mut self,
        round_probed: usize,
        round_raw_hits: usize,
        round_actually_probed: usize,
    ) {
        self.prev_kth_dist = self.curr_kth_dist;
        self.round_probed = round_probed;
        self.round_raw_hits = round_raw_hits;
        self.last_round_all_pruned = round_probed > 0 && round_actually_probed == 0;
    }
}

/// Precomputed per-query shard eligibility after summary-based negative pruning.
/// Distinguishes a proven-empty shard set (`eligible_count == 0`) from an absent
/// `GlobalReadTree` so proven-empty queries short-circuit without falling back to
/// exhaustive probing.
pub(super) struct ShardFilterEligibility {
    bits: s3v_format::ShardBitSet,
    shard_count: usize,
    eligible_count: usize,
    skipped_max_age_ms: u64,
}

impl ShardFilterEligibility {
    fn from_predicate(
        shard_count: usize,
        mut check_skip: impl FnMut(usize) -> Option<u64>,
    ) -> Self {
        let mut bits = s3v_format::ShardBitSet::new(shard_count);
        let mut eligible_count = 0usize;
        let mut skipped_max_age_ms = 0u64;
        for idx in 0..shard_count {
            if let Some(skipped_age) = check_skip(idx) {
                skipped_max_age_ms = skipped_max_age_ms.max(skipped_age);
            } else {
                bits.insert(idx);
                eligible_count += 1;
            }
        }
        Self {
            bits,
            shard_count,
            eligible_count,
            skipped_max_age_ms,
        }
    }

    pub(super) fn from_eventual_cache(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        Some(Self::from_predicate(shards.len(), |idx| {
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[idx],
                max_staleness_ms,
                &compiled,
                active_filter,
            )
        }))
    }

    pub(super) fn from_snapshots(
        engine: &Engine,
        shards: &[IndexId],
        snapshots: &[Snapshot],
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        Some(Self::from_predicate(shards.len(), |idx| {
            engine
                .shard_filter_definitely_empty_on_snapshot_compiled(
                    &shards[idx],
                    &snapshots[idx],
                    &compiled,
                    active_filter,
                )
                .then_some(0)
        }))
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.eligible_count == 0
    }

    #[inline]
    pub(super) fn pruned_any(&self) -> bool {
        self.eligible_count < self.shard_count
    }

    #[inline]
    pub(super) fn eligible_count(&self) -> usize {
        self.eligible_count
    }

    #[inline]
    pub(super) fn skipped_count(&self) -> usize {
        self.shard_count.saturating_sub(self.eligible_count)
    }

    #[inline]
    pub(super) fn skipped_max_age_ms(&self) -> u64 {
        self.skipped_max_age_ms
    }

    #[inline]
    pub(super) fn allows(&self, idx: usize) -> bool {
        self.bits.contains(idx)
    }

    pub(super) fn eligible_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.eligible_count);
        out.extend(self.bits.iter_ones());
        out
    }
}

fn route_shards_for_tree_with_filter(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
    eligible: Option<&ShardFilterEligibility>,
) -> Vec<usize> {
    if filtered {
        tree.route_shards_with_filter(metric, vector, max_probes, f64::INFINITY, |idx| {
            eligible.is_none_or(|e| e.allows(idx))
        })
    } else {
        tree.route_shards(metric, vector, max_probes)
    }
}

#[cfg(test)]
fn route_shards_for_tree(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
) -> Vec<usize> {
    route_shards_for_tree_with_filter(tree, metric, vector, max_probes, filtered, None)
}

fn global_tree_matches_record(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    record: &IndexRecord,
) -> bool {
    let shards = record.effective_shards();
    if tree.manifest.shard_count != shards.len()
        || !tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return false;
    }
    match &record.virtual_partition_map {
        None => {
            tree.manifest.partition_map_version.is_none()
                && tree.manifest.partition_map_digest.is_none()
        }
        Some(vp_map) => match (
            tree.manifest.partition_map_version,
            tree.manifest.partition_map_digest.as_deref(),
        ) {
            (Some(version), Some(digest)) => {
                version == vp_map.map_version()
                    && digest == crate::checkpoint::virtual_partition_map_digest(vp_map)
            }
            (None, None) => vp_map.map_version() == 1 && record.last_committed_rebalance.is_none(),
            _ => false,
        },
    }
}

pub(super) async fn resolve_global_tree_routes_with_eligibility(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    filtered: bool,
    eligible: Option<&ShardFilterEligibility>,
) -> Result<(
    Option<Vec<usize>>,
    Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
)> {
    let shards = record.effective_shards();
    if eligible.is_some_and(ShardFilterEligibility::is_empty) {
        return Ok((Some(Vec::new()), None));
    }
    let max_probes = api.global_tree_shard_probes;
    if filtered && let Some(eligibility) = eligible.filter(|e| e.pruned_any()) {
        if eligibility.eligible_count() <= max_probes {
            return Ok((Some(eligibility.eligible_indices()), None));
        }
    } else if shards.len() <= max_probes {
        return Ok((None, None));
    }
    let Some(tree) = api
        .load_cached_global_tree(&record.id.tenant, &record.id.index)
        .await?
    else {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    };
    if !global_tree_matches_record(&tree, record) {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    }
    let routed = shard_target_indices(
        shards.len(),
        Some(&route_shards_for_tree_with_filter(
            &tree,
            record.schema.metric,
            vector,
            max_probes,
            filtered,
            eligible,
        )),
    );
    if routed.is_empty() {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    }
    if !filtered && routed.len() >= shards.len() {
        return Ok((None, None));
    }
    Ok((Some(routed), Some(tree)))
}

async fn resolve_global_tree_routes_with_tree(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    filtered: bool,
) -> Result<(
    Option<Vec<usize>>,
    Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
)> {
    resolve_global_tree_routes_with_eligibility(api, record, vector, filtered, None).await
}

pub(super) fn global_rerank_limits(
    configured_rerank: Option<usize>,
    top_k: usize,
) -> (usize, usize) {
    let base = configured_rerank.unwrap_or(96);
    // Explicit per-shard configs (e.g. Some(64)) expect single-shard headroom; grant 2x
    // across multi-shard pools before global pruning so recall stays high while capping
    // total rerank work far below `targets.len() * base`.
    let global_budget = if configured_rerank.is_some() {
        base.saturating_mul(2)
    } else {
        base
    }
    .max(top_k.saturating_mul(4));
    let per_shard_gather = (global_budget / 2)
        .max(top_k.saturating_mul(2))
        .min(global_budget);
    (global_budget, per_shard_gather)
}

pub(super) fn sharded_per_shard_rerank(
    global_rerank: usize,
    probed_shards: usize,
    top_k: usize,
) -> Option<usize> {
    if probed_shards <= 2 || global_rerank == 0 {
        return None;
    }
    Some(
        (global_rerank.saturating_mul(2) / probed_shards)
            .max(top_k.saturating_mul(2))
            .min(global_rerank),
    )
}

#[inline]
fn global_rerank_wave_width(engine: &Engine, filtered: bool) -> usize {
    let op_fanout = shard_engine_op_fanout(engine);
    if filtered {
        op_fanout.min(shard_cpu_fanout(engine)).max(1)
    } else {
        op_fanout.max(1)
    }
}

struct GlobalRerankPlan {
    global_rerank_budget: usize,
    per_shard_gather: usize,
    chunk_width: usize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    isolate_wave_cutoff: bool,
    suppress_local_pruning: bool,
}

fn new_query_shared_cutoff(
    engine: &Engine,
    top_k: usize,
) -> Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>> {
    engine.global_approx_cutoff_enabled().then(|| {
        let (global_rerank_budget, _) = global_rerank_limits(engine.compact_rerank(), top_k);
        Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
            global_rerank_budget,
        ))
    })
}

impl GlobalRerankPlan {
    #[cfg(test)]
    fn new(engine: &Engine, target_len: usize, top_k: usize, filtered: bool) -> Self {
        Self::new_with_shared_cutoff(engine, target_len, top_k, filtered, None)
    }

    fn new_with_shared_cutoff(
        engine: &Engine,
        target_len: usize,
        top_k: usize,
        filtered: bool,
        shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    ) -> Self {
        let (global_rerank_budget, unfiltered_gather) =
            global_rerank_limits(engine.compact_rerank(), top_k);
        let per_shard_gather = if filtered {
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), target_len, top_k)
                .unwrap_or(unfiltered_gather)
                .max(top_k.saturating_mul(2).min(global_rerank_budget))
        } else {
            unfiltered_gather
        };
        let chunk_width = global_rerank_wave_width(engine, filtered);
        let shared_cutoff = shared_cutoff.or_else(|| {
            (engine.global_approx_cutoff_enabled() && target_len > 1).then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    global_rerank_budget,
                ))
            })
        });
        let suppress_local_pruning = !should_use_global_rerank(target_len)
            && !shared_cutoff
                .as_ref()
                .is_some_and(|cutoff| cutoff.is_seeded());
        Self {
            global_rerank_budget,
            per_shard_gather,
            chunk_width,
            shared_cutoff,
            isolate_wave_cutoff: false,
            suppress_local_pruning,
        }
    }

    fn per_shard_rerank_override(&self, target_len: usize) -> Option<usize> {
        should_use_global_rerank(target_len).then_some(self.per_shard_gather)
    }

    fn with_isolated_wave_cutoff(mut self, isolate: bool) -> Self {
        self.isolate_wave_cutoff = isolate;
        self
    }

    fn shared_cutoff(&self) -> Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>> {
        self.shared_cutoff.as_ref()
    }

    fn coordinator(
        &self,
        chunk_len: usize,
        filtered: bool,
    ) -> Arc<s3v_query::snapshot::GlobalRerankCoordinator> {
        let cutoff = if self.isolate_wave_cutoff {
            self.shared_cutoff
                .as_ref()
                .map(|shared| shared.snapshot_isolated())
        } else {
            self.shared_cutoff.clone()
        };
        self.coordinator_with_cutoff(chunk_len, filtered, cutoff)
    }

    fn coordinator_with_cutoff(
        &self,
        chunk_len: usize,
        filtered: bool,
        cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    ) -> Arc<s3v_query::snapshot::GlobalRerankCoordinator> {
        let coord = if filtered {
            s3v_query::snapshot::GlobalRerankCoordinator::new_filtered_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                cutoff,
            )
        } else {
            s3v_query::snapshot::GlobalRerankCoordinator::new_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                cutoff,
            )
        };
        Arc::new(if self.suppress_local_pruning {
            coord.with_suppress_local_pruning(true)
        } else {
            coord
        })
    }
}

const STAGE_B_CONCURRENT_SHARDS: usize = 16;
const STAGE_B_SHARED_PAGE_BUDGET: usize = 24;

struct ShardDeferredContext {
    shard_id: IndexId,
    snapshot: Snapshot,
    view: Option<s3v_query::snapshot::ProtectedView>,
}

enum ShardHitPayload {
    HitsOnly(SearchHit),
    Materialized {
        hit: SearchHit,
        #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
        shard_id: IndexId,
        doc: Option<Arc<VersionedDocument>>,
    },
    Deferred {
        rhit: s3v_query::snapshot::RerankedHit,
        shard_slot: usize,
    },
}

#[cfg(feature = "lexical-search")]
fn payload_source<'a>(
    payload: &'a ShardHitPayload,
    deferred_contexts: &'a [Option<ShardDeferredContext>],
) -> Option<(&'a IndexId, u64)> {
    match payload {
        ShardHitPayload::Deferred { rhit, shard_slot } => deferred_contexts
            .get(*shard_slot)
            .and_then(Option::as_ref)
            .map(|ctx| (&ctx.shard_id, rhit.sequence())),
        ShardHitPayload::Materialized { shard_id, doc, .. } => {
            doc.as_deref().map(|d| (shard_id, d.sequence))
        }
        ShardHitPayload::HitsOnly(_) => None,
    }
}

impl ShardHitPayload {
    fn search_hit(&self) -> &SearchHit {
        match self {
            Self::HitsOnly(hit) | Self::Materialized { hit, .. } => hit,
            Self::Deferred { rhit, .. } => rhit.hit(),
        }
    }

    fn into_search_hit(self) -> SearchHit {
        match self {
            Self::HitsOnly(hit) | Self::Materialized { hit, .. } => hit,
            Self::Deferred { rhit, .. } => rhit.into_hit(),
        }
    }
}

#[derive(Default)]
struct VectorProbeOutcome {
    payloads: Vec<ShardHitPayload>,
    scanned: u64,
    effective_raw_hits: usize,
    probed_shards: usize,
}

fn outcome_hit_len(outcome: &EngineVectorOutcome) -> usize {
    match outcome {
        EngineVectorOutcome::HitsOnly(result) => result.hits.len(),
        EngineVectorOutcome::Materialized { result, .. } => result.hits.len(),
        EngineVectorOutcome::Deferred { hits, .. } => hits.len(),
    }
}

fn push_engine_outcome_payloads(
    shard_id: &IndexId,
    outcome: EngineVectorOutcome,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
) -> u64 {
    match outcome {
        EngineVectorOutcome::HitsOnly(mut result) => {
            if let Some(map) = owner_map {
                result.hits.retain(|hit| map.owns_key(shard_id, &hit.key));
            }
            let count = result.hits.len() as u64;
            payloads.extend(result.hits.into_iter().map(ShardHitPayload::HitsOnly));
            count
        }
        EngineVectorOutcome::Materialized {
            mut result,
            records,
        } => {
            if let Some(map) = owner_map {
                result.hits.retain(|hit| map.owns_key(shard_id, &hit.key));
            }
            let count = result.hits.len() as u64;
            for hit in result.hits {
                let doc = records.get(&hit.key).cloned().map(Arc::new);
                payloads.push(ShardHitPayload::Materialized {
                    hit,
                    shard_id: shard_id.clone(),
                    doc,
                });
            }
            count
        }
        EngineVectorOutcome::Deferred {
            mut hits,
            view,
            snapshot,
            shard_id,
            ..
        } => {
            if let Some(map) = owner_map {
                hits.retain(|rhit| map.owns_key(&shard_id, &rhit.hit().key));
            }
            let count = hits.len() as u64;
            if hits.is_empty() {
                return 0;
            }
            let shard_slot = deferred_contexts.len();
            deferred_contexts.push(Some(ShardDeferredContext {
                shard_id,
                snapshot,
                view,
            }));
            payloads.extend(
                hits.into_iter()
                    .map(|rhit| ShardHitPayload::Deferred { rhit, shard_slot }),
            );
            count
        }
    }
}

fn merge_sharded_hit_payloads(
    payloads: Vec<ShardHitPayload>,
    top_k: usize,
) -> Vec<ShardHitPayload> {
    if top_k == 0 || payloads.is_empty() {
        return Vec::new();
    }
    let mut tagged: Vec<(ShardHitPayload, usize)> = payloads
        .into_iter()
        .enumerate()
        .map(|(idx, payload)| (payload, idx))
        .collect();
    tagged.sort_unstable_by(|a, b| {
        let ha = a.0.search_hit();
        let hb = b.0.search_hit();
        ha.key
            .cmp(&hb.key)
            .then_with(|| ha.distance.total_cmp(&hb.distance))
            .then_with(|| a.1.cmp(&b.1))
    });
    tagged.dedup_by(|a, b| a.0.search_hit().key == b.0.search_hit().key);
    if tagged.len() > top_k {
        tagged.select_nth_unstable_by(top_k - 1, |a, b| {
            s3v_query::compare_search_hits(a.0.search_hit(), b.0.search_hit())
        });
        tagged.truncate(top_k);
    }
    tagged.sort_unstable_by(|a, b| {
        s3v_query::compare_search_hits(a.0.search_hit(), b.0.search_hit())
    });
    tagged.into_iter().map(|(payload, _)| payload).collect()
}

fn prune_unreferenced_deferred_contexts_from(
    deferred_contexts: &mut [Option<ShardDeferredContext>],
    payloads: &[ShardHitPayload],
    start_slot: usize,
) -> usize {
    if start_slot >= deferred_contexts.len() {
        return 0;
    }
    let mut keep = vec![false; deferred_contexts.len() - start_slot];
    for payload in payloads {
        if let ShardHitPayload::Deferred { shard_slot, .. } = payload
            && let Some(rel_slot) = shard_slot.checked_sub(start_slot)
            && let Some(flag) = keep.get_mut(rel_slot)
        {
            *flag = true;
        }
    }
    let mut pruned = 0usize;
    for (slot, retain) in deferred_contexts[start_slot..].iter_mut().zip(keep) {
        if !retain && slot.take().is_some() {
            pruned += 1;
        }
    }
    pruned
}

fn prune_unreferenced_deferred_contexts(
    deferred_contexts: &mut [Option<ShardDeferredContext>],
    payloads: &[ShardHitPayload],
) -> usize {
    prune_unreferenced_deferred_contexts_from(deferred_contexts, payloads, 0)
}

#[allow(clippy::too_many_arguments)]
fn fold_and_prune_wave(
    wave_outcomes: impl IntoIterator<
        Item = (IndexId, EngineVectorOutcome, Option<VectorReadStage>, usize),
    >,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    merged_payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    mut stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
) -> usize {
    for (shard_id, outcome, local_stage, effective_hits) in wave_outcomes {
        if let (Some(dst), Some(src)) = (stage.as_deref_mut(), local_stage) {
            *dst = src;
        }
        *scanned = scanned.saturating_add(push_engine_outcome_payloads(
            &shard_id,
            outcome,
            owner_map,
            merged_payloads,
            deferred_contexts,
        ));
        *effective_raw_hits = effective_raw_hits.saturating_add(effective_hits);
    }
    let current = std::mem::take(merged_payloads);
    *merged_payloads = merge_sharded_hit_payloads(current, top_k);
    prune_unreferenced_deferred_contexts_from(deferred_contexts, merged_payloads, base_deferred_len)
}

type WaveShardResult = (
    IndexId,
    EngineVectorOutcome,
    Option<VectorReadStage>,
    usize,
    Duration,
);

struct WaveTracker {
    coordinator: Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
    total_shards: usize,
    completed_shards: usize,
    slowest_shard: Duration,
    quorum_or_straggler_ready: bool,
    coordinator_done: bool,
    overlap_observed: bool,
}

#[inline]
fn is_wave_overlap_healthy(pressure: crate::api::wave_policy::WavePressure) -> bool {
    let ws_healthy = pressure.workspace_limit_bytes == 0
        || pressure.workspace_headroom_bytes.saturating_mul(4) >= pressure.workspace_limit_bytes;
    ws_healthy && !crate::api::wave_policy::is_hydration_pressured(pressure)
}

fn spawn_coordinated_wave<'a, T, F>(
    wave_id: usize,
    chunk: Vec<T>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    futs: &mut futures::stream::FuturesUnordered<
        futures::future::BoxFuture<'a, Result<(usize, WaveShardResult)>>,
    >,
    run_shard: &F,
) -> WaveTracker
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    let total_shards = chunk.len();
    let coordinator = plan.coordinator(total_shards, filtered);
    for (slot, item) in chunk.into_iter().enumerate() {
        let coord = Arc::clone(&coordinator);
        let shard_fut = run_shard(slot, item, coord);
        futs.push(
            async move {
                let res = shard_fut.await?;
                Ok::<_, Error>((wave_id, res))
            }
            .boxed(),
        );
    }
    WaveTracker {
        coordinator,
        total_shards,
        completed_shards: 0,
        slowest_shard: Duration::ZERO,
        quorum_or_straggler_ready: false,
        coordinator_done: false,
        overlap_observed: false,
    }
}

async fn run_work_stealing_fanout<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    fanout: usize,
    run_shard: F,
) -> Result<Vec<WaveShardResult>>
where
    T: Send + 'a,
    F: Fn(usize, T) -> futures::future::BoxFuture<'a, Result<WaveShardResult>> + Sync,
{
    let total = targets.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let worker_count = fanout.clamp(1, total);
    let mut iter = targets.into_iter().enumerate();
    let mut futs: futures::stream::FuturesUnordered<
        futures::future::BoxFuture<'a, Result<(usize, WaveShardResult)>>,
    > = futures::stream::FuturesUnordered::new();
    for (idx, item) in iter.by_ref().take(worker_count) {
        let shard_fut = run_shard(idx, item);
        futs.push(
            async move {
                let res = shard_fut.await?;
                Ok::<_, Error>((idx, res))
            }
            .boxed(),
        );
    }
    let mut results: Vec<Option<WaveShardResult>> = (0..total).map(|_| None).collect();
    while let Some(item_res) = futs.next().await {
        let (idx, res) = item_res?;
        results[idx] = Some(res);
        if let Some((next_idx, next_item)) = iter.next() {
            engine.metrics().observe_sharded_work_steal();
            let shard_fut = run_shard(next_idx, next_item);
            futs.push(
                async move {
                    let res = shard_fut.await?;
                    Ok::<_, Error>((next_idx, res))
                }
                .boxed(),
            );
        }
    }
    Ok(results.into_iter().flatten().collect())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn run_coordinated_waves<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    enforces_per_shard_ops: bool,
    payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
    run_shard: F,
) -> Result<()>
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    run_coordinated_waves_with_owner(
        engine,
        targets,
        plan,
        filtered,
        enforces_per_shard_ops,
        None,
        payloads,
        deferred_contexts,
        scanned,
        effective_raw_hits,
        stage,
        top_k,
        base_deferred_len,
        run_shard,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_coordinated_waves_with_owner<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    enforces_per_shard_ops: bool,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    mut stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
    run_shard: F,
) -> Result<()>
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    let mut admission =
        super::wave_policy::WaveAdmission::new(plan.chunk_width, filtered, enforces_per_shard_ops);
    let overlap_enabled = engine.bounded_wave_overlap_enabled() && plan.chunk_width > 1;
    let max_stragglers = (plan.chunk_width / 4).max(1);
    let mut iter = targets.into_iter();
    let mut active_futs: futures::stream::FuturesUnordered<
        futures::future::BoxFuture<'a, Result<(usize, WaveShardResult)>>,
    > = futures::stream::FuturesUnordered::new();
    let mut waves: BTreeMap<usize, WaveTracker> = BTreeMap::new();
    let mut next_wave_id = 0usize;

    loop {
        let in_flight = active_futs.len();
        if in_flight == 0 {
            if iter.len() == 0 {
                break;
            }
            let width = admission.admitted_width(iter.len(), engine.wave_pressure());
            let chunk: Vec<T> = iter.by_ref().take(width).collect();
            let wave_id = next_wave_id;
            next_wave_id += 1;
            let tracker = spawn_coordinated_wave(
                wave_id,
                chunk,
                plan,
                filtered,
                &mut active_futs,
                &run_shard,
            );
            waves.insert(wave_id, tracker);
            continue;
        }

        if overlap_enabled && iter.len() > 0 {
            let straggler_ready = waves
                .values()
                .next()
                .is_some_and(|earliest| earliest.quorum_or_straggler_ready)
                || in_flight <= max_stragglers;
            if straggler_ready {
                if let Some(earliest) = waves.values_mut().next() {
                    earliest.quorum_or_straggler_ready = true;
                }
                let pressure = engine.wave_pressure();
                if is_wave_overlap_healthy(pressure) {
                    let budget_width =
                        admission.admitted_width(iter.len().saturating_add(in_flight), pressure);
                    let avail = budget_width.saturating_sub(in_flight).min(iter.len());
                    if avail > 0 {
                        if let Some(earliest) = waves.values_mut().next()
                            && !earliest.overlap_observed
                        {
                            earliest.overlap_observed = true;
                            engine.metrics().observe_sharded_wave_overlap();
                        }
                        for _ in 0..avail {
                            engine.metrics().observe_sharded_work_steal();
                        }
                        let chunk: Vec<T> = iter.by_ref().take(avail).collect();
                        let wave_id = next_wave_id;
                        next_wave_id += 1;
                        let tracker = spawn_coordinated_wave(
                            wave_id,
                            chunk,
                            plan,
                            filtered,
                            &mut active_futs,
                            &run_shard,
                        );
                        waves.insert(wave_id, tracker);
                        continue;
                    }
                } else {
                    admission.observe_congestion(pressure);
                }
            }
        }

        let earliest_quorum = if overlap_enabled && iter.len() > 0 {
            waves
                .values()
                .next()
                .filter(|w| !w.quorum_or_straggler_ready && !w.coordinator_done)
                .map(|w| Arc::clone(&w.coordinator))
        } else {
            None
        };

        let completed = if let Some(coord) = earliest_quorum {
            tokio::select! {
                biased;
                res = active_futs.next() => res,
                triggered = coord.wait_quorum_or_done() => {
                    if let Some(earliest) = waves.values_mut().next() {
                        if triggered {
                            earliest.quorum_or_straggler_ready = true;
                        } else {
                            earliest.coordinator_done = true;
                        }
                    }
                    continue;
                }
            }
        } else {
            active_futs.next().await
        };

        let Some(res) = completed else {
            continue;
        };
        let (wave_id, (shard_id, outcome, local_stage, effective_hits, elapsed)) = res?;
        let pruned = fold_and_prune_wave(
            std::iter::once((shard_id, outcome, local_stage, effective_hits)),
            owner_map,
            payloads,
            deferred_contexts,
            scanned,
            effective_raw_hits,
            stage.as_deref_mut(),
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);

        if let Some(tracker) = waves.get_mut(&wave_id) {
            tracker.completed_shards += 1;
            tracker.slowest_shard = tracker.slowest_shard.max(elapsed);
            if tracker.completed_shards == tracker.total_shards {
                let tracker = waves.remove(&wave_id).expect("wave present");
                let wave_finished = tokio::time::Instant::now();
                let quorum_gap = tracker
                    .coordinator
                    .quorum_ready_at()
                    .map(|ready| wave_finished.saturating_duration_since(ready));
                if let Some(gap) = quorum_gap {
                    s3v_query::snapshot::explain::record_wave_quorum_gap_us(
                        s3v_query::snapshot::explain::saturating_u64_us(gap.as_micros()),
                    );
                }
                engine.metrics().observe_sharded_wave(
                    true,
                    tracker.total_shards,
                    tracker.slowest_shard,
                    quorum_gap,
                    tracker.coordinator.quorum_deadline_triggered(),
                );
            }
        }
    }
    Ok(())
}

async fn materialize_merged_winners(
    engine: &Engine,
    payloads: Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    need_docs: bool,
    deadline: tokio::time::Instant,
) -> Result<(Vec<SearchHit>, BTreeMap<String, VersionedDocument>)> {
    let merge_started = std::time::Instant::now();
    if payloads.is_empty() {
        deferred_contexts.clear();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    if !need_docs || s3v_query::snapshot::skip_matched_records() {
        deferred_contexts.clear();
        let hits = payloads
            .into_iter()
            .map(ShardHitPayload::into_search_hit)
            .collect();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((hits, BTreeMap::new()));
    }

    let mut hits = Vec::with_capacity(payloads.len());
    let mut records = BTreeMap::new();
    let mut by_shard: BTreeMap<usize, Vec<s3v_query::snapshot::RerankedHit>> = BTreeMap::new();

    for payload in payloads {
        match payload {
            ShardHitPayload::HitsOnly(hit) => hits.push(hit),
            ShardHitPayload::Materialized { hit, doc, .. } => {
                if let Some(doc) = doc {
                    records.insert(hit.key.clone(), (*doc).clone());
                }
                hits.push(hit);
            }
            ShardHitPayload::Deferred { rhit, shard_slot } => {
                hits.push(rhit.hit().clone());
                by_shard.entry(shard_slot).or_default().push(rhit);
            }
        }
    }

    if by_shard.is_empty() {
        deferred_contexts.clear();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((hits, records));
    }

    let mut tasks = Vec::with_capacity(by_shard.len());
    for (slot, winners) in by_shard {
        let ctx = deferred_contexts
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or_else(|| Error::Corrupt("deferred shard context missing".into()))?;
        tasks.push((ctx, winners));
    }
    let task_count = tasks.len();
    // Release any ProtectedViews for shards without surviving winners before Stage B reads.
    deferred_contexts.clear();

    let page_budget = Arc::new(tokio::sync::Semaphore::new(STAGE_B_SHARED_PAGE_BUDGET));
    let page_stats = Arc::new(s3v_query::snapshot::StageBPageStats::default());
    let mut stream = futures::stream::iter(tasks.into_iter().map(|(ctx, winners)| {
        let page_budget = Arc::clone(&page_budget);
        let page_stats = Arc::clone(&page_stats);
        async move {
            let materialized = engine
                .materialize_deferred_shard_winners_with_page_budget(
                    &ctx.shard_id,
                    &ctx.snapshot,
                    ctx.view.as_deref(),
                    &winners,
                    deadline,
                    Some(&page_budget),
                    Some(&page_stats),
                )
                .await?;
            drop(winners);
            drop(ctx);
            Ok::<_, Error>(materialized)
        }
    }))
    .buffer_unordered(STAGE_B_CONCURRENT_SHARDS);

    while let Some(shard_docs) = stream.try_next().await? {
        match Arc::try_unwrap(shard_docs) {
            Ok(owned) => records.extend(owned),
            Err(shared) => {
                for (key, doc) in shared.iter() {
                    records.insert(key.clone(), doc.clone());
                }
            }
        }
    }

    let pages = page_stats.pages.load(std::sync::atomic::Ordering::Relaxed);
    let waits = page_stats.waits.load(std::sync::atomic::Ordering::Relaxed);
    s3v_query::snapshot::explain::record_stage_b_pages(pages);
    s3v_query::snapshot::explain::record_stage_b_materialized();
    engine.metrics().observe_sharded_stage_b_pages(pages);
    if waits > 0 {
        let wait_samples = page_stats.take_wait_samples();
        engine
            .metrics()
            .observe_sharded_stage_b_page_waits(waits, &wait_samples);
    }
    let merge_elapsed = merge_started.elapsed();
    s3v_query::snapshot::explain::record_stage_b_merge_us(
        s3v_query::snapshot::explain::saturating_u64_us(merge_elapsed.as_micros()),
    );
    engine
        .metrics()
        .observe_sharded_stage_b_merge(merge_elapsed, task_count);
    Ok((hits, records))
}

#[allow(clippy::too_many_arguments)]
async fn probe_vector_shards(
    engine: &Engine,
    principal: &Principal,
    shards: &[IndexId],
    indices: &[usize],
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    stage: &mut VectorReadStage,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) -> Result<VectorProbeOutcome> {
    let targets: Vec<IndexId> = indices.iter().map(|&idx| shards[idx].clone()).collect();
    let target_len = targets.len();
    let op_fanout = shard_engine_op_fanout(engine);
    let fanout = op_fanout.min(shard_cpu_fanout(engine));
    let base_deferred_len = deferred_contexts.len();
    let mut payloads = Vec::new();
    let mut scanned = 0u64;
    let mut effective_raw_hits = 0usize;
    let filtered = filter.is_some();
    if should_use_global_rerank(target_len) || (filtered && shared_cutoff.is_some()) {
        let plan = GlobalRerankPlan::new_with_shared_cutoff(
            engine,
            target_len,
            top_k,
            filtered,
            shared_cutoff,
        );
        let per_shard_override = plan.per_shard_rerank_override(target_len);
        run_coordinated_waves_with_owner(
            engine,
            targets,
            &plan,
            filtered,
            true,
            owner_map,
            &mut payloads,
            deferred_contexts,
            &mut scanned,
            &mut effective_raw_hits,
            Some(stage),
            top_k,
            base_deferred_len,
            |slot, shard_id, coordinator| {
                let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
                async move {
                    let shard_started = std::time::Instant::now();
                    let mut local_stage = VectorReadStage::default();
                    let query_fut = engine
                        .query_vector_documents_deferred(
                            principal,
                            &shard_id,
                            vector,
                            top_k,
                            filter,
                            Some(deadline),
                            &mut local_stage,
                        )
                        .boxed();
                    coordinator.set_slot_shard_id(slot, &shard_id);
                    let coord_fut = s3v_query::snapshot::with_global_rerank_shard(
                        Arc::clone(&coordinator),
                        slot,
                        query_fut,
                    );
                    let outcome = s3v_query::snapshot::with_shard_key_ownership(owner, async {
                        match per_shard_override {
                            Some(rerank) => {
                                s3v_query::snapshot::with_compact_rerank_override(rerank, coord_fut)
                                    .await
                            }
                            None => coord_fut.await,
                        }
                    })
                    .await?;
                    let effective_hits = outcome_hit_len(&outcome)
                        .max(coordinator.slot_proven_count(slot).min(top_k));
                    Ok::<_, Error>((
                        shard_id,
                        outcome,
                        Some(local_stage),
                        effective_hits,
                        shard_started.elapsed(),
                    ))
                }
                .boxed()
            },
        )
        .await?;
    } else {
        let per_shard_rerank =
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), targets.len(), top_k);
        let results = run_work_stealing_fanout(engine, targets, fanout, |_, shard_id| {
            let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
            async move {
                let shard_started = std::time::Instant::now();
                let mut local_stage = VectorReadStage::default();
                let query_fut = engine
                    .query_vector_documents_deferred(
                        principal,
                        &shard_id,
                        vector,
                        top_k,
                        filter,
                        Some(deadline),
                        &mut local_stage,
                    )
                    .boxed();
                let outcome = s3v_query::snapshot::with_shard_key_ownership(owner, async {
                    match per_shard_rerank {
                        Some(rerank) => {
                            s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut)
                                .await
                        }
                        None => query_fut.await,
                    }
                })
                .await?;
                let effective_hits = outcome_hit_len(&outcome);
                Ok::<_, Error>((
                    shard_id,
                    outcome,
                    Some(local_stage),
                    effective_hits,
                    shard_started.elapsed(),
                ))
            }
            .boxed()
        })
        .await?;
        let slowest_shard = results
            .iter()
            .map(|(_, _, _, _, elapsed)| *elapsed)
            .max()
            .unwrap_or(Duration::ZERO);
        engine
            .metrics()
            .observe_sharded_wave(false, results.len(), slowest_shard, None, false);
        let pruned = fold_and_prune_wave(
            results
                .into_iter()
                .map(|(id, out, st, hits, _)| (id, out, st, hits)),
            owner_map,
            &mut payloads,
            deferred_contexts,
            &mut scanned,
            &mut effective_raw_hits,
            Some(stage),
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);
    }
    Ok(VectorProbeOutcome {
        payloads,
        scanned,
        effective_raw_hits,
        probed_shards: target_len,
    })
}

/// Scatter a vector `QueryVectors` / `search` request across `allowed_shards` (or Global Read
/// Tree routed shards when `allowed_shards` is `None`), expanding to remaining shards if a
/// metadata-filtered query returns fewer than `top_k` matches.
#[allow(clippy::too_many_arguments)]
pub(super) async fn query_vectors_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    allowed_shards: Option<&[usize]>,
    stage: &mut VectorReadStage,
) -> Result<(Vec<SearchHit>, BTreeMap<String, VersionedDocument>, u64)> {
    const MAX_REBALANCE_READ_RETRIES: usize = 3;
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    let deadline = vector_read_deadline();
    let mut total_scanned = 0u64;
    for retry in 0..=MAX_REBALANCE_READ_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let resolved = api.resolve_fenced_record(&fence, record).await?;
        let active = resolved.as_ref();
        let engine = &api.engine;
        let shards = active.effective_shards();
        if shards.is_empty() || top_k == 0 {
            return Ok((Vec::new(), BTreeMap::new(), total_scanned));
        }
        let owner_map = ShardOwnershipMap::new(active);

        let plan_started = std::time::Instant::now();
        let (routed_indices, routed_tree) = if allowed_shards.is_none() {
            resolve_global_tree_routes_with_tree(api, active, vector, filter.is_some()).await?
        } else {
            (None, None)
        };
        let initial_indices = match routed_indices.as_deref() {
            Some(routed) => routed.to_vec(),
            None => shard_target_indices(shards.len(), allowed_shards),
        };
        engine
            .metrics()
            .observe_sharded_plan(plan_started.elapsed());
        if initial_indices.is_empty() {
            if api.revalidate_sharded_read_routing(active).await?.is_some() {
                drop(rebalance_guard);
                if retry < MAX_REBALANCE_READ_RETRIES {
                    continue;
                }
                return Err(Error::Fenced);
            }
            return Ok((Vec::new(), BTreeMap::new(), total_scanned));
        }

        let skip_matched = s3v_query::snapshot::skip_matched_records();
        let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
            active.schema.metric,
            active.schema.dimension,
            vector,
        ));
        let mut local_stage = VectorReadStage::default();
        *stage = VectorReadStage::default();
        let (merged_payloads, mut deferred_contexts, scanned) =
            match s3v_query::snapshot::with_prepared_vector_query(
                Arc::clone(&prepared),
                async {
                    let prepared_vector = prepared.vector();
                    let shared_cutoff = (filter.is_some() && shards.len() > 1)
                        .then(|| new_query_shared_cutoff(engine, top_k))
                        .flatten();
                    let mut deferred_contexts = Vec::new();
                    let initial = probe_vector_shards(
                        engine,
                        principal,
                        shards,
                        &initial_indices,
                        prepared_vector,
                        top_k,
                        filter,
                        deadline,
                        owner_map.as_ref(),
                        &mut deferred_contexts,
                        &mut local_stage,
                        shared_cutoff.clone(),
                    )
                    .boxed()
                    .await?;
                    let mut scanned = initial.scanned;
                    let initial_raw_hits = initial.effective_raw_hits;
                    let mut merged_payloads = merge_sharded_hit_payloads(initial.payloads, top_k);
                    prune_unreferenced_deferred_contexts(&mut deferred_contexts, &merged_payloads);

                    if filter.is_some()
                        && let Some(routed) = routed_indices.as_deref()
                    {
                        let mut ignored_age = 0u64;
                        let expand_plan_started = std::time::Instant::now();
                        let mut planner = FilteredExpansionPlanner::new(
                            api,
                            active,
                            routed_tree.as_deref(),
                            prepared_vector,
                            routed,
                            filter,
                            None,
                            ReadConsistency::Strong,
                            &mut ignored_age,
                            initial_indices.len(),
                            initial_raw_hits,
                        )
                        .await?;
                        engine
                            .metrics()
                            .observe_sharded_plan(expand_plan_started.elapsed());
                        while let Some(batch_indices) = planner.next_batch(&merged_payloads, top_k)
                        {
                            let batch_len = batch_indices.len();
                            let extra = probe_vector_shards(
                                engine,
                                principal,
                                shards,
                                &batch_indices,
                                prepared_vector,
                                top_k,
                                filter,
                                deadline,
                                owner_map.as_ref(),
                                &mut deferred_contexts,
                                &mut local_stage,
                                shared_cutoff.clone(),
                            )
                            .boxed()
                            .await?;
                            let batch_raw_hits = extra.effective_raw_hits;
                            scanned = scanned.saturating_add(extra.scanned);
                            merged_payloads.extend(extra.payloads);
                            merged_payloads = merge_sharded_hit_payloads(merged_payloads, top_k);
                            let pruned = prune_unreferenced_deferred_contexts(
                                &mut deferred_contexts,
                                &merged_payloads,
                            );
                            engine.metrics().observe_sharded_pruned_contexts(pruned);
                            planner.record_round(batch_len, batch_raw_hits, extra.probed_shards);
                        }
                    }
                    Ok::<_, Error>((merged_payloads, deferred_contexts, scanned))
                }
                .boxed(),
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    *stage = local_stage;
                    return Err(err);
                }
            };

        if !skip_matched {
            *stage = VectorReadStage::Materialize;
        } else {
            *stage = local_stage;
        }
        let (merged_hits, winning_records) = materialize_merged_winners(
            engine,
            merged_payloads,
            &mut deferred_contexts,
            !skip_matched,
            deadline,
        )
        .await?;
        total_scanned = total_scanned.saturating_add(scanned);
        if api.revalidate_sharded_read_routing(active).await?.is_some() {
            drop(rebalance_guard);
            if retry < MAX_REBALANCE_READ_RETRIES {
                continue;
            }
            return Err(Error::Fenced);
        }
        return Ok((merged_hits, winning_records, total_scanned));
    }
    Err(Error::Fenced)
}

#[cfg(test)]
fn merge_vector_hits(hits: Vec<SearchHit>, top_k: usize) -> Vec<SearchHit> {
    merge_sharded_hit_payloads(
        hits.into_iter().map(ShardHitPayload::HitsOnly).collect(),
        top_k,
    )
    .into_iter()
    .map(ShardHitPayload::into_search_hit)
    .collect()
}

/// Stateless merged lexicographical pagination across all `K` shards using `after_key`,
/// bounding retained memory per request to at most `max_results + 1` records while preserving
/// their `SharedWalBatchBudget` reservation until dropped.
fn merge_shard_list_page(
    merged: &mut crate::query::snapshot::MaterializedVectorPage,
    page: crate::query::snapshot::MaterializedVectorPage,
    max_results: usize,
) {
    merged.merge_sorted(page, max_results.saturating_add(1));
}

pub(super) async fn list_vectors_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    after_key: &str,
    max_results: usize,
    segment_count: Option<u32>,
    segment_index: Option<u32>,
) -> ApiResult<(crate::query::snapshot::MaterializedVectorPage, bool)> {
    const MAX_REBALANCE_READ_RETRIES: usize = 3;
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    for retry in 0..=MAX_REBALANCE_READ_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let resolved = api.resolve_fenced_record(&fence, record).await?;
        let active = resolved.as_ref();
        let engine = &api.engine;
        let ownership = active.virtual_partition_map.is_some().then_some(active);
        let shards = active.effective_shards().to_vec();
        let mut stream = futures::stream::iter(shards.into_iter().enumerate().map(
            |(shard_idx, shard_id)| async move {
                let mut cut = engine.select_list_snapshot(principal, &shard_id).await?;
                cut.slot_cut = None;
                let owner_filter =
                    ownership.map(|owner_record| ShardOwnership::new(owner_record, shard_idx));
                read_shard_list_page(
                    engine,
                    principal,
                    &shard_id,
                    &cut,
                    after_key,
                    max_results,
                    segment_count,
                    segment_index,
                    owner_filter,
                )
                .await
            },
        ))
        .buffer_unordered(shard_engine_op_fanout(engine));

        let mut merged = crate::query::snapshot::MaterializedVectorPage::empty();
        while let Some(page) = stream.try_next().await? {
            merge_shard_list_page(&mut merged, page, max_results);
        }
        if api.revalidate_sharded_read_routing(active).await?.is_some() {
            drop(rebalance_guard);
            if retry < MAX_REBALANCE_READ_RETRIES {
                continue;
            }
            return Err(Error::Fenced.into());
        }
        let has_more = merged.len() > max_results;
        merged.filter_and_truncate(|_| true, max_results);
        return Ok((merged, has_more));
    }
    Err(Error::Fenced.into())
}

#[allow(clippy::too_many_arguments)]
async fn read_shard_list_page(
    engine: &Engine,
    principal: &Principal,
    id: &IndexId,
    cut: &Snapshot,
    cursor: &str,
    max_results: usize,
    segment_count: Option<u32>,
    segment_index: Option<u32>,
    owner_filter: Option<ShardOwnership<'_>>,
) -> ApiResult<crate::query::snapshot::MaterializedVectorPage> {
    match (segment_count, segment_index, owner_filter) {
        (None, None, None) => Ok(engine
            .read_vector_page(principal, id, cut, cursor, max_results + 1)
            .await?),
        (Some(count), Some(index), owner) => {
            let batch_limit = (max_results + 1)
                .saturating_mul(count as usize)
                .clamp(max_results + 1, 512);
            let mut scan_cursor = cursor.to_owned();
            let mut collected = crate::query::snapshot::MaterializedVectorPage::empty();
            loop {
                let mut batch = engine
                    .read_vector_page(principal, id, cut, &scan_cursor, batch_limit)
                    .await?;
                let batch_len = batch.len();
                let next_cursor = batch.last().map(|r| r.document.key.clone());
                let remaining = (max_results + 1).saturating_sub(collected.len());
                batch.filter_and_truncate(
                    |record| {
                        key_in_segment(&record.document.key, count, index)
                            && owner.is_none_or(|check| check.owns_key(&record.document.key))
                    },
                    remaining,
                );
                collected.merge_sorted(batch, max_results + 1);
                if collected.len() > max_results || batch_len < batch_limit {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                scan_cursor = next;
            }
            Ok(collected)
        }
        (None, None, Some(owner)) => {
            let batch_limit = (max_results + 1)
                .saturating_mul(2)
                .clamp(max_results + 1, 512);
            let mut scan_cursor = cursor.to_owned();
            let mut collected = crate::query::snapshot::MaterializedVectorPage::empty();
            loop {
                let mut batch = engine
                    .read_vector_page(principal, id, cut, &scan_cursor, batch_limit)
                    .await?;
                let batch_len = batch.len();
                let next_cursor = batch.last().map(|r| r.document.key.clone());
                let remaining = (max_results + 1).saturating_sub(collected.len());
                batch.filter_and_truncate(|record| owner.owns_key(&record.document.key), remaining);
                collected.merge_sorted(batch, max_results + 1);
                if collected.len() > max_results || batch_len < batch_limit {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                scan_cursor = next;
            }
            Ok(collected)
        }
        _ => Err(super::invalid(
            "segmentCount and segmentIndex must both be specified together",
        )),
    }
}

pub(super) async fn select_sharded_query_snapshots_for(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
    allowed_shards: Option<&[usize]>,
) -> Result<(BTreeMap<usize, Snapshot>, u64)> {
    let shards = record.effective_shards();
    let targets: Vec<(usize, IndexId)> = shard_target_indices(shards.len(), allowed_shards)
        .into_iter()
        .map(|idx| (idx, shards[idx].clone()))
        .collect();
    if targets.is_empty() {
        return Ok((BTreeMap::new(), 0));
    }
    let admit_started = std::time::Instant::now();
    let _engine_permit = engine.admit_operation()?;
    engine
        .metrics()
        .observe_sharded_admission_wait(admit_started.elapsed());
    let mut stream = futures::stream::iter(targets.into_iter().map(|(idx, shard_id)| async move {
        let (snapshot, age_ms) = engine
            .select_query_snapshot_admitted(principal, &shard_id, consistency)
            .await?;
        Ok::<_, Error>((idx, snapshot, age_ms))
    }))
    .buffer_unordered(shard_snapshot_fanout(engine));

    let mut selected = BTreeMap::new();
    let mut max_age_ms = 0u64;
    while let Some((idx, snapshot, age_ms)) = stream.try_next().await? {
        selected.insert(idx, snapshot);
        max_age_ms = max_age_ms.max(age_ms);
    }
    Ok((selected, max_age_ms))
}

pub(super) async fn select_sharded_query_snapshots(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
) -> Result<(Vec<Snapshot>, u64)> {
    let shard_len = record.effective_shards().len();
    let (selected, max_age_ms) =
        select_sharded_query_snapshots_for(engine, principal, record, consistency, None).await?;
    let snapshots = (0..shard_len)
        .map(|idx| {
            selected
                .get(&idx)
                .cloned()
                .expect("every shard snapshot selected")
        })
        .collect();
    Ok((snapshots, max_age_ms))
}

#[allow(clippy::too_many_arguments)]
async fn query_snapshot_once(
    engine: &Engine,
    shard_id: IndexId,
    cut: Snapshot,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    per_shard_rerank: Option<usize>,
    coordinator: Option<(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
) -> Result<(EngineVectorOutcome, usize)> {
    let mut stage = VectorReadStage::default();
    let query_fut = engine
        .query_vector_documents_deferred_on_snapshot(
            &shard_id,
            cut,
            vector,
            top_k,
            filter,
            Some(deadline),
            &mut stage,
        )
        .boxed();
    let coord_slot_ref = coordinator
        .as_ref()
        .map(|(slot, coord)| (*slot, Arc::clone(coord)));
    let outcome = match (per_shard_rerank, coordinator) {
        (Some(rerank), Some((slot, coord))) => {
            coord.set_slot_shard_id(slot, &shard_id);
            s3v_query::snapshot::with_compact_rerank_override(
                rerank,
                s3v_query::snapshot::with_global_rerank_shard(coord, slot, query_fut),
            )
            .await?
        }
        (Some(rerank), None) => {
            s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut).await?
        }
        (None, Some((slot, coord))) => {
            coord.set_slot_shard_id(slot, &shard_id);
            s3v_query::snapshot::with_global_rerank_shard(coord, slot, query_fut).await?
        }
        (None, None) => query_fut.await?,
    };
    let proven = coord_slot_ref.map_or(0, |(slot, coord)| coord.slot_proven_count(slot).min(top_k));
    let effective_hits = outcome_hit_len(&outcome).max(proven);
    Ok((outcome, effective_hits))
}

fn is_retryable_hedge_error(err: &Error) -> bool {
    matches!(err, Error::Dependency(_) | Error::Capacity(_))
}

fn active_hedge_policy(
    engine: &Engine,
    consistency: ReadConsistency,
) -> Option<&Arc<super::wave_policy::StragglerHedgePolicy>> {
    engine.straggler_hedge_policy().filter(|policy| {
        policy.is_enabled()
            && super::wave_policy::StragglerHedgePolicy::can_hedge_read(consistency, true)
    })
}

pub(super) fn new_request_hedge_budget(
    engine: &Engine,
    consistency: ReadConsistency,
) -> Arc<std::sync::atomic::AtomicUsize> {
    Arc::new(std::sync::atomic::AtomicUsize::new(
        active_hedge_policy(engine, consistency)
            .map_or(0, |policy| policy.max_hedges_per_request()),
    ))
}

fn publish_primary_cutoff(
    shared_cutoff: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    primary_coord: Option<&(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
) {
    if let (Some(shared), Some((slot, coord))) = (shared_cutoff, primary_coord) {
        coord.merge_slot_cutoff(*slot, shared);
    }
}

fn publish_duplicate_cutoff(
    shared_cutoff: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    dup_isolated: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) {
    if let (Some(shared), Some(iso)) = (shared_cutoff, dup_isolated) {
        shared.merge_from(iso);
    }
}

#[cfg(test)]
tokio::task_local! {
    static IN_HEDGE_DUPLICATE: bool;
}

#[cfg(test)]
fn is_hedge_duplicate_attempt() -> bool {
    IN_HEDGE_DUPLICATE.try_with(|v| *v).unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
async fn run_snapshot_shard_with_optional_hedge(
    engine: &Engine,
    shard_id: IndexId,
    cut: Snapshot,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    per_shard_rerank: Option<usize>,
    coordinator: Option<(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
    plan_for_dup: Option<(&GlobalRerankPlan, bool)>,
    hedge_policy: Option<&Arc<super::wave_policy::StragglerHedgePolicy>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<WaveShardResult> {
    let shard_started = std::time::Instant::now();
    #[cfg(test)]
    let hedge_policy = hedge_policy.filter(|p| p.allows_test_shard(&shard_id.index));
    let Some(policy) = hedge_policy else {
        let (outcome, effective_hits) = query_snapshot_once(
            engine,
            shard_id.clone(),
            cut,
            vector,
            top_k,
            filter,
            deadline,
            per_shard_rerank,
            coordinator,
        )
        .await?;
        return Ok((
            shard_id,
            outcome,
            None,
            effective_hits,
            shard_started.elapsed(),
        ));
    };

    let shared_cutoff = plan_for_dup.and_then(|(plan, _)| plan.shared_cutoff());
    let primary_coord = coordinator
        .as_ref()
        .map(|(slot, coord)| (*slot, Arc::clone(coord)));

    let primary_fut = query_snapshot_once(
        engine,
        shard_id.clone(),
        cut.clone(),
        vector,
        top_k,
        filter,
        deadline,
        per_shard_rerank,
        coordinator,
    );
    tokio::pin!(primary_fut);
    let hedge_delay = policy.current_hedge_delay();

    let (outcome, effective_hits) = tokio::select! {
        biased;
        res = &mut primary_fut => {
            let val = res?;
            publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
            val
        }
        () = tokio::time::sleep(hedge_delay) => {
            let pressure = engine.wave_pressure();
            match policy.try_acquire_hedge(request_hedge_budget, pressure) {
                super::wave_policy::HedgeAttemptOutcome::Acquired(hedge_guard) => {
                    engine.metrics().observe_sharded_hedge_launched();
                    super::charge_active_request_work(1);
                    let dup_isolated = shared_cutoff.map(|shared| shared.snapshot_isolated());
                    let dup_coord = plan_for_dup.map(|(plan, filtered)| {
                        let cutoff = dup_isolated
                            .clone()
                            .or_else(|| plan.shared_cutoff().cloned());
                        (0usize, plan.coordinator_with_cutoff(1, filtered, cutoff))
                    });
                    let dup_query = query_snapshot_once(
                        engine,
                        shard_id.clone(),
                        cut,
                        vector,
                        top_k,
                        filter,
                        deadline,
                        per_shard_rerank,
                        dup_coord,
                    );
                    #[cfg(test)]
                    let dup_fut = IN_HEDGE_DUPLICATE.scope(true, dup_query);
                    #[cfg(not(test))]
                    let dup_fut = dup_query;
                    tokio::pin!(dup_fut);
                    tokio::select! {
                        biased;
                        res = &mut primary_fut => {
                            match res {
                                Ok(val) => {
                                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                                    val
                                }
                                Err(prim_err) => {
                                    if is_retryable_hedge_error(&prim_err) {
                                        match dup_fut.await {
                                            Ok(val) => {
                                                engine.metrics().observe_sharded_hedge_won();
                                                publish_duplicate_cutoff(
                                                    shared_cutoff,
                                                    dup_isolated.as_ref(),
                                                );
                                                val
                                            }
                                            Err(_) => return Err(prim_err),
                                        }
                                    } else {
                                        return Err(prim_err);
                                    }
                                }
                            }
                        }
                        res = &mut dup_fut => {
                            match res {
                                Ok(val) => {
                                    engine.metrics().observe_sharded_hedge_won();
                                    publish_duplicate_cutoff(
                                        shared_cutoff,
                                        dup_isolated.as_ref(),
                                    );
                                    val
                                }
                                Err(_) => {
                                    drop(hedge_guard);
                                    let val = primary_fut.await?;
                                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                                    val
                                }
                            }
                        }
                    }
                }
                super::wave_policy::HedgeAttemptOutcome::SuppressedPressure => {
                    engine.metrics().observe_sharded_hedge_suppressed_pressure();
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
                super::wave_policy::HedgeAttemptOutcome::BudgetExhausted => {
                    engine.metrics().observe_sharded_hedge_budget_exhausted();
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
                super::wave_policy::HedgeAttemptOutcome::Disabled => {
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
            }
        }
    };
    let elapsed = shard_started.elapsed();
    policy.record_shard_service_time(elapsed);
    Ok((shard_id, outcome, None, effective_hits, elapsed))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn probe_vector_snapshots(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    deadline: tokio::time::Instant,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<VectorProbeOutcome> {
    probe_vector_snapshots_with_owner(
        engine,
        targets,
        vector,
        top_k,
        filter,
        consistency,
        deadline,
        None,
        deferred_contexts,
        request_hedge_budget,
        None,
    )
    .await
}

tokio::task_local! {
    static EXPLAIN_SHARD_ORDINALS: Arc<std::collections::HashMap<IndexId, usize>>;
}

fn with_explain_shard_ordinals<'a, F>(
    shards: &[IndexId],
    fut: F,
) -> futures::future::Either<F, std::pin::Pin<Box<dyn Future<Output = F::Output> + Send + 'a>>>
where
    F: Future + Send + 'a,
{
    if !s3v_query::snapshot::explain::is_active() {
        return futures::future::Either::Left(fut);
    }
    let map: std::collections::HashMap<IndexId, usize> = shards
        .iter()
        .enumerate()
        .map(|(idx, id)| (id.clone(), idx))
        .collect();
    futures::future::Either::Right(Box::pin(EXPLAIN_SHARD_ORDINALS.scope(Arc::new(map), fut)))
}

#[inline]
fn explain_shard_ordinal(shard_id: &IndexId, fallback_slot: usize) -> usize {
    EXPLAIN_SHARD_ORDINALS
        .try_with(|map| map.get(shard_id).copied())
        .ok()
        .flatten()
        .unwrap_or(fallback_slot)
}

#[cfg(feature = "lexical-search")]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_vec_shard_explained<'a>(
    idx: usize,
    round: usize,
    engine: &'a Engine,
    vec_owner: Option<s3v_query::snapshot::ShardKeyOwnership>,
    shard_id: IndexId,
    cut: Snapshot,
    prepared_vector: &'a [f32],
    top_k: usize,
    filter: Option<&'a Filter>,
    deadline: tokio::time::Instant,
) -> futures::future::BoxFuture<'a, Result<crate::engine::EngineVectorOutcome>> {
    let inner = Box::pin(async move {
        let mut stage = VectorReadStage::default();
        engine
            .query_vector_documents_deferred_on_snapshot(
                &shard_id,
                cut,
                prepared_vector,
                top_k,
                filter,
                Some(deadline),
                &mut stage,
            )
            .await
    });
    Box::pin(s3v_query::snapshot::explain::scope_shard(
        idx,
        round,
        s3v_query::snapshot::with_shard_key_ownership(vec_owner, inner),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn probe_vector_snapshots_with_owner(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) -> Result<VectorProbeOutcome> {
    let targets: Vec<(IndexId, Snapshot)> = if let Some(active_filter) = filter {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        targets
            .into_iter()
            .filter(|(shard_id, cut)| {
                !engine.shard_filter_definitely_empty_on_snapshot_compiled(
                    shard_id,
                    cut,
                    &compiled,
                    active_filter,
                )
            })
            .collect()
    } else {
        targets
    };
    let target_len = targets.len();
    if target_len == 0 {
        return Ok(VectorProbeOutcome::default());
    }
    let explain_active = s3v_query::snapshot::explain::is_active();
    let explain_probe_started = explain_active.then(std::time::Instant::now);
    let explain_round = if explain_active {
        s3v_query::snapshot::explain::current_expansion_round()
    } else {
        0
    };
    if explain_active {
        s3v_query::snapshot::explain::add_probed_shards(target_len);
    }
    let hedge_policy = active_hedge_policy(engine, consistency);
    let fanout = shard_cpu_fanout(engine);
    let base_deferred_len = deferred_contexts.len();
    let mut payloads = Vec::new();
    let mut scanned_vectors = 0u64;
    let mut effective_raw_hits = 0usize;
    let filtered = filter.is_some();
    if should_use_global_rerank(target_len) || (filtered && shared_cutoff.is_some()) {
        let plan = GlobalRerankPlan::new_with_shared_cutoff(
            engine,
            target_len,
            top_k,
            filtered,
            shared_cutoff,
        )
        .with_isolated_wave_cutoff(hedge_policy.is_some());
        let per_shard_override = plan.per_shard_rerank_override(target_len);
        let plan_ref = &plan;
        let hedge_ref = hedge_policy;
        let budget_ref = request_hedge_budget;
        run_coordinated_waves_with_owner(
            engine,
            targets,
            &plan,
            filtered,
            false,
            owner_map,
            &mut payloads,
            deferred_contexts,
            &mut scanned_vectors,
            &mut effective_raw_hits,
            None,
            top_k,
            base_deferred_len,
            |slot, (shard_id, cut), coordinator| {
                let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
                let shard_index = if explain_active {
                    explain_shard_ordinal(&shard_id, slot)
                } else {
                    0
                };
                let inner = s3v_query::snapshot::with_shard_key_ownership(
                    owner,
                    run_snapshot_shard_with_optional_hedge(
                        engine,
                        shard_id,
                        cut,
                        vector,
                        top_k,
                        filter,
                        deadline,
                        per_shard_override,
                        Some((slot, coordinator)),
                        Some((plan_ref, filtered)),
                        hedge_ref,
                        budget_ref,
                    ),
                );
                if explain_active {
                    s3v_query::snapshot::explain::scope_shard(shard_index, explain_round, inner)
                        .boxed()
                } else {
                    inner.boxed()
                }
            },
        )
        .await?;
    } else {
        let per_shard_rerank =
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), target_len, top_k);
        let hedge_ref = hedge_policy;
        let budget_ref = request_hedge_budget;
        let results = run_work_stealing_fanout(engine, targets, fanout, |slot, (shard_id, cut)| {
            let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
            let shard_index = if explain_active {
                explain_shard_ordinal(&shard_id, slot)
            } else {
                0
            };
            let inner = s3v_query::snapshot::with_shard_key_ownership(
                owner,
                run_snapshot_shard_with_optional_hedge(
                    engine,
                    shard_id,
                    cut,
                    vector,
                    top_k,
                    filter,
                    deadline,
                    per_shard_rerank,
                    None,
                    None,
                    hedge_ref,
                    budget_ref,
                ),
            );
            if explain_active {
                s3v_query::snapshot::explain::scope_shard(shard_index, explain_round, inner).boxed()
            } else {
                inner.boxed()
            }
        })
        .await?;
        let slowest_shard = results
            .iter()
            .map(|(_, _, _, _, elapsed)| *elapsed)
            .max()
            .unwrap_or(Duration::ZERO);
        engine
            .metrics()
            .observe_sharded_wave(false, results.len(), slowest_shard, None, false);
        let pruned = fold_and_prune_wave(
            results
                .into_iter()
                .map(|(id, out, st, hits, _)| (id, out, st, hits)),
            owner_map,
            &mut payloads,
            deferred_contexts,
            &mut scanned_vectors,
            &mut effective_raw_hits,
            None,
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);
    }
    if let Some(started) = explain_probe_started {
        s3v_query::snapshot::explain::record_shard_probe_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }
    Ok(VectorProbeOutcome {
        payloads,
        scanned: scanned_vectors,
        effective_raw_hits,
        probed_shards: target_len,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_native_vector_outcome(
    merged_hits: Vec<SearchHit>,
    shard_maps: &[Arc<BTreeMap<String, VersionedDocument>>],
    scanned_vectors: u64,
    vector_len: usize,
    request: &NativeQueryRequest,
    need_docs: bool,
) -> Result<(Vec<NativeQueryHit>, QueryMeterStats)> {
    let mut returned_bytes = 0u64;
    let mut hits = Vec::with_capacity(merged_hits.len());
    for (idx, hit) in merged_hits.into_iter().enumerate() {
        if !hit.distance.is_finite() {
            return Err(Error::Invalid("computed distance is non-finite".into()));
        }
        let doc = if need_docs || !shard_maps.is_empty() {
            let found = lookup_shard_doc(shard_maps, &hit.key);
            if let Some(entry) = found {
                returned_bytes = returned_bytes
                    .saturating_add(crate::quota::document_bytes(&entry.document).unwrap_or(0));
            }
            if need_docs {
                Some(found.ok_or_else(|| Error::Corrupt("query member missing".into()))?)
            } else {
                None
            }
        } else {
            None
        };
        hits.push(NativeQueryHit {
            key: hit.key,
            score: hit.distance,
            distance: Some(hit.distance),
            lexical_rank: None,
            vector_rank: Some(idx + 1),
            vector_score: Some(1.0 / (1.0 + hit.distance.max(0.0))),
            lexical_score: None,
            vector: doc
                .filter(|_| request.include_vector)
                .map(|d| d.document.vector.clone()),
            metadata: doc
                .filter(|_| request.include_metadata)
                .map(|d| d.document.metadata.clone()),
            text: doc
                .filter(|_| request.include_text)
                .and_then(|d| d.document.text.clone()),
        });
    }
    Ok((
        hits,
        QueryMeterStats {
            scanned_vectors,
            lexical_docs_scored: 0,
            queried_bytes: (vector_len as u64)
                .saturating_mul(4)
                .saturating_add(returned_bytes),
            ..QueryMeterStats::default()
        },
    ))
}

/// Execute a single `NativeQueryMode::Vector` request over only the routed shard subset,
/// expanding snapshot selection and probes to remaining shards only when filtered underfill
/// occurs.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded_with_eligibility(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    eligibility: Option<ShardFilterEligibility>,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats, Vec<usize>)> {
    let request_hedge_budget = new_request_hedge_budget(&api.engine, consistency);
    execute_native_vector_query_sharded_with_eligibility_and_budget(
        api,
        principal,
        record,
        routed_indices,
        None,
        initial_snapshots,
        consistency,
        snapshot_age_ms,
        eligibility,
        request,
        facet_fields,
        max_facet_buckets_per_field,
        &request_hedge_budget,
        vector_read_deadline(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded_with_eligibility_and_budget(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    routed_tree: Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    eligibility: Option<ShardFilterEligibility>,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
    deadline: tokio::time::Instant,
) -> Result<(NativeQueryResponse, QueryMeterStats, Vec<usize>)> {
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let vector = request
        .vector
        .as_deref()
        .expect("validated vector query input");
    let mut snapshot_age_ms = snapshot_age_ms.max(
        eligibility
            .as_ref()
            .map_or(0, ShardFilterEligibility::skipped_max_age_ms),
    );
    if let Some(elig) = eligibility.as_ref() {
        s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
        s3v_query::snapshot::explain::record_pruned_empty_shards(elig.skipped_count());
    } else {
        s3v_query::snapshot::explain::record_eligible_shards(record.effective_shards().len());
    }
    if eligibility
        .as_ref()
        .is_some_and(ShardFilterEligibility::is_empty)
        || initial_snapshots.is_empty()
    {
        return Ok((
            NativeQueryResponse {
                mode: request.mode,
                metric: record.schema.metric,
                consistency,
                snapshot_age_ms,
                hits: Vec::new(),
                facets: BTreeMap::new(),
                explain: None,
            },
            QueryMeterStats {
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                queried_bytes: (vector.len() as u64).saturating_mul(4),
                ..QueryMeterStats::default()
            },
            Vec::new(),
        ));
    }
    let shards = record.effective_shards();
    let owner_map = ShardOwnershipMap::new(record);
    let mut probed_indices: Vec<usize> = initial_snapshots.keys().copied().collect();
    let targets: Vec<(IndexId, Snapshot)> = initial_snapshots
        .into_iter()
        .map(|(idx, cut)| (shards[idx].clone(), cut))
        .collect();
    let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
        record.schema.metric,
        record.schema.dimension,
        vector,
    ));
    let (merged_payloads, mut deferred_contexts, scanned_vectors, snapshot_age_ms) =
        with_explain_shard_ordinals(
            shards,
            s3v_query::snapshot::with_skip_matched_records(
                !need_docs,
                s3v_query::snapshot::with_prepared_vector_query(
                    Arc::clone(&prepared),
                    async {
                        let prepared_vector = prepared.vector();
                        let initial_probed = targets.len();
                        let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                            .then(|| new_query_shared_cutoff(engine, request.top_k))
                            .flatten();
                        let mut deferred_contexts = Vec::new();
                        let initial = {
                            let admit_started = std::time::Instant::now();
                            let _engine_permit = engine.admit_operation()?;
                            let admit_elapsed = admit_started.elapsed();
                            s3v_query::snapshot::explain::record_admit_wait_us(
                                s3v_query::snapshot::explain::saturating_u64_us(
                                    admit_elapsed.as_micros(),
                                ),
                            );
                            engine
                                .metrics()
                                .observe_sharded_admission_wait(admit_elapsed);
                            probe_vector_snapshots_with_owner(
                                engine,
                                targets,
                                prepared_vector,
                                request.top_k,
                                request.filter.as_ref(),
                                consistency,
                                deadline,
                                owner_map.as_ref(),
                                &mut deferred_contexts,
                                request_hedge_budget,
                                shared_cutoff.clone(),
                            )
                            .boxed()
                            .await?
                        };
                        let mut scanned_vectors = initial.scanned;
                        let initial_raw_hits = initial.effective_raw_hits;
                        let mut merged_payloads =
                            merge_sharded_hit_payloads(initial.payloads, request.top_k);
                        prune_unreferenced_deferred_contexts(
                            &mut deferred_contexts,
                            &merged_payloads,
                        );

                        if request.filter.is_some()
                            && let Some(routed) = routed_indices.as_deref()
                        {
                            let expand_plan_started = std::time::Instant::now();
                            let mut planner = FilteredExpansionPlanner::new(
                                api,
                                record,
                                routed_tree.as_deref(),
                                prepared_vector,
                                routed,
                                request.filter.as_ref(),
                                eligibility.as_ref(),
                                consistency,
                                &mut snapshot_age_ms,
                                initial_probed,
                                initial_raw_hits,
                            )
                            .await?;
                            engine
                                .metrics()
                                .observe_sharded_plan(expand_plan_started.elapsed());
                            while let Some(batch_indices) =
                                planner.next_batch(&merged_payloads, request.top_k)
                            {
                                s3v_query::snapshot::explain::record_expansion_round();
                                let select_started = s3v_query::snapshot::explain::start_timer();
                                let (extra_snapshots, extra_age) =
                                    select_sharded_query_snapshots_for(
                                        engine,
                                        principal,
                                        record,
                                        consistency,
                                        Some(&batch_indices),
                                    )
                                    .await?;
                                if let Some(started) = select_started {
                                    s3v_query::snapshot::explain::record_snapshot_select_us(
                                        s3v_query::snapshot::explain::saturating_u64_us(
                                            started.elapsed().as_micros(),
                                        ),
                                    );
                                }
                                snapshot_age_ms = snapshot_age_ms.max(extra_age);
                                probed_indices.extend(extra_snapshots.keys().copied());
                                let batch_probed = extra_snapshots.len();
                                let extra_targets: Vec<(IndexId, Snapshot)> = extra_snapshots
                                    .into_iter()
                                    .map(|(idx, cut)| (shards[idx].clone(), cut))
                                    .collect();
                                let extra = {
                                    let admit_started = std::time::Instant::now();
                                    let _engine_permit = engine.admit_operation()?;
                                    let admit_elapsed = admit_started.elapsed();
                                    s3v_query::snapshot::explain::record_admit_wait_us(
                                        s3v_query::snapshot::explain::saturating_u64_us(
                                            admit_elapsed.as_micros(),
                                        ),
                                    );
                                    engine
                                        .metrics()
                                        .observe_sharded_admission_wait(admit_elapsed);
                                    probe_vector_snapshots_with_owner(
                                        engine,
                                        extra_targets,
                                        prepared_vector,
                                        request.top_k,
                                        request.filter.as_ref(),
                                        consistency,
                                        deadline,
                                        owner_map.as_ref(),
                                        &mut deferred_contexts,
                                        request_hedge_budget,
                                        shared_cutoff.clone(),
                                    )
                                    .boxed()
                                    .await?
                                };
                                let batch_raw_hits = extra.effective_raw_hits;
                                scanned_vectors = scanned_vectors.saturating_add(extra.scanned);
                                merged_payloads.extend(extra.payloads);
                                merged_payloads =
                                    merge_sharded_hit_payloads(merged_payloads, request.top_k);
                                prune_unreferenced_deferred_contexts(
                                    &mut deferred_contexts,
                                    &merged_payloads,
                                );
                                planner.record_round(
                                    batch_probed,
                                    batch_raw_hits,
                                    extra.probed_shards,
                                );
                            }
                        }
                        Ok::<_, Error>((
                            merged_payloads,
                            deferred_contexts,
                            scanned_vectors,
                            snapshot_age_ms,
                        ))
                    }
                    .boxed(),
                ),
            ),
        )
        .await?;

    let (merged_hits, winning_records) = materialize_merged_winners(
        engine,
        merged_payloads,
        &mut deferred_contexts,
        need_docs,
        deadline,
    )
    .await?;
    let shard_maps = if winning_records.is_empty() {
        Vec::new()
    } else {
        vec![Arc::new(winning_records)]
    };

    let (hits, stats) = build_native_vector_outcome(
        merged_hits,
        &shard_maps,
        scanned_vectors,
        vector.len(),
        &request,
        need_docs,
    )?;
    let facets_started = s3v_query::snapshot::explain::start_timer();
    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;
    if let Some(started) = facets_started {
        s3v_query::snapshot::explain::record_facet_compute_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
            explain: None,
        },
        stats,
        probed_indices,
    ))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats, Vec<usize>)> {
    execute_native_vector_query_sharded_with_eligibility(
        api,
        principal,
        record,
        routed_indices,
        initial_snapshots,
        consistency,
        snapshot_age_ms,
        None,
        request,
        facet_fields,
        max_facet_buckets_per_field,
    )
    .await
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_query_sharded(
    api: &Api,
    record: &IndexRecord,
    snapshots: &[Snapshot],
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    text_fields: Option<BTreeMap<String, f64>>,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats)> {
    let request_hedge_budget = new_request_hedge_budget(&api.engine, consistency);
    execute_native_query_sharded_with_budget(
        api,
        record,
        snapshots,
        consistency,
        snapshot_age_ms,
        request,
        text_fields,
        facet_fields,
        max_facet_buckets_per_field,
        &request_hedge_budget,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_query_sharded_with_budget(
    api: &Api,
    record: &IndexRecord,
    snapshots: &[Snapshot],
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    text_fields: Option<BTreeMap<String, f64>>,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<(NativeQueryResponse, QueryMeterStats)> {
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let shards = record.effective_shards();
    let shard_len = shards.len();
    let owner_map = ShardOwnershipMap::new(record);
    let (hits, shard_maps, stats) = match request.mode {
        NativeQueryMode::Vector => {
            let vector = request
                .vector
                .as_deref()
                .expect("validated vector query input");
            let eligibility = ShardFilterEligibility::from_snapshots(
                engine,
                shards,
                snapshots,
                request.filter.as_ref(),
            );
            if let Some(elig) = eligibility.as_ref() {
                s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
                s3v_query::snapshot::explain::record_pruned_empty_shards(elig.skipped_count());
            } else {
                s3v_query::snapshot::explain::record_eligible_shards(shard_len);
            }
            if eligibility
                .as_ref()
                .is_some_and(ShardFilterEligibility::is_empty)
            {
                let (hits, stats) = build_native_vector_outcome(
                    Vec::new(),
                    &[],
                    0,
                    vector.len(),
                    &request,
                    need_docs,
                )?;
                return Ok((
                    NativeQueryResponse {
                        mode: request.mode,
                        metric: record.schema.metric,
                        consistency,
                        snapshot_age_ms,
                        hits,
                        facets: BTreeMap::new(),
                        explain: None,
                    },
                    stats,
                ));
            }
            let deadline = vector_read_deadline();
            let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                record.schema.metric,
                record.schema.dimension,
                vector,
            ));
            let plan_started = std::time::Instant::now();
            let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                api,
                record,
                vector,
                request.filter.is_some(),
                eligibility.as_ref(),
            )
            .await?;
            let initial_indices = shard_target_indices(shard_len, routed_indices.as_deref());
            let plan_elapsed = plan_started.elapsed();
            s3v_query::snapshot::explain::record_routing_plan_us(
                s3v_query::snapshot::explain::saturating_u64_us(plan_elapsed.as_micros()),
            );
            if routed_tree.is_some() {
                s3v_query::snapshot::explain::record_global_tree_used();
            }
            engine.metrics().observe_sharded_plan(plan_elapsed);
            let targets: Vec<(IndexId, Snapshot)> = initial_indices
                .into_iter()
                .map(|idx| (shards[idx].clone(), snapshots[idx].clone()))
                .collect();
            let (merged_payloads, mut deferred_contexts, scanned_vectors) =
                with_explain_shard_ordinals(
                    shards,
                    s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        s3v_query::snapshot::with_prepared_vector_query(
                            Arc::clone(&prepared),
                            async {
                                let prepared_vector = prepared.vector();
                                let initial_probed = targets.len();
                                let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                                    .then(|| new_query_shared_cutoff(engine, request.top_k))
                                    .flatten();
                                let mut deferred_contexts = Vec::new();
                                let initial = probe_vector_snapshots_with_owner(
                                    engine,
                                    targets,
                                    prepared_vector,
                                    request.top_k,
                                    request.filter.as_ref(),
                                    consistency,
                                    deadline,
                                    owner_map.as_ref(),
                                    &mut deferred_contexts,
                                    request_hedge_budget,
                                    shared_cutoff.clone(),
                                )
                                .boxed()
                                .await?;
                                let mut scanned_vectors = initial.scanned;
                                let initial_raw_hits = initial.effective_raw_hits;
                                let mut merged_payloads =
                                    merge_sharded_hit_payloads(initial.payloads, request.top_k);
                                prune_unreferenced_deferred_contexts(
                                    &mut deferred_contexts,
                                    &merged_payloads,
                                );

                                if request.filter.is_some()
                                    && let Some(routed) = routed_indices.as_deref()
                                {
                                    let mut ignored_age = 0u64;
                                    let mut planner = FilteredExpansionPlanner::new(
                                        api,
                                        record,
                                        routed_tree.as_deref(),
                                        prepared_vector,
                                        routed,
                                        request.filter.as_ref(),
                                        eligibility.as_ref(),
                                        consistency,
                                        &mut ignored_age,
                                        initial_probed,
                                        initial_raw_hits,
                                    )
                                    .await?;
                                    while let Some(batch_indices) =
                                        planner.next_batch(&merged_payloads, request.top_k)
                                    {
                                        s3v_query::snapshot::explain::record_expansion_round();
                                        let batch_probed = batch_indices.len();
                                        let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                            .iter()
                                            .map(|&idx| {
                                                (shards[idx].clone(), snapshots[idx].clone())
                                            })
                                            .collect();
                                        let extra = probe_vector_snapshots_with_owner(
                                            engine,
                                            extra_targets,
                                            prepared_vector,
                                            request.top_k,
                                            request.filter.as_ref(),
                                            consistency,
                                            deadline,
                                            owner_map.as_ref(),
                                            &mut deferred_contexts,
                                            request_hedge_budget,
                                            shared_cutoff.clone(),
                                        )
                                        .boxed()
                                        .await?;
                                        let batch_raw_hits = extra.effective_raw_hits;
                                        scanned_vectors =
                                            scanned_vectors.saturating_add(extra.scanned);
                                        merged_payloads.extend(extra.payloads);
                                        merged_payloads = merge_sharded_hit_payloads(
                                            merged_payloads,
                                            request.top_k,
                                        );
                                        prune_unreferenced_deferred_contexts(
                                            &mut deferred_contexts,
                                            &merged_payloads,
                                        );
                                        planner.record_round(
                                            batch_probed,
                                            batch_raw_hits,
                                            extra.probed_shards,
                                        );
                                    }
                                }
                                Ok::<_, Error>((
                                    merged_payloads,
                                    deferred_contexts,
                                    scanned_vectors,
                                ))
                            }
                            .boxed(),
                        ),
                    ),
                )
                .await?;

            let (merged_hits, winning_records) = materialize_merged_winners(
                engine,
                merged_payloads,
                &mut deferred_contexts,
                need_docs,
                deadline,
            )
            .await?;
            let shard_maps = if winning_records.is_empty() {
                Vec::new()
            } else {
                vec![Arc::new(winning_records)]
            };

            let (hits, stats) = build_native_vector_outcome(
                merged_hits,
                &shard_maps,
                scanned_vectors,
                vector.len(),
                &request,
                need_docs,
            )?;
            (hits, shard_maps, stats)
        }
        NativeQueryMode::Lexical => {
            #[cfg(not(feature = "lexical-search"))]
            {
                let _ = (
                    shard_len,
                    shards,
                    snapshots,
                    &text_fields,
                    &facet_fields,
                    need_docs,
                );
                return Err(Error::Unsupported(
                    "lexical search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                let text_query = request
                    .text_query
                    .as_deref()
                    .expect("validated lexical query input");
                let text_fields_ref = text_fields.as_ref();
                let owner_ref = owner_map.as_ref();
                let mut stream = futures::stream::iter(
                    shards
                        .iter()
                        .cloned()
                        .zip(snapshots.iter().cloned())
                        .map(|(shard_id, cut)| {
                            let filter = request.filter.as_ref();
                            let owner = owner_ref.and_then(|m| m.ownership_for_shard(&shard_id));
                            async move {
                                let (mut result, mut shard_docs) =
                                    s3v_query::snapshot::with_shard_key_ownership(
                                        owner,
                                        engine.lexical_snapshot_observed(
                                            &shard_id,
                                            cut,
                                            text_query,
                                            request.top_k,
                                            filter,
                                            text_fields_ref,
                                            need_docs,
                                        ),
                                    )
                                    .await?;
                                if let Some(map) = owner_ref {
                                    result.hits.retain(|hit| map.owns_key(&shard_id, &hit.key));
                                    if need_docs && !shard_docs.is_empty() {
                                        shard_docs.retain(|key, _| map.owns_key(&shard_id, key));
                                    }
                                }
                                Ok::<_, Error>((result.lexical_stats, result.hits, shard_docs))
                            }
                            .boxed()
                        }),
                )
                .buffer_unordered(shard_cpu_fanout(engine));

                let mut per_shard = Vec::with_capacity(shard_len);
                let mut shard_maps = Vec::with_capacity(shard_len);
                while let Some((stats, shard_hits, shard_docs)) = stream.try_next().await? {
                    per_shard.push((stats, shard_hits));
                    if !shard_docs.is_empty() {
                        shard_maps.push(Arc::new(shard_docs));
                    }
                }

                let merged_lexical =
                    crate::text::merge_sharded_lexical_hits(per_shard, request.top_k);
                let lexical_docs_scored = merged_lexical.len() as u64;
                let mut doc_bytes = 0u64;
                let hits = merged_lexical
                    .into_iter()
                    .enumerate()
                    .map(|(idx, hit)| {
                        let doc = if need_docs {
                            let found = lookup_shard_doc(&shard_maps, &hit.key);
                            if let Some(entry) = found {
                                doc_bytes = doc_bytes.saturating_add(
                                    crate::quota::document_bytes(&entry.document).unwrap_or(0),
                                );
                            }
                            found
                        } else {
                            None
                        };
                        NativeQueryHit {
                            key: hit.key,
                            score: hit.score,
                            distance: None,
                            lexical_rank: Some(idx + 1),
                            vector_rank: None,
                            vector_score: None,
                            lexical_score: Some(hit.score),
                            vector: doc
                                .filter(|_| request.include_vector)
                                .map(|d| d.document.vector.clone()),
                            metadata: doc
                                .filter(|_| request.include_metadata)
                                .map(|d| d.document.metadata.clone()),
                            text: doc
                                .filter(|_| request.include_text)
                                .and_then(|d| d.document.text.clone()),
                        }
                    })
                    .collect();
                (
                    hits,
                    shard_maps,
                    QueryMeterStats {
                        scanned_vectors: 0,
                        lexical_docs_scored,
                        queried_bytes: (text_query.len() as u64).saturating_add(doc_bytes),
                        ..QueryMeterStats::default()
                    },
                )
            }
        }
        NativeQueryMode::Hybrid => {
            #[cfg(not(feature = "lexical-search"))]
            {
                let _ = (
                    shard_len,
                    shards,
                    snapshots,
                    &text_fields,
                    &facet_fields,
                    need_docs,
                );
                return Err(Error::Unsupported(
                    "hybrid search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                let vector = request
                    .vector
                    .as_deref()
                    .expect("validated hybrid vector input");
                let text_query = request
                    .text_query
                    .as_deref()
                    .expect("validated hybrid text input");
                let text_fields_ref = text_fields.as_ref();
                let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                    record.schema.metric,
                    record.schema.dimension,
                    vector,
                ));
                let vector_eligibility = ShardFilterEligibility::from_snapshots(
                    engine,
                    shards,
                    snapshots,
                    request.filter.as_ref(),
                );
                let explain_active = s3v_query::snapshot::explain::is_active();
                if explain_active {
                    if let Some(elig) = vector_eligibility.as_ref() {
                        s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
                        s3v_query::snapshot::explain::record_pruned_empty_shards(
                            elig.skipped_count(),
                        );
                    } else {
                        s3v_query::snapshot::explain::record_eligible_shards(shard_len);
                    }
                }
                let plan_started = explain_active.then(std::time::Instant::now);
                let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                    api,
                    record,
                    vector,
                    request.filter.is_some(),
                    vector_eligibility.as_ref(),
                )
                .await?;
                if let Some(started) = plan_started {
                    s3v_query::snapshot::explain::record_routing_plan_us(
                        s3v_query::snapshot::explain::saturating_u64_us(
                            started.elapsed().as_micros(),
                        ),
                    );
                    if routed_tree.is_some() {
                        s3v_query::snapshot::explain::record_global_tree_used();
                    }
                }
                let deadline = vector_read_deadline();
                let (
                    merged_lexical_with_source,
                    merged_vector_payloads,
                    mut deferred_contexts,
                    lex_docs_by_shard,
                ) = with_explain_shard_ordinals(
                    shards,
                    s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        s3v_query::snapshot::with_prepared_vector_query(
                            Arc::clone(&prepared),
                            async {
                            let prepared_vector = prepared.vector();
                            let owner_ref = owner_map.as_ref();
                            let initial_probe_started = explain_active.then(std::time::Instant::now);
                            let mut stream = futures::stream::iter((0..shard_len).map(|idx| {
                                let shard_id = shards[idx].clone();
                                let cut_lex = snapshots[idx].clone();
                                let cut_vec = cut_lex.clone();
                                let shard_id_vec = shard_id.clone();
                                let filter = request.filter.as_ref();
                                let run_vec =
                                    vector_eligibility.as_ref().is_none_or(|e| e.allows(idx))
                                        && routed_indices.as_deref().is_none_or(|indices| {
                                            indices.binary_search(&idx).is_ok()
                                        });
                                async move {
                                    let lex_owner =
                                        owner_ref.and_then(|m| m.ownership_for_shard(&shard_id));
                                    let vec_owner = owner_ref
                                        .and_then(|m| m.ownership_for_shard(&shard_id_vec));
                                    let lex_fut = async {
                                        let (mut lex_res, mut lex_docs) =
                                            s3v_query::snapshot::with_shard_key_ownership(
                                                lex_owner,
                                                engine.lexical_snapshot_observed(
                                                    &shard_id,
                                                    cut_lex,
                                                    text_query,
                                                    request.top_k,
                                                    filter,
                                                    text_fields_ref,
                                                    need_docs,
                                                ),
                                            )
                                            .await?;
                                        if let Some(map) = owner_ref {
                                            lex_res
                                                .hits
                                                .retain(|hit| map.owns_key(&shard_id, &hit.key));
                                            if need_docs && !lex_docs.is_empty() {
                                                lex_docs
                                                    .retain(|key, _| map.owns_key(&shard_id, key));
                                            }
                                        }
                                        Ok::<_, Error>((lex_res, lex_docs))
                                    };
                                    let vec_fut = async move {
                                        if !run_vec {
                                            return Ok(None);
                                        }
                                        let outcome = if explain_active {
                                            let round =
                                                s3v_query::snapshot::explain::current_expansion_round();
                                            run_hybrid_vec_shard_explained(
                                                idx,
                                                round,
                                                engine,
                                                vec_owner,
                                                shard_id_vec,
                                                cut_vec,
                                                prepared_vector,
                                                request.top_k,
                                                filter,
                                                deadline,
                                            )
                                            .await?
                                        } else {
                                            let mut stage = VectorReadStage::default();
                                            s3v_query::snapshot::with_shard_key_ownership(
                                                vec_owner,
                                                engine.query_vector_documents_deferred_on_snapshot(
                                                    &shard_id_vec,
                                                    cut_vec,
                                                    prepared_vector,
                                                    request.top_k,
                                                    filter,
                                                    Some(deadline),
                                                    &mut stage,
                                                ),
                                            )
                                            .await?
                                        };
                                        Ok::<_, Error>(Some(outcome))
                                    };
                                    let ((lex_res, lex_docs), vec_outcome) =
                                        tokio::try_join!(lex_fut, vec_fut)?;
                                    Ok::<_, Error>((
                                        idx,
                                        lex_res.lexical_stats,
                                        lex_res.hits,
                                        lex_docs,
                                        vec_outcome,
                                    ))
                                }
                                .boxed()
                            }))
                            .buffer_unordered(
                                (engine.cpu_tasks() / 2).clamp(1, SHARD_FANOUT_CONCURRENCY),
                            );

                            let mut shard_lexical = Vec::with_capacity(shard_len);
                            let mut merged_vector_payloads = Vec::new();
                            let mut deferred_contexts = Vec::new();
                            let mut initial_vec_probed = 0usize;
                            let mut initial_vec_raw_hits = 0usize;
                            let mut ignored_scanned = 0u64;
                            let mut lex_docs_by_shard: Vec<BTreeMap<String, VersionedDocument>> =
                                vec![BTreeMap::new(); shard_len];
                            while let Some((idx, stats, lex_hits, lex_docs, vec_outcome)) =
                                stream.try_next().await?
                            {
                                shard_lexical.push((idx, stats, lex_hits));
                                lex_docs_by_shard[idx] = lex_docs;
                                if let Some(outcome) = vec_outcome {
                                    initial_vec_probed += 1;
                                    let effective_hits = outcome_hit_len(&outcome);
                                    fold_and_prune_wave(
                                        std::iter::once((
                                            shards[idx].clone(),
                                            outcome,
                                            None,
                                            effective_hits,
                                        )),
                                        owner_map.as_ref(),
                                        &mut merged_vector_payloads,
                                        &mut deferred_contexts,
                                        &mut ignored_scanned,
                                        &mut initial_vec_raw_hits,
                                        None,
                                        request.top_k,
                                        0,
                                    );
                                }
                            }
                            if let Some(started) = initial_probe_started
                                && initial_vec_probed > 0
                            {
                                s3v_query::snapshot::explain::add_probed_shards(initial_vec_probed);
                                s3v_query::snapshot::explain::record_shard_probe_us(
                                    s3v_query::snapshot::explain::saturating_u64_us(
                                        started.elapsed().as_micros(),
                                    ),
                                );
                            }

                            let merged_lexical_with_source =
                                crate::text::merge_sharded_lexical_hits_with_source(
                                    shard_lexical,
                                    request.top_k,
                                );
                            if request.filter.is_some()
                                && let Some(routed) = routed_indices.as_deref()
                            {
                                let mut ignored_age = 0u64;
                                // Hybrid's initial vector pass overlaps `lex_fut` and `vec_fut`
                                // per shard without a `GlobalRerankCoordinator`, so `shared_cutoff`
                                // shares proven candidates across filtered expansion rounds only.
                                let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                                    .then(|| new_query_shared_cutoff(engine, request.top_k))
                                    .flatten();
                                let mut planner = FilteredExpansionPlanner::new(
                                    api,
                                    record,
                                    routed_tree.as_deref(),
                                    prepared_vector,
                                    routed,
                                    request.filter.as_ref(),
                                    vector_eligibility.as_ref(),
                                    consistency,
                                    &mut ignored_age,
                                    initial_vec_probed,
                                    initial_vec_raw_hits,
                                )
                                .await?;
                                while let Some(batch_indices) =
                                    planner.next_batch(&merged_vector_payloads, request.top_k)
                                {
                                    s3v_query::snapshot::explain::record_expansion_round();
                                    let batch_probed = batch_indices.len();
                                    let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                        .iter()
                                        .map(|&idx| (shards[idx].clone(), snapshots[idx].clone()))
                                        .collect();
                                    let extra = probe_vector_snapshots_with_owner(
                                        engine,
                                        extra_targets,
                                        prepared_vector,
                                        request.top_k,
                                        request.filter.as_ref(),
                                        consistency,
                                        deadline,
                                        owner_map.as_ref(),
                                        &mut deferred_contexts,
                                        request_hedge_budget,
                                        shared_cutoff.clone(),
                                    )
                                    .boxed()
                                    .await?;
                                    let batch_raw_hits = extra.effective_raw_hits;
                                    merged_vector_payloads.extend(extra.payloads);
                                    merged_vector_payloads = merge_sharded_hit_payloads(
                                        merged_vector_payloads,
                                        request.top_k,
                                    );
                                    prune_unreferenced_deferred_contexts(
                                        &mut deferred_contexts,
                                        &merged_vector_payloads,
                                    );
                                    planner.record_round(
                                        batch_probed,
                                        batch_raw_hits,
                                        extra.probed_shards,
                                    );
                                }
                            }
                            Ok::<_, Error>((
                                merged_lexical_with_source,
                                merged_vector_payloads,
                                deferred_contexts,
                                lex_docs_by_shard,
                            ))
                        }
                        .boxed(),
                    ),
                ),
                )
                .await?;
                let merged_lexical: Vec<crate::text::TextHit> = merged_lexical_with_source
                    .iter()
                    .map(|(_, hit)| hit.clone())
                    .collect();
                let merged_vector: Vec<SearchHit> = merged_vector_payloads
                    .iter()
                    .map(|p| p.search_hit().clone())
                    .collect();
                let fused_hits = crate::text::fuse_with_strategy(
                    &merged_lexical,
                    &merged_vector,
                    request.top_k,
                    request.fusion,
                )?;
                let shard_maps = if need_docs {
                    let mut final_docs: BTreeMap<String, VersionedDocument> = BTreeMap::new();
                    let mut vector_slots: Vec<Option<ShardHitPayload>> =
                        merged_vector_payloads.into_iter().map(Some).collect();
                    let mut surviving_vector_payloads = Vec::with_capacity(fused_hits.len());
                    for fused in &fused_hits {
                        if let Some(v_rank) = fused.vector_rank {
                            if let Some(payload) =
                                vector_slots.get_mut(v_rank - 1).and_then(Option::take)
                            {
                                let reused = if let Some(l_rank) = fused.lexical_rank
                                    && let Some((lex_shard_idx, lex_hit)) =
                                        merged_lexical_with_source.get(l_rank - 1)
                                    && let Some((vec_shard_id, vec_sequence)) =
                                        payload_source(&payload, &deferred_contexts)
                                    && &shards[*lex_shard_idx] == vec_shard_id
                                    && lex_hit.sequence == vec_sequence
                                    && let Some(lex_doc) =
                                        lex_docs_by_shard[*lex_shard_idx].get(&fused.key)
                                    && lex_doc.sequence == vec_sequence
                                {
                                    final_docs.insert(fused.key.clone(), lex_doc.clone());
                                    true
                                } else {
                                    false
                                };
                                if !reused {
                                    surviving_vector_payloads.push(payload);
                                }
                            }
                        } else if let Some(l_rank) = fused.lexical_rank
                            && let Some((lex_shard_idx, _)) =
                                merged_lexical_with_source.get(l_rank - 1)
                            && let Some(doc) = lex_docs_by_shard[*lex_shard_idx].get(&fused.key)
                        {
                            final_docs.insert(fused.key.clone(), doc.clone());
                        }
                    }
                    drop(vector_slots);
                    prune_unreferenced_deferred_contexts(
                        &mut deferred_contexts,
                        &surviving_vector_payloads,
                    );
                    let (_, vec_winning_records) = materialize_merged_winners(
                        engine,
                        surviving_vector_payloads,
                        &mut deferred_contexts,
                        true,
                        deadline,
                    )
                    .await?;
                    final_docs.extend(vec_winning_records);
                    if final_docs.is_empty() {
                        Vec::new()
                    } else {
                        vec![Arc::new(final_docs)]
                    }
                } else {
                    drop(merged_vector_payloads);
                    deferred_contexts.clear();
                    Vec::new()
                };
                let mut doc_bytes = 0u64;
                let scanned_vectors = fused_hits
                    .iter()
                    .filter(|h| h.vector_rank.is_some())
                    .count() as u64;
                let lexical_docs_scored = fused_hits
                    .iter()
                    .filter(|h| h.lexical_rank.is_some())
                    .count() as u64;
                let hits = fused_hits
                    .into_iter()
                    .map(|hit| {
                        let doc = if need_docs || !shard_maps.is_empty() {
                            let found = lookup_shard_doc(&shard_maps, &hit.key);
                            if let Some(entry) = found {
                                doc_bytes = doc_bytes.saturating_add(
                                    crate::quota::document_bytes(&entry.document).unwrap_or(0),
                                );
                            }
                            if need_docs { found } else { None }
                        } else {
                            None
                        };
                        NativeQueryHit {
                            key: hit.key,
                            score: hit.score,
                            distance: hit.vector_distance,
                            lexical_rank: hit.lexical_rank,
                            vector_rank: hit.vector_rank,
                            vector_score: hit.vector_score,
                            lexical_score: hit.lexical_score,
                            vector: doc
                                .filter(|_| request.include_vector)
                                .map(|d| d.document.vector.clone()),
                            metadata: doc
                                .filter(|_| request.include_metadata)
                                .map(|d| d.document.metadata.clone()),
                            text: doc
                                .filter(|_| request.include_text)
                                .and_then(|d| d.document.text.clone()),
                        }
                    })
                    .collect();
                (
                    hits,
                    shard_maps,
                    QueryMeterStats {
                        scanned_vectors,
                        lexical_docs_scored,
                        queried_bytes: (vector.len() as u64)
                            .saturating_mul(4)
                            .saturating_add(text_query.len() as u64)
                            .saturating_add(doc_bytes),
                        ..QueryMeterStats::default()
                    },
                )
            }
        }
    };

    let facets_started = s3v_query::snapshot::explain::start_timer();
    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;
    if let Some(started) = facets_started {
        s3v_query::snapshot::explain::record_facet_compute_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
            explain: None,
        },
        stats,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_target_indices_filters_dedups_and_bounds() {
        assert_eq!(shard_target_indices(4, None), vec![0, 1, 2, 3]);
        assert!(shard_target_indices(0, None).is_empty());
        assert!(shard_target_indices(4, Some(&[])).is_empty());
        assert_eq!(
            shard_target_indices(4, Some(&[3, 1, 3, 9, 0])),
            vec![0, 1, 3]
        );
        assert!(shard_target_indices(4, Some(&[8, 9])).is_empty());
        assert_eq!(
            shard_target_indices(6, Some(&[5, 2, 4, 2, 0, 5, 6, 100])),
            vec![0, 2, 4, 5]
        );
    }

    #[test]
    fn remaining_shard_indices_handles_inline_and_heap_bitsets() {
        assert_eq!(remaining_shard_indices(4, &[]), vec![0, 1, 2, 3]);
        assert_eq!(remaining_shard_indices(4, &[3, 1, 3, 9]), vec![0, 2]);
        assert!(remaining_shard_indices(4, &[0, 1, 2, 3]).is_empty());

        let rem_512 = remaining_shard_indices(512, &[0, 63, 64, 511, 999]);
        assert_eq!(rem_512.len(), 508);
        assert!(!rem_512.contains(&0));
        assert!(!rem_512.contains(&63));
        assert!(!rem_512.contains(&64));
        assert!(!rem_512.contains(&511));
        assert!(rem_512.contains(&510));

        let rem_600 = remaining_shard_indices(600, &[0, 511, 512, 599, 700]);
        assert_eq!(rem_600.len(), 596);
        assert!(!rem_600.contains(&512));
        assert!(!rem_600.contains(&599));
        assert!(rem_600.contains(&513));

        let rem_1024 = remaining_shard_indices(1024, &[0, 511, 512, 1023, 2048]);
        assert_eq!(rem_1024.len(), 1020);
        assert!(!rem_1024.contains(&0));
        assert!(!rem_1024.contains(&511));
        assert!(!rem_1024.contains(&512));
        assert!(!rem_1024.contains(&1023));
        assert!(rem_1024.contains(&513));
        assert!(rem_1024.contains(&1022));
    }

    #[test]
    fn merge_shard_list_page_stays_bounded_dedups_and_tracks_has_more() {
        let doc = |key: &str, seq: u64| VersionedDocument {
            document: crate::model::Document {
                key: key.into(),
                vector: vec![1.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
            sequence: seq,
        };
        let mut merged = Vec::with_capacity(4);
        crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
            &mut merged,
            vec![doc("k-05", 1), doc("k-02", 2), doc("k-08", 3)],
            4,
        );
        assert_eq!(merged.len(), 3);
        // Interleaved and duplicate keys across subsequent pages must stay bounded at max_results + 1 = 4.
        crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
            &mut merged,
            vec![doc("k-02", 9), doc("k-01", 4), doc("k-04", 5)],
            4,
        );
        assert_eq!(merged.len(), 4);
        let keys: Vec<&str> = merged.iter().map(|d| d.document.key.as_str()).collect();
        assert_eq!(keys, vec!["k-01", "k-02", "k-04", "k-05"]);

        crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
            &mut merged,
            vec![doc("k-03", 6), doc("k-00", 7)],
            4,
        );
        assert_eq!(merged.len(), 4);
        let has_more = merged.len() > 3;
        merged.truncate(3);
        assert!(has_more);
        let final_keys: Vec<&str> = merged.iter().map(|d| d.document.key.as_str()).collect();
        assert_eq!(final_keys, vec!["k-00", "k-01", "k-02"]);
    }

    #[test]
    fn merge_vector_hits_orders_deterministically_dedups_and_truncates() {
        let hits = vec![
            SearchHit {
                key: "k-b".into(),
                distance: 0.25,
                sequence: 1,
            },
            SearchHit {
                key: "k-a".into(),
                distance: 0.25,
                sequence: 2,
            },
            SearchHit {
                key: "k-c".into(),
                distance: 0.1,
                sequence: 3,
            },
            SearchHit {
                key: "k-a".into(),
                distance: 0.25,
                sequence: 2,
            },
        ];
        let merged = merge_vector_hits(hits, 2);
        assert_eq!(
            merged,
            vec![
                SearchHit {
                    key: "k-c".into(),
                    distance: 0.1,
                    sequence: 3,
                },
                SearchHit {
                    key: "k-a".into(),
                    distance: 0.25,
                    sequence: 2,
                },
            ]
        );

        let mut large = Vec::new();
        for i in (0..45).rev() {
            large.push(SearchHit {
                key: format!("k-{i:02}"),
                distance: (i as f64) * 0.1,
                sequence: i as u64,
            });
            large.push(SearchHit {
                key: format!("k-{i:02}"),
                distance: (i as f64) * 0.1 + 1.0,
                sequence: (i as u64) + 100,
            });
        }
        let merged_large = merge_vector_hits(large, 40);
        assert_eq!(merged_large.len(), 40);
        assert_eq!(merged_large[0].key, "k-00");
        assert_eq!(merged_large[39].key, "k-39");

        // Equal-distance duplicate keys preserve first-hit provenance, and -0.0 < +0.0.
        let tie_hits = vec![
            SearchHit {
                key: "k-dup".into(),
                distance: 0.25,
                sequence: 10,
            },
            SearchHit {
                key: "k-dup".into(),
                distance: 0.25,
                sequence: 20,
            },
            SearchHit {
                key: "k-pos".into(),
                distance: 0.0,
                sequence: 30,
            },
            SearchHit {
                key: "k-neg".into(),
                distance: -0.0,
                sequence: 40,
            },
        ];
        assert_eq!(
            merge_vector_hits(tie_hits, 3),
            vec![
                SearchHit {
                    key: "k-neg".into(),
                    distance: -0.0,
                    sequence: 40,
                },
                SearchHit {
                    key: "k-pos".into(),
                    distance: 0.0,
                    sequence: 30,
                },
                SearchHit {
                    key: "k-dup".into(),
                    distance: 0.25,
                    sequence: 10,
                },
            ]
        );
        assert!(merge_vector_hits(Vec::new(), 5).is_empty());
    }

    #[tokio::test]
    async fn select_sharded_query_snapshots_for_handles_16_shards_with_single_operation_permit() {
        use crate::{
            engine::EngineLimits,
            metadata::memory::MemoryMetadata,
            model::{FORMAT_VERSION, IndexSchema, Metric},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 1,
                background_operations: 1,
                ..EngineLimits::default()
            },
        )
        .unwrap();
        let principal = Principal::local("tenant-single-permit".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let mut shard_ids = Vec::with_capacity(16);
        for i in 0..16 {
            let shard_id = IndexId {
                tenant: principal.tenant().to_owned(),
                index: format!("shard-{i:02}"),
            };
            engine
                .create_index(&principal, &shard_id, &schema)
                .await
                .unwrap();
            shard_ids.push(shard_id);
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "idx".into(),
            id: shard_ids[0].clone(),
            shard_ids,
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        let (selected, _) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .expect("16-shard snapshot selection must succeed with max_operations = 1");
        assert_eq!(selected.len(), 16);
    }

    #[tokio::test]
    async fn progressive_filtered_shard_expansion_stops_early_and_exhausts_safely() {
        use super::{NativeQueryMode, NativeQueryRequest};
        use crate::{
            api::{ApiConfig, native::NamespaceRef},
            catalog::MemoryCatalog,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
            storage::ObjectStoreBlob,
            text::FusionStrategy,
        };
        use object_store::memory::InMemory;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(4 * 1024 * 1024));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "progressive-sharded-test".into(),
                },
            )
            .unwrap(),
        );
        let principal = Principal::local("tenant-progressive".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shard_count = 20usize;
        let mut shard_ids = Vec::with_capacity(shard_count);
        for i in 0..shard_count {
            let shard_id = IndexId {
                tenant: principal.tenant().to_owned(),
                index: format!("ps-{i:02}"),
            };
            engine
                .create_index(&principal, &shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, &shard_id, "w-prog")
                .await
                .unwrap();
            let rarity = match i {
                3 => "wave1",
                19 => "last",
                _ => "common",
            };
            let vec_x = if i == 3 { 0.9 } else { 1.0 };
            engine
                .apply(
                    &principal,
                    &shard_id,
                    &writer,
                    &format!("req-{i}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{i}"),
                            vector: vec![vec_x, 0.1, 0.0, 0.0],
                            metadata: BTreeMap::from([(
                                "rare".to_string(),
                                serde_json::json!(rarity),
                            )]),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            shard_ids.push(shard_id);
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "idx-prog".into(),
            id: shard_ids[0].clone(),
            shard_ids,
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };

        // Case 1: Routed shards [0, 1] miss filter="wave1"; wave 1 expands 8 shards (2..10),
        // finds shard 3, and stops early at 10 total probed shards instead of fanning out to all 20!
        let initial_routed = vec![0usize, 1usize];
        let (initial_snaps, initial_age) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Strong,
            Some(&initial_routed),
        )
        .await
        .unwrap();
        let (resp1, _, probed1) = execute_native_vector_query_sharded(
            &api,
            &principal,
            &record,
            Some(initial_routed.clone()),
            initial_snaps,
            ReadConsistency::Strong,
            initial_age,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx-prog".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 1,
                filter: Some(Filter::Eq {
                    field: "rare".into(),
                    value: serde_json::json!("wave1"),
                }),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert_eq!(resp1.hits.len(), 1);
        assert_eq!(resp1.hits[0].key, "doc-3");
        assert_eq!(probed1.len(), 10);

        // Case 2: Match sits on last shard 19 -> expands wave 1 (8) + wave 2 (10) = 20 and finds it.
        let (initial_snaps2, initial_age2) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 1000,
            },
            Some(&initial_routed),
        )
        .await
        .unwrap();
        let (resp2, _, probed2) = execute_native_vector_query_sharded(
            &api,
            &principal,
            &record,
            Some(initial_routed),
            initial_snaps2,
            ReadConsistency::Eventual {
                max_staleness_ms: 1000,
            },
            initial_age2,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx-prog".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 1,
                filter: Some(Filter::Eq {
                    field: "rare".into(),
                    value: serde_json::json!("last"),
                }),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert_eq!(resp2.hits.len(), 1);
        assert_eq!(resp2.hits[0].key, "doc-19");
        assert_eq!(probed2.len(), shard_count);
    }

    #[test]
    fn sharded_per_shard_rerank_scales_above_two_shards() {
        struct RerankCase {
            global_rerank: usize,
            probed_shards: usize,
            top_k: usize,
            expected: Option<usize>,
        }
        let cases = [
            RerankCase {
                global_rerank: 128,
                probed_shards: 1,
                top_k: 10,
                expected: None,
            },
            RerankCase {
                global_rerank: 128,
                probed_shards: 2,
                top_k: 10,
                expected: None,
            },
            RerankCase {
                global_rerank: 128,
                probed_shards: 4,
                top_k: 10,
                expected: Some(64),
            },
            RerankCase {
                global_rerank: 128,
                probed_shards: 8,
                top_k: 10,
                expected: Some(32),
            },
            RerankCase {
                global_rerank: 128,
                probed_shards: 16,
                top_k: 10,
                expected: Some(20),
            },
            RerankCase {
                global_rerank: 128,
                probed_shards: 8,
                top_k: 50,
                expected: Some(100),
            },
        ];
        for case in &cases {
            assert_eq!(
                sharded_per_shard_rerank(case.global_rerank, case.probed_shards, case.top_k),
                case.expected
            );
        }
        assert_eq!(global_rerank_limits(None, 10), (96, 48));
        assert_eq!(global_rerank_limits(Some(64), 10), (128, 64));
        assert_eq!(global_rerank_limits(Some(128), 10), (256, 128));
        assert_eq!(global_rerank_limits(None, 50), (200, 100));
        // Both unfiltered and filtered sharded probes coordinate across wave_width chunks via
        // GlobalApproxCutoff even beyond 64 shards (filtered cutoff only advances on proven matches).
        assert!(!should_use_global_rerank(2));
        assert!(should_use_global_rerank(3));
        assert!(should_use_global_rerank(17));
        assert!(should_use_global_rerank(64));
        assert!(should_use_global_rerank(65));
        assert!(should_use_global_rerank(512));

        let meta_w = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs_w = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let wave_engine = Engine::with_limits(
            meta_w,
            blobs_w,
            crate::engine::EngineLimits {
                operations: 16,
                cpu_tasks: 2,
                background_operations: 1,
            },
        )
        .unwrap();
        assert_eq!(global_rerank_wave_width(&wave_engine, true), 2);
        assert_eq!(global_rerank_wave_width(&wave_engine, false), 16);

        let schedule_cases = [
            ("empty_remaining", 0usize, 4usize, Vec::<usize>::new()),
            ("single_tail", 5, 4, vec![5]),
            ("double_from_4_clamped_8", 150, 4, vec![8, 16, 32, 64, 30]),
            ("double_from_16", 200, 16, vec![16, 32, 64, 64, 24]),
        ];
        for (name, total_remaining, initial_probed, expected) in schedule_cases {
            let mut sched = FilteredExpansionPlanner {
                remaining: (0..total_remaining).map(|i| (i, i as f64)).collect(),
                offset: 0,
                next_probe_width: initial_probed.clamp(8, SHARD_FANOUT_CONCURRENCY),
                metadata_verify_width: 128,
                last_round_all_pruned: false,
                prev_kth_dist: None,
                curr_kth_dist: None,
                round_probed: initial_probed,
                round_raw_hits: 0,
                high_sat_expansions: 0,
            };
            let mut actual = Vec::new();
            while let Some(batch) = sched.next_batch(&[], 10) {
                let len = batch.len();
                actual.push(len);
                sched.record_round(len, 0, len);
            }
            assert_eq!(actual, expected, "schedule case '{name}' mismatch");
        }

        // FilteredExpansionPlanner widens to metadata_verify_width after an all-pruned round,
        // without advancing next_probe_width or skipping pre-pruning saturation accounting.
        let mut planner = FilteredExpansionPlanner {
            remaining: (0..256).map(|i| (i, i as f64)).collect(),
            offset: 0,
            next_probe_width: 8,
            metadata_verify_width: 128,
            last_round_all_pruned: false,
            prev_kth_dist: None,
            curr_kth_dist: None,
            round_probed: 8,
            round_raw_hits: 0,
            high_sat_expansions: 0,
        };
        let b1 = planner.next_batch(&[], 10).unwrap();
        assert_eq!(b1.len(), 8);
        assert_eq!(planner.next_probe_width, 16);
        planner.record_round(b1.len(), 0, 0);
        assert!(planner.last_round_all_pruned);

        let b2 = planner.next_batch(&[], 10).unwrap();
        assert_eq!(b2.len(), 128);
        assert_eq!(planner.next_probe_width, 16);
        planner.record_round(b2.len(), 0, 3);
        assert!(!planner.last_round_all_pruned);

        let b3 = planner.next_batch(&[], 10).unwrap();
        assert_eq!(b3.len(), 16);
        assert_eq!(planner.next_probe_width, 32);

        // Pre-pruning saturation check: round_probed=128 with top_k=10 has capacity=1280.
        // With a full 10-hit merged result and non-improving next_dist (1.0 vs kth 1.0):
        // - 1000 raw hits (78.1% >= 75%) stops expansion.
        // - 100 raw hits (7.81% < 75%) continues sparse expansion.
        let full_hits: Vec<ShardHitPayload> = (0..10)
            .map(|i| {
                ShardHitPayload::HitsOnly(SearchHit {
                    key: format!("sat-{i}"),
                    distance: 1.0,
                    sequence: i as u64 + 1,
                })
            })
            .collect();
        let make_sat_planner = |raw_hits: usize| FilteredExpansionPlanner {
            remaining: (0..16).map(|i| (i, 1.0)).collect(),
            offset: 0,
            next_probe_width: 8,
            metadata_verify_width: 128,
            last_round_all_pruned: false,
            prev_kth_dist: Some(1.0),
            curr_kth_dist: Some(1.0),
            round_probed: 128,
            round_raw_hits: raw_hits,
            high_sat_expansions: 0,
        };
        let mut high_sat = make_sat_planner(1000);
        assert!(
            high_sat.next_batch(&full_hits, 10).is_none(),
            "78.1% pre-pruning saturation with non-improving kth must stop expansion"
        );
        let mut low_sat = make_sat_planner(100);
        assert!(
            low_sat.next_batch(&full_hits, 10).is_some(),
            "7.81% saturation with zero distance gap must keep expanding"
        );
        planner.record_round(128, 1000, 1);
        assert_eq!(planner.round_probed, 128);
        assert_eq!(planner.round_raw_hits, 1000);
        assert!(!planner.last_round_all_pruned);

        // Shared cross-round cutoff propagates into a 1-target follow-up plan, while small
        // (1-2 shard) filtered probes preserve local encoding rerank defaults identically
        // to cutoff-disabled execution.
        let meta_c = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs_c = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let cutoff_engine = Engine::new(meta_c, blobs_c);
        let cutoff_disabled_engine = Engine::new(
            Arc::new(crate::metadata::memory::MemoryMetadata::default()),
            Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
        )
        .with_global_approx_cutoff_enabled(false);
        assert!(new_query_shared_cutoff(&cutoff_disabled_engine, 10).is_none());
        let shared = new_query_shared_cutoff(&cutoff_engine, 10).expect("cutoff enabled");
        for target_len in [1usize, 2] {
            let plan_small = GlobalRerankPlan::new_with_shared_cutoff(
                &cutoff_engine,
                target_len,
                10,
                true,
                Some(Arc::clone(&shared)),
            );
            assert!(plan_small.suppress_local_pruning);
            assert_eq!(
                plan_small.per_shard_rerank_override(target_len),
                sharded_per_shard_rerank(
                    cutoff_disabled_engine.compact_rerank().unwrap_or(128),
                    target_len,
                    10,
                ),
                "target_len={target_len} must keep encoding-specific default rerank budget"
            );
        }
        // Width-1 split of a 2-target probe with an empty shared cutoff: both coordinators
        // capture suppress_local_pruning=true from plan creation so shard 0 seeding `shared`
        // never causes shard 1 to prune against it.
        let plan_split = GlobalRerankPlan::new_with_shared_cutoff(
            &cutoff_engine,
            2,
            10,
            true,
            Some(Arc::clone(&shared)),
        );
        assert!(plan_split.suppress_local_pruning);
        let plan_r1 = GlobalRerankPlan::new_with_shared_cutoff(
            &cutoff_engine,
            1,
            10,
            true,
            Some(Arc::clone(&shared)),
        );
        assert!(plan_r1.shared_cutoff().is_some());
        let coord_r1 = plan_r1.coordinator(1, true);
        assert_eq!(coord_r1.expected_shards(), 1);
        assert!(
            Arc::ptr_eq(plan_r1.shared_cutoff().unwrap(), &shared),
            "1-target follow-up plan must retain caller's shared cutoff"
        );
        let budget = global_rerank_limits(cutoff_engine.compact_rerank(), 10).0;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let seed_coord = Arc::new(
                s3v_query::snapshot::GlobalRerankCoordinator::new_filtered_with_cutoff(
                    budget,
                    budget,
                    Some(Arc::clone(&shared)),
                ),
            );
            let seed_futs = (0..budget).map(|slot| {
                let c = Arc::clone(&seed_coord);
                let sid = IndexId {
                    tenant: "t-seed".into(),
                    index: format!("s{slot}"),
                };
                c.set_slot_shard_id(slot, &sid);
                async move {
                    c.submit_test_candidate(slot, 0.10, slot as u64 + 1, true)
                        .await
                }
            });
            let _ = futures::future::join_all(seed_futs).await;
            assert!(shared.is_seeded());
            let plan_after_seed = GlobalRerankPlan::new_with_shared_cutoff(
                &cutoff_engine,
                1,
                10,
                true,
                Some(Arc::clone(&shared)),
            );
            assert!(
                !plan_after_seed.suppress_local_pruning,
                "follow-up plan created after shared cutoff is seeded must enable pruning"
            );
            let coord_after_seed = plan_after_seed.coordinator(1, true);
            let got_selection = coord_after_seed
                .submit_test_candidate(0, 0.50, 9999, true)
                .await;
            assert!(
                got_selection,
                "1-target follow-up coordinator must execute pruning selection against shared cutoff"
            );
            let entries = shared.snapshot_entries_for_test();
            assert_eq!(entries.len(), budget);
            assert!(
                entries.iter().all(|&(dist, seq, _)| dist <= 0.10 && seq != 9999),
                "worse follow-up candidate (0.50, 9999) must not displace seeded 0.10 entries"
            );
        });

        struct PlanCase {
            name: &'static str,
            compact_rerank: Option<usize>,
            target_len: usize,
            top_k: usize,
            filtered: bool,
            expected_global_budget: usize,
            expected_per_shard_gather: usize,
        }
        let plan_cases = [
            PlanCase {
                name: "filtered_explicit_16_p8_topk10",
                compact_rerank: Some(16),
                target_len: 8,
                top_k: 10,
                filtered: true,
                expected_global_budget: 40,
                expected_per_shard_gather: 20,
            },
            PlanCase {
                name: "filtered_explicit_16_p32_topk10",
                compact_rerank: Some(16),
                target_len: 32,
                top_k: 10,
                filtered: true,
                expected_global_budget: 40,
                expected_per_shard_gather: 20,
            },
            PlanCase {
                name: "filtered_explicit_16_p8_topk50",
                compact_rerank: Some(16),
                target_len: 8,
                top_k: 50,
                filtered: true,
                expected_global_budget: 200,
                expected_per_shard_gather: 100,
            },
            PlanCase {
                name: "filtered_default_p8_topk10",
                compact_rerank: None,
                target_len: 8,
                top_k: 10,
                filtered: true,
                expected_global_budget: 96,
                expected_per_shard_gather: 32,
            },
            PlanCase {
                name: "filtered_default_p16_topk10",
                compact_rerank: None,
                target_len: 16,
                top_k: 10,
                filtered: true,
                expected_global_budget: 96,
                expected_per_shard_gather: 20,
            },
            PlanCase {
                name: "unfiltered_explicit_16_p8_topk10",
                compact_rerank: Some(16),
                target_len: 8,
                top_k: 10,
                filtered: false,
                expected_global_budget: 40,
                expected_per_shard_gather: 20,
            },
        ];
        for case in &plan_cases {
            let meta_p = Arc::new(crate::metadata::memory::MemoryMetadata::default());
            let blobs_p = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let plan_engine = Engine::new(meta_p, blobs_p).with_compact_rerank(case.compact_rerank);
            let plan =
                GlobalRerankPlan::new(&plan_engine, case.target_len, case.top_k, case.filtered);
            assert_eq!(
                (plan.global_rerank_budget, plan.per_shard_gather),
                (case.expected_global_budget, case.expected_per_shard_gather),
                "case '{}' mismatch",
                case.name
            );
        }
    }

    #[cfg(feature = "lexical-search")]
    #[tokio::test]
    async fn sharded_lexical_search_eliminates_cursor_dependent_bm25_drift() {
        use crate::{
            api::ApiConfig,
            catalog::MemoryCatalog,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(4 * 1024 * 1024));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "sharded-lexical-test".into(),
                },
            )
            .unwrap(),
        );
        let principal = Principal::local("tenant-sharded-lexical-drift".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };

        let make_doc = |key: &str, text: &str| Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::new(),
            text: Some(text.into()),
        };

        // Setup 1 ("fresh"): 2 shards, 2 live docs per shard, single batch per shard (low cursor).
        let fresh_shards = [
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "fresh-s0".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "fresh-s1".into(),
            },
        ];
        for shard_id in &fresh_shards {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
        }
        let fresh_w0 = engine
            .claim_writer(&principal, &fresh_shards[0], "w")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &fresh_shards[0],
                &fresh_w0,
                "seed-fresh-0",
                vec![
                    Mutation::Upsert {
                        document: make_doc("s0-keep", "common filler words"),
                    },
                    Mutation::Upsert {
                        document: make_doc("s0-target", "quantum search engine"),
                    },
                ],
            )
            .await
            .unwrap();
        let fresh_w1 = engine
            .claim_writer(&principal, &fresh_shards[1], "w")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &fresh_shards[1],
                &fresh_w1,
                "seed-fresh-1",
                vec![
                    Mutation::Upsert {
                        document: make_doc("s1-keep", "common filler words"),
                    },
                    Mutation::Upsert {
                        document: make_doc("s1-target", "quantum lexical guide"),
                    },
                ],
            )
            .await
            .unwrap();

        // Setup 2 ("churned"): identical final live docs, but shard 0 undergoes 200 overwrites of `s0-target`.
        let churned_shards = [
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "churned-s0".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "churned-s1".into(),
            },
        ];
        for shard_id in &churned_shards {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
        }
        let churned_w0 = engine
            .claim_writer(&principal, &churned_shards[0], "w")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &churned_shards[0],
                &churned_w0,
                "seed-churned-0",
                vec![
                    Mutation::Upsert {
                        document: make_doc("s0-keep", "common filler words"),
                    },
                    Mutation::Upsert {
                        document: make_doc("s0-target", "initial placeholder text"),
                    },
                ],
            )
            .await
            .unwrap();
        for i in 0..200u64 {
            let text = if i == 199 {
                "quantum search engine".to_string()
            } else {
                format!("transient overwrite revision {i}")
            };
            engine
                .apply(
                    &principal,
                    &churned_shards[0],
                    &churned_w0,
                    &format!("overwrite-{i:03}"),
                    vec![Mutation::Upsert {
                        document: make_doc("s0-target", &text),
                    }],
                )
                .await
                .unwrap();
        }
        let churned_w1 = engine
            .claim_writer(&principal, &churned_shards[1], "w")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &churned_shards[1],
                &churned_w1,
                "seed-churned-1",
                vec![
                    Mutation::Upsert {
                        document: make_doc("s1-keep", "common filler words"),
                    },
                    Mutation::Upsert {
                        document: make_doc("s1-target", "quantum lexical guide"),
                    },
                ],
            )
            .await
            .unwrap();

        let fresh_record = IndexRecord {
            bucket: "bucket".into(),
            name: "fresh-idx".into(),
            id: fresh_shards[0].clone(),
            shard_ids: fresh_shards.to_vec(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: schema.clone(),
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        let churned_record = IndexRecord {
            bucket: "bucket".into(),
            name: "churned-idx".into(),
            id: churned_shards[0].clone(),
            shard_ids: churned_shards.to_vec(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: schema.clone(),
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };

        let fresh_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &fresh_record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap()
        .0
        .into_values()
        .collect();
        let churned_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &churned_record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap()
        .0
        .into_values()
        .collect();
        assert_eq!(fresh_snaps[0].cursor, 2);
        assert_eq!(churned_snaps[0].cursor, 202);

        let request = NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: "idx".into(),
            },
            mode: NativeQueryMode::Lexical,
            vector: None,
            text_query: Some("quantum search".into()),
            top_k: 5,
            filter: None,
            fusion: crate::text::FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        };

        let (fresh_resp, _) = execute_native_query_sharded(
            &api,
            &fresh_record,
            &fresh_snaps,
            ReadConsistency::Strong,
            0,
            request.clone(),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        let (churned_resp, _) = execute_native_query_sharded(
            &api,
            &churned_record,
            &churned_snaps,
            ReadConsistency::Strong,
            0,
            request.clone(),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();

        assert_eq!(fresh_resp.hits.len(), 2);
        assert_eq!(churned_resp.hits.len(), 2);
        let fresh_keys: Vec<&str> = fresh_resp.hits.iter().map(|h| h.key.as_str()).collect();
        let churned_keys: Vec<&str> = churned_resp.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(fresh_keys, vec!["s0-target", "s1-target"]);
        assert_eq!(churned_keys, fresh_keys);
        for (actual, expected) in churned_resp.hits.iter().zip(&fresh_resp.hits) {
            assert!(
                (actual.score - expected.score).abs() < 1e-12,
                "BM25 score drifted for {}: churned={} fresh={}",
                actual.key,
                actual.score,
                expected.score
            );
        }

        // Also verify the checkpointed path and incremental WAL tail path (`live_corpus_stats`).
        engine
            .checkpoint(&principal, &churned_shards[0], &churned_w0, 0)
            .await
            .unwrap();
        let post_cp_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &churned_record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap()
        .0
        .into_values()
        .collect();
        let (post_cp_lex_res, _) = engine
            .lexical_snapshot_observed(
                &churned_shards[0],
                post_cp_snaps[0].clone(),
                "quantum search",
                5,
                None,
                None,
                false,
            )
            .await
            .unwrap();
        assert_eq!(
            post_cp_lex_res.lexical_stats,
            crate::text::ShardLexicalStats {
                doc_count: 2,
                total_tokens: 6,
            }
        );
        let (post_cp_resp, _) = execute_native_query_sharded(
            &api,
            &churned_record,
            &post_cp_snaps,
            ReadConsistency::Strong,
            0,
            request.clone(),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        let post_cp_keys: Vec<&str> = post_cp_resp.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(post_cp_keys, fresh_keys);
        for (actual, expected) in post_cp_resp.hits.iter().zip(&fresh_resp.hits) {
            assert!(
                (actual.score - expected.score).abs() < 1e-12,
                "post-checkpoint BM25 score drifted for {}: actual={} fresh={}",
                actual.key,
                actual.score,
                expected.score
            );
        }

        // Now add a post-checkpoint overwrite so shard 0 takes the incremental live_corpus_stats path.
        engine
            .apply(
                &principal,
                &churned_shards[0],
                &churned_w0,
                "overwrite-post-cp",
                vec![Mutation::Upsert {
                    document: make_doc("s0-target", "quantum search engine"),
                }],
            )
            .await
            .unwrap();
        let tail_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &churned_record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap()
        .0
        .into_values()
        .collect();
        let (tail_lex_res, _) = engine
            .lexical_snapshot_observed(
                &churned_shards[0],
                tail_snaps[0].clone(),
                "quantum search",
                5,
                None,
                None,
                false,
            )
            .await
            .unwrap();
        assert_eq!(
            tail_lex_res.lexical_stats,
            crate::text::ShardLexicalStats {
                doc_count: 2,
                total_tokens: 6,
            }
        );
        let (tail_resp, _) = execute_native_query_sharded(
            &api,
            &churned_record,
            &tail_snaps,
            ReadConsistency::Strong,
            0,
            request,
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        let tail_keys: Vec<&str> = tail_resp.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(tail_keys, fresh_keys);
    }

    #[tokio::test]
    async fn shard_filter_definitely_empty_cached_eventual_respects_staleness_and_merges_age() {
        use crate::{
            api::ApiConfig,
            catalog::MemoryCatalog,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 4_096,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            seed: 42,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_checkpoint_cache(16 * 1024 * 1024)
                .with_shared_checkpoint_loads(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(64)
                .with_exrabitq4_compact_candidates(Some(64), true),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "shard-empty-eventual-test".into(),
                },
            )
            .unwrap(),
        );
        let principal = Principal::local("tenant-shard-empty-eventual".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shards = [
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "se-s0".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "se-s1".into(),
            },
        ];
        for (shard_idx, shard_id) in shards.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
            for i in 0..s3v_index::MIN_RECORDS {
                let tag = if shard_idx == 0 && i < 8 {
                    "alpha"
                } else {
                    "beta"
                };
                let vector = if shard_idx == 0 && i < 8 {
                    vec![1.0, (i as f32) * 0.001, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, (i % 7) as f32 * 0.01, (i % 5) as f32 * 0.01]
                };
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("s{shard_idx}-doc-{i:04}"),
                        vector,
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                        text: None,
                    },
                });
            }
            for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                engine
                    .apply(
                        &principal,
                        shard_id,
                        &writer,
                        &format!("seed-{shard_idx}-{chunk_idx}"),
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "se-idx".into(),
            id: shards[0].clone(),
            shard_ids: shards.to_vec(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };

        let alpha_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("alpha"),
        };
        let consistency = ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        };
        let (initial_snaps, _initial_age) =
            select_sharded_query_snapshots_for(&engine, &principal, &record, consistency, None)
                .await
                .unwrap();
        assert_eq!(initial_snaps.len(), 2);

        // Warm centroid/directory cache on both shards via an initial search.
        let mut stage = VectorReadStage::default();
        let _ = engine
            .query_vector_documents_on_snapshot(
                &shards[0],
                initial_snaps[&0].clone(),
                &[1.0, 0.0, 0.0, 0.0],
                10,
                None,
                &mut stage,
            )
            .await
            .unwrap();
        let _ = engine
            .query_vector_documents_on_snapshot(
                &shards[1],
                initial_snaps[&1].clone(),
                &[1.0, 0.0, 0.0, 0.0],
                10,
                None,
                &mut stage,
            )
            .await
            .unwrap();
        assert!(engine.shard_filter_definitely_empty_on_snapshot(
            &shards[1],
            &initial_snaps[&1],
            &alpha_filter,
        ));

        // Let wall-clock age of cached eventual snapshot exceed 5ms: expired (5ms) refuses to
        // skip, while fresh (10_000ms) returns Some(skipped_age) and merges into snapshot_age_ms.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert_eq!(
            engine.shard_filter_definitely_empty_cached_eventual(&shards[1], 5, &alpha_filter),
            None,
            "expired cached eventual snapshot must never short-circuit shard"
        );
        let skipped_age = engine
            .shard_filter_definitely_empty_cached_eventual(&shards[1], 10_000, &alpha_filter)
            .expect("fresh cached eventual snapshot must prove shard 1 skips tag=alpha");
        assert!(
            skipped_age >= 15,
            "expected skipped age >= 15ms, got {skipped_age}"
        );

        // Evict centroid directories and verify sharded routing still prunes an impossible
        // numeric range (where `CompiledPageFilter::is_always_true()` is true) via merged hints.
        let impossible_range = Filter::Gt {
            field: "missing_rank".into(),
            value: serde_json::Number::from(100),
        };
        assert!(
            s3v_format::checkpoint::CompiledPageFilter::compile(&impossible_range).is_always_true()
        );
        assert!(engine.evict_centroid_directories_for_test(&shards[1]) > 0);
        let ev_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            10_000,
            Some(&impossible_range),
        )
        .expect("eventual eligibility must evaluate range filters");
        assert!(
            !ev_elig.allows(1),
            "evicted shard 1 must be pruned by merged hints on impossible range (eventual)"
        );
        let snaps_vec = vec![initial_snaps[&0].clone(), initial_snaps[&1].clone()];
        let snap_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &snaps_vec,
            Some(&impossible_range),
        )
        .expect("snapshot eligibility must evaluate range filters");
        assert!(
            !snap_elig.allows(1),
            "evicted shard 1 must be pruned by merged hints on impossible range (snapshot)"
        );

        let initial_only_s0 = BTreeMap::from([(0usize, initial_snaps[&0].clone())]);
        let req = NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: "se-idx".into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            top_k: 20,
            filter: Some(alpha_filter),
            fusion: crate::text::FusionStrategy::default(),
            include_metadata: false,
            include_vector: false,
            include_text: false,
        };
        let (resp, _meter, probed) = execute_native_vector_query_sharded(
            &api,
            &principal,
            &record,
            Some(vec![0]),
            initial_only_s0,
            consistency,
            0,
            req,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert_eq!(resp.hits.len(), 8);
        assert_eq!(
            probed,
            vec![0],
            "shard 1 must be skipped cleanly during progressive expansion"
        );
        assert!(
            resp.snapshot_age_ms >= skipped_age,
            "response snapshot_age_ms ({}) must incorporate skipped shard age >= {skipped_age}ms",
            resp.snapshot_age_ms
        );
    }

    #[test]
    fn filtered_global_tree_routing_disables_adaptive_distance_pruning() {
        use crate::{
            checkpoint::{
                GlobalReadTreeManifest, LoadedGlobalReadTree,
                global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
            },
            model::Metric,
        };

        let mut centers = Vec::with_capacity(8);
        let mut routing = Vec::with_capacity(8);
        // 2 L0 centers close to [1, 0, 0, 0] and 6 farther away so adaptive distance-ratio pruning
        // stops at min_probes (=2) while filtered queries probe up to the full max_probes (=6).
        for shard in 0..8usize {
            let center = match shard {
                0 => vec![1.0, 0.0, 0.0, 0.0],
                1 => vec![0.99, 0.14, 0.0, 0.0],
                _ => vec![0.2, 0.9 + shard as f64 * 0.05, 0.0, 0.0],
            };
            centers.push(center);
            routing.push(vec![shard]);
        }
        let tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "t".into(),
                logical_index: "i".into(),
                shard_count: 8,
                shard_ids: (0..8)
                    .map(|i| IndexId {
                        tenant: "t".into(),
                        index: format!("s{i}"),
                    })
                    .collect(),
                l0_count: 8,
                l0_centers: Vec::new(),
                coarse_shard_routing: routing,
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                partition_map_version: None,
                partition_map_digest: None,
                created_at_ms: 1,
            },
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };
        let query = [1.0_f32, 0.0, 0.0, 0.0];
        let unfiltered = route_shards_for_tree(&tree, Metric::Euclidean, &query, 6, false);
        assert_eq!(unfiltered, vec![0, 1]);
        let filtered = route_shards_for_tree(&tree, Metric::Euclidean, &query, 6, true);
        assert_eq!(filtered.len(), 6);
        assert_eq!(&filtered[..2], &[0, 1]);
    }

    #[tokio::test]
    async fn sharded_eligibility_prunes_empty_singleton_and_preserves_unindexed_wal() {
        use crate::{
            api::ApiConfig,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric},
        };
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            l0_clusters: 2,
            ..s3v_index::HierarchicalTrainingOptions::default()
        };
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_checkpoint_cache(16 * 1024 * 1024)
                .with_shared_checkpoint_loads(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(64)
                .with_exrabitq4_compact_candidates(Some(64), true),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "elig-test".into(),
                },
            )
            .unwrap()
            .with_global_tree_shard_probes(1),
        );
        let principal = Principal::local("tenant-elig".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shards = [
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "el-s0".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "el-s1".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "el-s2".into(),
            },
        ];
        for (shard_idx, shard_id) in shards.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
            for i in 0..s3v_index::MIN_RECORDS {
                let tag = if shard_idx == 0 && i < 4 {
                    "only-s0"
                } else {
                    "other"
                };
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("s{shard_idx}-doc-{i:04}"),
                        vector: vec![1.0, (i % 7) as f32 * 0.01, 0.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                        text: None,
                    },
                });
            }
            for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                engine
                    .apply(
                        &principal,
                        shard_id,
                        &writer,
                        &format!("seed-{shard_idx}-{chunk_idx}"),
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "el-idx".into(),
            id: shards[0].clone(),
            shard_ids: shards.to_vec(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };

        // Warm centroid directories for all 3 shards.
        let (snaps_map, _) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 10_000,
            },
            None,
        )
        .await
        .unwrap();
        let mut stage = VectorReadStage::default();
        for idx in 0..shards.len() {
            let _ = engine
                .query_vector_documents_on_snapshot(
                    &shards[idx],
                    snaps_map[&idx].clone(),
                    &[1.0, 0.0, 0.0, 0.0],
                    4,
                    None,
                    &mut stage,
                )
                .await
                .unwrap();
        }

        // 1. Proven-empty filter across all cached shards returns Some([]) and zero hits without probing.
        let zero_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("missing-everywhere"),
        };
        let empty_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            10_000,
            Some(&zero_filter),
        )
        .expect("compiled filter must produce eligibility");
        assert!(empty_elig.is_empty());
        let (routed_empty, _) = resolve_global_tree_routes_with_eligibility(
            &api,
            &record,
            &[1.0, 0.0, 0.0, 0.0],
            true,
            Some(&empty_elig),
        )
        .await
        .unwrap();
        assert_eq!(routed_empty, Some(Vec::new()));

        // 2. Singleton filter (`only-s0`) selects only shard 0 before routing even with max_probes=1.
        let s0_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("only-s0"),
        };
        let s0_elig =
            ShardFilterEligibility::from_eventual_cache(&engine, &shards, 10_000, Some(&s0_filter))
                .unwrap();
        assert_eq!(s0_elig.eligible_indices(), vec![0]);
        let (routed_s0, _) = resolve_global_tree_routes_with_eligibility(
            &api,
            &record,
            &[1.0, 0.0, 0.0, 0.0],
            true,
            Some(&s0_elig),
        )
        .await
        .unwrap();
        assert_eq!(routed_s0, Some(vec![0]));

        // 3. Unindexed WAL upsert on shard 2 prevents false-negative pruning on stronger snapshot cut.
        let writer2 = engine
            .claim_writer(&principal, &shards[2], "w")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shards[2],
                &writer2,
                "unindexed-hit",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-unindexed-match".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: BTreeMap::from([(
                            "tag".into(),
                            serde_json::json!("missing-everywhere"),
                        )]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        let strong_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &strong_snaps,
            Some(&zero_filter),
        )
        .unwrap();
        assert!(
            !strong_elig.is_empty() && strong_elig.allows(2),
            "shard with unindexed WAL must remain eligible for zero false negatives"
        );
        let req = NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: "el-idx".into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            top_k: 4,
            filter: Some(zero_filter),
            fusion: crate::text::FusionStrategy::default(),
            include_metadata: false,
            include_vector: false,
            include_text: false,
        };
        let (resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &strong_snaps,
            ReadConsistency::Strong,
            0,
            req,
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].key, "s2-unindexed-match");
    }

    #[test]
    fn should_expand_filtered_wave_covers_selectivity_and_signed_distance_cases() {
        use crate::model::Metric;

        struct ExpandCase {
            name: &'static str,
            merged_len: usize,
            top_k: usize,
            has_remaining: bool,
            round_probed: usize,
            round_raw_hits: usize,
            high_sat_expansions: usize,
            prev_kth_dist: Option<f64>,
            curr_kth_dist: Option<f64>,
            next_shard_dist: Option<f64>,
            expected: bool,
        }

        let cases = [
            ExpandCase {
                name: "broad_10pct_high_saturation_stops",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 80,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.35),
                next_shard_dist: Some(0.80),
                expected: false,
            },
            ExpandCase {
                name: "broad_10pct_tight_centroid_overlap_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 72,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.50),
                next_shard_dist: Some(0.40),
                expected: true,
            },
            ExpandCase {
                name: "broad_high_saturation_stops_after_one_extra_wave",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 80,
                high_sat_expansions: 1,
                prev_kth_dist: Some(0.60),
                curr_kth_dist: Some(0.50),
                next_shard_dist: Some(0.40),
                expected: false,
            },
            ExpandCase {
                name: "broad_100pct_near_centroid_stops",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 80,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.50),
                next_shard_dist: Some(0.48),
                expected: false,
            },
            ExpandCase {
                name: "sparse_scattered_1pct_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 32,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.65),
                next_shard_dist: Some(0.80),
                expected: true,
            },
            ExpandCase {
                name: "clustered_1pct_all_cluster_shards_covered_stops",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 32,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.30),
                next_shard_dist: Some(0.90),
                expected: false,
            },
            ExpandCase {
                name: "clustered_1pct_close_unprobed_centroid_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 20,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.55),
                next_shard_dist: Some(0.75),
                expected: true,
            },
            ExpandCase {
                name: "clustered_1pct_expansion_improved_kth_continues",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 10,
                high_sat_expansions: 0,
                prev_kth_dist: Some(0.95),
                curr_kth_dist: Some(0.40),
                next_shard_dist: Some(0.92),
                expected: true,
            },
            ExpandCase {
                name: "flat_distance_1pct_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 32,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.85),
                next_shard_dist: Some(0.88),
                expected: true,
            },
            ExpandCase {
                name: "proven_empty_0pct_stops_even_underfilled",
                merged_len: 0,
                top_k: 10,
                has_remaining: false,
                round_probed: 8,
                round_raw_hits: 0,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: None,
                next_shard_dist: None,
                expected: false,
            },
            ExpandCase {
                name: "underfilled_with_remaining_always_expands",
                merged_len: 4,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 4,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.20),
                next_shard_dist: Some(5.00),
                expected: true,
            },
            ExpandCase {
                name: "signed_dot_product_close_negative_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 24,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(-0.80),
                next_shard_dist: Some(-0.70),
                expected: true,
            },
            ExpandCase {
                name: "signed_dot_product_separated_small_negative_stops",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 24,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(-0.80),
                next_shard_dist: Some(-0.10),
                expected: false,
            },
            ExpandCase {
                name: "signed_dot_product_separated_large_negative_stops",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 24,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(-100.0),
                next_shard_dist: Some(-20.0),
                expected: false,
            },
            ExpandCase {
                name: "signed_dot_product_close_large_negative_expands",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 24,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(-100.0),
                next_shard_dist: Some(-95.0),
                expected: true,
            },
            ExpandCase {
                name: "non_finite_next_centroid_stops_when_full",
                merged_len: 10,
                top_k: 10,
                has_remaining: true,
                round_probed: 8,
                round_raw_hits: 10,
                high_sat_expansions: 0,
                prev_kth_dist: None,
                curr_kth_dist: Some(0.10),
                next_shard_dist: Some(f64::INFINITY),
                expected: false,
            },
        ];

        for case in &cases {
            let actual = should_expand_filtered_wave(
                case.merged_len,
                case.top_k,
                case.has_remaining,
                case.round_probed,
                case.round_raw_hits,
                case.high_sat_expansions,
                case.prev_kth_dist,
                case.curr_kth_dist,
                case.next_shard_dist,
            );
            assert_eq!(actual, case.expected, "case '{}' mismatch", case.name);
        }

        assert_eq!(normalize_l0_centroid_distance(Metric::Cosine, 1.6), 0.8);
        assert_eq!(normalize_l0_centroid_distance(Metric::Euclidean, 1.6), 1.6);
        assert_eq!(
            normalize_l0_centroid_distance(Metric::Cosine, f64::INFINITY),
            f64::INFINITY
        );
    }

    async fn setup_freshness_sharded_fixture(
        tenant_name: &str,
        global_tree_probes: usize,
    ) -> (
        Arc<crate::metadata::memory::MemoryMetadata>,
        Arc<crate::storage::ObjectStoreBlob>,
        Arc<Engine>,
        Arc<Api>,
        Principal,
        IndexRecord,
        Vec<IndexId>,
    ) {
        use crate::{
            api::ApiConfig,
            catalog::MemoryCatalog,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 4_096,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            seed: 99,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_checkpoint_cache(16 * 1024 * 1024)
                .with_shared_checkpoint_loads(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(64)
                .with_exrabitq4_compact_candidates(Some(64), true),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "freshness-gate3".into(),
                },
            )
            .unwrap()
            .with_global_tree_shard_probes(global_tree_probes),
        );
        let principal = Principal::local(tenant_name.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shards = vec![
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "fr-s0".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "fr-s1".into(),
            },
            IndexId {
                tenant: principal.tenant().to_owned(),
                index: "fr-s2".into(),
            },
        ];
        for (shard_idx, shard_id) in shards.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "w1")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
            for i in 0..s3v_index::MIN_RECORDS {
                let tag = if shard_idx == 0 && i == 0 {
                    "alpha"
                } else {
                    "beta"
                };
                let vector = if shard_idx == 0 {
                    vec![1.0, (i % 5) as f32 * 0.01, 0.0, 0.0]
                } else if shard_idx == 1 {
                    vec![0.0, 1.0, (i % 5) as f32 * 0.01, 0.0]
                } else {
                    vec![0.0, 0.0, 1.0, (i % 5) as f32 * 0.01]
                };
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("s{shard_idx}-doc-{i:04}"),
                        vector,
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                        text: None,
                    },
                });
            }
            for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                engine
                    .apply(
                        &principal,
                        shard_id,
                        &writer,
                        &format!("seed-{shard_idx}-{chunk_idx}"),
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "fr-idx".into(),
            id: shards[0].clone(),
            shard_ids: shards.clone(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        api.refresh_index_after_rebalance(
            principal.tenant(),
            &record.bucket,
            &record.name,
            Arc::new(record.clone()),
        );
        (metadata, blobs, engine, api, principal, record, shards)
    }

    async fn warm_shard_dirs_and_eventual_cache(
        engine: &Engine,
        principal: &Principal,
        record: &IndexRecord,
        shards: &[IndexId],
    ) -> BTreeMap<usize, Snapshot> {
        let (snaps, _) = select_sharded_query_snapshots_for(
            engine,
            principal,
            record,
            ReadConsistency::Eventual {
                max_staleness_ms: 30_000,
            },
            None,
        )
        .await
        .unwrap();
        let mut stage = VectorReadStage::default();
        for (idx, shard_id) in shards.iter().enumerate() {
            let _ = engine
                .query_vector_documents_on_snapshot(
                    shard_id,
                    snaps[&idx].clone(),
                    &[1.0, 0.0, 0.0, 0.0],
                    4,
                    None,
                    &mut stage,
                )
                .await
                .unwrap();
        }
        snaps
    }

    fn make_alpha_query_request(
        index_name: &str,
        vector: Vec<f32>,
        filter: Filter,
    ) -> NativeQueryRequest {
        NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: index_name.into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vector),
            text_query: None,
            top_k: 10,
            filter: Some(filter),
            fusion: crate::text::FusionStrategy::default(),
            include_metadata: false,
            include_vector: false,
            include_text: false,
        }
    }

    #[tokio::test]
    async fn gate3_freshness_insert_into_empty_shard_strong_and_eventual() {
        use crate::model::{Document, Mutation};

        let (_, _, engine, api, principal, record, shards) =
            setup_freshness_sharded_fixture("tenant-gate3-insert", 1).await;
        let initial_snaps =
            warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

        let alpha_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("alpha"),
        };
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

        // Baseline: shards 1 and 2 are proven empty in both snapshot and cached eventual views.
        assert!(engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[1],
            &initial_snaps[&1],
            &compiled,
            &alpha_filter,
        ));
        assert!(
            engine
                .shard_filter_definitely_empty_cached_eventual_compiled(
                    &shards[1],
                    30_000,
                    &compiled,
                    &alpha_filter,
                )
                .is_some()
        );

        // Insert a matching document into previously empty shard 1 (WAL tail > indexed_through).
        let writer1 = engine
            .claim_writer(&principal, &shards[1], "w1")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shards[1],
                &writer1,
                "insert-s1-alpha",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s1-fresh-alpha".into(),
                        vector: vec![0.0, 1.0, 0.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();

        // Strong read path: zero false exclusions on snapshot + eligibility + full sharded query.
        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[1],
            &strong_snaps[1],
            &compiled,
            &alpha_filter,
        ));
        let strong_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &strong_snaps,
            Some(&alpha_filter),
        )
        .unwrap();
        assert!(strong_elig.allows(1));
        let (strong_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &strong_snaps,
            ReadConsistency::Strong,
            0,
            make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter.clone()),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            strong_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
            "strong query must return newly inserted s1 match, got {:?}",
            strong_resp.hits
        );

        // Eventual path: expired staleness refuses stale exclusion, refreshes snapshot with WAL tail,
        // and subsequent Eventual queries also see WAL tail > indexed_through with zero false exclusions.
        tokio::time::sleep(std::time::Duration::from_millis(110)).await;
        assert_eq!(
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[1],
                100,
                &compiled,
                &alpha_filter,
            ),
            None
        );
        let expired_elig =
            ShardFilterEligibility::from_eventual_cache(&engine, &shards, 100, Some(&alpha_filter))
                .unwrap();
        assert!(expired_elig.allows(1));

        let (fresh_eventual_snaps, fresh_age) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 100,
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[1],
                30_000,
                &compiled,
                &alpha_filter,
            ),
            None,
            "refreshed cached eventual snapshot with WAL tail must never exclude shard 1"
        );
        let refreshed_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            30_000,
            Some(&alpha_filter),
        )
        .unwrap();
        assert!(refreshed_elig.allows(1));
        let (ev_resp, _, _) = execute_native_vector_query_sharded_with_eligibility(
            &api,
            &principal,
            &record,
            Some(vec![0]),
            BTreeMap::from([(0usize, fresh_eventual_snaps[&0].clone())]),
            ReadConsistency::Eventual {
                max_staleness_ms: 30_000,
            },
            fresh_age,
            Some(refreshed_elig),
            make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter),
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            ev_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
            "eventual query after refresh must return s1 match, got {:?}",
            ev_resp.hits
        );
    }

    #[tokio::test]
    async fn gate3_freshness_metadata_update_and_compaction_transition() {
        use crate::model::{Document, Mutation};

        let (_, _, engine, api, principal, record, shards) =
            setup_freshness_sharded_fixture("tenant-gate3-update-compact", 1).await;
        let _initial_snaps =
            warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

        let alpha_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("alpha"),
        };
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

        // 1. Metadata update turning a previously non-matching doc in shard 2 into a match.
        let writer2 = engine
            .claim_writer(&principal, &shards[2], "w1")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shards[2],
                &writer2,
                "update-s2-to-alpha",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-doc-0000".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();

        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[2],
            &strong_snaps[2],
            &compiled,
            &alpha_filter,
        ));
        let strong_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &strong_snaps,
            Some(&alpha_filter),
        )
        .unwrap();
        assert!(strong_elig.allows(2));

        tokio::time::sleep(std::time::Duration::from_millis(110)).await;
        let _ = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 100,
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[2],
                30_000,
                &compiled,
                &alpha_filter,
            ),
            None
        );

        let (strong_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &strong_snaps,
            ReadConsistency::Strong,
            0,
            make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            strong_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
            "metadata update to match must be returned on Strong, got {:?}",
            strong_resp.hits
        );

        // 2. Delete + re-insert followed by checkpoint compaction transition.
        engine
            .apply(
                &principal,
                &shards[2],
                &writer2,
                "delete-s2-doc-0000",
                vec![Mutation::Delete {
                    key: "s2-doc-0000".into(),
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shards[2], &writer2, 1)
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shards[2],
                &writer2,
                "reinsert-s2-doc-0000",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-doc-0000".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shards[2], &writer2, 2)
            .await
            .unwrap();

        let (post_cp_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        // Before directory warmup on new manifest C2: cache miss must fail open (not exclude).
        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[2],
            &post_cp_snaps[2],
            &compiled,
            &alpha_filter,
        ));
        // Warm new checkpoint C2 directory and refresh eventual snapshot cache.
        tokio::time::sleep(std::time::Duration::from_millis(110)).await;
        let _ = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 100,
            },
            None,
        )
        .await
        .unwrap();
        let mut stage = VectorReadStage::default();
        let _ = engine
            .query_vector_documents_on_snapshot(
                &shards[2],
                post_cp_snaps[2].clone(),
                &[0.0, 0.0, 1.0, 0.0],
                4,
                None,
                &mut stage,
            )
            .await
            .unwrap();

        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[2],
            &post_cp_snaps[2],
            &compiled,
            &alpha_filter,
        ));
        assert_eq!(
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[2],
                30_000,
                &compiled,
                &alpha_filter,
            ),
            None
        );
        let post_cp_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            30_000,
            Some(&alpha_filter),
        )
        .unwrap();
        assert!(post_cp_elig.allows(2));

        let (post_cp_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &post_cp_snaps,
            ReadConsistency::Strong,
            0,
            make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            post_cp_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
            "compacted post-reinsert match must be returned, got {:?}",
            post_cp_resp.hits
        );
    }

    #[tokio::test(start_paused = true)]
    async fn gate3_freshness_global_read_tree_refresh_and_writer_lease_handoff() {
        use crate::{
            checkpoint::build_and_publish_global_read_tree,
            model::{Document, Mutation},
        };

        let (metadata, blobs, engine, api, principal, record, shards) =
            setup_freshness_sharded_fixture("tenant-gate3-tree-handoff", 1).await;

        let tree1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &record.schema,
            &shards,
            3,
            1,
        )
        .await
        .unwrap();
        assert_eq!(tree1.shard_count, 3);

        // Warm GlobalReadTree cache (v1) and shard directories + eventual snapshot cache.
        let loaded1 = api
            .load_cached_global_tree(principal.tenant(), &record.id.index)
            .await
            .unwrap()
            .expect("tree v1 cached");
        let _ = warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

        let alpha_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("alpha"),
        };
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

        // Writer loss / lease handoff: new owner w2 claims lease on shard 2, fencing old owner w1.
        let stale_w1 = engine
            .claim_writer(&principal, &shards[2], "w1")
            .await
            .unwrap();
        let w2 = engine
            .claim_writer(&principal, &shards[2], "w2")
            .await
            .unwrap();
        assert!(
            engine
                .apply(
                    &principal,
                    &shards[2],
                    &stale_w1,
                    "fenced-write",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: "s2-fenced".into(),
                            vector: vec![0.0, 0.0, 1.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .is_err(),
            "old writer w1 must be fenced after lease handoff to w2"
        );

        engine
            .apply(
                &principal,
                &shards[2],
                &w2,
                "handoff-w2-alpha",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-w2-handoff-alpha".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();

        // Verify Strong path sees w2 write immediately before checkpoint or tree refresh.
        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[2],
            &strong_snaps[2],
            &compiled,
            &alpha_filter,
        ));
        let strong_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &strong_snaps,
            Some(&alpha_filter),
        )
        .unwrap();
        assert!(strong_elig.allows(2));
        let (pre_tree_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &strong_snaps,
            ReadConsistency::Strong,
            0,
            make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            pre_tree_resp
                .hits
                .iter()
                .any(|h| h.key == "s2-w2-handoff-alpha"),
            "stale GlobalReadTree v1 must still expand to w2 handoff doc, got {:?}",
            pre_tree_resp.hits
        );

        // Checkpoint via w2 and publish refreshed GlobalReadTree v2.
        engine
            .checkpoint(&principal, &shards[2], &w2, 1)
            .await
            .unwrap();
        let tree2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &record.schema,
            &shards,
            3,
            1,
        )
        .await
        .unwrap();

        // Advance tokio clock past GlobalTreeCache TTL so api loads refreshed GlobalReadTree v2.
        tokio::time::advance(std::time::Duration::from_secs(61)).await;
        let loaded2 = api
            .load_cached_global_tree(principal.tenant(), &record.id.index)
            .await
            .unwrap()
            .expect("tree v2 loaded after TTL");
        assert!(!Arc::ptr_eq(&loaded1, &loaded2));
        assert!(loaded2.manifest.created_at_ms >= loaded1.manifest.created_at_ms);
        assert_eq!(loaded2.manifest.shard_count, tree2.shard_count);

        // Refresh Strong snapshots and verify post-checkpoint + post-tree-refresh query returns w2 match.
        let (post_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
            &shards[2],
            &post_snaps[2],
            &compiled,
            &alpha_filter,
        ));
        let (post_tree_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &post_snaps,
            ReadConsistency::Strong,
            0,
            make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert!(
            post_tree_resp
                .hits
                .iter()
                .any(|h| h.key == "s2-w2-handoff-alpha"),
            "refreshed GlobalReadTree v2 query must return w2 match, got {:?}",
            post_tree_resp.hits
        );
    }

    #[tokio::test]
    async fn filtered_expansion_covers_query_vectors_and_hybrid_paths() {
        use crate::{
            checkpoint::build_and_publish_global_read_tree,
            model::{Document, Mutation},
        };

        let (metadata, blobs, engine, api, principal, record, shards) =
            setup_freshness_sharded_fixture("tenant-gate2-all-paths", 1).await;

        let writer2 = engine
            .claim_writer(&principal, &shards[2], "w1")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shards[2],
                &writer2,
                "seed-s2-target",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-sparse-hit".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("rare-hit"))]),
                        text: Some("quantum retrieval signal".into()),
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shards[2], &writer2, 1)
            .await
            .unwrap();

        let _ = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &record.schema,
            &shards,
            3,
            1,
        )
        .await
        .unwrap();

        let rare_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("rare-hit"),
        };
        let mut stage = VectorReadStage::default();
        let (vec_hits, vec_docs, _) = query_vectors_sharded(
            &api,
            &principal,
            &record,
            &[0.0, 1.0, 0.0, 0.0],
            5,
            Some(&rare_filter),
            None,
            &mut stage,
        )
        .await
        .unwrap();
        assert_eq!(vec_hits.len(), 1);
        assert_eq!(vec_hits[0].key, "s2-sparse-hit");
        assert!(vec_docs.contains_key("s2-sparse-hit"));

        #[cfg(feature = "lexical-search")]
        {
            let (strong_snaps, _) = select_sharded_query_snapshots(
                &engine,
                &principal,
                &record,
                ReadConsistency::Strong,
            )
            .await
            .unwrap();
            let hybrid_req = NativeQueryRequest {
                namespace: crate::api::native::NamespaceRef {
                    namespace: "bucket".into(),
                    index: record.name.clone(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                text_query: Some("quantum".into()),
                top_k: 5,
                filter: Some(rare_filter),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: false,
                include_vector: false,
                include_text: false,
            };
            let (hybrid_resp, _) = execute_native_query_sharded(
                &api,
                &record,
                &strong_snaps,
                ReadConsistency::Strong,
                0,
                hybrid_req,
                None,
                Vec::new(),
                0,
            )
            .await
            .unwrap();
            assert_eq!(hybrid_resp.hits.len(), 1);
            assert_eq!(hybrid_resp.hits[0].key, "s2-sparse-hit");
        }
    }

    #[test]
    fn shard_filter_eligibility_512_and_1024_inline_iter_ones_parity() {
        for shard_count in [512usize, 1_024] {
            // 1. Empty (all shards pruned).
            let empty = ShardFilterEligibility::from_predicate(shard_count, |idx| Some(idx as u64));
            assert!(
                empty.bits.is_inline(),
                "shard_count={shard_count} must stay inline"
            );
            assert!(empty.is_empty());
            assert!(empty.pruned_any());
            assert_eq!(empty.eligible_count(), 0);
            assert_eq!(empty.skipped_max_age_ms(), (shard_count - 1) as u64);
            assert!(empty.eligible_indices().is_empty());
            assert!(!empty.allows(0));
            assert!(!empty.allows(shard_count));
            assert!(!empty.allows(usize::MAX));

            // 2. Sparse (~1% eligible).
            let sparse = ShardFilterEligibility::from_predicate(shard_count, |idx| {
                (idx % 100 != 0).then_some(50)
            });
            assert!(sparse.bits.is_inline());
            let sparse_expected: Vec<usize> = (0..shard_count).filter(|i| i % 100 == 0).collect();
            assert_eq!(sparse.eligible_count(), sparse_expected.len());
            assert_eq!(sparse.eligible_indices(), sparse_expected);
            assert_eq!(
                sparse.eligible_indices(),
                sparse.bits.iter_ones().collect::<Vec<_>>()
            );

            // 3. Dense (~99% eligible).
            let dense = ShardFilterEligibility::from_predicate(shard_count, |idx| {
                (idx % 100 == 0).then_some(75)
            });
            assert!(dense.bits.is_inline());
            let dense_expected: Vec<usize> = (0..shard_count).filter(|i| i % 100 != 0).collect();
            assert_eq!(dense.eligible_count(), dense_expected.len());
            assert_eq!(dense.eligible_indices(), dense_expected);
            assert_eq!(
                dense.eligible_indices(),
                dense.bits.iter_ones().collect::<Vec<_>>()
            );

            // 4. Boundary ordinals across 64-bit word and 512/1024 limits.
            let boundary_set = [0usize, 63, 64, 511, 512, 1_023];
            let boundary = ShardFilterEligibility::from_predicate(shard_count, |idx| {
                (!boundary_set.contains(&idx)).then_some(10)
            });
            assert!(boundary.bits.is_inline());
            let boundary_expected: Vec<usize> = boundary_set
                .iter()
                .copied()
                .filter(|&idx| idx < shard_count)
                .collect();
            assert_eq!(boundary.eligible_count(), boundary_expected.len());
            assert_eq!(boundary.eligible_indices(), boundary_expected);
            assert_eq!(
                boundary.eligible_indices(),
                boundary.bits.iter_ones().collect::<Vec<_>>()
            );
            for &ord in &boundary_expected {
                assert!(boundary.allows(ord));
            }
            assert!(!boundary.allows(shard_count));
            assert!(!boundary.allows(usize::MAX));
        }
    }

    #[tokio::test]
    async fn filtered_global_rerank_respects_cpu_admission_across_multiple_waves() {
        use crate::{
            api::ApiConfig,
            catalog::MemoryCatalog,
            checkpoint::build_and_publish_global_read_tree,
            engine::EngineLimits,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        for cpu_tasks in [1usize, 2usize] {
            let metadata = Arc::new(MemoryMetadata::default());
            let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 4_096,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                seed: 7,
                ..Default::default()
            };
            let engine = Arc::new(
                Engine::with_limits(
                    metadata.clone(),
                    blobs.clone(),
                    EngineLimits {
                        operations: 8,
                        cpu_tasks,
                        background_operations: 1,
                    },
                )
                .unwrap()
                .with_checkpoint_cache(16 * 1024 * 1024)
                .with_centroid_scoring_cpu_wait(std::time::Duration::ZERO)
                .unwrap()
                .with_shared_checkpoint_loads(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(16)
                .with_exrabitq4_compact_candidates(Some(16), true),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "filtered-wave-test".into(),
                    },
                )
                .unwrap()
                .with_global_tree_shard_probes(4),
            );
            let principal = Principal::local(format!("tenant-wave-cpu{cpu_tasks}")).unwrap();
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            let mut shards = Vec::with_capacity(4);
            for s in 0..4usize {
                let id = IndexId {
                    tenant: principal.tenant().to_owned(),
                    index: format!("wave-s{s}"),
                };
                engine.create_index(&principal, &id, &schema).await.unwrap();
                let w = engine.claim_writer(&principal, &id, "w").await.unwrap();
                let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
                for i in 0..s3v_index::MIN_RECORDS {
                    let is_match = i == 0;
                    mutations.push(Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-d{i:04}"),
                            vector: if is_match {
                                vec![1.0 - (s as f32) * 0.1, 0.1 * (s as f32 + 1.0), 0.0, 0.0]
                            } else {
                                vec![0.0, 0.0, 1.0, ((i % 7) as f32) * 0.1]
                            },
                            metadata: BTreeMap::from([(
                                "tag".into(),
                                serde_json::json!(if is_match { "target" } else { "skip" }),
                            )]),
                            text: None,
                        },
                    });
                }
                for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                    engine
                        .apply(
                            &principal,
                            &id,
                            &w,
                            &format!("seed-{s}-{chunk_idx}"),
                            chunk.to_vec(),
                        )
                        .await
                        .unwrap();
                }
                engine.checkpoint(&principal, &id, &w, 0).await.unwrap();
                shards.push(id);
            }
            let record = IndexRecord {
                bucket: "bucket".into(),
                name: "idx".into(),
                id: shards[0].clone(),
                shard_ids: shards.clone(),
                shard_buckets: Vec::new(),
                shard_routing: Default::default(),
                virtual_partition_map: None,
                write_fence_epoch: 0,
                last_committed_rebalance: None,
                schema: schema.clone(),
                created_at_ms: 1,
                non_filterable_metadata_keys: Vec::new(),
                tags: BTreeMap::new(),
            };
            api.refresh_index_after_rebalance(
                principal.tenant(),
                &record.bucket,
                &record.name,
                Arc::new(record.clone()),
            );
            let _ = build_and_publish_global_read_tree(
                blobs.as_ref(),
                metadata.as_ref(),
                principal.tenant(),
                &record.id.index,
                &schema,
                &shards,
                4,
                1,
            )
            .await
            .unwrap();

            let filter = Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("target"),
            };
            let query = [1.0_f32, 0.0, 0.0, 0.0];
            let mut stage = VectorReadStage::default();
            let (ev_hits, _, _) = query_vectors_sharded(
                &api,
                &principal,
                &record,
                &query,
                4,
                Some(&filter),
                None,
                &mut stage,
            )
            .await
            .expect("eventual filtered multi-wave search must not trigger capacity error");
            assert_eq!(ev_hits.len(), 4, "cpu_tasks={cpu_tasks}");
            assert_eq!(ev_hits[0].key, "s0-d0000");

            let (strong_snaps, _) = select_sharded_query_snapshots(
                &engine,
                &principal,
                &record,
                ReadConsistency::Strong,
            )
            .await
            .unwrap();
            let mut deferred_contexts = Vec::new();
            let hedge_budget = new_request_hedge_budget(&engine, ReadConsistency::Strong);
            let st_probe = probe_vector_snapshots(
                &engine,
                shards.into_iter().zip(strong_snaps).collect(),
                &query,
                4,
                Some(&filter),
                ReadConsistency::Strong,
                vector_read_deadline(),
                &mut deferred_contexts,
                &hedge_budget,
            )
            .await
            .expect("strong filtered multi-wave search must not trigger capacity error");
            assert_eq!(st_probe.payloads.len(), 4, "cpu_tasks={cpu_tasks}");
            assert_eq!(st_probe.payloads[0].search_hit().key, "s0-d0000");
        }
    }

    mod deferred_sharded_tests {
        use super::*;
        use crate::{
            api::{
                ApiConfig,
                native::{NamespaceRef, NativeApi, NativeSearchRequest},
            },
            catalog::MemoryCatalog,
            checkpoint::build_and_publish_global_read_tree,
            crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
            engine::EngineLimits,
            metadata::memory::MemoryMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
            storage::{
                BlobStore, ObjectStoreBlob, PlaintextRangeTarget, PreparedBlob, UploadedObject,
            },
            text::FusionStrategy,
        };
        use bytes::Bytes;
        use object_store::memory::InMemory;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use tokio::sync::Notify;

        struct CountingReadObjectStore {
            inner: Arc<InMemory>,
            get_calls: AtomicUsize,
            rerank_get_calls: AtomicUsize,
            rerank_range_calls: AtomicUsize,
        }

        impl CountingReadObjectStore {
            fn new(inner: Arc<InMemory>) -> Self {
                Self {
                    inner,
                    get_calls: AtomicUsize::new(0),
                    rerank_get_calls: AtomicUsize::new(0),
                    rerank_range_calls: AtomicUsize::new(0),
                }
            }

            fn reset(&self) {
                self.get_calls.store(0, Ordering::SeqCst);
                self.rerank_get_calls.store(0, Ordering::SeqCst);
                self.rerank_range_calls.store(0, Ordering::SeqCst);
            }
        }

        impl std::fmt::Display for CountingReadObjectStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "CountingReadObjectStore")
            }
        }

        impl std::fmt::Debug for CountingReadObjectStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "CountingReadObjectStore")
            }
        }

        #[async_trait::async_trait]
        impl object_store::ObjectStore for CountingReadObjectStore {
            async fn put_opts(
                &self,
                location: &object_store::path::Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &object_store::path::Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &object_store::path::Path,
                opts: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                let is_head = opts.head;
                let res = self.inner.get_opts(location, opts).await?;
                if !is_head {
                    self.get_calls.fetch_add(1, Ordering::SeqCst);
                    if location.as_ref().contains("l1-rerank") {
                        self.rerank_get_calls.fetch_add(1, Ordering::SeqCst);
                    }
                }
                Ok(res)
            }

            async fn get_ranges(
                &self,
                location: &object_store::path::Path,
                ranges: &[std::ops::Range<u64>],
            ) -> object_store::Result<Vec<Bytes>> {
                if location.as_ref().contains("l1-rerank") {
                    self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
                }
                self.inner.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locations)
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
                prefix: Option<&object_store::path::Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &object_store::path::Path,
                to: &object_store::path::Path,
                opts: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, opts).await
            }
        }

        struct CountingReadStore {
            inner: Arc<dyn BlobStore>,
            rerank_gets: AtomicUsize,
            rerank_range_calls: AtomicUsize,
            rerank_range_slices: AtomicUsize,
            rerank_range_bytes: AtomicUsize,
            rerank_range_keys: Mutex<Vec<String>>,
            stage_a_range_calls: AtomicUsize,
            stage_a_range_slices: AtomicUsize,
            stage_b_range_calls: AtomicUsize,
            stage_b_range_slices: AtomicUsize,
            stage_b_shards: Mutex<std::collections::BTreeSet<String>>,
            stage_b_fetched_slices: Mutex<Vec<Bytes>>,
            max_rerank_object_bytes: AtomicUsize,
            stage_b_gate_key: Mutex<Option<String>>,
            stage_b_entered: Arc<Notify>,
            stage_b_release: Arc<Notify>,
            range_gate_shard: Mutex<Option<String>>,
            range_gate_primary_only: AtomicBool,
            range_gate_remaining: AtomicUsize,
            range_gate_entered_count: AtomicUsize,
            range_gate_release_epoch: AtomicUsize,
            range_gate_entered: Arc<Notify>,
            range_gate_release: Arc<Notify>,
            range_fail_shard: Mutex<Option<String>>,
            range_fail_duplicate_only: AtomicBool,
            range_fail_entered: Arc<Notify>,
            range_not_found_shard: Mutex<Option<String>>,
            wave_watch_prefixes: Mutex<Vec<String>>,
            wave_watch_hit: Arc<Notify>,
            stage_b_inflight: AtomicUsize,
            stage_b_max_inflight: AtomicUsize,
        }

        struct InflightCounterGuard<'a>(Option<&'a AtomicUsize>);

        impl Drop for InflightCounterGuard<'_> {
            fn drop(&mut self) {
                if let Some(counter) = self.0 {
                    counter.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }

        impl CountingReadStore {
            fn new(inner: Arc<dyn BlobStore>) -> Self {
                Self {
                    inner,
                    rerank_gets: AtomicUsize::new(0),
                    rerank_range_calls: AtomicUsize::new(0),
                    rerank_range_slices: AtomicUsize::new(0),
                    rerank_range_bytes: AtomicUsize::new(0),
                    rerank_range_keys: Mutex::new(Vec::new()),
                    stage_a_range_calls: AtomicUsize::new(0),
                    stage_a_range_slices: AtomicUsize::new(0),
                    stage_b_range_calls: AtomicUsize::new(0),
                    stage_b_range_slices: AtomicUsize::new(0),
                    stage_b_shards: Mutex::new(std::collections::BTreeSet::new()),
                    stage_b_fetched_slices: Mutex::new(Vec::new()),
                    max_rerank_object_bytes: AtomicUsize::new(0),
                    stage_b_gate_key: Mutex::new(None),
                    stage_b_entered: Arc::new(Notify::new()),
                    stage_b_release: Arc::new(Notify::new()),
                    range_gate_shard: Mutex::new(None),
                    range_gate_primary_only: AtomicBool::new(false),
                    range_gate_remaining: AtomicUsize::new(1),
                    range_gate_entered_count: AtomicUsize::new(0),
                    range_gate_release_epoch: AtomicUsize::new(0),
                    range_gate_entered: Arc::new(Notify::new()),
                    range_gate_release: Arc::new(Notify::new()),
                    range_fail_shard: Mutex::new(None),
                    range_fail_duplicate_only: AtomicBool::new(false),
                    range_fail_entered: Arc::new(Notify::new()),
                    range_not_found_shard: Mutex::new(None),
                    wave_watch_prefixes: Mutex::new(Vec::new()),
                    wave_watch_hit: Arc::new(Notify::new()),
                    stage_b_inflight: AtomicUsize::new(0),
                    stage_b_max_inflight: AtomicUsize::new(0),
                }
            }

            fn reset(&self) {
                self.rerank_gets.store(0, Ordering::SeqCst);
                self.rerank_range_calls.store(0, Ordering::SeqCst);
                self.rerank_range_slices.store(0, Ordering::SeqCst);
                self.rerank_range_bytes.store(0, Ordering::SeqCst);
                self.rerank_range_keys.lock().unwrap().clear();
                self.stage_a_range_calls.store(0, Ordering::SeqCst);
                self.stage_a_range_slices.store(0, Ordering::SeqCst);
                self.stage_b_range_calls.store(0, Ordering::SeqCst);
                self.stage_b_range_slices.store(0, Ordering::SeqCst);
                self.stage_b_shards.lock().unwrap().clear();
                self.stage_b_fetched_slices.lock().unwrap().clear();
            }

            fn release_range_gate(&self) {
                let _gate = self.range_gate_shard.lock().unwrap();
                self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
                self.range_gate_release.notify_waiters();
            }

            fn release_and_clear_range_gate(&self) {
                let mut gate = self.range_gate_shard.lock().unwrap();
                *gate = None;
                self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
                self.range_gate_release.notify_waiters();
            }

            fn rerank_totals(&self) -> (usize, usize, usize, usize) {
                (
                    self.rerank_gets.load(Ordering::SeqCst),
                    self.rerank_range_calls.load(Ordering::SeqCst),
                    self.rerank_range_slices.load(Ordering::SeqCst),
                    self.rerank_range_bytes.load(Ordering::SeqCst),
                )
            }

            fn stage_a_totals(&self) -> (usize, usize) {
                (
                    self.stage_a_range_calls.load(Ordering::SeqCst),
                    self.stage_a_range_slices.load(Ordering::SeqCst),
                )
            }

            fn stage_b_totals(&self) -> (usize, usize) {
                (
                    self.stage_b_range_calls.load(Ordering::SeqCst),
                    self.stage_b_range_slices.load(Ordering::SeqCst),
                )
            }

            fn stage_b_shards(&self) -> std::collections::BTreeSet<String> {
                self.stage_b_shards.lock().unwrap().clone()
            }

            fn stage_b_fetched_row_tags(
                &self,
                shard_count: usize,
                total_docs: usize,
            ) -> std::collections::BTreeSet<(usize, usize)> {
                let slices = self.stage_b_fetched_slices.lock().unwrap();
                let mut found = std::collections::BTreeSet::new();
                for slice in slices.iter() {
                    let bytes = slice.as_ref();
                    for s in 0..shard_count {
                        for row in 0..total_docs {
                            let pat = format!("common-token shard-{s} row-{row}");
                            let pbytes = pat.as_bytes();
                            let mut pos = 0;
                            while let Some(offset) =
                                bytes[pos..].windows(pbytes.len()).position(|w| w == pbytes)
                            {
                                let after = pos + offset + pbytes.len();
                                let next_is_digit =
                                    bytes.get(after).is_some_and(|b| b.is_ascii_digit());
                                if !next_is_digit {
                                    found.insert((s, row));
                                    break;
                                }
                                pos += offset + 1;
                            }
                        }
                    }
                }
                found
            }

            async fn enter_rerank_range_call(
                &self,
                key: &str,
                ranges: &[std::ops::Range<u64>],
            ) -> (bool, bool, InflightCounterGuard<'_>, bool) {
                self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
                self.rerank_range_slices
                    .fetch_add(ranges.len(), Ordering::SeqCst);
                let bytes: usize = ranges.iter().map(|r| (r.end - r.start) as usize).sum();
                self.rerank_range_bytes.fetch_add(bytes, Ordering::SeqCst);
                self.rerank_range_keys.lock().unwrap().push(key.to_owned());
                let is_offset_probe =
                    !ranges.is_empty() && ranges.iter().all(|r| r.end - r.start == 8);
                // Stage B winner materialization begins on each winning shard with an 8-byte
                // metadata offset-entry read, followed by the winning metadata blob read(s).
                let is_stage_b = {
                    let mut shards = self.stage_b_shards.lock().unwrap();
                    if shards.contains(key) || is_offset_probe {
                        shards.insert(key.to_owned());
                        true
                    } else {
                        false
                    }
                };
                let guard = if is_stage_b {
                    self.stage_b_range_calls.fetch_add(1, Ordering::SeqCst);
                    self.stage_b_range_slices
                        .fetch_add(ranges.len(), Ordering::SeqCst);
                    let active = self.stage_b_inflight.fetch_add(1, Ordering::SeqCst) + 1;
                    self.stage_b_max_inflight
                        .fetch_max(active, Ordering::SeqCst);
                    InflightCounterGuard(Some(&self.stage_b_inflight))
                } else {
                    self.stage_a_range_calls.fetch_add(1, Ordering::SeqCst);
                    self.stage_a_range_slices
                        .fetch_add(ranges.len(), Ordering::SeqCst);
                    InflightCounterGuard(None)
                };
                if !is_stage_b {
                    let watch_hit = self
                        .wave_watch_prefixes
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|prefix| key.contains(prefix));
                    if watch_hit {
                        self.wave_watch_hit.notify_waiters();
                    }
                    let is_dup = is_hedge_duplicate_attempt();
                    let gate_wait_epoch =
                        if !self.range_gate_primary_only.load(Ordering::SeqCst) || !is_dup {
                            let mut gate = self.range_gate_shard.lock().unwrap();
                            if gate.as_deref().is_some_and(|sub| key.contains(sub)) {
                                let rem = self
                                    .range_gate_remaining
                                    .load(Ordering::SeqCst)
                                    .saturating_sub(1);
                                self.range_gate_remaining.store(rem, Ordering::SeqCst);
                                if rem == 0 {
                                    *gate = None;
                                }
                                Some(self.range_gate_release_epoch.load(Ordering::SeqCst))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    if let Some(wait_epoch) = gate_wait_epoch {
                        self.range_gate_entered_count.fetch_add(1, Ordering::SeqCst);
                        self.range_gate_entered.notify_waiters();
                        loop {
                            let released = self.range_gate_release.notified();
                            tokio::pin!(released);
                            released.as_mut().enable();
                            if self.range_gate_release_epoch.load(Ordering::SeqCst) != wait_epoch {
                                break;
                            }
                            released.await;
                        }
                    }
                    let fail_hit =
                        if !self.range_fail_duplicate_only.load(Ordering::SeqCst) || is_dup {
                            let mut fail = self.range_fail_shard.lock().unwrap();
                            if fail.as_deref().is_some_and(|sub| key.contains(sub)) {
                                *fail = None;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                    if fail_hit {
                        self.range_fail_entered.notify_waiters();
                        return (is_stage_b, is_offset_probe, guard, true);
                    }
                }
                self.maybe_gate_stage_b(key, ranges).await;
                (is_stage_b, is_offset_probe, guard, false)
            }

            async fn maybe_gate_stage_b(&self, key: &str, ranges: &[std::ops::Range<u64>]) {
                let matches = {
                    let guard = self.stage_b_gate_key.lock().unwrap();
                    guard.as_deref().is_some_and(|sub| {
                        key.contains("l1-rerank")
                            && key.contains(sub)
                            && !ranges.is_empty()
                            && ranges.iter().all(|r| r.end - r.start == 8)
                    })
                };
                if matches {
                    {
                        let mut guard = self.stage_b_gate_key.lock().unwrap();
                        *guard = None;
                    }
                    let released = self.stage_b_release.notified();
                    tokio::pin!(released);
                    released.as_mut().enable();
                    self.stage_b_entered.notify_one();
                    released.await;
                }
            }
        }

        #[async_trait::async_trait]
        impl BlobStore for CountingReadStore {
            async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
                if key.contains("l1-rerank") {
                    self.max_rerank_object_bytes
                        .fetch_max(bytes.len(), Ordering::SeqCst);
                }
                self.inner.put(key, bytes).await
            }

            async fn put_with_range_descriptor(
                &self,
                key: &str,
                bytes: Bytes,
            ) -> Result<UploadedObject> {
                if key.contains("l1-rerank") {
                    self.max_rerank_object_bytes
                        .fetch_max(bytes.len(), Ordering::SeqCst);
                }
                self.inner.put_with_range_descriptor(key, bytes).await
            }

            async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
                self.inner.prepare_put(key, payload).await
            }

            async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
                if prepared.reference().key.contains("l1-rerank") {
                    self.max_rerank_object_bytes
                        .fetch_max(prepared.payload().len(), Ordering::SeqCst);
                }
                self.inner.put_prepared(prepared).await
            }

            async fn put_prepared_with_range_descriptor(
                &self,
                prepared: PreparedBlob,
            ) -> Result<UploadedObject> {
                let payload_len = prepared.payload().len();
                let uploaded = self
                    .inner
                    .put_prepared_with_range_descriptor(prepared)
                    .await?;
                if uploaded.reference.key.contains("l1-rerank") {
                    self.max_rerank_object_bytes
                        .fetch_max(payload_len, Ordering::SeqCst);
                }
                Ok(uploaded)
            }

            async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
                self.inner.delete(id, reference).await
            }

            fn evict_tenant_cipher_cache(&self, tenant: &str) {
                self.inner.evict_tenant_cipher_cache(tenant);
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                if reference.key.contains("l1-rerank") {
                    self.rerank_gets.fetch_add(1, Ordering::SeqCst);
                }
                self.inner.get(reference).await
            }

            async fn get_plaintext_ranges(
                &self,
                reference: &ObjectRef,
                ranges: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                if reference.key.contains("l1-rerank") {
                    let (is_stage_b, is_offset_probe, _guard, inject_fail) =
                        self.enter_rerank_range_call(&reference.key, ranges).await;
                    if self
                        .range_not_found_shard
                        .lock()
                        .unwrap()
                        .as_deref()
                        .is_some_and(|sub| reference.key.contains(sub))
                    {
                        *self.range_not_found_shard.lock().unwrap() = None;
                        return Err(Error::NotFound);
                    }
                    if inject_fail {
                        return Err(Error::Dependency("injected range failure".into()));
                    }
                    let res = self.inner.get_plaintext_ranges(reference, ranges).await;
                    if is_stage_b
                        && !is_offset_probe
                        && let Ok(slices) = &res
                    {
                        self.stage_b_fetched_slices
                            .lock()
                            .unwrap()
                            .extend(slices.iter().cloned());
                    }
                    return res;
                }
                self.inner.get_plaintext_ranges(reference, ranges).await
            }

            async fn get_plaintext_ranges_with_descriptor(
                &self,
                target: PlaintextRangeTarget<'_>,
                ranges: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                if target.reference.key.contains("l1-rerank") {
                    let (is_stage_b, is_offset_probe, _guard, inject_fail) = self
                        .enter_rerank_range_call(&target.reference.key, ranges)
                        .await;
                    if self
                        .range_not_found_shard
                        .lock()
                        .unwrap()
                        .as_deref()
                        .is_some_and(|sub| target.reference.key.contains(sub))
                    {
                        *self.range_not_found_shard.lock().unwrap() = None;
                        return Err(Error::NotFound);
                    }
                    if inject_fail {
                        return Err(Error::Dependency("injected range failure".into()));
                    }
                    let res = self
                        .inner
                        .get_plaintext_ranges_with_descriptor(target, ranges)
                        .await;
                    if is_stage_b
                        && !is_offset_probe
                        && let Ok(slices) = &res
                    {
                        self.stage_b_fetched_slices
                            .lock()
                            .unwrap()
                            .extend(slices.iter().cloned());
                    }
                    return res;
                }
                self.inner
                    .get_plaintext_ranges_with_descriptor(target, ranges)
                    .await
            }

            fn max_concurrent_range_batches(&self) -> usize {
                self.inner.max_concurrent_range_batches()
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                self.inner.read_global_tree_head(key).await
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        struct ShardedColdFixture {
            metadata: Arc<MemoryMetadata>,
            catalog: Arc<MemoryCatalog>,
            obj_store: Arc<CountingReadObjectStore>,
            _blobs: Arc<CountingReadStore>,
            keys: Arc<LocalKeyManager>,
            principal: Principal,
            schema: IndexSchema,
            _record: IndexRecord,
            shards: Vec<IndexId>,
            writers: Vec<crate::model::WriterToken>,
            all_docs: BTreeMap<String, VersionedDocument>,
        }

        async fn dispatch_query_vectors(
            api: &Api,
            principal: &Principal,
            body: serde_json::Value,
        ) -> serde_json::Value {
            let bytes = serde_json::to_vec(&body).unwrap();
            let resp = api.dispatch(principal, "QueryVectors", &bytes).await;
            assert_eq!(
                resp.status, 200,
                "QueryVectors failed with status {}: {}",
                resp.status, resp.body
            );
            resp.body
        }

        fn build_cold_reader_api(
            fixture: &ShardedColdFixture,
            limits: EngineLimits,
            rerank_limit: usize,
        ) -> (Arc<Engine>, Arc<Api>) {
            let cold_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(cold_codec),
            )));
            build_cold_reader_api_with_store(fixture, reader_blobs, limits, rerank_limit)
        }

        fn build_cold_reader_api_with_store(
            fixture: &ShardedColdFixture,
            reader_blobs: Arc<CountingReadStore>,
            limits: EngineLimits,
            rerank_limit: usize,
        ) -> (Arc<Engine>, Arc<Api>) {
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs, limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(rerank_limit), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "cold-reader-test".into(),
                    },
                )
                .unwrap(),
            );
            (engine, api)
        }

        async fn setup_cold_encrypted_sharded_fixture(
            tenant: &str,
            shard_count: usize,
            rerank_limit: usize,
        ) -> ShardedColdFixture {
            setup_cold_encrypted_sharded_fixture_named(
                tenant,
                "bucket",
                "idx",
                shard_count,
                rerank_limit,
            )
            .await
        }

        async fn setup_cold_encrypted_sharded_fixture_named(
            tenant: &str,
            bucket_name: &str,
            index_name: &str,
            shard_count: usize,
            rerank_limit: usize,
        ) -> ShardedColdFixture {
            use crate::catalog::Catalog;

            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let mem = Arc::new(InMemory::new());
            let obj_store = Arc::new(CountingReadObjectStore::new(mem));
            let principal = Principal::local(tenant.to_owned()).unwrap();
            let keys = Arc::new(
                LocalKeyManager::new(
                    principal.tenant().to_owned(),
                    "kek-sharded-deferred".into(),
                    SecretKey::new([9; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone())
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(rerank_limit), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Euclidean,
            };
            catalog
                .create_bucket(principal.tenant(), bucket_name)
                .await
                .unwrap();
            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    bucket_name,
                    index_name,
                    &schema,
                    Vec::new(),
                    shard_count,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let mut writers = Vec::with_capacity(shard_count);
            let mut all_docs = BTreeMap::new();
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-cold")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(16) {
                    let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; schema.dimension];
                            // Row 0 on each shard sits near the query origin with unique distance.
                            vector[0] = if row == 0 {
                                0.05 * (s as f32 + 1.0)
                            } else {
                                (row + 1) as f32
                            };
                            vector[1] = (row % 7) as f32;
                            let doc = Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text: Some(format!("common-token shard-{s} row-{row}")),
                                metadata: BTreeMap::from([
                                    ("shard".into(), serde_json::json!(s)),
                                    ("row".into(), serde_json::json!(row)),
                                    (
                                        "group".into(),
                                        serde_json::json!(if row % 2 == 0 {
                                            "even"
                                        } else {
                                            "odd"
                                        }),
                                    ),
                                    ("pad".into(), serde_json::json!("p".repeat(320))),
                                ]),
                            };
                            Mutation::Upsert { document: doc }
                        })
                        .collect();
                    let token = writer_engine
                        .apply(
                            &principal,
                            id,
                            &w,
                            &format!("seed-{s}-{start}"),
                            mutations.clone(),
                        )
                        .await
                        .unwrap();
                    for mutation in mutations {
                        if let Mutation::Upsert { document } = mutation {
                            all_docs.insert(
                                document.key.clone(),
                                VersionedDocument {
                                    document,
                                    sequence: token.last_sequence,
                                },
                            );
                        }
                    }
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
                writers.push(w);
            }
            assert!(
                blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024,
                "fixture rerank page must exceed 64 KiB threshold"
            );
            let _ = build_and_publish_global_read_tree(
                blobs.as_ref(),
                metadata.as_ref(),
                principal.tenant(),
                &record.id.index,
                &schema,
                &shards,
                shard_count,
                1,
            )
            .await
            .unwrap();
            obj_store.reset();
            blobs.reset();
            ShardedColdFixture {
                metadata,
                catalog,
                obj_store,
                _blobs: blobs,
                keys,
                principal,
                schema,
                _record: record,
                shards,
                writers,
                all_docs,
            }
        }

        #[tokio::test]
        async fn sharded_cold_encrypted_late_materialization_reads_only_top_k_winners() {
            let fixture = setup_cold_encrypted_sharded_fixture("tenant-late-mat", 4, 24).await;
            let query_vec = vec![0.0_f32; fixture.schema.dimension];
            let top_k = 3usize;
            let expected = crate::query::exact_search(
                &fixture.schema,
                &fixture.all_docs,
                &query_vec,
                top_k,
                None,
            )
            .unwrap();
            assert_eq!(expected.len(), top_k);

            // Baseline cold run with skip_matched_records=true (Stage A only, 0 metadata reads).
            let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
            )));
            let (_, skip_api) = build_cold_reader_api_with_store(
                &fixture,
                skip_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let skip_res = dispatch_query_vectors(
                &skip_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": false
                }),
            )
            .await;
            let (_, skip_range_calls, skip_slices, _) = skip_blobs.rerank_totals();
            assert_eq!(
                skip_blobs.stage_b_totals(),
                (0, 0),
                "cold skip query must perform zero Stage B metadata reads (skip_range_calls={skip_range_calls}, skip_slices={skip_slices})"
            );
            assert_eq!(
                fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
                0,
                "cold skip query must make zero S3SE header probe GETs"
            );
            let skip_keys: Vec<String> = skip_res["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap().to_owned())
                .collect();
            let expected_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
            assert_eq!(skip_keys, expected_keys);

            // Cold run with returnMetadata=true: Stage A + Stage B only on top_k=3 winners.
            let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
            )));
            let (_, meta_api) = build_cold_reader_api_with_store(
                &fixture,
                meta_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let meta_res = dispatch_query_vectors(
                &meta_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await;
            assert_eq!(
                fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
                0,
                "cold returnMetadata=true must make zero S3SE header probe GETs"
            );
            let (meta_gets, meta_range_calls, meta_slices, _) = meta_blobs.rerank_totals();
            assert_eq!(meta_gets, 0);
            let (meta_stage_a_calls, meta_stage_a_slices) = meta_blobs.stage_a_totals();
            let (meta_stage_b_calls, meta_stage_b_slices) = meta_blobs.stage_b_totals();
            assert!(
                meta_stage_b_calls > 0
                    && meta_stage_b_calls <= top_k * 2
                    && meta_stage_b_slices > 0
                    && meta_stage_b_slices <= top_k * 2,
                "Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={meta_stage_b_calls}, stage_b_slices={meta_stage_b_slices}, stage_a_calls={meta_stage_a_calls}, stage_a_slices={meta_stage_a_slices}, total_calls={meta_range_calls}, total_slices={meta_slices})"
            );
            let meta_stage_b_shards = meta_blobs.stage_b_shards();
            for s in 0..3 {
                assert!(
                    meta_stage_b_shards
                        .iter()
                        .any(|k| k.contains(&fixture.shards[s].index)),
                    "Stage B missing winning shard {s}: {meta_stage_b_shards:?}"
                );
            }
            assert!(
                !meta_stage_b_shards
                    .iter()
                    .any(|k| k.contains(&fixture.shards[3].index)),
                "Stage B must not touch non-winning shard 3: {meta_stage_b_shards:?}"
            );
            let expected_winner_rows =
                std::collections::BTreeSet::from([(0usize, 0usize), (1, 0), (2, 0)]);
            let fetched_meta_rows = meta_blobs
                .stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
            assert_eq!(
                fetched_meta_rows, expected_winner_rows,
                "Stage B must fetch metadata ONLY for exact winning rows"
            );

            let vectors = meta_res["vectors"].as_array().unwrap();
            assert_eq!(vectors.len(), top_k);
            for (actual, exp) in vectors.iter().zip(expected.iter()) {
                assert_eq!(actual["key"].as_str().unwrap(), exp.key);
                assert!((actual["distance"].as_f64().unwrap() - exp.distance).abs() < 1e-4);
                let exp_meta =
                    serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
                assert_eq!(actual["metadata"], exp_meta);
            }

            // NativeApi::query path on cold encrypted reader with include_metadata=false vs true.
            let native_skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let native_skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_skip_codec),
            )));
            let (_, native_skip_api) = build_cold_reader_api_with_store(
                &fixture,
                native_skip_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let native_skip = NativeApi::new(native_skip_api);
            let native_skip_resp = native_skip
                .query(
                    &fixture.principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "idx".into(),
                        },
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec.clone()),
                        text_query: None,
                        top_k,
                        filter: None,
                        fusion: FusionStrategy::default(),
                        include_metadata: false,
                        include_vector: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
            assert_eq!(
                native_skip_blobs.stage_b_totals(),
                (0, 0),
                "cold NativeApi include_metadata=false must perform zero Stage B reads"
            );
            assert_eq!(native_skip_resp.hits.len(), top_k);
            for (hit, exp) in native_skip_resp.hits.iter().zip(expected.iter()) {
                assert_eq!(hit.key, exp.key);
                assert!(hit.metadata.is_none());
            }

            let native_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let native_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_codec),
            )));
            let (_, native_api) = build_cold_reader_api_with_store(
                &fixture,
                native_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let native = NativeApi::new(native_api);
            let native_resp = native
                .query(
                    &fixture.principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "idx".into(),
                        },
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec),
                        text_query: None,
                        top_k,
                        filter: None,
                        fusion: FusionStrategy::default(),
                        include_metadata: true,
                        include_vector: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
            let (native_gets, native_range_calls, native_slices, _) = native_blobs.rerank_totals();
            assert_eq!(native_gets, 0);
            let (native_stage_a_calls, native_stage_a_slices) = native_blobs.stage_a_totals();
            let (native_stage_b_calls, native_stage_b_slices) = native_blobs.stage_b_totals();
            assert!(
                native_stage_b_calls > 0
                    && native_stage_b_calls <= top_k * 2
                    && native_stage_b_slices > 0
                    && native_stage_b_slices <= top_k * 2,
                "NativeApi Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={native_stage_b_calls}, stage_b_slices={native_stage_b_slices}, stage_a_calls={native_stage_a_calls}, stage_a_slices={native_stage_a_slices}, total_calls={native_range_calls}, total_slices={native_slices})"
            );
            let native_stage_b_shards = native_blobs.stage_b_shards();
            for s in 0..3 {
                assert!(
                    native_stage_b_shards
                        .iter()
                        .any(|k| k.contains(&fixture.shards[s].index)),
                    "NativeApi Stage B missing winning shard {s}: {native_stage_b_shards:?}"
                );
            }
            assert!(
                !native_stage_b_shards
                    .iter()
                    .any(|k| k.contains(&fixture.shards[3].index)),
                "NativeApi Stage B must not touch non-winning shard 3: {native_stage_b_shards:?}"
            );
            let fetched_native_rows = native_blobs
                .stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
            assert_eq!(
                fetched_native_rows, expected_winner_rows,
                "NativeApi Stage B must fetch metadata ONLY for exact winning rows"
            );
            assert_eq!(native_resp.hits.len(), top_k);
            for (hit, exp) in native_resp.hits.iter().zip(expected.iter()) {
                assert_eq!(hit.key, exp.key);
                assert_eq!(
                    hit.metadata.as_ref().unwrap(),
                    &fixture.all_docs[&exp.key].document.metadata
                );
            }
        }

        #[tokio::test]
        async fn sharded_skip_matched_records_fast_path_reads_zero_metadata() {
            let fixture = setup_cold_encrypted_sharded_fixture("tenant-skip-fast", 4, 24).await;
            let query_vec = vec![0.0_f32; fixture.schema.dimension];
            let top_k = 3usize;
            let expected = crate::query::exact_search(
                &fixture.schema,
                &fixture.all_docs,
                &query_vec,
                top_k,
                None,
            )
            .unwrap();

            // 1. QueryVectors with returnMetadata=false.
            let qv_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let qv_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(qv_codec),
            )));
            let (_, qv_api) = build_cold_reader_api_with_store(
                &fixture,
                qv_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let qv_res = dispatch_query_vectors(
                &qv_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": false
                }),
            )
            .await;
            let qv_totals = qv_blobs.rerank_totals();
            assert_eq!(qv_totals.0, 0);
            assert_eq!(
                qv_totals.1, 4,
                "skip fast path must only issue Stage A vector reads"
            );
            assert_eq!(qv_blobs.stage_b_totals(), (0, 0));
            assert_eq!(qv_blobs.stage_a_totals().0, 4);
            assert_eq!(qv_blobs.stage_a_totals().1, qv_totals.2);
            assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);

            // 2. NativeApi::search with include_metadata=false.
            let ns_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let ns_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_codec),
            )));
            let (_, ns_api) = build_cold_reader_api_with_store(
                &fixture,
                ns_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            fixture.obj_store.reset();
            let native = NativeApi::new(ns_api);
            let ns_resp = native
                .search(
                    &fixture.principal,
                    NativeSearchRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "idx".into(),
                        },
                        vector: query_vec.clone(),
                        top_k,
                        filter: None,
                        include_metadata: false,
                    },
                )
                .await
                .unwrap();
            let ns_totals = ns_blobs.rerank_totals();
            assert_eq!(
                ns_totals.0, 0,
                "NativeApi skip fast path must do 0 full rerank GETs"
            );
            assert_eq!(
                ns_blobs.stage_b_totals(),
                (0, 0),
                "NativeApi skip fast path must read zero Stage B metadata ranges"
            );
            assert_eq!(
                ns_blobs.stage_a_totals().0,
                4,
                "NativeApi skip fast path must issue Stage A vector reads across shards"
            );
            assert_eq!(ns_totals.1, 4);
            assert!(ns_totals.2 > 0);
            assert_eq!(
                ns_blobs.stage_a_totals().1,
                ns_totals.2,
                "every rerank range slice must be a Stage A vector slice"
            );
            assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
            assert_eq!(ns_resp.hits.len(), top_k);
            let qv_keys: Vec<String> = qv_res["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap().to_owned())
                .collect();
            let ns_keys: Vec<String> = ns_resp.hits.iter().map(|h| h.key.clone()).collect();
            let exp_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
            assert_eq!(qv_keys, exp_keys);
            assert_eq!(ns_keys, exp_keys);
            assert!(ns_resp.hits.iter().all(|h| h.metadata.is_none()));

            // 3. NativeApi::search with include_metadata=true materializes metadata on the exact same hits.
            let ns_meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let ns_meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_meta_codec),
            )));
            let (_, ns_meta_api) = build_cold_reader_api_with_store(
                &fixture,
                ns_meta_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let native_meta = NativeApi::new(ns_meta_api);
            let ns_meta_resp = native_meta
                .search(
                    &fixture.principal,
                    NativeSearchRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "idx".into(),
                        },
                        vector: query_vec,
                        top_k,
                        filter: None,
                        include_metadata: true,
                    },
                )
                .await
                .unwrap();
            let ns_meta_stage_b = ns_meta_blobs.stage_b_totals();
            assert!(
                ns_meta_stage_b.0 > 0 && ns_meta_stage_b.1 > 0,
                "include_metadata=true must execute Stage B metadata reads"
            );
            for (hit, exp) in ns_meta_resp.hits.iter().zip(expected.iter()) {
                assert_eq!(hit.key, exp.key);
                assert_eq!(
                    hit.metadata.as_ref().unwrap(),
                    &fixture.all_docs[&exp.key].document.metadata
                );
            }
        }

        #[cfg(feature = "lexical-search")]
        #[tokio::test]
        async fn sharded_hybrid_post_fusion_stage_b_skips_fusion_losers() {
            use crate::catalog::Catalog;

            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let mem = Arc::new(InMemory::new());
            let obj_store = Arc::new(CountingReadObjectStore::new(mem));
            let principal = Principal::local("tenant-hybrid-post-fusion".into()).unwrap();
            let keys = Arc::new(
                LocalKeyManager::new(
                    principal.tenant().to_owned(),
                    "kek-hybrid-stage-b".into(),
                    SecretKey::new([5; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone())
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Euclidean,
            };
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();
            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "hybrid-idx",
                    &schema,
                    Vec::new(),
                    4,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-hyb")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(16) {
                    let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; schema.dimension];
                            // Shard 2 row 0 and Shard 3 row 0 sit at query origin (top vector hits),
                            // while Shard 0 row 0 and Shard 1 row 0 match the rare lexical query
                            // and sit far from the query vector so they lose vector top-k.
                            let (key, text) = if s == 0 && row == 0 {
                                vector[0] = 500.0;
                                (
                                    "lex-win-0".to_owned(),
                                    "rarekeyword rarealpha signal".to_owned(),
                                )
                            } else if s == 1 && row == 0 {
                                vector[0] = 501.0;
                                (
                                    "lex-win-1".to_owned(),
                                    "rarekeyword rarebeta signal".to_owned(),
                                )
                            } else if s == 2 && row == 0 {
                                vector[0] = 0.0;
                                ("vec-win-2".to_owned(), "background filler words".to_owned())
                            } else if s == 3 && row == 0 {
                                vector[0] = 0.5;
                                (
                                    "vec-loser-3".to_owned(),
                                    "background filler words".to_owned(),
                                )
                            } else {
                                vector[0] = (row + 10) as f32;
                                (format!("s{s}-r{row:04}"), "background filler".to_owned())
                            };
                            Mutation::Upsert {
                                document: Document {
                                    key,
                                    vector,
                                    text: Some(text),
                                    metadata: BTreeMap::from([
                                        ("shard".into(), serde_json::json!(s)),
                                        ("pad".into(), serde_json::json!("h".repeat(320))),
                                    ]),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("hyb-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }
            assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

            let _ = build_and_publish_global_read_tree(
                blobs.as_ref(),
                metadata.as_ref(),
                principal.tenant(),
                &record.id.index,
                &schema,
                &shards,
                4,
                1,
            )
            .await
            .unwrap();
            let fixture = ShardedColdFixture {
                metadata,
                catalog,
                obj_store,
                _blobs: blobs,
                keys,
                principal: principal.clone(),
                schema: schema.clone(),
                _record: record.clone(),
                shards: shards.clone(),
                writers: Vec::new(),
                all_docs: BTreeMap::new(),
            };
            let query_vec = vec![0.0_f32; schema.dimension];

            // Cold Stage A baseline (include_metadata=false): zero Stage B reads.
            let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
            )));
            let (_, skip_api) = build_cold_reader_api_with_store(
                &fixture,
                skip_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let skip_native = NativeApi::new(skip_api);
            let skip_resp = skip_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-idx".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(query_vec.clone()),
                        text_query: Some("rarekeyword".into()),
                        top_k: 2,
                        filter: None,
                        fusion: FusionStrategy::Linear { alpha: 0.1 },
                        include_metadata: false,
                        include_vector: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            let (_, skip_calls, skip_slices, _) = skip_blobs.rerank_totals();

            // Cold include_metadata=true: lexical winners take top_k=2; vector top hits lose fusion!
            // Stage B must NOT read any l1-rerank metadata ranges for those vector fusion losers.
            let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
            )));
            let (_, meta_api) = build_cold_reader_api_with_store(
                &fixture,
                meta_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let meta_native = NativeApi::new(meta_api);
            let meta_resp = meta_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-idx".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(query_vec.clone()),
                        text_query: Some("rarekeyword".into()),
                        top_k: 2,
                        filter: None,
                        fusion: FusionStrategy::Linear { alpha: 0.1 },
                        include_metadata: true,
                        include_vector: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            assert_eq!(meta_resp.hits.len(), 2);
            assert_eq!(skip_resp.hits.len(), 2);
            assert!(
                meta_resp
                    .hits
                    .iter()
                    .all(|h| h.key.starts_with("lex-win-") && h.vector_rank.is_none()),
                "expected lexical winners to displace vector candidates in fusion: {:?}",
                meta_resp
                    .hits
                    .iter()
                    .map(|h| (&h.key, h.vector_rank, h.lexical_rank))
                    .collect::<Vec<_>>()
            );
            assert!(
                meta_resp.hits.iter().all(|h| h.metadata.is_some()),
                "winning lexical hits must retain metadata"
            );
            assert_eq!(
                meta_blobs.rerank_totals(),
                (0, skip_calls, skip_slices, skip_blobs.rerank_totals().3),
                "Stage B must perform zero l1-rerank metadata reads when all vector hits lose fusion"
            );

            // Second case: one lexical winner ("lex-win-0") and one vector winner ("vec-win-2")
            // survive top_k=2 fusion while "vec-loser-3" loses fusion.
            // Stage B must materialize ONLY shard 2 ("vec-win-2") and never touch shard 3 ("vec-loser-3").
            let mixed_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let mixed_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mixed_codec),
            )));
            let (_, mixed_api) = build_cold_reader_api_with_store(
                &fixture,
                mixed_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let mixed_native = NativeApi::new(mixed_api);
            let mixed_resp = mixed_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-idx".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(query_vec),
                        text_query: Some("rarealpha".into()),
                        top_k: 2,
                        filter: None,
                        fusion: FusionStrategy::Linear { alpha: 0.5 },
                        include_metadata: true,
                        include_vector: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            assert_eq!(mixed_resp.hits.len(), 2);
            let mixed_keys: Vec<&str> = mixed_resp.hits.iter().map(|h| h.key.as_str()).collect();
            assert!(mixed_keys.contains(&"lex-win-0"));
            assert!(mixed_keys.contains(&"vec-win-2"));
            assert!(!mixed_keys.contains(&"vec-loser-3"));
            assert!(mixed_resp.hits.iter().all(|h| h.metadata.is_some()));

            let (_, mixed_calls, mixed_slices, _) = mixed_blobs.rerank_totals();
            assert!(
                mixed_calls.saturating_sub(skip_calls) <= 2
                    && mixed_slices.saturating_sub(skip_slices) <= 2,
                "Stage B must materialize only the single surviving vector winner (calls={mixed_calls} vs skip={skip_calls}, slices={mixed_slices} vs skip={skip_slices})"
            );
            let touched = mixed_blobs.rerank_range_keys.lock().unwrap();
            let s2_touches = touched
                .iter()
                .filter(|k| k.contains(&shards[2].index))
                .count();
            let s3_touches = touched
                .iter()
                .filter(|k| k.contains(&shards[3].index))
                .count();
            assert!(
                s2_touches > 1,
                "winning vector shard 2 must undergo Stage B"
            );
            assert_eq!(
                s3_touches, 1,
                "fusion-losing vector shard 3 must only be read in Stage A (never Stage B)"
            );
        }

        #[tokio::test]
        async fn sharded_stage_a_to_stage_b_cut_isolation_under_concurrent_mutation() {
            use crate::metadata::Metadata;

            let mut fixture = setup_cold_encrypted_sharded_fixture("tenant-cut-iso", 4, 24).await;
            let query_vec = vec![0.0_f32; fixture.schema.dimension];
            let top_k = 3usize;
            let expected = crate::query::exact_search(
                &fixture.schema,
                &fixture.all_docs,
                &query_vec,
                top_k,
                None,
            )
            .unwrap();
            assert_eq!(expected[0].key, "s0-doc-0000");
            assert_eq!(expected[1].key, "s1-doc-0000");

            // Gate Stage B on shard 0's l1-rerank metadata offset read.
            let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let gated_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
            )));
            {
                let mut guard = gated_blobs.stage_b_gate_key.lock().unwrap();
                *guard = Some(fixture.shards[0].index.clone());
            }
            let stage_b_entered = Arc::clone(&gated_blobs.stage_b_entered);
            let stage_b_release = Arc::clone(&gated_blobs.stage_b_release);

            let (_, reader_api) = build_cold_reader_api_with_store(
                &fixture,
                gated_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let principal = fixture.principal.clone();
            let qv_fut = tokio::spawn({
                let api = Arc::clone(&reader_api);
                let principal = principal.clone();
                let query_vec = query_vec.clone();
                async move {
                    dispatch_query_vectors(
                        &api,
                        &principal,
                        serde_json::json!({
                            "vectorBucketName": "bucket",
                            "indexName": "idx",
                            "topK": top_k,
                            "queryVector": { "float32": query_vec },
                            "returnDistance": true,
                            "returnMetadata": true
                        }),
                    )
                    .await
                }
            });

            // Wait until Stage A has completed and Stage B is about to read shard 0 metadata.
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                stage_b_entered.notified(),
            )
            .await
            .expect("Stage B barrier must be reached");

            // Mutate shard 0 (delete winner #0) and shard 1 (overwrite winner #1) + checkpoint shard 0.
            let mut_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let mut_blobs = Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mut_codec),
            );
            let writer_engine = Engine::new(fixture.metadata.clone(), mut_blobs)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
            writer_engine
                .apply(
                    &fixture.principal,
                    &fixture.shards[0],
                    &fixture.writers[0],
                    "between-stage-a-and-b-delete",
                    vec![Mutation::Delete {
                        key: "s0-doc-0000".into(),
                    }],
                )
                .await
                .unwrap();
            let snap_s0 = fixture.metadata.snapshot(&fixture.shards[0]).await.unwrap();
            writer_engine
                .checkpoint(
                    &fixture.principal,
                    &fixture.shards[0],
                    &fixture.writers[0],
                    snap_s0.manifest.map_or(0, |m| m.generation),
                )
                .await
                .unwrap();
            writer_engine
                .apply(
                    &fixture.principal,
                    &fixture.shards[1],
                    &fixture.writers[1],
                    "between-stage-a-and-b-overwrite",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: "s1-doc-0000".into(),
                            vector: vec![0.0_f32; fixture.schema.dimension],
                            text: Some("mutated-after-stage-a".into()),
                            metadata: BTreeMap::from([("mutated".into(), serde_json::json!(true))]),
                        },
                    }],
                )
                .await
                .unwrap();

            // Release Stage B and verify it materialized the exact Stage A snapshot cut.
            stage_b_release.notify_one();
            let res = tokio::time::timeout(std::time::Duration::from_secs(10), qv_fut)
                .await
                .expect("query must complete after barrier release")
                .unwrap();
            let vectors = res["vectors"].as_array().unwrap();
            assert_eq!(vectors.len(), top_k);
            for (actual, exp) in vectors.iter().zip(expected.iter()) {
                assert_eq!(actual["key"].as_str().unwrap(), exp.key);
                let exp_meta =
                    serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
                assert_eq!(
                    actual["metadata"], exp_meta,
                    "Stage B must reflect Stage A cut for {}",
                    exp.key
                );
            }
            // Also drop unused writer tokens cleanly.
            fixture.writers.clear();
        }

        #[tokio::test]
        async fn sharded_adaptive_wave_admission_under_tight_limits() {
            let fixture = setup_cold_encrypted_sharded_fixture("tenant-tight-limits", 6, 24).await;
            let query_vec = vec![0.0_f32; fixture.schema.dimension];
            let top_k = 3usize;
            let even_filter = Filter::Eq {
                field: "group".into(),
                value: serde_json::json!("even"),
            };
            let expected_unfiltered = crate::query::exact_search(
                &fixture.schema,
                &fixture.all_docs,
                &query_vec,
                top_k,
                None,
            )
            .unwrap();
            let expected_filtered = crate::query::exact_search(
                &fixture.schema,
                &fixture.all_docs,
                &query_vec,
                top_k,
                Some(&even_filter),
            )
            .unwrap();

            let tight_limits = EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            };
            let (_, tight_api) = build_cold_reader_api(&fixture, tight_limits, 24);
            let native = NativeApi::new(Arc::clone(&tight_api));

            // 1. Unfiltered & filtered QueryVectors (probe_vector_shards, enforces_per_shard_ops=true).
            let qv_unfiltered = tokio::time::timeout(
                std::time::Duration::from_secs(15),
                dispatch_query_vectors(
                    &tight_api,
                    &fixture.principal,
                    serde_json::json!({
                        "vectorBucketName": "bucket",
                        "indexName": "idx",
                        "topK": top_k,
                        "queryVector": { "float32": query_vec },
                        "returnDistance": true,
                        "returnMetadata": true
                    }),
                ),
            )
            .await
            .expect("QueryVectors unfiltered under tight limits must not deadlock");
            let qv_keys: Vec<String> = qv_unfiltered["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(
                qv_keys,
                expected_unfiltered
                    .iter()
                    .map(|h| h.key.clone())
                    .collect::<Vec<_>>()
            );

            let qv_filtered = tokio::time::timeout(
                std::time::Duration::from_secs(15),
                dispatch_query_vectors(
                    &tight_api,
                    &fixture.principal,
                    serde_json::json!({
                        "vectorBucketName": "bucket",
                        "indexName": "idx",
                        "topK": top_k,
                        "queryVector": { "float32": query_vec },
                        "filter": { "group": "even" },
                        "returnDistance": true,
                        "returnMetadata": true
                    }),
                ),
            )
            .await
            .expect("QueryVectors filtered under tight limits must not deadlock");
            let qv_f_keys: Vec<String> = qv_filtered["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(
                qv_f_keys,
                expected_filtered
                    .iter()
                    .map(|h| h.key.clone())
                    .collect::<Vec<_>>()
            );

            // 2. Unfiltered & filtered NativeApi::query (probe_vector_snapshots, outer permit held).
            for (filter, expected) in [
                (None, &expected_unfiltered),
                (Some(even_filter), &expected_filtered),
            ] {
                let resp = tokio::time::timeout(
                    std::time::Duration::from_secs(15),
                    native.query(
                        &fixture.principal,
                        NativeQueryRequest {
                            namespace: NamespaceRef {
                                namespace: "bucket".into(),
                                index: "idx".into(),
                            },
                            mode: NativeQueryMode::Vector,
                            vector: Some(query_vec.clone()),
                            text_query: None,
                            top_k,
                            filter,
                            fusion: FusionStrategy::default(),
                            include_metadata: true,
                            include_vector: false,
                            include_text: false,
                        },
                    ),
                )
                .await
                .expect("NativeApi::query under tight limits must not deadlock")
                .expect("NativeApi::query must not return capacity error");
                assert_eq!(resp.hits.len(), expected.len());
                for (hit, exp) in resp.hits.iter().zip(expected.iter()) {
                    assert_eq!(hit.key, exp.key);
                    assert_eq!(
                        hit.metadata.as_ref().unwrap(),
                        &fixture.all_docs[&exp.key].document.metadata
                    );
                }
            }
        }

        #[cfg(feature = "lexical-search")]
        #[tokio::test]
        async fn sharded_hybrid_preserves_shard_and_sequence_provenance() {
            use crate::api::native::{FacetBucket, NativeQueryOptions};
            use crate::catalog::Catalog;

            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let mem = Arc::new(InMemory::new());
            let obj_store = Arc::new(CountingReadObjectStore::new(mem));
            let principal = Principal::local("tenant-hybrid-provenance".into()).unwrap();
            let keys = Arc::new(
                LocalKeyManager::new(
                    principal.tenant().to_owned(),
                    "kek-hybrid-prov".into(),
                    SecretKey::new([11; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone())
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Euclidean,
            };
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();
            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "hybrid-prov",
                    &schema,
                    Vec::new(),
                    2,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(256);

            // Seed shard 0: "shared-doc" at sequence 1 near origin; "s0-same-doc" for same-shard overlap.
            let w0 = writer_engine
                .claim_writer(&principal, &shards[0], "w-s0")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        let (key, text, tag) = match row {
                            0 => (
                                "shared-doc".to_owned(),
                                "shard0 shared body commonwords".to_owned(),
                                "from-shard-0",
                            ),
                            1 => {
                                vector[0] = 0.2;
                                (
                                    "s0-same-doc".to_owned(),
                                    "sameoverlap_unique shard0".to_owned(),
                                    "same-shard-0",
                                )
                            }
                            2 => {
                                vector[0] = 100.0;
                                (
                                    "s0-lex-top1".to_owned(),
                                    "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok"
                                        .to_owned(),
                                    "s0-lex",
                                )
                            }
                            3 => {
                                vector[0] = 101.0;
                                (
                                    "s0-lex-top2".to_owned(),
                                    "lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                                    "s0-lex",
                                )
                            }
                            4 => {
                                vector[1] = 10.0;
                                (
                                    "trunc-diffseq".to_owned(),
                                    "shard0 trunc body commonwords".to_owned(),
                                    "from-shard-0",
                                )
                            }
                            _ => {
                                vector[0] = (row + 20) as f32;
                                (
                                    format!("s0-bg-{row:04}"),
                                    "background filler".to_owned(),
                                    "bg-0",
                                )
                            }
                        };
                        Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                text: Some(text),
                                metadata: BTreeMap::from([
                                    ("tag".into(), serde_json::json!(tag)),
                                    ("shard".into(), serde_json::json!(0)),
                                    ("pad".into(), serde_json::json!("a".repeat(320))),
                                ]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(
                        &principal,
                        &shards[0],
                        &w0,
                        &format!("s0-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, &shards[0], &w0, 0)
                .await
                .unwrap();

            // Seed shard 1: "shared-doc" at matching sequence 1 for cross-shard fusion overlap, plus
            // a later apply giving shard 1's "trunc-diffseq" a strictly higher sequence.
            let w1 = writer_engine
                .claim_writer(&principal, &shards[1], "w-s1")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        let (key, text, tag) = if row == 0 {
                            vector[0] = 50.0;
                            (
                                "shared-doc".to_owned(),
                                "lexwin_a lexwin_a lexwin_a".to_owned(),
                                "from-shard-1",
                            )
                        } else if row == 1 {
                            vector[0] = 200.0;
                            (
                                "s1-lex-top1".to_owned(),
                                "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                                "s1-lex",
                            )
                        } else {
                            vector[0] = (row + 30) as f32;
                            (
                                format!("s1-bg-{row:04}"),
                                "background filler".to_owned(),
                                "bg-1",
                            )
                        };
                        Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                text: Some(text),
                                metadata: BTreeMap::from([
                                    ("tag".into(), serde_json::json!(tag)),
                                    ("shard".into(), serde_json::json!(1)),
                                    ("pad".into(), serde_json::json!("b".repeat(320))),
                                ]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(
                        &principal,
                        &shards[1],
                        &w1,
                        &format!("s1-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            let mut s1_trunc_vec = vec![0.0_f32; schema.dimension];
            s1_trunc_vec[0] = 50.0;
            let s1_shared_tok = writer_engine
                .apply(
                    &principal,
                    &shards[1],
                    &w1,
                    "s1-trunc-higher-seq",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: "trunc-diffseq".to_owned(),
                            vector: s1_trunc_vec,
                            text: Some("lextrunc_tok".to_owned()),
                            metadata: BTreeMap::from([
                                ("tag".into(), serde_json::json!("from-shard-1")),
                                ("shard".into(), serde_json::json!(1)),
                                ("pad".into(), serde_json::json!("f".repeat(320))),
                            ]),
                        },
                    }],
                )
                .await
                .unwrap();
            assert!(s1_shared_tok.last_sequence > 1);
            writer_engine
                .checkpoint(&principal, &shards[1], &w1, 0)
                .await
                .unwrap();
            assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

            let fixture = ShardedColdFixture {
                metadata,
                catalog,
                obj_store,
                _blobs: blobs,
                keys,
                principal: principal.clone(),
                schema: schema.clone(),
                _record: record,
                shards: shards.clone(),
                writers: Vec::new(),
                all_docs: BTreeMap::new(),
            };

            // (a) Overlapping vector (shard 0) + lexical (shard 1, higher sequence) winner:
            // fused hit for "shared-doc" must retain shard 0's distance, vector, metadata, text, and facets.
            let overlap_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let overlap_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(overlap_codec),
            )));
            let (_, overlap_api) = build_cold_reader_api_with_store(
                &fixture,
                overlap_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let overlap_native = NativeApi::new(overlap_api);
            let overlap_resp = overlap_native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-prov".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(vec![0.0_f32; schema.dimension]),
                        text_query: Some("lexwin_a".into()),
                        top_k: 2,
                        filter: None,
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: true,
                        include_metadata: true,
                        include_text: true,
                    },
                    NativeQueryOptions {
                        text_fields: None,
                        consistency: ReadConsistency::Strong,
                        facets: vec!["tag".into()],
                        explain: false,
                    },
                )
                .await
                .unwrap();
            let shared_a = overlap_resp
                .hits
                .iter()
                .find(|h| h.key == "shared-doc")
                .expect("shared-doc must appear in overlap hybrid result");
            assert_eq!(shared_a.vector_rank, Some(1));
            assert_eq!(shared_a.lexical_rank, Some(1));
            assert!(shared_a.distance.unwrap().abs() < 1e-5);
            assert!(shared_a.vector.as_ref().unwrap()[0].abs() < 1e-5);
            assert_eq!(
                shared_a.metadata.as_ref().unwrap().get("tag"),
                Some(&serde_json::json!("from-shard-0"))
            );
            assert_eq!(
                shared_a.text.as_deref(),
                Some("shard0 shared body commonwords")
            );
            assert_eq!(
                overlap_resp.facets.get("tag"),
                Some(&vec![
                    FacetBucket {
                        value: serde_json::json!("from-shard-0"),
                        count: 1,
                    },
                    FacetBucket {
                        value: serde_json::json!("same-shard-0"),
                        count: 1,
                    },
                ])
            );

            // (b) Shard 1 lexical candidate "trunc-diffseq" (strictly higher sequence) is returned by
            // shard 1's local lexical search but truncated out of global lexical top_k=2; shard 0 wins vector rank 1.
            // Stage B must materialize shard 0's document (never shard 1's lex_docs!).
            let mut trunc_qvec = vec![0.0_f32; schema.dimension];
            trunc_qvec[1] = 10.0;
            let trunc_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let trunc_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(trunc_codec),
            )));
            let (_, trunc_api) = build_cold_reader_api_with_store(
                &fixture,
                trunc_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let trunc_native = NativeApi::new(trunc_api);
            let trunc_resp = trunc_native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-prov".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(trunc_qvec),
                        text_query: Some("lextrunc_tok".into()),
                        top_k: 2,
                        filter: None,
                        fusion: FusionStrategy::Linear { alpha: 0.9 },
                        include_vector: true,
                        include_metadata: true,
                        include_text: true,
                    },
                    NativeQueryOptions {
                        text_fields: None,
                        consistency: ReadConsistency::Strong,
                        facets: vec!["tag".into()],
                        explain: false,
                    },
                )
                .await
                .unwrap();
            let shared_b = trunc_resp
                .hits
                .iter()
                .find(|h| h.key == "trunc-diffseq")
                .expect("trunc-diffseq must win fused top_k via vector branch");
            assert_eq!(shared_b.vector_rank, Some(1));
            assert_eq!(shared_b.lexical_rank, None);
            assert!(shared_b.distance.unwrap().abs() < 1e-5);
            assert!((shared_b.vector.as_ref().unwrap()[1] - 10.0).abs() < 1e-5);
            assert_eq!(
                shared_b.metadata.as_ref().unwrap().get("tag"),
                Some(&serde_json::json!("from-shard-0"))
            );
            assert_eq!(
                shared_b.text.as_deref(),
                Some("shard0 trunc body commonwords")
            );
            let tag_facets_b = trunc_resp.facets.get("tag").unwrap();
            assert!(
                tag_facets_b
                    .iter()
                    .any(|b| b.value == serde_json::json!("from-shard-0") && b.count == 1)
            );
            assert!(
                !tag_facets_b
                    .iter()
                    .any(|b| b.value == serde_json::json!("from-shard-1"))
            );
            let s0_touches_b = trunc_blobs
                .rerank_range_keys
                .lock()
                .unwrap()
                .iter()
                .filter(|k| k.contains(&shards[0].index))
                .count();
            assert!(
                s0_touches_b > 1,
                "shard 0 must undergo Stage B when shard 1 lexical hit was truncated"
            );

            // (c) Same-shard, same-sequence overlap reuses lexical doc with zero Stage B reads.
            let mut same_qvec = vec![0.0_f32; schema.dimension];
            same_qvec[0] = 0.2;
            let skip_same_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let skip_same_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_same_codec),
            )));
            let (_, skip_same_api) = build_cold_reader_api_with_store(
                &fixture,
                skip_same_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let skip_same_native = NativeApi::new(skip_same_api);
            let _ = skip_same_native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-prov".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(same_qvec.clone()),
                        text_query: Some("sameoverlap_unique".into()),
                        top_k: 1,
                        filter: None,
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    NativeQueryOptions::default(),
                )
                .await
                .unwrap();

            let reuse_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reuse_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reuse_codec),
            )));
            let (_, reuse_api) = build_cold_reader_api_with_store(
                &fixture,
                reuse_blobs.clone(),
                EngineLimits::default(),
                24,
            );
            let reuse_native = NativeApi::new(reuse_api);
            let reuse_resp = reuse_native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "hybrid-prov".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(same_qvec),
                        text_query: Some("sameoverlap_unique".into()),
                        top_k: 1,
                        filter: None,
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: true,
                        include_metadata: true,
                        include_text: true,
                    },
                    NativeQueryOptions {
                        text_fields: None,
                        consistency: ReadConsistency::Strong,
                        facets: vec!["tag".into()],
                        explain: false,
                    },
                )
                .await
                .unwrap();
            assert_eq!(reuse_resp.hits.len(), 1);
            let same_hit = &reuse_resp.hits[0];
            assert_eq!(same_hit.key, "s0-same-doc");
            assert_eq!(same_hit.vector_rank, Some(1));
            assert_eq!(same_hit.lexical_rank, Some(1));
            assert!((same_hit.vector.as_ref().unwrap()[0] - 0.2).abs() < 1e-5);
            assert_eq!(
                same_hit.metadata.as_ref().unwrap().get("tag"),
                Some(&serde_json::json!("same-shard-0"))
            );
            assert_eq!(same_hit.text.as_deref(), Some("sameoverlap_unique shard0"));
            assert_eq!(
                reuse_resp.facets.get("tag"),
                Some(&vec![FacetBucket {
                    value: serde_json::json!("same-shard-0"),
                    count: 1,
                }])
            );
            assert_eq!(
                reuse_blobs.rerank_totals(),
                skip_same_blobs.rerank_totals(),
                "same-shard same-sequence hybrid hit must reuse lexical doc with zero Stage B reads"
            );
        }

        #[tokio::test]
        async fn sharded_incremental_wave_pruning_bounds_unproven_ready_workspace() {
            use crate::catalog::Catalog;

            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let mem = Arc::new(InMemory::new());
            let obj_store = Arc::new(CountingReadObjectStore::new(mem));
            let principal = Principal::local("tenant-wave-prune-budget".into()).unwrap();
            let keys = Arc::new(
                LocalKeyManager::new(
                    principal.tenant().to_owned(),
                    "kek-wave-prune".into(),
                    SecretKey::new([13; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone())
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(8), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Euclidean,
            };
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();
            let shard_count = 10usize;
            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "wave-prune-idx",
                    &schema,
                    Vec::new(),
                    shard_count,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            let big_text = "t".repeat(56 * 1024);
            let big_nine_text = format!("shard_nine_lex {}", "t".repeat(55 * 1024));
            let big_pad = "p".repeat(12 * 1024);

            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-wave")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(32) {
                    let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; schema.dimension];
                            vector[0] = if row == 0 {
                                0.05 * (s as f32 + 1.0)
                            } else {
                                (row + 10) as f32
                            };
                            let (tag, text, pad) = if row == 0 {
                                let body = if s == 9 {
                                    big_nine_text.clone()
                                } else {
                                    big_text.clone()
                                };
                                ("keep", Some(body), big_pad.clone())
                            } else {
                                ("drop", None, String::new())
                            };
                            let mut meta_map = BTreeMap::from([
                                ("tag".into(), serde_json::json!(tag)),
                                (
                                    "n".into(),
                                    serde_json::json!(if row == 0 { 10 } else { row }),
                                ),
                                ("shard".into(), serde_json::json!(s)),
                            ]);
                            if !pad.is_empty() {
                                meta_map.insert("pad".into(), serde_json::json!(pad));
                            }
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s}-doc-{row:04}"),
                                    vector,
                                    text,
                                    metadata: meta_map,
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("wp-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            let fixture = ShardedColdFixture {
                metadata,
                catalog,
                obj_store,
                _blobs: blobs,
                keys,
                principal: principal.clone(),
                schema: schema.clone(),
                _record: record.clone(),
                shards,
                writers: Vec::new(),
                all_docs: BTreeMap::new(),
            };

            let build_tight_api = |workspace_bytes: u64| {
                let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
                let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                    ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
                )));
                let hier_opts = s3v_index::HierarchicalTrainingOptions {
                    target_posting_bytes: 256 * 1024,
                    l0_clusters: 1,
                    l1_per_l0: 1,
                    samples_per_centroid: 16,
                    colocated_max_bytes: None,
                    seed: 7,
                    ..Default::default()
                };
                let tight_limits = EngineLimits {
                    operations: 1,
                    cpu_tasks: 1,
                    background_operations: 1,
                };
                let engine = Arc::new(
                    Engine::with_limits(fixture.metadata.clone(), reader_blobs, tight_limits)
                        .unwrap()
                        .with_vector_only_checkpoints(true)
                        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                        .with_hierarchical_ivf(hier_opts)
                        .unwrap()
                        .with_centroid_probes(4)
                        .with_rabitq_compact_candidates(Some(8), true)
                        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                        .with_compact_workspace_budget(workspace_bytes)
                        .unwrap(),
                );
                let api = Arc::new(
                    Api::new(
                        engine.clone(),
                        fixture.catalog.clone(),
                        ApiConfig {
                            region: "us-east-1".into(),
                            account_id: "000000000000".into(),
                            writer_owner: "wave-prune-reader".into(),
                        },
                    )
                    .unwrap(),
                );
                (engine, api)
            };

            let query_vec = vec![0.0_f32; schema.dimension];
            let unresolved_filter = Filter::And {
                filters: vec![
                    Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!("keep"),
                    },
                    Filter::NumericEq {
                        field: "n".into(),
                        value: serde_json::Number::from(10),
                    },
                ],
            };

            // 1. Narrow waves (1 shard/wave across 10 shards) succeed for top_k=3 when
            // surviving 3 Ready docs (~207 KiB) + 1 active wave (~220 KiB transient) fit inside 520 KiB,
            // whereas unpruned accumulation across all 10 waves (~690 KiB retained alone) would exceed it.
            let (shards_engine, shards_api) = build_tight_api(520 * 1024);
            let mut stage = VectorReadStage::default();
            let (shard_hits, shard_docs, _) = query_vectors_sharded(
                &shards_api,
                &principal,
                &record,
                &query_vec,
                3,
                Some(&unresolved_filter),
                None,
                &mut stage,
            )
            .await
            .expect("multi-wave probe_vector_shards must succeed with incremental pruning");
            let shard_keys: Vec<&str> = shard_hits.iter().map(|h| h.key.as_str()).collect();
            assert_eq!(
                shard_keys,
                vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]
            );
            assert!(shard_docs.contains_key("s0-doc-0000"));
            assert_eq!(
                shards_engine.compact_workspace_budget().reserved_bytes(),
                0,
                "workspace reservations must return to zero after probe_vector_shards completion"
            );

            let (snap_engine, snap_api) = build_tight_api(520 * 1024);
            let snap_native = NativeApi::new(snap_api);
            let snap_resp = snap_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "wave-prune-idx".into(),
                        },
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec.clone()),
                        text_query: None,
                        top_k: 3,
                        filter: Some(unresolved_filter.clone()),
                        fusion: FusionStrategy::default(),
                        include_vector: false,
                        include_metadata: true,
                        include_text: true,
                    },
                )
                .await
                .expect("multi-wave probe_vector_snapshots must succeed with incremental pruning");
            let snap_keys: Vec<&str> = snap_resp.hits.iter().map(|h| h.key.as_str()).collect();
            assert_eq!(snap_keys, vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]);
            assert!(snap_resp.hits.iter().all(|h| h.metadata.is_some()));
            assert!(snap_resp.hits.iter().all(|h| h.text.is_some()));
            assert_eq!(
                snap_engine.compact_workspace_budget().reserved_bytes(),
                0,
                "workspace reservations must return to zero after probe_vector_snapshots completion"
            );

            // 2. Tightening the workspace below surviving retained Ready docs + active wave (280 KiB)
            // allows Wave 0 (~220 KiB) but fails cleanly with Error::Capacity once retained Ready docs
            // accumulate across waves, leaking zero reserved bytes.
            let (cap_shards_engine, cap_shards_api) = build_tight_api(280 * 1024);
            let mut cap_stage = VectorReadStage::default();
            let cap_shards_err = query_vectors_sharded(
                &cap_shards_api,
                &principal,
                &record,
                &query_vec,
                3,
                Some(&unresolved_filter),
                None,
                &mut cap_stage,
            )
            .await
            .expect_err("tight workspace below surviving Ready docs must fail probe_vector_shards");
            assert!(
                matches!(cap_shards_err, Error::Capacity(_)),
                "expected Error::Capacity, got {cap_shards_err:?}"
            );
            assert_eq!(
                cap_shards_engine
                    .compact_workspace_budget()
                    .reserved_bytes(),
                0
            );

            let (cap_snap_engine, cap_snap_api) = build_tight_api(280 * 1024);
            let cap_snap_native = NativeApi::new(cap_snap_api);
            let cap_snap_err = cap_snap_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "wave-prune-idx".into(),
                        },
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec.clone()),
                        text_query: None,
                        top_k: 3,
                        filter: Some(unresolved_filter.clone()),
                        fusion: FusionStrategy::default(),
                        include_vector: false,
                        include_metadata: true,
                        include_text: true,
                    },
                )
                .await
                .expect_err(
                    "tight workspace below surviving Ready docs must fail probe_vector_snapshots",
                );
            assert!(
                matches!(cap_snap_err, Error::Capacity(_)),
                "expected Error::Capacity, got {cap_snap_err:?}"
            );
            assert_eq!(
                cap_snap_engine.compact_workspace_budget().reserved_bytes(),
                0
            );

            #[cfg(feature = "lexical-search")]
            {
                let (hyb_engine, hyb_api) = build_tight_api(520 * 1024);
                let hyb_native = NativeApi::new(hyb_api);
                let hyb_resp = hyb_native
                    .query(
                        &principal,
                        NativeQueryRequest {
                            namespace: NamespaceRef {
                                namespace: "bucket".into(),
                                index: "wave-prune-idx".into(),
                            },
                            mode: NativeQueryMode::Hybrid,
                            vector: Some(query_vec.clone()),
                            text_query: Some("shard_nine_lex".into()),
                            top_k: 3,
                            filter: Some(unresolved_filter.clone()),
                            fusion: FusionStrategy::Rrf { k: 60 },
                            include_vector: false,
                            include_metadata: true,
                            include_text: true,
                        },
                    )
                    .await
                    .expect("hybrid scatter must succeed with incremental wave pruning");
                assert_eq!(hyb_resp.hits.len(), 3);
                assert!(hyb_resp.hits.iter().all(|h| h.metadata.is_some()));
                assert!(hyb_resp.hits.iter().all(|h| h.text.is_some()));
                assert_eq!(hyb_engine.compact_workspace_budget().reserved_bytes(), 0);

                let (cap_hyb_engine, cap_hyb_api) = build_tight_api(280 * 1024);
                let cap_hyb_native = NativeApi::new(cap_hyb_api);
                let cap_hyb_err = cap_hyb_native
                    .query(
                        &principal,
                        NativeQueryRequest {
                            namespace: NamespaceRef {
                                namespace: "bucket".into(),
                                index: "wave-prune-idx".into(),
                            },
                            mode: NativeQueryMode::Hybrid,
                            vector: Some(query_vec),
                            text_query: Some("shard_nine_lex".into()),
                            top_k: 3,
                            filter: Some(unresolved_filter),
                            fusion: FusionStrategy::Rrf { k: 60 },
                            include_vector: false,
                            include_metadata: true,
                            include_text: true,
                        },
                    )
                    .await
                    .expect_err("tight workspace below surviving Ready docs must fail hybrid");
                assert!(
                    matches!(cap_hyb_err, Error::Capacity(_)),
                    "expected Error::Capacity, got {cap_hyb_err:?}"
                );
                assert_eq!(
                    cap_hyb_engine.compact_workspace_budget().reserved_bytes(),
                    0
                );
            }
            #[cfg(not(feature = "lexical-search"))]
            let _ = (query_vec, unresolved_filter);
        }

        #[tokio::test]
        async fn sharded_stage_b_shared_page_budget_bounds_concurrent_page_reads() {
            let shard_count = 16usize;
            let top_k = 32usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-stage-b-page-budget", shard_count, 32)
                    .await;
            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 64,
                cpu_tasks: 16,
                background_operations: 4,
            };
            let (engine, api) =
                build_cold_reader_api_with_store(&fixture, Arc::clone(&reader_blobs), limits, 32);
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 1.0;

            let body = dispatch_query_vectors(
                &api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "queryVector": { "float32": query_vec },
                    "topK": top_k,
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await;
            let vectors = body["vectors"].as_array().unwrap();
            assert_eq!(vectors.len(), top_k);
            assert!(
                (1..=STAGE_B_SHARED_PAGE_BUDGET)
                    .contains(&reader_blobs.stage_b_max_inflight.load(Ordering::SeqCst)),
                "Stage B inflight out of expected [1, {STAGE_B_SHARED_PAGE_BUDGET}] range"
            );

            let metrics_text =
                String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert!(metrics_text.contains(
                "s3search_sharded_stage_duration_seconds_count{stage=\"stage_b_merge\"} 1"
            ));
            let stage_b_pages_val: u64 = metrics_text
                .lines()
                .find_map(|line| {
                    line.strip_prefix(
                        "s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"} ",
                    )
                    .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .expect("stage_b_pages counter exported");
            assert!(stage_b_pages_val > 0, "expected positive stage_b_pages");
            assert!(metrics_text.contains(
                "s3search_sharded_stage_duration_seconds_count{stage=\"wave_quorum_gap\"}"
            ));
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn sharded_bounded_wave_overlap_dispatches_next_wave_while_straggler_gated() {
            let shard_count = 8usize;
            let top_k = 3usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-overlap-gate", shard_count, 24).await;
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;

            for overlap_enabled in [false, true] {
                let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
                let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                    ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
                )));
                let limits = EngineLimits {
                    operations: 4,
                    cpu_tasks: 8,
                    background_operations: 2,
                };
                let hier_opts = s3v_index::HierarchicalTrainingOptions {
                    target_posting_bytes: 256 * 1024,
                    l0_clusters: 1,
                    l1_per_l0: 1,
                    samples_per_centroid: 16,
                    colocated_max_bytes: None,
                    seed: 7,
                    ..Default::default()
                };
                let engine = Arc::new(
                    Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                        .unwrap()
                        .with_vector_only_checkpoints(true)
                        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                        .with_hierarchical_ivf(hier_opts)
                        .unwrap()
                        .with_centroid_probes(4)
                        .with_rabitq_compact_candidates(Some(24), true)
                        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                        .with_bounded_wave_overlap(overlap_enabled),
                );
                let api = Arc::new(
                    Api::new(
                        engine.clone(),
                        fixture.catalog.clone(),
                        ApiConfig {
                            region: "us-east-1".into(),
                            account_id: "000000000000".into(),
                            writer_owner: "overlap-test".into(),
                        },
                    )
                    .unwrap(),
                );

                // Gate shard 0 in wave 0 and watch wave 1 shards (4..8).
                *reader_blobs.range_gate_shard.lock().unwrap() =
                    Some(fixture.shards[0].index.clone());
                *reader_blobs.wave_watch_prefixes.lock().unwrap() = fixture.shards[4..]
                    .iter()
                    .map(|id| id.index.clone())
                    .collect();

                let gate_entered = reader_blobs.range_gate_entered.notified();
                let wave1_hit = reader_blobs.wave_watch_hit.notified();
                tokio::pin!(gate_entered);
                tokio::pin!(wave1_hit);
                gate_entered.as_mut().enable();
                wave1_hit.as_mut().enable();

                let api_clone = Arc::clone(&api);
                let principal = fixture.principal.clone();
                let qvec = query_vec.clone();
                let query_task = tokio::spawn(async move {
                    dispatch_query_vectors(
                        &api_clone,
                        &principal,
                        serde_json::json!({
                            "vectorBucketName": "bucket",
                            "indexName": "idx",
                            "queryVector": { "float32": qvec },
                            "topK": top_k,
                            "returnDistance": true,
                            "returnMetadata": true
                        }),
                    )
                    .await
                });

                tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
                    .await
                    .expect("wave 0 gated shard must reach range read");

                if overlap_enabled {
                    tokio::time::timeout(std::time::Duration::from_secs(5), wave1_hit)
                        .await
                        .expect("wave 1 must dispatch while wave 0 straggler is gated");
                } else {
                    assert!(
                        tokio::time::timeout(std::time::Duration::from_millis(80), wave1_hit)
                            .await
                            .is_err(),
                        "wave 1 must wait for wave 0 when bounded overlap is disabled"
                    );
                }

                reader_blobs.release_and_clear_range_gate();
                let body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
                    .await
                    .expect("query finishes after releasing gate")
                    .unwrap();
                let vectors = body["vectors"].as_array().unwrap();
                assert_eq!(vectors.len(), top_k);
                assert_eq!(vectors[0]["key"].as_str().unwrap(), "s0-doc-0000");

                let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
                let overlap_events: u64 = prom
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix(
                            "s3search_sharded_stage_events_total{stage=\"wave_overlap\"} ",
                        )
                        .and_then(|v| v.trim().parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                if overlap_enabled {
                    assert!(overlap_events > 0);
                } else {
                    assert_eq!(overlap_events, 0);
                }
            }
        }

        fn stage_event_count(prom: &str, stage: &str) -> u64 {
            let prefix = format!("s3search_sharded_stage_events_total{{stage=\"{stage}\"}} ");
            prom.lines()
                .find_map(|line| {
                    line.strip_prefix(&prefix)
                        .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(0)
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn work_stealing_completes_remaining_shards_while_earlier_shard_gated_and_preserves_results()
         {
            let shard_count = 8usize;
            let top_k = 3usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-work-steal", shard_count, 24).await;
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;

            let build_api = || {
                let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
                let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                    ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
                )));
                let limits = EngineLimits {
                    operations: 4,
                    cpu_tasks: 8,
                    background_operations: 2,
                };
                let hier_opts = s3v_index::HierarchicalTrainingOptions {
                    target_posting_bytes: 256 * 1024,
                    l0_clusters: 1,
                    l1_per_l0: 1,
                    samples_per_centroid: 16,
                    colocated_max_bytes: None,
                    seed: 7,
                    ..Default::default()
                };
                let engine = Arc::new(
                    Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                        .unwrap()
                        .with_vector_only_checkpoints(true)
                        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                        .with_hierarchical_ivf(hier_opts)
                        .unwrap()
                        .with_centroid_probes(4)
                        .with_rabitq_compact_candidates(Some(24), true)
                        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                        .with_bounded_wave_overlap(true),
                );
                let api = Arc::new(
                    Api::new(
                        engine.clone(),
                        fixture.catalog.clone(),
                        ApiConfig {
                            region: "us-east-1".into(),
                            account_id: "000000000000".into(),
                            writer_owner: "work-steal-test".into(),
                        },
                    )
                    .unwrap(),
                );
                (engine, api, reader_blobs)
            };

            // Baseline without fault injection.
            let (_, baseline_api, _) = build_api();
            let baseline = dispatch_query_vectors(
                &baseline_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "queryVector": { "float32": query_vec },
                    "topK": top_k,
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await;

            // Gate shard 0 and watch the last shard (index 7): worker slots must steal shard 7
            // before shard 0 unblocks.
            let (engine, api, reader_blobs) = build_api();
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            *reader_blobs.wave_watch_prefixes.lock().unwrap() =
                vec![fixture.shards[7].index.clone()];

            let gate_entered = reader_blobs.range_gate_entered.notified();
            let tail_shard_hit = reader_blobs.wave_watch_hit.notified();
            tokio::pin!(gate_entered);
            tokio::pin!(tail_shard_hit);
            gate_entered.as_mut().enable();
            tail_shard_hit.as_mut().enable();

            let api_clone = Arc::clone(&api);
            let principal = fixture.principal.clone();
            let qvec = query_vec.clone();
            let query_task = tokio::spawn(async move {
                dispatch_query_vectors(
                    &api_clone,
                    &principal,
                    serde_json::json!({
                        "vectorBucketName": "bucket",
                        "indexName": "idx",
                        "queryVector": { "float32": qvec },
                        "topK": top_k,
                        "returnDistance": true,
                        "returnMetadata": true
                    }),
                )
                .await
            });

            tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
                .await
                .expect("gated shard 0 must enter range read");
            tokio::time::timeout(std::time::Duration::from_secs(5), tail_shard_hit)
                .await
                .expect("work-stealing workers must pull tail shard 7 while shard 0 is gated");

            reader_blobs.release_and_clear_range_gate();
            let stolen_body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
                .await
                .expect("query completes after gate release")
                .unwrap();
            assert_eq!(stolen_body["vectors"], baseline["vectors"]);

            let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert!(
                stage_event_count(&prom, "work_steal") > 0,
                "expected work_steal counter > 0: {prom}"
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn snapshot_pinned_eventual_hedge_cuts_straggler_and_cancels_loser_and_charges_work()
        {
            use crate::admission::{AdmissionClock, AdmissionConfig, LocalAdmission};
            use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
            use crate::catalog::Catalog;
            use crate::policy::{
                AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
            };

            struct FixedZeroClock;
            impl AdmissionClock for FixedZeroClock {
                fn now(&self) -> Duration {
                    Duration::ZERO
                }
            }

            let shard_count = 4usize;
            let top_k = 3usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-hedge-win", shard_count, 24).await;
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;

            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let policy = Arc::new(
                StragglerHedgePolicy::new(StragglerHedgeConfig {
                    enabled: true,
                    min_hedge_delay: Duration::from_millis(20),
                    max_hedge_delay: Duration::from_millis(40),
                    ewma_multiplier_bps: 20_000,
                    ewma_half_life_ms: 2_000,
                    max_hedges_per_request: 1,
                    max_global_inflight_hedges: 4,
                    max_queue_delay: Duration::from_millis(5),
                    min_headroom_pct: 50,
                })
                .with_test_allowed_shard(fixture.shards[0].index.clone()),
            );
            let build_engine = |with_policy: bool| {
                let mut eng =
                    Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                        .unwrap()
                        .with_vector_only_checkpoints(true)
                        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                        .with_hierarchical_ivf(hier_opts)
                        .unwrap()
                        .with_centroid_probes(4)
                        .with_rabitq_compact_candidates(Some(24), true)
                        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
                if with_policy {
                    eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
                }
                Arc::new(eng)
            };
            let engine = build_engine(false);

            let record = fixture
                .catalog
                .get_index(fixture.principal.tenant(), "bucket", "idx")
                .await
                .unwrap();
            let eventual = ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            };
            let (snapshots, _) =
                select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
                    .await
                    .unwrap();
            let targets: Vec<(IndexId, Snapshot)> = record
                .effective_shards()
                .iter()
                .cloned()
                .zip(snapshots)
                .collect();

            // Ungated baseline.
            let mut base_deferred = Vec::new();
            let base_budget = new_request_hedge_budget(&engine, eventual);
            let baseline = probe_vector_snapshots(
                &engine,
                targets.clone(),
                &query_vec,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut base_deferred,
                &base_budget,
            )
            .await
            .unwrap();
            let hedged_engine = build_engine(true);

            // Setup AdmissionPermit to confirm both primary + hedge attempts are charged.
            let proc_id = uuid::Uuid::new_v4().to_string();
            let admission = LocalAdmission::new(
                AdmissionConfig {
                    cell: "hedge_cell".into(),
                    process: proc_id.clone(),
                    tenants: vec![fixture.principal.tenant().to_owned()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(FixedZeroClock),
            )
            .unwrap();
            let attempt = admission
                .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
                .unwrap();
            let mut pol_limits = Limits::development();
            pol_limits.max_concurrency = 4;
            pol_limits.budgets[BudgetClass::Query.index()].burst = 20;
            pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 20;
            admission
                .install(
                    &attempt,
                    AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: fixture.principal.tenant().to_owned(),
                        cell: "hedge_cell".into(),
                        process: proc_id,
                        budget: BudgetClass::Query,
                        epoch: 1,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units: 20,
                        concurrency: 4,
                        policy: EffectivePolicy {
                            tenant: fixture.principal.tenant().to_owned(),
                            revision: 1,
                            tier: TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: TenantStatus::Active,
                            limits: pol_limits,
                            revoked_access_keys: vec![],
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();
            let permit = admission
                .admit_estimated(fixture.principal.tenant(), None, BudgetClass::Query, 2)
                .unwrap();

            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

            let mut hedged_deferred = Vec::new();
            let hedged_budget = new_request_hedge_budget(&hedged_engine, eventual);
            let hedged = tokio::time::timeout(
                Duration::from_secs(3),
                crate::api::ACTIVE_WORK_ACCOUNTING.scope(
                    permit.work_handle(),
                    probe_vector_snapshots(
                        &hedged_engine,
                        targets,
                        &query_vec,
                        top_k,
                        None,
                        eventual,
                        vector_read_deadline(),
                        &mut hedged_deferred,
                        &hedged_budget,
                    ),
                ),
            )
            .await
            .expect("hedged read must finish before gated primary releases")
            .unwrap();

            // Release any waiter and check metrics, results, accounting, and clean loser cancellation.
            reader_blobs.release_and_clear_range_gate();
            assert_eq!(hedged.payloads.len(), baseline.payloads.len());
            for (h, b) in hedged.payloads.iter().zip(baseline.payloads.iter()) {
                assert_eq!(h.search_hit().key, b.search_hit().key);
            }

            let summary = permit.reconcile_actual(2);
            // 2 base + 1 duplicate hedge attempt = 3 units total charged.
            assert_eq!(summary.effective_actual_units, 3);
            assert_eq!(summary.overrun_debited_units, 1);

            let prom =
                String::from_utf8(hedged_engine.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_suppressed_pressure"), 0);

            // Cancelled loser released all engine permits cleanly.
            drop(hedged_deferred);
            drop(base_deferred);
            let pressure = hedged_engine.wave_pressure();
            assert_eq!(pressure.operation_headroom, pressure.max_operations);
            assert_eq!(pressure.cpu_headroom, pressure.cpu_tasks);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn straggler_hedging_suppressed_under_pressure_and_strong_reads_never_hedge() {
            use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
            use crate::catalog::Catalog;

            let shard_count = 4usize;
            let top_k = 3usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-hedge-gates", shard_count, 24).await;
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;

            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let policy = Arc::new(
                StragglerHedgePolicy::new(StragglerHedgeConfig {
                    enabled: true,
                    min_hedge_delay: Duration::from_millis(5),
                    max_hedge_delay: Duration::from_millis(10),
                    ewma_multiplier_bps: 20_000,
                    ewma_half_life_ms: 2_000,
                    max_hedges_per_request: 2,
                    max_global_inflight_hedges: 4,
                    max_queue_delay: Duration::from_millis(5),
                    min_headroom_pct: 50,
                })
                .with_test_allowed_shard(fixture.shards[0].index.clone()),
            );
            let engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_straggler_hedge_policy(Arc::clone(&policy)),
            );

            let record = fixture
                .catalog
                .get_index(fixture.principal.tenant(), "bucket", "idx")
                .await
                .unwrap();
            let eventual = ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            };
            let (ev_snaps, _) =
                select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
                    .await
                    .unwrap();
            let ev_targets: Vec<(IndexId, Snapshot)> = record
                .effective_shards()
                .iter()
                .cloned()
                .zip(ev_snaps)
                .collect();

            // 1. Pressure suppression: hold 5/8 operation permits (< 50% headroom).
            let held_ops: Vec<_> = (0..5).map(|_| engine.admit_operation().unwrap()).collect();
            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            let gate_entered = reader_blobs.range_gate_entered.notified();
            tokio::pin!(gate_entered);
            gate_entered.as_mut().enable();

            let eng1 = Arc::clone(&engine);
            let qv1 = query_vec.clone();
            let task_pressure = tokio::spawn(async move {
                let mut def = Vec::new();
                let budget = new_request_hedge_budget(&eng1, eventual);
                probe_vector_snapshots(
                    &eng1,
                    ev_targets,
                    &qv1,
                    top_k,
                    None,
                    eventual,
                    vector_read_deadline(),
                    &mut def,
                    &budget,
                )
                .await
            });
            tokio::time::timeout(Duration::from_secs(5), gate_entered)
                .await
                .unwrap();
            let pressure_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                let prom_mid =
                    String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
                if stage_event_count(&prom_mid, "hedge_suppressed_pressure") >= 1 {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < pressure_deadline,
                    "timed out waiting for hedge_suppressed_pressure >= 1: {prom_mid}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(
                !task_pressure.is_finished(),
                "under pressure, hedge must not launch to bypass gate"
            );
            reader_blobs.release_and_clear_range_gate();
            let res_pressure = task_pressure.await.unwrap().unwrap();
            assert_eq!(res_pressure.payloads.len(), top_k);
            drop(held_ops);

            let prom_after_pressure =
                String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom_after_pressure, "hedge_launched"), 0);
            assert!(
                stage_event_count(&prom_after_pressure, "hedge_suppressed_pressure") >= 1,
                "expected hedge_suppressed_pressure >= 1: {prom_after_pressure}"
            );

            // 2. Strong reads NEVER hedge even with healthy pressure and gated straggler.
            let (strong_snaps, _) = select_sharded_query_snapshots(
                &engine,
                &fixture.principal,
                &record,
                ReadConsistency::Strong,
            )
            .await
            .unwrap();
            let strong_targets: Vec<(IndexId, Snapshot)> = record
                .effective_shards()
                .iter()
                .cloned()
                .zip(strong_snaps)
                .collect();
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            let gate_entered2 = reader_blobs.range_gate_entered.notified();
            tokio::pin!(gate_entered2);
            gate_entered2.as_mut().enable();

            let eng2 = Arc::clone(&engine);
            let qv2 = query_vec.clone();
            let task_strong = tokio::spawn(async move {
                let mut def = Vec::new();
                let budget = new_request_hedge_budget(&eng2, ReadConsistency::Strong);
                probe_vector_snapshots(
                    &eng2,
                    strong_targets,
                    &qv2,
                    top_k,
                    None,
                    ReadConsistency::Strong,
                    vector_read_deadline(),
                    &mut def,
                    &budget,
                )
                .await
            });
            tokio::time::timeout(Duration::from_secs(5), gate_entered2)
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(25)).await;
            assert!(
                !task_strong.is_finished(),
                "Strong read must never hedge past gate"
            );
            reader_blobs.release_and_clear_range_gate();
            let res_strong = task_strong.await.unwrap().unwrap();
            assert_eq!(res_strong.payloads.len(), top_k);

            // 3. Mutable absence probe / non-snapshot-pinned gate check: never eligible to hedge.
            assert!(!StragglerHedgePolicy::can_hedge_read(
                ReadConsistency::Strong,
                true
            ));
            assert!(!StragglerHedgePolicy::can_hedge_read(eventual, false));

            let prom_final =
                String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom_final, "hedge_launched"), 0);
            assert_eq!(stage_event_count(&prom_final, "hedge_won"), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn h1_bounded_replenishing_scheduler_completes_hundreds_of_shards_while_shard_zero_gated()
         {
            use crate::catalog::Catalog;

            let shard_count = 4usize;
            let total_probed = 200usize;
            let top_k = 3usize;
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let keys = Arc::new(
                LocalKeyManager::new(
                    "tenant-h1-bounded".into(),
                    "kek-h1".into(),
                    SecretKey::new([9; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs =
                Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
            let principal = Principal::local("tenant-h1-bounded".into()).unwrap();
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();

            let dim = 16usize;
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: dim,
                metric: Metric::Euclidean,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Engine::with_limits(
                metadata.clone(),
                blobs,
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 4,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(16), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "h1-idx",
                    &schema,
                    Vec::new(),
                    shard_count,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            let big_text = "t".repeat(20 * 1024);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-h1")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(32) {
                    let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; dim];
                            vector[0] = if row == 0 {
                                0.05 * (s as f32 + 1.0)
                            } else {
                                (row + 10) as f32
                            };
                            let (tag, text) = if row == 0 {
                                ("keep", Some(big_text.clone()))
                            } else {
                                ("drop", None)
                            };
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s}-doc-{row:04}"),
                                    vector,
                                    text,
                                    metadata: BTreeMap::from([
                                        ("tag".into(), serde_json::json!(tag)),
                                        (
                                            "n".into(),
                                            serde_json::json!(if row == 0 { 10 } else { row }),
                                        ),
                                    ]),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("h1-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            let codec = Arc::new(EnvelopeCodec::new(keys));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store).with_encryption(codec),
            )));
            let workspace_limit = 1024 * 1024_u64;
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    reader_blobs.clone(),
                    EngineLimits {
                        operations: 4,
                        cpu_tasks: 4,
                        background_operations: 1,
                    },
                )
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(16), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_compact_workspace_budget(workspace_limit)
                .unwrap()
                .with_bounded_wave_overlap(true),
            );

            let (snaps, _) = select_sharded_query_snapshots(
                &engine,
                &principal,
                &record,
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            )
            .await
            .unwrap();
            let targets: Vec<(IndexId, Snapshot)> = (0..total_probed)
                .map(|i| {
                    let idx = i % shard_count;
                    (shards[idx].clone(), snaps[idx].clone())
                })
                .collect();

            // Gate shard 0 on first entry; remaining 199 targets must complete incrementally
            // within the tight workspace without accumulating unpruned WaveShardResults.
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());
            let gate_entered = reader_blobs.range_gate_entered.notified();
            tokio::pin!(gate_entered);
            gate_entered.as_mut().enable();

            let query_vec = vec![0.0_f32; dim];
            let unresolved_filter = Filter::And {
                filters: vec![
                    Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!("keep"),
                    },
                    Filter::NumericEq {
                        field: "n".into(),
                        value: serde_json::Number::from(10),
                    },
                ],
            };
            let eng_probe = Arc::clone(&engine);
            let qv_probe = query_vec.clone();
            let probe_task = tokio::spawn(async move {
                let mut deferred = Vec::new();
                let budget = new_request_hedge_budget(
                    &eng_probe,
                    ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                );
                let out = probe_vector_snapshots(
                    &eng_probe,
                    targets,
                    &qv_probe,
                    top_k,
                    Some(&unresolved_filter),
                    ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                    vector_read_deadline(),
                    &mut deferred,
                    &budget,
                )
                .await;
                (out, deferred)
            });

            tokio::time::timeout(Duration::from_secs(5), gate_entered)
                .await
                .expect("shard 0 must enter gate");

            let mut peak_reserved = 0usize;
            let wait_start = tokio::time::Instant::now();
            while reader_blobs.stage_a_totals().0 < total_probed {
                peak_reserved =
                    peak_reserved.max(engine.compact_workspace_budget().reserved_bytes());
                assert!(
                    wait_start.elapsed() < Duration::from_secs(10),
                    "remaining shards must make progress while shard 0 is gated; stage_a={:?}",
                    reader_blobs.stage_a_totals()
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            // Wait briefly for in-flight non-gated shards to finish folding while shard 0 stays gated.
            let fold_start = tokio::time::Instant::now();
            while engine.compact_workspace_budget().reserved_bytes() > 256 * 1024 {
                if fold_start.elapsed() > Duration::from_secs(2) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let retained_while_gated = engine.compact_workspace_budget().reserved_bytes();
            assert!(
                retained_while_gated <= (workspace_limit as usize),
                "retained workspace {retained_while_gated} exceeded budget {workspace_limit}"
            );
            assert!(
                peak_reserved <= (workspace_limit as usize),
                "peak workspace {peak_reserved} exceeded budget {workspace_limit}"
            );

            reader_blobs.release_and_clear_range_gate();
            let (probe_res, deferred) = tokio::time::timeout(Duration::from_secs(5), probe_task)
                .await
                .expect("probe completes after gate release")
                .unwrap();
            let outcome = probe_res.expect("bounded scheduler must succeed under tight workspace");
            assert_eq!(outcome.payloads.len(), top_k);
            assert_eq!(outcome.payloads[0].search_hit().key, "s0-doc-0000");
            drop(outcome);
            drop(deferred);
            assert_eq!(engine.compact_workspace_budget().reserved_bytes(), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn m1_mid_query_pressure_spike_throttles_replenishment() {
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let engine = Arc::new(
                Engine::with_limits(
                    Arc::new(MemoryMetadata::new()),
                    Arc::new(ObjectStoreBlob::new(obj_store)),
                    EngineLimits {
                        operations: 8,
                        cpu_tasks: 8,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_bounded_wave_overlap(true),
            );
            let plan = GlobalRerankPlan::new(&engine, 24, 3, false);
            let mut payloads = Vec::new();
            let mut deferred = Vec::new();
            let mut scanned = 0u64;
            let mut raw_hits = 0usize;

            let shard0_entered = Arc::new(Notify::new());
            let shard0_release = Arc::new(Notify::new());
            let batch2_entered = Arc::new(Notify::new());
            let batch2_release = Arc::new(Notify::new());
            let active_count = Arc::new(AtomicUsize::new(0));
            let started_count = Arc::new(AtomicUsize::new(0));
            let max_inflight_after_spike = Arc::new(AtomicUsize::new(0));
            let spike_injected = Arc::new(std::sync::atomic::AtomicBool::new(false));

            let s0_ent = shard0_entered.clone();
            let s0_rel = shard0_release.clone();
            let b2_ent = batch2_entered.clone();
            let b2_rel = batch2_release.clone();
            let act_ref = active_count.clone();
            let start_ref = started_count.clone();
            let max_after_ref = max_inflight_after_spike.clone();
            let spike_ref = spike_injected.clone();

            let targets: Vec<usize> = (0..24).collect();
            let eng_run = Arc::clone(&engine);
            let runner = tokio::spawn(async move {
                run_coordinated_waves(
                    &eng_run,
                    targets,
                    &plan,
                    false,
                    false,
                    &mut payloads,
                    &mut deferred,
                    &mut scanned,
                    &mut raw_hits,
                    None,
                    3,
                    0,
                    move |_, item, _| {
                        let s0_ent = s0_ent.clone();
                        let s0_rel = s0_rel.clone();
                        let b2_ent = b2_ent.clone();
                        let b2_rel = b2_rel.clone();
                        let act = act_ref.clone();
                        let started = start_ref.clone();
                        let max_after = max_after_ref.clone();
                        let spike = spike_ref.clone();
                        async move {
                            started.fetch_add(1, Ordering::SeqCst);
                            let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                            if spike.load(Ordering::SeqCst) {
                                max_after.fetch_max(cur, Ordering::SeqCst);
                            }
                            if item == 0 {
                                let rel = s0_rel.notified();
                                tokio::pin!(rel);
                                rel.as_mut().enable();
                                s0_ent.notify_one();
                                rel.await;
                            } else if (8..15).contains(&item) {
                                let rel = b2_rel.notified();
                                tokio::pin!(rel);
                                rel.as_mut().enable();
                                b2_ent.notify_waiters();
                                rel.await;
                            }
                            act.fetch_sub(1, Ordering::SeqCst);
                            let id = IndexId {
                                tenant: "t".into(),
                                index: format!("s{item}"),
                            };
                            Ok((
                                id,
                                EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                    cursor: 0,
                                    hits: Vec::new(),
                                }),
                                None,
                                0,
                                Duration::from_millis(1),
                            ))
                        }
                        .boxed()
                    },
                )
                .await
            });

            // Wait for shard 0 and overlap shards (8..15) to be concurrently active.
            let s0_wait = shard0_entered.notified();
            tokio::pin!(s0_wait);
            s0_wait.as_mut().enable();
            tokio::time::timeout(Duration::from_secs(2), s0_wait)
                .await
                .unwrap();

            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while active_count.load(Ordering::SeqCst) < 5 {
                assert!(tokio::time::Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(2)).await;
            }

            // Inject mid-query pressure spike: hold 6/8 operation permits and record queue delay.
            let held_ops: Vec<_> = (0..6).map(|_| engine.admit_operation().unwrap()).collect();
            engine.record_permit_wait(Duration::from_millis(50));
            spike_injected.store(true, Ordering::SeqCst);

            // Release overlap batch (8..15): under pressure (admitted width <= 2), scheduler must
            // let active shards drain and throttle replenishment rather than launching up to 8.
            batch2_release.notify_waiters();
            tokio::time::sleep(Duration::from_millis(40)).await;

            assert!(
                active_count.load(Ordering::SeqCst) <= 2,
                "active shards must drain to throttled width <= 2, got {}",
                active_count.load(Ordering::SeqCst)
            );
            assert!(
                started_count.load(Ordering::SeqCst) < 24,
                "replenishment must throttle instead of draining remaining targets under pressure"
            );

            // Clear pressure spike and release shard 0: all remaining targets complete.
            drop(held_ops);
            let _ = engine.admit_operation().unwrap();
            shard0_release.notify_waiters();
            tokio::time::timeout(Duration::from_secs(2), runner)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(started_count.load(Ordering::SeqCst), 24);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn m2_large_worker_pool_propagates_error_immediately_while_worker_zero_gated() {
            struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
            impl Drop for DropFlag {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::SeqCst);
                }
            }

            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let engine = Arc::new(
                Engine::with_limits(
                    Arc::new(MemoryMetadata::new()),
                    Arc::new(ObjectStoreBlob::new(obj_store)),
                    EngineLimits {
                        operations: 32,
                        cpu_tasks: 32,
                        background_operations: 2,
                    },
                )
                .unwrap(),
            );

            // 1. run_work_stealing_fanout with 32+ workers: worker 0 gated forever, worker 31 errors.
            let fanout_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let fanout_dropped_clone = fanout_dropped.clone();
            let fanout_targets: Vec<usize> = (0..36).collect();
            let fanout_res = tokio::time::timeout(
                Duration::from_secs(2),
                run_work_stealing_fanout(&engine, fanout_targets, 32, move |idx, _| {
                    let dropped = fanout_dropped_clone.clone();
                    async move {
                        if idx == 0 {
                            let _guard = DropFlag(dropped);
                            futures::future::pending::<()>().await;
                        } else if idx == 31 {
                            return Err(Error::Dependency("worker 31 immediate failure".into()));
                        }
                        Ok((
                            IndexId {
                                tenant: "t".into(),
                                index: format!("s{idx}"),
                            },
                            EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                cursor: 0,
                                hits: Vec::new(),
                            }),
                            None,
                            0,
                            Duration::from_millis(1),
                        ))
                    }
                    .boxed()
                }),
            )
            .await
            .expect(
                "work-stealing fanout must propagate worker 31 error without waiting on worker 0",
            );
            assert!(matches!(fanout_res, Err(Error::Dependency(_))));
            assert!(
                fanout_dropped.load(Ordering::SeqCst),
                "gated worker 0 future must be dropped promptly on error"
            );

            // 2. run_coordinated_waves with 32+ workers: shard 0 gated forever, shard 31 errors.
            let coord_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let coord_dropped_clone = coord_dropped.clone();
            let plan = GlobalRerankPlan::new(&engine, 36, 3, false);
            let mut payloads = Vec::new();
            let mut deferred = Vec::new();
            let mut scanned = 0u64;
            let mut raw_hits = 0usize;
            let coord_targets: Vec<usize> = (0..36).collect();
            let coord_res = tokio::time::timeout(
                Duration::from_secs(2),
                run_coordinated_waves(
                    &engine,
                    coord_targets,
                    &plan,
                    false,
                    false,
                    &mut payloads,
                    &mut deferred,
                    &mut scanned,
                    &mut raw_hits,
                    None,
                    3,
                    0,
                    move |_, item, _| {
                        let dropped = coord_dropped_clone.clone();
                        async move {
                            if item == 0 {
                                let _guard = DropFlag(dropped);
                                futures::future::pending::<()>().await;
                            } else if item == 31 {
                                return Err(Error::Dependency("shard 31 immediate failure".into()));
                            }
                            Ok((
                                IndexId {
                                    tenant: "t".into(),
                                    index: format!("s{item}"),
                                },
                                EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                    cursor: 0,
                                    hits: Vec::new(),
                                }),
                                None,
                                0,
                                Duration::from_millis(1),
                            ))
                        }
                        .boxed()
                    },
                ),
            )
            .await
            .expect("coordinated waves must propagate shard 31 error without waiting on shard 0");
            assert!(matches!(coord_res, Err(Error::Dependency(_))));
            assert!(
                coord_dropped.load(Ordering::SeqCst),
                "gated shard 0 future must be dropped promptly on error"
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn h2_hedged_shared_cutoff_with_three_plus_shards_matches_unhedged_tie_keys() {
            use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
            use crate::catalog::Catalog;

            let shard_count = 6usize;
            let top_k = 4usize;
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let keys = Arc::new(
                LocalKeyManager::new(
                    "tenant-h2-cutoff-ties".into(),
                    "kek-h2".into(),
                    SecretKey::new([9; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs =
                Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
            let principal = Principal::local("tenant-h2-cutoff-ties".into()).unwrap();
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();

            let dim = 16usize;
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: dim,
                metric: Metric::Euclidean,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Engine::with_limits(
                metadata.clone(),
                blobs,
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 6,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(16), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "h2-idx",
                    &schema,
                    Vec::new(),
                    shard_count,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(128);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-h2")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(32) {
                    let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; dim];
                            // Equal-distance tie across all 6 shards for row == 0.
                            vector[0] = if row == 0 {
                                0.50
                            } else if row == 1 {
                                0.25 + 0.05 * (s as f32)
                            } else {
                                (row + 10) as f32
                            };
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s}-doc-{row:04}"),
                                    vector,
                                    text: None,
                                    metadata: BTreeMap::new(),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("h2-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            let codec = Arc::new(EnvelopeCodec::new(keys));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 3,
                cpu_tasks: 6,
                background_operations: 2,
            };
            let policy = Arc::new(
                StragglerHedgePolicy::new(StragglerHedgeConfig {
                    enabled: true,
                    min_hedge_delay: Duration::from_millis(10),
                    max_hedge_delay: Duration::from_millis(20),
                    ewma_multiplier_bps: 20_000,
                    ewma_half_life_ms: 2_000,
                    max_hedges_per_request: 1,
                    max_global_inflight_hedges: 4,
                    max_queue_delay: Duration::from_millis(5),
                    min_headroom_pct: 50,
                })
                .with_test_allowed_shard(shards[0].index.clone()),
            );
            let build_engine = |with_policy: bool| {
                let mut eng = Engine::with_limits(metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(4), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
                if with_policy {
                    eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
                }
                Arc::new(eng)
            };

            let eventual = ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            };
            let unhedged_engine = build_engine(false);
            let (snapshots, _) =
                select_sharded_query_snapshots(&unhedged_engine, &principal, &record, eventual)
                    .await
                    .unwrap();
            let targets: Vec<(IndexId, Snapshot)> = shards.iter().cloned().zip(snapshots).collect();
            let query_vec = vec![0.0_f32; dim];

            let mut base_deferred = Vec::new();
            let base_budget = new_request_hedge_budget(&unhedged_engine, eventual);
            let baseline = probe_vector_snapshots(
                &unhedged_engine,
                targets.clone(),
                &query_vec,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut base_deferred,
                &base_budget,
            )
            .await
            .unwrap();
            let baseline_keys: Vec<String> = baseline
                .payloads
                .iter()
                .map(|p| p.search_hit().key.clone())
                .collect();

            // Gate BOTH primary and duplicate attempts on shard 0 after candidate submission
            // (Stage A rerank range read happens after GlobalRerankCoordinator::submit_and_wait).
            let hedged_engine = build_engine(true);
            reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
            reader_blobs
                .range_gate_entered_count
                .store(0, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

            let eng_run = Arc::clone(&hedged_engine);
            let qv_run = query_vec.clone();
            let hedged_task = tokio::spawn(async move {
                let mut def = Vec::new();
                let budget = new_request_hedge_budget(&eng_run, eventual);
                probe_vector_snapshots(
                    &eng_run,
                    targets,
                    &qv_run,
                    top_k,
                    None,
                    eventual,
                    vector_read_deadline(),
                    &mut def,
                    &budget,
                )
                .await
            });

            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "both primary and speculative duplicate must enter Stage A gate after submit"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            reader_blobs.release_and_clear_range_gate();

            let hedged = tokio::time::timeout(Duration::from_secs(5), hedged_task)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let hedged_keys: Vec<String> = hedged
                .payloads
                .iter()
                .map(|p| p.search_hit().key.clone())
                .collect();
            assert_eq!(hedged_keys, baseline_keys);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn m8_request_hedge_budget_bounds_total_hedges_across_initial_and_expansion_waves() {
            use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
            use crate::catalog::Catalog;

            let shard_count = 6usize;
            let top_k = 3usize;
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let keys = Arc::new(
                LocalKeyManager::new(
                    "tenant-m8-budget".into(),
                    "kek-m8".into(),
                    SecretKey::new([9; 32]),
                )
                .unwrap(),
            );
            let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let blobs =
                Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
            let principal = Principal::local("tenant-m8-budget".into()).unwrap();
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();

            let dim = 16usize;
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: dim,
                metric: Metric::Euclidean,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let writer_engine = Engine::with_limits(
                metadata.clone(),
                blobs,
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 6,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(16), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

            let record = catalog
                .create_sharded_index(
                    principal.tenant(),
                    "bucket",
                    "m8-idx",
                    &schema,
                    Vec::new(),
                    shard_count,
                )
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(128);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-m8")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(32) {
                    let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; dim];
                            vector[0] = (row + 1) as f32;
                            // Give shard 0 a single match (< top_k=3) so it is not pruned
                            // before Stage A while still triggering filtered expansion.
                            let group_val = if s >= 2 || (s == 0 && row == 0) { 1 } else { 0 };
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s}-doc-{row:04}"),
                                    vector,
                                    text: None,
                                    metadata: BTreeMap::from([(
                                        "group".into(),
                                        serde_json::json!(group_val),
                                    )]),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("m8-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            let codec = Arc::new(EnvelopeCodec::new(keys));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(obj_store).with_encryption(codec),
            )));
            let policy = Arc::new(StragglerHedgePolicy::new(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: Duration::from_millis(10),
                max_hedge_delay: Duration::from_millis(15),
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(5),
                min_headroom_pct: 50,
            }));
            policy.set_test_allowed_shards(Some(vec![
                shards[0].index.clone(),
                shards[2].index.clone(),
            ]));
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    reader_blobs.clone(),
                    EngineLimits {
                        operations: 8,
                        cpu_tasks: 6,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(16), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_straggler_hedge_policy(Arc::clone(&policy)),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "m8-reader".into(),
                    },
                )
                .unwrap(),
            );

            let eventual = ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            };
            let (initial_snaps, snapshot_age_ms) = select_sharded_query_snapshots_for(
                &engine,
                &principal,
                &record,
                eventual,
                Some(&[0, 1]),
            )
            .await
            .unwrap();

            // Gate both primary and duplicate on shard 0 so neither exits Stage A before
            // shard 2 is armed for the expansion wave, deterministically eliminating any race.
            reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
            reader_blobs
                .range_gate_entered_count
                .store(0, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

            let req = NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "m8-idx".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0_f32; dim]),
                text_query: None,
                top_k,
                filter: Some(Filter::NumericEq {
                    field: "group".into(),
                    value: serde_json::Number::from(1),
                }),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            };

            let api_run = Arc::clone(&api);
            let principal_run = principal.clone();
            let rec_run = record.clone();
            let query_task = tokio::spawn(async move {
                execute_native_vector_query_sharded_with_eligibility(
                    &api_run,
                    &principal_run,
                    &rec_run,
                    Some(vec![0, 1]),
                    initial_snaps,
                    eventual,
                    snapshot_age_ms,
                    None,
                    req,
                    Vec::new(),
                    0,
                )
                .await
            });

            // Wait until BOTH primary and duplicate attempts on shard 0 have entered the gate,
            // then arm shard 2 before releasing shard 0 so the expansion gate is guaranteed armed.
            let wait_launch = tokio::time::Instant::now();
            while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
                assert!(
                    wait_launch.elapsed() < Duration::from_secs(5),
                    "timed out waiting for primary + duplicate shard 0 attempts"
                );
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[2].index.clone());
            reader_blobs.release_range_gate();

            // Wait for expansion wave to gate shard 2; confirm budget=1 prevents a 2nd hedge.
            let gate2_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
                let remaining =
                    gate2_deadline.saturating_duration_since(tokio::time::Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "timed out waiting for expansion wave shard 2 gate"
                );
                let gate_entered2 = reader_blobs.range_gate_entered.notified();
                tokio::pin!(gate_entered2);
                gate_entered2.as_mut().enable();
                if reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) >= 3 {
                    break;
                }
                tokio::time::timeout(remaining, gate_entered2)
                    .await
                    .unwrap();
            }
            let m8_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                let prom_mid =
                    String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
                if stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 1 {
                    assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < m8_deadline,
                    "timed out waiting for expansion-wave hedge_budget_exhausted >= 1: {prom_mid}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            reader_blobs.release_and_clear_range_gate();

            let (resp, _, probed) = tokio::time::timeout(Duration::from_secs(5), query_task)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(resp.hits.len(), top_k);
            assert!(probed.len() > 2, "must have expanded past initial shards");
            let prom_final =
                String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(
                stage_event_count(&prom_final, "hedge_launched"),
                1,
                "max_hedges_per_request=1 must bound total hedges across initial + expansion probes"
            );
            assert!(
                stage_event_count(&prom_final, "hedge_budget_exhausted") >= 1,
                "expected expansion-wave hedge_budget_exhausted >= 1: {prom_final}"
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn m9_failed_duplicate_preserves_successful_primary_without_counting_hedge_win() {
            use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
            use crate::catalog::Catalog;

            let shard_count = 4usize;
            let top_k = 3usize;
            let fixture =
                setup_cold_encrypted_sharded_fixture("tenant-m9-dup-fail", shard_count, 24).await;
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;

            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let policy = Arc::new(
                StragglerHedgePolicy::new(StragglerHedgeConfig {
                    enabled: true,
                    min_hedge_delay: Duration::from_millis(10),
                    max_hedge_delay: Duration::from_millis(20),
                    ewma_multiplier_bps: 20_000,
                    ewma_half_life_ms: 2_000,
                    max_hedges_per_request: 1,
                    max_global_inflight_hedges: 4,
                    max_queue_delay: Duration::from_millis(5),
                    min_headroom_pct: 50,
                })
                .with_test_allowed_shard(fixture.shards[0].index.clone()),
            );
            let build_engine = |with_policy: bool| {
                let mut eng =
                    Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                        .unwrap()
                        .with_vector_only_checkpoints(true)
                        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                        .with_hierarchical_ivf(hier_opts)
                        .unwrap()
                        .with_centroid_probes(4)
                        .with_rabitq_compact_candidates(Some(24), true)
                        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
                if with_policy {
                    eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
                }
                Arc::new(eng)
            };
            let base_engine = build_engine(false);
            let engine = build_engine(true);

            let record = fixture
                .catalog
                .get_index(fixture.principal.tenant(), "bucket", "idx")
                .await
                .unwrap();
            let eventual = ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            };
            let (snapshots, _) =
                select_sharded_query_snapshots(&base_engine, &fixture.principal, &record, eventual)
                    .await
                    .unwrap();
            let targets: Vec<(IndexId, Snapshot)> = record
                .effective_shards()
                .iter()
                .cloned()
                .zip(snapshots)
                .collect();

            // Ungated baseline keys.
            let mut base_def = Vec::new();
            let base_budget = new_request_hedge_budget(&base_engine, eventual);
            let baseline = probe_vector_snapshots(
                &base_engine,
                targets.clone(),
                &query_vec,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut base_def,
                &base_budget,
            )
            .await
            .unwrap();
            let baseline_keys: Vec<String> = baseline
                .payloads
                .iter()
                .map(|p| p.search_hit().key.clone())
                .collect();

            // Gate only primary shard 0 and inject failure only on the speculative duplicate,
            // making attempt routing and failure order independent of task scheduling.
            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);
            reader_blobs
                .range_fail_duplicate_only
                .store(true, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            *reader_blobs.range_fail_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            let gate_entered = reader_blobs.range_gate_entered.notified();
            let fail_entered = reader_blobs.range_fail_entered.notified();
            tokio::pin!(gate_entered);
            tokio::pin!(fail_entered);
            gate_entered.as_mut().enable();
            fail_entered.as_mut().enable();

            let eng_run = Arc::clone(&engine);
            let qv_run = query_vec.clone();
            let targets_run = targets.clone();
            let query_task = tokio::spawn(async move {
                let mut def = Vec::new();
                let budget = new_request_hedge_budget(&eng_run, eventual);
                probe_vector_snapshots(
                    &eng_run,
                    targets_run,
                    &qv_run,
                    top_k,
                    None,
                    eventual,
                    vector_read_deadline(),
                    &mut def,
                    &budget,
                )
                .await
            });

            tokio::time::timeout(Duration::from_secs(5), gate_entered)
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), fail_entered)
                .await
                .expect("duplicate attempt must hit injected immediate failure");
            tokio::time::timeout(Duration::from_secs(5), policy.wait_global_inflight_zero())
                .await
                .expect("select loop must process duplicate failure and release hedge slot");
            reader_blobs.release_and_clear_range_gate();

            let res = tokio::time::timeout(Duration::from_secs(5), query_task)
                .await
                .unwrap()
                .unwrap()
                .expect("failed duplicate must fall back to primary and succeed");
            let res_keys: Vec<String> = res
                .payloads
                .iter()
                .map(|p| p.search_hit().key.clone())
                .collect();
            assert_eq!(res_keys, baseline_keys);

            let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_won"), 0);
        }

        struct NativeHttpHedgeZeroClock;

        impl crate::admission::AdmissionClock for NativeHttpHedgeZeroClock {
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn native_http_query_route_executes_straggler_hedge_and_reconciles_extra_work() {
            use crate::admission::{AdmissionConfig, LocalAdmission};
            use crate::api::auth::{BearerCredential, SigV4Verifier};
            use crate::api::{Api, ApiConfig, NativeApi, native_http};
            use crate::config::server::{ConfigResolver, ServerConfig};
            use crate::policy::{
                AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
            };
            use axum::{
                body::{Body, to_bytes},
                http::Request,
            };
            use tower::ServiceExt;

            let shard_count = 4usize;
            let fixture = setup_cold_encrypted_sharded_fixture_named(
                "tenant-http-hedge",
                "http-ns",
                NativeApi::DEFAULT_INDEX_NAME,
                shard_count,
                24,
            )
            .await;

            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 16,
                cpu_tasks: 16,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let server_cfg = ServerConfig::from_json_str(
                r#"{
                    "indexing": {
                        "straggler_hedge": {
                            "enabled": true,
                            "min_hedge_delay_ms": 15,
                            "max_hedge_delay_ms": 30,
                            "ewma_multiplier_bps": 20000,
                            "ewma_half_life_ms": 2000,
                            "max_hedges_per_request": 1,
                            "max_global_inflight_hedges": 4,
                            "max_queue_delay_ms": 5,
                            "min_headroom_pct": 50
                        }
                    }
                }"#,
            )
            .expect("valid server config with straggler_hedge");
            let empty_env = std::collections::BTreeMap::<String, String>::new();
            let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
                .resolve_straggler_hedge_config()
                .expect("resolved straggler hedge config");
            let hedged_engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_straggler_hedge_config(hedge_cfg),
            );
            hedged_engine
                .straggler_hedge_policy()
                .unwrap()
                .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);

            let proc_id = uuid::Uuid::new_v4().to_string();
            let admission = Arc::new(
                LocalAdmission::new(
                    AdmissionConfig {
                        cell: "hedge_http_cell".into(),
                        process: proc_id.clone(),
                        tenants: vec![fixture.principal.tenant().to_owned()],
                        tenant_foreground_concurrency: 4,
                        tenant_maintenance_concurrency: 1,
                        refresh_concurrency: 2,
                        clock_uncertainty: Duration::from_secs(1),
                    },
                    Arc::new(NativeHttpHedgeZeroClock),
                )
                .unwrap(),
            );
            let attempt = admission
                .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
                .unwrap();
            let mut pol_limits = Limits::development();
            pol_limits.max_concurrency = 4;
            pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
            pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
            admission
                .install(
                    &attempt,
                    AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: fixture.principal.tenant().to_owned(),
                        cell: "hedge_http_cell".into(),
                        process: proc_id,
                        budget: BudgetClass::Query,
                        epoch: 1,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units: 100,
                        concurrency: 4,
                        policy: EffectivePolicy {
                            tenant: fixture.principal.tenant().to_owned(),
                            revision: 1,
                            tier: TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: TenantStatus::Active,
                            limits: pol_limits,
                            revoked_access_keys: vec![],
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();

            let api = Arc::new(
                Api::new(
                    hedged_engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "native-http-hedge".into(),
                    },
                )
                .unwrap()
                .with_admission(admission.clone()),
            );
            let tok_secret = "s3s_live_httphedge_secretvalue0001".to_string();
            let verifier = Arc::new(
                SigV4Verifier::for_directory("us-east-1".into())
                    .unwrap()
                    .with_bearer_credentials(vec![BearerCredential::new(
                        "httphedge".into(),
                        tok_secret.clone(),
                        fixture.principal.tenant().to_owned(),
                    )])
                    .unwrap(),
            );
            let router = native_http::router(api.clone(), verifier);

            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;
            let body_json = serde_json::json!({
                "mode": "vector",
                "vector": query_vec,
                "top_k": 3,
                "consistency": "eventual",
                "max_staleness_ms": 5000
            });
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

            let req = Request::builder()
                .method("POST")
                .uri("/v1/namespaces/http-ns/query")
                .header("authorization", format!("Bearer {tok_secret}"))
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
                .unwrap();
            let resp = tokio::time::timeout(Duration::from_secs(5), router.oneshot(req))
                .await
                .expect("native HTTP query with hedged straggler must complete before gate opens")
                .unwrap();
            reader_blobs.release_and_clear_range_gate();

            assert_eq!(resp.status(), 200);
            let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
            let hits = resp_json["hits"].as_array().expect("hits array");
            assert_eq!(hits.len(), 3);
            assert!(
                hits.iter().any(|h| h["key"] == "s0-doc-0000"),
                "expected hedged shard 0 nearest hit s0-doc-0000 in HTTP results: {resp_json}"
            );

            // Base vector query costs 1 unit + 1 duplicate hedge attempt = 2 units total (98 remaining).
            assert_eq!(
                admission
                    .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
                    .unwrap(),
                Some(98)
            );
            assert_eq!(admission.snapshot().unwrap().active_requests, 0);

            let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
            assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
        }

        #[test]
        fn h1_current_thread_scheduler_makes_progress_when_stage_a_done_and_stage_b_gated() {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("current_thread runtime");
                let res = rt.block_on(async {
                    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
                    let engine = Arc::new(
                        Engine::with_limits(
                            Arc::new(MemoryMetadata::new()),
                            Arc::new(ObjectStoreBlob::new(obj_store)),
                            EngineLimits {
                                operations: 4,
                                cpu_tasks: 4,
                                background_operations: 2,
                            },
                        )
                        .unwrap()
                        .with_bounded_wave_overlap(true),
                    );
                    let plan = GlobalRerankPlan::new(&engine, 8, 3, false);
                    let targets: Vec<usize> = (0..8).collect();
                    let stage_a_done = Arc::new(AtomicUsize::new(0));
                    let stage_b_entered = Arc::new(AtomicUsize::new(0));
                    let stage_b_release = Arc::new(tokio::sync::Notify::new());
                    let stage_b_notify = Arc::new(tokio::sync::Notify::new());
                    let completed_shards = Arc::new(AtomicUsize::new(0));

                    let entered_check = Arc::clone(&stage_b_entered);
                    let notify_check = Arc::clone(&stage_b_notify);
                    let release_handle = Arc::clone(&stage_b_release);
                    let releaser = tokio::spawn(async move {
                        while entered_check.load(Ordering::SeqCst) < 4 {
                            notify_check.notified().await;
                        }
                        // Yield once on current_thread so run_coordinated_waves must reach
                        // active_futs.next().await without spinning on wait_quorum_or_done().
                        tokio::task::yield_now().await;
                        release_handle.notify_waiters();
                    });

                    let mut payloads = Vec::new();
                    let mut deferred = Vec::new();
                    let mut scanned = 0u64;
                    let mut raw_hits = 0usize;
                    let sa_ref = &stage_a_done;
                    let sb_entered_ref = &stage_b_entered;
                    let sb_notify_ref = &stage_b_notify;
                    let sb_release_ref = &stage_b_release;
                    let done_ref = &completed_shards;

                    run_coordinated_waves(
                        &engine,
                        targets,
                        &plan,
                        false,
                        false,
                        &mut payloads,
                        &mut deferred,
                        &mut scanned,
                        &mut raw_hits,
                        None,
                        3,
                        0,
                        |slot, item, coord| {
                            async move {
                                // Complete Stage A coordinator submission/exit so pending_count == 0
                                // for the first wave before entering the Stage B gate.
                                s3v_query::snapshot::with_global_rerank_shard(
                                    Arc::clone(&coord),
                                    slot,
                                    async {},
                                )
                                .await;
                                sa_ref.fetch_add(1, Ordering::SeqCst);
                                if item < 4 {
                                    let released = sb_release_ref.notified();
                                    tokio::pin!(released);
                                    released.as_mut().enable();
                                    sb_entered_ref.fetch_add(1, Ordering::SeqCst);
                                    sb_notify_ref.notify_one();
                                    released.await;
                                }
                                done_ref.fetch_add(1, Ordering::SeqCst);
                                Ok((
                                    IndexId {
                                        tenant: "t".into(),
                                        index: format!("s{item}"),
                                    },
                                    EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                        cursor: 0,
                                        hits: Vec::new(),
                                    }),
                                    None,
                                    0,
                                    Duration::from_millis(1),
                                ))
                            }
                            .boxed()
                        },
                    )
                    .await?;
                    releaser.await.expect("releaser joins");
                    assert_eq!(stage_a_done.load(Ordering::SeqCst), 8);
                    assert_eq!(completed_shards.load(Ordering::SeqCst), 8);
                    Ok::<_, Error>(())
                });
                let _ = tx.send(res);
            });
            rx.recv_timeout(Duration::from_secs(5))
                .expect("current_thread scheduler must yield and complete without spinning")
                .expect("coordinated waves succeed");
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn h2_multi_shard_losing_primary_never_contaminates_shared_cutoff() {
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let engine = Arc::new(
                Engine::with_limits(
                    Arc::new(MemoryMetadata::new()),
                    Arc::new(ObjectStoreBlob::new(obj_store)),
                    EngineLimits {
                        operations: 8,
                        cpu_tasks: 8,
                        background_operations: 2,
                    },
                )
                .unwrap(),
            );
            let plan = GlobalRerankPlan::new(&engine, 6, 2, false).with_isolated_wave_cutoff(true);
            let shared = plan.shared_cutoff().expect("shared cutoff enabled");
            let coord = plan.coordinator(3, false);
            assert_eq!(coord.expected_shards(), 3);

            let s0 = IndexId {
                tenant: "t".into(),
                index: "s0".into(),
            };
            let s1 = IndexId {
                tenant: "t".into(),
                index: "s1".into(),
            };
            let s2 = IndexId {
                tenant: "t".into(),
                index: "s2".into(),
            };
            coord.set_slot_shard_id(0, &s0);
            coord.set_slot_shard_id(1, &s1);
            coord.set_slot_shard_id(2, &s2);

            // Multi-shard coordinator finalizes all 3 primary slots; slot 0 has distance 0.05 (seq 111)
            // which would displace all worse entries if primary contaminated shared_cutoff.
            let (ok0, ok1, ok2) = tokio::join!(
                coord.submit_test_candidate(0, 0.05, 111, true),
                coord.submit_test_candidate(1, 0.25, 333, true),
                coord.submit_test_candidate(2, 0.35, 444, true),
            );
            assert!(ok0 && ok1 && ok2);
            assert!(
                shared.snapshot_entries_for_test().is_empty(),
                "coordinator finalization alone must not mutate shared_cutoff"
            );

            // Slot 0 stalls in Stage B and loses to a hedge duplicate returning (0.15, seq=222);
            // slots 1 & 2 win as primaries.
            let dup_iso = shared.snapshot_isolated();
            let dup_coord = plan.coordinator_with_cutoff(1, false, Some(Arc::clone(&dup_iso)));
            dup_coord.set_slot_shard_id(0, &s0);
            assert!(dup_coord.submit_test_candidate(0, 0.15, 222, true).await);

            publish_duplicate_cutoff(Some(shared), Some(&dup_iso));
            publish_primary_cutoff(Some(shared), Some(&(1usize, Arc::clone(&coord))));
            publish_primary_cutoff(Some(shared), Some(&(2usize, Arc::clone(&coord))));

            let entries = shared.snapshot_entries_for_test();
            assert_eq!(entries.len(), 3);
            assert_eq!(entries[0].1, 222);
            assert!((entries[0].0 - 0.15).abs() < 1e-12);
            assert_eq!(entries[1].1, 333);
            assert!((entries[1].0 - 0.25).abs() < 1e-12);
            assert_eq!(entries[2].1, 444);
            assert!((entries[2].0 - 0.35).abs() < 1e-12);
            assert!(
                entries.iter().all(|(_, seq, _)| *seq != 111),
                "losing primary candidate seq=111 must never appear in shared_cutoff: {entries:?}"
            );

            // A failed primary slot in another multi-shard coordinator also leaves shared_cutoff clean.
            let coord_next = plan.coordinator(2, false);
            let s3 = IndexId {
                tenant: "t".into(),
                index: "s3".into(),
            };
            let s4 = IndexId {
                tenant: "t".into(),
                index: "s4".into(),
            };
            coord_next.set_slot_shard_id(0, &s3);
            coord_next.set_slot_shard_id(1, &s4);
            let (next0, next1) = tokio::join!(
                coord_next.submit_test_candidate(0, 0.01, 555, true),
                coord_next.submit_test_candidate(1, 0.50, 666, true),
            );
            assert!(next0 && next1);
            // Slot 0 errors in Stage B before winning -> neither slot 0 nor failed data enters shared.
            assert_eq!(shared.snapshot_entries_for_test(), entries);
        }

        #[tokio::test]
        async fn split_two_shard_width_one_probe_preserves_siblings_and_seeds_followup() {
            use crate::catalog::Catalog;

            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let mem = Arc::new(InMemory::new());
            let blobs = Arc::new(ObjectStoreBlob::new(mem));
            let principal = Principal::local("tenant-split-cutoff".to_owned()).unwrap();
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 11,
                ..Default::default()
            };
            let writer_engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone())
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(4), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Euclidean,
            };
            catalog
                .create_bucket(principal.tenant(), "bucket")
                .await
                .unwrap();
            let record = catalog
                .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 2)
                .await
                .unwrap();
            let shards = record.effective_shards().to_vec();
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            for (s, id) in shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&principal, id, "w-split")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(16) {
                    let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; schema.dimension];
                            // Shard 0 sits close to origin; shard 1 sits far away (> 50.0).
                            vector[0] = if s == 0 {
                                0.01 * (row as f32 + 1.0)
                            } else {
                                50.0 + row as f32
                            };
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s}-doc-{row:04}"),
                                    vector,
                                    text: None,
                                    metadata: BTreeMap::from([(
                                        "row".into(),
                                        serde_json::json!(row),
                                    )]),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(&principal, id, &w, &format!("split-{s}-{start}"), mutations)
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            // cpu_tasks=1 forces the 2-shard initial probe to execute as two width-1 coordinators.
            let reader_hier = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 11,
                ..Default::default()
            };
            let reader = Engine::with_limits(
                metadata,
                blobs,
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 1,
                    background_operations: 1,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(reader_hier)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(None, true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_global_approx_cutoff_enabled(true);
            let snap0 = reader
                .select_list_snapshot(&principal, &shards[0])
                .await
                .unwrap();
            let snap1 = reader
                .select_list_snapshot(&principal, &shards[1])
                .await
                .unwrap();
            let query_vec = vec![0.0_f32; schema.dimension];
            let filter = Filter::Gte {
                field: "row".into(),
                value: serde_json::Number::from(0),
            };
            let shared_cutoff = new_query_shared_cutoff(&reader, 1).expect("cutoff enabled");
            assert!(!shared_cutoff.is_seeded());

            let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
            let budget = std::sync::atomic::AtomicUsize::new(0);
            let mut deferred = Vec::new();
            let collector1 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
            let _pass1 = s3v_query::snapshot::explain::scope(Arc::clone(&collector1), async {
                probe_vector_snapshots_with_owner(
                    &reader,
                    vec![
                        (shards[0].clone(), snap0.clone()),
                        (shards[1].clone(), snap1.clone()),
                    ],
                    &query_vec,
                    1,
                    Some(&filter),
                    ReadConsistency::Strong,
                    deadline,
                    None,
                    &mut deferred,
                    &budget,
                    Some(Arc::clone(&shared_cutoff)),
                )
                .await
            })
            .await
            .unwrap();
            assert!(
                shared_cutoff.is_seeded(),
                "initial 2-shard width-1 probe must seed shared_cutoff"
            );
            let reranked_pass1 = collector1.finish().observed.reranked_rows;
            assert!(
                reranked_pass1 > 128,
                "both width-1 coordinators in initial 2-shard probe must rerank without pruning against shard 0 (got {reranked_pass1})"
            );

            // Follow-up 1-shard probe of far shard 1 reuses the seeded cutoff and prunes it.
            let mut deferred2 = Vec::new();
            let collector2 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
            let pass2 = s3v_query::snapshot::explain::scope(Arc::clone(&collector2), async {
                probe_vector_snapshots_with_owner(
                    &reader,
                    vec![(shards[1].clone(), snap1)],
                    &query_vec,
                    1,
                    Some(&filter),
                    ReadConsistency::Strong,
                    deadline,
                    None,
                    &mut deferred2,
                    &budget,
                    Some(Arc::clone(&shared_cutoff)),
                )
                .await
            })
            .await
            .unwrap();
            assert!(
                pass2.payloads.is_empty(),
                "follow-up probe of far shard 1 must be pruned against seeded shared_cutoff, got {} hits",
                pass2.payloads.len()
            );
            assert_eq!(
                collector2.finish().observed.reranked_rows,
                0,
                "follow-up probe of far shard 1 must be pruned before reranking"
            );
            assert_eq!(
                pass2.effective_raw_hits, 1,
                "pruned follow-up shard must still report proven saturation count"
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn native_http_query_batch_route_enforces_batch_wide_hedge_budget_and_reconciles() {
            use crate::admission::{AdmissionConfig, LocalAdmission};
            use crate::api::auth::{BearerCredential, SigV4Verifier};
            use crate::api::{Api, ApiConfig, NativeApi, native_http};
            use crate::config::server::{ConfigResolver, ServerConfig};
            use crate::policy::{
                AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
            };
            use axum::{
                body::{Body, to_bytes},
                http::Request,
            };
            use tower::ServiceExt;

            let shard_count = 4usize;
            let fixture = setup_cold_encrypted_sharded_fixture_named(
                "tenant-http-batch-hedge",
                "http-batch-ns",
                NativeApi::DEFAULT_INDEX_NAME,
                shard_count,
                24,
            )
            .await;

            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 16,
                cpu_tasks: 16,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let server_cfg = ServerConfig::from_json_str(
                r#"{
                    "indexing": {
                        "straggler_hedge": {
                            "enabled": true,
                            "min_hedge_delay_ms": 200,
                            "max_hedge_delay_ms": 250,
                            "ewma_multiplier_bps": 20000,
                            "ewma_half_life_ms": 2000,
                            "max_hedges_per_request": 1,
                            "max_global_inflight_hedges": 4,
                            "max_queue_delay_ms": 5,
                            "min_headroom_pct": 50
                        }
                    }
                }"#,
            )
            .expect("valid server config with straggler_hedge");
            let empty_env = std::collections::BTreeMap::<String, String>::new();
            let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
                .resolve_straggler_hedge_config()
                .expect("resolved straggler hedge config");
            let hedged_engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_straggler_hedge_config(hedge_cfg),
            );
            hedged_engine
                .straggler_hedge_policy()
                .unwrap()
                .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);

            let proc_id = uuid::Uuid::new_v4().to_string();
            let admission = Arc::new(
                LocalAdmission::new(
                    AdmissionConfig {
                        cell: "hedge_batch_cell".into(),
                        process: proc_id.clone(),
                        tenants: vec![fixture.principal.tenant().to_owned()],
                        tenant_foreground_concurrency: 4,
                        tenant_maintenance_concurrency: 1,
                        refresh_concurrency: 2,
                        clock_uncertainty: Duration::from_secs(1),
                    },
                    Arc::new(NativeHttpHedgeZeroClock),
                )
                .unwrap(),
            );
            let attempt = admission
                .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
                .unwrap();
            let mut pol_limits = Limits::development();
            pol_limits.max_concurrency = 4;
            pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
            pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
            admission
                .install(
                    &attempt,
                    AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: fixture.principal.tenant().to_owned(),
                        cell: "hedge_batch_cell".into(),
                        process: proc_id,
                        budget: BudgetClass::Query,
                        epoch: 1,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units: 100,
                        concurrency: 4,
                        policy: EffectivePolicy {
                            tenant: fixture.principal.tenant().to_owned(),
                            revision: 1,
                            tier: TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: TenantStatus::Active,
                            limits: pol_limits,
                            revoked_access_keys: vec![],
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();

            let api = Arc::new(
                Api::new(
                    hedged_engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "native-http-batch-hedge".into(),
                    },
                )
                .unwrap()
                .with_admission(admission.clone()),
            );
            let tok_secret = "s3s_live_httpbatchhedge_secret01".to_string();
            let verifier = Arc::new(
                SigV4Verifier::for_directory("us-east-1".into())
                    .unwrap()
                    .with_bearer_credentials(vec![BearerCredential::new(
                        "httpbatchhedge".into(),
                        tok_secret.clone(),
                        fixture.principal.tenant().to_owned(),
                    )])
                    .unwrap(),
            );
            let router = native_http::router(api.clone(), verifier);

            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;
            let body_json = serde_json::json!({
                "consistency": "eventual",
                "max_staleness_ms": 5000,
                "queries": [
                    { "mode": "vector", "vector": query_vec, "top_k": 3 },
                    { "mode": "vector", "vector": query_vec, "top_k": 3 },
                    { "mode": "vector", "vector": query_vec, "top_k": 3 }
                ]
            });

            // Gate shard 0 primaries for all 3 batch items so only 1 item acquires the
            // batch-wide max_hedges_per_request=1 budget while the other 2 items wait.
            reader_blobs.range_gate_remaining.store(3, Ordering::SeqCst);
            reader_blobs
                .range_gate_entered_count
                .store(0, Ordering::SeqCst);
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

            let req = Request::builder()
                .method("POST")
                .uri("/v1/namespaces/http-batch-ns/queries")
                .header("authorization", format!("Bearer {tok_secret}"))
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
                .unwrap();
            let batch_task = tokio::spawn(async move { router.oneshot(req).await });

            let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
                assert!(
                    tokio::time::Instant::now() < wait_deadline,
                    "all 3 batch item primaries must enter shard 0 gate"
                );
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            // Wait deterministically until the single batch-wide hedge duplicate launches and wins,
            // AND both remaining gated items hit BudgetExhausted before releasing primaries.
            let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                let prom_mid = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
                if stage_event_count(&prom_mid, "hedge_won") >= 1
                    && stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 2
                {
                    assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < hedge_deadline,
                    "expected 1 batch-wide hedge win and 2 budget_exhausted observations: {prom_mid}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(
                !batch_task.is_finished(),
                "batch must wait on remaining gated items once batch-wide hedge budget=1 is spent"
            );
            reader_blobs.release_and_clear_range_gate();

            let resp = tokio::time::timeout(Duration::from_secs(5), batch_task)
                .await
                .expect("HTTP batch query finishes once gated primaries release")
                .unwrap()
                .unwrap();
            assert_eq!(resp.status(), 200);
            let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
            let results = resp_json["results"].as_array().expect("results array");
            assert_eq!(results.len(), 3);
            for item_res in results {
                let hits = item_res["hits"].as_array().expect("hits array");
                assert_eq!(hits.len(), 3);
                assert!(hits.iter().any(|h| h["key"] == "s0-doc-0000"));
            }

            // 3 base batch query units + 1 batch-wide duplicate hedge attempt = 4 units (96 remaining).
            assert_eq!(
                admission
                    .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
                    .unwrap(),
                Some(96)
            );
            assert_eq!(admission.snapshot().unwrap().active_requests, 0);

            let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
            assert_eq!(stage_event_count(&prom, "hedge_budget_exhausted"), 2);
            assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn native_query_batch_catalog_refresh_retry_shares_hedge_budget() {
            use crate::api::native::{
                NamespaceRef, NativeApi, NativeQueryBatchItem, NativeQueryMode, NativeQueryRequest,
            };
            use crate::catalog::Catalog;
            use crate::config::server::{ConfigResolver, ServerConfig};
            use crate::text::FusionStrategy;

            let fixture = setup_cold_encrypted_sharded_fixture_named(
                "tenant-hedge-retry",
                "retry-bkt",
                "idx",
                2,
                24,
            )
            .await;

            let hedge_json = r#"{
                "indexing": {
                    "straggler_hedge": {
                        "enabled": true,
                        "min_hedge_delay_ms": 15,
                        "max_hedge_delay_ms": 30,
                        "ewma_multiplier_bps": 20000,
                        "ewma_half_life_ms": 2000,
                        "max_hedges_per_request": 1,
                        "max_global_inflight_hedges": 4,
                        "max_queue_delay_ms": 5,
                        "min_headroom_pct": 50
                    }
                }
            }"#;
            let cfg = ServerConfig::from_json_str(hedge_json).unwrap();
            let empty_env = std::collections::BTreeMap::<String, String>::new();
            let hedge_cfg = ConfigResolver::new(Some(&cfg), &empty_env)
                .resolve_straggler_hedge_config()
                .unwrap();

            let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let reader_engine = Arc::new(
                Engine::with_limits(
                    fixture.metadata.clone(),
                    reader_blobs.clone(),
                    EngineLimits::default(),
                )
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_straggler_hedge_config(hedge_cfg),
            );
            let reader_api = Arc::new(
                Api::new(
                    reader_engine,
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "api-hedge-retry".into(),
                    },
                )
                .unwrap(),
            );
            let native = Arc::new(NativeApi::new(reader_api.clone()));
            let ns_ref = NamespaceRef {
                namespace: "retry-bkt".into(),
                index: "idx".into(),
            };
            let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
            query_vec[0] = 0.01;
            let base_req = NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k: 3,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            };

            // Warm read-index cache via a Lexical miss (`from_cache == true` on next batch query)
            // without polluting the vector/rerank cache on `old_shards`.
            let _warm = native
                .query(
                    &fixture.principal,
                    NativeQueryRequest {
                        namespace: ns_ref.clone(),
                        mode: NativeQueryMode::Lexical,
                        vector: None,
                        text_query: Some("warm-cache-miss-token".into()),
                        top_k: 1,
                        filter: None,
                        fusion: FusionStrategy::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            let old_shards = fixture.shards.clone();

            // Gate `old_shards[0]` Stage A primary (`range_gate_shard`) so it spends the single
            // batch hedge (`hedge_launched == 1, hedge_won == 1`), while holding `old_shards[1]`
            // at its Stage B 8-byte offset read (`stage_b_gate_key`).
            reader_blobs
                .range_gate_primary_only
                .store(true, Ordering::SeqCst);
            reader_api
                .engine
                .straggler_hedge_policy()
                .unwrap()
                .set_test_allowed_shards(Some(vec![old_shards[0].index.clone()]));
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(old_shards[0].index.clone());
            reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
            *reader_blobs.stage_b_gate_key.lock().unwrap() = Some(old_shards[1].index.clone());
            let stage_b_hit = reader_blobs.stage_b_entered.notified();
            tokio::pin!(stage_b_hit);
            stage_b_hit.as_mut().enable();

            let native_clone = Arc::clone(&native);
            let principal = fixture.principal.clone();
            let item = NativeQueryBatchItem {
                request: base_req,
                text_fields: None,
                facets: Vec::new(),
            };
            let ns_clone = ns_ref.clone();
            let batch_task = tokio::spawn(async move {
                native_clone
                    .query_batch(
                        &principal,
                        &ns_clone,
                        vec![item],
                        ReadConsistency::Eventual {
                            max_staleness_ms: 5_000,
                        },
                    )
                    .await
            });

            let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                let prom_mid =
                    String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
                if stage_event_count(&prom_mid, "hedge_won") >= 1 {
                    assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                    break;
                }
                if batch_task.is_finished() {
                    let outcome = batch_task.await.unwrap();
                    panic!(
                        "batch_task finished unexpectedly before hedge won: outcome={outcome:?}\n{prom_mid}"
                    );
                }
                assert!(
                    tokio::time::Instant::now() < hedge_deadline,
                    "expected attempt 1 hedge to launch and win: {prom_mid}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            tokio::time::timeout(Duration::from_secs(5), stage_b_hit)
                .await
                .expect("old_shards[1] must enter Stage B gate");

            // While `old_shards[1]` is paused, replace `"retry-bkt"/"idx"` in the catalog and seed
            // + checkpoint `new_shards` so `refresh_read_index` resolves the new shards.
            fixture
                .catalog
                .delete_index(fixture.principal.tenant(), "retry-bkt", "idx")
                .await
                .unwrap();
            let new_record = fixture
                .catalog
                .create_sharded_index(
                    fixture.principal.tenant(),
                    "retry-bkt",
                    "idx",
                    &fixture.schema,
                    Vec::new(),
                    2,
                )
                .await
                .unwrap();
            let new_shards = new_record.effective_shards().to_vec();
            let writer_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let writer_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(writer_codec),
            )));
            let writer_engine = Arc::new(
                Engine::new(fixture.metadata.clone(), writer_blobs)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
            );
            let total_docs = s3v_index::MIN_RECORDS.max(256);
            for (s, id) in new_shards.iter().enumerate() {
                let w = writer_engine
                    .claim_writer(&fixture.principal, id, "w-fresh")
                    .await
                    .unwrap();
                for start in (0..total_docs).step_by(16) {
                    let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                        .map(|row| {
                            let mut vector = vec![0.0_f32; fixture.schema.dimension];
                            vector[0] = if row == 0 {
                                0.05 * (s as f32 + 1.0)
                            } else {
                                (row + 1) as f32
                            };
                            vector[1] = (row % 7) as f32;
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("fresh-s{s}-doc-{row:04}"),
                                    vector,
                                    text: None,
                                    metadata: BTreeMap::from([(
                                        "pad".into(),
                                        serde_json::json!("p".repeat(320)),
                                    )]),
                                },
                            }
                        })
                        .collect();
                    writer_engine
                        .apply(
                            &fixture.principal,
                            id,
                            &w,
                            &format!("fresh-{s}-{start}"),
                            mutations,
                        )
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&fixture.principal, id, &w, 0)
                    .await
                    .unwrap();
            }

            // Now arm `old_shards[1]` to fail with NotFound on its subsequent Stage B metadata read
            // (triggering `refresh_read_index`), and arm `new_shards[0]` slow gate for Attempt 2.
            reader_blobs.release_and_clear_range_gate();
            reader_api
                .engine
                .straggler_hedge_policy()
                .unwrap()
                .set_test_allowed_shards(Some(vec![new_shards[0].index.clone()]));
            *reader_blobs.range_not_found_shard.lock().unwrap() = Some(old_shards[1].index.clone());
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(new_shards[0].index.clone());
            reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
            reader_blobs.stage_b_release.notify_waiters();

            let retry_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                let prom_retry =
                    String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
                if stage_event_count(&prom_retry, "hedge_budget_exhausted") >= 1 {
                    assert_eq!(stage_event_count(&prom_retry, "hedge_launched"), 1);
                    reader_blobs.release_and_clear_range_gate();
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < retry_deadline,
                    "expected catalog-refresh retry attempt 2 to hit hedge_budget_exhausted: {prom_retry}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }

            let batch_res = tokio::time::timeout(Duration::from_secs(5), batch_task)
                .await
                .expect("catalog-refresh retry completes")
                .unwrap()
                .unwrap();
            assert_eq!(batch_res.results.len(), 1);
            assert!(
                batch_res.results[0]
                    .hits
                    .iter()
                    .any(|h| h.key.starts_with("fresh-s")),
                "retry must return docs from refreshed index: {:?}",
                batch_res.results[0].hits
            );
            let prom_end =
                String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
            assert_eq!(
                stage_event_count(&prom_end, "hedge_launched"),
                1,
                "catalog-refresh retry must share the same batch hedge budget (expected 1 launch total): {prom_end}"
            );
            assert_eq!(stage_event_count(&prom_end, "hedge_budget_exhausted"), 1);
        }

        #[tokio::test]
        async fn fenced_sharded_entrypoints_reload_authoritative_record_after_cache_eviction() {
            use crate::{
                api::ApiConfig,
                catalog::ObjectCatalog,
                metadata::object::ObjectMetadata,
                model::{Document, FORMAT_VERSION, IndexSchema, Metric},
                storage::ObjectStoreBlob,
            };
            use object_store::memory::InMemory;
            use s3v_catalog::Catalog;
            use s3v_format::ShardRouting;

            let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let metadata = Arc::new(ObjectMetadata::new(store.clone(), "h1-unit", None).unwrap());
            let catalog = Arc::new(
                ObjectCatalog::new(store.clone(), "h1-unit", None, metadata.clone()).unwrap(),
            );
            let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
            let engine = Arc::new(Engine::new(metadata, blobs));
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "h1-test-writer".into(),
                    },
                )
                .unwrap(),
            );
            let principal = Principal::local("tenant-h1-unit".into()).unwrap();
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            catalog
                .create_bucket(principal.tenant(), "bkt")
                .await
                .unwrap();
            let v1 = catalog
                .create_sharded_index_with_virtual_partitions(
                    principal.tenant(),
                    "bkt",
                    "idx",
                    &schema,
                    Vec::new(),
                    4,
                    32,
                    ShardRouting::KeyHash,
                )
                .await
                .unwrap();
            let plan = v1
                .virtual_partition_map
                .as_ref()
                .unwrap()
                .plan_expand(8)
                .unwrap();
            let staged = catalog
                .prepare_index_rebalance(principal.tenant(), "bkt", "idx", 1, "h1-tok", &plan)
                .await
                .unwrap();
            let cutover = catalog
                .begin_index_rebalance_cutover(
                    principal.tenant(),
                    "bkt",
                    "idx",
                    1,
                    "h1-tok",
                    staged.pending.executor_epoch,
                )
                .await
                .unwrap();
            let v2 = catalog
                .commit_index_rebalance(
                    principal.tenant(),
                    "bkt",
                    "idx",
                    1,
                    "h1-tok",
                    cutover.executor_epoch,
                )
                .await
                .unwrap();

            // Evict both index_cache and fence.authoritative before calling fenced entrypoints with stale v1.
            api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
            api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");

            let moved_key = (0..500usize)
                .map(|i| format!("h1-key-{i:04}"))
                .find(|k| v1.shard_for_key(k) != v2.shard_for_key(k))
                .expect("expected key whose owner changed in 4 -> 8 expansion");
            let old_shard_idx = v1.shard_for_key(&moved_key);
            let new_shard_idx = v2.shard_for_key(&moved_key);
            let doc = Document {
                key: moved_key.clone(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            };

            write_mutations_sharded(
                &api,
                &principal,
                &v1,
                "h1-client-write-1",
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
                false,
                true,
            )
            .await
            .unwrap();

            let old_snap = engine
                .read(&principal, &v1.shard_ids[old_shard_idx])
                .await
                .unwrap();
            assert!(
                !old_snap.records.contains_key(&moved_key),
                "write with stale v1 snapshot after eviction must NOT land on old shard {old_shard_idx}"
            );
            let new_snap = engine
                .read(&principal, &v2.shard_ids[new_shard_idx])
                .await
                .unwrap();
            assert!(
                new_snap.records.contains_key(&moved_key),
                "write with stale v1 snapshot after eviction must reload v2 and land on new shard {new_shard_idx}"
            );

            // Repeat eviction and pass stale v1 to get_vectors_sharded.
            api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
            api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");
            let mut stage = VectorReadStage::default();
            let got = get_vectors_sharded(
                &api,
                &principal,
                &v1,
                std::slice::from_ref(&moved_key),
                &mut stage,
            )
            .await
            .unwrap();
            assert_eq!(got.get(&moved_key).map(|v| &v.document), Some(&doc));
        }

        #[test]
        fn m_01_logical_idempotency_receipt_enforces_attempt_and_size_bounds() {
            let mk_attempt = |version: u64, key_len: usize| LogicalIdempotencyAttempt {
                map_version: version,
                chunks: vec![LogicalIdempotencyChunk {
                    shard_id: IndexId {
                        tenant: "t".into(),
                        index: "shard-0".into(),
                    },
                    write_id: format!("w-{version}"),
                    digest: "00".repeat(32),
                    keys: vec!["k".repeat(key_len)],
                }],
            };

            let at_limit = LogicalIdempotencyReceipt {
                digest: "11".repeat(32),
                completed: false,
                attempts: (1..=MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64)
                    .map(|v| mk_attempt(v, 8))
                    .collect(),
            };
            let encoded = encode_logical_receipt(&at_limit).expect("at-limit receipt encodes");
            let decoded = decode_logical_receipt(&encoded).expect("at-limit receipt decodes");
            assert_eq!(decoded.attempts.len(), MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS);

            let too_many_attempts = LogicalIdempotencyReceipt {
                digest: "11".repeat(32),
                completed: false,
                attempts: (1..=(MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64 + 1))
                    .map(|v| mk_attempt(v, 4))
                    .collect(),
            };
            assert!(matches!(
                encode_logical_receipt(&too_many_attempts),
                Err(Error::Invalid(_))
            ));
            let too_many_raw = serde_json::to_vec(&too_many_attempts).unwrap();
            assert!(matches!(
                decode_logical_receipt(&too_many_raw),
                Err(Error::Corrupt(_))
            ));

            let oversized = LogicalIdempotencyReceipt {
                digest: "11".repeat(32),
                completed: false,
                attempts: vec![mk_attempt(1, MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES)],
            };
            assert!(matches!(
                encode_logical_receipt(&oversized),
                Err(Error::Invalid(_))
            ));
            let oversized_raw = vec![b'{'; MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES + 1];
            assert!(matches!(
                decode_logical_receipt(&oversized_raw),
                Err(Error::Corrupt(_))
            ));

            use std::io::Write;
            let mut bounded = BoundedVecWriter {
                buf: Vec::new(),
                max_bytes: 16,
            };
            bounded.write_all(b"0123456789abcdef").unwrap();
            let err = bounded.write_all(b"x").unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
            assert_eq!(bounded.buf.len(), 16);
        }

        #[tokio::test]
        async fn m_02_write_fenced_engine_preserves_capacity_error_direct_and_queued() {
            use crate::{
                api::ApiConfig,
                catalog::ObjectCatalog,
                engine::EngineLimits,
                metadata::object::ObjectMetadata,
                model::{Document, FORMAT_VERSION, IndexSchema, Metric},
                storage::ObjectStoreBlob,
            };
            use object_store::memory::InMemory;
            use s3v_catalog::Catalog;
            use std::time::Duration;

            let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let metadata = Arc::new(ObjectMetadata::new(store.clone(), "m02-unit", None).unwrap());
            let catalog = Arc::new(
                ObjectCatalog::new(store.clone(), "m02-unit", None, metadata.clone()).unwrap(),
            );
            let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    blobs,
                    EngineLimits {
                        operations: 1,
                        cpu_tasks: 1,
                        background_operations: 1,
                    },
                )
                .unwrap(),
            );
            let principal = Principal::local("tenant-m02-unit".into()).unwrap();
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            catalog
                .create_bucket(principal.tenant(), "bkt")
                .await
                .unwrap();
            let rec = catalog
                .create_index(principal.tenant(), "bkt", "idx", &schema)
                .await
                .unwrap();

            let doc = Document {
                key: "k-m02".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            };
            let make_cfg = || ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "m02-writer".into(),
            };
            let direct_api =
                Arc::new(Api::new(engine.clone(), catalog.clone(), make_cfg()).unwrap());
            let queued_api = Arc::new(
                Api::new(engine.clone(), catalog, make_cfg())
                    .unwrap()
                    .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
            );

            // Hold the sole Engine::operations permit so commit_mutations_inner returns Error::Capacity.
            let _permit = engine.admit().unwrap();
            let direct_err = direct_api
                .write_fenced_engine(
                    &principal,
                    &rec.id,
                    "m02-direct",
                    vec![Mutation::Upsert {
                        document: doc.clone(),
                    }],
                    Some(64),
                    false,
                    None,
                    None,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(direct_err, Error::Capacity(_)),
                "direct write_fenced_engine must preserve Error::Capacity, got {direct_err:?}"
            );

            let queued_err = queued_api
                .write_fenced_engine(
                    &principal,
                    &rec.id,
                    "m02-queued",
                    vec![Mutation::Upsert { document: doc }],
                    Some(64),
                    false,
                    None,
                    None,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(queued_err, Error::Capacity(_)),
                "queued write_fenced_engine must preserve Error::Capacity, got {queued_err:?}"
            );
        }

        #[tokio::test]
        async fn m6_02_sharded_list_vectors_retained_page_capacity_returns_429_with_metrics_and_recovers()
         {
            use crate::{
                catalog::{Catalog, ObjectCatalog},
                metadata::object::ObjectMetadata,
            };
            use serde_json::json;

            let store = Arc::new(InMemory::new());
            let meta = Arc::new(ObjectMetadata::new(store.clone(), "m6-02", None).unwrap());
            let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
            let catalog = Arc::new(
                ObjectCatalog::new(store, "m6-02", None, meta.clone())
                    .unwrap()
                    .with_bucket_pool(vec!["p0".into(), "p1".into()]),
            );
            let engine = Arc::new(
                Engine::new(meta, blobs)
                    .with_decoded_wal_batch_budget(64 * 1024)
                    .unwrap(),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "m602-writer".into(),
                    },
                )
                .unwrap(),
            );
            let native = NativeApi::new(api.clone());
            let principal = Principal::local("tenant-m6-02".into()).unwrap();
            catalog
                .create_bucket(principal.tenant(), "bkt")
                .await
                .unwrap();
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            let ns = crate::api::native::NamespaceRef {
                namespace: "bkt".into(),
                index: "idx".into(),
            };
            let sharded = native
                .create_namespace_with_virtual_partitions(
                    &principal,
                    &ns,
                    &schema,
                    vec!["blob".to_string()],
                    2,
                    16,
                    s3v_format::ShardRouting::KeyHash,
                )
                .await
                .unwrap();

            // `document_charge` applies an 8x metadata multiplier: 1.3 KiB metadata ≈ 10.8 KiB charge.
            // 3 docs on shard 0 (~32.5 KiB retained) + 1 on shard 1 (~10.9 KiB) fit inside 64 KiB solo,
            // while holding shard 0's 3-doc page (~32.5 KiB) leaves ~31.5 KiB and rejects ListVectors (429).
            let shard0_keys: Vec<String> = (0..1000usize)
                .map(|i| format!("m602-k-{i:04}"))
                .filter(|k| sharded.shard_for_key(k) == 0)
                .take(3)
                .collect();
            let shard1_keys: Vec<String> = (0..1000usize)
                .map(|i| format!("m602-k-{i:04}"))
                .filter(|k| sharded.shard_for_key(k) == 1)
                .take(1)
                .collect();
            let large_pad = "x".repeat(1300);
            let mut vectors = Vec::new();
            for key in shard0_keys.iter().chain(shard1_keys.iter()) {
                vectors.push(json!({
                    "key": key,
                    "data": { "float32": [1.0, 0.0, 0.0, 0.0] },
                    "metadata": { "blob": large_pad },
                }));
            }
            let put_body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt",
                "indexName": "idx",
                "vectors": vectors,
            }))
            .unwrap();
            let put_resp = api
                .dispatch_authenticated(&principal, "m602-seed", "PutVectors", &put_body, None)
                .await;
            assert_eq!(
                put_resp.status, 200,
                "seed PutVectors failed: {}",
                put_resp.body
            );

            // Hold shard 0's retained page (~32.5 KiB of the 64 KiB budget) alive across ListVectors.
            let cut = engine
                .select_list_snapshot(&principal, &sharded.shard_ids[0])
                .await
                .unwrap();
            let held_page = engine
                .read_vector_page(&principal, &sharded.shard_ids[0], &cut, "", 3)
                .await
                .unwrap();
            assert_eq!(held_page.len(), 3);

            let list_body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt",
                "indexName": "idx",
                "maxResults": 10,
                "returnMetadata": true,
            }))
            .unwrap();
            let rejected = api
                .dispatch_authenticated(&principal, "m602-list-1", "ListVectors", &list_body, None)
                .await;
            assert_eq!(
                rejected.status, 429,
                "sharded ListVectors under retained-page capacity exhaustion must return 429: status={} error={:?} body={}",
                rejected.status, rejected.error_code, rejected.body
            );
            assert_eq!(rejected.error_code, Some("TooManyRequestsException"));

            let metrics_text = engine.metrics().render_prometheus_text().unwrap();
            let metric_at_least_one = |prefix: &str| {
                metrics_text.lines().any(|line| {
                    line.strip_prefix(prefix)
                        .and_then(|rest| rest.trim().parse::<f64>().ok())
                        .is_some_and(|val| val >= 1.0)
                })
            };
            assert!(
                metric_at_least_one(
                    "s3search_operations_total{operation=\"read\",outcome=\"capacity\"}"
                ),
                "expected read capacity outcome metric >= 1: {metrics_text}"
            );
            assert!(
                metric_at_least_one(
                    "s3search_decoded_wal_batch_reservations_total{outcome=\"rejected\"}"
                ),
                "expected rejected WAL batch reservation metric >= 1: {metrics_text}"
            );

            // Releasing the held page restores headroom so retrying ListVectors succeeds.
            drop(held_page);
            let retry = api
                .dispatch_authenticated(&principal, "m602-list-2", "ListVectors", &list_body, None)
                .await;
            assert_eq!(
                retry.status, 200,
                "ListVectors retry after releasing page must succeed: status={} body={}",
                retry.status, retry.body
            );
            let listed_keys: Vec<&str> = retry.body["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap())
                .collect();
            assert_eq!(listed_keys.len(), 4);
        }

        #[test]
        fn wave_overlap_healthy_checks_workspace_and_hydration_thresholds() {
            use s3v_query::snapshot::ColdHydrationPressure;
            let base = crate::api::wave_policy::WavePressure {
                operation_headroom: 16,
                max_operations: 16,
                cpu_headroom: 16,
                cpu_tasks: 16,
                workspace_headroom_bytes: 1_000,
                workspace_limit_bytes: 1_000,
                pool_used_bytes: 0,
                pool_limit_bytes: 1_000,
                hydration: ColdHydrationPressure::default(),
                queue_delay: Duration::ZERO,
            };
            for (name, limit, headroom, expected) in [
                ("unbounded_workspace", 0usize, 0usize, true),
                ("below_25_pct", 1_000, 249, false),
                ("at_25_pct", 1_000, 250, true),
                ("between_25_and_50_pct", 1_000, 300, true),
                ("at_50_pct", 1_000, 500, true),
                ("full_headroom", 1_000, 1_000, true),
            ] {
                let mut pressure = base;
                pressure.workspace_limit_bytes = limit;
                pressure.workspace_headroom_bytes = headroom;
                assert_eq!(
                    super::super::is_wave_overlap_healthy(pressure),
                    expected,
                    "workspace case={name}"
                );
            }
            for (name, hydration, expected) in [
                ("default_unbounded", ColdHydrationPressure::default(), true),
                (
                    "healthy_hydration",
                    ColdHydrationPressure {
                        leader_headroom: 2,
                        leader_limit: 8,
                        metadata_headroom: 2,
                        metadata_limit: 8,
                        non_metadata_bytes_used: 74,
                        non_metadata_bytes_limit: 100,
                        total_bytes_used: 74,
                        total_bytes_limit: 100,
                        active_waiters: 0,
                    },
                    true,
                ),
                (
                    "active_waiter",
                    ColdHydrationPressure {
                        leader_headroom: 8,
                        leader_limit: 8,
                        active_waiters: 1,
                        ..Default::default()
                    },
                    false,
                ),
                (
                    "leader_below_25_pct",
                    ColdHydrationPressure {
                        leader_headroom: 24,
                        leader_limit: 100,
                        ..Default::default()
                    },
                    false,
                ),
                (
                    "metadata_below_25_pct",
                    ColdHydrationPressure {
                        metadata_headroom: 24,
                        metadata_limit: 100,
                        ..Default::default()
                    },
                    false,
                ),
                (
                    "non_metadata_bytes_at_75_pct",
                    ColdHydrationPressure {
                        non_metadata_bytes_used: 75,
                        non_metadata_bytes_limit: 100,
                        ..Default::default()
                    },
                    false,
                ),
                (
                    "total_bytes_at_75_pct",
                    ColdHydrationPressure {
                        total_bytes_used: 75,
                        total_bytes_limit: 100,
                        ..Default::default()
                    },
                    false,
                ),
            ] {
                let mut pressure = base;
                pressure.hydration = hydration;
                assert_eq!(
                    super::super::is_wave_overlap_healthy(pressure),
                    expected,
                    "hydration case={name}"
                );
            }
        }

        #[tokio::test]
        async fn filtered_expansion_planner_reuses_loaded_global_tree_without_cache_fetch() {
            use crate::{
                checkpoint::{
                    GlobalReadTreeManifest, LoadedGlobalReadTree,
                    global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
                },
                model::Metric,
            };

            let metadata = Arc::new(MemoryMetadata::default());
            let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
            let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
            let engine = Arc::new(Engine::new(metadata, blobs));
            let api = Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "tree-reuse-test".into(),
                },
            )
            .expect("api init");
            let shards: Vec<IndexId> = (0..4)
                .map(|i| IndexId {
                    tenant: "t-reuse".into(),
                    index: format!("s{i}"),
                })
                .collect();
            let record = IndexRecord {
                bucket: "bucket".into(),
                name: "logical".into(),
                id: shards[0].clone(),
                shard_ids: shards.clone(),
                shard_buckets: Vec::new(),
                shard_routing: Default::default(),
                virtual_partition_map: None,
                write_fence_epoch: 0,
                last_committed_rebalance: None,
                schema: IndexSchema {
                    version: crate::model::FORMAT_VERSION,
                    dimension: 4,
                    metric: Metric::Cosine,
                },
                created_at_ms: 1,
                non_filterable_metadata_keys: Vec::new(),
                tags: BTreeMap::new(),
            };
            let centers = vec![
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.8, 0.6, 0.0, 0.0],
                vec![0.95, 0.31, 0.0, 0.0],
            ];
            let tree = LoadedGlobalReadTree {
                manifest: GlobalReadTreeManifest {
                    format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                    tenant: "t-reuse".into(),
                    logical_index: "logical".into(),
                    shard_count: 4,
                    shard_ids: shards,
                    l0_count: 4,
                    l0_centers: Vec::new(),
                    coarse_shard_routing: vec![vec![0], vec![1], vec![2], vec![3]],
                    shard_manifest_digests: Vec::new(),
                    shard_rep_counts: Vec::new(),
                    shard_rep_objects: Vec::new(),
                    partition_map_version: None,
                    partition_map_digest: None,
                    created_at_ms: 1,
                },
                l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
                l0_centers: centers,
            };
            let mut age_ms = 0u64;
            let planner = super::super::FilteredExpansionPlanner::new(
                &api,
                &record,
                Some(&tree),
                &[1.0, 0.0, 0.0, 0.0],
                &[0],
                None,
                None,
                ReadConsistency::Eventual {
                    max_staleness_ms: 10_000,
                },
                &mut age_ms,
                1,
                0,
            )
            .await
            .expect("planner should succeed using pre-loaded tree");
            let ordered: Vec<usize> = planner.remaining.iter().map(|&(idx, _)| idx).collect();
            assert_eq!(
                ordered,
                vec![3, 2, 1],
                "pre-loaded tree must order remaining shards closest-first without cache refetch"
            );
            assert!(
                api.global_tree_cache
                    .read()
                    .expect("global tree cache lock")
                    .slot_version(&("t-reuse", "logical") as &dyn crate::api::GlobalTreeKeyRef)
                    == 0,
                "passing Some(tree) must not trigger a cache fetch/insert"
            );
        }
    }

    #[tokio::test]
    async fn explain_shard_ordinals_skips_wrap_when_disabled_and_maps_logical_ids_when_active() {
        let shards = vec![
            IndexId {
                tenant: "t-ord".into(),
                index: "s0".into(),
            },
            IndexId {
                tenant: "t-ord".into(),
                index: "s1".into(),
            },
            IndexId {
                tenant: "t-ord".into(),
                index: "s2".into(),
            },
        ];

        // Disabled path returns Either::Left without allocating/boxing a shard ordinal map.
        let disabled = with_explain_shard_ordinals(&shards, async { 7usize });
        assert!(matches!(disabled, futures::future::Either::Left(_)));
        assert_eq!(disabled.await, 7);

        // Active path preserves stable logical shard ordinals regardless of probe slot.
        let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let (ord2, ord0, fallback) = s3v_query::snapshot::explain::scope(collector, async {
            with_explain_shard_ordinals(&shards, async {
                (
                    explain_shard_ordinal(&shards[2], 0),
                    explain_shard_ordinal(&shards[0], 9),
                    explain_shard_ordinal(
                        &IndexId {
                            tenant: "t-ord".into(),
                            index: "unknown".into(),
                        },
                        5,
                    ),
                )
            })
            .await
        })
        .await;
        assert_eq!((ord2, ord0, fallback), (2, 0, 5));
    }
}
