use super::{ShardOwnership, shard_engine_op_fanout};
use crate::api::{
    Api, ApiResult,
    s3vectors::{chunk_request_id, key_in_segment, plan_mutation_chunks},
};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    engine::{Engine, Principal},
    model::{IndexId, MAX_MUTATIONS, Mutation, Snapshot},
};
use futures::{StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

pub(super) const MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS: usize = 8;
pub(super) const MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct LogicalIdempotencyReceipt {
    pub(super) digest: String,
    #[serde(default)]
    pub(super) completed: bool,
    pub(super) attempts: Vec<LogicalIdempotencyAttempt>,
}

pub(super) fn decode_logical_receipt(raw: &[u8]) -> Result<LogicalIdempotencyReceipt> {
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

pub(super) struct BoundedVecWriter {
    pub(super) buf: Vec<u8>,
    pub(super) max_bytes: usize,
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

pub(super) fn encode_logical_receipt(receipt: &LogicalIdempotencyReceipt) -> Result<bytes::Bytes> {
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
pub(super) struct LogicalIdempotencyAttempt {
    pub(super) map_version: u64,
    pub(super) chunks: Vec<LogicalIdempotencyChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct LogicalIdempotencyChunk {
    pub(super) shard_id: IndexId,
    pub(super) write_id: String,
    pub(super) digest: String,
    pub(super) keys: Vec<String>,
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

#[cfg(test)]
tokio::task_local! {
    pub(in crate::api) static FRESHNESS_POST_MARK_HOOK: std::sync::Arc<FreshnessPostMarkPause>;
    pub(in crate::api) static FRESHNESS_PRE_APPLY_HOOK: std::sync::Arc<FreshnessPostMarkPause>;
    pub(in crate::api) static FRESHNESS_PUBLISH_PRE_CAS_HOOK: std::sync::Arc<FreshnessPostMarkPause>;
    pub(in crate::api) static FRESHNESS_BEFORE_RECOVERY_HOOK: FreshnessRecoveryHook;
}

#[cfg(test)]
#[derive(Clone)]
pub(in crate::api) enum FreshnessRecoveryHook {
    Pause(std::sync::Arc<FreshnessPostMarkPause>),
    Barrier(std::sync::Arc<tokio::sync::Barrier>),
}

#[cfg(test)]
pub(in crate::api) struct FreshnessPostMarkPause {
    pub entered: tokio::sync::Notify,
    pub release: tokio::sync::Notify,
    pub released: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
impl FreshnessPostMarkPause {
    pub(in crate::api) fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            released: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub(in crate::api) fn release(&self) {
        self.released
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.release.notify_waiters();
    }
}

#[cfg(test)]
async fn maybe_pause_after_freshness_mark_for_test() {
    let hook = FRESHNESS_POST_MARK_HOOK.try_with(Clone::clone).ok();
    if let Some(hook) = hook {
        hook.entered.notify_waiters();
        while !hook.released.load(std::sync::atomic::Ordering::SeqCst) {
            let notified = hook.release.notified();
            if hook.released.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
pub(in crate::api) async fn maybe_pause_before_freshness_apply_for_test() {
    let hook = FRESHNESS_PRE_APPLY_HOOK.try_with(Clone::clone).ok();
    if let Some(hook) = hook {
        hook.entered.notify_waiters();
        while !hook.released.load(std::sync::atomic::Ordering::SeqCst) {
            let notified = hook.release.notified();
            if hook.released.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
pub(in crate::api) async fn maybe_pause_before_freshness_publish_cas_for_test() {
    let hook = FRESHNESS_PUBLISH_PRE_CAS_HOOK.try_with(Clone::clone).ok();
    if let Some(hook) = hook {
        hook.entered.notify_waiters();
        while !hook.released.load(std::sync::atomic::Ordering::SeqCst) {
            let notified = hook.release.notified();
            if hook.released.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
async fn maybe_pause_before_freshness_recovery_for_test() {
    let hook = FRESHNESS_BEFORE_RECOVERY_HOOK.try_with(Clone::clone).ok();
    if let Some(hook) = hook {
        match hook {
            FreshnessRecoveryHook::Pause(pause) => {
                pause.entered.notify_waiters();
                while !pause.released.load(std::sync::atomic::Ordering::SeqCst) {
                    let notified = pause.release.notified();
                    if pause.released.load(std::sync::atomic::Ordering::SeqCst) {
                        break;
                    }
                    notified.await;
                }
            }
            FreshnessRecoveryHook::Barrier(barrier) => {
                barrier.wait().await;
            }
        }
    }
}

fn mutation_key(mutation: &Mutation) -> &str {
    match mutation {
        Mutation::Upsert { document } => &document.key,
        Mutation::Delete { key } => key,
    }
}

/// Outcome of attempting to reconcile a lagging `FreshnessHead` to the caller's
/// authoritative partition map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum FreshnessRecoveryOutcome {
    /// No freshness head exists for the index.
    NoHead,
    /// A concurrent writer or operator already moved the head to the current
    /// binding and incarnation.
    AlreadyCurrent,
    /// This call transitioned a lagging same-incarnation head to the current
    /// binding.
    Transitioned,
}

impl FreshnessRecoveryOutcome {
    pub(in crate::api) fn should_retry_active_mark(self) -> bool {
        matches!(self, Self::AlreadyCurrent | Self::Transitioned)
    }
}

/// Recovers an older `FreshnessHead` for the same index incarnation whose
/// `partition_map_version` lags strictly behind `record`'s authoritative partition map
/// by installing a conservative all-active successor head.
///
/// Returns `Ok(FreshnessRecoveryOutcome::Transitioned)` when a lagged head was
/// transitioned, `Ok(FreshnessRecoveryOutcome::AlreadyCurrent)` when the head already
/// matches `record` for the same incarnation (for example after a concurrent writer
/// completed recovery), `Ok(FreshnessRecoveryOutcome::NoHead)` when no head exists,
/// and `Err(Error::Fenced)` for any mismatched incarnation or non-monotonic version.
pub(in crate::api) async fn recover_lagging_freshness_authority(
    blobs: &dyn crate::storage::BlobStore,
    record: &IndexRecord,
    now_ms: u64,
) -> Result<FreshnessRecoveryOutcome> {
    let incarnation = Api::freshness_incarnation_for_record(record);
    let new_binding = Api::freshness_binding_for_record(record);
    recover_lagging_freshness_authority_for_binding(blobs, &new_binding, &incarnation, now_ms).await
}

pub(in crate::api) async fn recover_lagging_freshness_authority_for_binding(
    blobs: &dyn crate::storage::BlobStore,
    new_binding: &crate::checkpoint::snapshot_freshness::FreshnessBinding,
    incarnation: &str,
    now_ms: u64,
) -> Result<FreshnessRecoveryOutcome> {
    let Some((existing, _)) = crate::checkpoint::snapshot_freshness::load_freshness_head(
        blobs,
        &new_binding.tenant,
        &new_binding.logical_index,
    )
    .await?
    else {
        return Ok(FreshnessRecoveryOutcome::NoHead);
    };
    if existing.index_incarnation != incarnation {
        return Err(Error::Fenced);
    }
    if existing.binding == *new_binding {
        return Ok(FreshnessRecoveryOutcome::AlreadyCurrent);
    }
    match (
        existing.binding.partition_map_version,
        new_binding.partition_map_version,
    ) {
        (Some(old_ver), Some(new_ver)) if old_ver < new_ver => {
            crate::checkpoint::snapshot_freshness::transition_freshness_authority_for_topology(
                blobs,
                &existing.binding,
                new_binding,
                incarnation,
                now_ms,
            )
            .await?;
            Ok(FreshnessRecoveryOutcome::Transitioned)
        }
        _ => Err(Error::Fenced),
    }
}

/// Derives the [`crate::checkpoint::snapshot_freshness::FreshnessBinding`] for `record`
/// and fences `target_shards` as active in the authoritative freshness head before
/// mutating shard WAL state.
///
/// Returns `Ok(None)` when the index has not initialized a freshness head (opt-in /
/// zero overhead). Fails closed on binding/incarnation mismatches, corrupt authority,
/// or storage errors whenever a head exists.
pub(in crate::api) async fn ensure_shards_marked_active_before_write(
    blobs: &dyn crate::storage::BlobStore,
    record: &IndexRecord,
    incarnation: &str,
    target_shards: &[usize],
    now_ms: u64,
) -> Result<Option<u64>> {
    let binding = match &record.virtual_partition_map {
        Some(map) => crate::checkpoint::snapshot_freshness::FreshnessBinding::from_partition_map(
            &record.id.tenant,
            &record.id.index,
            map,
        ),
        None => crate::checkpoint::snapshot_freshness::FreshnessBinding::new(
            &record.id.tenant,
            &record.id.index,
            record.shard_count(),
            None,
            None,
        ),
    };
    crate::checkpoint::snapshot_freshness::cas_mark_shards_active(
        blobs,
        &binding,
        incarnation,
        target_shards,
        now_ms,
    )
    .await
}

/// Partition validated `mutations` by `IndexRecord::shard_for_key`, plan chunk boundaries upfront
/// before committing any shard, and submit non-empty shards with bounded concurrency.
pub(in crate::api) async fn write_mutations_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    write_id: &str,
    mutations: Vec<Mutation>,
    fresh_server_id: bool,
    upsert: bool,
) -> std::result::Result<(u64, u64), crate::api::group_commit::WriteError> {
    use crate::api::group_commit::WriteError;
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
        let mut target_shard_ordinals = Vec::with_capacity(per_shard.len());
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
                target_shard_ordinals.push(shard_idx);
                plans.push((shard_idx, shard_id, planned_chunks));
            }
        }

        if plans.is_empty() {
            final_receipt_ctx = receipt_ctx.map(|(key, digest, _)| (key, digest));
            break;
        }

        // Lock order: rebalance_fences (read) -> freshness_write_fences (read).
        let freshness_fence = api
            .freshness_write_fence(&active.id.tenant, &active.bucket, &active.name)
            .map_err(WriteError::from_error)?;
        let freshness_write_guard = Arc::new(freshness_fence.read_owned().await);

        let freshness_binding = Api::freshness_binding_for_record(active);
        let freshness_incarnation = Api::freshness_incarnation_for_record(active);
        let freshness_authority_enabled = api.freshness_authority_enabled();
        let pre_marked_epoch: Option<u64> = if freshness_authority_enabled {
            Box::pin(async {
                let epoch = match ensure_shards_marked_active_before_write(
                    api.engine.blob_store(),
                    active,
                    &freshness_incarnation,
                    &target_shard_ordinals,
                    api.now_ms(),
                )
                .await
                {
                    Ok(epoch) => epoch,
                    Err(err) if matches!(err, Error::Fenced) => {
                        #[cfg(test)]
                        maybe_pause_before_freshness_recovery_for_test().await;
                        let outcome = recover_lagging_freshness_authority(
                            api.engine.blob_store(),
                            active,
                            api.now_ms(),
                        )
                        .await
                        .map_err(WriteError::from_error)?;
                        if outcome.should_retry_active_mark() {
                            ensure_shards_marked_active_before_write(
                                api.engine.blob_store(),
                                active,
                                &freshness_incarnation,
                                &target_shard_ordinals,
                                api.now_ms(),
                            )
                            .await
                            .map_err(WriteError::from_error)?
                        } else {
                            return Err(WriteError::from_error(err));
                        }
                    }
                    Err(err) => return Err(WriteError::from_error(err)),
                };
                Ok::<Option<u64>, WriteError>(epoch)
            })
            .await?
        } else {
            // Disabled-writer safeguard: always verify before writing so a concurrent
            // enabled publisher cannot leave a clean head guarding mutated shards.
            Box::pin(
                crate::checkpoint::snapshot_freshness::cas_mark_all_shards_active(
                    api.engine.blob_store(),
                    &active.id.tenant,
                    &active.id.index,
                    api.now_ms(),
                ),
            )
            .await
            .map_err(WriteError::from_error)?
        };
        #[cfg(test)]
        maybe_pause_after_freshness_mark_for_test().await;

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

        let mut stream =
            futures::stream::iter(plans.into_iter().map(|(shard_ordinal, shard_id, chunks)| {
                let guard = Arc::clone(&rebalance_guard);
                let fguard = Arc::clone(&freshness_write_guard);
                let shard_freshness_fence = crate::api::group_commit::FreshnessWriteFence {
                    binding: freshness_binding.clone(),
                    incarnation: freshness_incarnation.clone(),
                    shard_ordinal,
                    pre_marked_epoch,
                    freshness_authority_enabled,
                };
                async move {
                    let mut committed_keys = Vec::new();
                    for (chunk_write_id, chunk, bytes, chunk_keys) in chunks {
                        if let Err(err) = Box::pin(api.write_raw_with_freshness_guard(
                            principal,
                            &shard_id,
                            &chunk_write_id,
                            chunk,
                            bytes,
                            fresh_server_id,
                            min_fence_epoch,
                            Some(Arc::clone(&guard)),
                            Some(Arc::clone(&fguard)),
                            Some(shard_freshness_fence.clone()),
                        ))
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
                // Release in reverse acquisition order before catalog I/O and retry.
                drop(freshness_write_guard);
                drop(rebalance_guard);
                let fresh = api
                    .catalog
                    .get_index(&active.id.tenant, &active.bucket, &active.name)
                    .await
                    .map_err(|err| engine_err(crate::api::catalog_error_to_engine_error(err)))?;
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

/// Stateless merged lexicographical pagination across all `K` shards using `after_key`,
/// bounding retained memory per request to at most `max_results + 1` records while preserving
/// their `SharedWalBatchBudget` reservation until dropped.
pub(super) fn merge_shard_list_page(
    merged: &mut crate::query::snapshot::MaterializedVectorPage,
    page: crate::query::snapshot::MaterializedVectorPage,
    max_results: usize,
) {
    merged.merge_sorted(page, max_results.saturating_add(1));
}

pub(in crate::api) async fn list_vectors_sharded(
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
        _ => Err(crate::api::invalid(
            "segmentCount and segmentIndex must both be specified together",
        )),
    }
}
