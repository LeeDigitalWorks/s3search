use super::{
    GLOBAL_READ_TREE_FORMAT_VERSION, GlobalReadTreeHead, GlobalReadTreeManifest,
    MAX_GLOBAL_READ_TREE_L0_CLUSTERS, MAX_SAMPLES_PER_SHARD,
    codec::{
        ShardRepChunkDecoder, coarse_routing_retained_bytes, decode_global_tree_manifest_budgeted,
        decode_wal_payload_budgeted, encode_centers_f32, encode_global_tree_head_budgeted,
        encode_global_tree_manifest_budgeted, fetch_and_decode_global_centers_budgeted,
        validate_tree_manifest,
    },
    virtual_partition_map_digest,
};
use crate::{
    Error, Result,
    checkpoint::{
        Checkpoint, MAX_BATCH_BYTES, adjust_wal_reservation as adjust_reservation,
        checked_reference, corrupt, decode,
        delta_segments::{
            load_delta_vectors_budgeted, overlay_delete_entry_bytes as wal_delete_entry_bytes,
            overlay_retained_bytes, overlay_upsert_entry_bytes as wal_upsert_entry_bytes,
        },
        fetch_refs_bounded, read_manifest_budgeted, read_record_page_with_wal_budget,
    },
    metadata::Metadata,
    metrics::Metrics,
    model::{IndexId, IndexSchema, Metric, Mutation, ObjectRef, Snapshot, WalRef},
    query::snapshot::{
        DEFAULT_WAL_BATCH_BUDGET_BYTES, SharedWalBatchBudget, WalBatchReservation,
        decoded_wal_batch_budget,
    },
    storage::BlobStore,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream::FuturesOrdered};
use s3v_format::{MAX_LOGICAL_SHARDS, layout::MAX_GLOBAL_TREE_SHARD_REP_OBJECTS};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub(super) const SHARD_SAMPLE_CONCURRENCY: usize = 16;
const GLOBAL_TREE_WAL_FETCH_WINDOW: usize = 4;

pub(super) const MAX_GLOBAL_TRAIN_SAMPLES: usize = 32_768;

pub(super) fn now_epoch_ms() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| Error::Dependency("system clock unavailable".into()))
}

async fn upload_chunked_bytes(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    raw: Bytes,
) -> Result<Vec<ObjectRef>> {
    let total = raw.len();
    futures::stream::iter((0..total).step_by(MAX_BATCH_BYTES).enumerate().map(
        |(ordinal, start)| {
            let slice = raw.slice(start..(start + MAX_BATCH_BYTES).min(total));
            (ordinal, slice)
        },
    ))
    .map(|(ordinal, slice)| async move {
        let key = format!("{key_prefix}/{ordinal}");
        let reference = blobs.put(&key, slice).await?;
        checked_reference(&reference, &key)?;
        Ok::<_, Error>(reference)
    })
    .buffered(GLOBAL_TREE_WAL_FETCH_WINDOW)
    .try_collect()
    .await
}

async fn upload_center_chunks(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    centers: &[Vec<f64>],
    dimension: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<Vec<ObjectRef>> {
    let estimated_bytes = centers
        .len()
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Error::Capacity("global read tree center byte overflow".into()))?;
    let _raw_res = wal_budget
        .map(|b| {
            b.try_reserve_bytes(estimated_bytes as u64)
                .map_err(Error::from)
        })
        .transpose()?;
    let raw = Bytes::from(encode_centers_f32(centers, dimension)?);
    upload_chunked_bytes(blobs, key_prefix, raw).await
}

async fn upload_shard_rep_chunk(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    ordinal: usize,
    payload: Bytes,
    payload_res: Option<WalBatchReservation>,
) -> Result<ObjectRef> {
    let _payload_res = payload_res;
    let key = format!("{key_prefix}/{ordinal}");
    let reference = blobs.put(&key, payload).await?;
    checked_reference(&reference, &key)?;
    Ok(reference)
}

pub(super) async fn upload_shard_reps_f32_streamed_with_chunk_bytes(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    shard_reps: &[Vec<Vec<f32>>],
    dimension: usize,
    chunk_bytes: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<u32>, Vec<ObjectRef>)> {
    if chunk_bytes == 0 {
        return Err(Error::Invalid("shard rep chunk_bytes must be > 0".into()));
    }
    let vec_bytes = dimension
        .max(1)
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| Error::Capacity("global read tree rep byte overflow".into()))?;
    let max_total_bytes = MAX_GLOBAL_TREE_SHARD_REP_OBJECTS * chunk_bytes;
    let max_total_vecs = max_total_bytes / vec_bytes;
    let per_shard_cache_cap =
        (max_total_vecs / shard_reps.len().max(1)).clamp(1, MAX_SAMPLES_PER_SHARD);

    let mut sim_remaining = max_total_vecs;
    let mut total_selected_vecs = 0usize;
    for reps in shard_reps {
        let cap = per_shard_cache_cap.min(sim_remaining);
        let take = reps.len().min(cap);
        sim_remaining = sim_remaining.saturating_sub(take);
        total_selected_vecs = total_selected_vecs.saturating_add(take);
    }
    let mut remaining_upload_bytes = total_selected_vecs
        .checked_mul(vec_bytes)
        .ok_or_else(|| Error::Capacity("global read tree rep upload byte overflow".into()))?;

    let mut remaining = max_total_vecs;
    let mut counts = Vec::with_capacity(shard_reps.len());
    let mut chunk_buf: Vec<u8> = Vec::new();
    let mut active_buf_res: Option<WalBatchReservation> = None;
    let mut next_ordinal = 0usize;
    let mut uploaded_refs = Vec::new();
    let mut in_flight = FuturesOrdered::new();

    for reps in shard_reps {
        let cap = per_shard_cache_cap.min(remaining);
        let selected_indices = select_evenly_spaced_indices(reps.len(), cap);
        remaining = remaining.saturating_sub(selected_indices.len());
        counts.push(
            u32::try_from(selected_indices.len())
                .map_err(|_| Error::Capacity("shard rep count overflow".into()))?,
        );
        for vec_idx in selected_indices {
            let vec = &reps[vec_idx];
            if vec.len() != dimension {
                return Err(corrupt("global read tree shard rep dimension mismatch"));
            }
            for &coordinate in vec {
                if !coordinate.is_finite() {
                    return Err(corrupt("invalid global read tree shard rep value"));
                }
                let le_bytes = coordinate.to_le_bytes();
                let mut offset = 0usize;
                while offset < le_bytes.len() {
                    if chunk_buf.is_empty() {
                        if in_flight.len() >= GLOBAL_TREE_WAL_FETCH_WINDOW
                            && let Some(res) = in_flight.next().await
                        {
                            uploaded_refs.push(res?);
                        }
                        let chunk_cap = chunk_bytes.min(remaining_upload_bytes);
                        active_buf_res = wal_budget
                            .map(|b| b.try_reserve_bytes(chunk_cap as u64).map_err(Error::from))
                            .transpose()?;
                        remaining_upload_bytes = remaining_upload_bytes.saturating_sub(chunk_cap);
                        chunk_buf.reserve(chunk_cap);
                    }
                    let take = (chunk_bytes - chunk_buf.len()).min(le_bytes.len() - offset);
                    chunk_buf.extend_from_slice(&le_bytes[offset..offset + take]);
                    offset += take;
                    if chunk_buf.len() == chunk_bytes {
                        let payload = Bytes::from(std::mem::take(&mut chunk_buf));
                        let payload_res = active_buf_res.take();
                        let ordinal = next_ordinal;
                        next_ordinal += 1;
                        in_flight.push_back(upload_shard_rep_chunk(
                            blobs,
                            key_prefix,
                            ordinal,
                            payload,
                            payload_res,
                        ));
                    }
                }
            }
        }
    }

    if !chunk_buf.is_empty() {
        if in_flight.len() >= GLOBAL_TREE_WAL_FETCH_WINDOW
            && let Some(res) = in_flight.next().await
        {
            uploaded_refs.push(res?);
        }
        let payload = Bytes::from(chunk_buf);
        let payload_res = active_buf_res.take();
        in_flight.push_back(upload_shard_rep_chunk(
            blobs,
            key_prefix,
            next_ordinal,
            payload,
            payload_res,
        ));
    }

    while let Some(res) = in_flight.next().await {
        uploaded_refs.push(res?);
    }
    Ok((counts, uploaded_refs))
}

pub(super) async fn upload_shard_reps_f32_streamed(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    shard_reps: &[Vec<Vec<f32>>],
    dimension: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<u32>, Vec<ObjectRef>)> {
    upload_shard_reps_f32_streamed_with_chunk_bytes(
        blobs,
        key_prefix,
        shard_reps,
        dimension,
        MAX_BATCH_BYTES,
        wal_budget,
    )
    .await
}

#[cfg(test)]
pub(super) async fn fetch_and_decode_cached_shard_reps_with_chunk_bytes(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    chunk_bytes: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    let (decoded, _) = fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
        blobs,
        manifest,
        dimension,
        chunk_bytes,
        None,
    )
    .await?;
    Ok(decoded)
}

async fn fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    chunk_bytes: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<(String, Vec<Vec<f32>>)>, Option<WalBatchReservation>)> {
    if chunk_bytes == 0 || dimension == 0 {
        return Err(corrupt("global read tree shard rep geometry invalid"));
    }
    if manifest.shard_manifest_digests.len() != manifest.shard_count
        || manifest.shard_rep_counts.len() != manifest.shard_count
    {
        return Err(corrupt(
            "global read tree shard rep manifest length mismatch",
        ));
    }
    if manifest
        .shard_rep_counts
        .iter()
        .any(|&c| c > MAX_SAMPLES_PER_SHARD as u32)
    {
        return Err(corrupt("global read tree shard rep count exceeds limit"));
    }
    let total_vecs = manifest
        .shard_rep_counts
        .iter()
        .try_fold(0usize, |acc, &c| acc.checked_add(c as usize))
        .ok_or_else(|| corrupt("global read tree shard rep count overflow"))?;
    if total_vecs == 0 {
        if !manifest.shard_rep_objects.is_empty() {
            return Err(corrupt(
                "global read tree zero shard reps with non-empty objects",
            ));
        }
        let empty_res = wal_budget
            .map(|b| b.try_reserve_bytes(0).map_err(Error::from))
            .transpose()?;
        return Ok((
            vec![(String::new(), Vec::new()); manifest.shard_count],
            empty_res,
        ));
    }
    let expected_bytes = total_vecs
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| corrupt("global read tree shard rep byte overflow"))?;
    let expected_chunks = expected_bytes.div_ceil(chunk_bytes);
    if manifest.shard_rep_objects.len() != expected_chunks
        || manifest.shard_rep_objects.len() > MAX_GLOBAL_TREE_SHARD_REP_OBJECTS
    {
        return Err(corrupt("global read tree shard rep chunk count mismatch"));
    }

    let decoded_res = wal_budget
        .map(|b| {
            let per_vec_bytes = (dimension as u64)
                .saturating_mul(size_of::<f32>() as u64)
                .saturating_add(24);
            let total_decoded_bytes = (total_vecs as u64).saturating_mul(per_vec_bytes);
            b.try_reserve_bytes(total_decoded_bytes)
                .map_err(Error::from)
        })
        .transpose()?;

    let mut decoder = ShardRepChunkDecoder::new(manifest, dimension);
    for (window_idx, chunk_refs) in manifest
        .shard_rep_objects
        .chunks(GLOBAL_TREE_WAL_FETCH_WINDOW)
        .enumerate()
    {
        let window_declared_bytes: u64 = chunk_refs
            .iter()
            .fold(0_u64, |acc, r| acc.saturating_add(r.bytes));
        let mut _window_res = wal_budget
            .map(|b| {
                b.try_reserve_bytes(window_declared_bytes)
                    .map_err(Error::from)
            })
            .transpose()?;
        let tasks: Vec<(usize, usize, &ObjectRef)> = chunk_refs
            .iter()
            .enumerate()
            .map(|(local_idx, reference)| (local_idx, 0, reference))
            .collect();
        let mut window_payloads: Vec<Option<Bytes>> = vec![None; chunk_refs.len()];
        for (local_idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
            window_payloads[local_idx] = Some(payload);
        }
        for (local_idx, maybe_payload) in window_payloads.into_iter().enumerate() {
            let chunk_idx = window_idx * GLOBAL_TREE_WAL_FETCH_WINDOW + local_idx;
            let payload = maybe_payload.ok_or_else(|| corrupt("missing global shard rep chunk"))?;
            let chunk_start = chunk_idx * chunk_bytes;
            let expected_len = (expected_bytes - chunk_start).min(chunk_bytes);
            if payload.len() != expected_len {
                return Err(corrupt("global read tree shard rep chunk length mismatch"));
            }
            if let Some(budget) = wal_budget
                && let Some(window_res) = _window_res.as_mut()
            {
                let declared = chunk_refs[local_idx].bytes;
                let actual = payload.len() as u64;
                if actual > declared {
                    let extra = budget
                        .try_reserve_bytes(actual - declared)
                        .map_err(Error::from)?;
                    window_res.absorb(extra);
                }
            }
            decoder.push_chunk(&payload)?;
        }
    }
    Ok((decoder.finish()?, decoded_res))
}

#[cfg(test)]
pub(super) async fn fetch_and_decode_cached_shard_reps(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    fetch_and_decode_cached_shard_reps_with_chunk_bytes(blobs, manifest, dimension, MAX_BATCH_BYTES)
        .await
}

async fn fetch_and_decode_cached_shard_reps_budgeted(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<(String, Vec<Vec<f32>>)>, WalBatchReservation)> {
    let (decoded, maybe_res) = fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
        blobs,
        manifest,
        dimension,
        MAX_BATCH_BYTES,
        Some(wal_budget),
    )
    .await?;
    Ok((
        decoded,
        maybe_res.expect("budgeted cached shard reps must return reservation"),
    ))
}

pub(super) struct PriorTreeState {
    pub(super) head: Option<GlobalReadTreeHead>,
    pub(super) manifest: Option<GlobalReadTreeManifest>,
    pub(super) manifest_res: Option<WalBatchReservation>,
    pub(super) head_etag: Option<String>,
    pub(super) head_present: bool,
}

async fn try_load_prior_manifest_body(
    blobs: &dyn BlobStore,
    base_prefix: &str,
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    head_bytes: &[u8],
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<
    Option<(
        GlobalReadTreeHead,
        GlobalReadTreeManifest,
        Option<WalBatchReservation>,
    )>,
> {
    let Ok(head) = decode::<GlobalReadTreeHead>(head_bytes) else {
        return Ok(None);
    };
    if head.shard_count != shard_ids.len() || head.manifest.bytes > MAX_BATCH_BYTES as u64 {
        return Ok(None);
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    if checked_reference(&head.manifest, &expected_manifest_key).is_err() {
        return Ok(None);
    }
    let payload_res = wal_budget
        .map(|b| {
            b.try_reserve_bytes(head.manifest.bytes)
                .map_err(Error::from)
        })
        .transpose()?;
    let manifest_payload = match blobs.get(&head.manifest).await {
        Ok(payload) => payload,
        Err(err @ Error::Capacity(_)) => return Err(err),
        Err(_) => return Ok(None),
    };
    let (manifest, manifest_res) =
        match decode_global_tree_manifest_budgeted(&manifest_payload, wal_budget) {
            Ok(decoded) => decoded,
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => return Ok(None),
        };
    drop(manifest_payload);
    drop(payload_res);
    if manifest.shard_ids != shard_ids
        || manifest.shard_manifest_digests.len() != shard_ids.len()
        || manifest.shard_rep_counts.len() != shard_ids.len()
        || manifest.shard_rep_objects.is_empty()
        || validate_tree_manifest(&manifest, tenant, logical_index, &head.tree_uuid).is_err()
    {
        return Ok(None);
    }
    Ok(Some((head, manifest, manifest_res)))
}

pub(super) async fn load_prior_tree_manifest(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<PriorTreeState> {
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let Some((head_bytes, head_etag)) = blobs.read_global_tree_head(&head_key).await? else {
        return Ok(PriorTreeState {
            head: None,
            manifest: None,
            manifest_res: None,
            head_etag: None,
            head_present: false,
        });
    };
    let (head, manifest, manifest_res) = match try_load_prior_manifest_body(
        blobs,
        &base_prefix,
        tenant,
        logical_index,
        shard_ids,
        &head_bytes,
        wal_budget,
    )
    .await?
    {
        Some((head, manifest, manifest_res)) => (Some(head), Some(manifest), manifest_res),
        None => (None, None, None),
    };
    Ok(PriorTreeState {
        head,
        manifest,
        manifest_res,
        head_etag,
        head_present: true,
    })
}

/// Deterministically selects up to `limit` evenly spaced indices from `0..len`
/// without directional prefix bias.
///
/// - Returns `Vec::new()` when `limit == 0 || len == 0`.
/// - Returns `0..len` when `len <= limit`.
/// - Returns `[len / 2]` when `limit == 1 && len > 1`.
/// - When `limit >= 2 && len > limit`, returns strictly increasing indices
///   spanning `[0, len - 1]` with exact outer mirror symmetry
///   (`out[i] + out[limit - 1 - i] == len - 1`) and deterministic
///   lower-midpoint center (`(len - 1) / 2`) when `limit` is odd.
pub(super) fn select_evenly_spaced_indices(len: usize, limit: usize) -> Vec<usize> {
    if limit == 0 || len == 0 {
        return Vec::new();
    }
    if len <= limit {
        return (0..len).collect();
    }
    if limit == 1 {
        return vec![len / 2];
    }
    let span = (len - 1) as u128;
    let denom = (limit - 1) as u128;
    let half = limit / 2;
    let mut indices = vec![0usize; limit];
    for i in 0..half {
        let left = ((i as u128 * span + denom / 2) / denom) as usize;
        indices[i] = left;
        indices[limit - 1 - i] = (len - 1) - left;
    }
    if limit % 2 == 1 {
        indices[half] = (len - 1) / 2;
    }
    indices
}

fn select_evenly_spaced(items: &[Vec<f32>], limit: usize) -> Vec<Vec<f32>> {
    select_evenly_spaced_indices(items.len(), limit)
        .into_iter()
        .map(|idx| items[idx].clone())
        .collect()
}

pub(super) fn take_evenly_spaced(mut items: Vec<Vec<f32>>, limit: usize) -> Vec<Vec<f32>> {
    let indices = select_evenly_spaced_indices(items.len(), limit);
    let mut out = Vec::with_capacity(indices.len());
    for idx in indices {
        out.push(std::mem::take(&mut items[idx]));
    }
    out
}

#[derive(Clone, Copy)]
pub(super) struct GroupShardDist {
    dist: f64,
    shard_idx: u32,
    group: u16,
}

pub(super) fn ranking_scratch_bytes(g_count: usize, eff_multi: usize, dimension: usize) -> u64 {
    if g_count == 0 || eff_multi == 0 {
        return 0;
    }
    (g_count as u64)
        .saturating_mul(size_of::<(usize, f64)>() as u64)
        .saturating_add((dimension as u64).saturating_mul(size_of::<f64>() as u64))
}

pub(super) fn coarse_routing_workspace_bytes(
    max_assoc: usize,
    g_count: usize,
    eff_multi: usize,
    workers: usize,
    dimension: usize,
) -> u64 {
    let worker_scratch = (workers as u64).saturating_mul(
        (g_count as u64)
            .saturating_mul((size_of::<f64>() + size_of::<usize>() + size_of::<bool>()) as u64)
            .saturating_add(ranking_scratch_bytes(g_count, eff_multi, dimension)),
    );
    let pair_lists = (max_assoc as u64)
        .saturating_mul(2)
        .saturating_mul(size_of::<GroupShardDist>() as u64);
    let output_lists = (g_count as u64)
        .saturating_mul(size_of::<Vec<usize>>() as u64)
        .saturating_add((max_assoc as u64).saturating_mul(size_of::<usize>() as u64));
    worker_scratch
        .saturating_add(pair_lists)
        .saturating_add(output_lists)
}

#[allow(clippy::ptr_arg)]
pub(super) fn delta_routing_workspace_bytes(
    prior_routing: &Vec<Vec<usize>>,
    per_shard_reps: &[Vec<Vec<f32>>],
    changed_indices: &[usize],
    g_count: usize,
    eff_multi: usize,
    dimension: usize,
    include_prior_clone: bool,
) -> u64 {
    let shard_count = per_shard_reps.len();
    let total_assoc: usize = per_shard_reps
        .iter()
        .map(|reps| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let delta_assoc: usize = changed_indices
        .iter()
        .filter_map(|&idx| per_shard_reps.get(idx))
        .map(|reps| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let unchanged_assoc = total_assoc.saturating_sub(delta_assoc);

    let prior_bytes = coarse_routing_retained_bytes(prior_routing);
    let prior_clone_bytes = if include_prior_clone { prior_bytes } else { 0 };
    let unchanged_cache_bytes = (shard_count as u64)
        .saturating_mul(size_of::<Option<Vec<(u16, f64)>>>() as u64)
        .saturating_add((unchanged_assoc as u64).saturating_mul(size_of::<(u16, f64)>() as u64));
    let delta_triples_bytes =
        (delta_assoc as u64).saturating_mul(size_of::<GroupShardDist>() as u64);
    let output_bytes =
        prior_bytes.saturating_add((delta_assoc as u64).saturating_mul(size_of::<usize>() as u64));
    let scratch_bytes = (shard_count as u64)
        .saturating_mul((size_of::<bool>() + size_of::<(usize, f64)>()) as u64)
        .saturating_add(
            (g_count as u64)
                .saturating_mul((size_of::<f64>() + size_of::<usize>() + size_of::<bool>()) as u64),
        )
        .saturating_add(ranking_scratch_bytes(g_count, eff_multi, dimension));

    prior_clone_bytes
        .saturating_add(unchanged_cache_bytes)
        .saturating_add(delta_triples_bytes)
        .saturating_add(output_bytes)
        .saturating_add(scratch_bytes)
}

pub(super) fn select_record_page_ordinals(page_count: usize, limit: usize) -> Vec<usize> {
    select_evenly_spaced_indices(page_count, limit)
}

/// Samples up to `limit` training representatives across shards without dropping tail shards.
///
/// - Skips empty shards and returns `Vec::new()` when `limit == 0` or all shards are empty.
/// - Canonicalizes by `shard_idx` so output is invariant across reversed/rotated shard lists.
/// - When `nonempty_shards <= limit`, allocates an equal water-filled quota per shard (clamped by
///   shard size, redistributing leftover capacity fairly without prefix bias) and picks evenly
///   spaced representatives across each shard's full range.
/// - When `nonempty_shards > limit`, evenly samples `limit` nonempty shards across the full range.
pub(super) fn sample_global_training_representatives(
    shard_reps: &[(usize, Vec<Vec<f32>>)],
    limit: usize,
) -> Vec<Vec<f32>> {
    #[cfg(test)]
    blocking_worker_test_hooks::record_training_sample_call();
    if limit == 0 {
        return Vec::new();
    }
    let mut nonempty: Vec<(usize, &[Vec<f32>])> = shard_reps
        .iter()
        .filter(|(_, reps)| !reps.is_empty())
        .map(|(shard_idx, reps)| (*shard_idx, reps.as_slice()))
        .collect();
    if nonempty.is_empty() {
        return Vec::new();
    }
    nonempty.sort_by_key(|(shard_idx, _)| *shard_idx);

    let total_reps: usize = nonempty.iter().map(|(_, reps)| reps.len()).sum();
    if total_reps <= limit {
        let mut out = Vec::with_capacity(total_reps);
        for (_, reps) in nonempty {
            out.extend(reps.iter().cloned());
        }
        return out;
    }

    let m = nonempty.len();
    if m > limit {
        return select_evenly_spaced_indices(m, limit)
            .into_iter()
            .map(|shard_pos| {
                let reps = nonempty[shard_pos].1;
                reps[reps.len() / 2].clone()
            })
            .collect();
    }

    let mut by_len: Vec<usize> = (0..m).collect();
    by_len.sort_by_key(|&i| (nonempty[i].1.len(), i));

    let mut takes = vec![0usize; m];
    let mut remaining_budget = limit;
    let mut cutoff = m;
    for (k, &idx) in by_len.iter().enumerate() {
        let rem_shards = m - k;
        let share = remaining_budget / rem_shards;
        if nonempty[idx].1.len() <= share {
            takes[idx] = nonempty[idx].1.len();
            remaining_budget -= takes[idx];
        } else {
            cutoff = k;
            break;
        }
    }

    if cutoff < m {
        let eligible: Vec<usize> = (0..m).filter(|&i| takes[i] == 0).collect();
        let rem_shards = eligible.len();
        let share = remaining_budget / rem_shards;
        let rem = remaining_budget % rem_shards;
        for &idx in &eligible {
            takes[idx] = share;
        }
        for pos in select_evenly_spaced_indices(rem_shards, rem) {
            takes[eligible[pos]] += 1;
        }
    }

    let mut out = Vec::with_capacity(limit);
    for ((_, reps), &take) in nonempty.iter().zip(&takes) {
        out.extend(select_evenly_spaced(reps, take));
    }
    out
}

#[allow(clippy::ptr_arg)]
pub(super) fn sampled_vector_bytes(vector: &Vec<f32>) -> u64 {
    (vector.capacity() as u64)
        .saturating_mul(size_of::<f32>() as u64)
        .saturating_add(size_of::<Vec<f32>>() as u64)
}

#[allow(clippy::ptr_arg)]
pub(super) fn vecs_retained_bytes(vecs: &Vec<Vec<f32>>) -> u64 {
    let outer_slack = vecs
        .capacity()
        .saturating_sub(vecs.len())
        .saturating_mul(size_of::<Vec<f32>>()) as u64;
    vecs.iter().fold(outer_slack, |acc, v| {
        acc.saturating_add(sampled_vector_bytes(v))
    })
}

#[cfg(test)]
pub(super) mod blocking_worker_test_hooks {
    use std::sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::checkpoint::global_read_tree) enum BlockingPhase {
        DeltaRouting,
        CentroidTraining,
        CoarseRouting,
    }

    struct ActiveGate {
        logical_index: String,
        phase: BlockingPhase,
        entered: Option<std::sync::mpsc::Sender<()>>,
        release: Option<std::sync::mpsc::Receiver<()>>,
        exited: std::sync::mpsc::Sender<()>,
    }

    pub(in crate::checkpoint::global_read_tree) struct ExitGuard(
        Option<std::sync::mpsc::Sender<()>>,
    );

    impl Drop for ExitGuard {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    tokio::task_local! {
        pub(in crate::checkpoint::global_read_tree) static TASK_TRAIN_CALLS: Arc<AtomicUsize>;
    }
    static ACTIVE_GATE: OnceLock<Mutex<Vec<ActiveGate>>> = OnceLock::new();

    pub(in crate::checkpoint::global_read_tree) fn record_training_sample_call() {
        let _ = TASK_TRAIN_CALLS.try_with(|c| {
            c.fetch_add(1, Ordering::SeqCst);
        });
    }

    pub(in crate::checkpoint::global_read_tree) fn arm_gate(
        logical_index: &str,
        phase: BlockingPhase,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    ) {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (exited_tx, exited_rx) = std::sync::mpsc::channel();
        let mut gates = ACTIVE_GATE
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap();
        gates.retain(|g| !(g.logical_index == logical_index && g.phase == phase));
        gates.push(ActiveGate {
            logical_index: logical_index.to_owned(),
            phase,
            entered: Some(entered_tx),
            release: Some(release_rx),
            exited: exited_tx,
        });
        (entered_rx, release_tx, exited_rx)
    }

    pub(in crate::checkpoint::global_read_tree) fn disarm_gate(
        logical_index: &str,
        phase: BlockingPhase,
    ) {
        let mut gates = ACTIVE_GATE
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap();
        gates.retain(|g| !(g.logical_index == logical_index && g.phase == phase));
    }

    pub(in crate::checkpoint::global_read_tree) fn enter(
        logical_index: &str,
        phase: BlockingPhase,
    ) -> ExitGuard {
        let gate = {
            let mut gates = ACTIVE_GATE
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap();
            gates
                .iter()
                .position(|g| g.logical_index == logical_index && g.phase == phase)
                .map(|idx| gates.swap_remove(idx))
        };
        if let Some(mut g) = gate {
            if let Some(entered) = g.entered.take() {
                let _ = entered.send(());
            }
            if let Some(release) = g.release.take() {
                let _ = release.recv();
            }
            ExitGuard(Some(g.exited))
        } else {
            ExitGuard(None)
        }
    }
}

async fn load_checkpoint_centers_budgeted(
    blobs: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
    wal_budget: &SharedWalBatchBudget,
) -> Result<Option<(Vec<Vec<f32>>, WalBatchReservation)>> {
    let dim = u64::try_from(checkpoint.schema.dimension).unwrap_or(0);
    let f64_vec_bytes = dim
        .saturating_mul(size_of::<f64>() as u64)
        .saturating_add(24);
    let f32_vec_bytes = dim
        .saturating_mul(size_of::<f32>() as u64)
        .saturating_add(24);
    let mut load_bytes = 0_u64;
    if let Some(scaled) = &checkpoint.scaled_flat {
        for r in &scaled.centers {
            load_bytes = load_bytes.saturating_add(r.bytes);
        }
        let centroid_count = checkpoint.centroids.as_ref().map_or(0, Vec::len) as u64;
        load_bytes = load_bytes.saturating_add(centroid_count.saturating_mul(f64_vec_bytes));
    }
    if let Some(hier) = &checkpoint.hierarchical_ivf
        && checkpoint.l0_centers_cache.is_none()
    {
        for r in &hier.l0_centers {
            load_bytes = load_bytes.saturating_add(r.bytes);
        }
        load_bytes =
            load_bytes.saturating_add((hier.l0_count as u64).saturating_mul(f64_vec_bytes));
    }
    let load_res = wal_budget
        .try_reserve_bytes(load_bytes)
        .map_err(Error::from)?;
    checkpoint.load_scaled_centers(blobs).await?;
    let res_and_vecs = if let Some(l0_centers) = &checkpoint.l0_centers_cache
        && !l0_centers.is_empty()
    {
        let indices = select_evenly_spaced_indices(l0_centers.len(), MAX_SAMPLES_PER_SHARD);
        let mut res = wal_budget
            .try_reserve_bytes((indices.len() as u64).saturating_mul(f32_vec_bytes))
            .map_err(Error::from)?;
        let mut held = res.bytes();
        let vecs: Vec<Vec<f32>> = indices
            .into_iter()
            .map(|idx| l0_centers[idx].iter().map(|&c| c as f32).collect())
            .collect();
        adjust_reservation(wal_budget, &mut res, &mut held, vecs_retained_bytes(&vecs))?;
        Some((vecs, res))
    } else if let Some(clusters) = &checkpoint.centroids
        && !clusters.is_empty()
    {
        let indices = select_evenly_spaced_indices(clusters.len(), MAX_SAMPLES_PER_SHARD);
        let mut res = wal_budget
            .try_reserve_bytes((indices.len() as u64).saturating_mul(f32_vec_bytes))
            .map_err(Error::from)?;
        let mut held = res.bytes();
        let vecs: Vec<Vec<f32>> = indices
            .into_iter()
            .map(|idx| clusters[idx].center.iter().map(|&c| c as f32).collect())
            .collect();
        adjust_reservation(wal_budget, &mut res, &mut held, vecs_retained_bytes(&vecs))?;
        Some((vecs, res))
    } else {
        None
    };
    checkpoint.l0_centers_cache = None;
    checkpoint.centroids = None;
    drop(load_res);
    Ok(res_and_vecs)
}

#[allow(clippy::too_many_arguments)]
async fn sample_checkpoint_record_pages(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    indexed_through: u64,
    checkpoint: &Checkpoint,
    wal_upserts: &BTreeMap<String, Vec<f32>>,
    wal_deletes: &BTreeSet<String>,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<Vec<f32>>, WalBatchReservation)> {
    let mut ckpt_vecs = Vec::new();
    let mut ckpt_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut ckpt_bytes = 0_u64;
    let page_count = checkpoint.records_pages.len();
    for ordinal in select_record_page_ordinals(page_count, MAX_SAMPLES_PER_SHARD) {
        let (records, _, page_decode_res) = read_record_page_with_wal_budget(
            blobs,
            shard_id,
            schema,
            indexed_through,
            checkpoint,
            ordinal,
            wal_budget,
        )
        .await?;
        let mut page_vecs = Vec::new();
        for (key, record) in records {
            if !wal_deletes.contains(&key)
                && !wal_upserts.contains_key(&key)
                && partition_map.is_none_or(|map| map.shard_for_key(&key) == shard_idx)
            {
                page_vecs.push(record.document.vector);
            }
        }
        let sampled = take_evenly_spaced(page_vecs, MAX_SAMPLES_PER_SHARD);
        let added_bytes = vecs_retained_bytes(&sampled);
        let next_bytes = ckpt_bytes.saturating_add(added_bytes);
        adjust_reservation(wal_budget, &mut ckpt_res, &mut ckpt_bytes, next_bytes)?;
        ckpt_vecs.extend(sampled);
        if ckpt_vecs.len() > MAX_SAMPLES_PER_SHARD * 2 {
            ckpt_vecs = take_evenly_spaced(ckpt_vecs, MAX_SAMPLES_PER_SHARD);
        }
        adjust_reservation(
            wal_budget,
            &mut ckpt_res,
            &mut ckpt_bytes,
            vecs_retained_bytes(&ckpt_vecs),
        )?;
        drop(page_decode_res);
    }
    Ok((ckpt_vecs, ckpt_res))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn replay_wal_sampling_overlay(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    entries: &[&WalRef],
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    track_deletes: bool,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(
    BTreeMap<String, Vec<f32>>,
    BTreeSet<String>,
    WalBatchReservation,
)> {
    let mut wal_upserts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut wal_deletes: BTreeSet<String> = BTreeSet::new();
    let mut overlay_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut overlay_bytes = 0_u64;
    if entries.is_empty() {
        return Ok((wal_upserts, wal_deletes, overlay_res));
    }

    let max_window_bytes =
        ((wal_budget.capacity_bytes() as u64) / 4).clamp(1, MAX_BATCH_BYTES as u64);
    let mut cursor = 0usize;
    while cursor < entries.len() {
        let mut window_end = cursor + 1;
        let mut window_declared_bytes = entries[cursor].object.bytes;
        while window_end < entries.len() && (window_end - cursor) < GLOBAL_TREE_WAL_FETCH_WINDOW {
            let next_bytes = entries[window_end].object.bytes;
            if window_declared_bytes.saturating_add(next_bytes) > max_window_bytes {
                break;
            }
            window_declared_bytes = window_declared_bytes.saturating_add(next_bytes);
            window_end += 1;
        }
        let window_entries = &entries[cursor..window_end];
        let mut window_res = wal_budget
            .try_reserve_bytes(window_declared_bytes)
            .map_err(Error::from)?;
        let tasks: Vec<(usize, usize, &ObjectRef)> = window_entries
            .iter()
            .enumerate()
            .map(|(idx, entry)| (idx, 0, &entry.object))
            .collect();
        let mut payloads: Vec<Option<Bytes>> = vec![None; window_entries.len()];
        for (idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
            payloads[idx] = Some(payload);
        }
        for (entry, maybe_payload) in window_entries.iter().zip(payloads) {
            let payload =
                maybe_payload.ok_or_else(|| corrupt("missing WAL payload for global tree"))?;
            let actual_len = payload.len() as u64;
            if actual_len > entry.object.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - entry.object.bytes)
                    .map_err(Error::from)?;
                window_res.absorb(extra);
            }
            let (batch, decode_res) =
                decode_wal_payload_budgeted(shard_id, schema, entry, &payload, wal_budget)?;
            drop(payload);
            for mutation in batch.mutations {
                match mutation {
                    Mutation::Upsert { document } => {
                        let owned = partition_map
                            .is_none_or(|map| map.shard_for_key(&document.key) == shard_idx);
                        let mut next_bytes = overlay_bytes;
                        if let Some((prev_key, prev_vec)) = wal_upserts.get_key_value(&document.key)
                        {
                            next_bytes = next_bytes
                                .saturating_sub(wal_upsert_entry_bytes(prev_key, prev_vec));
                        }
                        if let Some(prev_del) = wal_deletes.get(&document.key) {
                            next_bytes =
                                next_bytes.saturating_sub(wal_delete_entry_bytes(prev_del));
                        }
                        if owned {
                            next_bytes = next_bytes.saturating_add(wal_upsert_entry_bytes(
                                &document.key,
                                &document.vector,
                            ));
                            adjust_reservation(
                                wal_budget,
                                &mut overlay_res,
                                &mut overlay_bytes,
                                next_bytes,
                            )?;
                            wal_deletes.remove(&document.key);
                            wal_upserts.insert(document.key, document.vector);
                        } else {
                            if track_deletes {
                                next_bytes = next_bytes
                                    .saturating_add(wal_delete_entry_bytes(&document.key));
                            }
                            adjust_reservation(
                                wal_budget,
                                &mut overlay_res,
                                &mut overlay_bytes,
                                next_bytes,
                            )?;
                            wal_upserts.remove(&document.key);
                            if track_deletes {
                                wal_deletes.insert(document.key);
                            }
                        }
                    }
                    Mutation::Delete { key } => {
                        let mut next_bytes = overlay_bytes;
                        if let Some((prev_key, prev_vec)) = wal_upserts.get_key_value(&key) {
                            next_bytes = next_bytes
                                .saturating_sub(wal_upsert_entry_bytes(prev_key, prev_vec));
                        }
                        if let Some(prev_del) = wal_deletes.get(&key) {
                            next_bytes =
                                next_bytes.saturating_sub(wal_delete_entry_bytes(prev_del));
                        }
                        if track_deletes {
                            next_bytes = next_bytes.saturating_add(wal_delete_entry_bytes(&key));
                        }
                        adjust_reservation(
                            wal_budget,
                            &mut overlay_res,
                            &mut overlay_bytes,
                            next_bytes,
                        )?;
                        wal_upserts.remove(&key);
                        if track_deletes {
                            wal_deletes.insert(key);
                        }
                    }
                }
            }
            drop(decode_res);
        }
        drop(window_res);
        cursor = window_end;
    }
    Ok((wal_upserts, wal_deletes, overlay_res))
}

pub(super) async fn sample_shard_representatives_from_snapshot(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    snapshot: &Snapshot,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<Vec<f32>>, WalBatchReservation)> {
    let unindexed_wal = snapshot_has_unindexed_wal(snapshot);
    let rebalanced_map = partition_map.is_some_and(|map| map.map_version() > 1);
    if !unindexed_wal && !rebalanced_map {
        if let Some(manifest_ref) = &snapshot.manifest {
            let (mut checkpoint, checkpoint_res) = read_manifest_budgeted(
                blobs,
                shard_id,
                schema,
                manifest_ref.indexed_through,
                &manifest_ref.object,
                true,
                wal_budget,
            )
            .await?;
            if let Some((centers, centers_res)) =
                load_checkpoint_centers_budgeted(blobs, &mut checkpoint, wal_budget).await?
            {
                drop(checkpoint);
                drop(checkpoint_res);
                return Ok((centers, centers_res));
            }
            if !checkpoint.records_pages.is_empty() {
                let empty_upserts = BTreeMap::new();
                let empty_deletes = BTreeSet::new();
                let (vectors, mut ckpt_res) = sample_checkpoint_record_pages(
                    blobs,
                    shard_id,
                    shard_idx,
                    schema,
                    manifest_ref.indexed_through,
                    &checkpoint,
                    &empty_upserts,
                    &empty_deletes,
                    None,
                    wal_budget,
                )
                .await?;
                drop(checkpoint);
                drop(checkpoint_res);
                if !vectors.is_empty() {
                    let final_vecs = take_evenly_spaced(vectors, MAX_SAMPLES_PER_SHARD);
                    let mut held = ckpt_res.bytes();
                    adjust_reservation(
                        wal_budget,
                        &mut ckpt_res,
                        &mut held,
                        vecs_retained_bytes(&final_vecs),
                    )?;
                    return Ok((final_vecs, ckpt_res));
                }
            } else {
                drop(checkpoint);
                drop(checkpoint_res);
            }
        }

        if snapshot.wal.is_empty() {
            return Ok((
                Vec::new(),
                wal_budget.try_reserve_bytes(0).map_err(Error::from)?,
            ));
        }
        let wal_entries: Vec<&WalRef> = snapshot.wal.iter().collect();
        let (live, _, mut overlay_res) = replay_wal_sampling_overlay(
            blobs,
            shard_id,
            shard_idx,
            schema,
            &wal_entries,
            None,
            false,
            wal_budget,
        )
        .await?;
        let live_vecs: Vec<Vec<f32>> = live.into_values().collect();
        let final_vecs = take_evenly_spaced(live_vecs, MAX_SAMPLES_PER_SHARD);
        let mut held = overlay_res.bytes();
        adjust_reservation(
            wal_budget,
            &mut overlay_res,
            &mut held,
            vecs_retained_bytes(&final_vecs),
        )?;
        return Ok((final_vecs, overlay_res));
    }

    let indexed_through = snapshot.manifest.as_ref().map_or(0, |m| m.indexed_through);
    let unindexed_entries: Vec<&WalRef> = snapshot
        .wal
        .iter()
        .filter(|entry| entry.token.last_sequence > indexed_through)
        .collect();
    let (mut wal_upserts, mut wal_deletes, mut overlay_res) = replay_wal_sampling_overlay(
        blobs,
        shard_id,
        shard_idx,
        schema,
        &unindexed_entries,
        partition_map,
        snapshot.manifest.is_some(),
        wal_budget,
    )
    .await?;

    let mut ckpt_vecs = Vec::new();
    let mut ckpt_res = None;
    if let Some(manifest_ref) = &snapshot.manifest {
        let (mut checkpoint, checkpoint_res) = read_manifest_budgeted(
            blobs,
            shard_id,
            schema,
            manifest_ref.indexed_through,
            &manifest_ref.object,
            !rebalanced_map,
            wal_budget,
        )
        .await?;
        if !checkpoint.records_pages.is_empty() {
            if let Some(segments) = checkpoint.delta_segments.as_deref() {
                let (delta_upserts, delta_deletes, delta_res) = load_delta_vectors_budgeted(
                    blobs,
                    shard_id,
                    schema,
                    shard_idx,
                    segments,
                    partition_map,
                    &wal_upserts,
                    &wal_deletes,
                    wal_budget,
                )
                .await?;
                overlay_res.absorb(delta_res);
                wal_upserts.extend(delta_upserts);
                wal_deletes.extend(delta_deletes);
                let mut held = overlay_res.bytes();
                adjust_reservation(
                    wal_budget,
                    &mut overlay_res,
                    &mut held,
                    overlay_retained_bytes(&wal_upserts, &wal_deletes),
                )?;
            }
            let (vecs, res) = sample_checkpoint_record_pages(
                blobs,
                shard_id,
                shard_idx,
                schema,
                manifest_ref.indexed_through,
                &checkpoint,
                &wal_upserts,
                &wal_deletes,
                partition_map,
                wal_budget,
            )
            .await?;
            ckpt_vecs = vecs;
            ckpt_res = Some(res);
        } else if !rebalanced_map
            && let Some((centers, res)) =
                load_checkpoint_centers_budgeted(blobs, &mut checkpoint, wal_budget).await?
        {
            ckpt_vecs = centers;
            ckpt_res = Some(res);
        }
        drop(checkpoint);
        drop(checkpoint_res);
    }

    if let Some(res) = ckpt_res.take() {
        overlay_res.absorb(res);
    }
    let wal_vecs: Vec<Vec<f32>> = wal_upserts.into_values().collect();
    let final_vecs = match (ckpt_vecs.is_empty(), wal_vecs.is_empty()) {
        (true, true) => Vec::new(),
        (false, true) => take_evenly_spaced(ckpt_vecs, MAX_SAMPLES_PER_SHARD),
        (true, false) => take_evenly_spaced(wal_vecs, MAX_SAMPLES_PER_SHARD),
        (false, false) => {
            let wal_take = wal_vecs.len().clamp(1, (MAX_SAMPLES_PER_SHARD / 2).max(1));
            let ckpt_take = MAX_SAMPLES_PER_SHARD.saturating_sub(wal_take);
            let mut combined = take_evenly_spaced(ckpt_vecs, ckpt_take);
            combined.extend(take_evenly_spaced(wal_vecs, wal_take));
            combined
        }
    };
    let mut held = overlay_res.bytes();
    adjust_reservation(
        wal_budget,
        &mut overlay_res,
        &mut held,
        vecs_retained_bytes(&final_vecs),
    )?;
    Ok((final_vecs, overlay_res))
}

#[allow(clippy::too_many_arguments)]
fn snapshot_has_unindexed_wal(snapshot: &Snapshot) -> bool {
    let indexed_through = snapshot
        .manifest
        .as_ref()
        .map_or(0, |manifest| manifest.indexed_through);
    snapshot.cursor > indexed_through
        || snapshot
            .wal
            .iter()
            .any(|wal| wal.token.last_sequence > indexed_through)
}

fn validate_global_tree_build_params(
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<()> {
    if tenant.is_empty()
        || logical_index.is_empty()
        || shard_ids.is_empty()
        || shard_ids.len() > MAX_LOGICAL_SHARDS
        || l0_clusters == 0
        || l0_clusters > MAX_GLOBAL_READ_TREE_L0_CLUSTERS
        || multi_assign == 0
    {
        return Err(Error::Invalid(
            "invalid global read tree build parameters".into(),
        ));
    }
    for shard_id in shard_ids {
        if shard_id.tenant != tenant {
            return Err(Error::Invalid(
                "global read tree shard tenant mismatch".into(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<GlobalReadTreeHead> {
    build_and_publish_global_read_tree_with_partition_map(
        blobs,
        metadata,
        tenant,
        logical_index,
        schema,
        shard_ids,
        l0_clusters,
        multi_assign,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_with_partition_map(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
) -> Result<GlobalReadTreeHead> {
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs,
        metadata,
        tenant,
        logical_index,
        schema,
        shard_ids,
        l0_clusters,
        multi_assign,
        partition_map,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_with_partition_map_and_budget(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    let default_wal_budget;
    let wal_budget = match wal_budget {
        Some(budget) => budget,
        None => {
            default_wal_budget = decoded_wal_batch_budget(
                DEFAULT_WAL_BATCH_BUDGET_BYTES as u64,
                Arc::new(Metrics::default()),
            )?;
            &default_wal_budget
        }
    };

    let mut prior_state =
        load_prior_tree_manifest(blobs, tenant, logical_index, shard_ids, Some(wal_budget)).await?;
    if prior_state.head_present && prior_state.head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }

    let mut fetched_snapshots = futures::stream::iter(shard_ids.iter().enumerate().map(
        |(idx, shard_id)| async move {
            let snapshot = metadata.snapshot(shard_id).await?;
            let unindexed_wal = snapshot_has_unindexed_wal(&snapshot);
            let digest = if !unindexed_wal {
                snapshot
                    .manifest
                    .as_ref()
                    .map(|m| m.object.sha256.clone())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            Ok::<_, Error>((idx, snapshot, digest))
        },
    ))
    .buffer_unordered(SHARD_SAMPLE_CONCURRENCY);

    let mut snapshots: Vec<Option<(Snapshot, String)>> = vec![None; shard_ids.len()];
    while let Some((idx, snapshot, digest)) = fetched_snapshots.try_next().await? {
        snapshots[idx] = Some((snapshot, digest));
    }

    let expected_pm_version = partition_map.map(s3v_format::VirtualPartitionMap::map_version);
    let expected_pm_digest = partition_map.map(virtual_partition_map_digest);
    let same_partition_map = prior_state.manifest.as_ref().is_some_and(|pm| {
        pm.partition_map_version == expected_pm_version
            && pm.partition_map_digest == expected_pm_digest
    });

    let mut matched_shards = vec![false; shard_ids.len()];
    let mut matched_count = 0usize;
    if same_partition_map && let Some(pm) = prior_state.manifest.as_ref() {
        for (idx, entry) in snapshots.iter().enumerate() {
            let (_, current_digest) = entry.as_ref().expect("every shard snapshot fetched");
            if !current_digest.is_empty()
                && pm
                    .shard_manifest_digests
                    .get(idx)
                    .is_some_and(|cached_digest| cached_digest == current_digest)
            {
                matched_shards[idx] = true;
                matched_count += 1;
            }
        }
    }

    let mut retained_reps_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut cached_reps = if matched_count > 0 {
        let pm = prior_state
            .manifest
            .as_ref()
            .expect("matched_count > 0 requires prior_manifest");
        match fetch_and_decode_cached_shard_reps_budgeted(blobs, pm, schema.dimension, wal_budget)
            .await
        {
            Ok(res) => Some(res),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => None,
        }
    } else {
        None
    };

    let mut ordered_reps: Vec<Option<(Vec<Vec<f32>>, String)>> = vec![None; shard_ids.len()];
    let mut unmatched_indices = Vec::new();
    let mut changed_count = 0usize;
    let mut matched_cached_bytes = 0_u64;
    for idx in 0..shard_ids.len() {
        let (_, current_digest) = snapshots[idx]
            .as_ref()
            .expect("every shard snapshot fetched");
        if matched_shards[idx]
            && let Some((reps_list, _)) = cached_reps.as_mut()
            && let Some((cached_digest, reps)) = reps_list.get_mut(idx)
            && !cached_digest.is_empty()
            && cached_digest == current_digest
            && !reps.is_empty()
        {
            let taken = std::mem::take(reps);
            matched_cached_bytes = matched_cached_bytes.saturating_add(vecs_retained_bytes(&taken));
            ordered_reps[idx] = Some((taken, current_digest.clone()));
        } else {
            unmatched_indices.push(idx);
            if !matched_shards[idx] {
                changed_count += 1;
            }
        }
    }
    if let Some((reps_list, mut cached_res)) = cached_reps {
        drop(reps_list);
        let mut held = cached_res.bytes();
        adjust_reservation(wal_budget, &mut cached_res, &mut held, matched_cached_bytes)?;
        retained_reps_res.absorb(cached_res);
    }

    let changed_indices = unmatched_indices.clone();
    let snapshots_ref = &snapshots;
    let mut sampled_unmatched =
        futures::stream::iter(unmatched_indices.into_iter().map(|idx| async move {
            let shard_id = &shard_ids[idx];
            let (snapshot, current_digest) = snapshots_ref[idx]
                .as_ref()
                .expect("every shard snapshot fetched");
            let (reps, shard_res) = sample_shard_representatives_from_snapshot(
                blobs,
                shard_id,
                idx,
                schema,
                snapshot,
                partition_map,
                wal_budget,
            )
            .await?;
            Ok::<_, Error>((idx, reps, shard_res, current_digest.clone()))
        }))
        .buffer_unordered(SHARD_SAMPLE_CONCURRENCY);
    while let Some((idx, reps, shard_res, digest)) = sampled_unmatched.try_next().await? {
        retained_reps_res.absorb(shard_res);
        ordered_reps[idx] = Some((reps, digest));
    }

    let mut per_shard_reps = Vec::with_capacity(shard_ids.len());
    let mut shard_manifest_digests = Vec::with_capacity(shard_ids.len());
    for entry in ordered_reps {
        let (reps, digest) = entry.expect("every shard sampled");
        per_shard_reps.push(reps);
        shard_manifest_digests.push(digest);
    }

    let total_samples: usize = per_shard_reps.iter().map(Vec::len).sum();
    let eff_l0 = l0_clusters
        .clamp(1, MAX_GLOBAL_READ_TREE_L0_CLUSTERS)
        .min(total_samples.min(MAX_GLOBAL_TRAIN_SAMPLES));
    let eff_multi = if eff_l0 == 0 {
        0
    } else {
        multi_assign.clamp(1, eff_l0)
    };

    if changed_count == 0
        && total_samples > 0
        && same_partition_map
        && let Some(prior_head) = prior_state.head.as_ref()
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.shard_count == shard_ids.len()
        && pm.shard_ids == shard_ids
        && pm.l0_count == eff_l0
        && prior_head.multi_assign == Some(eff_multi)
        && pm.shard_manifest_digests == shard_manifest_digests
    {
        return Ok(prior_head.clone());
    }

    if shard_ids.len() >= 4
        && (1..=shard_ids.len() / 4).contains(&changed_count)
        && changed_indices.len() <= shard_ids.len() / 4
        && total_samples > 0
        && same_partition_map
        && let Some(prior_head) = prior_state.head.as_ref()
        && prior_head.multi_assign == Some(eff_multi)
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.shard_count == shard_ids.len()
        && pm.shard_ids == shard_ids
        && pm.l0_count == eff_l0
        && pm.coarse_shard_routing.len() == eff_l0
    {
        let prior_l0 = match fetch_and_decode_global_centers_budgeted(
            blobs,
            &pm.l0_centers,
            pm.l0_count,
            Some(wal_budget),
        )
        .await
        {
            Ok((centers, res)) => Some((centers, res)),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => None,
        };
        if let Some((prior_l0_centers, prior_l0_res)) = prior_l0
            && prior_l0_centers.len() == eff_l0
            && prior_l0_centers
                .iter()
                .all(|center| center.len() == schema.dimension)
        {
            let mut prior_manifest = prior_state
                .manifest
                .take()
                .expect("checked prior_state.manifest");
            let prior_routing = std::mem::take(&mut prior_manifest.coarse_shard_routing);
            drop(prior_manifest);
            let mut prior_routing_res = prior_state
                .manifest_res
                .take()
                .expect("wal_budget produces manifest reservation");
            prior_routing_res.shrink_to(coarse_routing_retained_bytes(&prior_routing));

            let delta_ws_bytes = delta_routing_workspace_bytes(
                &prior_routing,
                &per_shard_reps,
                &changed_indices,
                eff_l0,
                eff_multi,
                schema.dimension,
                false,
            );
            let delta_extra_res = wal_budget
                .try_reserve_bytes(delta_ws_bytes)
                .map_err(Error::from)?;
            let mut delta_routing_res = prior_routing_res;
            delta_routing_res.absorb(delta_extra_res);
            let delta_changed = changed_indices.clone();
            let routing_metric = schema.metric;
            #[cfg(test)]
            let gate_index = logical_index.to_owned();
            let (
                prior_l0_centers,
                prior_l0_res,
                returned_reps,
                returned_reps_res,
                updated_routing,
                delta_routing_res,
            ) = tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                let _exit_guard = blocking_worker_test_hooks::enter(
                    &gate_index,
                    blocking_worker_test_hooks::BlockingPhase::DeltaRouting,
                );
                let updated = apply_delta_routing_update(
                    routing_metric,
                    &prior_l0_centers,
                    &prior_routing,
                    &per_shard_reps,
                    &delta_changed,
                    eff_multi,
                );
                drop(prior_routing);
                let kept_routing_res = if let Some(ref routing) = updated {
                    delta_routing_res.shrink_to(coarse_routing_retained_bytes(routing));
                    Some(delta_routing_res)
                } else {
                    drop(delta_routing_res);
                    None
                };
                (
                    prior_l0_centers,
                    prior_l0_res,
                    per_shard_reps,
                    retained_reps_res,
                    updated,
                    kept_routing_res,
                )
            })
            .await
            .map_err(|_| Error::Dependency("global read tree delta routing failed".into()))?;
            per_shard_reps = returned_reps;
            retained_reps_res = returned_reps_res;
            if let Some(coarse_shard_routing) = updated_routing {
                return publish_global_read_tree(
                    blobs,
                    tenant,
                    logical_index,
                    schema,
                    shard_ids,
                    prior_l0_centers,
                    coarse_shard_routing,
                    per_shard_reps,
                    shard_manifest_digests,
                    eff_multi,
                    prior_state.head_etag,
                    partition_map,
                    Some(wal_budget),
                    prior_l0_res,
                    Some(retained_reps_res),
                    delta_routing_res,
                )
                .await;
            }
        }
    }

    let (precomputed_l0_centers, precomputed_l0_res) = if changed_count == 0
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.l0_count == eff_l0
    {
        match fetch_and_decode_global_centers_budgeted(
            blobs,
            &pm.l0_centers,
            pm.l0_count,
            Some(wal_budget),
        )
        .await
        {
            Ok((centers, res)) => (Some(centers), res),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };
    drop(prior_state.manifest.take());
    drop(prior_state.manifest_res.take());

    build_and_publish_global_read_tree_with_prior_centers(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        per_shard_reps,
        shard_manifest_digests,
        l0_clusters,
        multi_assign,
        precomputed_l0_centers,
        precomputed_l0_res,
        prior_state.head_etag,
        prior_state.head_present,
        partition_map,
        Some(wal_budget),
        Some(retained_reps_res),
    )
    .await
}

/// Build and publish a Global Read Tree directly from caller-supplied per-shard
/// representative vectors (for example, L0 centroids retained during bulk loading),
/// avoiding extra S3 shard manifest reads while caching per-shard representatives for
/// incremental rebuilds.
#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_from_representatives(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<GlobalReadTreeHead> {
    build_and_publish_global_read_tree_from_representatives_with_partition_map(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        per_shard_reps,
        shard_manifest_digests,
        l0_clusters,
        multi_assign,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_from_representatives_with_partition_map(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
    let (prior_head_etag, prior_head_present) = match blobs.read_global_tree_head(&head_key).await?
    {
        Some((_, etag)) => (etag, true),
        None => (None, false),
    };
    if prior_head_present && prior_head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }
    build_and_publish_global_read_tree_with_prior_centers(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        per_shard_reps,
        shard_manifest_digests,
        l0_clusters,
        multi_assign,
        None,
        None,
        prior_head_etag,
        prior_head_present,
        partition_map,
        None,
        None,
    )
    .await
}

struct ShardGroupScratch {
    best: Vec<f64>,
    visited: Vec<bool>,
    touched: Vec<usize>,
}

impl ShardGroupScratch {
    fn new(g_count: usize) -> Self {
        Self {
            best: vec![f64::INFINITY; g_count],
            visited: vec![false; g_count],
            touched: Vec::with_capacity(g_count),
        }
    }
}

fn collect_shard_group_dists(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    eff_multi: usize,
    reps: &[Vec<f32>],
    scratch: &mut ShardGroupScratch,
    mut emit: impl FnMut(u16, f64),
) {
    for vec in reps {
        for (g, dist) in
            s3v_index::rank_centers_with_distances(routing_metric, centers, vec, eff_multi)
        {
            if !scratch.visited[g] {
                scratch.visited[g] = true;
                scratch.touched.push(g);
                scratch.best[g] = dist;
            } else if dist < scratch.best[g] {
                scratch.best[g] = dist;
            }
        }
    }
    for g in scratch.touched.drain(..) {
        emit(g as u16, scratch.best[g]);
        scratch.visited[g] = false;
    }
}

fn min_dist_to_center(routing_metric: Metric, center: &[f64], reps: &[Vec<f32>]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for vec in reps {
        let coords = s3v_index::coordinates(routing_metric, vec);
        let dist = s3v_index::squared_distance(center, &coords);
        best = Some(match best {
            Some(prev) if prev <= dist => prev,
            _ => dist,
        });
    }
    best
}

pub(super) fn apply_delta_routing_update(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    prior_routing: &[Vec<usize>],
    per_shard_reps: &[Vec<Vec<f32>>],
    changed_indices: &[usize],
    eff_multi: usize,
) -> Option<Vec<Vec<usize>>> {
    let g_count = centers.len();
    let shard_count = per_shard_reps.len();
    if g_count == 0
        || prior_routing.len() != g_count
        || u16::try_from(g_count.saturating_sub(1)).is_err()
        || u32::try_from(shard_count.saturating_sub(1)).is_err()
    {
        return None;
    }
    let mut is_changed = vec![false; shard_count];
    for &idx in changed_indices {
        if idx >= shard_count {
            return None;
        }
        is_changed[idx] = true;
    }

    let mut scratch = ShardGroupScratch::new(g_count);

    let delta_cap: usize = changed_indices
        .iter()
        .map(|&idx| {
            per_shard_reps[idx]
                .len()
                .saturating_mul(eff_multi)
                .min(g_count)
        })
        .sum();
    let mut delta_triples = Vec::with_capacity(delta_cap);
    for &shard_idx in changed_indices {
        let shard_u32 = shard_idx as u32;
        collect_shard_group_dists(
            routing_metric,
            centers,
            eff_multi,
            &per_shard_reps[shard_idx],
            &mut scratch,
            |group, dist| {
                delta_triples.push(GroupShardDist {
                    dist,
                    shard_idx: shard_u32,
                    group,
                });
            },
        );
    }
    delta_triples.sort_unstable_by(|a, b| {
        a.group
            .cmp(&b.group)
            .then_with(|| a.dist.total_cmp(&b.dist))
            .then_with(|| a.shard_idx.cmp(&b.shard_idx))
    });

    let mut unchanged_scores: Vec<Option<Vec<(u16, f64)>>> = vec![None; shard_count];
    let mut updated = Vec::with_capacity(g_count);
    let mut delta_cursor = 0usize;
    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(shard_count);

    for (g, prior_group) in prior_routing.iter().enumerate() {
        let g_u16 = g as u16;
        let start = delta_cursor;
        while delta_cursor < delta_triples.len() && delta_triples[delta_cursor].group == g_u16 {
            delta_cursor += 1;
        }
        let delta_slice = &delta_triples[start..delta_cursor];

        if delta_slice.is_empty() {
            let remaining_count = prior_group
                .iter()
                .filter(|&&s| s < shard_count && !is_changed[s])
                .count();
            let mut remaining = Vec::with_capacity(remaining_count);
            remaining.extend(
                prior_group
                    .iter()
                    .copied()
                    .filter(|&s| s < shard_count && !is_changed[s]),
            );
            updated.push(remaining);
            continue;
        }
        if !prior_group
            .iter()
            .any(|&s| s < shard_count && !is_changed[s])
        {
            updated.push(delta_slice.iter().map(|e| e.shard_idx as usize).collect());
            continue;
        }

        entries.clear();
        for shard_idx in prior_group
            .iter()
            .copied()
            .filter(|&s| s < shard_count && !is_changed[s])
        {
            let shard_groups = unchanged_scores[shard_idx].get_or_insert_with(|| {
                let cap = per_shard_reps[shard_idx]
                    .len()
                    .saturating_mul(eff_multi)
                    .min(g_count);
                let mut pairs = Vec::with_capacity(cap);
                collect_shard_group_dists(
                    routing_metric,
                    centers,
                    eff_multi,
                    &per_shard_reps[shard_idx],
                    &mut scratch,
                    |group, dist| pairs.push((group, dist)),
                );
                pairs.sort_unstable_by_key(|&(group, _)| group);
                pairs
            });
            let dist = match shard_groups.binary_search_by_key(&g_u16, |&(group, _)| group) {
                Ok(pos) => shard_groups[pos].1,
                Err(_) => {
                    min_dist_to_center(routing_metric, &centers[g], &per_shard_reps[shard_idx])?
                }
            };
            entries.push((shard_idx, dist));
        }
        for entry in delta_slice {
            entries.push((entry.shard_idx as usize, entry.dist));
        }
        entries.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        updated.push(entries.iter().map(|&(s, _)| s).collect());
    }
    Some(updated)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn publish_global_read_tree(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    global_l0_centers: Vec<Vec<f64>>,
    coarse_shard_routing: Vec<Vec<usize>>,
    raw_per_shard: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    eff_multi: usize,
    prior_head_etag: Option<String>,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
    l0_centers_res: Option<WalBatchReservation>,
    retained_reps_res: Option<WalBatchReservation>,
    routing_res: Option<WalBatchReservation>,
) -> Result<GlobalReadTreeHead> {
    let g_count = global_l0_centers.len();
    let tree_uuid = uuid::Uuid::new_v4().to_string();
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let tree_prefix = format!("{base_prefix}/{tree_uuid}");
    let l0_centers = upload_center_chunks(
        blobs,
        &format!("{tree_prefix}/l0-centers"),
        &global_l0_centers,
        schema.dimension,
        wal_budget,
    )
    .await?;
    drop(global_l0_centers);
    drop(l0_centers_res);

    let (cached_digests, shard_rep_counts, shard_rep_objects) =
        if !shard_manifest_digests.is_empty() {
            let (counts, rep_refs) = upload_shard_reps_f32_streamed(
                blobs,
                &format!("{tree_prefix}/shard-reps"),
                &raw_per_shard,
                schema.dimension,
                wal_budget,
            )
            .await?;
            if rep_refs.is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                (shard_manifest_digests, counts, rep_refs)
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
    drop(raw_per_shard);
    drop(retained_reps_res);

    let created_at_ms = now_epoch_ms()?;
    let manifest = GlobalReadTreeManifest {
        format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
        tenant: tenant.to_string(),
        logical_index: logical_index.to_string(),
        shard_count: shard_ids.len(),
        shard_ids: shard_ids.to_vec(),
        l0_count: g_count,
        l0_centers,
        coarse_shard_routing,
        shard_manifest_digests: cached_digests,
        shard_rep_counts,
        shard_rep_objects,
        partition_map_version: partition_map.map(s3v_format::VirtualPartitionMap::map_version),
        partition_map_digest: partition_map.map(virtual_partition_map_digest),
        created_at_ms,
    };
    validate_tree_manifest(&manifest, tenant, logical_index, &tree_uuid)?;
    let manifest_key = format!("{tree_prefix}/manifest");
    let (manifest_bytes, manifest_res) =
        encode_global_tree_manifest_budgeted(&manifest, wal_budget)?;
    let manifest_ref = blobs.put(&manifest_key, manifest_bytes).await?;
    checked_reference(&manifest_ref, &manifest_key)?;
    drop(manifest);
    drop(routing_res);
    drop(manifest_res);

    let head = GlobalReadTreeHead {
        tree_uuid,
        manifest: manifest_ref,
        shard_count: shard_ids.len(),
        updated_at_ms: now_epoch_ms()?,
        multi_assign: Some(eff_multi),
    };
    let head_key = format!("{base_prefix}/head");
    let (head_bytes, head_res) = encode_global_tree_head_budgeted(&head, wal_budget)?;
    blobs
        .cas_put_global_tree_head(&head_key, head_bytes, prior_head_etag.as_deref())
        .await?;
    drop(head_res);
    Ok(head)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_and_publish_global_read_tree_with_prior_centers(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
    precomputed_l0_centers: Option<Vec<Vec<f64>>>,
    precomputed_l0_res: Option<WalBatchReservation>,
    prior_head_etag: Option<String>,
    prior_head_present: bool,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
    retained_reps_res: Option<WalBatchReservation>,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    if per_shard_reps.len() != shard_ids.len()
        || (!shard_manifest_digests.is_empty() && shard_manifest_digests.len() != shard_ids.len())
    {
        return Err(Error::Invalid(
            "invalid global read tree build parameters".into(),
        ));
    }
    if prior_head_present && prior_head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }

    let shard_reps: Vec<(usize, Vec<Vec<f32>>)> = per_shard_reps.into_iter().enumerate().collect();
    let total_reps: usize = shard_reps.iter().map(|(_, reps)| reps.len()).sum();
    if total_reps == 0 {
        return Err(Error::Invalid(
            "global read tree requires at least one live vector or centroid".into(),
        ));
    }
    let planned_train_count = total_reps.min(MAX_GLOBAL_TRAIN_SAMPLES);
    let eff_l0 = l0_clusters
        .clamp(1, MAX_GLOBAL_READ_TREE_L0_CLUSTERS)
        .min(planned_train_count);
    let (global_l0_centers, l0_centers_res) = match precomputed_l0_centers {
        Some(centers) if centers.len() == eff_l0 => (centers, precomputed_l0_res),
        _ => {
            drop(precomputed_l0_res);
            let f32_vec_bytes = (schema.dimension as u64)
                .saturating_mul(size_of::<f32>() as u64)
                .saturating_add(24);
            let planned_train_bytes = (planned_train_count as u64).saturating_mul(f32_vec_bytes);
            let workspace_bytes = s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(
                planned_train_count,
                eff_l0,
                schema.dimension,
            );
            let mut train_res = wal_budget
                .map(|b| {
                    b.try_reserve_bytes(planned_train_bytes.saturating_add(workspace_bytes))
                        .map_err(Error::from)
                })
                .transpose()?;
            let f64_vec_bytes = (schema.dimension as u64)
                .saturating_mul(size_of::<f64>() as u64)
                .saturating_add(24);
            let centers_res = wal_budget
                .map(|b| {
                    b.try_reserve_bytes((eff_l0 as u64).saturating_mul(f64_vec_bytes))
                        .map_err(Error::from)
                })
                .transpose()?;
            let train_samples =
                sample_global_training_representatives(&shard_reps, MAX_GLOBAL_TRAIN_SAMPLES);
            if let Some(res) = train_res.as_mut() {
                let actual_workspace = s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(
                    train_samples.len(),
                    eff_l0,
                    schema.dimension,
                );
                res.shrink_to(vecs_retained_bytes(&train_samples).saturating_add(actual_workspace));
            }
            let train_options = s3v_index::HierarchicalTrainingOptions {
                l0_clusters: eff_l0,
                l1_per_l0: 1,
                samples_per_centroid: 32,
                ..s3v_index::HierarchicalTrainingOptions::default()
            };
            let train_schema = schema.clone();
            #[cfg(test)]
            let gate_train_index = logical_index.to_owned();
            tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                let _exit_guard = blocking_worker_test_hooks::enter(
                    &gate_train_index,
                    blocking_worker_test_hooks::BlockingPhase::CentroidTraining,
                );
                let _train_res = train_res;
                let res = s3v_index::HierarchicalCentroids::train_l0_only(
                    &train_schema,
                    &train_samples,
                    train_options,
                )?;
                drop(train_samples);
                drop(_train_res);
                Ok::<_, Error>((res, centers_res))
            })
            .await
            .map_err(|_| Error::Dependency("global read tree centroid training failed".into()))??
        }
    };
    let g_count = global_l0_centers.len();
    if g_count == 0 || g_count > MAX_GLOBAL_READ_TREE_L0_CLUSTERS {
        return Err(corrupt(
            "global read tree produced invalid L0 centroid count",
        ));
    }
    let eff_multi = multi_assign.clamp(1, g_count);

    let routing_metric = schema.metric;
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 16)
        .min(shard_reps.len().max(1));
    let max_assoc: usize = shard_reps
        .iter()
        .map(|(_, reps)| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let routing_ws_bytes =
        coarse_routing_workspace_bytes(max_assoc, g_count, eff_multi, workers, schema.dimension);
    let mut routing_res = wal_budget
        .map(|b| b.try_reserve_bytes(routing_ws_bytes).map_err(Error::from))
        .transpose()?;
    #[cfg(test)]
    let gate_coarse_index = logical_index.to_owned();
    let (
        global_l0_centers,
        l0_centers_res,
        coarse_shard_routing,
        routing_res,
        shard_reps,
        retained_reps_res,
    ) = tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        let _exit_guard = blocking_worker_test_hooks::enter(
            &gate_coarse_index,
            blocking_worker_test_hooks::BlockingPhase::CoarseRouting,
        );
        // Track minimum squared distance from any representative in `shard_idx` to group `g`.
        let chunk_size = shard_reps.len().div_ceil(workers).max(1);
        let partial_lists: Vec<Vec<GroupShardDist>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shard_reps
                .chunks(chunk_size)
                .map(|chunk| {
                    let centers = &global_l0_centers;
                    scope.spawn(move || {
                        let chunk_cap: usize = chunk
                            .iter()
                            .map(|(_, reps)| reps.len().saturating_mul(eff_multi).min(g_count))
                            .sum();
                        let mut local = Vec::with_capacity(chunk_cap);
                        let mut scratch = ShardGroupScratch::new(g_count);
                        for &(shard_idx, ref reps) in chunk {
                            let shard_u32 = shard_idx as u32;
                            collect_shard_group_dists(
                                routing_metric,
                                centers,
                                eff_multi,
                                reps,
                                &mut scratch,
                                |group, dist| {
                                    local.push(GroupShardDist {
                                        dist,
                                        shard_idx: shard_u32,
                                        group,
                                    });
                                },
                            );
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("coarse shard routing worker"))
                .collect()
        });
        let total_assoc: usize = partial_lists.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total_assoc);
        for part in partial_lists {
            all.extend(part);
        }
        all.sort_unstable_by(|a, b| {
            a.group
                .cmp(&b.group)
                .then_with(|| a.dist.total_cmp(&b.dist))
                .then_with(|| a.shard_idx.cmp(&b.shard_idx))
        });
        let mut group_counts = vec![0usize; g_count];
        for entry in &all {
            group_counts[entry.group as usize] += 1;
        }
        let mut coarse_shard_routing: Vec<Vec<usize>> =
            group_counts.into_iter().map(Vec::with_capacity).collect();
        for entry in all {
            coarse_shard_routing[entry.group as usize].push(entry.shard_idx as usize);
        }
        if let Some(reservation) = routing_res.as_mut() {
            reservation.shrink_to(coarse_routing_retained_bytes(&coarse_shard_routing));
        }
        (
            global_l0_centers,
            l0_centers_res,
            coarse_shard_routing,
            routing_res,
            shard_reps,
            retained_reps_res,
        )
    })
    .await
    .map_err(|_| Error::Dependency("global read tree coarse shard routing failed".into()))?;
    let raw_per_shard: Vec<Vec<Vec<f32>>> = shard_reps.into_iter().map(|(_, r)| r).collect();

    publish_global_read_tree(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        global_l0_centers,
        coarse_shard_routing,
        raw_per_shard,
        shard_manifest_digests,
        eff_multi,
        prior_head_etag,
        partition_map,
        wal_budget,
        l0_centers_res,
        retained_reps_res,
        routing_res,
    )
    .await
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalTreeOrphanScanReport {
    pub scanned: usize,
    pub deleted: usize,
    pub skipped_young: usize,
    pub skipped_protected: usize,
    pub truncated: bool,
    pub next_after: Option<String>,
}

async fn read_active_global_tree_prefix(
    blobs: &crate::storage::ObjectStoreBlob,
    base_prefix: &str,
    head_key: &str,
) -> Result<Option<String>> {
    let Some((head_bytes, _)) = blobs.read_global_tree_head(head_key).await? else {
        return Ok(None);
    };
    let head: GlobalReadTreeHead = decode(&head_bytes)?;
    if uuid::Uuid::parse_str(&head.tree_uuid)
        .ok()
        .is_none_or(|parsed| parsed.to_string() != head.tree_uuid)
    {
        return Err(corrupt("global read tree head UUID invalid"));
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    checked_reference(&head.manifest, &expected_manifest_key)?;
    Ok(Some(format!("{base_prefix}/{}/", head.tree_uuid)))
}

fn page_has_aged_global_tree_candidate(
    entries: &[object_store::ObjectMeta],
    exact_prefix: &str,
    head_key: &str,
    active_prefix: Option<&str>,
    now_ms: u64,
) -> Result<bool> {
    for row in entries {
        let key = row.location.as_ref();
        if !key.starts_with(exact_prefix)
            || key == head_key
            || active_prefix.is_some_and(|prefix| key.starts_with(prefix))
            || s3v_format::layout::validate_global_read_tree_key(key).is_err()
        {
            continue;
        }
        let last_modified_ms: u64 = row
            .last_modified
            .timestamp_millis()
            .try_into()
            .map_err(|_| corrupt("invalid global read tree object timestamp"))?;
        if now_ms >= last_modified_ms
            && now_ms - last_modified_ms >= crate::storage::ORPHAN_GRACE_MS
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Reclaim aged superseded global read tree artifacts for one logical index,
/// protecting active `head`, active `head.tree_uuid/*`, and objects younger than `ORPHAN_GRACE`.
pub async fn scan_global_tree_orphans(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
) -> Result<GlobalTreeOrphanScanReport> {
    scan_global_tree_orphans_from(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        None,
    )
    .await
}

const DEFAULT_GLOBAL_TREE_LIST_PAGE: usize = 256;

pub async fn scan_global_tree_orphans_from(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    initial_after: Option<&str>,
) -> Result<GlobalTreeOrphanScanReport> {
    scan_global_tree_orphans_with_page_size_and_deadline_from(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        DEFAULT_GLOBAL_TREE_LIST_PAGE,
        initial_after,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn scan_global_tree_orphans_from_with_deadline(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    initial_after: Option<&str>,
    deadline: Option<tokio::time::Instant>,
) -> Result<GlobalTreeOrphanScanReport> {
    scan_global_tree_orphans_with_page_size_and_deadline_from(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        DEFAULT_GLOBAL_TREE_LIST_PAGE,
        initial_after,
        deadline,
    )
    .await
}

#[cfg(test)]
pub(super) async fn scan_global_tree_orphans_with_page_size(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    page_size: usize,
) -> Result<GlobalTreeOrphanScanReport> {
    scan_global_tree_orphans_with_page_size_from(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        page_size,
        None,
    )
    .await
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn scan_global_tree_orphans_with_page_size_from(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    page_size: usize,
    initial_after: Option<&str>,
) -> Result<GlobalTreeOrphanScanReport> {
    scan_global_tree_orphans_with_page_size_and_deadline_from(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        page_size,
        initial_after,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn scan_global_tree_orphans_with_page_size_and_deadline_from(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    page_size: usize,
    initial_after: Option<&str>,
    deadline: Option<tokio::time::Instant>,
) -> Result<GlobalTreeOrphanScanReport> {
    s3v_format::layout::validate_resource_id(tenant)?;
    s3v_format::layout::validate_resource_id(logical_index)?;

    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let exact_prefix = format!("{base_prefix}/");
    let list_prefix = object_store::path::Path::from(base_prefix.as_str());

    let mut last_completed_key: Option<String> = initial_after.map(ToOwned::to_owned);
    let mut report = GlobalTreeOrphanScanReport::default();
    if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
        report.truncated = true;
        report.next_after = last_completed_key;
        return Ok(report);
    }

    let initial_active = read_active_global_tree_prefix(blobs, &base_prefix, &head_key).await?;
    let mut remaining_budget = max_listed.max(1);
    let page_limit = page_size.max(1);
    let mut after: Option<object_store::path::Path> = initial_after
        .map(object_store::path::Path::parse)
        .transpose()
        .map_err(|_| corrupt("invalid global read tree listing cursor path"))?;

    loop {
        if remaining_budget == 0 || deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
            report.truncated = true;
            report.next_after = last_completed_key;
            break;
        }
        let batch_limit = remaining_budget.min(page_limit);
        let page = blobs
            .list_prefix_page(&list_prefix, after.as_ref(), batch_limit)
            .await?;
        remaining_budget = remaining_budget.saturating_sub(page.entries.len());
        if page.entries.is_empty() {
            report.next_after = None;
            break;
        }
        // Exclusive-offset cursor pagination relies on ascending UTF-8 key order across pages
        // (provided by S3/Spaces ListObjectsV2, InMemory, and StripedObjectStore::merge_list_streams);
        // the page_ordered check catches within-page violations and resets next_after to None.
        let page_ordered = after
            .as_ref()
            .is_none_or(|a| page.entries[0].location.as_ref() > a.as_ref())
            && page
                .entries
                .windows(2)
                .all(|w| w[0].location.as_ref() < w[1].location.as_ref());
        if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
            report.truncated = true;
            report.next_after = if page_ordered {
                last_completed_key
            } else {
                None
            };
            break;
        }

        let has_aged = page_has_aged_global_tree_candidate(
            &page.entries,
            &exact_prefix,
            &head_key,
            initial_active.as_deref(),
            now_ms,
        )?;
        let latest_active = if has_aged {
            read_active_global_tree_prefix(blobs, &base_prefix, &head_key).await?
        } else {
            None
        };

        for row in page.entries {
            if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                report.truncated = true;
                report.next_after = if page_ordered {
                    last_completed_key
                } else {
                    None
                };
                return Ok(report);
            }
            let key = row.location.to_string();
            if !key.starts_with(&exact_prefix) {
                last_completed_key = Some(key);
                continue;
            }
            report.scanned += 1;
            if key == head_key
                || initial_active
                    .as_deref()
                    .is_some_and(|prefix| key.starts_with(prefix))
                || latest_active
                    .as_deref()
                    .is_some_and(|prefix| key.starts_with(prefix))
                || s3v_format::layout::validate_global_read_tree_key(&key).is_err()
            {
                report.skipped_protected += 1;
                last_completed_key = Some(key);
                continue;
            }
            let last_modified_ms: u64 = row
                .last_modified
                .timestamp_millis()
                .try_into()
                .map_err(|_| corrupt("invalid global read tree object timestamp"))?;
            if now_ms < last_modified_ms
                || now_ms - last_modified_ms < crate::storage::ORPHAN_GRACE_MS
            {
                report.skipped_young += 1;
                last_completed_key = Some(key);
                continue;
            }
            if report.deleted >= max_deletes {
                // Stop before this undeleted candidate so the next pass resumes here
                // without skipping an uninspected/undeleted key.
                report.truncated = true;
                report.next_after = if page_ordered {
                    last_completed_key
                } else {
                    None
                };
                return Ok(report);
            }
            blobs
                .delete_global_tree_orphan(tenant, logical_index, &key, now_ms, last_modified_ms)
                .await?;
            report.deleted += 1;
            last_completed_key = Some(key);
        }

        if !page.has_more {
            report.next_after = None;
            break;
        }
        if !page_ordered {
            report.truncated = true;
            report.next_after = None;
            break;
        }
        after = last_completed_key
            .as_deref()
            .map(object_store::path::Path::parse)
            .transpose()
            .map_err(|_| corrupt("invalid global read tree listing cursor path"))?;
    }

    Ok(report)
}
