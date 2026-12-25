//! Bounded L1 delta record/tombstone segments layered atop a Format 16 L2 hierarchical checkpoint.
use super::{
    MAX_BATCH_BYTES, adjust_wal_reservation, checked_reference, corrupt, decode,
    fetch_refs_bounded, packed_vectors, page_budget::BuildPageBudget,
    record_page_decode_workspace_bytes, validate_record,
};
use crate::{
    Error, Result,
    model::{IndexId, IndexSchema, ObjectRef, VersionedDocument},
    query::{
        self,
        snapshot::{SharedWalBatchBudget, WalBatchReservation},
    },
    storage::BlobStore,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use s3v_format::{
    checkpoint::{PageFilter, RecordPageRange},
    layout::{MAX_L1_DELTA_PAGES_PER_SEGMENT, MAX_L1_DELTA_SEGMENTS},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const DELTA_UPLOAD_WIDTH: usize = 4;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeltaSegmentRef {
    pub(crate) segment: usize,
    pub(crate) base_through: u64,
    pub(crate) through: u64,
    pub(crate) records_pages: Vec<ObjectRef>,
    pub(crate) record_page_ranges: Vec<RecordPageRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tombstones: Option<ObjectRef>,
    pub(crate) record_count: u64,
    pub(crate) tombstone_count: u64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TombstonePayload {
    index: IndexId,
    segment: usize,
    base_through: u64,
    through: u64,
    keys: Vec<String>,
}

pub(super) fn validate_delta_segments(
    id: &IndexId,
    cursor: u64,
    segments: &[DeltaSegmentRef],
) -> Result<()> {
    if segments.is_empty() || segments.len() > MAX_L1_DELTA_SEGMENTS {
        return Err(corrupt("delta_segments count out of bounds"));
    }
    let base_prefix = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
    let mut prev_through: Option<u64> = None;
    for (idx, seg) in segments.iter().enumerate() {
        if seg.segment != idx
            || seg.base_through >= seg.through
            || seg.through > cursor
            || prev_through.is_some_and(|prev| prev > seg.base_through)
        {
            return Err(corrupt("delta segment watermark or ordinal mismatch"));
        }
        if seg.records_pages.len() != seg.record_page_ranges.len()
            || seg.records_pages.len() > MAX_L1_DELTA_PAGES_PER_SEGMENT
            || (seg.record_count == 0 && seg.tombstone_count == 0)
            || seg.tombstones.is_some() != (seg.tombstone_count > 0)
            || !seg.records_pages.is_empty() != (seg.record_count > 0)
        {
            return Err(corrupt("delta segment shape mismatch"));
        }

        let mut prev_last: Option<&str> = None;
        for (page_idx, (reference, range)) in seg
            .records_pages
            .iter()
            .zip(&seg.record_page_ranges)
            .enumerate()
        {
            let expected_suffix = format!("/l1-deltas/{idx}/records/{page_idx}");
            if !reference.key.starts_with(&base_prefix)
                || !reference.key.ends_with(&expected_suffix)
                || crate::storage::deletion_path(id, reference).is_err()
                || checked_reference(reference, &reference.key).is_err()
            {
                return Err(corrupt("invalid delta segment record reference"));
            }
            if query::validate_key(range.first()).is_err()
                || query::validate_key(range.last()).is_err()
                || range.first() > range.last()
                || prev_last.is_some_and(|last| last >= range.first())
                || !(1..=MAX_BATCH_BYTES as u64).contains(&range.plaintext_bytes())
            {
                return Err(corrupt("invalid or overlapping delta record range"));
            }
            prev_last = Some(range.last());
        }

        if let Some(tomb_ref) = &seg.tombstones {
            let expected_suffix = format!("/l1-deltas/{idx}/tombstones");
            if !tomb_ref.key.starts_with(&base_prefix)
                || !tomb_ref.key.ends_with(&expected_suffix)
                || crate::storage::deletion_path(id, tomb_ref).is_err()
                || checked_reference(tomb_ref, &tomb_ref.key).is_err()
            {
                return Err(corrupt("invalid delta segment tombstone reference"));
            }
        }
        prev_through = Some(seg.through);
    }
    Ok(())
}

pub(super) fn collect_delta_references(segments: &[DeltaSegmentRef]) -> Vec<ObjectRef> {
    let mut out = Vec::new();
    for seg in segments {
        out.extend(seg.records_pages.iter().cloned());
        if let Some(tomb) = &seg.tombstones {
            out.push(tomb.clone());
        }
    }
    out
}

pub(super) async fn load_delta_overlay(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    segments: &[DeltaSegmentRef],
) -> Result<(BTreeSet<String>, BTreeMap<String, VersionedDocument>)> {
    load_delta_overlay_filtered(store, id, schema, segments, None).await
}

pub(super) async fn load_delta_overlay_for_keys(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    segments: &[DeltaSegmentRef],
    wanted_keys: &BTreeSet<&str>,
) -> Result<(BTreeSet<String>, BTreeMap<String, VersionedDocument>)> {
    load_delta_overlay_filtered(store, id, schema, segments, Some(wanted_keys)).await
}

#[allow(clippy::ptr_arg)]
pub(super) fn overlay_upsert_entry_bytes(key: &String, vector: &Vec<f32>) -> u64 {
    (key.capacity() as u64)
        .saturating_add((vector.capacity() as u64).saturating_mul(size_of::<f32>() as u64))
        .saturating_add((size_of::<String>() + size_of::<Vec<f32>>() + 64) as u64)
}

#[allow(clippy::ptr_arg)]
pub(super) fn overlay_delete_entry_bytes(key: &String) -> u64 {
    (key.capacity() as u64).saturating_add((size_of::<String>() + 48) as u64)
}

#[cfg(feature = "lexical-search")]
fn json_value_heap_bytes(value: &serde_json::Value) -> u64 {
    let mut total = 0_u64;
    let mut stack = vec![value];
    while let Some(current) = stack.pop() {
        match current {
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
            serde_json::Value::String(s) => {
                total = total.saturating_add(s.capacity() as u64);
            }
            serde_json::Value::Array(items) => {
                total = total.saturating_add((items.capacity() as u64).saturating_mul(size_of::<
                    serde_json::Value,
                >(
                )
                    as u64));
                stack.extend(items);
            }
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    total = total.saturating_add(k.capacity() as u64).saturating_add(
                        (size_of::<String>() + size_of::<serde_json::Value>() + 32) as u64,
                    );
                    stack.push(v);
                }
            }
        }
    }
    total
}

#[cfg(feature = "lexical-search")]
#[allow(clippy::ptr_arg)]
pub(super) fn overlay_versioned_doc_bytes(map_key: &String, doc: &VersionedDocument) -> u64 {
    let text_bytes = doc.document.text.as_ref().map_or(0_u64, |t| {
        (t.capacity() as u64).saturating_add(size_of::<String>() as u64)
    });
    let meta_bytes = doc.document.metadata.iter().fold(0_u64, |acc, (k, v)| {
        acc.saturating_add(k.capacity() as u64)
            .saturating_add(json_value_heap_bytes(v))
            .saturating_add((size_of::<String>() + size_of::<serde_json::Value>() + 48) as u64)
    });
    (map_key.capacity() as u64)
        .saturating_add(doc.document.key.capacity() as u64)
        .saturating_add(
            (doc.document.vector.capacity() as u64).saturating_mul(size_of::<f32>() as u64),
        )
        .saturating_add(text_bytes)
        .saturating_add(meta_bytes)
        .saturating_add((size_of::<String>() + size_of::<VersionedDocument>() + 64) as u64)
}

#[cfg(feature = "lexical-search")]
pub(crate) fn lexical_delta_overlay_resident_bytes(
    superseded: &BTreeSet<String>,
    upserts: &BTreeMap<String, VersionedDocument>,
) -> usize {
    let mut total = 0_u64;
    for key in superseded {
        total = total.saturating_add(overlay_delete_entry_bytes(key));
    }
    for (key, doc) in upserts {
        total = total.saturating_add(overlay_versioned_doc_bytes(key, doc));
    }
    usize::try_from(total).unwrap_or(usize::MAX)
}

#[cfg(feature = "lexical-search")]
pub(super) async fn load_delta_overlay_budgeted(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    segments: &[DeltaSegmentRef],
    wal_budget: &SharedWalBatchBudget,
) -> Result<(
    BTreeSet<String>,
    BTreeMap<String, VersionedDocument>,
    WalBatchReservation,
    WalBatchReservation,
)> {
    let mut tombstones: BTreeSet<String> = BTreeSet::new();
    let mut upserts: BTreeMap<String, VersionedDocument> = BTreeMap::new();
    let mut delta_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut delta_bytes = 0_u64;
    if segments.is_empty() {
        let superseded_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
        return Ok((tombstones, upserts, delta_res, superseded_res));
    }

    for seg in segments {
        if seg.records_pages.len() != seg.record_page_ranges.len() {
            return Err(corrupt("delta segment shape mismatch"));
        }
        let mut seg_records_seen = 0_u64;
        for (reference, range) in seg.records_pages.iter().zip(&seg.record_page_ranges) {
            let mut wire_res = wal_budget
                .try_reserve_bytes(reference.bytes)
                .map_err(Error::from)?;
            let payload = store.get(reference).await?;
            let actual_len = payload.len() as u64;
            if actual_len > reference.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - reference.bytes)
                    .map_err(Error::from)?;
                wire_res.absorb(extra);
            }
            if range.plaintext_bytes() != actual_len {
                return Err(corrupt("delta record page length mismatch"));
            }
            let stats = packed_vectors::inspect_packed_records(&payload, id, schema, seg.through)?;
            let decode_bytes = record_page_decode_workspace_bytes(
                &payload,
                stats.record_count,
                schema.dimension,
                Some(stats.header_bytes),
            );
            let decode_res = wal_budget
                .try_reserve_bytes(decode_bytes)
                .map_err(Error::from)?;
            let records = packed_vectors::decode_packed_records(&payload, id, schema, seg.through)?;
            drop(payload);
            drop(wire_res);
            validate_decoded_delta_page(schema, seg.through, range, &records)?;
            seg_records_seen = seg_records_seen
                .checked_add(records.len() as u64)
                .ok_or_else(|| corrupt("delta segment record count overflow"))?;

            for record in records {
                let key = record.document.key.clone();
                let mut next_bytes = delta_bytes;
                let retained_key = if let Some((prev_key, prev_doc)) = upserts.get_key_value(&key) {
                    next_bytes =
                        next_bytes.saturating_sub(overlay_versioned_doc_bytes(prev_key, prev_doc));
                    prev_key
                } else {
                    &key
                };
                if let Some(prev_del) = tombstones.get(&key) {
                    next_bytes = next_bytes.saturating_sub(overlay_delete_entry_bytes(prev_del));
                }
                next_bytes =
                    next_bytes.saturating_add(overlay_versioned_doc_bytes(retained_key, &record));
                adjust_wal_reservation(wal_budget, &mut delta_res, &mut delta_bytes, next_bytes)?;
                tombstones.remove(&key);
                upserts.insert(key, record);
            }
            drop(decode_res);
        }
        if seg_records_seen != seg.record_count {
            return Err(corrupt("delta segment record count mismatch"));
        }

        if let Some(tomb_ref) = &seg.tombstones {
            let mut wire_res = wal_budget
                .try_reserve_bytes(tomb_ref.bytes)
                .map_err(Error::from)?;
            let payload = store.get(tomb_ref).await?;
            let actual_len = payload.len() as u64;
            if actual_len > tomb_ref.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - tomb_ref.bytes)
                    .map_err(Error::from)?;
                wire_res.absorb(extra);
            }
            let decode_bytes = tombstone_decode_workspace_bytes(&payload, seg.tombstone_count);
            let decode_res = wal_budget
                .try_reserve_bytes(decode_bytes)
                .map_err(Error::from)?;
            let parsed: TombstonePayload = decode(&payload)?;
            drop(payload);
            drop(wire_res);
            validate_tombstone_payload(id, seg, &parsed)?;
            for key in parsed.keys {
                if tombstones.contains(&key) {
                    if let Some((prev_key, prev_doc)) = upserts.get_key_value(&key) {
                        let next_bytes = delta_bytes
                            .saturating_sub(overlay_versioned_doc_bytes(prev_key, prev_doc));
                        adjust_wal_reservation(
                            wal_budget,
                            &mut delta_res,
                            &mut delta_bytes,
                            next_bytes,
                        )?;
                        upserts.remove(&key);
                    }
                    continue;
                }
                let mut next_bytes = delta_bytes;
                if let Some((prev_key, prev_doc)) = upserts.get_key_value(&key) {
                    next_bytes =
                        next_bytes.saturating_sub(overlay_versioned_doc_bytes(prev_key, prev_doc));
                }
                next_bytes = next_bytes.saturating_add(overlay_delete_entry_bytes(&key));
                adjust_wal_reservation(wal_budget, &mut delta_res, &mut delta_bytes, next_bytes)?;
                upserts.remove(&key);
                tombstones.insert(key);
            }
            drop(decode_res);
        }
    }

    let extra_superseded_bytes = upserts
        .keys()
        .filter(|key| !tombstones.contains(*key))
        .fold(0_u64, |acc, key| {
            acc.saturating_add(overlay_delete_entry_bytes(key))
        });
    let superseded_res = wal_budget
        .try_reserve_bytes(extra_superseded_bytes)
        .map_err(Error::from)?;
    let mut superseded = tombstones;
    superseded.extend(upserts.keys().cloned());

    Ok((superseded, upserts, delta_res, superseded_res))
}

pub(super) fn overlay_retained_bytes(
    upserts: &BTreeMap<String, Vec<f32>>,
    deletes: &BTreeSet<String>,
) -> u64 {
    let upsert_bytes = upserts.iter().fold(0_u64, |acc, (k, v)| {
        acc.saturating_add(overlay_upsert_entry_bytes(k, v))
    });
    deletes.iter().fold(upsert_bytes, |acc, k| {
        acc.saturating_add(overlay_delete_entry_bytes(k))
    })
}

fn validate_decoded_delta_page(
    schema: &IndexSchema,
    through: u64,
    range: &RecordPageRange,
    records: &[VersionedDocument],
) -> Result<()> {
    if records.first().map(|r| r.document.key.as_str()) != Some(range.first())
        || records.last().map(|r| r.document.key.as_str()) != Some(range.last())
    {
        return Err(corrupt("delta record page range mismatch"));
    }
    if let Some(bits) = range.filter_bits() {
        let actual = PageFilter::from_records(records);
        if *bits != actual {
            return Err(corrupt("delta record page filter mismatch"));
        }
    }
    let mut prev_key: Option<&str> = None;
    for record in records {
        validate_record(schema, through, record)
            .map_err(|_| corrupt("invalid delta canonical record"))?;
        if prev_key.is_some_and(|last| last >= record.document.key.as_str()) {
            return Err(corrupt("delta record keys are not strictly sorted"));
        }
        prev_key = Some(record.document.key.as_str());
    }
    Ok(())
}

fn validate_tombstone_payload(
    id: &IndexId,
    seg: &DeltaSegmentRef,
    parsed: &TombstonePayload,
) -> Result<()> {
    if parsed.index != *id
        || parsed.segment != seg.segment
        || parsed.base_through != seg.base_through
        || parsed.through != seg.through
        || parsed.keys.len() as u64 != seg.tombstone_count
    {
        return Err(corrupt("delta tombstone header mismatch"));
    }
    let mut prev: Option<&str> = None;
    for key in &parsed.keys {
        if query::validate_key(key).is_err() || prev.is_some_and(|last| last >= key.as_str()) {
            return Err(corrupt("invalid or unsorted delta tombstone key"));
        }
        prev = Some(key.as_str());
    }
    Ok(())
}

fn tombstone_decode_workspace_bytes(payload: &[u8], declared_count: u64) -> u64 {
    let (_, commas, quoted_bytes, max_quoted_len) =
        super::scan_json_structural_and_quoted_bytes(payload);
    let max_keys = (commas as u64).saturating_add(1).max(declared_count);
    let vec_cap = max_keys
        .max(4)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX);
    let vec_bytes = vec_cap.saturating_mul(size_of::<String>() as u64);
    let owned_strings = (quoted_bytes as u64).saturating_mul(2);
    let scratch = if max_quoted_len == 0 {
        0
    } else {
        (max_quoted_len as u64)
            .checked_next_power_of_two()
            .unwrap_or(u64::MAX)
    };
    vec_bytes
        .saturating_add(owned_strings)
        .saturating_add(scratch)
        .saturating_add((size_of::<TombstonePayload>() + 128) as u64)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn load_delta_vectors_budgeted(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    shard_idx: usize,
    segments: &[DeltaSegmentRef],
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    skip_upserts: &BTreeMap<String, Vec<f32>>,
    skip_deletes: &BTreeSet<String>,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(
    BTreeMap<String, Vec<f32>>,
    BTreeSet<String>,
    WalBatchReservation,
)> {
    let mut delta_upserts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut delta_deletes: BTreeSet<String> = BTreeSet::new();
    let mut delta_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut delta_bytes = 0_u64;
    if segments.is_empty() {
        return Ok((delta_upserts, delta_deletes, delta_res));
    }

    for seg in segments {
        if seg.records_pages.len() != seg.record_page_ranges.len() {
            return Err(corrupt("delta segment shape mismatch"));
        }
        let mut seg_records_seen = 0_u64;
        for (reference, range) in seg.records_pages.iter().zip(&seg.record_page_ranges) {
            let mut wire_res = wal_budget
                .try_reserve_bytes(reference.bytes)
                .map_err(Error::from)?;
            let payload = store.get(reference).await?;
            let actual_len = payload.len() as u64;
            if actual_len > reference.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - reference.bytes)
                    .map_err(Error::from)?;
                wire_res.absorb(extra);
            }
            if range.plaintext_bytes() != actual_len {
                return Err(corrupt("delta record page length mismatch"));
            }
            let stats = packed_vectors::inspect_packed_records(&payload, id, schema, seg.through)?;
            let decode_bytes = record_page_decode_workspace_bytes(
                &payload,
                stats.record_count,
                schema.dimension,
                Some(stats.header_bytes),
            );
            let decode_res = wal_budget
                .try_reserve_bytes(decode_bytes)
                .map_err(Error::from)?;
            let records = packed_vectors::decode_packed_records(&payload, id, schema, seg.through)?;
            drop(payload);
            drop(wire_res);
            validate_decoded_delta_page(schema, seg.through, range, &records)?;
            seg_records_seen = seg_records_seen
                .checked_add(records.len() as u64)
                .ok_or_else(|| corrupt("delta segment record count overflow"))?;

            for record in records {
                let key = record.document.key;
                if skip_upserts.contains_key(&key)
                    || skip_deletes.contains(&key)
                    || partition_map.is_some_and(|map| map.shard_for_key(&key) != shard_idx)
                {
                    continue;
                }
                let vector = record.document.vector;
                let mut next_bytes = delta_bytes;
                let retained_key =
                    if let Some((prev_key, prev_vec)) = delta_upserts.get_key_value(&key) {
                        next_bytes = next_bytes
                            .saturating_sub(overlay_upsert_entry_bytes(prev_key, prev_vec));
                        prev_key
                    } else {
                        &key
                    };
                if let Some(prev_del) = delta_deletes.get(&key) {
                    next_bytes = next_bytes.saturating_sub(overlay_delete_entry_bytes(prev_del));
                }
                next_bytes =
                    next_bytes.saturating_add(overlay_upsert_entry_bytes(retained_key, &vector));
                adjust_wal_reservation(wal_budget, &mut delta_res, &mut delta_bytes, next_bytes)?;
                delta_deletes.remove(&key);
                delta_upserts.insert(key, vector);
            }
            drop(decode_res);
        }
        if seg_records_seen != seg.record_count {
            return Err(corrupt("delta segment record count mismatch"));
        }

        if let Some(tomb_ref) = &seg.tombstones {
            let mut wire_res = wal_budget
                .try_reserve_bytes(tomb_ref.bytes)
                .map_err(Error::from)?;
            let payload = store.get(tomb_ref).await?;
            let actual_len = payload.len() as u64;
            if actual_len > tomb_ref.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - tomb_ref.bytes)
                    .map_err(Error::from)?;
                wire_res.absorb(extra);
            }
            let decode_bytes = tombstone_decode_workspace_bytes(&payload, seg.tombstone_count);
            let decode_res = wal_budget
                .try_reserve_bytes(decode_bytes)
                .map_err(Error::from)?;
            let parsed: TombstonePayload = decode(&payload)?;
            drop(payload);
            drop(wire_res);
            validate_tombstone_payload(id, seg, &parsed)?;
            for key in parsed.keys {
                if skip_upserts.contains_key(&key)
                    || skip_deletes.contains(&key)
                    || partition_map.is_some_and(|map| map.shard_for_key(&key) != shard_idx)
                {
                    continue;
                }
                if delta_deletes.contains(&key) {
                    if let Some((prev_key, prev_vec)) = delta_upserts.get_key_value(&key) {
                        let next_bytes = delta_bytes
                            .saturating_sub(overlay_upsert_entry_bytes(prev_key, prev_vec));
                        adjust_wal_reservation(
                            wal_budget,
                            &mut delta_res,
                            &mut delta_bytes,
                            next_bytes,
                        )?;
                        delta_upserts.remove(&key);
                    }
                    continue;
                }
                let mut next_bytes = delta_bytes;
                if let Some((prev_key, prev_vec)) = delta_upserts.get_key_value(&key) {
                    next_bytes =
                        next_bytes.saturating_sub(overlay_upsert_entry_bytes(prev_key, prev_vec));
                }
                next_bytes = next_bytes.saturating_add(overlay_delete_entry_bytes(&key));
                adjust_wal_reservation(wal_budget, &mut delta_res, &mut delta_bytes, next_bytes)?;
                delta_upserts.remove(&key);
                delta_deletes.insert(key);
            }
            drop(decode_res);
        }
    }

    Ok((delta_upserts, delta_deletes, delta_res))
}

async fn load_delta_overlay_filtered(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    segments: &[DeltaSegmentRef],
    wanted_keys: Option<&BTreeSet<&str>>,
) -> Result<(BTreeSet<String>, BTreeMap<String, VersionedDocument>)> {
    if segments.is_empty() {
        return Ok((BTreeSet::new(), BTreeMap::new()));
    }

    let mut page_slots: Vec<Vec<Option<usize>>> = Vec::with_capacity(segments.len());
    let mut tombstone_payloads: Vec<Option<Bytes>> = vec![None; segments.len()];
    let mut page_payloads: Vec<Vec<Option<Bytes>>> = Vec::with_capacity(segments.len());
    let mut tasks = Vec::new();

    for (seg_idx, seg) in segments.iter().enumerate() {
        if let Some(tomb_ref) = &seg.tombstones {
            tasks.push((seg_idx, usize::MAX, tomb_ref));
        }
        let mut slots = Vec::with_capacity(seg.records_pages.len());
        let payloads = vec![None; seg.records_pages.len()];
        for (page_idx, (reference, range)) in seg
            .records_pages
            .iter()
            .zip(&seg.record_page_ranges)
            .enumerate()
        {
            let skip = wanted_keys
                .is_some_and(|keys| keys.range(range.first()..=range.last()).next().is_none());
            if skip {
                slots.push(None);
            } else {
                slots.push(Some(page_idx));
                tasks.push((seg_idx, page_idx, reference));
            }
        }
        page_slots.push(slots);
        page_payloads.push(payloads);
    }

    for (seg_idx, slot, payload) in fetch_refs_bounded(store, tasks).await? {
        if slot == usize::MAX {
            tombstone_payloads[seg_idx] = Some(payload);
        } else {
            page_payloads[seg_idx][slot] = Some(payload);
        }
    }

    let mut tombstones = BTreeSet::new();
    let mut upserts = BTreeMap::new();
    for (seg_idx, seg) in segments.iter().enumerate() {
        let mut seg_records_seen = 0u64;
        for (page_idx, maybe_payload) in page_payloads[seg_idx].iter().enumerate() {
            if page_slots[seg_idx][page_idx].is_none() {
                continue;
            }
            let payload = maybe_payload
                .as_ref()
                .ok_or_else(|| corrupt("missing delta record page payload"))?;
            let range = &seg.record_page_ranges[page_idx];
            if range.plaintext_bytes() != payload.len() as u64 {
                return Err(corrupt("delta record page length mismatch"));
            }
            let records = packed_vectors::decode_packed_records(payload, id, schema, seg.through)?;
            validate_decoded_delta_page(schema, seg.through, range, &records)?;
            seg_records_seen = seg_records_seen
                .checked_add(records.len() as u64)
                .ok_or_else(|| corrupt("delta segment record count overflow"))?;
            for record in records {
                if wanted_keys.is_some_and(|keys| !keys.contains(record.document.key.as_str())) {
                    continue;
                }
                tombstones.remove(&record.document.key);
                upserts.insert(record.document.key.clone(), record);
            }
        }
        if wanted_keys.is_none() && seg_records_seen != seg.record_count {
            return Err(corrupt("delta segment record count mismatch"));
        }

        if seg.tombstones.is_some() {
            let payload = tombstone_payloads[seg_idx]
                .as_ref()
                .ok_or_else(|| corrupt("missing delta tombstone payload"))?;
            let parsed: TombstonePayload = decode(payload)?;
            validate_tombstone_payload(id, seg, &parsed)?;
            for key in parsed.keys {
                if wanted_keys.is_some_and(|keys| !keys.contains(key.as_str())) {
                    continue;
                }
                upserts.remove(&key);
                tombstones.insert(key);
            }
        }
    }

    Ok((tombstones, upserts))
}

pub(super) enum DeltaSegmentOutcome {
    Built(DeltaSegmentRef),
    Skipped(super::vector_only::IncrementalFallbackReason),
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_and_upload_delta_segment(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    prefix: &str,
    segment: usize,
    base_through: u64,
    through: u64,
    changed: &BTreeSet<String>,
    upserts: &BTreeMap<String, VersionedDocument>,
    budget: &BuildPageBudget,
) -> Result<DeltaSegmentOutcome> {
    if segment >= MAX_L1_DELTA_SEGMENTS {
        return Ok(DeltaSegmentOutcome::Skipped(
            super::vector_only::IncrementalFallbackReason::DeltaLimitReached,
        ));
    }
    if base_through >= through {
        return Ok(DeltaSegmentOutcome::Skipped(
            super::vector_only::IncrementalFallbackReason::BaseIneligible,
        ));
    }
    let tombstone_keys: Vec<String> = changed
        .iter()
        .filter(|key| !upserts.contains_key(*key))
        .cloned()
        .collect();
    if upserts.is_empty() && tombstone_keys.is_empty() {
        return Ok(DeltaSegmentOutcome::Skipped(
            super::vector_only::IncrementalFallbackReason::BaseIneligible,
        ));
    }

    let tombstone_bytes = if tombstone_keys.is_empty() {
        None
    } else {
        let encoded = serde_json::to_vec(&TombstonePayload {
            index: id.clone(),
            segment,
            base_through,
            through,
            keys: tombstone_keys.clone(),
        })?;
        if encoded.len() > MAX_BATCH_BYTES {
            return Ok(DeltaSegmentOutcome::Skipped(
                super::vector_only::IncrementalFallbackReason::DeltaOverflow,
            ));
        }
        Some(Bytes::from(encoded))
    };

    let mut page_uploads = Vec::new();
    let mut record_page_ranges = Vec::new();
    let mut overflow = false;
    packed_vectors::encode_pages_emitting(id, schema, through, upserts.values(), |bytes, range| {
        if page_uploads.len() >= MAX_L1_DELTA_PAGES_PER_SEGMENT {
            overflow = true;
            return Err(Error::Capacity("delta segment page limit".into()));
        }
        let reservation = budget.try_reserve(bytes.len())?;
        page_uploads.push((page_uploads.len(), bytes, reservation));
        record_page_ranges.push(range);
        Ok(())
    })
    .or_else(|err| if overflow { Ok(()) } else { Err(err) })?;
    if overflow {
        return Ok(DeltaSegmentOutcome::Skipped(
            super::vector_only::IncrementalFallbackReason::DeltaOverflow,
        ));
    }

    let uploaded_pages: Vec<(usize, ObjectRef)> = futures::stream::iter(page_uploads)
        .map(|(page_idx, bytes, reservation)| async move {
            let key = format!("{prefix}/l1-deltas/{segment}/records/{page_idx}");
            let reference = store.put(&key, bytes).await?;
            checked_reference(&reference, &key)?;
            drop(reservation);
            Ok::<_, Error>((page_idx, reference))
        })
        .buffered(DELTA_UPLOAD_WIDTH)
        .try_collect()
        .await?;

    let mut records_pages = vec![None; uploaded_pages.len()];
    for (page_idx, reference) in uploaded_pages {
        records_pages[page_idx] = Some(reference);
    }
    let records_pages: Vec<ObjectRef> = records_pages
        .into_iter()
        .map(|slot| slot.expect("every delta page uploaded"))
        .collect();

    let tombstones = if let Some(bytes) = tombstone_bytes {
        let key = format!("{prefix}/l1-deltas/{segment}/tombstones");
        let reference = store.put(&key, bytes).await?;
        checked_reference(&reference, &key)?;
        Some(reference)
    } else {
        None
    };

    Ok(DeltaSegmentOutcome::Built(DeltaSegmentRef {
        segment,
        base_through,
        through,
        records_pages,
        record_page_ranges,
        tombstones,
        record_count: upserts.len() as u64,
        tombstone_count: tombstone_keys.len() as u64,
    }))
}

#[cfg(all(test, feature = "lexical-search"))]
mod budgeted_overlay_tests {
    use super::*;
    use crate::{
        metrics::Metrics,
        model::{Document, Metric},
        query::snapshot::decoded_wal_batch_budget,
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn load_delta_overlay_budgeted_rejects_undersized_budget_and_releases_on_drop() {
        let store = ObjectStoreBlob::new(Arc::new(InMemory::new()));
        let id = IndexId {
            tenant: "t-budget".into(),
            index: "i-budget".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let prefix = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000001",
            id.tenant, id.index
        );
        let key = "doc-1".to_string();
        let doc = VersionedDocument {
            sequence: 2,
            document: Document {
                key: key.clone(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha-beta-gamma"))]),
                text: Some("hello budgeted delta overlay world".repeat(16)),
            },
        };
        let changed = BTreeSet::from([key.clone(), "doc-del".to_string()]);
        let upserts = BTreeMap::from([(key.clone(), doc)]);
        let metrics = Arc::new(Metrics::default());
        let build_budget = BuildPageBudget::new(1024 * 1024, metrics.clone()).unwrap();
        let DeltaSegmentOutcome::Built(seg) = build_and_upload_delta_segment(
            &store,
            &id,
            &schema,
            &prefix,
            0,
            1,
            2,
            &changed,
            &upserts,
            &build_budget,
        )
        .await
        .unwrap() else {
            panic!("expected delta segment built");
        };

        let tiny = decoded_wal_batch_budget(64, metrics.clone()).unwrap();
        let err =
            load_delta_overlay_budgeted(&store, &id, &schema, std::slice::from_ref(&seg), &tiny)
                .await
                .expect_err("undersized budget must fail");
        assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
        assert_eq!(tiny.reserved_bytes(), 0);

        let ample = decoded_wal_batch_budget(1024 * 1024, metrics).unwrap();
        let (superseded, docs, delta_res, superseded_res) =
            load_delta_overlay_budgeted(&store, &id, &schema, &[seg], &ample)
                .await
                .unwrap();
        assert!(superseded.contains("doc-del"));
        assert!(superseded.contains(&key));
        assert!(docs.contains_key(&key));
        let both_bytes = ample.reserved_bytes();
        assert!(both_bytes > 0);
        drop(superseded_res);
        let docs_only_bytes = ample.reserved_bytes();
        assert!(docs_only_bytes > 0 && docs_only_bytes < both_bytes);
        drop(delta_res);
        assert_eq!(ample.reserved_bytes(), 0);
    }
}
