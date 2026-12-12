//! Bounded L1 delta record/tombstone segments layered atop a Format 16 L2 hierarchical checkpoint.
use super::{
    MAX_BATCH_BYTES, checked_reference, corrupt, decode, fetch_refs_bounded, packed_vectors,
    page_budget::BuildPageBudget, validate_record,
};
use crate::{
    Error, Result,
    model::{IndexId, IndexSchema, ObjectRef, VersionedDocument},
    query,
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
            if records.first().map(|r| r.document.key.as_str()) != Some(range.first())
                || records.last().map(|r| r.document.key.as_str()) != Some(range.last())
            {
                return Err(corrupt("delta record page range mismatch"));
            }
            if let Some(bits) = range.filter_bits() {
                let actual = PageFilter::from_records(&records);
                if *bits != actual {
                    return Err(corrupt("delta record page filter mismatch"));
                }
            }
            let mut prev_key: Option<String> = None;
            for record in records {
                validate_record(schema, seg.through, &record)
                    .map_err(|_| corrupt("invalid delta canonical record"))?;
                if prev_key
                    .as_ref()
                    .is_some_and(|last| last >= &record.document.key)
                {
                    return Err(corrupt("delta record keys are not strictly sorted"));
                }
                prev_key = Some(record.document.key.clone());
                seg_records_seen += 1;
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
                if query::validate_key(key).is_err()
                    || prev.is_some_and(|last| last >= key.as_str())
                {
                    return Err(corrupt("invalid or unsorted delta tombstone key"));
                }
                prev = Some(key.as_str());
            }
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
) -> Result<Option<DeltaSegmentRef>> {
    if segment >= MAX_L1_DELTA_SEGMENTS || base_through >= through {
        return Ok(None);
    }
    let tombstone_keys: Vec<String> = changed
        .iter()
        .filter(|key| !upserts.contains_key(*key))
        .cloned()
        .collect();
    if upserts.is_empty() && tombstone_keys.is_empty() {
        return Ok(None);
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
            return Ok(None);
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
        return Ok(None);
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

    Ok(Some(DeltaSegmentRef {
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
