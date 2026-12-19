#![forbid(unsafe_code)]
//! Bounded committed-WAL replay and exact vector retrieval.
//!
//! This crate performs no I/O. Object integrity, expected index scope and
//! checkpoint acquisition remain obligations of the engine calling it.

mod centroids;
pub mod snapshot;

pub use centroids::{CentroidQuery, search_centroids};
use s3v_proto::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use snapshot::{
    AuthenticatedRerankPage, DeferredCentroidSearch, RerankedHit, SearchOutput, VerifiedRerankRow,
    dedup_and_select_top_reranked_hits, materialize_reranked_hits,
};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_TOP_K: usize = 100;

pub struct VectorQuery<'a> {
    pub vector: &'a [f32],
    pub top_k: usize,
    pub filter: Option<&'a s3v_filter::Filter>,
}

/// Pure replay and retrieval failures, without the root API's display prefixes.
#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Corrupt(String),
    #[error("{0}")]
    Capacity(String),
    #[error("{0}")]
    Dependency(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Index(#[from] s3v_index::Error),
    #[error("query backend error")]
    Backend(#[source] std::sync::Arc<dyn std::error::Error + Send + Sync>),
}

pub type Result<T> = std::result::Result<T, QueryError>;

fn invalid(message: &str) -> QueryError {
    QueryError::Invalid(message.into())
}
fn corrupt(message: &str) -> QueryError {
    QueryError::Corrupt(message.into())
}

/// Convert shared validation failures at the pure-query error boundary.
///
/// Vector validation and filter validation cannot produce the shared JSON
/// variant; retaining its display text keeps this conversion total without a
/// dependency on the root error type.
fn validation_error(error: impl std::fmt::Display) -> QueryError {
    invalid(&error.to_string())
}

fn validate_schema(schema: &IndexSchema) -> Result<()> {
    s3v_format::validate_schema(schema).map_err(validation_error)
}
fn validate_id(id: &IndexId) -> Result<()> {
    s3v_format::layout::validate_index_id(id).map_err(validation_error)
}
fn validate_request_id(id: &str) -> Result<()> {
    s3v_format::layout::validate_write_id(id).map_err(validation_error)
}
fn validate_vector(schema: &IndexSchema, vector: &[f32]) -> Result<()> {
    s3v_format::validate_vector(schema, vector).map_err(validation_error)
}
fn validate_document(schema: &IndexSchema, document: &Document) -> Result<()> {
    s3v_format::validate_document(schema, document).map_err(validation_error)
}
fn validate_filter(filter: &s3v_filter::Filter) -> Result<()> {
    s3v_filter::validate_filter(filter).map_err(validation_error)
}
fn matches(filter: &s3v_filter::Filter, metadata: &BTreeMap<String, Value>) -> bool {
    s3v_filter::matches(filter, metadata)
}

/// Match the shared ingest validator's ordering and bounds for committed WAL.
/// All failures are mapped to `invalid committed mutations` by the WAL-pair
/// validator, so this remains a private replay detail rather than a second
/// public mutation-validation API.
fn validate_mutations(schema: &IndexSchema, mutations: &[Mutation]) -> Result<()> {
    validate_schema(schema)?;
    if mutations.is_empty() || mutations.len() > MAX_MUTATIONS {
        return Err(invalid("batch must have 1..=256 mutations"));
    }
    for mutation in mutations {
        match mutation {
            Mutation::Upsert { document } => validate_document(schema, document)?,
            Mutation::Delete { key } => {
                s3v_filter::validate_key(key).map_err(validation_error)?;
            }
        }
    }
    if s3v_format::json_encoded_len(mutations).map_err(validation_error)? > MAX_BATCH_BYTES {
        return Err(invalid("mutations exceed 1 MiB encoded"));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SearchHit {
    pub key: String,
    pub distance: f64,
    pub sequence: u64,
}

/// Deterministic total ordering for search hits: ascending distance (`f64::total_cmp`),
/// breaking ties by ascending document key.
#[inline]
pub fn compare_search_hits(a: &SearchHit, b: &SearchHit) -> std::cmp::Ordering {
    a.distance
        .total_cmp(&b.distance)
        .then_with(|| a.key.cmp(&b.key))
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchHitDedupOrder {
    /// Keep the lowest tie-breaker rank per key regardless of distance.
    ByRank,
    /// Keep the lowest `(distance, tie_rank)` per key.
    ByDistanceThenRank,
}

#[doc(hidden)]
pub fn dedup_and_select_top_hits(
    mut tagged_hits: Vec<(SearchHit, usize)>,
    top_k: usize,
    dedup_order: SearchHitDedupOrder,
) -> Vec<SearchHit> {
    if top_k == 0 || tagged_hits.is_empty() {
        return Vec::new();
    }
    tagged_hits.sort_unstable_by(|a, b| {
        a.0.key.cmp(&b.0.key).then_with(|| match dedup_order {
            SearchHitDedupOrder::ByRank => a.1.cmp(&b.1),
            SearchHitDedupOrder::ByDistanceThenRank => {
                a.0.distance
                    .total_cmp(&b.0.distance)
                    .then_with(|| a.1.cmp(&b.1))
            }
        })
    });
    tagged_hits.dedup_by(|a, b| a.0.key == b.0.key);
    if tagged_hits.len() > top_k {
        tagged_hits.select_nth_unstable_by(top_k - 1, |a, b| compare_search_hits(&a.0, &b.0));
        tagged_hits.truncate(top_k);
    }
    tagged_hits.sort_unstable_by(|a, b| compare_search_hits(&a.0, &b.0));
    tagged_hits.into_iter().map(|(hit, _)| hit).collect()
}

pub(crate) fn checked_byte_sum(
    bytes: impl IntoIterator<Item = usize>,
    on_overflow: impl Fn() -> QueryError,
) -> Result<usize> {
    bytes.into_iter().try_fold(0usize, |total, bytes| {
        total.checked_add(bytes).ok_or_else(&on_overflow)
    })
}

pub(crate) fn checked_f32_vector_bytes(
    count: usize,
    dimension: usize,
    on_invalid_dimension: impl FnOnce(usize) -> QueryError,
    on_overflow: impl FnOnce(usize, usize) -> QueryError,
) -> Result<usize> {
    if !(1..=s3v_format::MAX_DIMENSION).contains(&dimension) {
        return Err(on_invalid_dimension(dimension));
    }
    count
        .checked_mul(dimension)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| on_overflow(count, dimension))
}

/// Validate complete retained membership before filtering to a checkpoint tail.
/// Object payload integrity and expected index scope remain engine obligations.
pub fn validate_original_wal_tail_membership(snapshot: &Snapshot) -> Result<()> {
    validate_schema(&snapshot.schema).map_err(|_| corrupt("invalid snapshot schema"))?;
    if snapshot.wal_floor > snapshot.cursor || snapshot.wal.len() > MAX_WAL_BATCHES {
        return Err(corrupt("invalid retained WAL floor or count"));
    }
    let mut last = snapshot.wal_floor;
    let mut total_bytes = 0u64;
    let mut request_ids = BTreeSet::new();
    let valid_hash = |hash: &str| {
        hash.len() == 64
            && hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    for reference in &snapshot.wal {
        total_bytes = total_bytes
            .checked_add(reference.object.bytes)
            .ok_or_else(|| corrupt("retained WAL byte overflow"))?;
        if validate_request_id(&reference.request_id).is_err()
            || !request_ids.insert(&reference.request_id)
            || s3v_format::layout::checked_path(&reference.object.key).is_err()
            || !valid_hash(&reference.object.sha256)
            || !valid_hash(&reference.digest)
            || reference.object.bytes < s3v_format::layout::ENVELOPE_HEADER_BYTES as u64
            || reference.object.bytes > s3v_format::layout::MAX_OBJECT_BYTES as u64
            || total_bytes > MAX_TAIL_BYTES
        {
            return Err(corrupt("invalid retained WAL identity or reference"));
        }
        if reference.token.first_sequence
            != last
                .checked_add(1)
                .ok_or_else(|| corrupt("cursor overflow"))?
            || reference.token.last_sequence < reference.token.first_sequence
            || reference.token.last_sequence - reference.token.first_sequence
                >= MAX_MUTATIONS as u64
            || reference.token.last_sequence > snapshot.cursor
        {
            return Err(corrupt("invalid retained WAL sequence range"));
        }
        last = reference.token.last_sequence;
    }
    if last != snapshot.cursor {
        return Err(corrupt("retained WAL does not reach cursor"));
    }
    Ok(())
}

pub fn validate_snapshot_membership(snapshot: &Snapshot) -> Result<()> {
    validate_original_wal_tail_membership(snapshot)?;
    match &snapshot.manifest {
        Some(manifest) => {
            if manifest.format_version != FORMAT_VERSION
                || manifest.generation == 0
                || manifest.indexed_through < snapshot.wal_floor
                || manifest.indexed_through > snapshot.cursor
                || (manifest.indexed_through != snapshot.wal_floor
                    && !snapshot
                        .wal
                        .iter()
                        .any(|w| w.token.last_sequence == manifest.indexed_through))
            {
                return Err(corrupt("manifest does not cover retained WAL floor"));
            }
        }
        None if snapshot.wal_floor != 0 => {
            return Err(corrupt("compacted WAL requires a checkpoint"));
        }
        None => {}
    }
    Ok(())
}

/// Decode original plaintext bytes against their committed plaintext digest.
/// ObjectRef.sha256 remains the ENCODED-object digest and is checked by storage.
pub fn decode_original_wal_payload(
    id: &IndexId,
    reference: &WalRef,
    payload: &[u8],
) -> Result<WalBatch> {
    if payload.len() > MAX_BATCH_BYTES || s3v_format::layout::checksum(payload) != reference.digest
    {
        return Err(corrupt("WAL digest or length mismatch"));
    }
    let batch: WalBatch =
        serde_json::from_slice(payload).map_err(|_| corrupt("invalid WAL encoding"))?;
    if batch.index != *id {
        return Err(corrupt("WAL index identity mismatch"));
    }
    Ok(batch)
}

/// Decode the authenticated representation selected by a committed WAL reference.
/// Slot membership fixes the physical ordinal and token; this additionally
/// verifies the immutable frame and embedded batch against those observations.
pub fn decode_wal_payload(
    id: &IndexId,
    schema: &IndexSchema,
    reference: &WalRef,
    payload: &[u8],
) -> Result<WalBatch> {
    let Some(ordinal) = reference.slot else {
        let batch = decode_original_wal_payload(id, reference, payload)?;
        validate_original_wal_pair(schema, reference, &batch)?;
        return Ok(batch);
    };
    let record = s3v_format::slot::decode_slot(payload, id, schema, &reference.object.key)
        .map_err(|error| match error {
            s3v_format::slot::SlotError::Unauthorized => corrupt("slot scope mismatch"),
            s3v_format::slot::SlotError::Codec(error) => match error {
                s3v_format::FormatError::Invalid(message) => invalid(&message),
                s3v_format::FormatError::Corrupt(message) => corrupt(&message),
                s3v_format::FormatError::Capacity(message) => QueryError::Capacity(message),
                s3v_format::FormatError::Json(error) => QueryError::Json(error),
            },
        })?;
    let SlotRecord::Data(data) = record else {
        return Err(corrupt("committed WAL reference resolves to a fence"));
    };
    if data.plan.batch_digest != reference.digest
        || data.plan.request_id != reference.request_id
        || data.plan.header.slot != ordinal
        || data.plan.token != reference.token
        || data.batch.index != *id
    {
        return Err(corrupt("slot frame does not match its committed reference"));
    }
    // The slot codec verified the canonical batch digest and validated each
    // mutation, the batch byte limit, and its association with the plan. The
    // comparisons above join that validated plan to the selected WAL reference.
    Ok(data.batch)
}

/// Validate one original WAL batch against its committed reference and schema.
/// Replay checks request uniqueness and sequence continuity across batches.
pub fn validate_original_wal_pair(
    schema: &IndexSchema,
    reference: &WalRef,
    batch: &WalBatch,
) -> Result<()> {
    validate_wal_pair_identity(schema, reference, batch)?;
    validate_mutations(schema, &batch.mutations).map_err(|_| corrupt("invalid committed mutations"))
}

// The query cache can reuse mutation validation only for an exact reference
// and schema. Keep the inexpensive identity and range checks on every replay.
fn validate_wal_pair_identity(
    schema: &IndexSchema,
    reference: &WalRef,
    batch: &WalBatch,
) -> Result<()> {
    if batch.format_version != FORMAT_VERSION || batch.schema_version != schema.version {
        return Err(corrupt("unsupported WAL format or schema"));
    }
    validate_id(&batch.index).map_err(|_| corrupt("invalid WAL index identity"))?;
    validate_request_id(&batch.request_id).map_err(|_| corrupt("invalid WAL request identity"))?;
    if batch.request_id != reference.request_id {
        return Err(corrupt("WAL request identity mismatch or duplicate"));
    }
    if reference.token.first_sequence == 0
        || reference
            .token
            .first_sequence
            .checked_add(batch.mutations.len().saturating_sub(1) as u64)
            != Some(reference.token.last_sequence)
    {
        return Err(corrupt("noncontiguous WAL token range"));
    }
    Ok(())
}

/// Reconstruct only the exact ordered membership acquired with the cursor.
/// The engine verifies object integrity and expected index identity before this call.
pub fn replay(
    snapshot: &Snapshot,
    batches: &[WalBatch],
) -> Result<BTreeMap<String, VersionedDocument>> {
    replay_from(snapshot, batches, 0, BTreeMap::new())
}

/// Replay a contiguous committed tail over verified checkpoint records.
pub fn replay_from(
    snapshot: &Snapshot,
    batches: &[WalBatch],
    indexed_through: u64,
    records: BTreeMap<String, VersionedDocument>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    replay_borrowed(snapshot, batches.iter(), indexed_through, records)
}

/// Iterator form used by the root compatibility façade and snapshot pagination.
#[doc(hidden)]
pub fn replay_borrowed<'a>(
    snapshot: &Snapshot,
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    records: BTreeMap<String, VersionedDocument>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    replay_batches(
        snapshot,
        batches,
        indexed_through,
        records,
        validate_original_wal_pair,
    )
}

pub(crate) fn replay_borrowed_page_overlay<'a>(
    snapshot: &Snapshot,
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    after: &str,
    mut on_new_key: impl FnMut(&'a str) -> Result<()>,
) -> Result<BTreeMap<&'a str, Option<(u64, &'a Document)>>> {
    validate_replay_header(snapshot, indexed_through)?;
    let mut latest: BTreeMap<&'a str, Option<(u64, &'a Document)>> = BTreeMap::new();
    visit_validated_wal_batches(
        &snapshot.schema,
        snapshot.cursor,
        &snapshot.wal,
        batches,
        indexed_through,
        validate_original_wal_pair,
        |sequence, mutation| match mutation {
            Mutation::Upsert { document } => {
                let key = document.key.as_str();
                if key > after {
                    if !latest.contains_key(key) {
                        on_new_key(key)?;
                    }
                    latest.insert(key, Some((sequence, document)));
                }
                Ok(())
            }
            Mutation::Delete { key } => {
                let key_str = key.as_str();
                if key_str > after {
                    if !latest.contains_key(key_str) {
                        on_new_key(key_str)?;
                    }
                    latest.insert(key_str, None);
                }
                Ok(())
            }
        },
    )?;
    Ok(latest)
}

fn validate_checkpoint_records(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    indexed_through: u64,
) -> Result<()> {
    let mut base_sequences = BTreeSet::new();
    for (key, record) in records {
        validate_document(schema, &record.document)
            .map_err(|_| corrupt("invalid checkpoint record"))?;
        if key != &record.document.key
            || record.sequence == 0
            || record.sequence > indexed_through
            || !base_sequences.insert(record.sequence)
        {
            return Err(corrupt("invalid checkpoint record identity or sequence"));
        }
    }
    Ok(())
}

fn validate_replay_header(snapshot: &Snapshot, indexed_through: u64) -> Result<()> {
    validate_schema(&snapshot.schema).map_err(|_| corrupt("invalid snapshot schema"))?;
    if snapshot.wal_floor > indexed_through || indexed_through > snapshot.cursor {
        return Err(corrupt("checkpoint outside retained snapshot range"));
    }
    if snapshot.wal_floor != 0
        && snapshot.manifest.as_ref().is_none_or(|manifest| {
            manifest.format_version != FORMAT_VERSION
                || manifest.generation == 0
                || manifest.indexed_through != indexed_through
        })
    {
        return Err(corrupt("compacted replay requires its selected checkpoint"));
    }
    Ok(())
}

fn replay_batches<'a>(
    snapshot: &Snapshot,
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    records: BTreeMap<String, VersionedDocument>,
    check_pair: impl Fn(&IndexSchema, &WalRef, &WalBatch) -> Result<()>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    validate_replay_header(snapshot, indexed_through)?;
    validate_checkpoint_records(&snapshot.schema, &records, indexed_through)?;
    replay_selected_refs(
        &snapshot.schema,
        snapshot.cursor,
        &snapshot.wal,
        batches,
        indexed_through,
        records,
        check_pair,
    )
}

fn visit_validated_wal_batches<'a>(
    schema: &IndexSchema,
    cursor: u64,
    refs: &[WalRef],
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    check_pair: impl Fn(&IndexSchema, &WalRef, &WalBatch) -> Result<()>,
    mut on_mutation: impl FnMut(u64, &'a Mutation) -> Result<()>,
) -> Result<()> {
    if refs.len() != batches.len() || batches.len() > MAX_WAL_BATCHES {
        return Err(corrupt("snapshot WAL membership mismatch"));
    }
    let mut total_bytes = 0u64;
    let mut sequence = indexed_through;
    let mut request_ids = BTreeSet::new();
    let mut batch_index: Option<&IndexId> = None;
    for (reference, batch) in refs.iter().zip(batches) {
        total_bytes = total_bytes
            .checked_add(reference.object.bytes)
            .ok_or_else(|| corrupt("WAL byte overflow"))?;
        if reference.object.bytes == 0
            || reference.object.bytes > s3v_format::layout::MAX_OBJECT_BYTES as u64
            || total_bytes > MAX_TAIL_BYTES
        {
            return Err(corrupt("WAL byte limit exceeded"));
        }
        check_pair(schema, reference, batch)?;
        if *batch_index.get_or_insert(&batch.index) != &batch.index {
            return Err(corrupt("mixed WAL index identities"));
        }
        if !request_ids.insert(&batch.request_id) {
            return Err(corrupt("WAL request identity mismatch or duplicate"));
        }
        let first = sequence
            .checked_add(1)
            .ok_or_else(|| corrupt("sequence overflow"))?;
        let last = sequence
            .checked_add(batch.mutations.len() as u64)
            .ok_or_else(|| corrupt("sequence overflow"))?;
        if reference.token.first_sequence != first
            || reference.token.last_sequence != last
            || last > cursor
        {
            return Err(corrupt("noncontiguous WAL token range"));
        }
        for mutation in &batch.mutations {
            sequence += 1;
            on_mutation(sequence, mutation)?;
        }
    }
    if sequence != cursor {
        return Err(corrupt("WAL does not reach snapshot cursor"));
    }
    Ok(())
}

// The caller has validated the full selection. Initial records are either the
// validated checkpoint or a completed replay for the exact immutable prefix.
fn replay_selected_refs<'a>(
    schema: &IndexSchema,
    cursor: u64,
    refs: &[WalRef],
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    mut records: BTreeMap<String, VersionedDocument>,
    check_pair: impl Fn(&IndexSchema, &WalRef, &WalBatch) -> Result<()>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    visit_validated_wal_batches(
        schema,
        cursor,
        refs,
        batches,
        indexed_through,
        check_pair,
        |sequence, mutation| {
            match mutation {
                Mutation::Upsert { document } => {
                    records.insert(
                        document.key.clone(),
                        VersionedDocument {
                            sequence,
                            document: document.clone(),
                        },
                    );
                }
                Mutation::Delete { key } => {
                    records.remove(key);
                }
            }
            Ok(())
        },
    )?;
    Ok(records)
}

pub fn exact_search(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<SearchHit>> {
    score_records(schema, records, vector, top_k, filter)
}

/// Candidate-iterator form retained for centroid and paginated exact scoring.
#[doc(hidden)]
pub fn score_records<'a>(
    schema: &IndexSchema,
    records: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<SearchHit>> {
    Ok(score_records_with_count(schema, records, vector, top_k, filter)?.1)
}

/// Like [`score_records`], also returning the exact count of eligible rows scored
/// before `top_k` truncation.
#[doc(hidden)]
pub fn score_records_with_count<'a>(
    schema: &IndexSchema,
    records: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<(usize, Vec<SearchHit>)> {
    let (eligible, ranked) = rank_records(schema, records, vector, top_k, filter)?;
    let hits = ranked
        .into_iter()
        .map(|(record, distance)| SearchHit {
            key: record.document.key.clone(),
            distance,
            sequence: record.sequence,
        })
        .collect();
    Ok((eligible, hits))
}

#[inline]
fn accum_f32_8(acc: &mut [f32; 8], x: &[f32; 8], y: &[f32; 8]) {
    for lane in 0..8 {
        acc[lane] = x[lane].mul_add(y[lane], acc[lane]);
    }
}

#[inline]
fn accum_sq_diff_f32_8(acc: &mut [f32; 8], x: &[f32; 8], y: &[f32; 8]) {
    for lane in 0..8 {
        let d = x[lane] - y[lane];
        acc[lane] = d.mul_add(d, acc[lane]);
    }
}

#[inline]
fn hsum_f32_8(acc0: [f32; 8], acc1: [f32; 8], rem: f32) -> f32 {
    let acc: [f32; 8] = core::array::from_fn(|lane| acc0[lane] + acc1[lane]);
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
}

#[inline]
fn accum_tile_f32_8x2(
    acc0: &mut [f32; 8],
    acc1: &mut [f32; 8],
    a_tile: &[[f32; 8]],
    b_tile: &[[f32; 8]],
    accum8: impl Fn(&mut [f32; 8], &[f32; 8], &[f32; 8]),
) {
    let (a_pairs, a_tail) = a_tile.as_chunks::<2>();
    let (b_pairs, b_tail) = b_tile.as_chunks::<2>();
    for ([a0, a1], [b0, b1]) in a_pairs.iter().zip(b_pairs) {
        accum8(acc0, a0, b0);
        accum8(acc1, a1, b1);
    }
    for (x, y) in a_tail.iter().zip(b_tail) {
        accum8(acc0, x, y);
    }
}

#[inline]
fn reduce_f32_2x8(
    a: &[f32],
    b: &[f32],
    accum8: impl Fn(&mut [f32; 8], &[f32; 8], &[f32; 8]),
    accum1: impl Fn(f32, f32, f32) -> f32,
) -> f32 {
    let n = a.len().min(b.len());
    let (ac, a_rem) = a[..n].as_chunks::<8>();
    let (bc, b_rem) = b[..n].as_chunks::<8>();
    let mut acc0 = [0.0_f32; 8];
    let mut acc1 = [0.0_f32; 8];
    accum_tile_f32_8x2(&mut acc0, &mut acc1, ac, bc, accum8);
    let mut rem = 0.0_f32;
    for (&va, &vb) in a_rem.iter().zip(b_rem) {
        rem = accum1(va, vb, rem);
    }
    hsum_f32_8(acc0, acc1, rem)
}

#[inline]
fn squared_distance_f32_4x8(q: &[f32], c0: &[f32], c1: &[f32], c2: &[f32], c3: &[f32]) -> [f32; 4] {
    let n = q
        .len()
        .min(c0.len())
        .min(c1.len())
        .min(c2.len())
        .min(c3.len());
    let (qc, q_rem) = q[..n].as_chunks::<8>();
    let (c0c, c0_rem) = c0[..n].as_chunks::<8>();
    let (c1c, c1_rem) = c1[..n].as_chunks::<8>();
    let (c2c, c2_rem) = c2[..n].as_chunks::<8>();
    let (c3c, c3_rem) = c3[..n].as_chunks::<8>();
    // Tile across rows sequentially per L1-resident block of `q` with dual accumulators
    // per row so LLVM emits two independent SIMD FMA chains per row.
    const TILE_CHUNKS: usize = 64; // 512 floats = 2 KiB of `q` pinned in L1d
    let (mut a00, mut a01) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a10, mut a11) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a20, mut a21) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a30, mut a31) = ([0.0_f32; 8], [0.0_f32; 8]);
    let mut start = 0usize;
    while start < qc.len() {
        let end = (start + TILE_CHUNKS).min(qc.len());
        let qt = &qc[start..end];
        accum_tile_f32_8x2(
            &mut a00,
            &mut a01,
            qt,
            &c0c[start..end],
            accum_sq_diff_f32_8,
        );
        accum_tile_f32_8x2(
            &mut a10,
            &mut a11,
            qt,
            &c1c[start..end],
            accum_sq_diff_f32_8,
        );
        accum_tile_f32_8x2(
            &mut a20,
            &mut a21,
            qt,
            &c2c[start..end],
            accum_sq_diff_f32_8,
        );
        accum_tile_f32_8x2(
            &mut a30,
            &mut a31,
            qt,
            &c3c[start..end],
            accum_sq_diff_f32_8,
        );
        start = end;
    }
    let (mut r0, mut r1, mut r2, mut r3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for ((((&qv, &v0), &v1), &v2), &v3) in
        q_rem.iter().zip(c0_rem).zip(c1_rem).zip(c2_rem).zip(c3_rem)
    {
        let d0 = qv - v0;
        let d1 = qv - v1;
        let d2 = qv - v2;
        let d3 = qv - v3;
        r0 = d0.mul_add(d0, r0);
        r1 = d1.mul_add(d1, r1);
        r2 = d2.mul_add(d2, r2);
        r3 = d3.mul_add(d3, r3);
    }
    [
        hsum_f32_8(a00, a01, r0),
        hsum_f32_8(a10, a11, r1),
        hsum_f32_8(a20, a21, r2),
        hsum_f32_8(a30, a31, r3),
    ]
}

#[inline]
fn euclidean_squared_row_or_f64(sum: f32, a: &[f32], b: &[f32]) -> f64 {
    if sum.is_finite() && (1e-5..=1e30).contains(&sum) {
        return f64::from(sum);
    }
    if sum == 0.0 && a == b {
        return 0.0;
    }
    euclidean_squared_f64(a, b)
}

fn euclidean_squared_4_unrolled(
    q: &[f32],
    c0: &[f32],
    c1: &[f32],
    c2: &[f32],
    c3: &[f32],
) -> [f64; 4] {
    let n = q.len();
    if c0.len() != n || c1.len() != n || c2.len() != n || c3.len() != n {
        return [
            euclidean_squared_f64(q, c0),
            euclidean_squared_f64(q, c1),
            euclidean_squared_f64(q, c2),
            euclidean_squared_f64(q, c3),
        ];
    }
    let sums = squared_distance_f32_4x8(q, c0, c1, c2, c3);
    let rows = [c0, c1, c2, c3];
    core::array::from_fn(|i| euclidean_squared_row_or_f64(sums[i], q, rows[i]))
}

fn euclidean_squared_unrolled(a: &[f32], b: &[f32]) -> f64 {
    let sum_f32 = reduce_f32_2x8(a, b, accum_sq_diff_f32_8, |va, vb, rem| {
        let d = va - vb;
        d.mul_add(d, rem)
    });
    let n = a.len().min(b.len());
    euclidean_squared_row_or_f64(sum_f32, &a[..n], &b[..n])
}

fn euclidean_squared_f64(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut ca = a[..n].chunks_exact(8);
    let mut cb = b[..n].chunks_exact(8);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        let &[a0, a1, a2, a3, a4, a5, a6, a7] = xa else {
            unreachable!();
        };
        let &[b0, b1, b2, b3, b4, b5, b6, b7] = xb else {
            unreachable!();
        };
        let d0 = f64::from(a0) - f64::from(b0);
        let d1 = f64::from(a1) - f64::from(b1);
        let d2 = f64::from(a2) - f64::from(b2);
        let d3 = f64::from(a3) - f64::from(b3);
        let d4 = f64::from(a4) - f64::from(b4);
        let d5 = f64::from(a5) - f64::from(b5);
        let d6 = f64::from(a6) - f64::from(b6);
        let d7 = f64::from(a7) - f64::from(b7);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }
    let mut rem = 0.0_f64;
    for (&va, &vb) in ca.remainder().iter().zip(cb.remainder()) {
        let d = f64::from(va) - f64::from(vb);
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

fn cosine_dot_and_norm_unrolled(query: &[f32], candidate: &[f32]) -> (f64, f64) {
    let n = query.len().min(candidate.len());
    let (qc, q_rem) = query[..n].as_chunks::<8>();
    let (cc, c_rem) = candidate[..n].as_chunks::<8>();
    let (qc_pairs, qc_tail) = qc.as_chunks::<2>();
    let (cc_pairs, cc_tail) = cc.as_chunks::<2>();
    let mut d0 = [0.0_f32; 8];
    let mut d1 = [0.0_f32; 8];
    let mut n0 = [0.0_f32; 8];
    let mut n1 = [0.0_f32; 8];
    for ([q0, q1], [c0, c1]) in qc_pairs.iter().zip(cc_pairs) {
        accum_f32_8(&mut d0, q0, c0);
        accum_f32_8(&mut d1, q1, c1);
        accum_f32_8(&mut n0, c0, c0);
        accum_f32_8(&mut n1, c1, c1);
    }
    for (xq, xc) in qc_tail.iter().zip(cc_tail) {
        accum_f32_8(&mut d0, xq, xc);
        accum_f32_8(&mut n0, xc, xc);
    }
    let (mut d_rem, mut n_rem) = (0.0_f32, 0.0_f32);
    for (&vq, &vc) in q_rem.iter().zip(c_rem) {
        d_rem = vq.mul_add(vc, d_rem);
        n_rem = vc.mul_add(vc, n_rem);
    }
    let dot_f32 = hsum_f32_8(d0, d1, d_rem);
    let norm_sq_f32 = hsum_f32_8(n0, n1, n_rem);
    if dot_f32.is_finite()
        && norm_sq_f32.is_finite()
        && norm_sq_f32 > 1e-12
        && dot_f32.abs() <= 1e30
    {
        return (f64::from(dot_f32), f64::from(norm_sq_f32));
    }
    cosine_dot_and_norm_f64(&query[..n], &candidate[..n])
}

fn cosine_dot_and_norm_f64(query: &[f32], candidate: &[f32]) -> (f64, f64) {
    let n = query.len().min(candidate.len());
    let mut cq = query[..n].chunks_exact(8);
    let mut cc = candidate[..n].chunks_exact(8);
    let (mut d0, mut d1, mut d2, mut d3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut d4, mut d5, mut d6, mut d7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut n0, mut n1, mut n2, mut n3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut n4, mut n5, mut n6, mut n7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (xq, xc) in (&mut cq).zip(&mut cc) {
        let &[q0, q1, q2, q3, q4, q5, q6, q7] = xq else {
            unreachable!();
        };
        let &[c0, c1, c2, c3, c4, c5, c6, c7] = xc else {
            unreachable!();
        };
        let (fq0, fc0) = (f64::from(q0), f64::from(c0));
        let (fq1, fc1) = (f64::from(q1), f64::from(c1));
        let (fq2, fc2) = (f64::from(q2), f64::from(c2));
        let (fq3, fc3) = (f64::from(q3), f64::from(c3));
        let (fq4, fc4) = (f64::from(q4), f64::from(c4));
        let (fq5, fc5) = (f64::from(q5), f64::from(c5));
        let (fq6, fc6) = (f64::from(q6), f64::from(c6));
        let (fq7, fc7) = (f64::from(q7), f64::from(c7));
        d0 += fq0 * fc0;
        d1 += fq1 * fc1;
        d2 += fq2 * fc2;
        d3 += fq3 * fc3;
        d4 += fq4 * fc4;
        d5 += fq5 * fc5;
        d6 += fq6 * fc6;
        d7 += fq7 * fc7;
        n0 += fc0 * fc0;
        n1 += fc1 * fc1;
        n2 += fc2 * fc2;
        n3 += fc3 * fc3;
        n4 += fc4 * fc4;
        n5 += fc5 * fc5;
        n6 += fc6 * fc6;
        n7 += fc7 * fc7;
    }
    let (mut d_rem, mut n_rem) = (0.0_f64, 0.0_f64);
    for (&vq, &vc) in cq.remainder().iter().zip(cc.remainder()) {
        let fq = f64::from(vq);
        let fc = f64::from(vc);
        d_rem += fq * fc;
        n_rem += fc * fc;
    }
    (
        ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7)) + d_rem,
        ((n0 + n1) + (n2 + n3)) + ((n4 + n5) + (n6 + n7)) + n_rem,
    )
}

struct HitCandidate<'a, T> {
    key: &'a str,
    item: T,
    score: f64,
}

fn push_top_k_hit<'a, T>(
    hits: &mut Vec<HitCandidate<'a, T>>,
    top_k: usize,
    key: &'a str,
    item: T,
    score: f64,
) {
    if hits.len() == top_k
        && let Some(worst) = hits.last()
    {
        let beats_worst = worst
            .score
            .total_cmp(&score)
            .then_with(|| worst.key.cmp(key));
        if beats_worst != std::cmp::Ordering::Greater {
            return;
        }
    }
    let position = hits.partition_point(|hit| {
        hit.score
            .total_cmp(&score)
            .then_with(|| hit.key.cmp(key))
            .is_lt()
    });
    if position == top_k {
        return;
    }
    if hits.len() == top_k {
        hits.pop();
    }
    hits.insert(position, HitCandidate { key, item, score });
}

fn prepare_query_ranking(
    schema: &IndexSchema,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<f64> {
    let prevalidated = snapshot::active_prepared_query(schema.metric, schema.dimension, vector)
        .and_then(|prepared| prepared.prevalidated_inv_norm_for(schema, vector));
    if prevalidated.is_none() {
        validate_vector(schema, vector)?;
    }
    if !(1..=MAX_TOP_K).contains(&top_k) {
        return Err(invalid("top_k must be 1..=100"));
    }
    if let Some(filter) = filter {
        validate_filter(filter)?;
    }
    Ok(match prevalidated {
        Some(inv_norm) => inv_norm,
        None if schema.metric == Metric::Cosine => 1.0 / vector_l2_norm(vector),
        None => 1.0,
    })
}

#[inline]
fn score_candidate(
    metric: Metric,
    vector: &[f32],
    inv_query_norm: f64,
    candidate: &[f32],
    inv_norm: Option<f64>,
) -> f64 {
    match metric {
        Metric::Euclidean => euclidean_squared_unrolled(vector, candidate),
        Metric::Cosine => match inv_norm {
            Some(inv_norm) => {
                let dot = cosine_dot_unrolled(vector, candidate);
                1.0 - (dot * inv_query_norm * inv_norm).clamp(-1.0, 1.0)
            }
            None => {
                let (dot, norm_sq) = cosine_dot_and_norm_unrolled(vector, candidate);
                1.0 - (dot * inv_query_norm / norm_sq.sqrt()).clamp(-1.0, 1.0)
            }
        },
    }
}

fn rank_records<'a>(
    schema: &IndexSchema,
    records: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<(usize, Vec<(&'a VersionedDocument, f64)>)> {
    let inv_query_norm = prepare_query_ranking(schema, vector, top_k, filter)?;
    let mut hits: Vec<HitCandidate<'a, &'a VersionedDocument>> = Vec::with_capacity(top_k);
    let mut eligible = 0;
    for (key, record) in records {
        // Fail closed even when a corrupt record would be excluded by the filter.
        validate_document(schema, &record.document).map_err(|_| corrupt("invalid query record"))?;
        if key != &record.document.key {
            return Err(corrupt("record key mismatch"));
        }
        if !crate::snapshot::shard_owns_key(key.as_str()) {
            continue;
        }
        if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
            continue;
        }
        eligible += 1;
        let score = score_candidate(
            schema.metric,
            vector,
            inv_query_norm,
            &record.document.vector,
            None,
        );
        push_top_k_hit(&mut hits, top_k, key.as_str(), record, score);
    }
    if schema.metric == Metric::Euclidean {
        for hit in &mut hits {
            hit.score = hit.score.sqrt();
        }
    }
    Ok((
        eligible,
        hits.into_iter().map(|hit| (hit.item, hit.score)).collect(),
    ))
}

#[derive(Clone, Copy)]
enum CosineNormScale {
    InvNorm,
    Norm,
}

impl CosineNormScale {
    #[inline]
    fn score(self, dot: f64, inv_query_norm: f64, norm_value: f64) -> f64 {
        let ratio = match self {
            Self::InvNorm => dot * inv_query_norm * norm_value,
            Self::Norm => dot * inv_query_norm / norm_value,
        };
        1.0 - ratio.clamp(-1.0, 1.0)
    }
}

#[derive(Clone, Copy)]
struct CosineQueryCtx<'a> {
    vector: &'a [f32],
    inv_query_norm: f64,
    scale: CosineNormScale,
    top_k: usize,
}

struct BatchSlot<'a, T, M> {
    key: &'a str,
    vector: &'a [f32],
    item: T,
    meta: M,
}

struct Batch4Buffer<'a, T, M> {
    slots: [Option<BatchSlot<'a, T, M>>; 4],
    len: usize,
}

impl<'a, T, M> Batch4Buffer<'a, T, M> {
    #[inline]
    fn new() -> Self {
        Self {
            slots: [const { None }; 4],
            len: 0,
        }
    }

    #[inline]
    fn push_and_maybe_take4(
        &mut self,
        key: &'a str,
        vector: &'a [f32],
        item: T,
        meta: M,
    ) -> Option<[BatchSlot<'a, T, M>; 4]> {
        self.slots[self.len] = Some(BatchSlot {
            key,
            vector,
            item,
            meta,
        });
        self.len += 1;
        if self.len == 4 {
            let [Some(s0), Some(s1), Some(s2), Some(s3)] = [
                self.slots[0].take(),
                self.slots[1].take(),
                self.slots[2].take(),
                self.slots[3].take(),
            ] else {
                unreachable!();
            };
            self.len = 0;
            Some([s0, s1, s2, s3])
        } else {
            None
        }
    }

    #[inline]
    fn flush_with(
        &mut self,
        mut score_one: impl FnMut(&BatchSlot<'a, T, M>) -> f64,
        top_k: usize,
        hits: &mut Vec<HitCandidate<'a, T>>,
    ) {
        for slot in &mut self.slots[..self.len] {
            let Some(row) = slot.take() else {
                unreachable!();
            };
            let score = score_one(&row);
            push_top_k_hit(hits, top_k, row.key, row.item, score);
        }
        self.len = 0;
    }
}

struct CosineBatch4<'a, T>(Batch4Buffer<'a, T, f64>);

impl<'a, T> CosineBatch4<'a, T> {
    #[inline]
    fn new() -> Self {
        Self(Batch4Buffer::new())
    }

    #[inline]
    fn push(
        &mut self,
        key: &'a str,
        cand_vector: &'a [f32],
        item: T,
        norm_value: f64,
        ctx: CosineQueryCtx<'_>,
        hits: &mut Vec<HitCandidate<'a, T>>,
    ) {
        if let Some([s0, s1, s2, s3]) =
            self.0
                .push_and_maybe_take4(key, cand_vector, item, norm_value)
        {
            let dots =
                cosine_dot_4_unrolled(ctx.vector, s0.vector, s1.vector, s2.vector, s3.vector);
            for (idx, row) in [s0, s1, s2, s3].into_iter().enumerate() {
                let score = ctx.scale.score(dots[idx], ctx.inv_query_norm, row.meta);
                push_top_k_hit(hits, ctx.top_k, row.key, row.item, score);
            }
        }
    }

    #[inline]
    fn flush(&mut self, ctx: CosineQueryCtx<'_>, hits: &mut Vec<HitCandidate<'a, T>>) {
        self.0.flush_with(
            |row| {
                let dot = cosine_dot_unrolled(ctx.vector, row.vector);
                ctx.scale.score(dot, ctx.inv_query_norm, row.meta)
            },
            ctx.top_k,
            hits,
        );
    }
}

struct EuclideanBatch4<'a, T>(Batch4Buffer<'a, T, ()>);

impl<'a, T> EuclideanBatch4<'a, T> {
    #[inline]
    fn new() -> Self {
        Self(Batch4Buffer::new())
    }

    #[inline]
    fn push(
        &mut self,
        key: &'a str,
        cand_vector: &'a [f32],
        item: T,
        query: &[f32],
        top_k: usize,
        hits: &mut Vec<HitCandidate<'a, T>>,
    ) {
        if let Some([s0, s1, s2, s3]) = self.0.push_and_maybe_take4(key, cand_vector, item, ()) {
            let dists_sq =
                euclidean_squared_4_unrolled(query, s0.vector, s1.vector, s2.vector, s3.vector);
            for (idx, row) in [s0, s1, s2, s3].into_iter().enumerate() {
                push_top_k_hit(hits, top_k, row.key, row.item, dists_sq[idx]);
            }
        }
    }

    #[inline]
    fn flush(&mut self, query: &[f32], top_k: usize, hits: &mut Vec<HitCandidate<'a, T>>) {
        self.0.flush_with(
            |row| euclidean_squared_unrolled(query, row.vector),
            top_k,
            hits,
        );
    }
}

/// Borrowed prevalidated candidate row used by zero-allocation compact rerank scoring.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct PrevalidatedBorrowedRecord<'a> {
    pub key: &'a str,
    pub sequence: u64,
    pub vector: &'a [f32],
    pub inv_norm: Option<f64>,
}

fn score_prevalidated_and_overlay_tagged_core<'a, T>(
    schema: &IndexSchema,
    prevalidated: impl IntoIterator<Item = Result<(PrevalidatedBorrowedRecord<'a>, T)>>,
    unvalidated: impl IntoIterator<Item = (&'a String, &'a VersionedDocument, T)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<(SearchHit, T)>> {
    let inv_query_norm = prepare_query_ranking(schema, vector, top_k, filter)?;
    let mut hits: Vec<HitCandidate<'a, (u64, T)>> = Vec::with_capacity(top_k);
    match schema.metric {
        Metric::Cosine => {
            let ctx = CosineQueryCtx {
                vector,
                inv_query_norm,
                scale: CosineNormScale::InvNorm,
                top_k,
            };
            let mut cosine_batch = CosineBatch4::new();
            for item in prevalidated {
                let (cand, tag) = item?;
                if !crate::snapshot::shard_owns_key(cand.key) {
                    continue;
                }
                if let Some(inv_norm) = cand.inv_norm {
                    cosine_batch.push(
                        cand.key,
                        cand.vector,
                        (cand.sequence, tag),
                        inv_norm,
                        ctx,
                        &mut hits,
                    );
                } else {
                    let score =
                        score_candidate(Metric::Cosine, vector, inv_query_norm, cand.vector, None);
                    push_top_k_hit(&mut hits, top_k, cand.key, (cand.sequence, tag), score);
                }
            }
            cosine_batch.flush(ctx, &mut hits);
        }
        Metric::Euclidean => {
            let mut euclidean_batch = EuclideanBatch4::new();
            for item in prevalidated {
                let (cand, tag) = item?;
                if !crate::snapshot::shard_owns_key(cand.key) {
                    continue;
                }
                euclidean_batch.push(
                    cand.key,
                    cand.vector,
                    (cand.sequence, tag),
                    vector,
                    top_k,
                    &mut hits,
                );
            }
            euclidean_batch.flush(vector, top_k, &mut hits);
        }
    }
    for (key, record, tag) in unvalidated {
        // Fail closed even when a corrupt record would be excluded by the filter.
        validate_document(schema, &record.document).map_err(|_| corrupt("invalid query record"))?;
        if key != &record.document.key {
            return Err(corrupt("record key mismatch"));
        }
        if !crate::snapshot::shard_owns_key(key.as_str()) {
            continue;
        }
        if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
            continue;
        }
        let score = score_candidate(
            schema.metric,
            vector,
            inv_query_norm,
            &record.document.vector,
            None,
        );
        push_top_k_hit(
            &mut hits,
            top_k,
            key.as_str(),
            (record.sequence, tag),
            score,
        );
    }
    if schema.metric == Metric::Euclidean {
        for hit in &mut hits {
            hit.score = hit.score.sqrt();
        }
    }
    Ok(hits
        .into_iter()
        .map(|hit| {
            (
                SearchHit {
                    key: hit.key.to_owned(),
                    distance: hit.score,
                    sequence: hit.item.0,
                },
                hit.item.1,
            )
        })
        .collect())
}

#[doc(hidden)]
pub fn score_prevalidated_borrowed_and_overlay_tagged<'a, T>(
    schema: &IndexSchema,
    prevalidated: impl IntoIterator<Item = Result<(PrevalidatedBorrowedRecord<'a>, T)>>,
    unvalidated: impl IntoIterator<Item = (&'a String, &'a VersionedDocument, T)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<(SearchHit, T)>> {
    score_prevalidated_and_overlay_tagged_core(
        schema,
        prevalidated,
        unvalidated,
        vector,
        top_k,
        filter,
    )
}

#[doc(hidden)]
pub fn score_prevalidated_borrowed_and_overlay_records<'a>(
    schema: &IndexSchema,
    prevalidated: impl IntoIterator<Item = Result<PrevalidatedBorrowedRecord<'a>>>,
    unvalidated: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<SearchHit>> {
    Ok(score_prevalidated_and_overlay_tagged_core(
        schema,
        prevalidated.into_iter().map(|r| r.map(|rec| (rec, ()))),
        unvalidated.into_iter().map(|(k, v)| (k, v, ())),
        vector,
        top_k,
        filter,
    )?
    .into_iter()
    .map(|(hit, ())| hit)
    .collect())
}

#[doc(hidden)]
pub fn score_prevalidated_and_overlay_records<'a>(
    schema: &IndexSchema,
    prevalidated: impl IntoIterator<Item = (&'a VersionedDocument, Option<f64>)>,
    unvalidated: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<Vec<SearchHit>> {
    Ok(score_prevalidated_and_overlay_tagged_core(
        schema,
        prevalidated
            .into_iter()
            .filter(|(record, _)| filter.is_none_or(|f| matches(f, &record.document.metadata)))
            .map(|(record, inv_norm)| {
                Ok((
                    PrevalidatedBorrowedRecord {
                        key: record.document.key.as_str(),
                        sequence: record.sequence,
                        vector: &record.document.vector,
                        inv_norm,
                    },
                    (),
                ))
            }),
        unvalidated.into_iter().map(|(k, v)| (k, v, ())),
        vector,
        top_k,
        filter,
    )?
    .into_iter()
    .map(|(hit, ())| hit)
    .collect())
}

pub(crate) fn vector_l2_norm(vector: &[f32]) -> f64 {
    let norm_sq_f32 = reduce_f32_2x8(vector, vector, accum_f32_8, |v, _, rem| v.mul_add(v, rem));
    if (1e-30..=1e30).contains(&norm_sq_f32) {
        return f64::from(norm_sq_f32).sqrt();
    }
    vector_l2_norm_f64(vector)
}

fn vector_l2_norm_f64(vector: &[f32]) -> f64 {
    let mut chunks = vector.chunks_exact(8);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for chunk in &mut chunks {
        let &[v0, v1, v2, v3, v4, v5, v6, v7] = chunk else {
            unreachable!();
        };
        let d0 = f64::from(v0);
        let d1 = f64::from(v1);
        let d2 = f64::from(v2);
        let d3 = f64::from(v3);
        let d4 = f64::from(v4);
        let d5 = f64::from(v5);
        let d6 = f64::from(v6);
        let d7 = f64::from(v7);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }
    let mut rem = 0.0_f64;
    for &v in chunks.remainder() {
        let d = f64::from(v);
        rem += d * d;
    }
    (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem).sqrt()
}

fn cosine_dot_4_unrolled(
    query: &[f32],
    c0: &[f32],
    c1: &[f32],
    c2: &[f32],
    c3: &[f32],
) -> [f64; 4] {
    let n = query.len();
    if c0.len() != n || c1.len() != n || c2.len() != n || c3.len() != n {
        return [
            cosine_dot_f64(query, c0),
            cosine_dot_f64(query, c1),
            cosine_dot_f64(query, c2),
            cosine_dot_f64(query, c3),
        ];
    }
    let dots = s3v_index::dot_f32_4x8(c0, c1, c2, c3, query);
    let rows = [c0, c1, c2, c3];
    core::array::from_fn(|i| {
        let dot = dots[i];
        if dot.is_finite() && dot.abs() <= 1e30 {
            f64::from(dot)
        } else {
            cosine_dot_f64(query, rows[i])
        }
    })
}

fn cosine_dot_unrolled(query: &[f32], candidate: &[f32]) -> f64 {
    let dot_f32 = reduce_f32_2x8(query, candidate, accum_f32_8, |vq, vc, rem| {
        vq.mul_add(vc, rem)
    });
    if dot_f32.is_finite() && dot_f32.abs() <= 1e30 {
        return f64::from(dot_f32);
    }
    cosine_dot_f64(query, candidate)
}

fn cosine_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut ca = a[..n].chunks_exact(8);
    let mut cb = b[..n].chunks_exact(8);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        let &[a0, a1, a2, a3, a4, a5, a6, a7] = xa else {
            unreachable!();
        };
        let &[b0, b1, b2, b3, b4, b5, b6, b7] = xb else {
            unreachable!();
        };
        s0 += f64::from(a0) * f64::from(b0);
        s1 += f64::from(a1) * f64::from(b1);
        s2 += f64::from(a2) * f64::from(b2);
        s3 += f64::from(a3) * f64::from(b3);
        s4 += f64::from(a4) * f64::from(b4);
        s5 += f64::from(a5) * f64::from(b5);
        s6 += f64::from(a6) * f64::from(b6);
        s7 += f64::from(a7) * f64::from(b7);
    }
    let mut rem = 0.0_f64;
    for (&va, &vb) in ca.remainder().iter().zip(cb.remainder()) {
        rem += f64::from(va) * f64::from(vb);
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

pub(crate) fn rank_prevalidated_centroid_page<'a>(
    schema: &IndexSchema,
    records: &'a [VersionedDocument],
    precomputed_norms: Option<Option<&[f64]>>,
    skip_keys: &BTreeSet<String>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<(usize, Vec<(&'a VersionedDocument, f64)>)> {
    let inv_query_norm = prepare_query_ranking(schema, vector, top_k, filter)?;
    let prevalidated =
        precomputed_norms.filter(|norms| norms.is_none_or(|n| n.len() == records.len()));
    let skip_empty = skip_keys.is_empty();
    let mut hits: Vec<HitCandidate<'a, &'a VersionedDocument>> = Vec::with_capacity(top_k);
    let mut eligible = 0;
    if schema.metric == Metric::Cosine
        && let Some(Some(norms)) = prevalidated
    {
        let ctx = CosineQueryCtx {
            vector,
            inv_query_norm,
            scale: CosineNormScale::Norm,
            top_k,
        };
        let mut cosine_batch = CosineBatch4::new();
        for (idx, record) in records.iter().enumerate() {
            if (!skip_empty && skip_keys.contains(&record.document.key))
                || !crate::snapshot::shard_owns_key(record.document.key.as_str())
            {
                continue;
            }
            if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
                continue;
            }
            eligible += 1;
            cosine_batch.push(
                record.document.key.as_str(),
                &record.document.vector,
                record,
                norms[idx],
                ctx,
                &mut hits,
            );
        }
        cosine_batch.flush(ctx, &mut hits);
        return Ok((
            eligible,
            hits.into_iter().map(|hit| (hit.item, hit.score)).collect(),
        ));
    }
    if schema.metric == Metric::Euclidean {
        let mut euclidean_batch = EuclideanBatch4::new();
        for record in records {
            let key = &record.document.key;
            if !skip_empty && skip_keys.contains(key) {
                continue;
            }
            if prevalidated.is_none() {
                // Fail closed even when a corrupt record would be excluded by the filter.
                validate_document(schema, &record.document)
                    .map_err(|_| corrupt("invalid query record"))?;
            }
            if !crate::snapshot::shard_owns_key(key.as_str()) {
                continue;
            }
            if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
                continue;
            }
            eligible += 1;
            euclidean_batch.push(
                key.as_str(),
                &record.document.vector,
                record,
                vector,
                top_k,
                &mut hits,
            );
        }
        euclidean_batch.flush(vector, top_k, &mut hits);
        for hit in &mut hits {
            hit.score = hit.score.sqrt();
        }
        return Ok((
            eligible,
            hits.into_iter().map(|hit| (hit.item, hit.score)).collect(),
        ));
    }
    for record in records {
        let key = &record.document.key;
        if !skip_empty && skip_keys.contains(key) {
            continue;
        }
        if prevalidated.is_none() {
            // Fail closed even when a corrupt record would be excluded by the filter.
            validate_document(schema, &record.document)
                .map_err(|_| corrupt("invalid query record"))?;
        }
        if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
            continue;
        }
        eligible += 1;
        let score = score_candidate(
            schema.metric,
            vector,
            inv_query_norm,
            &record.document.vector,
            None,
        );
        push_top_k_hit(&mut hits, top_k, key.as_str(), record, score);
    }
    if schema.metric == Metric::Euclidean {
        for hit in &mut hits {
            hit.score = hit.score.sqrt();
        }
    }
    Ok((
        eligible,
        hits.into_iter().map(|hit| (hit.item, hit.score)).collect(),
    ))
}

#[cfg(test)]
mod original_wal_association_tests {
    use super::*;

    fn fixture() -> (IndexId, IndexSchema, WalRef, WalBatch) {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "resource".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let batch = WalBatch {
            format_version: 1,
            index: id.clone(),
            schema_version: 1,
            request_id: "original".into(),
            mutations: vec![Mutation::Delete {
                key: "document".into(),
            }],
        };
        let reference = WalRef {
            object: ObjectRef {
                key: "objects/opaque-wal".into(),
                sha256: "e".repeat(64),
                bytes: 64,
            },
            token: CommitToken {
                first_sequence: 7,
                last_sequence: 7,
            },
            request_id: "original".into(),
            digest: String::new(),
            slot: None,
        };
        (id, schema, reference, batch)
    }

    #[test]
    fn original_plaintext_digest_preserves_whitespace_and_encoded_digest_domain() {
        let (id, schema, mut reference, batch) = fixture();
        let mut payload = b" \n".to_vec();
        payload.extend(serde_json::to_vec(&batch).unwrap());
        payload.push(b' ');
        reference.digest = s3v_format::layout::checksum(&payload);
        assert_ne!(reference.digest, reference.object.sha256);
        let decoded = decode_original_wal_payload(&id, &reference, &payload).unwrap();
        validate_original_wal_pair(&schema, &reference, &decoded).unwrap();
        let canonical = serde_json::to_vec(&decoded).unwrap();
        assert!(
            matches!(decode_original_wal_payload(&id,&reference,&canonical),Err(QueryError::Corrupt(ref m))if m=="WAL digest or length mismatch")
        );
    }

    #[test]
    fn selected_slot_rejects_mismatched_membership_and_digest_consistent_invalid_content() {
        let (id, schema, mut reference, batch) = fixture();
        reference.slot = Some(2);
        reference.object.key = s3v_format::layout::slot_key(&id, 2).unwrap();
        reference.digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
        let mut data = SlotData {
            plan: SlotPlan {
                header: SlotHeader {
                    slot_format_version: SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 2,
                    kind: SlotKind::Data,
                    epoch: 1,
                    owner: "writer".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: schema.version,
                request_id: batch.request_id.clone(),
                batch_digest: reference.digest.clone(),
                token: reference.token.clone(),
            },
            batch: batch.clone(),
        };
        let wire = serde_json::to_vec(&SlotRecord::Data(data.clone())).unwrap();
        assert_eq!(
            decode_wal_payload(&id, &schema, &reference, &wire).unwrap(),
            batch
        );
        for field in ["digest", "request", "range", "slot"] {
            let mut wrong = reference.clone();
            match field {
                "digest" => wrong.digest = "0".repeat(64),
                "request" => wrong.request_id = "other".into(),
                "range" => wrong.token.last_sequence += 1,
                "slot" => wrong.slot = Some(3),
                _ => unreachable!(),
            }
            assert!(
                matches!(
                    decode_wal_payload(&id, &schema, &wrong, &wire),
                    Err(QueryError::Corrupt(_))
                ),
                "{field}"
            );
        }
        data.batch.mutations[0] = Mutation::Delete { key: String::new() };
        reference.digest = s3v_format::layout::checksum(&serde_json::to_vec(&data.batch).unwrap());
        data.plan.batch_digest.clone_from(&reference.digest);
        let malformed = serde_json::to_vec(&SlotRecord::Data(data)).unwrap();
        assert!(matches!(
            decode_wal_payload(&id, &schema, &reference, &malformed),
            Err(QueryError::Corrupt(_))
        ));
    }

    #[test]
    fn original_association_error_table() {
        for name in [
            "request",
            "first_zero",
            "range",
            "format",
            "schema",
            "index",
            "empty",
            "malformed",
        ] {
            let (id, schema, mut reference, mut batch) = fixture();
            match name {
                "request" => batch.request_id = "other".into(),
                "first_zero" => reference.token.first_sequence = 0,
                "range" => reference.token.last_sequence = 8,
                "format" => batch.format_version = 2,
                "schema" => batch.schema_version = 2,
                "index" => batch.index.index = "other".into(),
                "empty" => batch.mutations.clear(),
                "malformed" => {}
                _ => unreachable!(),
            }
            let payload = if name == "malformed" {
                b"{".to_vec()
            } else {
                serde_json::to_vec(&batch).unwrap()
            };
            reference.digest = s3v_format::layout::checksum(&payload);
            let result = decode_original_wal_payload(&id, &reference, &payload)
                .and_then(|b| validate_original_wal_pair(&schema, &reference, &b));
            let expected = match name {
                "request" => "WAL request identity mismatch or duplicate",
                "first_zero" | "range" => "noncontiguous WAL token range",
                "format" | "schema" => "unsupported WAL format or schema",
                "index" => "WAL index identity mismatch",
                "empty" => "invalid committed mutations",
                "malformed" => "invalid WAL encoding",
                _ => unreachable!(),
            };
            assert!(
                matches!(result,Err(QueryError::Corrupt(ref m))if m==expected),
                "{name}: {result:?}"
            );
        }
    }

    #[test]
    fn rank_prevalidated_centroid_page_matches_rank_records_and_tie_breaks() {
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let dim = 19; // Covers 8-lane unrolling plus remainder.
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric,
            };
            let query: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32) + 0.5).collect();
            let make_doc = |key: &str, seq: u64, scale: f32, tag: &str| VersionedDocument {
                sequence: seq,
                document: Document {
                    key: key.into(),
                    vector: (0..dim)
                        .map(|i| (((i + seq as usize) % 7) as f32 + 1.0) * scale)
                        .collect(),
                    metadata: BTreeMap::from([(
                        "tag".into(),
                        serde_json::Value::String(tag.into()),
                    )]),
                    text: None,
                },
            };
            // "doc-a" and "doc-b" share identical vectors to test deterministic key tie-breaking.
            let records = vec![
                make_doc("doc-b", 2, 1.0, "keep"),
                make_doc("doc-a", 1, 1.0, "keep"),
                make_doc("doc-c", 3, 2.5, "drop"),
                make_doc("doc-skip", 4, 0.25, "keep"),
                make_doc("doc-d", 5, 1.5, "keep"),
            ];
            let skip = BTreeSet::from(["doc-skip".to_string()]);
            let filter = s3v_filter::Filter::Eq {
                field: "tag".into(),
                value: serde_json::Value::String("keep".into()),
            };
            let norms: Option<Vec<f64>> = (metric == Metric::Cosine).then(|| {
                records
                    .iter()
                    .map(|r| vector_l2_norm(&r.document.vector))
                    .collect()
            });

            for use_filter in [None, Some(&filter)] {
                let live = records
                    .iter()
                    .filter(|r| !skip.contains(&r.document.key))
                    .map(|r| (&r.document.key, r));
                let (expected_eligible, expected_hits) =
                    rank_records(&schema, live, &query, 3, use_filter).unwrap();
                let (actual_eligible, actual_hits) = rank_prevalidated_centroid_page(
                    &schema,
                    &records,
                    Some(norms.as_deref()),
                    &skip,
                    &query,
                    3,
                    use_filter,
                )
                .unwrap();
                assert_eq!(actual_eligible, expected_eligible);
                assert_eq!(actual_hits.len(), expected_hits.len());
                for ((a_doc, a_dist), (e_doc, e_dist)) in actual_hits.iter().zip(&expected_hits) {
                    assert_eq!(a_doc.document.key, e_doc.document.key);
                    assert_eq!(a_doc.sequence, e_doc.sequence);
                    assert!(
                        (*a_dist - *e_dist).abs() < 1e-12,
                        "{metric:?} distance mismatch for {}: {a_dist} vs {e_dist}",
                        a_doc.document.key
                    );
                }
            }
        }
    }

    #[test]
    fn rank_prevalidated_centroid_page_unvalidated_still_rejects_corrupt_live_records() {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let records = vec![
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "overwritten-bad".into(),
                    vector: vec![1.0], // Wrong dimension, skipped via overlay.
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "live-bad".into(),
                    vector: vec![f32::NAN, 1.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let skip = BTreeSet::from(["overwritten-bad".to_string()]);
        let err =
            rank_prevalidated_centroid_page(&schema, &records, None, &skip, &[1.0, 0.0], 1, None)
                .unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "invalid query record"));
    }

    #[test]
    fn rank_records_rejects_corrupt_documents_even_after_top_k_early_reject_fill() {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let docs = [
            (
                "doc-1".to_string(),
                VersionedDocument {
                    sequence: 1,
                    document: Document {
                        key: "doc-1".into(),
                        vector: vec![0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
            (
                "doc-bad".to_string(),
                VersionedDocument {
                    sequence: 2,
                    document: Document {
                        key: "doc-bad".into(),
                        vector: vec![f32::NAN, 10.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
        ];
        let refs = docs.iter().map(|(k, v)| (k, v));
        let err = rank_records(&schema, refs, &[0.0, 0.0], 1, None).unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "invalid query record"));
    }

    #[test]
    fn score_prevalidated_and_overlay_records_matches_score_records_across_metrics_and_filters() {
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("keep".into()),
        };
        let make_doc = |key: &str, seq: u64, vector: Vec<f32>, tag: &str| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::from([("tag".into(), serde_json::Value::String(tag.into()))]),
                text: None,
            },
        };

        for metric in [Metric::Euclidean, Metric::Cosine] {
            for dim in [19_usize, 771_usize] {
                let schema = IndexSchema {
                    version: 1,
                    dimension: dim,
                    metric,
                };
                let query: Vec<f32> = (0..dim).map(|i| ((i % 7) as f32) * 0.25 + 0.5).collect();
                let tied_vec: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32) * 0.5 + 1.0).collect();

                let prevalidated_docs = [
                    make_doc("doc-b", 2, tied_vec.clone(), "keep"),
                    make_doc("doc-a", 1, tied_vec.clone(), "keep"),
                    make_doc(
                        "doc-c",
                        3,
                        (0..dim).map(|i| ((i % 9) as f32) * 0.3 + 0.2).collect(),
                        "drop",
                    ),
                    make_doc(
                        "doc-d",
                        4,
                        (0..dim).map(|i| ((i % 11) as f32) * 0.15 + 0.7).collect(),
                        "keep",
                    ),
                ];
                let overlay_docs: BTreeMap<String, VersionedDocument> = [
                    make_doc("doc-ov-b", 6, tied_vec.clone(), "keep"),
                    make_doc("doc-ov-a", 5, tied_vec.clone(), "keep"),
                    make_doc(
                        "doc-ov-near",
                        7,
                        query.iter().map(|&v| v + 0.01).collect(),
                        "keep",
                    ),
                    make_doc("doc-ov-drop", 8, query.clone(), "drop"),
                ]
                .into_iter()
                .map(|d| (d.document.key.clone(), d))
                .collect();

                let mut combined: BTreeMap<String, VersionedDocument> = prevalidated_docs
                    .iter()
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                combined.extend(overlay_docs.clone());

                for use_inv_norms in [true, false] {
                    let prevalidated_iter = prevalidated_docs.iter().enumerate().map(|(i, d)| {
                        let inv_norm = (use_inv_norms && metric == Metric::Cosine && i % 2 == 0)
                            .then(|| 1.0 / vector_l2_norm(&d.document.vector));
                        (d, inv_norm)
                    });
                    for use_filter in [None, Some(&filter)] {
                        let expected =
                            score_records(&schema, &combined, &query, 4, use_filter).unwrap();
                        let actual = score_prevalidated_and_overlay_records(
                            &schema,
                            prevalidated_iter.clone(),
                            overlay_docs.iter(),
                            &query,
                            4,
                            use_filter,
                        )
                        .unwrap();
                        let borrowed = score_prevalidated_borrowed_and_overlay_records(
                            &schema,
                            prevalidated_iter
                                .clone()
                                .filter(|(doc, _)| {
                                    use_filter.is_none_or(|f| matches(f, &doc.document.metadata))
                                })
                                .map(|(doc, inv_norm)| {
                                    Ok(PrevalidatedBorrowedRecord {
                                        key: doc.document.key.as_str(),
                                        sequence: doc.sequence,
                                        vector: &doc.document.vector,
                                        inv_norm,
                                    })
                                }),
                            overlay_docs.iter(),
                            &query,
                            4,
                            use_filter,
                        )
                        .unwrap();
                        assert_eq!(borrowed.len(), actual.len());
                        for (b, a) in borrowed.iter().zip(&actual) {
                            assert_eq!(b.key, a.key, "borrowed parity metric={metric:?} dim={dim}");
                            assert_eq!(
                                b.sequence, a.sequence,
                                "borrowed parity metric={metric:?} dim={dim}"
                            );
                            assert!(
                                (b.distance - a.distance).abs() < 1e-12,
                                "borrowed parity metric={metric:?} dim={dim}"
                            );
                        }
                        assert_eq!(actual.len(), expected.len());
                        for (a, e) in actual.iter().zip(&expected) {
                            assert_eq!(a.key, e.key, "metric={metric:?} dim={dim}");
                            assert_eq!(a.sequence, e.sequence, "metric={metric:?} dim={dim}");
                            assert!(
                                (a.distance - e.distance).abs() < 1e-5,
                                "metric={metric:?} dim={dim} key={}: {} vs {}",
                                a.key,
                                a.distance,
                                e.distance
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn score_prevalidated_and_overlay_records_handles_extreme_and_cancellation_vectors() {
        let dim = 27;
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric,
            };
            let query = vec![100.0_f32; dim];
            let mut close = vec![100.0_f32; dim];
            close[0] += 1e-3;
            let mut close_ov = vec![100.0_f32; dim];
            close_ov[1] += 2e-3;
            let mut large = vec![1e16_f32; dim];
            large[0] = 3e16;
            let mut large_tilted = vec![1e16_f32; dim];
            large_tilted[dim - 1] = -1e16;
            let mut tiny = vec![1e-8_f32; dim];
            tiny[0] = 2e-8;

            let prevalidated_docs = [
                VersionedDocument {
                    sequence: 1,
                    document: Document {
                        key: "close-pre".into(),
                        vector: close.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 2,
                    document: Document {
                        key: "large-pre".into(),
                        vector: large.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 3,
                    document: Document {
                        key: "tiny-pre".into(),
                        vector: tiny.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ];
            let overlay_docs: BTreeMap<String, VersionedDocument> = [
                VersionedDocument {
                    sequence: 4,
                    document: Document {
                        key: "close-ov".into(),
                        vector: close_ov,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 5,
                    document: Document {
                        key: "large-tilted-ov".into(),
                        vector: large_tilted,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ]
            .into_iter()
            .map(|d| (d.document.key.clone(), d))
            .collect();

            let mut combined: BTreeMap<String, VersionedDocument> = prevalidated_docs
                .iter()
                .map(|d| (d.document.key.clone(), d.clone()))
                .collect();
            combined.extend(overlay_docs.clone());

            let prevalidated_iter = prevalidated_docs.iter().map(|d| {
                let inv_norm =
                    (metric == Metric::Cosine).then(|| 1.0 / vector_l2_norm(&d.document.vector));
                (d, inv_norm)
            });

            let expected = score_records(&schema, &combined, &query, 5, None).unwrap();
            let actual = score_prevalidated_and_overlay_records(
                &schema,
                prevalidated_iter,
                overlay_docs.iter(),
                &query,
                5,
                None,
            )
            .unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.key, e.key, "metric={metric:?}");
                assert_eq!(a.sequence, e.sequence, "metric={metric:?}");
                assert!(
                    (a.distance - e.distance).abs() <= e.distance.abs().max(1.0) * 1e-6,
                    "metric={metric:?} key={}: {} vs {}",
                    a.key,
                    a.distance,
                    e.distance
                );
            }
        }
    }

    #[test]
    fn score_prevalidated_and_overlay_records_fails_closed_on_corrupt_unvalidated_and_invalid_inputs()
     {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("keep".into()),
        };
        let prevalidated_doc = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "good-pre".into(),
                vector: vec![0.0, 0.0],
                metadata: BTreeMap::from([(
                    "tag".into(),
                    serde_json::Value::String("keep".into()),
                )]),
                text: None,
            },
        };

        // Corrupt vector in unvalidated fails closed even when excluded by filter and top_k is full.
        let bad_dim_doc = VersionedDocument {
            sequence: 2,
            document: Document {
                key: "bad-dim".into(),
                vector: vec![1.0],
                metadata: BTreeMap::from([(
                    "tag".into(),
                    serde_json::Value::String("drop".into()),
                )]),
                text: None,
            },
        };
        let bad_key = "bad-dim".to_string();
        let err = score_prevalidated_and_overlay_records(
            &schema,
            std::iter::once((&prevalidated_doc, None)),
            std::iter::once((&bad_key, &bad_dim_doc)),
            &[0.0, 0.0],
            1,
            Some(&filter),
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "invalid query record"));

        // Non-finite vector in unvalidated fails closed.
        let nan_doc = VersionedDocument {
            sequence: 3,
            document: Document {
                key: "nan-doc".into(),
                vector: vec![f32::NAN, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let nan_key = "nan-doc".to_string();
        let err = score_prevalidated_and_overlay_records(
            &schema,
            std::iter::empty(),
            std::iter::once((&nan_key, &nan_doc)),
            &[0.0, 0.0],
            1,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "invalid query record"));

        // Key mismatch in unvalidated fails closed.
        let good_ov = VersionedDocument {
            sequence: 4,
            document: Document {
                key: "actual-key".into(),
                vector: vec![1.0, 2.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let wrong_key = "different-key".to_string();
        let err = score_prevalidated_and_overlay_records(
            &schema,
            std::iter::empty(),
            std::iter::once((&wrong_key, &good_ov)),
            &[0.0, 0.0],
            1,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "record key mismatch"));

        // Up-front validation of top_k and query vector.
        let err = score_prevalidated_and_overlay_records(
            &schema,
            std::iter::empty(),
            std::iter::empty(),
            &[0.0, 0.0],
            0,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Invalid(_)));
        let err = score_prevalidated_and_overlay_records(
            &schema,
            std::iter::empty(),
            std::iter::empty(),
            &[f32::NAN, 0.0],
            1,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Invalid(_)));
    }

    #[test]
    fn score_prevalidated_borrowed_propagates_prefilter_errors_and_ties_cosine_batch_4() {
        let dim = 16;
        let query = vec![1.0_f32; dim];
        let docs: Vec<VersionedDocument> = (0..6usize)
            .map(|i| VersionedDocument {
                sequence: i as u64 + 1,
                document: Document {
                    key: format!("k-{:02}", 5 - i),
                    vector: vec![2.0_f32; dim],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();

        for metric in [Metric::Cosine, Metric::Euclidean] {
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric,
            };
            let borrowed = score_prevalidated_borrowed_and_overlay_records(
                &schema,
                docs.iter().map(|doc| {
                    Ok(PrevalidatedBorrowedRecord {
                        key: doc.document.key.as_str(),
                        sequence: doc.sequence,
                        vector: &doc.document.vector,
                        inv_norm: (metric == Metric::Cosine)
                            .then(|| 1.0 / vector_l2_norm(&doc.document.vector)),
                    })
                }),
                std::iter::empty(),
                &query,
                4,
                None,
            )
            .unwrap();
            assert_eq!(
                borrowed.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                vec!["k-00", "k-01", "k-02", "k-03"],
                "exact lexicographical tie-break across 6 items (CosineBatch4 + tail)"
            );
            if metric == Metric::Euclidean {
                // sqrt(16 * (1 - 2)^2) == 4.0
                assert!((borrowed[0].distance - 4.0).abs() < 1e-12);
            }
        }

        // Prevalidated iterator error fails closed.
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let err = score_prevalidated_borrowed_and_overlay_records(
            &schema,
            [
                Ok(PrevalidatedBorrowedRecord {
                    key: "ok",
                    sequence: 1,
                    vector: &docs[0].document.vector,
                    inv_norm: Some(1.0 / vector_l2_norm(&docs[0].document.vector)),
                }),
                Err(corrupt("corrupt cached rerank metadata")),
            ],
            std::iter::empty(),
            &query,
            2,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, QueryError::Corrupt(m) if m == "corrupt cached rerank metadata"));
    }

    #[test]
    fn cosine_dot_4_unrolled_matches_scalar_f64_across_dimensions_and_overflow() {
        for dim in [13_usize, 768_usize] {
            let query: Vec<f32> = (0..dim)
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.35 + 0.1)
                .collect();
            let rows: [Vec<f32>; 4] = core::array::from_fn(|r| {
                (0..dim)
                    .map(|i| (((i * (r + 3) + r * 5) % 17) as f32 - 8.0) * 0.25 + 0.05)
                    .collect()
            });
            let got = cosine_dot_4_unrolled(&query, &rows[0], &rows[1], &rows[2], &rows[3]);
            for (idx, row) in rows.iter().enumerate() {
                let expected: f64 = query
                    .iter()
                    .zip(row)
                    .map(|(&q, &c)| f64::from(q) * f64::from(c))
                    .sum();
                assert!(
                    (got[idx] - expected).abs() <= expected.abs().max(1.0) * 1e-5,
                    "dim={dim} row={idx}: got {} vs expected {expected}",
                    got[idx]
                );
            }
        }

        // Near-overflow row (> 1e30 in f32) and f32-overflowing cancellation row fall back to f64.
        let mut q = vec![1.0_f32; 13];
        q[0] = 1e20;
        let mut r0 = vec![1.0_f32; 13];
        r0[0] = 1e15; // product = 1e35 > 1e30 -> f64 fallback
        let mut r1 = vec![0.5_f32; 13];
        r1[0] = 1e20;
        r1[1] = 1e20;
        let mut q_cancel = q.clone();
        q_cancel[1] = -1e20; // r1 dot: +1e40 - 1e40 = NaN in f32 -> f64 fallback
        let r2 = vec![0.25_f32; 13];
        let mut r3 = vec![2.0_f32; 13];
        r3[0] = 0.0;
        let got = cosine_dot_4_unrolled(&q_cancel, &r0, &r1, &r2, &r3);
        for (idx, row) in [&r0, &r1, &r2, &r3].into_iter().enumerate() {
            let expected: f64 = q_cancel
                .iter()
                .zip(row.iter())
                .map(|(&qv, &cv)| f64::from(qv) * f64::from(cv))
                .sum();
            assert!(
                (got[idx] - expected).abs() <= expected.abs().max(1.0) * 1e-6,
                "overflow row={idx}: got {} vs expected {expected}",
                got[idx]
            );
        }

        // Dimension mismatch falls back safely without panicking.
        let mismatched = vec![2.0_f32; 5];
        let short_q = vec![1.0_f32; 13];
        let got_mismatch = cosine_dot_4_unrolled(&short_q, &mismatched, &r2, &r3, &r2);
        assert_eq!(got_mismatch[0], cosine_dot_f64(&short_q, &mismatched));
        assert_eq!(got_mismatch[1], cosine_dot_f64(&short_q, &r2));
        assert_eq!(got_mismatch[2], cosine_dot_f64(&short_q, &r3));
    }

    #[test]
    fn batched_cosine_scoring_matches_scalar_f64_reference_for_768d_13d_ties_and_near_overflow() {
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("keep".into()),
        };
        let make_doc = |key: &str, seq: u64, vector: Vec<f32>, tag: &str| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::from([("tag".into(), serde_json::Value::String(tag.into()))]),
                text: None,
            },
        };
        let scalar_cosine_distance = |q: &[f32], c: &[f32]| -> f64 {
            let q_norm: f64 = q
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let c_norm: f64 = c
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let dot: f64 = q
                .iter()
                .zip(c)
                .map(|(&qv, &cv)| f64::from(qv) * f64::from(cv))
                .sum();
            1.0 - (dot / (q_norm * c_norm)).clamp(-1.0, 1.0)
        };

        for dim in [13_usize, 768_usize] {
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric: Metric::Cosine,
            };
            let query: Vec<f32> = (0..dim).map(|i| ((i % 7) as f32) * 0.25 + 0.5).collect();
            let tied_vec: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32) * 0.3 + 1.0).collect();

            // 11 kept records (2 full 4-batches + 3 remainder), plus filtered and skipped records.
            let mut records = vec![
                make_doc("tie-b", 1, tied_vec.clone(), "keep"),
                make_doc("tie-a", 2, tied_vec.clone(), "keep"),
                make_doc("skip-me", 3, query.clone(), "keep"),
                make_doc("drop-me", 4, query.clone(), "drop"),
            ];
            for idx in 0..8_usize {
                let mut vec: Vec<f32> = (0..dim)
                    .map(|j| (((j + idx * 3) % 11) as f32) * 0.2 + 0.4)
                    .collect();
                if idx == 5 {
                    // Near-overflow components still valid as finite f32s.
                    vec.fill(1e16_f32);
                    vec[0] = 2e16_f32;
                }
                records.push(make_doc(
                    &format!("rec-{idx:02}"),
                    (idx as u64) + 10,
                    vec,
                    "keep",
                ));
            }
            records.push(make_doc(
                "rec-tail",
                99,
                (0..dim).map(|j| ((j % 3) as f32) + 0.5).collect(),
                "keep",
            ));

            let skip = BTreeSet::from(["skip-me".to_string()]);
            let norms: Vec<f64> = records
                .iter()
                .map(|r| vector_l2_norm(&r.document.vector))
                .collect();

            let mut expected: Vec<(&VersionedDocument, f64)> = records
                .iter()
                .filter(|r| !skip.contains(&r.document.key))
                .filter(|r| matches(&filter, &r.document.metadata))
                .map(|r| (r, scalar_cosine_distance(&query, &r.document.vector)))
                .collect();
            let expected_eligible = expected.len();
            expected.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.0.document.key.cmp(&b.0.document.key))
            });
            expected.truncate(6);

            let (actual_eligible, actual_page) = rank_prevalidated_centroid_page(
                &schema,
                &records,
                Some(Some(&norms)),
                &skip,
                &query,
                6,
                Some(&filter),
            )
            .unwrap();
            assert_eq!(actual_eligible, expected_eligible);
            assert_eq!(actual_page.len(), expected.len());
            for ((a_doc, a_dist), (e_doc, e_dist)) in actual_page.iter().zip(&expected) {
                assert_eq!(a_doc.document.key, e_doc.document.key, "dim={dim}");
                assert!(
                    (*a_dist - *e_dist).abs() < 1e-5,
                    "dim={dim} key={}: {a_dist} vs {e_dist}",
                    a_doc.document.key
                );
            }

            let prevalidated_iter = records
                .iter()
                .zip(norms.iter())
                .filter(|(r, _)| !skip.contains(&r.document.key))
                .map(|(r, &norm)| (r, Some(1.0 / norm)));
            let overlay_hits = score_prevalidated_and_overlay_records(
                &schema,
                prevalidated_iter,
                std::iter::empty(),
                &query,
                6,
                Some(&filter),
            )
            .unwrap();
            assert_eq!(overlay_hits.len(), expected.len());
            for (a, (e_doc, e_dist)) in overlay_hits.iter().zip(&expected) {
                assert_eq!(a.key, e_doc.document.key, "dim={dim}");
                assert!(
                    (a.distance - *e_dist).abs() < 1e-5,
                    "dim={dim} overlay key={}: {} vs {e_dist}",
                    a.key,
                    a.distance
                );
            }
        }
    }

    #[test]
    fn dedup_and_select_top_hits_handles_both_orders_and_partial_selection() {
        let hit = |key: &str, distance: f64, sequence: u64| SearchHit {
            key: key.into(),
            distance,
            sequence,
        };
        assert!(dedup_and_select_top_hits(Vec::new(), 5, SearchHitDedupOrder::ByRank).is_empty());
        assert!(
            dedup_and_select_top_hits(
                vec![(hit("a", 0.1, 1), 0)],
                0,
                SearchHitDedupOrder::ByDistanceThenRank,
            )
            .is_empty()
        );

        let by_rank = dedup_and_select_top_hits(
            vec![
                (hit("dup", 10.0, 1), 0),
                (hit("dup", 0.1, 2), 1),
                (hit("k-b", 0.5, 3), 2),
                (hit("k-a", 0.5, 4), 3),
                (hit("k-c", 0.2, 5), 4),
            ],
            3,
            SearchHitDedupOrder::ByRank,
        );
        assert_eq!(
            by_rank,
            vec![hit("k-c", 0.2, 5), hit("k-a", 0.5, 4), hit("k-b", 0.5, 3)]
        );

        let by_dist_then_rank = dedup_and_select_top_hits(
            vec![
                (hit("dup", 0.25, 11), 0),
                (hit("dup", 0.25, 22), 1),
                (hit("dup", 0.1, 33), 2),
                (hit("tie", 0.25, 44), 3),
                (hit("tie", 0.25, 55), 4),
                (hit("neg-zero", -0.0, 66), 5),
                (hit("pos-zero", 0.0, 77), 6),
            ],
            4,
            SearchHitDedupOrder::ByDistanceThenRank,
        );
        assert_eq!(
            by_dist_then_rank,
            vec![
                hit("neg-zero", -0.0, 66),
                hit("pos-zero", 0.0, 77),
                hit("dup", 0.1, 33),
                hit("tie", 0.25, 44),
            ]
        );
    }

    #[test]
    fn euclidean_squared_4_unrolled_matches_scalar_and_fallbacks() {
        for dim in [1_usize, 7, 8, 13, 128, 768, 1536, 4096] {
            let query: Vec<f32> = (0..dim)
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.35 + 0.1)
                .collect();
            let rows: [Vec<f32>; 4] = core::array::from_fn(|r| {
                if r == 3 {
                    // Identical vector must produce exact 0.0.
                    query.clone()
                } else {
                    (0..dim)
                        .map(|i| (((i * (r + 3) + r * 5) % 17) as f32 - 8.0) * 0.25 + 0.05)
                        .collect()
                }
            });
            let got = euclidean_squared_4_unrolled(&query, &rows[0], &rows[1], &rows[2], &rows[3]);
            for (idx, row) in rows.iter().enumerate() {
                let single = euclidean_squared_unrolled(&query, row);
                let f64_ref = euclidean_squared_f64(&query, row);
                assert_eq!(
                    got[idx].to_bits(),
                    single.to_bits(),
                    "dim={dim} row={idx}: exact parity mismatch {} vs {single}",
                    got[idx]
                );
                assert!(
                    (got[idx] - f64_ref).abs() <= f64_ref.abs().max(1.0) * 1e-5,
                    "dim={dim} row={idx}: got {} vs f64_ref {f64_ref}",
                    got[idx]
                );
            }
            assert_eq!(got[3], 0.0);
        }

        struct FallbackCase {
            name: &'static str,
            q: Vec<f32>,
            rows: [Vec<f32>; 4],
        }
        let cases = [
            FallbackCase {
                name: "tiny-diff < 1e-5 cancellation fallback",
                q: vec![1.0_f32; 13],
                rows: [
                    {
                        let mut v = vec![1.0_f32; 13];
                        v[0] += 1e-4; // diff^2 = 1e-8 < 1e-5 -> f64 fallback
                        v
                    },
                    {
                        let mut v = vec![1.0_f32; 13];
                        v[12] -= 5e-4; // remainder lane diff^2 = 2.5e-7 < 1e-5 -> f64 fallback
                        v
                    },
                    vec![1.0_f32; 13], // exact 0.0
                    vec![2.0_f32; 13], // normal path
                ],
            },
            FallbackCase {
                name: "huge > 1e30 near-overflow and non-finite f32 sum fallback",
                q: vec![0.0_f32; 13],
                rows: [
                    {
                        let mut v = vec![0.0_f32; 13];
                        v[0] = 1e16; // squared = 1e32 > 1e30 -> f64 fallback
                        v
                    },
                    {
                        let mut v = vec![0.0_f32; 13];
                        v[12] = 1e20; // squared = 1e40 -> inf in f32 -> f64 fallback
                        v
                    },
                    {
                        let mut v = vec![0.0_f32; 13];
                        v[0] = 1e10; // squared = 1e20 -> normal path
                        v
                    },
                    vec![0.0_f32; 13],
                ],
            },
            FallbackCase {
                name: "tiny-diff f32 underflow-to-zero falls back to f64",
                q: vec![0.0_f32; 13],
                rows: [
                    {
                        let mut v = vec![0.0_f32; 13];
                        v[0] = 1e-23; // (1e-23)^2 underflows to 0.0 in f32
                        v
                    },
                    {
                        let mut v = vec![0.0_f32; 13];
                        v[12] = 1e-23; // remainder lane underflow
                        v
                    },
                    vec![0.0_f32; 13],  // exact match
                    vec![-0.0_f32; 13], // signed-zero exact match
                ],
            },
        ];
        for case in &cases {
            let got = euclidean_squared_4_unrolled(
                &case.q,
                &case.rows[0],
                &case.rows[1],
                &case.rows[2],
                &case.rows[3],
            );
            for (idx, row) in case.rows.iter().enumerate() {
                let single = euclidean_squared_unrolled(&case.q, row);
                let f64_ref = euclidean_squared_f64(&case.q, row);
                assert_eq!(
                    got[idx].to_bits(),
                    single.to_bits(),
                    "{} row={idx}: {} vs {single}",
                    case.name,
                    got[idx]
                );
                assert!(
                    (got[idx] - f64_ref).abs() <= f64_ref.abs().max(1.0) * 1e-6,
                    "{} row={idx}: {} vs f64_ref {f64_ref}",
                    case.name,
                    got[idx]
                );
            }
        }

        // Mismatched slice lengths fall back safely to per-row f64 without panicking.
        let short_q = vec![1.0_f32; 13];
        let mismatched = vec![2.5_f32; 5];
        let r1 = vec![2.0_f32; 13];
        let r2 = vec![3.0_f32; 20];
        let r3 = vec![4.0_f32; 13];
        let got_mismatch = euclidean_squared_4_unrolled(&short_q, &mismatched, &r1, &r2, &r3);
        for (idx, row) in [&mismatched, &r1, &r2, &r3].into_iter().enumerate() {
            assert_eq!(
                got_mismatch[idx].to_bits(),
                euclidean_squared_f64(&short_q, row).to_bits(),
                "mismatch row={idx}"
            );
        }
    }

    #[test]
    fn euclidean_underflow_falls_back_to_f64_and_preserves_top_k_ordering() {
        // Explicit check that sub-1e-19 differences underflowing in f32 still produce positive f64 distances.
        let q13 = vec![0.0_f32; 13];
        let u0 = {
            let mut v = vec![0.0_f32; 13];
            v[0] = 1e-23;
            v
        };
        let u_rem = {
            let mut v = vec![0.0_f32; 13];
            v[12] = 1e-23;
            v
        };
        let z = vec![0.0_f32; 13];
        let nz = vec![-0.0_f32; 13];
        let sq4 = euclidean_squared_4_unrolled(&q13, &u0, &u_rem, &z, &nz);
        assert!(sq4[0] > 0.0 && sq4[1] > 0.0);
        assert_eq!(sq4[2], 0.0);
        assert_eq!(sq4[3], 0.0);
        assert_eq!(sq4[0].to_bits(), euclidean_squared_f64(&q13, &u0).to_bits());
        assert_eq!(
            sq4[1].to_bits(),
            euclidean_squared_f64(&q13, &u_rem).to_bits()
        );
        assert_eq!(
            euclidean_squared_unrolled(&q13, &u0).to_bits(),
            sq4[0].to_bits()
        );

        let make_vec_doc = |key: &str, seq: u64, vector: Vec<f32>| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::new(),
                text: None,
            },
        };

        for dim in [1_usize, 13_usize] {
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric: Metric::Euclidean,
            };
            let query = vec![0.0_f32; dim];
            let underflow_lane0 = {
                let mut v = vec![0.0_f32; dim];
                v[0] = 1e-23;
                v
            };
            let underflow_last = {
                let mut v = vec![0.0_f32; dim];
                v[dim - 1] = 2e-23;
                v
            };
            let exact = vec![0.0_f32; dim];

            // Compare both remainder-only (2 docs) and full 4-batch + remainder (5 docs) layouts.
            // Lexicographically earlier key "a-underflow" must NOT tie or beat "z-exact".
            for records in [
                vec![
                    make_vec_doc("a-underflow", 1, underflow_lane0.clone()),
                    make_vec_doc("z-exact", 2, exact.clone()),
                ],
                vec![
                    make_vec_doc("a-underflow", 1, underflow_lane0.clone()),
                    make_vec_doc("b-underflow", 2, underflow_last.clone()),
                    make_vec_doc("c-underflow", 3, underflow_last.clone()),
                    make_vec_doc("d-underflow", 4, underflow_lane0.clone()),
                    make_vec_doc("z-exact", 5, exact.clone()),
                ],
            ] {
                let (_, page_top1) = rank_prevalidated_centroid_page(
                    &schema,
                    &records,
                    None,
                    &BTreeSet::new(),
                    &query,
                    1,
                    None,
                )
                .unwrap();
                assert_eq!(page_top1.len(), 1);
                assert_eq!(page_top1[0].0.document.key, "z-exact");
                assert_eq!(page_top1[0].1, 0.0);

                let (_, page_top2) = rank_prevalidated_centroid_page(
                    &schema,
                    &records,
                    None,
                    &BTreeSet::new(),
                    &query,
                    2,
                    None,
                )
                .unwrap();
                assert_eq!(page_top2[0].0.document.key, "z-exact");
                assert_eq!(page_top2[1].0.document.key, "a-underflow");
                assert!(page_top2[1].1 > 0.0);

                let borrowed_top1 = score_prevalidated_borrowed_and_overlay_records(
                    &schema,
                    records.iter().map(|r| {
                        Ok(PrevalidatedBorrowedRecord {
                            key: r.document.key.as_str(),
                            sequence: r.sequence,
                            vector: &r.document.vector,
                            inv_norm: None,
                        })
                    }),
                    std::iter::empty(),
                    &query,
                    1,
                    None,
                )
                .unwrap();
                assert_eq!(borrowed_top1.len(), 1);
                assert_eq!(borrowed_top1[0].key, "z-exact");
                assert_eq!(borrowed_top1[0].distance, 0.0);
            }
        }
    }

    #[test]
    fn batched_euclidean_scoring_matches_scalar_reference_across_counts_and_ties() {
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("keep".into()),
        };
        let make_doc = |key: &str, seq: u64, vector: Vec<f32>, tag: &str| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::from([("tag".into(), serde_json::Value::String(tag.into()))]),
                text: None,
            },
        };

        for dim in [13_usize, 768_usize] {
            let schema = IndexSchema {
                version: 1,
                dimension: dim,
                metric: Metric::Euclidean,
            };
            let query: Vec<f32> = (0..dim).map(|i| ((i % 7) as f32) * 0.25 + 0.5).collect();
            let tied_vec: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32) * 0.3 + 1.0).collect();

            for count in 1..=9_usize {
                let mut records = Vec::with_capacity(count + 2);
                for idx in 0..count {
                    // First two live records tie on distance with reversed key order ("tie-b", "tie-a").
                    let (key, vec) = if idx == 0 {
                        ("tie-b".to_string(), tied_vec.clone())
                    } else if idx == 1 {
                        ("tie-a".to_string(), tied_vec.clone())
                    } else {
                        let mut v: Vec<f32> = (0..dim)
                            .map(|j| (((j + idx * 3) % 11) as f32) * 0.2 + 0.4)
                            .collect();
                        if idx == 5 {
                            // Exercise f32->f64 overflow fallback inside a full 4-batch.
                            v.fill(1e16_f32);
                        }
                        (format!("rec-{idx:02}"), v)
                    };
                    records.push(make_doc(&key, (idx as u64) + 1, vec, "keep"));
                }
                records.push(make_doc("skip-me", 100, query.clone(), "keep"));
                records.push(make_doc("drop-me", 101, query.clone(), "drop"));

                let skip = BTreeSet::from(["skip-me".to_string()]);
                let top_k = 5;
                let mut expected: Vec<(&VersionedDocument, f64)> = records
                    .iter()
                    .filter(|r| !skip.contains(&r.document.key))
                    .filter(|r| matches(&filter, &r.document.metadata))
                    .map(|r| (r, euclidean_squared_f64(&query, &r.document.vector).sqrt()))
                    .collect();
                let expected_eligible = expected.len();
                expected.sort_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| a.0.document.key.cmp(&b.0.document.key))
                });
                expected.truncate(top_k);

                for prevalidated_arg in [Some(None), None] {
                    let (actual_eligible, actual_page) = rank_prevalidated_centroid_page(
                        &schema,
                        &records,
                        prevalidated_arg,
                        &skip,
                        &query,
                        top_k,
                        Some(&filter),
                    )
                    .unwrap();
                    assert_eq!(
                        actual_eligible, expected_eligible,
                        "dim={dim} count={count}"
                    );
                    assert_eq!(actual_page.len(), expected.len(), "dim={dim} count={count}");
                    for ((a_doc, a_dist), (e_doc, e_dist)) in actual_page.iter().zip(&expected) {
                        assert_eq!(
                            a_doc.document.key, e_doc.document.key,
                            "dim={dim} count={count}"
                        );
                        assert!(
                            (*a_dist - *e_dist).abs() <= e_dist.abs().max(1.0) * 1e-6,
                            "dim={dim} count={count} key={}: {a_dist} vs {e_dist}",
                            a_doc.document.key
                        );
                    }
                }

                let borrowed_hits = score_prevalidated_borrowed_and_overlay_records(
                    &schema,
                    records
                        .iter()
                        .filter(|r| !skip.contains(&r.document.key))
                        .filter(|r| matches(&filter, &r.document.metadata))
                        .map(|r| {
                            Ok(PrevalidatedBorrowedRecord {
                                key: r.document.key.as_str(),
                                sequence: r.sequence,
                                vector: &r.document.vector,
                                inv_norm: None,
                            })
                        }),
                    std::iter::empty(),
                    &query,
                    top_k,
                    Some(&filter),
                )
                .unwrap();
                assert_eq!(
                    borrowed_hits.len(),
                    expected.len(),
                    "dim={dim} count={count}"
                );
                for (a, (e_doc, e_dist)) in borrowed_hits.iter().zip(&expected) {
                    assert_eq!(a.key, e_doc.document.key, "dim={dim} count={count}");
                    assert!(
                        (a.distance - *e_dist).abs() <= e_dist.abs().max(1.0) * 1e-6,
                        "dim={dim} count={count} borrowed key={}: {} vs {e_dist}",
                        a.key,
                        a.distance
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "Batch 11 Track 2 release microbenchmark: run with `cargo test --locked --release -p s3v-query euclidean_batch4_rerank_microbench -- --ignored --nocapture`"]
    fn euclidean_batch4_rerank_microbench() {
        use std::hint::black_box;
        use std::time::Instant;

        let n_candidates = 96_usize;
        for dim in [128_usize, 768, 1536, 4096] {
            let query: Vec<f32> = (0..dim)
                .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.125 + 0.05)
                .collect();
            let candidates: Vec<Vec<f32>> = (0..n_candidates)
                .map(|r| {
                    (0..dim)
                        .map(|i| (((i * (r + 3) + r * 11) % 23) as f32 - 11.0) * 0.1 + 0.2)
                        .collect()
                })
                .collect();

            let iters = match dim {
                128 => 50_000,
                768 => 10_000,
                1536 => 5_000,
                _ => 2_000,
            };

            // Warmup
            for _ in 0..200 {
                let mut acc = 0.0_f64;
                for c in &candidates {
                    acc += euclidean_squared_unrolled(&query, c);
                }
                black_box(acc);
                let mut acc4 = 0.0_f64;
                for chunk in candidates.chunks_exact(4) {
                    let d = euclidean_squared_4_unrolled(
                        &query, &chunk[0], &chunk[1], &chunk[2], &chunk[3],
                    );
                    acc4 += d[0] + d[1] + d[2] + d[3];
                }
                black_box(acc4);
            }

            let t1 = Instant::now();
            let mut sum1 = 0.0_f64;
            for _ in 0..iters {
                let q = black_box(query.as_slice());
                let cs = black_box(candidates.as_slice());
                for c in cs {
                    sum1 += euclidean_squared_unrolled(q, c);
                }
            }
            let d1 = t1.elapsed();
            black_box(sum1);

            let t4 = Instant::now();
            let mut sum4 = 0.0_f64;
            for _ in 0..iters {
                let q = black_box(query.as_slice());
                let cs = black_box(candidates.as_slice());
                for chunk in cs.chunks_exact(4) {
                    let d =
                        euclidean_squared_4_unrolled(q, &chunk[0], &chunk[1], &chunk[2], &chunk[3]);
                    sum4 += d[0] + d[1] + d[2] + d[3];
                }
            }
            let d4 = t4.elapsed();
            black_box(sum4);

            let total_vecs = (iters * n_candidates) as f64;
            let ns_1 = d1.as_nanos() as f64 / total_vecs;
            let ns_4 = d4.as_nanos() as f64 / total_vecs;
            let batch_us_1 = d1.as_secs_f64() * 1e6 / iters as f64;
            let batch_us_4 = d4.as_secs_f64() * 1e6 / iters as f64;
            let speedup = ns_1 / ns_4;
            println!(
                "euclidean_batch4_rerank_microbench | {dim:>4}d | 96-cand batch | 1-row={ns_1:>6.2} ns/vec ({batch_us_1:>6.2} us/batch) | 4-row={ns_4:>6.2} ns/vec ({batch_us_4:>6.2} us/batch) | speedup={speedup:.2}x"
            );
        }
    }
}
