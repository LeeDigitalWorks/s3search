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
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),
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

fn replay_batches<'a>(
    snapshot: &Snapshot,
    batches: impl ExactSizeIterator<Item = &'a WalBatch>,
    indexed_through: u64,
    records: BTreeMap<String, VersionedDocument>,
    check_pair: impl Fn(&IndexSchema, &WalRef, &WalBatch) -> Result<()>,
) -> Result<BTreeMap<String, VersionedDocument>> {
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
        }
    }
    if sequence != cursor {
        return Err(corrupt("WAL does not reach snapshot cursor"));
    }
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
    Ok(rank_records(schema, records, vector, top_k, filter)?
        .1
        .into_iter()
        .map(|(record, distance)| SearchHit {
            key: record.document.key.clone(),
            distance,
            sequence: record.sequence,
        })
        .collect())
}

fn euclidean_squared_unrolled(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut ca = a[..n].chunks_exact(8);
    let mut cb = b[..n].chunks_exact(8);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        let &[a0, a1, a2, a3, a4, a5, a6, a7] = xa else {
            unreachable!();
        };
        let &[b0, b1, b2, b3, b4, b5, b6, b7] = xb else {
            unreachable!();
        };
        let d0 = a0 - b0;
        let d1 = a1 - b1;
        let d2 = a2 - b2;
        let d3 = a3 - b3;
        let d4 = a4 - b4;
        let d5 = a5 - b5;
        let d6 = a6 - b6;
        let d7 = a7 - b7;
        s0 = d0.mul_add(d0, s0);
        s1 = d1.mul_add(d1, s1);
        s2 = d2.mul_add(d2, s2);
        s3 = d3.mul_add(d3, s3);
        s4 = d4.mul_add(d4, s4);
        s5 = d5.mul_add(d5, s5);
        s6 = d6.mul_add(d6, s6);
        s7 = d7.mul_add(d7, s7);
    }
    let mut rem = 0.0_f32;
    for (&va, &vb) in ca.remainder().iter().zip(cb.remainder()) {
        let d = va - vb;
        rem = d.mul_add(d, rem);
    }
    let sum_f32 = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem;
    if sum_f32.is_finite() && (sum_f32 == 0.0 || (1e-5..=1e30).contains(&sum_f32)) {
        return f64::from(sum_f32);
    }
    euclidean_squared_f64(&a[..n], &b[..n])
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
    let mut cq = query[..n].chunks_exact(8);
    let mut cc = candidate[..n].chunks_exact(8);
    let (mut d0, mut d1, mut d2, mut d3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut d4, mut d5, mut d6, mut d7) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut n0, mut n1, mut n2, mut n3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut n4, mut n5, mut n6, mut n7) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (xq, xc) in (&mut cq).zip(&mut cc) {
        let &[q0, q1, q2, q3, q4, q5, q6, q7] = xq else {
            unreachable!();
        };
        let &[c0, c1, c2, c3, c4, c5, c6, c7] = xc else {
            unreachable!();
        };
        d0 = q0.mul_add(c0, d0);
        d1 = q1.mul_add(c1, d1);
        d2 = q2.mul_add(c2, d2);
        d3 = q3.mul_add(c3, d3);
        d4 = q4.mul_add(c4, d4);
        d5 = q5.mul_add(c5, d5);
        d6 = q6.mul_add(c6, d6);
        d7 = q7.mul_add(c7, d7);
        n0 = c0.mul_add(c0, n0);
        n1 = c1.mul_add(c1, n1);
        n2 = c2.mul_add(c2, n2);
        n3 = c3.mul_add(c3, n3);
        n4 = c4.mul_add(c4, n4);
        n5 = c5.mul_add(c5, n5);
        n6 = c6.mul_add(c6, n6);
        n7 = c7.mul_add(c7, n7);
    }
    let (mut d_rem, mut n_rem) = (0.0_f32, 0.0_f32);
    for (&vq, &vc) in cq.remainder().iter().zip(cc.remainder()) {
        d_rem = vq.mul_add(vc, d_rem);
        n_rem = vc.mul_add(vc, n_rem);
    }
    let dot_f32 = ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7)) + d_rem;
    let norm_sq_f32 = ((n0 + n1) + (n2 + n3)) + ((n4 + n5) + (n6 + n7)) + n_rem;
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

fn push_top_k_hit<'a>(
    hits: &mut Vec<(&'a VersionedDocument, f64)>,
    top_k: usize,
    key: &str,
    record: &'a VersionedDocument,
    score: f64,
) {
    if hits.len() == top_k
        && let Some(&(worst, worst_score)) = hits.last()
    {
        let beats_worst = worst_score
            .total_cmp(&score)
            .then_with(|| worst.document.key.as_str().cmp(key));
        if beats_worst != std::cmp::Ordering::Greater {
            return;
        }
    }
    let position = hits.partition_point(|&(hit, hit_score)| {
        hit_score
            .total_cmp(&score)
            .then_with(|| hit.document.key.as_str().cmp(key))
            .is_lt()
    });
    if position == top_k {
        return;
    }
    if hits.len() == top_k {
        hits.pop();
    }
    hits.insert(position, (record, score));
}

fn rank_records<'a>(
    schema: &IndexSchema,
    records: impl IntoIterator<Item = (&'a String, &'a VersionedDocument)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&s3v_filter::Filter>,
) -> Result<(usize, Vec<(&'a VersionedDocument, f64)>)> {
    validate_vector(schema, vector)?;
    if !(1..=MAX_TOP_K).contains(&top_k) {
        return Err(invalid("top_k must be 1..=100"));
    }
    if let Some(filter) = filter {
        validate_filter(filter)?;
    }
    let inv_query_norm = if schema.metric == Metric::Cosine {
        1.0 / vector_l2_norm(vector)
    } else {
        1.0
    };
    let mut hits: Vec<(&VersionedDocument, f64)> = Vec::with_capacity(top_k);
    let mut eligible = 0;
    for (key, record) in records {
        // Fail closed even when a corrupt record would be excluded by the filter.
        validate_document(schema, &record.document).map_err(|_| corrupt("invalid query record"))?;
        if key != &record.document.key {
            return Err(corrupt("record key mismatch"));
        }
        if filter.is_some_and(|f| !matches(f, &record.document.metadata)) {
            continue;
        }
        eligible += 1;
        let candidate = &record.document.vector;
        let score = match schema.metric {
            Metric::Euclidean => euclidean_squared_unrolled(vector, candidate),
            Metric::Cosine => {
                let (dot, norm_sq) = cosine_dot_and_norm_unrolled(vector, candidate);
                1.0 - (dot * inv_query_norm / norm_sq.sqrt()).clamp(-1.0, 1.0)
            }
        };
        push_top_k_hit(&mut hits, top_k, key, record, score);
    }
    if schema.metric == Metric::Euclidean {
        for (_, score) in &mut hits {
            *score = score.sqrt();
        }
    }
    Ok((eligible, hits))
}

pub(crate) fn vector_l2_norm(vector: &[f32]) -> f64 {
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

fn cosine_dot_unrolled(a: &[f32], b: &[f32]) -> f64 {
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
    validate_vector(schema, vector)?;
    if !(1..=MAX_TOP_K).contains(&top_k) {
        return Err(invalid("top_k must be 1..=100"));
    }
    if let Some(filter) = filter {
        validate_filter(filter)?;
    }
    let inv_query_norm = if schema.metric == Metric::Cosine {
        1.0 / vector_l2_norm(vector)
    } else {
        1.0
    };
    let prevalidated =
        precomputed_norms.filter(|norms| norms.is_none_or(|n| n.len() == records.len()));
    let skip_empty = skip_keys.is_empty();
    let mut hits: Vec<(&VersionedDocument, f64)> = Vec::with_capacity(top_k);
    let mut eligible = 0;
    for (idx, record) in records.iter().enumerate() {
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
        let candidate = &record.document.vector;
        let score = match schema.metric {
            Metric::Euclidean => euclidean_squared_unrolled(vector, candidate),
            Metric::Cosine => match prevalidated {
                Some(Some(norms)) => {
                    let dot = cosine_dot_unrolled(vector, candidate);
                    1.0 - (dot * inv_query_norm / norms[idx]).clamp(-1.0, 1.0)
                }
                _ => {
                    let (dot, norm_sq) = cosine_dot_and_norm_unrolled(vector, candidate);
                    1.0 - (dot * inv_query_norm / norm_sq.sqrt()).clamp(-1.0, 1.0)
                }
            },
        };
        push_top_k_hit(&mut hits, top_k, key, record, score);
    }
    if schema.metric == Metric::Euclidean {
        for (_, score) in &mut hits {
            *score = score.sqrt();
        }
    }
    Ok((eligible, hits))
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
}
