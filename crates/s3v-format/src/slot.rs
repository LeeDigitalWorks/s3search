//! Strict slot, fence and request-decision codecs.
//!
//! Decoding and validating a Committed request does not establish sealed
//! publication. The native coordinator must attest that against current
//! conditional control before replaying or committing it.

use crate::{FormatError, layout};
use bytes::Bytes;
use s3v_proto::{
    CommitToken, IndexId, IndexSchema, MAX_BATCH_BYTES, MAX_MUTATIONS, Mutation, ObjectRef,
    REQUEST_RECORD_VERSION, RequestDecision, RequestRecord, SLOT_FORMAT_VERSION, SlotData,
    SlotFrontier, SlotHeader, SlotKind, SlotPlan, SlotRecord,
};
use std::fmt;

pub const MAX_SLOT_PAYLOAD_BYTES: usize = MAX_BATCH_BYTES;

#[derive(Debug)]
pub enum SlotError {
    Codec(FormatError),
    Unauthorized,
}

impl fmt::Display for SlotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(error) => fmt::Display::fmt(error, formatter),
            Self::Unauthorized => formatter.write_str("authorization denied"),
        }
    }
}

impl std::error::Error for SlotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Codec(error) => Some(error),
            Self::Unauthorized => None,
        }
    }
}

impl From<FormatError> for SlotError {
    fn from(error: FormatError) -> Self {
        Self::Codec(error)
    }
}

impl From<serde_json::Error> for SlotError {
    fn from(error: serde_json::Error) -> Self {
        Self::Codec(FormatError::Json(error))
    }
}

impl From<crate::ValidationError> for SlotError {
    fn from(error: crate::ValidationError) -> Self {
        Self::Codec(error.into())
    }
}

impl From<layout::LayoutError> for SlotError {
    fn from(error: layout::LayoutError) -> Self {
        match error {
            layout::LayoutError::Invalid(message) => Self::Codec(FormatError::Invalid(message)),
            layout::LayoutError::Corrupt(message) => Self::Codec(FormatError::Corrupt(message)),
            layout::LayoutError::Capacity(message) => Self::Codec(FormatError::Capacity(message)),
            layout::LayoutError::Unauthorized => Self::Unauthorized,
        }
    }
}

type Result<T> = std::result::Result<T, SlotError>;

fn corrupt(message: &'static str) -> SlotError {
    FormatError::Corrupt(message.into()).into()
}

fn capacity(message: &'static str) -> SlotError {
    FormatError::Capacity(message.into()).into()
}

fn validate_digest(value: &str) -> Result<()> {
    if value.len() != layout::SHA256_HEX_BYTES
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(corrupt("invalid slot digest"));
    }
    Ok(())
}

fn validate_header(header: &SlotHeader, id: &IndexId, kind: SlotKind) -> Result<()> {
    if header.slot_format_version != SLOT_FORMAT_VERSION
        || &header.index != id
        || header.slot == 0
        || header.epoch == 0
        || header.kind != kind
    {
        return Err(corrupt("invalid slot header identity"));
    }
    layout::validate_resource_id(&header.owner)?;
    if !layout::canonical_uuid(&header.attempt_id) {
        return Err(corrupt("invalid slot attempt identity"));
    }
    Ok(())
}

fn token_size(token: &CommitToken) -> Result<u64> {
    if token.first_sequence == 0 || token.last_sequence < token.first_sequence {
        return Err(corrupt("invalid slot token range"));
    }
    token
        .last_sequence
        .checked_sub(token.first_sequence)
        .and_then(|difference| difference.checked_add(1))
        .ok_or_else(|| corrupt("slot token range overflow"))
}

pub(crate) fn validate_plan(plan: &SlotPlan, id: &IndexId, schema: &IndexSchema) -> Result<u64> {
    validate_header(&plan.header, id, SlotKind::Data)?;
    if plan.schema_version != schema.version {
        return Err(corrupt("slot schema version mismatch"));
    }
    layout::validate_write_id(&plan.request_id)?;
    validate_digest(&plan.batch_digest)?;
    let mutations = token_size(&plan.token)?;
    if mutations > MAX_MUTATIONS as u64 {
        return Err(capacity("slot token range exceeds the batch limit"));
    }
    layout::slot_key(id, plan.header.slot)?;
    Ok(mutations)
}

fn validate_data(data: &SlotData, id: &IndexId, schema: &IndexSchema) -> Result<()> {
    crate::validate_schema(schema)?;
    let mutations = validate_plan(&data.plan, id, schema)?;
    let batch = &data.batch;
    if batch.format_version != s3v_proto::FORMAT_VERSION
        || &batch.index != id
        || batch.schema_version != schema.version
        || batch.request_id != data.plan.request_id
        || batch.mutations.len() as u64 != mutations
    {
        return Err(corrupt("slot batch does not match its plan"));
    }
    for mutation in &batch.mutations {
        match mutation {
            Mutation::Upsert { document } => crate::validate_document(schema, document)?,
            Mutation::Delete { key } => {
                s3v_filter::validate_key(key)
                    .map_err(|error| FormatError::Invalid(error.as_str().into()))?;
            }
        }
    }
    let payload = serde_json::to_vec(batch)?;
    if payload.len() > MAX_BATCH_BYTES {
        return Err(capacity("slot batch exceeds 1 MiB"));
    }
    if layout::checksum(&payload) != data.plan.batch_digest {
        return Err(corrupt("slot batch digest mismatch"));
    }
    Ok(())
}

pub(crate) fn validate_frontier(frontier: &SlotFrontier) -> Result<()> {
    if !layout::canonical_uuid(&frontier.cut_id)
        || frontier.next_sequence == 0
        || (frontier.nearest_fence_epoch == 0
            && (frontier.next_sequence != 1
                || frontier.last_sealed_slot != 0
                || frontier.nearest_attempt_id.is_some()))
        || (frontier.nearest_fence_epoch != 0
            && (frontier.last_sealed_slot == 0 || frontier.nearest_attempt_id.is_none()))
        || frontier
            .nearest_attempt_id
            .as_deref()
            .is_some_and(|attempt| !layout::canonical_uuid(attempt))
    {
        return Err(corrupt("invalid slot predecessor frontier"));
    }
    Ok(())
}

pub fn validate_slot(record: &SlotRecord, id: &IndexId, schema: &IndexSchema) -> Result<()> {
    crate::validate_schema(schema)?;
    match record {
        SlotRecord::Data(data) => validate_data(data, id, schema),
        SlotRecord::Fence(fence) => {
            validate_header(&fence.header, id, SlotKind::Fence)?;
            validate_frontier(&fence.predecessor_frontier)?;
            if fence.predecessor_frontier.last_sealed_slot >= fence.header.slot
                || fence.predecessor_frontier.nearest_fence_epoch >= fence.header.epoch
                || fence.predecessor_frontier.nearest_attempt_id.as_deref()
                    == Some(fence.header.attempt_id.as_str())
            {
                return Err(corrupt("fence does not advance its predecessor"));
            }
            layout::slot_key(id, fence.header.slot)?;
            Ok(())
        }
    }
}

/// Encode the new slot frame after full scope, shape and digest validation.
/// This is not used for the existing UUID WAL objects.
pub fn encode_slot(record: &SlotRecord, id: &IndexId, schema: &IndexSchema) -> Result<Bytes> {
    validate_slot(record, id, schema)?;
    let encoded = serde_json::to_vec(record)?;
    if encoded.len() > MAX_SLOT_PAYLOAD_BYTES {
        return Err(capacity("slot payload exceeds 1 MiB"));
    }
    Ok(encoded.into())
}

/// Decode a slot only together with its exact canonical key and expected schema.
/// The caller still authenticates the outer immutable object ciphertext/digest.
pub fn decode_slot(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    object_key: &str,
) -> Result<SlotRecord> {
    if payload.is_empty() {
        return Err(corrupt("empty slot payload"));
    }
    if payload.len() > MAX_SLOT_PAYLOAD_BYTES {
        return Err(capacity("slot payload exceeds 1 MiB"));
    }
    let slot = layout::slot_ordinal(id, object_key)?;
    let record: SlotRecord =
        serde_json::from_slice(payload).map_err(|_| corrupt("invalid slot payload encoding"))?;
    if record_header(&record).slot != slot {
        return Err(corrupt("slot header does not match its object key"));
    }
    validate_slot(&record, id, schema).map_err(|error| match error {
        SlotError::Codec(FormatError::Invalid(message)) => {
            SlotError::Codec(FormatError::Corrupt(message))
        }
        other => other,
    })?;
    Ok(record)
}

fn record_header(record: &SlotRecord) -> &SlotHeader {
    match record {
        SlotRecord::Data(data) => &data.plan.header,
        SlotRecord::Fence(fence) => &fence.header,
    }
}

/// Validate immutable descriptor bounds and its exact scoped object path.
/// Payload authentication is a separate object-store read; this is not deletion
/// or retirement authority.
pub fn validate_immutable_reference(
    id: &IndexId,
    reference: &ObjectRef,
    object_key: &str,
) -> Result<()> {
    if reference.key != object_key
        || reference.bytes < layout::ENVELOPE_HEADER_BYTES as u64
        || reference.bytes > layout::MAX_OBJECT_BYTES as u64
        || reference.sha256.len() != layout::SHA256_HEX_BYTES
        || !reference
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(corrupt("invalid immutable slot reference"));
    }
    layout::scoped_retirement_path(id, reference)?;
    Ok(())
}

pub fn validate_request(record: &RequestRecord, id: &IndexId, schema: &IndexSchema) -> Result<()> {
    crate::validate_schema(schema)?;
    if record.request_record_version != REQUEST_RECORD_VERSION
        || &record.index != id
        || record.request_id != record.plan().request_id
        || record.batch_digest != record.plan().batch_digest
    {
        return Err(corrupt("invalid request-record identity"));
    }
    let plan = record.plan();
    validate_plan(plan, id, schema)?;
    let (_, slot, cut) = match &record.decision {
        RequestDecision::Planned { .. } => return Ok(()),
        RequestDecision::Committing {
            plan,
            slot,
            sealed_cut,
        }
        | RequestDecision::Committed {
            plan,
            slot,
            sealed_cut,
        } => (plan, slot, sealed_cut),
    };
    if cut.terminal_slot < plan.header.slot {
        return Err(corrupt("sealed cut precedes the planned slot"));
    }
    let expected_slot = layout::slot_key(id, plan.header.slot)?;
    validate_immutable_reference(id, slot, &expected_slot)?;
    let expected_cut = layout::slot_cut_key(id, cut)?;
    validate_immutable_reference(id, &cut.object, &expected_cut)?;
    Ok(())
}

pub fn encode_request(record: &RequestRecord, id: &IndexId, schema: &IndexSchema) -> Result<Bytes> {
    validate_request(record, id, schema)?;
    let encoded = serde_json::to_vec(record)?;
    if encoded.len() > s3v_proto::MAX_REQUEST_RECORD_BYTES {
        return Err(capacity("request record exceeds its size limit"));
    }
    Ok(encoded.into())
}

pub fn decode_request(
    payload: &[u8],
    namespace: &str,
    id: &IndexId,
    schema: &IndexSchema,
    object_key: &str,
) -> Result<RequestRecord> {
    if payload.is_empty() {
        return Err(corrupt("empty request record"));
    }
    if payload.len() > s3v_proto::MAX_REQUEST_RECORD_BYTES {
        return Err(capacity("request record exceeds its size limit"));
    }
    layout::validate_coordination_namespace(namespace)?;
    if !layout::valid_coordination_context(id, object_key) {
        return Err(SlotError::Unauthorized);
    }
    let record: RequestRecord =
        serde_json::from_slice(payload).map_err(|_| corrupt("invalid request-record encoding"))?;
    if &record.index != id {
        return Err(SlotError::Unauthorized);
    }
    let expected = layout::request_coordination_context(namespace, id, &record.request_id)?;
    if object_key != expected.object_key {
        return Err(SlotError::Unauthorized);
    }
    validate_request(&record, id, schema).map_err(|error| match error {
        SlotError::Codec(FormatError::Invalid(message)) => {
            SlotError::Codec(FormatError::Corrupt(message))
        }
        other => other,
    })?;
    Ok(record)
}
