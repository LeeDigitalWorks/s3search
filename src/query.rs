//! Bounded domain validation, committed-WAL replay and exact vector retrieval.
pub(crate) use s3v_query::CentroidQuery;
pub(crate) mod metrics;
pub mod snapshot;
use crate::model::*;
use crate::{Error, Result};
use serde_json::Value;
use std::collections::BTreeMap;

pub use s3v_filter::{
    Filter, MAX_FILTER_DEPTH, MAX_FILTER_NODES, MAX_ID_BYTES, MAX_METADATA_BYTES,
};
pub use s3v_format::layout::MAX_RESOURCE_ID_BYTES;
pub use s3v_format::{MAX_DIMENSION, MAX_METADATA_FIELDS, MAX_TEXT_BYTES};
pub use s3v_query::{MAX_TOP_K, SearchHit};

pub(crate) use s3v_query::VectorQuery;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}

/// Resource, request and document IDs are ASCII path-safe opaque names.
pub fn validate_key(key: &str) -> Result<()> {
    s3v_filter::validate_key(key).map_err(|error| invalid(error.as_str()))
}
pub fn validate_id(id: &IndexId) -> Result<()> {
    s3v_format::layout::validate_index_id(id).map_err(Error::from)
}
pub fn validate_request_id(id: &str) -> Result<()> {
    s3v_format::layout::validate_resource_id(id).map_err(Error::from)
}
pub fn validate_schema(schema: &IndexSchema) -> Result<()> {
    s3v_format::validate_schema(schema).map_err(Error::from)
}
pub fn validate_vector(schema: &IndexSchema, vector: &[f32]) -> Result<()> {
    s3v_format::validate_vector(schema, vector).map_err(Error::from)
}
pub fn validate_document(schema: &IndexSchema, document: &Document) -> Result<()> {
    s3v_format::validate_document(schema, document).map_err(Error::from)
}
pub fn validate_mutations(schema: &IndexSchema, mutations: &[Mutation]) -> Result<()> {
    s3v_ingest::validate_mutations(schema, mutations).map_err(Error::from)
}

pub fn validated_mutation_bytes(schema: &IndexSchema, mutations: &[Mutation]) -> Result<usize> {
    s3v_ingest::validated_mutation_bytes(schema, mutations).map_err(Error::from)
}

pub fn validate_filter(filter: &Filter) -> Result<()> {
    s3v_filter::validate_filter(filter).map_err(|error| invalid(error.as_str()))
}
pub fn matches(filter: &Filter, metadata: &BTreeMap<String, Value>) -> bool {
    s3v_filter::matches(filter, metadata)
}

pub fn validate_snapshot_membership(snapshot: &Snapshot) -> Result<()> {
    s3v_query::validate_snapshot_membership(snapshot).map_err(Error::from)
}

/// Decode original plaintext bytes against their committed plaintext digest.
/// ObjectRef.sha256 remains the ENCODED-object digest and is checked by storage.
pub fn decode_original_wal_payload(
    id: &IndexId,
    reference: &WalRef,
    payload: &[u8],
) -> Result<WalBatch> {
    s3v_query::decode_original_wal_payload(id, reference, payload).map_err(Error::from)
}
/// Reconstruct only the exact ordered membership acquired with the cursor.
/// The engine verifies object integrity and expected index identity before this call.
pub fn replay(
    snapshot: &Snapshot,
    batches: &[WalBatch],
) -> Result<BTreeMap<String, VersionedDocument>> {
    s3v_query::replay(snapshot, batches).map_err(Error::from)
}

/// Replay a contiguous committed tail over verified checkpoint records.
pub fn replay_from(
    snapshot: &Snapshot,
    batches: &[WalBatch],
    indexed_through: u64,
    records: BTreeMap<String, VersionedDocument>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    s3v_query::replay_from(snapshot, batches, indexed_through, records).map_err(Error::from)
}

pub fn exact_search(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
) -> Result<Vec<SearchHit>> {
    s3v_query::exact_search(schema, records, vector, top_k, filter).map_err(Error::from)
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
    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(64))]
        #[test]
        fn original_plaintext_parser_is_bounded_no_panic(payload in proptest::collection::vec(proptest::prelude::any::<u8>(),0..4096)) {
            let(id,_,mut reference,_)=fixture();reference.digest=crate::storage::checksum(&payload);
            let result=decode_original_wal_payload(&id,&reference,&payload);
            if let Err(error)=result {proptest::prop_assert!(matches!(error,Error::Corrupt(_)));}
        }
    }
}
