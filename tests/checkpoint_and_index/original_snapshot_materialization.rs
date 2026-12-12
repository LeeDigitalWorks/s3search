//! Shared materialization contract: original checkpoint, WAL tail, zero-I/O validation.
use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    Error, Result, checkpoint,
    metrics::Metrics,
    model::*,
    query::snapshot::{
        DEFAULT_WAL_BATCH_BUDGET_BYTES, SharedWalBatchBudget, decoded_wal_batch_budget,
        materialize_original_snapshot,
    },
    storage::{BlobStore, ObjectStoreBlob, checksum},
    text::TextIndex,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use tokio::sync::Semaphore;
struct Counted {
    inner: ObjectStoreBlob,
    gets: AtomicUsize,
}
#[async_trait]
impl BlobStore for Counted {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get(r).await
    }
}
fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "source".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn document() -> Document {
    Document {
        key: "document".into(),
        vector: vec![1.0, 0.0],
        metadata: BTreeMap::new(),
        text: Some("synthetic document".into()),
    }
}
fn store() -> Counted {
    Counted {
        inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
        gets: AtomicUsize::new(0),
    }
}
fn wal_budget() -> SharedWalBatchBudget {
    wal_budget_with_capacity(
        DEFAULT_WAL_BATCH_BUDGET_BYTES as u64,
        Arc::new(Metrics::default()),
    )
}

fn wal_budget_with_capacity(bytes: u64, metrics: Arc<Metrics>) -> SharedWalBatchBudget {
    decoded_wal_batch_budget(bytes, metrics).unwrap()
}

struct NoopObserver;
impl s3v_query::snapshot::SnapshotObserver for NoopObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}
}

fn shared_wal_budget(bytes: usize) -> SharedWalBatchBudget {
    let owner = Arc::new(
        s3search::query::snapshot::SharedDecodedValueBudget::with_capacity(bytes).unwrap(),
    );
    SharedWalBatchBudget::with_shared_budget(owner, Arc::new(NoopObserver))
}

#[tokio::test]
async fn original_checkpoint_and_tail_preserve_records_and_archive_selection() {
    let store = store();
    let records = BTreeMap::from([(
        "document".into(),
        VersionedDocument {
            sequence: 1,
            document: document(),
        },
    )]);
    let archive = TextIndex::build(&schema(), &records)
        .unwrap()
        .archive()
        .unwrap();
    let object = checkpoint::save_checkpoint(&store, &id(), &schema(), 1, &records, &archive)
        .await
        .unwrap();
    let snap = Snapshot {
        wal_floor: 1,
        schema: schema(),
        cursor: 1,
        wal: vec![],
        manifest: Some(ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 1,
            object,
        }),
        slot_cut: None,
    };
    let (result, text) = materialize_original_snapshot(
        &store,
        &id(),
        snap.clone(),
        Arc::new(Semaphore::new(1)),
        &wal_budget(),
    )
    .await
    .unwrap();
    assert_eq!(result.records, records);
    assert_eq!(result.cursor, 1);
    assert!(text.is_some());
    let batch = WalBatch {
        format_version: 1,
        index: id(),
        schema_version: 1,
        request_id: "tail".into(),
        mutations: vec![Mutation::Delete {
            key: "document".into(),
        }],
    };
    let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
    let digest = checksum(&payload);
    let reference = store
        .put("v1/tenants/synthetic/indexes/source/wal/tail", payload)
        .await
        .unwrap();
    let mut tail = snap;
    tail.cursor = 2;
    tail.wal.push(WalRef {
        object: reference,
        token: CommitToken {
            first_sequence: 2,
            last_sequence: 2,
        },
        request_id: "tail".into(),
        digest,
        slot: None,
    });
    let (result, text) = materialize_original_snapshot(
        &store,
        &id(),
        tail,
        Arc::new(Semaphore::new(1)),
        &wal_budget(),
    )
    .await
    .unwrap();
    assert_eq!(result.cursor, 2);
    assert!(result.records.is_empty());
    assert!(text.is_none());
}
#[tokio::test]
async fn malformed_membership_fails_before_any_object_read() {
    let cases = [
        (
            "missing compacted checkpoint",
            Snapshot {
                wal_floor: 1,
                schema: schema(),
                cursor: 1,
                wal: vec![],
                manifest: None,
                slot_cut: None,
            },
        ),
        (
            "manifest above cursor",
            Snapshot {
                wal_floor: 0,
                schema: schema(),
                cursor: 0,
                wal: vec![],
                manifest: Some(ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 1,
                    object: ObjectRef {
                        key: "v1/tenants/synthetic/indexes/source/checkpoints/unread/manifest"
                            .into(),
                        bytes: 16,
                        sha256: "0".repeat(64),
                    },
                }),
                slot_cut: None,
            },
        ),
    ];
    for (name, snapshot) in cases {
        let store = store();
        let result = materialize_original_snapshot(
            &store,
            &id(),
            snapshot,
            Arc::new(Semaphore::new(1)),
            &wal_budget(),
        )
        .await;
        assert!(matches!(result, Err(Error::Corrupt(_))), "{name}");
        assert_eq!(store.gets.load(Ordering::SeqCst), 0, "{name}");
    }
}
#[tokio::test]
async fn empty_original_snapshot_returns_exact_empty_result() {
    let store = store();
    let (result, text) = materialize_original_snapshot(
        &store,
        &id(),
        Snapshot {
            wal_floor: 0,
            schema: schema(),
            cursor: 0,
            wal: vec![],
            manifest: None,
            slot_cut: None,
        },
        Arc::new(Semaphore::new(1)),
        &wal_budget(),
    )
    .await
    .unwrap();
    assert_eq!(result.cursor, 0);
    assert!(result.records.is_empty());
    assert!(text.is_none());
    assert_eq!(store.gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn decoded_batch_pressure_returns_capacity_and_recovers() {
    let metrics = Arc::new(Metrics::default());
    let store = store();
    let batch = WalBatch {
        format_version: 1,
        index: id(),
        schema_version: 1,
        request_id: "pressure-tail".into(),
        mutations: vec![Mutation::Upsert {
            document: document(),
        }],
    };
    let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
    let digest = checksum(&payload);
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/source/wal/pressure-tail",
            payload,
        )
        .await
        .unwrap();
    let bytes = reference.bytes;
    let snapshot = Snapshot {
        wal_floor: 0,
        schema: schema(),
        cursor: 1,
        wal: vec![WalRef {
            object: reference,
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
            request_id: "pressure-tail".into(),
            digest,
            slot: None,
        }],
        manifest: None,
        slot_cut: None,
    };

    let pressured = decoded_wal_batch_budget(1, metrics.clone()).unwrap();
    let error = materialize_original_snapshot(
        &store,
        &id(),
        snapshot.clone(),
        Arc::new(Semaphore::new(1)),
        &pressured,
    )
    .await;
    let error = match error {
        Err(error) => error,
        Ok(_) => panic!("capacity pressure must reject the decoded batch"),
    };
    assert!(matches!(error, Error::Capacity(message) if message == "decoded WAL batch bytes"));
    // A rejected live-batch reservation follows the real read and decode.
    assert_eq!(store.gets.load(Ordering::SeqCst), 1);

    let budget = wal_budget_with_capacity(bytes, metrics.clone());
    let (result, text) = materialize_original_snapshot(
        &store,
        &id(),
        snapshot,
        Arc::new(Semaphore::new(1)),
        &budget,
    )
    .await
    .unwrap();
    assert_eq!(result.cursor, 1);
    assert_eq!(result.records["document"].document, document());
    assert!(text.is_none());
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test]
async fn original_wal_validation_precedes_batch_pressure() {
    let store = store();
    let metrics = Arc::new(Metrics::default());
    let batch = WalBatch {
        format_version: 1,
        index: id(),
        schema_version: 2,
        request_id: "schema-mismatch".into(),
        mutations: vec![Mutation::Upsert {
            document: document(),
        }],
    };
    let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
    let digest = checksum(&payload);
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/source/wal/schema-mismatch",
            payload,
        )
        .await
        .unwrap();
    let snapshot = Snapshot {
        wal_floor: 0,
        schema: schema(),
        cursor: 1,
        wal: vec![WalRef {
            object: reference,
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
            request_id: "schema-mismatch".into(),
            digest,
            slot: None,
        }],
        manifest: None,
        slot_cut: None,
    };
    let budget = decoded_wal_batch_budget(1, metrics).unwrap();
    let result = materialize_original_snapshot(
        &store,
        &id(),
        snapshot,
        Arc::new(Semaphore::new(1)),
        &budget,
    )
    .await;
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("unsupported schema must remain a corruption error"),
    };
    assert!(
        matches!(error, Error::Corrupt(message) if message == "unsupported WAL format or schema")
    );
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(store.gets.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn shared_decoded_batch_admission_preserves_error_order_and_recovery() {
    let store = store();
    let batch = WalBatch {
        format_version: 1,
        index: id(),
        schema_version: 1,
        request_id: "shared-tail".into(),
        mutations: vec![Mutation::Upsert {
            document: document(),
        }],
    };
    let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
    let digest = checksum(&payload);
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/source/wal/shared-tail",
            payload,
        )
        .await
        .unwrap();
    let snapshot = Snapshot {
        wal_floor: 0,
        schema: schema(),
        cursor: 1,
        wal: vec![WalRef {
            object: reference.clone(),
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
            request_id: batch.request_id.clone(),
            digest: digest.clone(),
            slot: None,
        }],
        manifest: None,
        slot_cut: None,
    };

    let pressured = shared_wal_budget(1);
    let error = materialize_original_snapshot(
        &store,
        &id(),
        snapshot.clone(),
        Arc::new(Semaphore::new(1)),
        &pressured,
    )
    .await
    .err()
    .expect("shared pressure must reject after the real read/decode");
    assert!(matches!(error, Error::Capacity(message) if message == "decoded WAL batch bytes"));
    assert_eq!(pressured.reserved_bytes(), 0);
    assert_eq!(store.gets.load(Ordering::SeqCst), 1);

    let budget = shared_wal_budget(reference.bytes as usize);
    let (records, archive) = materialize_original_snapshot(
        &store,
        &id(),
        snapshot.clone(),
        Arc::new(Semaphore::new(1)),
        &budget,
    )
    .await
    .unwrap();
    assert_eq!(records.records["document"].document, document());
    assert!(archive.is_none());
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(store.gets.load(Ordering::SeqCst), 2);

    let mut mismatched = batch;
    mismatched.schema_version = 2;
    mismatched.request_id = "shared-schema".into();
    let payload = Bytes::from(serde_json::to_vec(&mismatched).unwrap());
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/source/wal/shared-schema",
            payload,
        )
        .await
        .unwrap();
    let mut corrupt = snapshot;
    corrupt.wal[0].object = reference;
    corrupt.wal[0].request_id = mismatched.request_id.clone();
    corrupt.wal[0].digest = checksum(&Bytes::from(serde_json::to_vec(&mismatched).unwrap()));
    let pressured = shared_wal_budget(1);
    let error = materialize_original_snapshot(
        &store,
        &id(),
        corrupt,
        Arc::new(Semaphore::new(1)),
        &pressured,
    )
    .await
    .err()
    .expect("schema validation must precede shared admission");
    assert!(
        matches!(error, Error::Corrupt(message) if message == "unsupported WAL format or schema")
    );
    assert_eq!(pressured.reserved_bytes(), 0);
    assert_eq!(store.gets.load(Ordering::SeqCst), 3);
}
