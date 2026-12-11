use std::{
    collections::BTreeMap,
    error::Error,
    sync::{Arc, Mutex},
};

use bytes::Bytes;
use s3v_commit::{AccountedCommitProof, CommitError, CommitRequest, RecordChange};
use s3v_ingest::{
    BackendResult, DurableBackend, IngestError, ReservedUpload, UploadClass, apply, document_bytes,
};
use s3v_proto::{
    CommitToken, Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation, ObjectRef,
    WriterToken,
};

fn id() -> IndexId {
    IndexId {
        tenant: "tenant-a".into(),
        index: "index-a".into(),
    }
}

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

fn writer() -> WriterToken {
    WriterToken {
        owner: "writer-a".into(),
        epoch: 1,
    }
}

fn put(key: &str, value: f32) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector: vec![value, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }
}

fn delete(key: &str) -> Mutation {
    Mutation::Delete { key: key.into() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    PreflightFenced,
    PrepareProvider,
    PutUnknownOutcome,
}

#[derive(Clone, Debug)]
struct Receipt {
    digest: String,
    token: CommitToken,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CommitRecord {
    request_id: String,
    digest: String,
    object: ObjectRef,
    changes: Vec<RecordChange>,
}

#[derive(Default)]
struct State {
    cursor: u64,
    receipts: BTreeMap<String, Receipt>,
    preflight: Vec<RecordChange>,
    reserved: Vec<ObjectRef>,
    committed: Option<CommitRecord>,
    prepares: usize,
    commits: usize,
}

struct Shared {
    events: Mutex<Vec<String>>,
    state: Mutex<State>,
}

impl Shared {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
            state: Mutex::new(State::default()),
        }
    }

    fn event(&self, event: impl Into<String>) {
        self.events.lock().unwrap().push(event.into());
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }
}

#[derive(Clone)]
struct TestBackend {
    shared: Arc<Shared>,
    failure: Option<Failure>,
    mismatch: bool,
    lost_commit_ack: bool,
}

impl TestBackend {
    fn new() -> Self {
        Self {
            shared: Arc::new(Shared::new()),
            failure: None,
            mismatch: false,
            lost_commit_ack: false,
        }
    }

    fn cold_replica(&self) -> Self {
        Self {
            shared: self.shared.clone(),
            failure: None,
            mismatch: false,
            lost_commit_ack: false,
        }
    }

    fn with_failure(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    fn emitting_mismatch(mut self) -> Self {
        self.mismatch = true;
        self
    }

    fn losing_commit_ack(mut self) -> Self {
        self.lost_commit_ack = true;
        self
    }
}

#[async_trait::async_trait]
impl DurableBackend for TestBackend {
    type Upload = TestUpload;

    async fn schema(&self, requested: &IndexId) -> BackendResult<IndexSchema> {
        assert_eq!(requested, &id());
        self.shared.event("schema");
        Ok(schema())
    }

    async fn lookup_request(
        &self,
        requested: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> BackendResult<Option<CommitToken>> {
        assert_eq!(requested, &id());
        self.shared.event(format!("lookup:{request_id}"));
        let state = self.shared.state.lock().unwrap();
        match state.receipts.get(request_id) {
            Some(receipt) if receipt.digest == digest => Ok(Some(receipt.token.clone())),
            Some(_) => Err(Box::new(CommitError::IdempotencyConflict)),
            None => Ok(None),
        }
    }

    async fn preflight_write_quota(
        &self,
        requested: &IndexId,
        changes: &[RecordChange],
    ) -> BackendResult<()> {
        assert_eq!(requested, &id());
        self.shared.event(format!("preflight:{}", changes.len()));
        if self.failure == Some(Failure::PreflightFenced) {
            return Err(Box::new(CommitError::Fenced));
        }
        self.shared.state.lock().unwrap().preflight = changes.to_vec();
        Ok(())
    }

    fn reserved_upload(&self, requested: &IndexId, class: UploadClass) -> Self::Upload {
        self.shared.event(format!("class:{class:?}"));
        TestUpload {
            shared: self.shared.clone(),
            id: requested.clone(),
            class,
            failure: self.failure,
            mismatch: self.mismatch,
        }
    }

    async fn commit_accounted(
        &self,
        request: CommitRequest<'_>,
        proof: &AccountedCommitProof<'_>,
    ) -> BackendResult<CommitToken> {
        self.shared.event("commit");
        proof.validate(&request)?;
        let mut state = self.shared.state.lock().unwrap();
        state.commits += 1;
        let token = CommitToken {
            first_sequence: state.cursor + 1,
            last_sequence: state.cursor + request.mutation_count as u64,
        };
        state.cursor = token.last_sequence;
        state.receipts.insert(
            request.request_id.into(),
            Receipt {
                digest: request.digest.into(),
                token: token.clone(),
            },
        );
        state.committed = Some(CommitRecord {
            request_id: request.request_id.into(),
            digest: request.digest.into(),
            object: request.object.clone(),
            changes: proof.changes.to_vec(),
        });
        drop(state);
        if self.lost_commit_ack {
            Err(Box::new(CommitError::UnknownOutcome))
        } else {
            Ok(token)
        }
    }
}

struct TestPrepared {
    reference: ObjectRef,
}

struct TestUpload {
    shared: Arc<Shared>,
    id: IndexId,
    class: UploadClass,
    failure: Option<Failure>,
    mismatch: bool,
}

#[async_trait::async_trait]
impl ReservedUpload for TestUpload {
    type Prepared = TestPrepared;

    async fn prepare_put(&self, key: &str, payload: Bytes) -> BackendResult<Self::Prepared> {
        self.shared.event("prepare");
        self.shared.state.lock().unwrap().prepares += 1;
        if self.failure == Some(Failure::PrepareProvider) {
            return Err(Box::new(s3v_objstore::Error::ObjectStorage {
                category: "test-provider",
                source: object_store::Error::Generic {
                    store: "ingest-test",
                    source: Box::new(std::io::Error::other("provider unavailable")),
                },
            }));
        }
        s3v_format::layout::checked_path(key)?;
        Ok(TestPrepared {
            reference: ObjectRef {
                key: key.into(),
                sha256: "f".repeat(64),
                bytes: s3v_format::layout::ENVELOPE_HEADER_BYTES as u64 + payload.len() as u64,
            },
        })
    }

    fn prepared_reference(prepared: &Self::Prepared) -> &ObjectRef {
        &prepared.reference
    }

    async fn reserve_upload(&self, object: &ObjectRef) -> BackendResult<()> {
        self.shared.event(format!("reserve:{:?}", self.class));
        s3v_format::layout::scoped_retirement_path(&self.id, object)?;
        self.shared
            .state
            .lock()
            .unwrap()
            .reserved
            .push(object.clone());
        Ok(())
    }

    async fn put_prepared(
        &self,
        prepared: Self::Prepared,
        expected: &ObjectRef,
    ) -> BackendResult<ObjectRef> {
        self.shared.event("put");
        assert_eq!(&prepared.reference, expected);
        if self.failure == Some(Failure::PutUnknownOutcome) {
            return Err(Box::new(s3v_objstore::Error::UnknownOutcome));
        }
        if self.mismatch {
            return Ok(ObjectRef {
                key: format!("{}/different", expected.key),
                ..expected.clone()
            });
        }
        Ok(prepared.reference)
    }
}

fn labels(events: &[String]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event.split(':').next().unwrap())
        .collect()
}

fn backend_error(error: IngestError) -> Box<dyn Error + Send + Sync> {
    match error {
        IngestError::Backend(source) => source,
        other => panic!("expected typed backend error, got {other:?}"),
    }
}

#[tokio::test]
async fn apply_preserves_port_order_and_exact_accounted_identity() {
    let backend = TestBackend::new();
    let mutations = vec![put("a", 1.0), delete("b"), put("a", 2.0)];
    let expected_changes = vec![
        RecordChange {
            key: "a".into(),
            bytes: Some(
                document_bytes(match &mutations[0] {
                    Mutation::Upsert { document } => document,
                    _ => unreachable!(),
                })
                .unwrap(),
            ),
        },
        RecordChange {
            key: "b".into(),
            bytes: None,
        },
        RecordChange {
            key: "a".into(),
            bytes: Some(
                document_bytes(match &mutations[2] {
                    Mutation::Upsert { document } => document,
                    _ => unreachable!(),
                })
                .unwrap(),
            ),
        },
    ];

    let token = apply(&backend, &id(), &writer(), "ordered", mutations)
        .await
        .unwrap();
    assert_eq!(token.last_sequence, 3);
    assert_eq!(
        labels(&backend.shared.events()),
        vec![
            "schema",
            "lookup",
            "preflight",
            "class",
            "prepare",
            "reserve",
            "put",
            "commit",
        ]
    );
    assert!(backend.shared.events()[3].ends_with("Write"));
    let state = backend.shared.state.lock().unwrap();
    assert_eq!(state.preflight, expected_changes);
    let committed = state.committed.as_ref().unwrap();
    assert_eq!(committed.request_id, "ordered");
    assert_eq!(committed.digest.len(), 64);
    assert!(
        committed
            .digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    );
    assert_eq!(committed.changes, state.preflight);
    assert_eq!(state.reserved, vec![committed.object.clone()]);
    uuid::Uuid::parse_str(committed.object.key.rsplit('/').next().unwrap()).unwrap();
}

#[tokio::test]
async fn all_delete_batches_reserve_maintenance_class() {
    let backend = TestBackend::new();
    apply(
        &backend,
        &id(),
        &writer(),
        "delete-only",
        vec![delete("a"), delete("b")],
    )
    .await
    .unwrap();
    assert!(backend.shared.events()[3].ends_with("Maintenance"));
    assert!(backend.shared.events()[5].ends_with("Maintenance"));
    assert_eq!(
        backend.shared.state.lock().unwrap().preflight,
        vec![
            RecordChange {
                key: "a".into(),
                bytes: None,
            },
            RecordChange {
                key: "b".into(),
                bytes: None,
            },
        ]
    );
}

#[tokio::test]
async fn lost_commit_ack_replays_on_cold_replica_without_recharging_or_reuploading() {
    let backend = TestBackend::new().losing_commit_ack();
    let error = apply(&backend, &id(), &writer(), "lost-ack", vec![put("a", 1.0)])
        .await
        .unwrap_err();
    assert!(matches!(
        *backend_error(error).downcast::<CommitError>().unwrap(),
        CommitError::UnknownOutcome
    ));
    let committed = backend
        .shared
        .state
        .lock()
        .unwrap()
        .committed
        .clone()
        .unwrap();
    let before = backend.shared.events().len();

    let replica = backend.cold_replica();
    let token = apply(&replica, &id(), &writer(), "lost-ack", vec![put("a", 1.0)])
        .await
        .unwrap();
    assert_eq!(token.last_sequence, 1);
    assert_eq!(
        labels(&backend.shared.events()[before..]),
        vec!["schema", "lookup"]
    );
    let state = backend.shared.state.lock().unwrap();
    assert_eq!(state.prepares, 1);
    assert_eq!(state.reserved, vec![committed.object.clone()]);
    assert_eq!(state.commits, 1);
    assert_eq!(state.committed.as_ref(), Some(&committed));
}

#[tokio::test]
async fn replay_conflicts_and_quota_fencing_stop_before_reservation() {
    let mut backend = TestBackend::new();
    apply(&backend, &id(), &writer(), "same", vec![put("a", 1.0)])
        .await
        .unwrap();
    let error = apply(&backend, &id(), &writer(), "same", vec![put("a", 9.0)])
        .await
        .unwrap_err();
    assert!(matches!(
        *backend_error(error).downcast::<CommitError>().unwrap(),
        CommitError::IdempotencyConflict
    ));
    assert_eq!(backend.shared.state.lock().unwrap().prepares, 1);

    backend = TestBackend::new().with_failure(Failure::PreflightFenced);
    let error = apply(&backend, &id(), &writer(), "fenced", vec![put("a", 1.0)])
        .await
        .unwrap_err();
    assert!(matches!(
        *backend_error(error).downcast::<CommitError>().unwrap(),
        CommitError::Fenced
    ));
    assert!(backend.shared.events()[2].starts_with("preflight:"));
    let state = backend.shared.state.lock().unwrap();
    assert_eq!(state.prepares, 0);
    assert!(state.reserved.is_empty());
    assert_eq!(state.commits, 0);
}

#[tokio::test]
async fn upload_identity_mismatch_keeps_reservation_and_forbids_commit() {
    let backend = TestBackend::new().emitting_mismatch();
    let error = apply(&backend, &id(), &writer(), "mismatch", vec![put("a", 1.0)])
        .await
        .unwrap_err();
    let error = backend_error(error).downcast::<CommitError>().unwrap();
    assert!(matches!(*error, CommitError::Corrupt(_)));
    assert_eq!(
        error.to_string(),
        "committed data is corrupt: upload disagrees with reserved envelope identity"
    );
    let state = backend.shared.state.lock().unwrap();
    assert_eq!(state.reserved.len(), 1);
    assert_eq!(state.commits, 0);
}

#[tokio::test]
async fn unknown_put_remains_conservatively_reserved_without_commit_or_release() {
    let backend = TestBackend::new().with_failure(Failure::PutUnknownOutcome);
    let error = apply(
        &backend,
        &id(),
        &writer(),
        "unknown-put",
        vec![put("a", 1.0)],
    )
    .await
    .unwrap_err();
    assert!(matches!(
        *backend_error(error)
            .downcast::<s3v_objstore::Error>()
            .unwrap(),
        s3v_objstore::Error::UnknownOutcome
    ));
    let state = backend.shared.state.lock().unwrap();
    assert_eq!(state.reserved.len(), 1);
    assert_eq!(state.prepares, 1);
    assert_eq!(state.commits, 0);
}

#[tokio::test]
async fn provider_error_retains_category_and_original_source() {
    let backend = TestBackend::new().with_failure(Failure::PrepareProvider);
    let error = apply(&backend, &id(), &writer(), "provider", vec![put("a", 1.0)])
        .await
        .unwrap_err();
    let error = backend_error(error)
        .downcast::<s3v_objstore::Error>()
        .unwrap();
    let s3v_objstore::Error::ObjectStorage { category, source } = *error else {
        panic!("expected original provider category and source");
    };
    assert_eq!(category, "test-provider");
    assert!(matches!(source, object_store::Error::Generic { .. }));
    assert_eq!(
        std::error::Error::source(&source).unwrap().to_string(),
        "provider unavailable"
    );
    let state = backend.shared.state.lock().unwrap();
    assert!(state.reserved.is_empty());
    assert_eq!(state.commits, 0);
}

#[test]
fn class_obeys_the_all_delete_maintenance_boundary() {
    for (changes, expected) in [
        (vec![], UploadClass::Maintenance),
        (
            vec![RecordChange {
                key: "a".into(),
                bytes: None,
            }],
            UploadClass::Maintenance,
        ),
        (
            vec![
                RecordChange {
                    key: "a".into(),
                    bytes: None,
                },
                RecordChange {
                    key: "a".into(),
                    bytes: Some(1),
                },
            ],
            UploadClass::Write,
        ),
    ] {
        assert_eq!(s3v_ingest::class(&changes), expected);
    }
}
