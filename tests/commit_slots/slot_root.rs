use crate::support::object_coordinator::{Fixture, schema};
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{CommitRequest, Metadata, object::ObjectMetadata},
    model::{
        CommitToken, Document, IndexId, IndexSchema, Mutation, Snapshot, WalBatch, WriterToken,
    },
    storage::ObjectStoreBlob,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct WriteAdmission {
    inner: Arc<ObjectMetadata>,
    reject: AtomicBool,
    preflights: AtomicUsize,
    slot_commits: AtomicUsize,
}

#[async_trait::async_trait]
impl Metadata for WriteAdmission {
    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        self.inner.create_index(id, schema).await
    }

    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.inner.schema(id).await
    }

    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.inner.claim_writer(id, owner).await
    }

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner.lookup_request(id, request_id, digest).await
    }

    async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
        self.inner.commit(request).await
    }

    fn slot_commit_accounting(&self) -> s3search::metadata::SlotCommitAccounting {
        self.inner.slot_commit_accounting()
    }

    async fn commit_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        changes: &[s3search::quota::RecordChange],
    ) -> Result<Option<CommitToken>> {
        self.slot_commits.fetch_add(1, Ordering::SeqCst);
        self.inner
            .commit_slot(id, writer, batch, digest, changes)
            .await
    }

    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(id).await
    }

    async fn preflight_write_quota(
        &self,
        id: &IndexId,
        changes: &[s3search::quota::RecordChange],
    ) -> Result<()> {
        self.preflights.fetch_add(1, Ordering::SeqCst);
        if self.reject.load(Ordering::SeqCst) {
            return Err(Error::QuotaExceeded("index_records"));
        }
        self.inner.preflight_write_quota(id, changes).await
    }
}

#[tokio::test]
async fn root_write_admission_precedes_slot_publication() {
    let fixture = Fixture::new("slot_root_admission").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let admission = Arc::new(WriteAdmission {
        inner: metadata.clone(),
        reject: AtomicBool::new(true),
        preflights: AtomicUsize::new(0),
        slot_commits: AtomicUsize::new(0),
    });
    let engine = Engine::new(
        admission.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    let mutation = Mutation::Upsert {
        document: Document {
            key: "near".into(),
            vector: vec![1.0, 0.0],
            metadata: Default::default(),
            text: None,
        },
    };
    fixture.store.reset_stats();
    assert!(matches!(
        engine
            .apply(
                &principal,
                &fixture.id,
                &writer,
                "admission",
                vec![mutation.clone()]
            )
            .await,
        Err(Error::QuotaExceeded("index_records"))
    ));
    assert_eq!(admission.preflights.load(Ordering::SeqCst), 1);
    assert_eq!(admission.slot_commits.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.store.stats().put_calls, 0);
    assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 0);

    admission.reject.store(false, Ordering::SeqCst);
    let token = engine
        .apply(
            &principal,
            &fixture.id,
            &writer,
            "admission",
            vec![mutation],
        )
        .await
        .unwrap();
    assert_eq!(token.last_sequence, 1);
    assert_eq!(admission.preflights.load(Ordering::SeqCst), 2);
    assert_eq!(admission.slot_commits.load(Ordering::SeqCst), 1);
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert!(snapshot.wal[0].slot.is_some());
}

#[tokio::test]
async fn idle_maintenance_saves_one_lifecycle_selection() {
    let fixture = Fixture::new("idle_checkpoint_selection").await;
    let id = &fixture.id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let metadata = fixture.slots();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    engine
        .create_index(&principal, id, &schema())
        .await
        .unwrap();
    engine.claim_writer(&principal, id, "owner").await.unwrap();
    engine.maintenance_cycle(&principal, id).await.unwrap();

    let before = fixture.store.stats();
    metadata.lifecycle_view(id).await.unwrap();
    let one = fixture.store.stats().get_calls - before.get_calls;
    let before = fixture.store.stats();
    assert!(metadata.resource_retirement(id).await.unwrap().is_none());
    assert_eq!(engine.reap_readers(&principal, id).await.unwrap(), 0);
    assert!(
        engine
            .compact_if_needed(&principal, id)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        engine
            .gc_plan(&principal, id)
            .await
            .unwrap()
            .retireable_generations
            .is_empty()
    );
    engine.delete_one_pending(&principal, id).await.unwrap();
    let separate = fixture.store.stats();
    engine.maintenance_cycle(&principal, id).await.unwrap();
    let shared = fixture.store.stats();
    let separate_gets = separate.get_calls - before.get_calls;
    let shared_gets = shared.get_calls - separate.get_calls;
    assert!(one > 0);
    assert_eq!(shared_gets + one, separate_gets);
    assert_eq!(before.put_calls, shared.put_calls);
    assert_eq!(before.delete_calls, shared.delete_calls);
    eprintln!(
        "idle maintenance: separate_gets={separate_gets} shared_gets={shared_gets} lifecycle_gets={one}"
    );
}
