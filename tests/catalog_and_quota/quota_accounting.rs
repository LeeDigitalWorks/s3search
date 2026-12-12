use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{Clock, Metadata, memory::MemoryMetadata},
    model::*,
    policy::{memory::MemoryPolicy, *},
    quota::{QuotaLimits, document_bytes},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
fn id(index: &str) -> IndexId {
    IndexId {
        tenant: "synthetic_quota".into(),
        index: index.into(),
    }
}
fn principal() -> Principal {
    Principal::local("synthetic_quota".into()).unwrap()
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn document(key: &str, x: f32) -> Document {
    Document {
        key: key.into(),
        vector: vec![x, 0.],
        metadata: Default::default(),
        text: Some("synthetic".into()),
    }
}
fn put(key: &str, x: f32) -> Mutation {
    Mutation::Upsert {
        document: document(key, x),
    }
}
fn limits() -> Limits {
    let mut limits = Limits::development();
    limits.quotas = QuotaLimits {
        max_indexes: 2,
        max_live_records: 2,
        max_logical_bytes: 10000,
        max_reserved_physical_bytes: 100000,
        max_index_records: 2,
        max_index_logical_bytes: 10000,
    };
    limits
}
fn change(name: &str) -> AdminChange {
    AdminChange {
        operation_id: name.into(),
        actor: AdminActor {
            id: "synthetic_admin".into(),
            tenant: None,
        },
        reason: "synthetic quota regression".into(),
    }
}
fn tier() -> TierRef {
    TierRef {
        tenant: None,
        id: "synthetic_limits".into(),
        version: 1,
    }
}
async fn policy(limits: Limits) -> Arc<MemoryPolicy> {
    let policy = Arc::new(MemoryPolicy::new());
    policy
        .publish_tier(
            &change("tier_create"),
            &TierDefinition {
                tier: tier(),
                limits,
            },
        )
        .await
        .unwrap();
    policy
        .set_policy(
            &change("policy_create"),
            "synthetic_quota",
            0,
            &TenantPolicy {
                tier: tier(),
                status: TenantStatus::Active,
                override_limits: None,
                revoked_access_keys: vec![],
            },
        )
        .await
        .unwrap();
    policy
}
async fn update(policy: &MemoryPolicy, name: &str, status: TenantStatus, limits: Limits) {
    let old = policy.get_policy("synthetic_quota").await.unwrap();
    policy
        .set_policy(
            &change(name),
            "synthetic_quota",
            old.revision,
            &TenantPolicy {
                tier: tier(),
                status,
                override_limits: Some(limits),
                revoked_access_keys: vec![],
            },
        )
        .await
        .unwrap();
}
// Tokio can auto-advance a sleeping test runtime. Keep the durable deadline's
// absolute clock in that same time domain rather than comparing it to wall time.
struct VirtualClock(tokio::time::Instant);
impl Clock for VirtualClock {
    fn now_ms(&self) -> Result<u64> {
        let elapsed = u64::try_from(
            tokio::time::Instant::now()
                .duration_since(self.0)
                .as_millis(),
        )
        .map_err(|_| Error::Capacity("test clock duration".into()))?;
        1_000u64
            .checked_add(elapsed)
            .ok_or_else(|| Error::Capacity("test clock duration".into()))
    }
}
fn metadata(policy: Arc<MemoryPolicy>) -> MemoryMetadata {
    MemoryMetadata::with_clock(Arc::new(VirtualClock(tokio::time::Instant::now())))
        .with_quota_policy(policy)
}
struct Blobs {
    inner: ObjectStoreBlob,
    puts: AtomicUsize,
    fail: AtomicBool,
    barrier: Option<tokio::sync::Barrier>,
    uploaded: std::sync::Mutex<Vec<ObjectRef>>,
}
#[async_trait]
impl BlobStore for Blobs {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        if let Some(barrier) = &self.barrier {
            barrier.wait().await;
        }
        let reference = self.inner.put(key, bytes).await?;
        self.uploaded.lock().unwrap().push(reference.clone());
        if self.fail.swap(false, Ordering::SeqCst) {
            return Err(Error::UnknownOutcome);
        }
        Ok(reference)
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.inner.get(r).await
    }
    async fn delete(&self, id: &IndexId, r: &ObjectRef) -> Result<()> {
        self.inner.delete(id, r).await
    }
}
fn blobs(barrier: bool) -> Arc<Blobs> {
    Arc::new(Blobs {
        inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
        puts: AtomicUsize::new(0),
        fail: AtomicBool::new(false),
        barrier: barrier.then(|| tokio::sync::Barrier::new(2)),
        uploaded: std::sync::Mutex::new(Vec::new()),
    })
}
async fn fixture(
    limits: Limits,
) -> (
    Arc<MemoryPolicy>,
    Arc<MemoryMetadata>,
    Arc<Blobs>,
    Arc<Engine>,
    WriterToken,
) {
    let policy = policy(limits).await;
    let metadata = Arc::new(metadata(policy.clone()));
    let blobs = blobs(false);
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .create_index(&principal(), &id("records"), &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal(), &id("records"), "synthetic_writer")
        .await
        .unwrap();
    (policy, metadata, blobs, engine, writer)
}
#[tokio::test]
async fn ordered_replacements_deletes_and_idempotent_replay_account_exact_live_bytes() {
    let (_, metadata, blobs, engine, writer) = fixture(limits()).await;
    let first = engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "write_1",
            vec![
                put("a", 1.),
                put("a", 2.),
                put("b", 3.),
                Mutation::Delete { key: "b".into() },
            ],
        )
        .await
        .unwrap();
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 1);
    assert_eq!(
        usage.logical_bytes,
        document_bytes(&document("a", 2.)).unwrap()
    );
    assert_eq!(usage.indexes, 1);
    let replay = engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "write_1",
            vec![
                put("a", 1.),
                put("a", 2.),
                put("b", 3.),
                Mutation::Delete { key: "b".into() },
            ],
        )
        .await
        .unwrap();
    assert_eq!(first, replay);
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 1);
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        usage
    );
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "delete_missing",
            vec![Mutation::Delete {
                key: "missing".into(),
            }],
        )
        .await
        .unwrap();
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .live_records,
        1
    );
}
#[tokio::test]
async fn exact_count_limit_and_known_rejection_precede_upload() {
    let mut limits = limits();
    limits.quotas.max_live_records = 1;
    limits.quotas.max_index_records = 1;
    let (_, metadata, blobs, engine, writer) = fixture(limits).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "first",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "over",
                vec![put("b", 2.)]
            )
            .await,
        Err(Error::QuotaExceeded("index_records"))
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 1);
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .live_records,
        1
    );
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "replace",
            vec![put("a", 2.)],
        )
        .await
        .unwrap();
}
#[tokio::test]
async fn concurrent_replicas_cannot_overcommit_and_failed_commit_upload_remains_charged() {
    let mut limits = limits();
    limits.quotas.max_live_records = 1;
    limits.quotas.max_index_records = 1;
    let policy = policy(limits).await;
    let metadata = Arc::new(metadata(policy));
    let blobs = blobs(true);
    let left = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let right = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    left.create_index(&principal(), &id("records"), &schema())
        .await
        .unwrap();
    let writer = left
        .claim_writer(&principal(), &id("records"), "synthetic_writer")
        .await
        .unwrap();
    let principal = principal();
    let index = id("records");
    let (a, b) = tokio::join!(
        left.apply(&principal, &index, &writer, "left", vec![put("a", 1.)]),
        right.apply(&principal, &index, &writer, "right", vec![put("b", 2.)])
    );
    assert_eq!(usize::from(a.is_ok()) + usize::from(b.is_ok()), 1);
    assert!(matches!(a, Err(Error::QuotaExceeded(_))) || matches!(b, Err(Error::QuotaExceeded(_))));
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 1);
    let committed = metadata.snapshot(&id("records")).await.unwrap();
    assert_eq!(committed.wal.len(), 1);
    assert!(usage.reserved_physical_bytes > committed.wal[0].object.bytes);
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 2);
}
#[tokio::test]
async fn ambiguous_put_remains_reserved_without_logical_commit() {
    let (_, metadata, blobs, engine, writer) = fixture(limits()).await;
    blobs.fail.store(true, Ordering::SeqCst);
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "unknown_put",
                vec![put("a", 1.)]
            )
            .await,
        Err(Error::UnknownOutcome)
    ));
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 0);
    assert!(usage.reserved_physical_bytes > 0);
    assert_eq!(metadata.snapshot(&id("records")).await.unwrap().cursor, 0);
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "unknown_put",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    let after = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(after.live_records, 1);
    assert!(after.reserved_physical_bytes > usage.reserved_physical_bytes);
}
#[tokio::test(start_paused = true)]
async fn suspended_full_quota_allows_delete_and_closed_cleanup_releases_only_verified_objects() {
    let (policy, metadata, blobs, engine, writer) = fixture(limits()).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "first",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    let mut lowered = limits();
    lowered.quotas.max_reserved_physical_bytes = 1;
    update(&policy, "suspend", TenantStatus::Suspended, lowered).await;
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "blocked",
                vec![put("b", 2.)]
            )
            .await,
        Err(Error::PolicyDenied)
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 1);
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "delete",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 0);
    assert!(usage.maintenance_reserved_physical_bytes > 0);
    metadata.retire_resource(&id("records")).await.unwrap();
    let closed = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(closed.indexes, 0);
    assert_eq!(
        closed.reserved_physical_bytes,
        usage.reserved_physical_bytes
    );
    let view = metadata
        .retired_lifecycle_view(&id("records"))
        .await
        .unwrap();
    let ticket = metadata
        .retire_closed_wal(
            &id("records"),
            &uuid::Uuid::new_v4().to_string(),
            view.revision,
        )
        .await
        .unwrap();
    engine
        .delete_retired(&principal(), &id("records"), &ticket.ticket_id)
        .await
        .unwrap();
    let after = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(after.reserved_physical_bytes, 0);
    assert_eq!(after.maintenance_reserved_physical_bytes, 0);
    engine
        .delete_retired(&principal(), &id("records"), &ticket.ticket_id)
        .await
        .unwrap();
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        after
    );
}
#[tokio::test]
async fn physical_quota_rejects_before_provider_put() {
    let mut limits = limits();
    limits.quotas.max_reserved_physical_bytes = 1;
    let (_, metadata, blobs, engine, writer) = fixture(limits).await;
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "over",
                vec![put("a", 1.)]
            )
            .await,
        Err(Error::QuotaExceeded("physical_bytes"))
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 0);
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .reserved_physical_bytes,
        0
    );
}
#[tokio::test]
async fn index_count_is_tenant_atomic_and_released_once_by_resource_fence() {
    let mut limits = limits();
    limits.quotas.max_indexes = 1;
    let (_, metadata, _, engine, _) = fixture(limits).await;
    assert!(matches!(
        engine
            .create_index(&principal(), &id("second"), &schema())
            .await,
        Err(Error::QuotaExceeded("indexes"))
    ));
    metadata.retire_resource(&id("records")).await.unwrap();
    metadata.retire_resource(&id("records")).await.unwrap();
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .indexes,
        0
    );
    engine
        .create_index(&principal(), &id("second"), &schema())
        .await
        .unwrap();
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .indexes,
        1
    );
}

struct LostAck {
    inner: Arc<MemoryMetadata>,
    lose: AtomicBool,
}
#[async_trait]
impl Metadata for LostAck {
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
        request: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner.lookup_request(id, request, digest).await
    }
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(id).await
    }
    async fn commit(&self, request: s3search::metadata::CommitRequest<'_>) -> Result<CommitToken> {
        self.inner.commit(request).await
    }
    async fn commit_accounted(
        &self,
        request: s3search::metadata::CommitRequest<'_>,
        changes: &[s3search::quota::RecordChange],
    ) -> Result<CommitToken> {
        let result = self.inner.commit_accounted(request, changes).await?;
        if self.lose.swap(false, Ordering::SeqCst) {
            return Err(Error::UnknownOutcome);
        }
        Ok(result)
    }
    async fn preflight_write_quota(
        &self,
        id: &IndexId,
        changes: &[s3search::quota::RecordChange],
    ) -> Result<()> {
        self.inner.preflight_write_quota(id, changes).await
    }
    async fn reserve_upload(
        &self,
        id: &IndexId,
        object: &ObjectRef,
        class: s3search::quota::UploadClass,
    ) -> Result<()> {
        self.inner.reserve_upload(id, object, class).await
    }
}
#[tokio::test]
async fn lost_commit_ack_and_fresh_engine_retry_do_not_double_charge() {
    let (_, metadata, blobs, _, writer) = fixture(limits()).await;
    let lost = Arc::new(LostAck {
        inner: metadata.clone(),
        lose: AtomicBool::new(true),
    });
    let first = Engine::new(lost, blobs.clone());
    assert!(matches!(
        first
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "lost_ack",
                vec![put("a", 1.)]
            )
            .await,
        Err(Error::UnknownOutcome)
    ));
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 1);
    let stored = metadata.snapshot(&id("records")).await.unwrap().wal[0]
        .token
        .clone();
    let cold = Engine::new(metadata.clone(), blobs.clone());
    assert_eq!(
        cold.apply(
            &principal(),
            &id("records"),
            &writer,
            "lost_ack",
            vec![put("a", 1.)]
        )
        .await
        .unwrap(),
        stored
    );
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        usage
    );
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 1);
}
struct CommitGate {
    inner: Arc<Blobs>,
    entered: tokio::sync::Semaphore,
    release: tokio::sync::Semaphore,
}
#[async_trait]
impl BlobStore for CommitGate {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        let object = self.inner.put(key, bytes).await?;
        self.entered.add_permits(1);
        self.release.acquire().await.unwrap().forget();
        Ok(object)
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.inner.get(r).await
    }
}
#[tokio::test]
async fn policy_block_after_upload_fences_commit_and_preserves_charge() {
    let (policy, metadata, blobs, _, writer) = fixture(limits()).await;
    let gate = Arc::new(CommitGate {
        inner: blobs,
        entered: tokio::sync::Semaphore::new(0),
        release: tokio::sync::Semaphore::new(0),
    });
    let engine = Arc::new(Engine::new(metadata.clone(), gate.clone()));
    let task = tokio::spawn(async move {
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "in_flight",
                vec![put("a", 1.)],
            )
            .await
    });
    gate.entered.acquire().await.unwrap().forget();
    update(
        &policy,
        "block_in_flight",
        TenantStatus::WriteBlocked,
        limits(),
    )
    .await;
    gate.release.add_permits(1);
    assert!(matches!(task.await.unwrap(), Err(Error::PolicyDenied)));
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(usage.live_records, 0);
    assert!(usage.reserved_physical_bytes > 0);
    assert_eq!(metadata.snapshot(&id("records")).await.unwrap().cursor, 0);
}
#[tokio::test]
async fn logical_byte_limits_below_at_above_and_lowering_preserve_non_growth() {
    let bytes = document_bytes(&document("a", 1.)).unwrap();
    for (name, max, allowed) in [
        ("below", bytes - 1, false),
        ("at", bytes, true),
        ("above", bytes + 1, true),
    ] {
        let mut config = limits();
        config.quotas.max_index_logical_bytes = max;
        config.quotas.max_logical_bytes = max;
        let (_, metadata, blobs, engine, writer) = fixture(config).await;
        let result = engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "write",
                vec![put("a", 1.)],
            )
            .await;
        if allowed {
            assert!(result.is_ok(), "{name}");
            assert_eq!(
                metadata
                    .quota_usage("synthetic_quota")
                    .await
                    .unwrap()
                    .logical_bytes,
                bytes
            );
        } else {
            assert!(
                matches!(result, Err(Error::QuotaExceeded("index_logical_bytes"))),
                "{name}"
            );
            assert_eq!(blobs.puts.load(Ordering::SeqCst), 0, "{name}");
        }
    }
    let (policy, metadata, _, engine, writer) = fixture(limits()).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "initial",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    let mut lowered = limits();
    lowered.quotas.max_index_logical_bytes = 1;
    lowered.quotas.max_logical_bytes = 1;
    update(&policy, "lower", TenantStatus::Active, lowered).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "same_size",
            vec![put("a", 2.)],
        )
        .await
        .unwrap();
    assert_eq!(
        metadata
            .quota_usage("synthetic_quota")
            .await
            .unwrap()
            .logical_bytes,
        bytes
    );
}
#[tokio::test]
async fn existing_tenant_rejects_zero_or_partial_migration() {
    let legacy = MemoryMetadata::new();
    legacy.create_index(&id("old"), &schema()).await.unwrap();
    let policy = policy(limits()).await;
    let enforced = legacy.with_quota_policy(policy);
    assert!(matches!(
        enforced.create_index(&id("new"), &schema()).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        enforced.claim_writer(&id("old"), "writer").await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        enforced.quota_usage("synthetic_quota").await,
        Err(Error::NotFound)
    ));
}
#[tokio::test]
async fn maintenance_cycle_never_runs_queued_indexing_work() {
    let (_, metadata, _, engine, writer) = fixture(limits()).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "initial",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    let before = metadata.quota_usage("synthetic_quota").await.unwrap();
    engine
        .enqueue_job(&principal(), &id("records"), "queued")
        .await
        .unwrap();
    let result = engine
        .maintenance_cycle(&principal(), &id("records"))
        .await
        .unwrap();
    assert!(result.job_id.is_none());
    assert!(result.manifest.is_none());
    assert_eq!(
        metadata.job(&id("records"), "queued").await.unwrap().phase,
        JobPhase::Queued
    );
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        before
    );
}

#[tokio::test]
async fn maintenance_physical_headroom_and_reservation_identity_are_bounded() {
    use s3search::quota::{MAINTENANCE_PHYSICAL_HEADROOM, UploadClass};
    let (_, metadata, _, _, _) = fixture(limits()).await;
    let bytes = 1024 * 1024u64;
    let count = MAINTENANCE_PHYSICAL_HEADROOM / bytes;
    let first = ObjectRef {
        key: format!(
            "v1/tenants/synthetic_quota/indexes/records/wal/{}",
            uuid::Uuid::new_v4()
        ),
        sha256: "1".repeat(64),
        bytes,
    };
    metadata
        .reserve_upload(&id("records"), &first, UploadClass::Maintenance)
        .await
        .unwrap();
    let once = metadata.quota_usage("synthetic_quota").await.unwrap();
    metadata
        .reserve_upload(&id("records"), &first, UploadClass::Maintenance)
        .await
        .unwrap();
    assert_eq!(metadata.quota_usage("synthetic_quota").await.unwrap(), once);
    let mut conflict = first.clone();
    conflict.sha256 = "2".repeat(64);
    assert!(matches!(
        metadata
            .reserve_upload(&id("records"), &conflict, UploadClass::Maintenance)
            .await,
        Err(Error::IdempotencyConflict)
    ));
    for _ in 1..count {
        let object = ObjectRef {
            key: format!(
                "v1/tenants/synthetic_quota/indexes/records/wal/{}",
                uuid::Uuid::new_v4()
            ),
            sha256: "1".repeat(64),
            bytes,
        };
        metadata
            .reserve_upload(&id("records"), &object, UploadClass::Maintenance)
            .await
            .unwrap();
    }
    let full = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(
        full.maintenance_reserved_physical_bytes,
        MAINTENANCE_PHYSICAL_HEADROOM
    );
    let over = ObjectRef {
        key: format!(
            "v1/tenants/synthetic_quota/indexes/records/wal/{}",
            uuid::Uuid::new_v4()
        ),
        sha256: "1".repeat(64),
        bytes: 16,
    };
    assert!(matches!(
        metadata
            .reserve_upload(&id("records"), &over, UploadClass::Maintenance)
            .await,
        Err(Error::QuotaExceeded("maintenance_physical_bytes"))
    ));
    assert_eq!(metadata.quota_usage("synthetic_quota").await.unwrap(), full);
}
#[tokio::test]
async fn unknown_policy_and_cross_index_upload_scope_fail_before_accounting() {
    use s3search::quota::UploadClass;
    let empty = Arc::new(MemoryPolicy::new());
    let missing = MemoryMetadata::new().with_quota_policy(empty);
    assert!(matches!(
        missing.create_index(&id("records"), &schema()).await,
        Err(Error::PolicyDenied)
    ));
    assert!(matches!(
        missing.quota_usage("synthetic_quota").await,
        Err(Error::NotFound)
    ));
    let (_, metadata, _, _, _) = fixture(limits()).await;
    let before = metadata.quota_usage("synthetic_quota").await.unwrap();
    let object = ObjectRef {
        key: format!(
            "v1/tenants/other/indexes/records/wal/{}",
            uuid::Uuid::new_v4()
        ),
        sha256: "1".repeat(64),
        bytes: 16,
    };
    assert!(matches!(
        metadata
            .reserve_upload(&id("records"), &object, UploadClass::Write)
            .await,
        Err(Error::Unauthorized)
    ));
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        before
    );
}

#[tokio::test]
async fn metadata_history_exhaustion_is_atomic_replay_free_and_preserves_cleanup_headroom() {
    use s3search::history::{HistoryClass, MAIN_HISTORY_BYTES};
    let (policy, metadata, blobs, engine, writer) = fixture(limits()).await;
    let original = engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "original",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    {
        let mut guard = policy.policy_guard("synthetic_quota").await.unwrap();
        let remaining = MAIN_HISTORY_BYTES - guard.history_usage().main_bytes;
        guard
            .reserve_history(HistoryClass::Main, remaining)
            .unwrap();
    }
    let usage = metadata.quota_usage("synthetic_quota").await.unwrap();
    let snapshot = metadata.snapshot(&id("records")).await.unwrap();
    assert!(matches!(
        metadata.enqueue_job(&id("records"), "must_not_exist").await,
        Err(Error::QuotaExceeded("retained metadata bytes"))
    ));
    assert!(matches!(
        metadata.job(&id("records"), "must_not_exist").await,
        Err(Error::NotFound)
    ));
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "denied",
                vec![put("b", 2.)]
            )
            .await,
        Err(Error::QuotaExceeded("retained metadata bytes"))
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 1);
    assert_eq!(
        metadata.quota_usage("synthetic_quota").await.unwrap(),
        usage
    );
    assert_eq!(
        metadata.snapshot(&id("records")).await.unwrap().cursor,
        snapshot.cursor
    );
    let before = policy
        .policy_guard("synthetic_quota")
        .await
        .unwrap()
        .history_usage();
    assert_eq!(
        engine
            .apply(
                &principal(),
                &id("records"),
                &writer,
                "original",
                vec![put("a", 1.)]
            )
            .await
            .unwrap(),
        original
    );
    assert_eq!(
        policy
            .policy_guard("synthetic_quota")
            .await
            .unwrap()
            .history_usage(),
        before
    );
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "cleanup_delete",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    metadata.retire_resource(&id("records")).await.unwrap();
    let after = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(
        (after.indexes, after.live_records, after.logical_bytes),
        (0, 0, 0)
    );
    let history = policy
        .policy_guard("synthetic_quota")
        .await
        .unwrap()
        .history_usage();
    assert_eq!(history.main_bytes, MAIN_HISTORY_BYTES);
    assert!(history.privileged_bytes > before.privileged_bytes);
}

#[tokio::test]
async fn checkpoint_reserves_every_manifest_page_and_native_text_chunk() {
    let (_, metadata, blobs, engine, writer) = fixture(limits()).await;
    engine
        .apply(
            &principal(),
            &id("records"),
            &writer,
            "base",
            vec![put("a", 1.)],
        )
        .await
        .unwrap();
    let before = metadata.quota_usage("synthetic_quota").await.unwrap();
    let uploads_before = blobs.uploaded.lock().unwrap().len();
    let manifest = engine
        .checkpoint(&principal(), &id("records"), &writer, 0)
        .await
        .unwrap();
    let uploaded = blobs.uploaded.lock().unwrap()[uploads_before..].to_vec();
    let min_uploads = if cfg!(feature = "lexical-search") {
        4
    } else {
        2
    };
    assert!(
        uploaded.len() >= min_uploads,
        "manifest, records, and enabled native text metadata files all uploaded"
    );
    assert!(uploaded.contains(&manifest.object));
    assert!(
        uploaded
            .iter()
            .all(|object| object.key.contains("/checkpoints/"))
    );
    let reserved: u64 = uploaded.iter().map(|object| object.bytes).sum();
    let after = metadata.quota_usage("synthetic_quota").await.unwrap();
    assert_eq!(
        after.reserved_physical_bytes - before.reserved_physical_bytes,
        reserved
    );
    assert_eq!(
        after.maintenance_reserved_physical_bytes - before.maintenance_reserved_physical_bytes,
        reserved
    );
    assert_eq!(
        (after.live_records, after.logical_bytes),
        (before.live_records, before.logical_bytes)
    );
    assert_eq!(
        engine
            .read(&principal(), &id("records"))
            .await
            .unwrap()
            .records
            .len(),
        1
    );
}
