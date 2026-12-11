use s3search::{
    Error,
    catalog::{Catalog, CatalogError, ListRequest, MemoryCatalog},
    metadata::{
        CommitRequest, Metadata, PublishManifestRequest, RetirementRequest, memory::MemoryMetadata,
    },
    model::*,
};
use std::{sync::Arc, time::Duration};
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
fn object(id: &IndexId, kind: &str) -> ObjectRef {
    ObjectRef {
        key: format!(
            "v1/tenants/{}/indexes/{}/{kind}/{}{}",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4(),
            if kind == "checkpoints" {
                "/manifest"
            } else {
                ""
            }
        ),
        bytes: 32,
        sha256: "a".repeat(64),
    }
}
async fn contract(c: Arc<dyn Catalog>, m: Arc<dyn Metadata>) {
    let bucket = c.create_bucket("tenant", "bucket").await.unwrap();
    let index = c
        .create_index("tenant", "bucket", "index", &schema())
        .await
        .unwrap();
    let writer = m.claim_writer(&index.id, "writer").await.unwrap();
    let wal = object(&index.id, "wal");
    let digest = "b".repeat(64);
    let commit = || CommitRequest {
        id: &index.id,
        writer: &writer,
        schema_version: 1,
        request_id: "request",
        digest: &digest,
        object: &wal,
        mutation_count: 1,
    };
    m.commit(commit()).await.unwrap();
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 1,
        object: object(&index.id, "checkpoints"),
    };
    m.publish_manifest(PublishManifestRequest {
        id: &index.id,
        writer: &writer,
        expected_generation: 0,
        manifest: &manifest,
    })
    .await
    .unwrap();
    let pin = m
        .acquire_pin(
            &index.id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            Duration::from_secs(120),
        )
        .await
        .unwrap();
    let newer = ManifestRef {
        generation: 2,
        ..manifest.clone()
    };
    let newer = ManifestRef {
        object: object(&index.id, "checkpoints"),
        ..newer
    };
    m.publish_manifest(PublishManifestRequest {
        id: &index.id,
        writer: &writer,
        expected_generation: 1,
        manifest: &newer,
    })
    .await
    .unwrap();
    m.enqueue_job(&index.id, "queued").await.unwrap();
    m.enqueue_job(&index.id, "running").await.unwrap();
    let job = m
        .claim_job(&index.id, "running", "worker", Duration::from_secs(120))
        .await
        .unwrap();
    assert!(matches!(
        c.guarded_delete_bucket("tenant", "bucket", &bucket.id)
            .await,
        Err(CatalogError::Conflict)
    ));
    c.guarded_delete_index("tenant", "bucket", "index", &index.id)
        .await
        .unwrap();
    assert!(m.resource_retirement(&index.id).await.unwrap().is_some());
    for (case, result) in [
        ("schema", m.schema(&index.id).await.map(|_| ())),
        ("create", m.create_index(&index.id, &schema()).await),
        ("snapshot", m.snapshot(&index.id).await.map(|_| ())),
        ("old commit replay", m.commit(commit()).await.map(|_| ())),
        (
            "lookup",
            m.lookup_request(&index.id, "request", &digest)
                .await
                .map(|_| ()),
        ),
        (
            "claim",
            m.claim_writer(&index.id, "writer").await.map(|_| ()),
        ),
        (
            "api writer",
            m.ensure_api_writer(&index.id, "writer").await.map(|_| ()),
        ),
        ("validate", m.validate_pin(&pin.token).await),
        (
            "renew",
            m.renew_pin(&pin.token, Duration::from_secs(120))
                .await
                .map(|_| ()),
        ),
        (
            "jobclaim",
            m.claim_job(&index.id, "running", "worker", Duration::from_secs(120))
                .await
                .map(|_| ()),
        ),
        ("enqueue", m.enqueue_job(&index.id, "new").await.map(|_| ())),
        (
            "job publish",
            m.publish_job_manifest(&job.token, &manifest)
                .await
                .map(|_| ()),
        ),
        (
            "manual publish",
            m.publish_manifest(PublishManifestRequest {
                id: &index.id,
                writer: &writer,
                expected_generation: 0,
                manifest: &manifest,
            })
            .await
            .map(|_| ()),
        ),
    ] {
        assert!(matches!(result, Err(Error::NotFound)), "{case}: {result:?}")
    }
    assert!(matches!(
        c.get_index("tenant", "bucket", "index").await,
        Err(CatalogError::NotFound)
    ));
    let replacement = c
        .create_index("tenant", "bucket", "index", &schema())
        .await
        .unwrap();
    assert_ne!(replacement.id, index.id);
    c.guarded_delete_index("tenant", "bucket", "index", &index.id)
        .await
        .unwrap();
    assert_eq!(
        c.get_index("tenant", "bucket", "index").await.unwrap(),
        replacement
    );
    assert!(matches!(
        c.guarded_delete_index("tenant", "bucket", "different", &index.id)
            .await,
        Err(CatalogError::Conflict | CatalogError::Corrupt)
    ));
    let view = m.retired_lifecycle_view(&index.id).await.unwrap();
    assert_eq!(view.pins.len(), 1);
    assert!(view.jobs.is_empty());
    assert!(matches!(
        m.retire_closed_manifests(RetirementRequest {
            id: &index.id,
            ticket_id: &uuid::Uuid::new_v4().to_string(),
            expected_revision: view.revision,
            generations: &[1],
            objects: std::slice::from_ref(&manifest.object)
        })
        .await,
        Err(Error::GenerationConflict)
    ));
    // Retirement may remove the current checkpoint while an older generation
    // remains pinned: a cold maintenance view must accept that sparse state.
    let ticket = m
        .retire_closed_manifests(RetirementRequest {
            id: &index.id,
            ticket_id: &uuid::Uuid::new_v4().to_string(),
            expected_revision: view.revision,
            generations: &[2],
            objects: std::slice::from_ref(&newer.object),
        })
        .await
        .unwrap();
    let sparse = m.retired_lifecycle_view(&index.id).await.unwrap();
    assert!(sparse.current.manifest.is_none());
    assert_eq!(sparse.retained_manifests, vec![manifest.clone()]);
    m.advance_retirement_ticket(&index.id, &ticket.ticket_id, 0)
        .await
        .unwrap();
    m.complete_retirement_ticket(&index.id, &ticket.ticket_id)
        .await
        .unwrap();
    m.release_pin(&pin.token).await.unwrap();
    let view = m.retired_lifecycle_view(&index.id).await.unwrap();
    let ticket = m
        .retire_closed_wal(&index.id, &uuid::Uuid::new_v4().to_string(), view.revision)
        .await
        .unwrap();
    assert_eq!(ticket.wal_floor, 1);
    assert_eq!(ticket.objects, vec![wal]);
    m.advance_retirement_ticket(&index.id, &ticket.ticket_id, 0)
        .await
        .unwrap();
    m.complete_retirement_ticket(&index.id, &ticket.ticket_id)
        .await
        .unwrap();
    let view = m.retired_lifecycle_view(&index.id).await.unwrap();
    let ticket = m
        .retire_closed_manifests(RetirementRequest {
            id: &index.id,
            ticket_id: &uuid::Uuid::new_v4().to_string(),
            expected_revision: view.revision,
            generations: &[1],
            objects: std::slice::from_ref(&manifest.object),
        })
        .await
        .unwrap();
    m.advance_retirement_ticket(&index.id, &ticket.ticket_id, 0)
        .await
        .unwrap();
    m.complete_retirement_ticket(&index.id, &ticket.ticket_id)
        .await
        .unwrap();
    assert_eq!(
        c.list_retired_indexes("tenant", ListRequest::default())
            .await
            .unwrap()
            .items,
        vec![index.clone()]
    );
    c.complete_index_retirement("tenant", &index.id)
        .await
        .unwrap();
    c.complete_index_retirement("tenant", &index.id)
        .await
        .unwrap();
    assert!(
        c.list_retired_indexes("tenant", ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );
    c.guarded_delete_index("tenant", "bucket", "index", &index.id)
        .await
        .unwrap();
    assert_eq!(
        c.get_index("tenant", "bucket", "index").await.unwrap(),
        replacement
    );
    c.guarded_delete_index("tenant", "bucket", "index", &replacement.id)
        .await
        .unwrap();
    c.guarded_delete_bucket("tenant", "bucket", &bucket.id)
        .await
        .unwrap();
    let replacement_bucket = c.create_bucket("tenant", "bucket").await.unwrap();
    assert_ne!(replacement_bucket.id, bucket.id);
    c.guarded_delete_bucket("tenant", "bucket", &bucket.id)
        .await
        .unwrap();
    assert_eq!(
        c.get_bucket("tenant", "bucket").await.unwrap(),
        replacement_bucket
    );
}
#[tokio::test]
async fn memory_retirement_fences_replays_pins_jobs_and_name_reuse() {
    let m = Arc::new(MemoryMetadata::new());
    contract(Arc::new(MemoryCatalog::new(m.clone())), m).await;
}

struct BlockingRetirement {
    inner: MemoryMetadata,
    entered: tokio::sync::Semaphore,
    first: std::sync::atomic::AtomicBool,
    after_fence: bool,
}
#[async_trait::async_trait]
impl Metadata for BlockingRetirement {
    async fn create_index(&self, id: &IndexId, s: &IndexSchema) -> s3search::Result<()> {
        self.inner.create_index(id, s).await
    }
    async fn schema(&self, id: &IndexId) -> s3search::Result<IndexSchema> {
        self.inner.schema(id).await
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> s3search::Result<WriterToken> {
        self.inner.claim_writer(id, owner).await
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        r: &str,
        d: &str,
    ) -> s3search::Result<Option<CommitToken>> {
        self.inner.lookup_request(id, r, d).await
    }
    async fn commit(&self, r: CommitRequest<'_>) -> s3search::Result<CommitToken> {
        self.inner.commit(r).await
    }
    async fn snapshot(&self, id: &IndexId) -> s3search::Result<Snapshot> {
        self.inner.snapshot(id).await
    }
    async fn retired_lifecycle_view(&self, id: &IndexId) -> s3search::Result<LifecycleView> {
        self.inner.retired_lifecycle_view(id).await
    }
    async fn resource_retirement(
        &self,
        id: &IndexId,
    ) -> s3search::Result<Option<ResourceRetirement>> {
        self.inner.resource_retirement(id).await
    }
    async fn retire_resource(&self, id: &IndexId) -> s3search::Result<ResourceRetirement> {
        if self.first.swap(false, std::sync::atomic::Ordering::SeqCst) {
            if self.after_fence {
                self.inner.retire_resource(id).await?;
            }
            self.entered.add_permits(1);
            std::future::pending::<()>().await;
        }
        self.inner.retire_resource(id).await
    }
}
#[tokio::test]
async fn cancelled_delete_reserves_name_invalidates_pages_and_reconciles_before_reuse() {
    for after_fence in [false, true] {
        let m = Arc::new(BlockingRetirement {
            inner: MemoryMetadata::new(),
            entered: tokio::sync::Semaphore::new(0),
            first: std::sync::atomic::AtomicBool::new(true),
            after_fence,
        });
        let c = Arc::new(MemoryCatalog::new(m.clone()));
        c.create_bucket("tenant", "bucket").await.unwrap();
        let old = c
            .create_index("tenant", "bucket", "aaa", &schema())
            .await
            .unwrap();
        c.create_index("tenant", "bucket", "bbb", &schema())
            .await
            .unwrap();
        let token = c
            .list_indexes(
                "tenant",
                "bucket",
                ListRequest {
                    max_results: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap()
            .next_token
            .unwrap();
        let cc = c.clone();
        let id = old.id.clone();
        let task = tokio::spawn(async move {
            cc.guarded_delete_index("tenant", "bucket", "aaa", &id)
                .await
        });
        m.entered.acquire().await.unwrap().forget();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(
            matches!(
                c.get_index("tenant", "bucket", "aaa").await,
                Err(CatalogError::NotFound)
            ),
            "after_fence={after_fence}"
        );
        assert!(
            matches!(
                c.create_index("tenant", "bucket", "aaa", &schema()).await,
                Err(CatalogError::Conflict)
            ),
            "after_fence={after_fence}"
        );
        assert!(
            matches!(
                c.list_indexes(
                    "tenant",
                    "bucket",
                    ListRequest {
                        next_token: Some(&token),
                        ..Default::default()
                    }
                )
                .await,
                Err(CatalogError::StalePage)
            ),
            "after_fence={after_fence}"
        );
        // Other operations fill the receipt history while this deletion remains
        // reserved. The last reserved operation must still be able to reconcile.
        for _ in 0..s3search::catalog::MAX_MEMORY_RESOURCE_HISTORY - 1 {
            let r = c
                .create_index("tenant", "bucket", "temp", &schema())
                .await
                .unwrap();
            c.guarded_delete_index("tenant", "bucket", "temp", &r.id)
                .await
                .unwrap();
            c.complete_index_retirement("tenant", &r.id).await.unwrap();
        }
        let extra = c
            .create_index("tenant", "bucket", "extra", &schema())
            .await
            .unwrap();
        assert!(matches!(
            c.guarded_delete_index("tenant", "bucket", "extra", &extra.id)
                .await,
            Err(CatalogError::Capacity)
        ));
        c.guarded_delete_index("tenant", "bucket", "aaa", &old.id)
            .await
            .unwrap();
        let new = c
            .create_index("tenant", "bucket", "aaa", &schema())
            .await
            .unwrap();
        assert_ne!(new.id, old.id);
        c.guarded_delete_index("tenant", "bucket", "aaa", &old.id)
            .await
            .unwrap();
        assert_eq!(c.get_index("tenant", "bucket", "aaa").await.unwrap(), new);
    }
}

#[tokio::test]
async fn pending_cleanup_bound_backpressures_before_closure_and_completion_frees_capacity() {
    use s3search::catalog::MAX_RETIRED_PENDING;
    let m = Arc::new(MemoryMetadata::new());
    let c = MemoryCatalog::new(m.clone());
    c.create_bucket("tenant", "bucket").await.unwrap();
    let mut first = None;
    for n in 0..MAX_RETIRED_PENDING {
        let r = c
            .create_index("tenant", "bucket", &format!("idx{n:04}"), &schema())
            .await
            .unwrap();
        c.guarded_delete_index("tenant", "bucket", &r.name, &r.id)
            .await
            .unwrap();
        if first.is_none() {
            first = Some(r);
        }
    }
    let extra = c
        .create_index("tenant", "bucket", "extra", &schema())
        .await
        .unwrap();
    assert!(matches!(
        c.guarded_delete_index("tenant", "bucket", "extra", &extra.id)
            .await,
        Err(CatalogError::Capacity)
    ));
    assert_eq!(m.schema(&extra.id).await.unwrap(), schema());
    assert_eq!(
        c.get_index("tenant", "bucket", "extra").await.unwrap(),
        extra
    );
    let first = first.unwrap();
    c.guarded_delete_index("tenant", "bucket", &first.name, &first.id)
        .await
        .unwrap();
    c.complete_index_retirement("tenant", &first.id)
        .await
        .unwrap();
    c.guarded_delete_index("tenant", "bucket", "extra", &extra.id)
        .await
        .unwrap();
}
#[tokio::test]
async fn memory_receipt_history_bound_never_evicts_old_retry_identity() {
    use s3search::catalog::MAX_MEMORY_RESOURCE_HISTORY;
    let m = Arc::new(MemoryMetadata::new());
    let c = MemoryCatalog::new(m.clone());
    c.create_bucket("tenant", "bucket").await.unwrap();
    let mut first = None;
    for _ in 0..MAX_MEMORY_RESOURCE_HISTORY {
        let r = c
            .create_index("tenant", "bucket", "index", &schema())
            .await
            .unwrap();
        c.guarded_delete_index("tenant", "bucket", "index", &r.id)
            .await
            .unwrap();
        c.complete_index_retirement("tenant", &r.id).await.unwrap();
        if first.is_none() {
            first = Some(r);
        }
    }
    let replacement = c
        .create_index("tenant", "bucket", "index", &schema())
        .await
        .unwrap();
    assert!(matches!(
        c.guarded_delete_index("tenant", "bucket", "index", &replacement.id)
            .await,
        Err(CatalogError::Capacity)
    ));
    c.guarded_delete_index("tenant", "bucket", "index", &first.unwrap().id)
        .await
        .unwrap();
    assert_eq!(
        c.get_index("tenant", "bucket", "index").await.unwrap(),
        replacement
    );
}
