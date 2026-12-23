use super::*;

#[tokio::test(start_paused = true)]
async fn sharded_write_escalates_partial_commit_capacity_to_unknown_outcome() {
    use crate::catalog::MemoryCatalog;
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::collections::HashSet;

    struct CapacityOnShardsMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        fail_shards: HashSet<String>,
        commit_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Metadata for CapacityOnShardsMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            self.commit_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_shards.contains(&request.id.index) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("partial-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert_for(key: String) -> Mutation {
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    enum Case {
        PartialCommit,
        AllFail,
        SingleShardFail,
    }

    for (name, case, expected_unknown, min_calls, max_calls) in [
        (
            "partial_commit_escalates_to_unknown",
            Case::PartialCommit,
            true,
            3,
            26,
        ),
        ("all_fail_preserves_capacity", Case::AllFail, false, 4, 50),
        (
            "single_shard_preserves_capacity",
            Case::SingleShardFail,
            false,
            2,
            25,
        ),
    ] {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs: Arc<dyn crate::storage::BlobStore> =
            Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
        let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
        let principal = Principal::local("tenant-partial".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        use crate::catalog::Catalog;
        catalog_store
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog_store
            .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let fail_shards: HashSet<String> = match case {
            Case::PartialCommit => [shards[1].index.clone()].into_iter().collect(),
            Case::AllFail => [shards[0].index.clone(), shards[1].index.clone()]
                .into_iter()
                .collect(),
            Case::SingleShardFail => [shards[0].index.clone()].into_iter().collect(),
        };
        let commit_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wrapped: Arc<dyn Metadata> = Arc::new(CapacityOnShardsMetadata {
            inner,
            fail_shards,
            commit_calls: commit_calls.clone(),
        });
        let engine = Arc::new(Engine::new(wrapped, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog_store,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-partial".into(),
                },
            )
            .unwrap(),
        );
        let muts = match case {
            Case::PartialCommit | Case::AllFail => {
                vec![
                    upsert_for(key_for_shard(0, 4)),
                    upsert_for(key_for_shard(1, 4)),
                ]
            }
            Case::SingleShardFail => vec![upsert_for(key_for_shard(0, 4))],
        };
        let err = super::write_mutations_sharded(
            &api,
            &principal,
            &record,
            "partial-write-1",
            muts,
            true,
            true,
        )
        .await
        .expect_err(name);
        if expected_unknown {
            assert!(
                matches!(err.error.as_ref(), Error::UnknownOutcome),
                "{name}: expected Error::UnknownOutcome, got {:?}",
                err.error
            );
        } else {
            assert!(
                matches!(err.error.as_ref(), Error::Capacity(_)),
                "{name}: expected Error::Capacity, got {:?}",
                err.error
            );
        }
        let calls = commit_calls.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            (min_calls..=max_calls).contains(&calls),
            "{name}: stream must drain bounded retry attempts within budget, got {calls} (expected {min_calls}..={max_calls})"
        );
    }
}

#[tokio::test]
async fn sharded_write_retries_transient_compaction_capacity_and_succeeds() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };

    struct TransientCutCapacityMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        flaky_shard: String,
        flaky_failures_left: std::sync::atomic::AtomicUsize,
        commit_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Metadata for TransientCutCapacityMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            self.commit_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if request.id.index == self.flaky_shard
                && self
                    .flaky_failures_left
                    .fetch_update(
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                        |n| n.checked_sub(1),
                    )
                    .is_ok()
            {
                return Err(Error::Capacity(s3v_commit::CUT_MEMBER_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("retry-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert_for(key: String) -> Mutation {
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-retry".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let commit_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let wrapped: Arc<dyn Metadata> = Arc::new(TransientCutCapacityMetadata {
        inner: inner.clone(),
        flaky_shard: shards[1].index.clone(),
        flaky_failures_left: std::sync::atomic::AtomicUsize::new(2),
        commit_calls: commit_calls.clone(),
    });
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-retry".into(),
            },
        )
        .unwrap(),
    );
    let key0 = key_for_shard(0, 4);
    let key1 = key_for_shard(1, 4);
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        "retry-write-1",
        vec![upsert_for(key0.clone()), upsert_for(key1.clone())],
        true,
        true,
    )
    .await
    .expect("transient cut member capacity must succeed via bounded shard retry");

    assert_eq!(commit_calls.load(std::sync::atomic::Ordering::SeqCst), 4);
    let s0 = inner.snapshot(&shards[0]).await.unwrap();
    let s1 = inner.snapshot(&shards[1]).await.unwrap();
    assert_eq!(s0.cursor, 1);
    assert_eq!(s1.cursor, 1);
}

#[tokio::test]
async fn sharded_write_unknown_outcome_takes_precedence_over_capacity_both_orders() {
    use crate::catalog::MemoryCatalog;
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };

    struct OrderedErrorMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        capacity_shard: String,
        unknown_shard: String,
        capacity_first: bool,
        first_done: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl Metadata for OrderedErrorMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            if request.id.index == self.capacity_shard {
                if !self.capacity_first {
                    self.first_done.notified().await;
                }
                if self.capacity_first {
                    self.first_done.notify_one();
                }
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            if request.id.index == self.unknown_shard {
                if self.capacity_first {
                    self.first_done.notified().await;
                }
                if !self.capacity_first {
                    self.first_done.notify_one();
                }
                return Err(Error::UnknownOutcome);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("order-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .unwrap()
    }

    for (label, capacity_first) in [
        ("capacity_then_unknown", true),
        ("unknown_then_capacity", false),
    ] {
        use crate::catalog::Catalog;
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs: Arc<dyn crate::storage::BlobStore> =
            Arc::new(crate::storage::ObjectStoreBlob::new(store));
        let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
        let principal = Principal::local("tenant-order".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        catalog_store
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog_store
            .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let wrapped: Arc<dyn Metadata> = Arc::new(OrderedErrorMetadata {
            inner,
            capacity_shard: shards[0].index.clone(),
            unknown_shard: shards[1].index.clone(),
            capacity_first,
            first_done: Arc::new(tokio::sync::Notify::new()),
        });
        let engine = Arc::new(Engine::new(wrapped, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog_store,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-order".into(),
                },
            )
            .unwrap(),
        );
        let muts = vec![
            Mutation::Upsert {
                document: Document {
                    key: key_for_shard(0, 4),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            Mutation::Upsert {
                document: Document {
                    key: key_for_shard(1, 4),
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let err = super::write_mutations_sharded(
            &api,
            &principal,
            &record,
            "order-write-1",
            muts,
            true,
            true,
        )
        .await
        .expect_err(label);
        assert!(
            matches!(err.error.as_ref(), Error::UnknownOutcome),
            "{label}: UnknownOutcome must take precedence regardless of order, got {:?}",
            err.error
        );
    }
}

#[tokio::test]
async fn sharded_write_receipt_partial_failure_retry_and_post_commit_capacity() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, ObjectRef, Snapshot,
        WriterToken,
    };
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use s3v_format::{ShardRouting, VirtualPartitionMap};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct ToggleShardCapacityMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        fail_shard: String,
        fail_enabled: Arc<AtomicBool>,
        shard0_index: String,
        shard0_commits: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Metadata for ToggleShardCapacityMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            if request.id.index == self.shard0_index {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            }
            if request.id.index == self.fail_shard && self.fail_enabled.load(Ordering::SeqCst) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    struct ReceiptFailOnceBlobStore {
        inner: Arc<ObjectStoreBlob>,
        fail_complete_cas: Arc<AtomicBool>,
        conflict_then_read_err: Arc<AtomicBool>,
        fail_next_receipt_read: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl BlobStore for ReceiptFailOnceBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
        async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
            if key.contains("/rebalance-idempotency/")
                && self.fail_next_receipt_read.swap(false, Ordering::SeqCst)
            {
                return Err(Error::Capacity("simulated verify read capacity".into()));
            }
            self.inner.read_cas_bytes(key).await
        }
        async fn cas_put_bytes(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<()> {
            if key.contains("/rebalance-idempotency/")
                && bytes
                    .windows(b"\"completed\":true".len())
                    .any(|w| w == b"\"completed\":true")
            {
                if self.conflict_then_read_err.swap(false, Ordering::SeqCst) {
                    self.fail_next_receipt_read.store(true, Ordering::SeqCst);
                    return Err(Error::GenerationConflict);
                }
                if self.fail_complete_cas.swap(false, Ordering::SeqCst) {
                    return Err(Error::Capacity("simulated receipt CAS capacity".into()));
                }
            }
            self.inner.cas_put_bytes(key, bytes, expected_etag).await
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let raw_blobs = Arc::new(ObjectStoreBlob::new(store));
    let fail_complete_cas = Arc::new(AtomicBool::new(false));
    let conflict_then_read_err = Arc::new(AtomicBool::new(false));
    let fail_next_receipt_read = Arc::new(AtomicBool::new(false));
    let blobs: Arc<dyn BlobStore> = Arc::new(ReceiptFailOnceBlobStore {
        inner: raw_blobs.clone(),
        fail_complete_cas: fail_complete_cas.clone(),
        conflict_then_read_err: conflict_then_read_err.clone(),
        fail_next_receipt_read: fail_next_receipt_read.clone(),
    });
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-receipt".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let mut record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    record.virtual_partition_map =
        Some(VirtualPartitionMap::uniform(4, 16, ShardRouting::HashTag).unwrap());
    let shards = record.effective_shards().to_vec();
    let fail_enabled = Arc::new(AtomicBool::new(true));
    let shard0_commits = Arc::new(AtomicUsize::new(0));
    let wrapped: Arc<dyn Metadata> = Arc::new(ToggleShardCapacityMetadata {
        inner,
        fail_shard: shards[1].index.clone(),
        fail_enabled: fail_enabled.clone(),
        shard0_index: shards[0].index.clone(),
        shard0_commits: shard0_commits.clone(),
    });
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-receipt".into(),
            },
        )
        .unwrap(),
    );

    let key0 = "s0__receipt-k0".to_owned();
    let key1 = "s1__receipt-k1".to_owned();
    assert_eq!(record.shard_for_key(&key0), 0);
    assert_eq!(record.shard_for_key(&key1), 1);
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key0,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key1,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let write_id = "receipt-partial-1";
    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );

    // 1. Partial failure (shard 0 commits, shard 1 returns Capacity) -> UnknownOutcome & receipt incomplete.
    let err1 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("partial failure must return UnknownOutcome");
    assert!(
        matches!(err1.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial failure, got {:?}",
        err1.error
    );
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);
    let (raw1, _) = raw_blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("incomplete receipt must persist");
    assert!(
        String::from_utf8(raw1.to_vec())
            .unwrap()
            .contains("\"completed\":false"),
        "partial failure must leave receipt incomplete"
    );

    // 2. Retry skips shard 0, commits shard 1, and post-commit receipt CAS Capacity -> UnknownOutcome (not 429).
    fail_enabled.store(false, Ordering::SeqCst);
    fail_complete_cas.store(true, Ordering::SeqCst);
    let err2 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("post-commit receipt CAS Capacity must return UnknownOutcome");
    assert!(
        matches!(err2.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on post-commit receipt Capacity, got {:?}",
        err2.error
    );
    assert_eq!(
        shard0_commits.load(Ordering::SeqCst),
        1,
        "retry must skip already-committed shard 0 chunk"
    );

    // 2b. GenerationConflict followed by verify-read Capacity must also return UnknownOutcome.
    conflict_then_read_err.store(true, Ordering::SeqCst);
    let err2b = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("GenerationConflict verify-read Capacity must return UnknownOutcome");
    assert!(
        matches!(err2b.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on verify-read Capacity, got {:?}",
        err2b.error
    );
    assert!(!fail_next_receipt_read.load(Ordering::SeqCst));
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);

    // 3. Final retry completes receipt idempotently without re-committing shard 0.
    super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
        .await
        .expect("final retry must complete receipt");
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);
    let (raw3, _) = raw_blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("completed receipt must exist");
    assert!(
        String::from_utf8(raw3.to_vec())
            .unwrap()
            .contains("\"completed\":true"),
        "final retry must mark receipt completed"
    );
}

#[tokio::test]
async fn sharded_write_preflight_conflict_blocks_sibling_group_commit_publication() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct PreflightGateMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        fail_shard1_capacity: AtomicBool,
        fail_shard1_gen_conflict: AtomicBool,
        gate_shard0_lookup: AtomicBool,
        notify_shard1_lookup: AtomicBool,
        shard0_lookup_entered: Arc<tokio::sync::Notify>,
        shard1_lookup_done: Arc<tokio::sync::Notify>,
        release_shard0_lookup: Arc<tokio::sync::Notify>,
        shard0_commits: AtomicUsize,
        shard1_commits: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for PreflightGateMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn lookup_before_append(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            if id.index == self.shard0 && self.gate_shard0_lookup.swap(false, Ordering::SeqCst) {
                self.shard0_lookup_entered.notify_one();
                self.release_shard0_lookup.notified().await;
            }
            let result = self.inner.lookup_request(id, request_id, digest).await;
            if id.index == self.shard1 && self.notify_shard1_lookup.swap(false, Ordering::SeqCst) {
                self.shard1_lookup_done.notify_one();
            }
            result
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard1 {
                if self.fail_shard1_capacity.load(Ordering::SeqCst) {
                    return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
                }
                if self.fail_shard1_gen_conflict.load(Ordering::SeqCst) {
                    return Err(Error::GenerationConflict);
                }
                self.shard1_commits.fetch_add(1, Ordering::SeqCst);
            } else if request.id.index == self.shard0 {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("preflight-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert(key: String, vec: [f32; 4], tag: &str) -> Mutation {
        let mut metadata = BTreeMap::new();
        metadata.insert("tag".into(), serde_json::json!(tag));
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec.to_vec(),
                metadata,
                text: None,
            },
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-preflight".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(PreflightGateMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        fail_shard1_capacity: AtomicBool::new(true),
        fail_shard1_gen_conflict: AtomicBool::new(false),
        gate_shard0_lookup: AtomicBool::new(false),
        notify_shard1_lookup: AtomicBool::new(false),
        shard0_lookup_entered: Arc::new(tokio::sync::Notify::new()),
        shard1_lookup_done: Arc::new(tokio::sync::Notify::new()),
        release_shard0_lookup: Arc::new(tokio::sync::Notify::new()),
        shard0_commits: AtomicUsize::new(0),
        shard1_commits: AtomicUsize::new(0),
    });
    let wrapped: Arc<dyn Metadata> = meta.clone();
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-preflight".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
    );
    let k0 = key_for_shard(0, 4);
    let k1 = key_for_shard(1, 4);
    let orig_muts = vec![
        upsert(k0.clone(), [1.0, 0.0, 0.0, 0.0], "orig"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "orig"),
    ];
    let write_id = "preflight-conflict-req";

    // Step A: Partial commit where shard 0 commits and shard 1 fails with Capacity -> UnknownOutcome.
    let err_a = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("partial commit must fail with UnknownOutcome");
    assert!(
        matches!(err_a.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial commit, got {:?}",
        err_a.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Delete the logical receipt written by Step A so Step B specifically exercises the
    // receipt-absent pre-1.5.59 preflight conflict barrier.
    use object_store::ObjectStoreExt;
    let receipt_path = object_store::path::Path::from(format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    ));
    store.delete(&receipt_path).await.unwrap();

    // Step B: Deterministic gate holding shard 0's conflict lookup until shard 1's lookup finishes.
    meta.fail_shard1_capacity.store(false, Ordering::SeqCst);
    meta.gate_shard0_lookup.store(true, Ordering::SeqCst);
    meta.notify_shard1_lookup.store(true, Ordering::SeqCst);
    let s0_entered = meta.shard0_lookup_entered.notified();
    let s1_done = meta.shard1_lookup_done.notified();
    let api_c = api.clone();
    let principal_c = principal.clone();
    let record_c = record.clone();
    let tampered_muts = vec![
        upsert(k0.clone(), [0.6, 0.8, 0.0, 0.0], "tampered"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "orig"),
    ];
    let conflict_task = tokio::spawn(async move {
        super::write_mutations_sharded(
            &api_c,
            &principal_c,
            &record_c,
            write_id,
            tampered_muts,
            false,
            true,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), s0_entered)
        .await
        .expect("shard 0 lookup must enter");
    tokio::time::timeout(Duration::from_secs(5), s1_done)
        .await
        .expect("shard 1 lookup must finish");
    assert_eq!(
        meta.shard1_commits.load(Ordering::SeqCst),
        0,
        "shard 1 must not enter publication while shard 0 preflight is still running"
    );
    meta.release_shard0_lookup.notify_one();
    let err_b = tokio::time::timeout(Duration::from_secs(5), conflict_task)
        .await
        .expect("conflict task must finish")
        .expect("conflict task must not panic")
        .expect_err("conflicting retry must fail closed");
    assert!(
        matches!(err_b.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err_b.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Verify shard 0 still holds original doc and shard 1 is empty.
    let s0_snap = meta.snapshot(&shards[0]).await.unwrap();
    let s0_page = api
        .engine
        .read_vector_page(&principal, &shards[0], &s0_snap, "", 16)
        .await
        .unwrap();
    let s0_docs = s0_page.documents();
    assert_eq!(s0_docs.len(), 1);
    assert_eq!(s0_docs[0].document.key, k0);
    assert_eq!(s0_docs[0].document.vector, vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        s0_docs[0].document.metadata["tag"],
        serde_json::json!("orig")
    );
    let s1_snap = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap, "", 16)
        .await
        .unwrap();
    assert!(s1_page.documents().is_empty(), "shard 1 must remain empty");

    // Step C: Retry original payload with shard 1 failing with Capacity -> preflight skips shard 0
    // and populates already_committed_keys so shard 1's failure returns UnknownOutcome.
    meta.fail_shard1_capacity.store(true, Ordering::SeqCst);
    let err_c = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("retry with shard 0 already committed must escalate shard 1 failure");
    assert!(
        matches!(err_c.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on retry Capacity, got {:?}",
        err_c.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Step C2: Retry original payload with shard 1 failing with GenerationConflict -> must also
    // escalate to UnknownOutcome (not short-circuit or surface retryable conflict).
    meta.fail_shard1_capacity.store(false, Ordering::SeqCst);
    meta.fail_shard1_gen_conflict.store(true, Ordering::SeqCst);
    let err_c2 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("retry with shard 1 GenerationConflict must escalate to UnknownOutcome");
    assert!(
        matches!(err_c2.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on retry GenerationConflict, got {:?}",
        err_c2.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Step D: Retry original payload with shard 1 healthy -> commits shard 1 only.
    meta.fail_shard1_gen_conflict.store(false, Ordering::SeqCst);
    super::write_mutations_sharded(&api, &principal, &record, write_id, orig_muts, false, true)
        .await
        .expect("idempotent retry must succeed");
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 1);
    let s1_snap_after = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page_after = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap_after, "", 16)
        .await
        .unwrap();
    let s1_docs_after = s1_page_after.documents();
    assert_eq!(s1_docs_after.len(), 1);
    assert_eq!(s1_docs_after[0].document.key, k1);
    assert_eq!(s1_docs_after[0].document.vector, vec![0.0, 1.0, 0.0, 0.0]);
}

#[tokio::test]
async fn sharded_write_partial_commit_generation_conflict_escalates_to_unknown_outcome() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct GenConflictOnShard1Metadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard1: String,
        commit_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for GenConflictOnShard1Metadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            self.commit_calls.fetch_add(1, Ordering::SeqCst);
            if request.id.index == self.shard1 {
                return Err(Error::GenerationConflict);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("genc-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-genc".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(GenConflictOnShard1Metadata {
        inner,
        shard1: shards[1].index.clone(),
        commit_calls: AtomicUsize::new(0),
    });
    let wrapped: Arc<dyn Metadata> = meta.clone();
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-genc".into(),
            },
        )
        .unwrap(),
    );
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(0, 4),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(1, 4),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let err =
        super::write_mutations_sharded(&api, &principal, &record, "genc-write-1", muts, true, true)
            .await
            .expect_err("partial commit with GenerationConflict must return UnknownOutcome");
    assert!(
        matches!(err.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial GenerationConflict, got {:?}",
        err.error
    );
    assert_eq!(
        meta.commit_calls.load(Ordering::SeqCst),
        2,
        "stream must drain both shard writes"
    );
}

#[tokio::test]
async fn sharded_write_concurrent_conflicting_requests_never_publish_mixed_shards() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, ObjectRef, Snapshot,
        WriterToken,
    };
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct BarrierReceiptBlobStore {
        inner: ObjectStoreBlob,
        receipt_reads: AtomicUsize,
        gen_conflicts: AtomicUsize,
        initial_barrier: Arc<tokio::sync::Barrier>,
        pre_cas_barrier: Arc<tokio::sync::Barrier>,
    }

    #[async_trait::async_trait]
    impl BlobStore for BarrierReceiptBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
        async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
            let res = self.inner.read_cas_bytes(key).await;
            if key.contains("/rebalance-idempotency/") {
                let hit = self.receipt_reads.fetch_add(1, Ordering::SeqCst);
                // Synchronize both read pairs independently so both initial reads (0, 1) finish
                // before either pre-CAS read (2, 3), guaranteeing both callers observe None right
                // before racing If-None-Match CAS creation.
                if hit == 0 || hit == 1 {
                    assert!(
                        res.as_ref().is_ok_and(|v| v.is_none()),
                        "initial receipt read must observe absent receipt before barrier"
                    );
                    self.initial_barrier.wait().await;
                } else if hit == 2 || hit == 3 {
                    assert!(
                        res.as_ref().is_ok_and(|v| v.is_none()),
                        "pre-CAS read must observe absent receipt before barrier"
                    );
                    self.pre_cas_barrier.wait().await;
                }
            }
            res
        }
        async fn cas_put_bytes(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<()> {
            let res = self.inner.cas_put_bytes(key, bytes, expected_etag).await;
            if key.contains("/rebalance-idempotency/")
                && expected_etag.is_none()
                && matches!(res, Err(Error::GenerationConflict))
            {
                self.gen_conflicts.fetch_add(1, Ordering::SeqCst);
            }
            res
        }
    }

    struct CountingCommitMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        shard0_commits: AtomicUsize,
        shard1_commits: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for CountingCommitMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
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
            if request.id.index == self.shard0 {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            } else if request.id.index == self.shard1 {
                self.shard1_commits.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("concurrent-conflict-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert(key: String, vec: [f32; 4], tag: &str) -> Mutation {
        let mut metadata = BTreeMap::new();
        metadata.insert("tag".into(), serde_json::json!(tag));
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec.to_vec(),
                metadata,
                text: None,
            },
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let receipt_store = Arc::new(BarrierReceiptBlobStore {
        inner: ObjectStoreBlob::new(store),
        receipt_reads: AtomicUsize::new(0),
        gen_conflicts: AtomicUsize::new(0),
        initial_barrier: Arc::new(tokio::sync::Barrier::new(2)),
        pre_cas_barrier: Arc::new(tokio::sync::Barrier::new(2)),
    });
    let blobs: Arc<dyn BlobStore> = receipt_store.clone();
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-concurrent-conflict".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    assert!(record.virtual_partition_map.is_none());
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(CountingCommitMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        shard0_commits: AtomicUsize::new(0),
        shard1_commits: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(meta.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-concurrent-conflict".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
    );
    let k0 = key_for_shard(0, 4);
    let k1 = key_for_shard(1, 4);
    let write_id = "concurrent-conflict-req";
    let muts_a = vec![
        upsert(k0.clone(), [1.0, 0.0, 0.0, 0.0], "A"),
        upsert(k1.clone(), [1.0, 0.0, 0.0, 0.0], "A"),
    ];
    let muts_b = vec![
        upsert(k0.clone(), [0.0, 1.0, 0.0, 0.0], "B"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "B"),
    ];
    let (res_a, res_b) = tokio::join!(
        tokio::time::timeout(
            Duration::from_secs(5),
            super::write_mutations_sharded(
                &api, &principal, &record, write_id, muts_a, false, true
            ),
        ),
        tokio::time::timeout(
            Duration::from_secs(5),
            super::write_mutations_sharded(
                &api, &principal, &record, write_id, muts_b, false, true
            ),
        ),
    );
    let res_a = res_a.expect("request A must finish");
    let res_b = res_b.expect("request B must finish");
    let winner_tag = match (&res_a, &res_b) {
        (Ok(_), Err(err)) => {
            assert!(
                matches!(err.error.as_ref(), Error::IdempotencyConflict),
                "expected IdempotencyConflict for B, got {:?}",
                err.error
            );
            "A"
        }
        (Err(err), Ok(_)) => {
            assert!(
                matches!(err.error.as_ref(), Error::IdempotencyConflict),
                "expected IdempotencyConflict for A, got {:?}",
                err.error
            );
            "B"
        }
        other => panic!("expected exactly one Ok and one IdempotencyConflict, got {other:?}"),
    };
    assert_eq!(
        receipt_store.gen_conflicts.load(Ordering::SeqCst),
        1,
        "exactly one conditional receipt creation must lose with GenerationConflict"
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 1);
    let s0_snap = meta.snapshot(&shards[0]).await.unwrap();
    let s0_page = api
        .engine
        .read_vector_page(&principal, &shards[0], &s0_snap, "", 16)
        .await
        .unwrap();
    let s1_snap = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap, "", 16)
        .await
        .unwrap();
    assert_eq!(s0_page.documents().len(), 1);
    assert_eq!(s1_page.documents().len(), 1);
    assert_eq!(
        s0_page.documents()[0].document.metadata["tag"],
        serde_json::json!(winner_tag)
    );
    assert_eq!(
        s1_page.documents()[0].document.metadata["tag"],
        serde_json::json!(winner_tag)
    );
}

#[tokio::test]
async fn sharded_write_preflight_partial_commit_error_escalates_to_unknown_outcome() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct PreflightErrMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        fail_shard1_lookup_capacity: AtomicBool,
        fail_shard0_lookup_conflict: AtomicBool,
    }

    #[async_trait::async_trait]
    impl Metadata for PreflightErrMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn lookup_before_append(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            if id.index == self.shard0 && self.fail_shard0_lookup_conflict.load(Ordering::SeqCst) {
                return Err(Error::IdempotencyConflict);
            }
            if id.index == self.shard1 && self.fail_shard1_lookup_capacity.load(Ordering::SeqCst) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard1 {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("preflight-err-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-preflight-err".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(PreflightErrMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        fail_shard1_lookup_capacity: AtomicBool::new(false),
        fail_shard0_lookup_conflict: AtomicBool::new(false),
    });
    let engine = Arc::new(Engine::new(meta.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-preflight-err".into(),
            },
        )
        .unwrap(),
    );
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(0, 4),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(1, 4),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let write_id = "preflight-err-req";
    let err_initial = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("initial partial commit must fail");
    assert!(matches!(err_initial.error.as_ref(), Error::UnknownOutcome));

    // (a) shard 0 already committed (Ok(true)) + shard 1 preflight Capacity -> UnknownOutcome.
    meta.fail_shard1_lookup_capacity
        .store(true, Ordering::SeqCst);
    let err_a = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("preflight Capacity alongside committed shard must escalate");
    assert!(
        matches!(err_a.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome, got {:?}",
        err_a.error
    );

    // (b) shard 0 IdempotencyConflict + shard 1 preflight Capacity -> IdempotencyConflict wins.
    meta.fail_shard0_lookup_conflict
        .store(true, Ordering::SeqCst);
    let err_b =
        super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
            .await
            .expect_err("IdempotencyConflict must take precedence over Capacity");
    assert!(
        matches!(err_b.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err_b.error
    );
}

#[tokio::test]
async fn sharded_write_single_chunk_conflict_does_not_poison_legacy_receipt() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric};
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use object_store::ObjectStoreExt;

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-legacy-single".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let engine = Arc::new(Engine::new(inner, blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-legacy-single".into(),
            },
        )
        .unwrap(),
    );
    let write_id = "legacy-single-req";
    let orig = vec![Mutation::Upsert {
        document: Document {
            key: "single-k".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    let tampered = vec![Mutation::Upsert {
        document: Document {
            key: "single-k".into(),
            vector: vec![0.0, 1.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    // Simulate a pre-1.5.59 single-chunk commit (shard receipt present, no logical receipt).
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig.clone(),
        false,
        true,
    )
    .await
    .expect("initial single-chunk write must succeed");
    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );
    store
        .delete(&object_store::path::Path::from(receipt_key.as_str()))
        .await
        .unwrap();

    // Conflicting retry B must fail closed without creating a logical receipt for B.
    let err =
        super::write_mutations_sharded(&api, &principal, &record, write_id, tampered, false, true)
            .await
            .expect_err("conflicting single-chunk retry must fail");
    assert!(
        matches!(err.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err.error
    );
    assert!(
        blobs.read_cas_bytes(&receipt_key).await.unwrap().is_none(),
        "conflicting retry must not poison absent legacy logical receipt"
    );

    // Legitimate replay of A must still succeed and record the completed receipt.
    super::write_mutations_sharded(&api, &principal, &record, write_id, orig, false, true)
        .await
        .expect("original single-chunk replay must succeed");
    let (raw, _) = blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("completed receipt must be recorded after replay");
    assert!(
        String::from_utf8(raw.to_vec())
            .unwrap()
            .contains("\"completed\":true")
    );
}

#[tokio::test]
async fn post_commit_receipt_generation_conflict_reuses_conflict_read_etag() {
    use crate::catalog::MemoryCatalog;
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric};
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use s3v_catalog::Catalog;
    use s3v_format::sharding::{ShardRouting, VirtualPartitionMap};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct ConflictCountBlobStore {
        inner: Arc<ObjectStoreBlob>,
        receipt_reads_during_complete: AtomicUsize,
        counting: AtomicBool,
        conflict_once: AtomicBool,
    }

    #[async_trait::async_trait]
    impl BlobStore for ConflictCountBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<crate::model::ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &crate::model::ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
        async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
            if key.contains("/rebalance-idempotency/") && self.counting.load(Ordering::SeqCst) {
                self.receipt_reads_during_complete
                    .fetch_add(1, Ordering::SeqCst);
            }
            self.inner.read_cas_bytes(key).await
        }
        async fn cas_put_bytes(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<()> {
            if key.contains("/rebalance-idempotency/")
                && bytes
                    .windows(b"\"completed\":true".len())
                    .any(|w| w == b"\"completed\":true")
                && self.conflict_once.swap(false, Ordering::SeqCst)
            {
                // Simulate a peer updating the still-incomplete receipt right before our CAS.
                let cur = self.inner.read_cas_bytes(key).await?.unwrap();
                self.inner
                    .cas_put_bytes(key, cur.0, cur.1.as_deref())
                    .await?;
                self.counting.store(true, Ordering::SeqCst);
                return Err(Error::GenerationConflict);
            }
            self.inner.cas_put_bytes(key, bytes, expected_etag).await
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let raw_blobs = Arc::new(ObjectStoreBlob::new(store));
    let counting_blobs = Arc::new(ConflictCountBlobStore {
        inner: raw_blobs.clone(),
        receipt_reads_during_complete: AtomicUsize::new(0),
        counting: AtomicBool::new(false),
        conflict_once: AtomicBool::new(true),
    });
    let blobs: Arc<dyn BlobStore> = counting_blobs.clone();
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(metadata.clone()));
    let principal = Principal::local("tenant-conflict-reuse".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let mut record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    record.virtual_partition_map =
        Some(VirtualPartitionMap::uniform(4, 16, ShardRouting::HashTag).unwrap());
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-conflict-reuse".into(),
            },
        )
        .unwrap(),
    );
    let key0 = "s0__receipt-k0".to_owned();
    let key1 = "s1__receipt-k1".to_owned();
    assert_ne!(record.shard_for_key(&key0), record.shard_for_key(&key1));
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key0,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key1,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        },
    ];
    let write_id = "req-conflict-reuse-1";
    super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
        .await
        .expect("completion CAS retry must succeed by reusing the conflict-read ETag");
    assert_eq!(
        counting_blobs
            .receipt_reads_during_complete
            .load(Ordering::SeqCst),
        1,
        "after GenerationConflict, retry must reuse the conflict read instead of issuing a second back-to-back GET"
    );
}
