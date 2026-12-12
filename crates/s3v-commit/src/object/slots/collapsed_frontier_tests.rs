use super::*;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use sha2::{Digest, Sha256};

#[derive(Debug)]
struct FailPublicationStore {
    inner: Arc<InMemory>,
    fail_control_puts: AtomicBool,
}

impl std::fmt::Display for FailPublicationStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FailPublicationStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for FailPublicationStore {
    async fn put_opts(
        &self,
        l: &Path,
        p: PutPayload,
        o: PutOptions,
    ) -> object_store::Result<PutResult> {
        if self.fail_control_puts.load(Ordering::SeqCst)
            && (l.as_ref().contains("/slot-cuts/") || l.as_ref().contains("/slot-control/"))
        {
            return Err(object_store::Error::Generic {
                store: "FailPublicationStore",
                source: "injected rollup control failure".into(),
            });
        }
        self.inner.put_opts(l, p, o).await
    }
    async fn put_multipart_opts(
        &self,
        l: &Path,
        o: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(l, o).await
    }
    async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
        self.inner.get_opts(l, o).await
    }
    fn delete_stream(
        &self,
        locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locs)
    }
    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(p).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn batch_for(id: &IndexId, schema_version: u32, key: &str) -> (WalBatch, String) {
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version,
        request_id: uuid::Uuid::new_v4().to_string(),
        mutations: vec![Mutation::Delete {
            key: key.to_owned(),
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    (batch, digest)
}

#[tokio::test]
async fn collapsed_direct_wal_blocks_65th_unsealed_slot_on_rollup_failure_and_recovers() {
    let shared = Arc::new(FailPublicationStore {
        inner: Arc::new(InMemory::new()),
        fail_control_puts: AtomicBool::new(false),
    });
    let mut writer_runtime =
        SlotRuntime::new(shared.clone(), "collapsed_frontier_cap", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    // Even an adversarial interval above 32 must still respect the 64-slot reader horizon.
    writer_runtime.collapsed_rollup_interval = 64;

    let mut reader_runtime =
        SlotRuntime::new(shared.clone(), "collapsed_frontier_cap", None, false).unwrap();
    reader_runtime.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "collapsed-frontier".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();

    // Fail rollups so slots stay unsealed up to MAX_COLLAPSED_TAIL_PROBE (64).
    shared.fail_control_puts.store(true, Ordering::SeqCst);
    for i in 1..=MAX_COLLAPSED_TAIL_PROBE {
        let (batch, digest) = batch_for(&id, schema.version, &format!("k-{i:03}"));
        let token = writer_runtime
            .commit_slot_fresh(&id, &writer, &batch, &digest)
            .await
            .unwrap();
        assert_eq!(token.last_sequence, i as u64);
    }

    // Cold reader discovers every ACKed slot up to the 64-slot horizon.
    let cold_64 = reader_runtime.snapshot(&id).await.unwrap();
    assert_eq!(cold_64.cursor, MAX_COLLAPSED_TAIL_PROBE as u64);
    assert_eq!(cold_64.wal.len(), MAX_COLLAPSED_TAIL_PROBE);

    // Attempt #65 while rollup still fails: must reject before writing slot 65 or ACKing.
    let (batch65, digest65) = batch_for(&id, schema.version, "k-065");
    assert!(
        writer_runtime
            .commit_slot_fresh(&id, &writer, &batch65, &digest65)
            .await
            .is_err(),
        "65th unsealed slot must not be acknowledged past MAX_COLLAPSED_TAIL_PROBE"
    );
    let still_64 = reader_runtime.snapshot(&id).await.unwrap();
    assert_eq!(still_64.cursor, MAX_COLLAPSED_TAIL_PROBE as u64);

    // Once control writes recover, write #65 rolls up slots 1..=64 and seals cleanly.
    shared.fail_control_puts.store(false, Ordering::SeqCst);
    let token65 = writer_runtime
        .commit_slot_fresh(&id, &writer, &batch65, &digest65)
        .await
        .unwrap();
    assert_eq!(token65.last_sequence, 65);
    let recovered = reader_runtime.snapshot(&id).await.unwrap();
    assert_eq!(recovered.cursor, 65);
    assert_eq!(recovered.wal.len(), 65);
}

#[tokio::test]
async fn collapsed_tail_reader_rejects_unsealed_slot_beyond_64_slot_horizon_after_reload() {
    let shared = Arc::new(InMemory::new());
    let mut writer_runtime =
        SlotRuntime::new(shared.clone(), "collapsed_reader_bound", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 64;

    let mut reader_runtime =
        SlotRuntime::new(shared.clone(), "collapsed_reader_bound", None, false).unwrap();
    reader_runtime.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "collapsed-reader".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();
    let loaded = writer_runtime.load_writer(&id).await.unwrap();
    let attempt = SlotRuntime::current_attempt(&loaded).unwrap();

    // Plant 65 valid contiguous unsealed slots directly into the object store.
    let base_slot = loaded.selected.next_slot;
    let base_seq = loaded.selected.frontier.next_sequence;
    for offset in 0..=MAX_COLLAPSED_TAIL_PROBE {
        let slot_num = base_slot + offset as u64;
        let seq = base_seq + offset as u64;
        let (batch, digest) = batch_for(&id, schema.version, &format!("seed-{offset:03}"));
        let plan = SlotRuntime::build_collapsed_plan(
            &id,
            &schema,
            &attempt,
            slot_num,
            &batch.request_id,
            &digest,
            CommitToken {
                first_sequence: seq,
                last_sequence: seq,
            },
        );
        let prepared = writer_runtime
            .prepare_slot_data(&id, &schema, &plan, &batch, MAX_TAIL_BYTES)
            .await
            .unwrap();
        let _ = writer_runtime
            .blobs
            .create_prepared(prepared)
            .await
            .unwrap();
    }
    let _ = writer;

    let err = reader_runtime.snapshot(&id).await.unwrap_err();
    assert!(
        matches!(err, CommitError::Capacity(ref msg) if msg.contains("discovery horizon")),
        "reader must return retryable Capacity error instead of truncating 65th slot, got: {err:?}"
    );
}

#[tokio::test]
async fn collapsed_tail_wave_probe_early_terminates_without_waiting_for_blocked_suffix_probes() {
    use futures::future::pending;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use std::sync::OnceLock;

    #[derive(Debug)]
    struct BlockSuffixSlotStore {
        inner: Arc<InMemory>,
        blocked_suffix: OnceLock<String>,
        blocked_entered: tokio::sync::Notify,
    }

    impl std::fmt::Display for BlockSuffixSlotStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("BlockSuffixSlotStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for BlockSuffixSlotStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            if self
                .blocked_suffix
                .get()
                .is_some_and(|suffix| l.as_ref().ends_with(suffix))
            {
                self.blocked_entered.notify_waiters();
                pending::<()>().await;
            }
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    let shared = Arc::new(BlockSuffixSlotStore {
        inner: Arc::new(InMemory::new()),
        blocked_suffix: OnceLock::new(),
        blocked_entered: tokio::sync::Notify::new(),
    });
    let mut writer_runtime =
        SlotRuntime::new(shared.clone(), "wave_early_stop", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 16;

    let mut reader_runtime =
        SlotRuntime::new(shared.clone(), "wave_early_stop", None, false).unwrap();
    reader_runtime.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "early-stop".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let _writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();
    let loaded = writer_runtime.load_writer(&id).await.unwrap();
    let gap_slot = loaded.selected.next_slot;
    let suffix_key = layout::slot_key(&id, gap_slot + 1).unwrap();
    let suffix_name = suffix_key
        .rsplit('/')
        .next()
        .expect("slot file name")
        .to_owned();
    shared.blocked_suffix.set(suffix_name).unwrap();

    // First wave probes slots [gap_slot, gap_slot + 1, ...]; slot gap_slot is missing (gap),
    // while slot gap_slot + 1 hangs indefinitely. Snapshot must return immediately on the gap
    // instead of waiting for later probes in the wave.
    let snap = tokio::time::timeout(Duration::from_secs(2), reader_runtime.snapshot(&id))
        .await
        .expect("collapsed tail wave must early-terminate on first gap")
        .unwrap();
    assert_eq!(snap.cursor, 0);
    assert!(snap.wal.is_empty());
}
