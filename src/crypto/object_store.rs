//! Object-core adapters. Encryption and metrics implementations remain in root.
use super::{EnvelopeCodec, KeyContext};
use crate::Error;
use async_trait::async_trait;
use bytes::Bytes;
use s3v_format::layout::ScopedContext;
use s3v_objstore::{CipherIdentity, Error as ObjectError, ObjectCipher, Result as ObjectResult};

fn key_context(context: &ScopedContext) -> KeyContext {
    KeyContext {
        index: context.index.clone(),
        object_key: context.object_key.clone(),
    }
}

fn cipher(error: Error) -> ObjectError {
    match error {
        Error::Capacity(message) => ObjectError::Capacity(message),
        Error::Dependency(message) => ObjectError::Dependency(message),
        Error::ObjectStorage { category, source } => {
            ObjectError::ObjectStorage { category, source }
        }
        error => ObjectError::Cipher(Box::new(error)),
    }
}

#[async_trait]
impl ObjectCipher for EnvelopeCodec {
    async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> ObjectResult<Bytes> {
        EnvelopeCodec::encrypt(self, &key_context(context), plaintext)
            .await
            .map_err(cipher)
    }

    async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> ObjectResult<Bytes> {
        EnvelopeCodec::decrypt_bytes(self, &key_context(context), encoded)
            .await
            .map_err(cipher)
    }

    async fn decrypt_ranges(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        expected_bytes: u64,
        ranges: &[std::ops::Range<u64>],
    ) -> ObjectResult<Option<Vec<Bytes>>> {
        let mut usize_ranges = Vec::with_capacity(ranges.len());
        for range in ranges {
            let start = usize::try_from(range.start)
                .map_err(|_| cipher(Error::Corrupt("plaintext range offset overflow".into())))?;
            let end = usize::try_from(range.end)
                .map_err(|_| cipher(Error::Corrupt("plaintext range offset overflow".into())))?;
            usize_ranges.push(start..end);
        }
        let target = super::VerifiedRangeTarget {
            expected_bytes,
            expected_header_sha256: None,
        };
        EnvelopeCodec::open_plaintext_ranges_verified(
            self,
            context,
            store,
            path,
            &target,
            &usize_ranges,
        )
        .await
        .map(Some)
        .map_err(cipher)
    }

    fn evict_tenant(&self, tenant: &str) {
        let _ = EnvelopeCodec::evict_tenant(self, tenant);
    }

    fn inspect(encoded: &[u8]) -> ObjectResult<CipherIdentity> {
        super::inspect_envelope(encoded)
            .map(|info| CipherIdentity {
                index: info.index,
                object_key: info.object_key,
            })
            .map_err(cipher)
    }
}

impl s3v_objstore::StorageObserver for crate::metrics::Metrics {
    fn observe_checkpoint_upload(&self, bytes: u64) {
        crate::metrics::Metrics::observe_checkpoint_upload(self, bytes);
    }

    fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64) {
        crate::metrics::Metrics::observe_checkpoint_storage_read(self, source, bytes);
    }

    fn observe_checkpoint_disk_cache(&self, operation: &'static str, outcome: &'static str) {
        crate::metrics::Metrics::observe_checkpoint_disk_cache(self, operation, outcome);
    }

    fn set_checkpoint_disk_cache_gauge(&self, kind: &'static str, value: u64) {
        crate::metrics::Metrics::set_checkpoint_disk_cache_gauge(self, kind, value);
    }

    fn observe_immutable_hedge(&self, outcome: s3v_objstore::HedgeOutcome) {
        crate::metrics::Metrics::observe_immutable_hedge(self, outcome);
    }
}

/// Preserve root errors and exact provider/key-manager sources across the crate boundary.
impl From<ObjectError> for Error {
    fn from(error: ObjectError) -> Self {
        match error {
            ObjectError::Invalid(message) => Self::Invalid(message),
            ObjectError::Unauthorized => Self::Unauthorized,
            ObjectError::Capacity(message) => Self::Capacity(message),
            ObjectError::Corrupt(message) => Self::Corrupt(message),
            ObjectError::Dependency(message) => Self::Dependency(message),
            ObjectError::IdempotencyConflict => Self::IdempotencyConflict,
            ObjectError::UnknownOutcome => Self::UnknownOutcome,
            ObjectError::ObjectStorage { category, source } => {
                Self::ObjectStorage { category, source }
            }
            ObjectError::Cipher(source) => match source.downcast::<Error>() {
                Ok(source) => *source,
                Err(_) => Self::Dependency("object cipher operation failed".into()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        crypto::{LocalKeyManager, SecretKey},
        model::{CommitToken, Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation},
    };
    use object_store::memory::InMemory;
    use s3v_commit::{CommitError, ObjectMetadata};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use tokio::sync::Semaphore;

    #[derive(Clone, Copy, Debug)]
    enum CutFailure {
        Capacity,
        CapacityAfterWait,
        Dependency,
        ObjectStorage,
    }

    struct CutFailureCipher {
        codec: EnvelopeCodec,
        cpu: Arc<Semaphore>,
        failure: CutFailure,
        armed: AtomicBool,
    }

    #[async_trait]
    impl ObjectCipher for CutFailureCipher {
        async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> ObjectResult<Bytes> {
            // The append writes and verifies its immutable data slot before
            // trying to prepare the sealed cut.
            if !context.object_key.contains("/slot-cuts/")
                || !self.armed.swap(false, Ordering::SeqCst)
            {
                return ObjectCipher::encrypt(&self.codec, context, plaintext).await;
            }
            match self.failure {
                CutFailure::Capacity | CutFailure::CapacityAfterWait => {
                    let _permit = self.cpu.clone().try_acquire_owned().unwrap();
                    ObjectCipher::encrypt(&self.codec, context, plaintext).await
                }
                CutFailure::Dependency => Err(cipher(Error::Dependency(
                    "key manager deadline exceeded".into(),
                ))),
                CutFailure::ObjectStorage => Err(cipher(Error::ObjectStorage {
                    category: "synthetic key store",
                    source: object_store::Error::Generic {
                        store: "synthetic key store",
                        source: std::io::Error::other("injected transport error").into(),
                    },
                })),
            }
        }

        async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> ObjectResult<Bytes> {
            ObjectCipher::decrypt(&self.codec, context, encoded).await
        }

        fn inspect(encoded: &[u8]) -> ObjectResult<CipherIdentity> {
            <EnvelopeCodec as ObjectCipher>::inspect(encoded)
        }
    }

    async fn post_slot_failure_reconciles_the_original_request(failure: CutFailure) {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "key".into(), SecretKey::new([9; 32])).unwrap(),
        );
        let wait = match failure {
            CutFailure::CapacityAfterWait => std::time::Duration::from_millis(10),
            _ => std::time::Duration::ZERO,
        };
        let cipher = Arc::new(CutFailureCipher {
            codec: EnvelopeCodec::with_cpu_budget(keys, cpu.clone()).with_encryption_cpu_wait(wait),
            cpu,
            failure,
            armed: AtomicBool::new(false),
        });
        let metadata = ObjectMetadata::new(
            Arc::new(InMemory::new()),
            "crypto-capacity",
            Some(cipher.clone()),
        )
        .unwrap();
        metadata.create_index(&id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();
        let batch = |request: &str| {
            s3v_ingest::prepare_batch(
                &id,
                &schema,
                request,
                vec![Mutation::Upsert {
                    document: Document {
                        key: request.into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .unwrap()
            .into_parts()
        };
        let (first, _, digest) = batch("first");
        cipher.armed.store(true, Ordering::SeqCst);
        let interrupted = metadata.commit_slot(&id, &writer, &first, &digest).await;
        assert!(
            matches!(interrupted, Err(CommitError::UnknownOutcome)),
            "{failure:?}: {interrupted:?}"
        );
        assert!(!cipher.armed.load(Ordering::SeqCst));
        assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 0);
        assert_eq!(
            metadata
                .lookup_request(&id, "first", &digest)
                .await
                .unwrap(),
            None
        );

        let (next, _, next_digest) = batch("next");
        let next = metadata
            .commit_slot(&id, &writer, &next, &next_digest)
            .await
            .unwrap();
        assert_eq!((next.first_sequence, next.last_sequence), (2, 2));
        let replay = metadata
            .commit_slot(&id, &writer, &first, &digest)
            .await
            .unwrap();
        assert_eq!((replay.first_sequence, replay.last_sequence), (1, 1));
        let recovered = metadata.snapshot(&id).await.unwrap();
        assert_eq!(recovered.cursor, 2);
        assert_eq!(recovered.wal.len(), 2);
        assert_eq!(recovered.wal[0].request_id, "first");
        assert_eq!(recovered.wal[1].request_id, "next");
    }

    #[tokio::test]
    async fn post_slot_cipher_failures_reconcile_the_original_request() {
        for failure in [
            CutFailure::Capacity,
            CutFailure::CapacityAfterWait,
            CutFailure::Dependency,
            CutFailure::ObjectStorage,
        ] {
            post_slot_failure_reconciles_the_original_request(failure).await;
        }
    }

    #[tokio::test]
    async fn grouped_32_members_commit_cleanly_under_default_envelope_codec_budget() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "key".into(), SecretKey::new([7; 32])).unwrap(),
        );
        // Uses EnvelopeCodec::new defaults (ENVELOPE_CPU_CONCURRENCY = 4,
        // operations = 16, encryption_cpu_wait = Duration::ZERO).
        let codec: Arc<dyn ObjectCipher> = Arc::new(EnvelopeCodec::new(keys));
        let metadata =
            ObjectMetadata::new(Arc::new(InMemory::new()), "grouped-32-crypto", Some(codec))
                .unwrap()
                .with_create_first_publication(true);
        metadata.create_index(&id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();

        let member_batches: Vec<(String, s3v_proto::model::WalBatch, String)> = (0..32)
            .map(|i| {
                let request_id = uuid::Uuid::new_v4().to_string();
                let (batch, _, digest) = s3v_ingest::prepare_batch(
                    &id,
                    &schema,
                    &request_id,
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{i}"),
                            vector: vec![i as f32, 1.0],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .unwrap()
                .into_parts();
                (request_id, batch, digest)
            })
            .collect();
        let group_id = format!("g4_{}", uuid::Uuid::new_v4());
        let group_mutations: Vec<Mutation> = member_batches
            .iter()
            .flat_map(|(_, batch, _)| batch.mutations.iter().cloned())
            .collect();
        let (group_batch, _, group_digest) =
            s3v_ingest::prepare_batch(&id, &schema, &group_id, group_mutations)
                .unwrap()
                .into_parts();
        let members: Vec<(&str, usize)> = member_batches
            .iter()
            .map(|(request_id, batch, _)| (request_id.as_str(), batch.mutations.len()))
            .collect();

        let token = metadata
            .commit_grouped_manifest_slot(&id, &writer, &group_batch, &group_digest, &members)
            .await
            .expect("32-member g4_ slot commit must not hit encryption CPU capacity");
        assert_eq!((token.first_sequence, token.last_sequence), (1, 32));

        for (i, (request_id, _, digest)) in member_batches.iter().enumerate() {
            let expected_seq = (i + 1) as u64;
            assert_eq!(
                metadata
                    .lookup_request(&id, request_id, digest)
                    .await
                    .unwrap(),
                Some(CommitToken {
                    first_sequence: expected_seq,
                    last_sequence: expected_seq,
                })
            );
        }
    }

    #[derive(Debug)]
    struct RangeCountingStore {
        inner: Arc<InMemory>,
        get_calls: std::sync::atomic::AtomicUsize,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        bytes_read: std::sync::atomic::AtomicUsize,
    }

    impl RangeCountingStore {
        fn new(inner: Arc<InMemory>) -> Self {
            Self {
                inner,
                get_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                bytes_read: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn reset_counts(&self) {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_calls.store(0, SeqCst);
            self.get_ranges_calls.store(0, SeqCst);
            self.bytes_read.store(0, SeqCst);
        }
    }

    impl std::fmt::Display for RangeCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RangeCountingStore")
        }
    }

    #[async_trait]
    impl object_store::ObjectStore for RangeCountingStore {
        async fn put_opts(
            &self,
            l: &object_store::path::Path,
            p: object_store::PutPayload,
            o: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }

        async fn put_multipart_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }

        async fn get_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use std::sync::atomic::Ordering::SeqCst;
            let is_head = o.head;
            let res = self.inner.get_opts(l, o).await?;
            if !is_head {
                self.get_calls.fetch_add(1, SeqCst);
                self.bytes_read
                    .fetch_add((res.range.end - res.range.start) as usize, SeqCst);
            }
            Ok(res)
        }

        async fn get_ranges(
            &self,
            l: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_ranges_calls.fetch_add(1, SeqCst);
            let chunks = self.inner.get_ranges(l, ranges).await?;
            let bytes: usize = chunks.iter().map(Bytes::len).sum();
            self.bytes_read.fetch_add(bytes, SeqCst);
            Ok(chunks)
        }

        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locs)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            p: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(p).await
        }

        async fn copy_opts(
            &self,
            f: &object_store::path::Path,
            t: &object_store::path::Path,
            o: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    #[tokio::test]
    async fn object_store_blob_get_plaintext_ranges_uses_s3se_disk_cache_and_plaintext_fallback() {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([9; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let disk_dir = tempfile::tempdir().unwrap();
        let enc_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut payload = Vec::with_capacity(512 * 1024);
        while payload.len() < 512 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            payload.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload_bytes = Bytes::from(payload);
        let ckpt_key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000001/l1-rerank/0/0/0";
        let reference = enc_store
            .put(ckpt_key, payload_bytes.clone())
            .await
            .unwrap();

        let ranges = [0..1024_u64, 200_000..204_096_u64];
        counting.reset_counts();
        let slices = enc_store
            .get_plaintext_ranges(&reference, &ranges)
            .await
            .unwrap();
        assert_eq!(slices[0].as_ref(), &payload_bytes[0..1024]);
        assert_eq!(slices[1].as_ref(), &payload_bytes[200_000..204_096]);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);
        assert!(
            counting.bytes_read.load(SeqCst) < reference.bytes as usize / 2,
            "expected S3SE range read to transfer far less than full object ({} vs {})",
            counting.bytes_read.load(SeqCst),
            reference.bytes
        );

        // Full get populates S3-FIFO disk cache; subsequent range read performs 0 remote S3 I/O.
        let full = enc_store.get(&reference).await.unwrap();
        assert_eq!(full, payload_bytes);
        enc_store.checkpoint_disk_cache_idle().await;
        counting.reset_counts();
        let cached_slices = enc_store
            .get_plaintext_ranges(&reference, &ranges)
            .await
            .unwrap();
        assert_eq!(cached_slices, slices);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert_eq!(counting.bytes_read.load(SeqCst), 0);

        // Plaintext ObjectStoreBlob (codec == None) falls back cleanly to verified full get + slice.
        let plain_store = ObjectStoreBlob::new(counting.clone());
        let plain_ref = plain_store
            .put(
                "v1/tenants/tenant/indexes/index/checkpoints/plain",
                payload_bytes.clone(),
            )
            .await
            .unwrap();
        counting.reset_counts();
        let plain_slices = plain_store
            .get_plaintext_ranges(&plain_ref, &ranges)
            .await
            .unwrap();
        assert_eq!(plain_slices, slices);
        assert_eq!(counting.get_calls.load(SeqCst), 1);
        assert!(matches!(
            plain_store
                .get_plaintext_ranges(
                    &plain_ref,
                    std::slice::from_ref(&(0..(payload_bytes.len() as u64 + 1))),
                )
                .await,
            Err(Error::Corrupt(_))
        ));
    }
}
