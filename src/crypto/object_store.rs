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
}
