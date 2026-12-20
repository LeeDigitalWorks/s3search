use crate::{Clock, ObjectMetadata};
use s3v_proto::model::*;
use sha2::{Digest, Sha256};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;

#[tokio::test]
async fn competing_transfers_preserve_acked_writes_and_leave_peer_index_owned() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let open = || ObjectMetadata::new(backend.clone(), "conditional_transfer", None).unwrap();
    let original = open();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hot".into(),
    };
    let peer = IndexId {
        index: "quiet".into(),
        ..id.clone()
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for index in [&id, &peer] {
        original.create_index(index, &schema).await.unwrap();
    }
    let old = original.claim_writer(&id, "alpha").await.unwrap();
    let quiet = original.claim_writer(&peer, "alpha").await.unwrap();
    let batch = |index: &IndexId, request: &str| {
        let body = WalBatch {
            format_version: FORMAT_VERSION,
            index: index.clone(),
            schema_version: FORMAT_VERSION,
            request_id: request.into(),
            mutations: vec![Mutation::Delete { key: "k".into() }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&body).unwrap()));
        (body, digest)
    };
    let (prior, digest) = batch(&id, "before");
    let ack = original
        .commit_slot(&id, &old, &prior, &digest)
        .await
        .unwrap();
    let first = open();
    let second = open();
    let beta = first.writer_transfer(&id, &old, "beta").unwrap();
    let gamma = second.writer_transfer(&id, &old, "gamma").unwrap();
    let (a, b) = tokio::join!(beta.execute(), gamma.execute());
    let (successor, token) = match (a, b) {
        (Ok(t), Err(crate::CommitError::Fenced)) => (&first, t),
        (Err(crate::CommitError::Fenced), Ok(t)) => (&second, t),
        other => panic!("expected one fenced successor, got {other:?}"),
    };
    assert_eq!(token.epoch, old.epoch + 1);
    assert!(matches!(
        open()
            .writer_transfer(&id, &old, "late")
            .unwrap()
            .execute()
            .await,
        Err(crate::CommitError::Fenced)
    ));
    let (next, next_digest) = batch(&id, "after");
    assert!(matches!(
        original.commit_slot(&id, &old, &next, &next_digest).await,
        Err(crate::CommitError::Fenced)
    ));
    let next_ack = successor
        .commit_slot(&id, &token, &next, &next_digest)
        .await
        .unwrap();
    assert_eq!(next_ack.first_sequence, ack.last_sequence + 1);
    let reopened = open();
    assert_eq!(
        reopened
            .lookup_request_receipt(&id, "before")
            .await
            .unwrap(),
        Some(ack)
    );
    assert_eq!(
        reopened.lookup_request_receipt(&id, "after").await.unwrap(),
        Some(next_ack)
    );
    let (other, digest) = batch(&peer, "unaffected");
    original
        .commit_slot(&peer, &quiet, &other, &digest)
        .await
        .unwrap();
}

#[tokio::test]
async fn persisted_slots_fence_writers_and_preserve_receipts_and_pins() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let first = ObjectMetadata::new(backend.clone(), "object_tests", None).unwrap();
    first.verify_provider("test").await.unwrap();
    let id = IndexId {
        tenant: "test".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    first.create_index(&id, &schema).await.unwrap();
    let obsolete = first.claim_writer(&id, "earlier").await.unwrap();
    let second = ObjectMetadata::new(backend.clone(), "object_tests", None).unwrap();
    let writer = second.claim_writer(&id, "current").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: FORMAT_VERSION,
        request_id: "request".into(),
        mutations: vec![
            Mutation::Delete { key: "a".into() },
            Mutation::Delete { key: "b".into() },
        ],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    assert!(matches!(
        first.commit_slot(&id, &obsolete, &batch, &digest).await,
        Err(crate::CommitError::Fenced)
    ));
    let receipt = second
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let reopened = ObjectMetadata::new(backend, "object_tests", None).unwrap();
    assert_eq!(
        reopened
            .lookup_request(&id, "request", &digest)
            .await
            .unwrap(),
        Some(receipt.clone())
    );
    assert_eq!(
        reopened
            .commit_slot(&id, &obsolete, &batch, &digest)
            .await
            .unwrap(),
        receipt
    );
    let pin = first
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(pin.snapshot.cursor, 2);
    reopened.validate_pin(&pin.token).await.unwrap();
    reopened.retire_resource(&id).await.unwrap();
    assert!(first.validate_pin(&pin.token).await.is_err());
    assert!(matches!(
        first.snapshot(&id).await,
        Err(crate::CommitError::NotFound)
    ));
    first.release_pin(&pin.token).await.unwrap();
}

#[tokio::test]
async fn empty_slot_index_archives_jobs_and_tickets_without_changing_its_cut() {
    struct ManualClock(AtomicU64);
    impl Clock for ManualClock {
        fn now_ms(&self) -> crate::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let metadata = ObjectMetadata::new(
        Arc::new(object_store::memory::InMemory::new()),
        "native_lifecycle",
        None,
    )
    .unwrap()
    .with_clock(clock);
    let id = IndexId {
        tenant: "test".into(),
        index: "lifecycle".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let job = metadata.enqueue_job(&id, "job").await.unwrap();
    let claimed = metadata
        .claim_job(&id, "job", "worker", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(claimed.token.epoch, 1);
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 0,
        object: ObjectRef {
            key: "v1/tenants/test/indexes/lifecycle/checkpoints/00000000-0000-0000-0000-000000000001/manifest".into(),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    assert_eq!(
        metadata
            .publish_job_manifest(&claimed.token, &manifest)
            .await
            .unwrap(),
        manifest
    );
    assert_eq!(
        metadata.job(&id, "job").await.unwrap().phase,
        JobPhase::Completed
    );
    let pin = metadata
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(pin.snapshot.manifest, Some(manifest.clone()));
    assert_eq!(
        metadata
            .renew_pin(&pin.token, Duration::from_secs(30))
            .await
            .unwrap()
            .epoch,
        pin.token.epoch
    );
    metadata.release_pin(&pin.token).await.unwrap();
    assert!(matches!(
        metadata.validate_pin(&pin.token).await,
        Err(crate::CommitError::Fenced)
    ));
    let before = metadata.lifecycle_view(&id).await.unwrap();
    let revision = before.revision;
    assert_ne!(revision, job.base.expected_generation);
    let ticket = metadata
        .compact_index(&id, &uuid::Uuid::new_v4().to_string(), revision)
        .await
        .unwrap();
    assert!(ticket.objects.is_empty());
    assert!(ticket.completed);
    let after = metadata.lifecycle_view(&id).await.unwrap();
    assert_eq!(after.current.slot_cut, before.current.slot_cut);
    assert_eq!(after.current.manifest, Some(manifest));
    assert_eq!(
        metadata.job(&id, "job").await.unwrap().phase,
        JobPhase::Completed
    );
    assert_eq!(
        metadata
            .retirement_ticket(&id, &ticket.ticket_id)
            .await
            .unwrap(),
        ticket
    );
    metadata
        .complete_retirement_ticket(&id, &ticket.ticket_id)
        .await
        .unwrap();
}

#[tokio::test]
async fn object_metadata_seed_bulk_manifest_persists_advances_wal_and_rejects_conflicts() {
    for collapsed in [false, true] {
        let backend = Arc::new(object_store::memory::InMemory::new());
        let open = || {
            let meta = ObjectMetadata::new(backend.clone(), "bulk_seed_tests", None).unwrap();
            if collapsed {
                meta.with_production_defaults()
            } else {
                meta
            }
        };
        let metadata = open();
        let id = IndexId {
            tenant: "tenant".into(),
            index: format!("bulk-{collapsed}"),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        metadata.create_index(&id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&id, "bulk-loader").await.unwrap();
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1_000,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/tenant/indexes/bulk-{collapsed}/checkpoints/00000000-0000-4000-8000-000000000001/manifest"
                ),
                sha256: "a".repeat(64),
                bytes: 256,
            },
        };

        // Stale/wrong writer fails fenced.
        let stale = WriterToken {
            owner: "wrong-owner".into(),
            epoch: writer.epoch,
        };
        assert!(matches!(
            metadata
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &id,
                    writer: &stale,
                    manifest: &manifest,
                })
                .await,
            Err(crate::CommitError::Fenced)
        ));

        // Invalid generation or zero watermark fails Invalid.
        assert!(matches!(
            metadata
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &id,
                    writer: &writer,
                    manifest: &ManifestRef {
                        generation: 2,
                        ..manifest.clone()
                    },
                })
                .await,
            Err(crate::CommitError::Invalid(_))
        ));
        assert!(matches!(
            metadata
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &id,
                    writer: &writer,
                    manifest: &ManifestRef {
                        indexed_through: 0,
                        ..manifest.clone()
                    },
                })
                .await,
            Err(crate::CommitError::Invalid(_))
        ));

        // Empty shard seed commits generation 1 atomically.
        let seeded = metadata
            .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                id: &id,
                writer: &writer,
                manifest: &manifest,
            })
            .await
            .unwrap();
        assert_eq!(seeded, manifest);

        // Reopened ObjectMetadata observes cursor == 1000, wal_floor == 1000, manifest == gen 1.
        let reopened = open();
        let snap = reopened.snapshot(&id).await.unwrap();
        assert_eq!(snap.cursor, 1_000);
        assert_eq!(snap.wal_floor, 1_000);
        assert_eq!(snap.manifest.as_ref(), Some(&manifest));
        assert!(snap.wal.is_empty());

        // Idempotent retry succeeds; mismatched gen-1 replay fails GenerationConflict.
        assert_eq!(
            reopened
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &id,
                    writer: &writer,
                    manifest: &manifest,
                })
                .await
                .unwrap(),
            manifest
        );
        assert!(matches!(
            reopened
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &id,
                    writer: &writer,
                    manifest: &ManifestRef {
                        indexed_through: 1_001,
                        ..manifest.clone()
                    },
                })
                .await,
            Err(crate::CommitError::GenerationConflict)
        ));

        // Subsequent live commit_slot advances cleanly at sequence N + 1.
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![
                Mutation::Delete { key: "k1".into() },
                Mutation::Delete { key: "k2".into() },
            ],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        let token = metadata
            .commit_slot(&id, &writer, &batch, &digest)
            .await
            .unwrap();
        assert_eq!(
            token,
            CommitToken {
                first_sequence: 1_001,
                last_sequence: 1_002,
            }
        );

        let after_commit = reopened.snapshot(&id).await.unwrap();
        assert_eq!(after_commit.cursor, 1_002);
        assert_eq!(after_commit.wal_floor, 1_000);
        assert_eq!(after_commit.wal.len(), 1);
        assert_eq!(after_commit.wal[0].token, token);

        // Writer failover and subsequent gen-2 checkpoint + compaction continue cleanly.
        let successor_meta = open();
        let successor = successor_meta
            .writer_transfer(&id, &writer, "successor")
            .unwrap()
            .execute()
            .await
            .unwrap();
        let next_batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: "k3".into() }],
        };
        let next_digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&next_batch).unwrap()));
        let next_token = successor_meta
            .commit_slot(&id, &successor, &next_batch, &next_digest)
            .await
            .unwrap();
        assert_eq!(
            next_token,
            CommitToken {
                first_sequence: 1_003,
                last_sequence: 1_003,
            }
        );

        let gen2 = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: 1_003,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/tenant/indexes/bulk-{collapsed}/checkpoints/00000000-0000-4000-8000-000000000002/manifest"
                ),
                sha256: "b".repeat(64),
                bytes: 256,
            },
        };
        successor_meta
            .publish_manifest(crate::PublishManifestRequest {
                id: &id,
                writer: &successor,
                expected_generation: 1,
                manifest: &gen2,
            })
            .await
            .unwrap();
        let ticket = successor_meta
            .compact_current(&id, &uuid::Uuid::new_v4().to_string())
            .await
            .unwrap();
        assert_eq!(ticket.wal_floor, 1_003);

        // Non-empty WAL shard rejects bulk seed.
        let non_empty_id = IndexId {
            tenant: "tenant".into(),
            index: format!("nonempty-{collapsed}"),
        };
        metadata.create_index(&non_empty_id, &schema).await.unwrap();
        let non_empty_writer = metadata
            .claim_writer(&non_empty_id, "writer")
            .await
            .unwrap();
        let live_batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: non_empty_id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: "x".into() }],
        };
        let live_digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&live_batch).unwrap()));
        metadata
            .commit_slot(&non_empty_id, &non_empty_writer, &live_batch, &live_digest)
            .await
            .unwrap();
        assert!(matches!(
            metadata
                .seed_bulk_manifest(crate::SeedBulkManifestRequest {
                    id: &non_empty_id,
                    writer: &non_empty_writer,
                    manifest: &ManifestRef {
                        object: ObjectRef {
                            key: format!(
                                "v1/tenants/tenant/indexes/nonempty-{collapsed}/checkpoints/00000000-0000-4000-8000-000000000001/manifest"
                            ),
                            ..manifest.object.clone()
                        },
                        ..manifest.clone()
                    },
                })
                .await,
            Err(crate::CommitError::GenerationConflict)
        ));
    }
}

#[tokio::test]
async fn cold_collapsed_snapshots_bound_speculative_slot_probes_under_tight_io_budget() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let writer_meta = ObjectMetadata::new(backend.clone(), "tight_collapsed_ns", None)
        .unwrap()
        .with_collapsed_direct_wal(true);
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };

    let mut shard_ids = Vec::with_capacity(4);
    for shard in 0..4 {
        let id = IndexId {
            tenant: "tenant".into(),
            index: format!("collapsed-tight-{shard}"),
        };
        writer_meta.create_index(&id, &schema).await.unwrap();
        let writer = writer_meta.claim_writer(&id, "writer").await.unwrap();
        for seq in 0..3 {
            let batch = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: FORMAT_VERSION,
                request_id: format!("req-{shard}-{seq}"),
                mutations: vec![Mutation::Delete {
                    key: format!("k-{seq}"),
                }],
            };
            let digest =
                s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
            writer_meta
                .commit_slot(&id, &writer, &batch, &digest)
                .await
                .unwrap();
        }
        shard_ids.push(id);
    }

    // With concurrency=2 -> pending_capacity=4, opening 4 cold shards at once must
    // skip speculative lookahead probes once headroom drops instead of starving required reads.
    for _ in 0..5 {
        let tight_budget = s3v_objstore::ImmutableIoBudget::with_concurrency(2).unwrap();
        let cold_reader = ObjectMetadata::new(backend.clone(), "tight_collapsed_ns", None)
            .unwrap()
            .with_collapsed_direct_wal(true)
            .with_shared_immutable_io_budget(&tight_budget);
        let snapshots =
            futures::future::try_join_all(shard_ids.iter().map(|id| cold_reader.snapshot(id)))
                .await
                .expect("concurrent cold snapshots must not fail with storage pending capacity");
        for snap in snapshots {
            assert_eq!(snap.cursor, 3);
            assert_eq!(snap.wal.len(), 3);
        }
    }
}

#[test]
fn state_claim_rejects_unscoped_or_regressed_fence_epochs() {
    let id = IndexId {
        tenant: "tenant-state".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: s3v_proto::FORMAT_VERSION,
        dimension: 4,
        metric: s3v_proto::Metric::Cosine,
    };
    let mut state = crate::IndexState::new(schema, true);
    let cf2 = crate::format_scoped_writer_owner("w-init", Some(2), None).unwrap();
    state.claim_writer_for_fence_epoch(&id, &cf2, 2).unwrap();
    state.fence_rebalance_epoch(&id, "w-rebal", 3).unwrap();

    assert!(matches!(
        state.claim_writer(&id, "unscoped-owner"),
        Err(crate::CommitError::Fenced)
    ));
    assert!(matches!(
        state.ensure_api_writer(&id, "cf2__rf1__stale"),
        Err(crate::CommitError::Fenced)
    ));
    assert!(matches!(
        state.claim("cf1__rf3__stale"),
        Err(crate::CommitError::Fenced)
    ));
}

#[tokio::test]
async fn fence_same_owner_writer_bumps_epoch_and_fences_stale_token() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let meta = ObjectMetadata::new(backend.clone(), "same_owner_fence", None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "docs".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    meta.create_index(&id, &schema).await.unwrap();
    let initial = meta.ensure_api_writer(&id, "writer-a").await.unwrap();

    // Epoch 0 is invalid.
    assert!(matches!(
        meta.fence_same_owner_writer(
            &id,
            &WriterToken {
                owner: "writer-a".into(),
                epoch: 0,
            },
        )
        .await,
        Err(crate::CommitError::Invalid(_))
    ));
    // assigned_api_writer continues to reject same-owner transitions.
    assert!(matches!(
        meta.assigned_api_writer(&id, &initial, "writer-a").await,
        Err(crate::CommitError::Invalid(_))
    ));

    let bumped = meta.fence_same_owner_writer(&id, &initial).await.unwrap();
    assert_eq!(bumped.owner, initial.owner);
    assert_eq!(bumped.epoch, initial.epoch + 1);

    // Repeating with the stale token must fail with Fenced on both the same and a fresh instance.
    assert!(matches!(
        meta.fence_same_owner_writer(&id, &initial).await,
        Err(crate::CommitError::Fenced)
    ));
    let other_meta = ObjectMetadata::new(backend, "same_owner_fence", None).unwrap();
    assert!(matches!(
        other_meta.fence_same_owner_writer(&id, &initial).await,
        Err(crate::CommitError::Fenced)
    ));

    // A commit using the stale token is fenced; the bumped token succeeds.
    let batch = |request: &str| {
        let body = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: request.into(),
            mutations: vec![Mutation::Delete { key: "k".into() }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&body).unwrap()));
        (body, digest)
    };
    let (body, digest) = batch("stale-commit");
    assert!(matches!(
        meta.commit_slot(&id, &initial, &body, &digest).await,
        Err(crate::CommitError::Fenced)
    ));
    let (ok_body, ok_digest) = batch("bumped-commit");
    meta.commit_slot(&id, &bumped, &ok_body, &ok_digest)
        .await
        .unwrap();
}
