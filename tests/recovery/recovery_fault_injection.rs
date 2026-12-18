//! Fault-injection and rollback recovery suite using strictly synthetic
//! in-memory stores, manual clocks, and synthetic cryptographic material.
use bytes::Bytes;
use object_store::{ObjectStoreExt, memory::InMemory, path::Path as StorePath};
use s3search::{
    Error, KeyManager,
    cell_placement::{CellPlacementEntry, CellPlacementFence},
    checkpoint::load_checkpoint,
    crypto::{
        DescriptorRangeTarget, EnvelopeAlgorithm, EnvelopeCodec, HybridMlKemKeyManager, KeyContext,
        RangeDescriptorProvenance, inspect_envelope, parse_envelope_header_prefix,
    },
    key_config::KeyProfile,
    metadata::{Metadata, object::ObjectMetadata},
    model::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation, ObjectRef,
        VersionedDocument, WalBatch,
    },
    object_runtime::WriterLeaseSupervisor,
    storage::{BlobStore, ObjectStoreBlob},
};
use s3v_commit::Clock;
use s3v_format::{
    checkpoint::{
        ENVELOPE_RANGE_DESCRIPTOR_VERSION, EnvelopeRangeDescriptor, POSTING_FILTER_MAGIC,
        PostingFilterClusterBinding, PostingFilterClusterInput, PostingFilterEncodeOptions,
        PostingFilterLayoutBinding, RecordPageRange, compute_posting_filter_layout_sha256,
        decode_canonical_page, decode_posting_filter_index, encode_canonical_pages,
        encode_posting_filter_index,
    },
    layout::ScopedContext,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

struct ManualClock(AtomicU64);

impl ManualClock {
    fn new(start_ms: u64) -> Self {
        Self(AtomicU64::new(start_ms))
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

fn test_schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    }
}

fn index_id(tenant: &str, index: &str) -> IndexId {
    IndexId {
        tenant: tenant.into(),
        index: index.into(),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    s3v_format::encode_hex_lower(&Sha256::digest(bytes))
}

fn make_batch(id: &IndexId, request_id: &str, key: &str, vector: [f32; 4]) -> (WalBatch, String) {
    let mut metadata = BTreeMap::new();
    metadata.insert("category".into(), serde_json::json!("alpha"));
    metadata.insert("rank".into(), serde_json::json!(1));
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: 1,
        request_id: request_id.into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: key.into(),
                vector: vector.to_vec(),
                metadata,
                text: None,
            },
        }],
    };
    let digest = sha256_hex(&serde_json::to_vec(&batch).unwrap());
    (batch, digest)
}

fn sample_versioned_docs() -> BTreeMap<String, VersionedDocument> {
    let mut records = BTreeMap::new();
    for (idx, category) in ["alpha", "beta", "alpha", "gamma"].iter().enumerate() {
        let key = format!("doc-{idx:02}");
        let mut metadata = BTreeMap::new();
        metadata.insert("category".into(), serde_json::json!(category));
        metadata.insert("score".into(), serde_json::json!(idx as i64 * 10));
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (idx + 1) as u64,
                document: Document {
                    key,
                    vector: [1.0, idx as f32 * 0.25, 0.0, 0.0].to_vec(),
                    metadata,
                    text: None,
                },
            },
        );
    }
    records
}

fn classical_key_version_json(key_id: &str, fill: u8) -> serde_json::Value {
    serde_json::json!({
        "key_id": key_id,
        "key_hex": s3v_format::encode_hex_lower(&[fill; 32]),
    })
}

fn hybrid_key_version_json(key_id: &str, fill: u8, mlkem_sk: &[u8]) -> serde_json::Value {
    serde_json::json!({
        "key_id": key_id,
        "key_hex": s3v_format::encode_hex_lower(&[fill; 32]),
        "ml_kem_1024_secret_key_hex": s3v_format::encode_hex_lower(mlkem_sk),
    })
}

fn key_profile_json(tenant: &str, active: &str, versions: Vec<serde_json::Value>) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "provider": "self_managed",
        "format_version": 1,
        "tenants": [
            {
                "tenant": tenant,
                "current_key_id": active,
                "keys": versions,
            }
        ]
    }))
    .unwrap()
}

fn enc_context(tenant: &str, index: &str) -> KeyContext {
    let key =
        format!("v1/tenants/{tenant}/indexes/{index}/wal/11111111-1111-4111-8111-111111111111");
    KeyContext {
        index: index_id(tenant, index),
        object_key: key,
    }
}

#[tokio::test]
async fn corruption_across_formats_fails_closed_and_isolates_shards() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let metadata = ObjectMetadata::new(backend.clone(), "corrupt-ns", None).unwrap();
    let schema = test_schema();
    let shard_bad = index_id("tenant-a", "shard-bad");
    let shard_ok = index_id("tenant-a", "shard-ok");

    // 1. Canonical checkpoint page & manifest corruption must return Error::Corrupt.
    let records = sample_versioned_docs();
    let pages = encode_canonical_pages(
        &shard_bad,
        &schema,
        records.len() as u64,
        &records,
        &[RecordPageRange::new(
            "doc-00".into(),
            "doc-03".into(),
            u64::MAX,
        )],
    )
    .unwrap();
    let (page_bytes, _) = &pages[0];
    assert!(decode_canonical_page(page_bytes, &shard_bad, &schema, 4).is_ok());

    let mut flipped_page = page_bytes.to_vec();
    let mid = flipped_page.len() / 2;
    flipped_page[mid] ^= 0xff;
    let err: Error = decode_canonical_page(&flipped_page, &shard_bad, &schema, 4)
        .err()
        .expect("flipped page must fail")
        .into();
    assert!(matches!(err, Error::Corrupt(_)), "flipped page: {err:?}");

    let truncated_page = &page_bytes[..page_bytes.len() / 2];
    let err: Error = decode_canonical_page(truncated_page, &shard_bad, &schema, 4)
        .err()
        .expect("truncated page must fail")
        .into();
    assert!(matches!(err, Error::Corrupt(_)), "truncated page: {err:?}");

    let bad_manifest_key = "v1/tenants/tenant-a/indexes/shard-bad/checkpoints/m-1/manifest";
    let bad_manifest_bytes = Bytes::from_static(b"{corrupt-manifest");
    backend
        .put(
            &StorePath::from(bad_manifest_key),
            bad_manifest_bytes.clone().into(),
        )
        .await
        .unwrap();
    let bad_manifest_ref = ObjectRef {
        key: bad_manifest_key.into(),
        sha256: sha256_hex(&bad_manifest_bytes),
        bytes: bad_manifest_bytes.len() as u64,
    };
    let manifest_err = load_checkpoint(&store, &shard_bad, &schema, 4, &bad_manifest_ref)
        .await
        .expect_err("corrupt manifest must fail");
    assert!(
        matches!(manifest_err, Error::Corrupt(_)),
        "manifest corruption: {manifest_err:?}"
    );

    // 2. WAL slot corruption isolates the affected shard while unaffected shard reads succeed.
    metadata.create_index(&shard_bad, &schema).await.unwrap();
    metadata.create_index(&shard_ok, &schema).await.unwrap();
    let w_bad = metadata.claim_writer(&shard_bad, "w-bad").await.unwrap();
    let w_ok = metadata.claim_writer(&shard_ok, "w-ok").await.unwrap();
    let (batch_bad, digest_bad) =
        make_batch(&shard_bad, "req-bad-1", "k-bad", [1.0, 0.0, 0.0, 0.0]);
    let (batch_ok, digest_ok) = make_batch(&shard_ok, "req-ok-1", "k-ok", [0.0, 1.0, 0.0, 0.0]);
    metadata
        .commit_slot(&shard_bad, &w_bad, &batch_bad, &digest_bad, &[])
        .await
        .unwrap();
    metadata
        .commit_slot(&shard_ok, &w_ok, &batch_ok, &digest_ok, &[])
        .await
        .unwrap();

    let bad_wal_ref = metadata.snapshot(&shard_bad).await.unwrap().wal[0]
        .object
        .clone();
    let bad_wal_path = StorePath::from(bad_wal_ref.key.as_str());
    let original_wal = backend
        .get(&bad_wal_path)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();

    // Bit-flip the WAL payload and verify fail-closed Error::Corrupt on verified read.
    let mut flipped_wal = original_wal.to_vec();
    let flip_idx = flipped_wal.len() / 2;
    flipped_wal[flip_idx] ^= 0x55;
    backend
        .put(&bad_wal_path, Bytes::from(flipped_wal).into())
        .await
        .unwrap();
    let wal_flip_err = store
        .get(&bad_wal_ref)
        .await
        .expect_err("bit-flipped WAL must fail closed");
    assert!(
        matches!(wal_flip_err, Error::Corrupt(_)),
        "bit-flipped WAL must fail closed as Corrupt, got {wal_flip_err:?}"
    );

    // Truncate the WAL payload and verify Error::Corrupt again.
    let trunc_len = original_wal.len() / 3;
    backend
        .put(&bad_wal_path, original_wal.slice(..trunc_len).into())
        .await
        .unwrap();
    let wal_trunc_err = store
        .get(&bad_wal_ref)
        .await
        .expect_err("truncated WAL must fail closed");
    assert!(
        matches!(wal_trunc_err, Error::Corrupt(_)),
        "truncated WAL must fail closed as Corrupt, got {wal_trunc_err:?}"
    );

    // Also verify metadata-plane corruption of the bad shard does not affect shard_ok.
    let ok_snap = metadata.snapshot(&shard_ok).await.unwrap();
    assert_eq!(ok_snap.cursor, 1);
    assert_eq!(ok_snap.wal.len(), 1);
    let ok_wal_bytes = store.get(&ok_snap.wal[0].object).await.unwrap();
    assert!(!ok_wal_bytes.is_empty());

    // 3. S3SE header bit-flip & truncation fail closed with Error::Corrupt.
    let profile = KeyProfile::from_json(&key_profile_json(
        "tenant-a",
        "v1",
        vec![classical_key_version_json("v1", 0x33)],
    ))
    .await
    .unwrap();
    let ctx = enc_context("tenant-a", "shard-ok");
    let plaintext = b"synthetic-checkpoint-payload-for-envelope-checks";
    let ciphertext = profile.codec.encrypt(&ctx, plaintext).await.unwrap();
    assert_eq!(
        profile
            .codec
            .decrypt(&ctx, &ciphertext)
            .await
            .unwrap()
            .as_ref(),
        plaintext
    );

    let mut bad_header = ciphertext.to_vec();
    bad_header[4] ^= 0x01;
    assert!(matches!(
        parse_envelope_header_prefix(&bad_header),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        profile.codec.decrypt(&ctx, &bad_header).await,
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        parse_envelope_header_prefix(&ciphertext[..8]),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        profile.codec.decrypt(&ctx, &ciphertext[..8]).await,
        Err(Error::Corrupt(_))
    ));

    // 4. Posting filter index (S3PF\x01) bit-flip & truncation fail closed with Error::Corrupt.
    let doc_rows: Vec<VersionedDocument> = records.values().cloned().collect();
    let page_ref = ObjectRef {
        key: "v1/tenants/tenant-a/indexes/shard-ok/checkpoints/p-1/page".into(),
        sha256: "b".repeat(64),
        bytes: 1024,
    };
    let layout_sha = compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
        index: &shard_ok,
        schema: &schema,
        l0: 1,
        watermark: 4,
        clusters: &[PostingFilterClusterBinding {
            row_count: doc_rows.len() as u32,
            posting_pages: &[page_ref],
            posting_row_offsets: &[0],
        }],
    });
    let filter_bytes = encode_posting_filter_index(
        1,
        4,
        layout_sha,
        &[PostingFilterClusterInput {
            rows: &doc_rows,
            posting_row_offsets: &[0],
        }],
        PostingFilterEncodeOptions::default(),
    )
    .unwrap()
    .expect("posting filter bytes");
    assert_eq!(&filter_bytes[..5], POSTING_FILTER_MAGIC);
    assert!(decode_posting_filter_index(filter_bytes.clone(), 1, 4, layout_sha).is_ok());

    // Header bit-flip (layout_sha256 binding) fails closed at the decoder.
    let mut flipped_filter_header = filter_bytes.to_vec();
    flipped_filter_header[32] ^= 0x80;
    let err: Error =
        decode_posting_filter_index(Bytes::from(flipped_filter_header), 1, 4, layout_sha)
            .unwrap_err()
            .into();
    assert!(
        matches!(err, Error::Corrupt(_)),
        "flipped S3PF header: {err:?}"
    );

    // Payload bit-flip fails closed via object SHA-256 verification at BlobStore::get.
    let filter_key = "v1/tenants/tenant-a/indexes/shard-ok/checkpoints/pf-1/filter";
    let filter_path = StorePath::from(filter_key);
    let filter_ref = ObjectRef {
        key: filter_key.into(),
        sha256: sha256_hex(&filter_bytes),
        bytes: filter_bytes.len() as u64,
    };
    let mut flipped_filter_payload = filter_bytes.to_vec();
    let filter_tail = flipped_filter_payload.len() - 4;
    flipped_filter_payload[filter_tail] ^= 0x80;
    backend
        .put(&filter_path, Bytes::from(flipped_filter_payload).into())
        .await
        .unwrap();
    let filter_store_err = store
        .get(&filter_ref)
        .await
        .expect_err("bit-flipped S3PF payload must fail closed");
    assert!(
        matches!(filter_store_err, Error::Corrupt(_)),
        "flipped S3PF payload: {filter_store_err:?}"
    );

    let err: Error = decode_posting_filter_index(
        filter_bytes.slice(..filter_bytes.len() / 2),
        1,
        4,
        layout_sha,
    )
    .unwrap_err()
    .into();
    assert!(matches!(err, Error::Corrupt(_)), "truncated S3PF: {err:?}");

    // 5. Detached EnvelopeRangeDescriptor tampering fails closed with Error::Corrupt.
    let enc_ref = ObjectRef {
        key: ctx.object_key.clone(),
        sha256: sha256_hex(&ciphertext),
        bytes: ciphertext.len() as u64,
    };
    let enc_path = StorePath::from(enc_ref.key.as_str());
    backend
        .put(&enc_path, ciphertext.clone().into())
        .await
        .unwrap();
    let descriptor = profile
        .codec
        .extract_range_descriptor(&enc_ref, plaintext.len() as u64, &ciphertext)
        .unwrap()
        .expect("S3SE range descriptor");
    let mut bad_desc_json: serde_json::Value = serde_json::to_value(&descriptor).unwrap();
    bad_desc_json["version"] = serde_json::json!(ENVELOPE_RANGE_DESCRIPTOR_VERSION + 1);
    assert!(serde_json::from_value::<EnvelopeRangeDescriptor>(bad_desc_json).is_err());

    let mut flipped_desc_header = descriptor.header_bytes().to_vec();
    flipped_desc_header[4] ^= 0x02;
    let tampered_desc = EnvelopeRangeDescriptor::from_verified_header(
        descriptor.encoded_bytes(),
        descriptor.plaintext_bytes(),
        descriptor.object_sha256(),
        Bytes::from(flipped_desc_header),
    )
    .unwrap();
    let target = DescriptorRangeTarget {
        expected_bytes: ciphertext.len() as u64,
        expected_object_sha256: Some(descriptor.object_sha256()),
        expected_header_sha256: Some(descriptor.header_sha256()),
        descriptor: Some(&tampered_desc),
        descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
    };
    let scoped_ctx = ScopedContext {
        index: ctx.index.clone(),
        object_key: ctx.object_key.clone(),
    };
    let desc_err = profile
        .codec
        .open_plaintext_ranges_with_descriptor(
            &scoped_ctx,
            backend.as_ref(),
            &enc_path,
            &target,
            std::slice::from_ref(&(0..8)),
        )
        .await;
    assert!(
        matches!(desc_err, Err(Error::Corrupt(_))),
        "tampered descriptor must fail closed as Corrupt, got {desc_err:?}"
    );
}

#[tokio::test]
async fn worker_loss_promotes_standby_fences_stale_writer_and_preserves_acknowledged_parity() {
    let backend = Arc::new(InMemory::new());
    let clock = Arc::new(ManualClock::new(10_000));
    let metadata = Arc::new(
        ObjectMetadata::new(backend, "failover-ns", None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    let shard = index_id("tenant-a", "shard-00");
    metadata.create_index(&shard, &test_schema()).await.unwrap();

    let mut initial_placements = HashMap::new();
    initial_placements.insert(
        "tenant-a".to_owned(),
        CellPlacementEntry {
            org_id: "tenant-a".into(),
            cell_id: "cell-a".into(),
            placement_version: 1,
            writer_fence_epoch: 1,
        },
    );
    let fence_a =
        Arc::new(CellPlacementFence::new("cell-a".into(), initial_placements.clone()).unwrap());
    let fence_b = Arc::new(CellPlacementFence::new("cell-b".into(), initial_placements).unwrap());

    let ttl = Duration::from_millis(1_100);
    let sup_a = WriterLeaseSupervisor::new(
        metadata.clone(),
        "worker-a".into(),
        "http://127.0.0.1:9001".into(),
        ttl,
        vec![shard.clone()],
    )
    .unwrap()
    .with_cell_placement_fence(fence_a.clone());
    let sup_b = WriterLeaseSupervisor::new(
        metadata.clone(),
        "worker-b".into(),
        "http://127.0.0.1:9002".into(),
        ttl,
        vec![shard.clone()],
    )
    .unwrap()
    .with_cell_placement_fence(fence_b.clone());

    let lease_a = sup_a.step().await.remove(&shard).unwrap().unwrap();
    assert_eq!(lease_a.epoch, 1);
    let w_a = metadata
        .claim_writer_for_lease_preserve_fences(&shard, Some(1), &lease_a.owner, lease_a.epoch)
        .await
        .unwrap();

    // Commit an acknowledged batch and a second batch whose response is lost post-ACK.
    let (batch_1, digest_1) = make_batch(&shard, "req-1", "k-1", [1.0, 0.0, 0.0, 0.0]);
    let ack_1 = metadata
        .commit_slot(&shard, &w_a, &batch_1, &digest_1, &[])
        .await
        .unwrap()
        .expect("commit token");
    assert_eq!(ack_1.last_sequence, 1);

    let (batch_post_ack, digest_post_ack) =
        make_batch(&shard, "req-2-lost-resp", "k-2", [0.0, 1.0, 0.0, 0.0]);
    let ack_2 = metadata
        .commit_slot(&shard, &w_a, &batch_post_ack, &digest_post_ack, &[])
        .await
        .unwrap()
        .expect("commit token");
    assert_eq!(ack_2.last_sequence, 2);

    // Mid-compaction worker loss: drop worker-a before any manifest generation is published.
    let pre_failover_snap = metadata.snapshot(&shard).await.unwrap();
    assert_eq!(pre_failover_snap.cursor, 2);
    assert!(pre_failover_snap.manifest.is_none());

    // Advance deterministic clock past TTL and bump cell placement fence to cell-b epoch 2.
    clock.advance_ms(1_150);
    let promoted_json = serde_json::json!({
        "tenant-a": {
            "org_id": "tenant-a",
            "cell_id": "cell-b",
            "placement_version": 2,
            "writer_fence_epoch": 2
        }
    })
    .to_string();
    fence_a.reload_from_json(promoted_json.as_bytes()).unwrap();
    fence_b.reload_from_json(promoted_json.as_bytes()).unwrap();

    // Standby promotes cleanly with bumped lease epoch.
    let lease_b = sup_b.step().await.remove(&shard).unwrap().unwrap();
    assert!(lease_b.epoch > lease_a.epoch);
    let w_b = metadata
        .claim_writer_for_lease_preserve_fences(&shard, Some(2), &lease_b.owner, lease_b.epoch)
        .await
        .unwrap();

    // Old writer fails closed on both placement fence and conditional slot commit.
    assert!(matches!(
        fence_a.resolve_write_fence("tenant-a"),
        Err(Error::Fenced)
    ));
    let (stale_batch, stale_digest) =
        make_batch(&shard, "req-stale", "k-stale", [0.0, 0.0, 1.0, 0.0]);
    let stale_err = metadata
        .commit_slot(&shard, &w_a, &stale_batch, &stale_digest, &[])
        .await
        .expect_err("stale writer must be rejected");
    assert!(
        matches!(stale_err, Error::Fenced | Error::GenerationConflict),
        "stale writer must be fenced or conflicted, got {stale_err:?}"
    );

    // Standby continues writing and preserves exact parity with all acknowledged mutations.
    let (batch_3, digest_3) = make_batch(&shard, "req-3-standby", "k-3", [0.0, 0.0, 0.0, 1.0]);
    let ack_3 = metadata
        .commit_slot(&shard, &w_b, &batch_3, &digest_3, &[])
        .await
        .unwrap()
        .expect("commit token");
    assert_eq!(ack_3.last_sequence, 3);

    // Verify all 3 committed WAL entries are durably present with exact sequence continuity.
    let final_snap = metadata.snapshot(&shard).await.unwrap();
    assert_eq!(final_snap.cursor, 3);
    assert_eq!(final_snap.wal.len(), 3);
    assert_eq!(final_snap.wal[0].token.last_sequence, 1);
    assert_eq!(final_snap.wal[1].token.last_sequence, 2);
    assert_eq!(final_snap.wal[2].token.last_sequence, 3);
}

#[tokio::test]
async fn interrupted_key_rotation_preserves_old_key_reads_and_blocks_downgrade() {
    let ctx = enc_context("tenant-rot", "shard-00");
    let v1_json = key_profile_json(
        "tenant-rot",
        "v1",
        vec![classical_key_version_json("v1", 0x11)],
    );
    let profile = KeyProfile::from_json(&v1_json).await.unwrap();
    let stale_reader =
        EnvelopeCodec::new(profile.keys()).with_dek_cache(16, Duration::from_secs(60));

    let ct_v1 = profile
        .codec
        .encrypt(&ctx, b"acked-under-v1")
        .await
        .unwrap();
    assert_eq!(
        inspect_envelope(&ct_v1).unwrap().algorithm,
        EnvelopeAlgorithm::Aes256GcmV1
    );
    assert_eq!(
        stale_reader.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
        b"acked-under-v1"
    );

    // Interrupted / malformed reload JSON must fail closed without losing v1 readability.
    assert!(profile.reload_from_json(b"{partial-json").await.is_err());
    let mutated_v1_json = key_profile_json(
        "tenant-rot",
        "v1",
        vec![classical_key_version_json("v1", 0x99)],
    );
    assert!(profile.reload_from_json(&mutated_v1_json).await.is_err());
    assert_eq!(profile.keys().unwrap_epoch(), 0);
    assert_eq!(
        stale_reader.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
        b"acked-under-v1"
    );

    // Complete rotation from classical v1 (alg_id=1) to hybrid v2 (alg_id=2), keeping v1.
    let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
    let v2_json = key_profile_json(
        "tenant-rot",
        "v2",
        vec![
            classical_key_version_json("v1", 0x11),
            hybrid_key_version_json("v2", 0x22, &sk_v2),
        ],
    );
    profile.reload_from_json(&v2_json).await.unwrap();
    assert_eq!(profile.keys().unwrap_epoch(), 1);

    let ct_v2 = profile
        .codec
        .encrypt(&ctx, b"acked-under-v2")
        .await
        .unwrap();
    assert_eq!(
        inspect_envelope(&ct_v2).unwrap().algorithm,
        EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
    );

    // Both the existing reader and a restarted reader initialized from v2 config read v1 and v2.
    let restarted = KeyProfile::from_json(&v2_json).await.unwrap();
    for codec in [&profile.codec, &stale_reader, &restarted.codec] {
        assert_eq!(
            codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"acked-under-v1"
        );
        assert_eq!(
            codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"acked-under-v2"
        );
    }

    // Downgrade back to classical-only must fail closed.
    let downgrade_json = key_profile_json(
        "tenant-rot",
        "v3",
        vec![
            classical_key_version_json("v1", 0x11),
            classical_key_version_json("v3", 0x33),
        ],
    );
    assert!(profile.reload_from_json(&downgrade_json).await.is_err());
    assert_eq!(profile.keys().unwrap_epoch(), 1);
}

#[tokio::test]
async fn interrupted_format_upgrade_allows_legacy_rollback_reads_and_rejects_unknown_versions() {
    let shard = index_id("tenant-upg", "shard-00");
    let schema = test_schema();
    let records = sample_versioned_docs();

    // Legacy writer persists canonical descriptor-free record pages.
    let legacy_pages = encode_canonical_pages(
        &shard,
        &schema,
        records.len() as u64,
        &records,
        &[RecordPageRange::new(
            "doc-00".into(),
            "doc-03".into(),
            u64::MAX,
        )],
    )
    .unwrap();
    let (legacy_bytes, _) = &legacy_pages[0];

    // Newer writer emits S3PF\x01 + EnvelopeRangeDescriptor in a staging pass before crash.
    let rows: Vec<VersionedDocument> = records.values().cloned().collect();
    let page_ref = ObjectRef {
        key: "v1/tenants/tenant-upg/indexes/shard-00/checkpoints/p-1/page".into(),
        sha256: sha256_hex(legacy_bytes),
        bytes: legacy_bytes.len() as u64,
    };
    let layout_sha = compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
        index: &shard,
        schema: &schema,
        l0: 0,
        watermark: 4,
        clusters: &[PostingFilterClusterBinding {
            row_count: rows.len() as u32,
            posting_pages: &[page_ref],
            posting_row_offsets: &[0],
        }],
    });
    let staged_filter = encode_posting_filter_index(
        0,
        4,
        layout_sha,
        &[PostingFilterClusterInput {
            rows: &rows,
            posting_row_offsets: &[0],
        }],
        PostingFilterEncodeOptions::default(),
    )
    .unwrap()
    .expect("staged filter");
    assert_eq!(&staged_filter[..5], POSTING_FILTER_MAGIC);

    // Rollback reader decodes legacy canonical pages cleanly with zero dependency on staged artifacts.
    let decoded = decode_canonical_page(legacy_bytes, &shard, &schema, 4).unwrap();
    assert_eq!(decoded.records().len(), records.len());
    for (idx, record) in decoded.records().iter().enumerate() {
        assert_eq!(record.document.key, format!("doc-{idx:02}"));
    }

    // Unknown future format versions must fail closed across canonical pages, posting filters,
    // and detached range descriptors.
    let mut future_page: serde_json::Value = serde_json::from_slice(legacy_bytes).unwrap();
    future_page["format_version"] = serde_json::json!(FORMAT_VERSION + 1);
    let future_page_bytes = serde_json::to_vec(&future_page).unwrap();
    let page_err: Error = decode_canonical_page(&future_page_bytes, &shard, &schema, 4)
        .err()
        .expect("future canonical page version must fail")
        .into();
    assert!(
        matches!(page_err, Error::Corrupt(_) | Error::Invalid(_)),
        "future canonical page version must reject, got {page_err:?}"
    );

    let mut future_filter = staged_filter.to_vec();
    future_filter[4] = 2; // S3PF\x02
    let filter_err: Error =
        decode_posting_filter_index(Bytes::from(future_filter), 0, 4, layout_sha)
            .unwrap_err()
            .into();
    assert!(
        matches!(filter_err, Error::Corrupt(_)),
        "unknown posting filter version must fail closed as Corrupt, got {filter_err:?}"
    );

    let future_desc = serde_json::json!({
        "version": ENVELOPE_RANGE_DESCRIPTOR_VERSION + 1,
        "encoded_bytes": 128,
        "plaintext_bytes": 64,
        "object_sha256": "c".repeat(64),
        "header_sha256": "d".repeat(64),
        "header_b64": "UzNTRQ==",
    });
    assert!(serde_json::from_value::<EnvelopeRangeDescriptor>(future_desc).is_err());
}
