use s3search::{
    Error,
    metadata::{CommitRequest, Metadata, PublishManifestRequest, memory::MemoryMetadata},
    model::*,
};
use std::sync::Arc;

fn id() -> IndexId {
    IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
fn object(digit: char, bytes: u64) -> ObjectRef {
    ObjectRef {
        key: format!("wal/{digit}"),
        sha256: digit.to_string().repeat(64),
        bytes,
    }
}
async fn commit(
    m: &dyn Metadata,
    w: &WriterToken,
    request: &str,
    object: &ObjectRef,
    count: usize,
) -> s3search::Result<CommitToken> {
    m.commit(CommitRequest {
        id: &id(),
        writer: w,
        schema_version: 1,
        request_id: request,
        digest: &object.sha256,
        object,
        mutation_count: count,
    })
    .await
}
#[tokio::test]
async fn concurrent_duplicate_commits_have_one_membership_and_original_token() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id(), &schema()).await.unwrap();
    let w = m.claim_writer(&id(), "writer").await.unwrap();
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let mut tasks = Vec::new();
    for _ in 0..2 {
        let m = m.clone();
        let w = w.clone();
        let barrier = barrier.clone();
        tasks.push(tokio::spawn(async move {
            barrier.wait().await;
            commit(&*m, &w, "duplicate", &object('a', 32), 2)
                .await
                .unwrap()
        }));
    }
    barrier.wait().await;
    let a = tasks.remove(0).await.unwrap();
    let b = tasks.remove(0).await.unwrap();
    assert_eq!(
        a,
        CommitToken {
            first_sequence: 1,
            last_sequence: 2
        }
    );
    assert_eq!(a, b);
    let s = m.snapshot(&id()).await.unwrap();
    assert_eq!(s.cursor, 2);
    assert_eq!(s.wal.len(), 1);
    commit(&*m, &w, "later", &object('b', 24), 1).await.unwrap();
    // Models successful metadata commit followed by a lost response and ownership transfer.
    let newer = m.claim_writer(&id(), "writer").await.unwrap();
    assert_eq!(newer.epoch, w.epoch + 1);
    assert_eq!(
        commit(&*m, &w, "duplicate", &object('a', 32), 2)
            .await
            .unwrap(),
        a
    );
    assert!(matches!(
        commit(&*m, &w, "new", &object('a', 32), 2).await,
        Err(Error::Fenced)
    ));
    assert!(matches!(
        commit(&*m, &newer, "duplicate", &object('b', 24), 1).await,
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(m.snapshot(&id()).await.unwrap().cursor, 3);
}
#[tokio::test]
async fn byte_and_batch_limits_reject_without_publishing() {
    for (name, batch_bytes, accepted) in
        [("bytes", MAX_BATCH_BYTES as u64, 16), ("batches", 16, 256)]
    {
        let m = MemoryMetadata::new();
        m.create_index(&id(), &schema()).await.unwrap();
        let w = m.claim_writer(&id(), "writer").await.unwrap();
        for n in 0..accepted {
            let token = commit(
                &m,
                &w,
                &format!("request_{n}"),
                &object('a', batch_bytes),
                1,
            )
            .await
            .unwrap();
            assert_eq!(token.last_sequence, n + 1, "{name}");
        }
        assert!(
            matches!(
                commit(&m, &w, "overflow", &object('a', batch_bytes), 1).await,
                Err(Error::Capacity(_))
            ),
            "{name}"
        );
        let s = m.snapshot(&id()).await.unwrap();
        assert_eq!(s.cursor, accepted, "{name}");
        assert_eq!(s.wal.len(), accepted as usize, "{name}");
        assert!(
            m.lookup_request(&id(), "overflow", &object('a', batch_bytes).sha256)
                .await
                .unwrap()
                .is_none(),
            "{name}"
        );
    }
}
#[tokio::test]
async fn invalid_inputs_and_unknown_resources_fail_before_mutation() {
    let m = MemoryMetadata::new();
    assert!(matches!(
        m.claim_writer(&id(), "owner").await,
        Err(Error::NotFound)
    ));
    m.create_index(&id(), &schema()).await.unwrap();
    m.create_index(&id(), &schema()).await.unwrap();
    let mut changed = schema();
    changed.dimension = 3;
    assert!(matches!(
        m.create_index(&id(), &changed).await,
        Err(Error::AlreadyExists)
    ));
    let w = m.claim_writer(&id(), "owner").await.unwrap();
    for (name, bytes, count) in [
        ("empty", 0, 1),
        (
            "oversize",
            s3search::storage::MAX_OBJECT_BYTES as u64 + 1,
            1,
        ),
        ("zero_mutations", 1, 0),
        ("many_mutations", 1, MAX_MUTATIONS + 1),
    ] {
        assert!(
            matches!(
                commit(&m, &w, name, &object('a', bytes), count).await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
    }
    for (name, key, hash, bytes) in [
        ("short_envelope", "wal/a", "a".repeat(64), 15),
        ("uppercase_hash", "wal/a", "A".repeat(64), 16),
        ("noncanonical", "wal//a", "a".repeat(64), 16),
        ("parent_path", "wal/../a", "a".repeat(64), 16),
    ] {
        let reference = ObjectRef {
            key: key.into(),
            sha256: hash,
            bytes,
        };
        assert!(
            matches!(
                commit(&m, &w, name, &reference, 1).await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
    }
    assert_eq!(m.snapshot(&id()).await.unwrap().cursor, 0);
    // Logical payload digest and physical envelope hash are independent valid hashes.
    let reference = object('b', s3search::storage::MAX_OBJECT_BYTES as u64);
    let token = m
        .commit(CommitRequest {
            id: &id(),
            writer: &w,
            schema_version: 1,
            request_id: "valid_max",
            digest: &"a".repeat(64),
            object: &reference,
            mutation_count: MAX_MUTATIONS,
        })
        .await
        .unwrap();
    assert_eq!(token.last_sequence, MAX_MUTATIONS as u64);
}
#[tokio::test]
async fn claims_are_bounded_and_same_owner_fences_old_instance() {
    let m = MemoryMetadata::new();
    m.create_index(&id(), &schema()).await.unwrap();
    for epoch in 1..=1024 {
        assert_eq!(m.claim_writer(&id(), "owner").await.unwrap().epoch, epoch);
    }
    assert!(matches!(
        m.claim_writer(&id(), "owner").await,
        Err(Error::Capacity(_))
    ));
}

fn manifest(generation: u64, indexed_through: u64, digit: char) -> ManifestRef {
    ManifestRef {
        format_version: FORMAT_VERSION,
        generation,
        indexed_through,
        object: object(digit, 32),
    }
}
async fn publish(
    m: &dyn Metadata,
    index: &IndexId,
    writer: &WriterToken,
    expected_generation: u64,
    manifest: &ManifestRef,
) -> s3search::Result<ManifestRef> {
    m.publish_manifest(PublishManifestRequest {
        id: index,
        writer,
        expected_generation,
        manifest,
    })
    .await
}
async fn commit_at(
    m: &dyn Metadata,
    index: &IndexId,
    writer: &WriterToken,
    request: &str,
    count: usize,
) -> s3search::Result<CommitToken> {
    let object = object('a', 32);
    m.commit(CommitRequest {
        id: index,
        writer,
        schema_version: 1,
        request_id: request,
        digest: &object.sha256,
        object: &object,
        mutation_count: count,
    })
    .await
}
async fn manifest_contract(m: Arc<dyn Metadata>) {
    let index = IndexId {
        tenant: "tenant".into(),
        index: "manifests".into(),
    };
    m.create_index(&index, &schema()).await.unwrap();
    let old = m.claim_writer(&index, "one").await.unwrap();
    let before = m.snapshot(&index).await.unwrap();
    assert!(before.manifest.is_none());
    assert_eq!(before.cursor, 0);
    let one = manifest(1, 0, 'a');
    assert_eq!(publish(&*m, &index, &old, 0, &one).await.unwrap(), one);
    assert_eq!(publish(&*m, &index, &old, 0, &one).await.unwrap(), one);
    commit_at(&*m, &index, &old, "batch_two", 2).await.unwrap();
    for (name, proposed, expected) in [
        ("mid_batch", manifest(2, 1, 'b'), 1),
        ("future_cursor", manifest(2, 3, 'b'), 1),
        ("zero_generation", manifest(0, 0, 'b'), 0),
        ("overflow_expected", manifest(2, 2, 'b'), u64::MAX),
    ] {
        assert!(
            matches!(
                publish(&*m, &index, &old, expected, &proposed).await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
        assert_eq!(
            m.snapshot(&index).await.unwrap().manifest,
            Some(one.clone()),
            "{name}"
        );
    }
    assert!(matches!(
        publish(&*m, &index, &old, 0, &manifest(1, 0, 'b')).await,
        Err(Error::GenerationConflict)
    ));
    let newer = m.claim_writer(&index, "two").await.unwrap();
    let two = manifest(2, 2, 'b');
    assert!(matches!(
        publish(&*m, &index, &old, 1, &two).await,
        Err(Error::Fenced)
    ));
    assert_eq!(publish(&*m, &index, &newer, 1, &two).await.unwrap(), two);
    // Lost response of an old publication reconciles even after takeover/new publication.
    assert_eq!(publish(&*m, &index, &old, 0, &one).await.unwrap(), one);
    assert_eq!(
        m.snapshot(&index).await.unwrap().manifest,
        Some(two.clone())
    );
    assert!(matches!(
        publish(&*m, &index, &newer, 2, &manifest(3, 0, 'c')).await,
        Err(Error::Invalid(_))
    ));
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let publisher = {
        let m = m.clone();
        let index = index.clone();
        let writer = newer.clone();
        let barrier = barrier.clone();
        tokio::spawn(async move {
            barrier.wait().await;
            publish(&*m, &index, &writer, 2, &manifest(3, 2, 'c')).await
        })
    };
    let committer = {
        let m = m.clone();
        let index = index.clone();
        let writer = newer.clone();
        let barrier = barrier.clone();
        tokio::spawn(async move {
            barrier.wait().await;
            commit_at(&*m, &index, &writer, "concurrent", 1).await
        })
    };
    barrier.wait().await;
    let racing = m.snapshot(&index).await.unwrap();
    assert_eq!(
        racing.wal.last().unwrap().token.last_sequence,
        racing.cursor
    );
    assert!(racing.manifest.unwrap().indexed_through <= racing.cursor);
    assert_eq!(publisher.await.unwrap().unwrap(), manifest(3, 2, 'c'));
    assert_eq!(committer.await.unwrap().unwrap().last_sequence, 3);
    let completed = m.snapshot(&index).await.unwrap();
    assert_eq!(completed.cursor, 3);
    assert_eq!(completed.wal.len(), 2);
    assert_eq!(completed.manifest, Some(manifest(3, 2, 'c')));
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let mut publishers = Vec::new();
    for digit in ['d', 'e'] {
        let m = m.clone();
        let index = index.clone();
        let writer = newer.clone();
        let barrier = barrier.clone();
        publishers.push(tokio::spawn(async move {
            barrier.wait().await;
            publish(&*m, &index, &writer, 3, &manifest(4, 3, digit)).await
        }));
    }
    barrier.wait().await;
    let a = publishers.remove(0).await.unwrap();
    let b = publishers.remove(0).await.unwrap();
    match (a, b) {
        (Ok(winner), Err(Error::GenerationConflict))
        | (Err(Error::GenerationConflict), Ok(winner)) => {
            assert_eq!(m.snapshot(&index).await.unwrap().manifest, Some(winner))
        }
        other => panic!("expected one generation winner: {other:?}"),
    }
    // Retained generation identities are bounded even when no new WAL is committed.
    for generation in 5..=MAX_MANIFEST_GENERATIONS {
        publish(
            &*m,
            &index,
            &newer,
            generation - 1,
            &manifest(generation, 3, 'a'),
        )
        .await
        .unwrap();
    }
    assert!(matches!(
        publish(
            &*m,
            &index,
            &newer,
            MAX_MANIFEST_GENERATIONS,
            &manifest(MAX_MANIFEST_GENERATIONS + 1, 3, 'a')
        )
        .await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(publish(&*m, &index, &old, 0, &one).await.unwrap(), one);
    let final_snapshot = m.snapshot(&index).await.unwrap();
    assert_eq!(final_snapshot.cursor, 3);
    assert_eq!(final_snapshot.wal.len(), 2);
    assert_eq!(
        final_snapshot.manifest.unwrap().generation,
        MAX_MANIFEST_GENERATIONS
    );
}
#[tokio::test]
async fn memory_manifest_fencing_generation_snapshot_and_retention() {
    manifest_contract(Arc::new(MemoryMetadata::new())).await;
}
#[test]
fn snapshot_requires_explicit_origin_fields() {
    let missing = serde_json::json!({
        "schema": {"version": 1, "dimension": 2, "metric": "cosine"},
        "cursor": 0,
        "wal": []
    });
    assert!(serde_json::from_value::<Snapshot>(missing.clone()).is_err());
    let mut explicit = missing;
    explicit["wal_floor"] = serde_json::json!(0);
    explicit["manifest"] = serde_json::Value::Null;
    let snapshot: Snapshot = serde_json::from_value(explicit.clone()).unwrap();
    assert_eq!(snapshot.wal_floor, 0);
    assert!(snapshot.manifest.is_none());
    for field in ["wal_floor", "manifest"] {
        let mut incomplete = explicit.clone();
        incomplete.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<Snapshot>(incomplete).is_err(),
            "{field}"
        );
    }
}
