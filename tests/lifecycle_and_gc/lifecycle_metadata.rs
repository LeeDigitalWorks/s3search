use s3search::{
    Error, Result,
    metadata::{Clock, CommitRequest, Metadata, memory::MemoryMetadata},
    model::*,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
struct ManualClock(AtomicU64);
impl Clock for ManualClock {
    fn now_ms(&self) -> Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}
impl ManualClock {
    fn advance(&self, ms: u64) {
        self.0.fetch_add(ms, Ordering::SeqCst);
    }
}
fn id(name: &str) -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: name.into(),
    }
}
fn object(name: &str) -> ObjectRef {
    ObjectRef {
        key: format!("synthetic/{name}"),
        sha256: "a".repeat(64),
        bytes: 32,
    }
}
fn manifest(generation: u64, cursor: u64) -> ManifestRef {
    ManifestRef {
        format_version: 1,
        generation,
        indexed_through: cursor,
        object: object(&format!("manifest_{generation}")),
    }
}
async fn commit(m: &dyn Metadata, id: &IndexId, w: &WriterToken, name: &str) -> CommitToken {
    m.commit(CommitRequest {
        id,
        writer: w,
        schema_version: 1,
        request_id: name,
        digest: &"b".repeat(64),
        object: &object(name),
        mutation_count: 1,
    })
    .await
    .unwrap()
}
async fn contract(m: Arc<dyn Metadata>, clock: Arc<ManualClock>) {
    let i = id("jobs");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    commit(m.as_ref(), &i, &w, "one").await;
    let job = m.enqueue_job(&i, "job_one").await.unwrap();
    assert_eq!(job.base.cursor, 1);
    commit(m.as_ref(), &i, &w, "two").await;
    assert_eq!(
        m.enqueue_job(&i, "job_one").await.unwrap(),
        job,
        "enqueue retry must retain original base"
    );
    let first = m
        .claim_job(&i, "job_one", "worker", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(first.snapshot.cursor, 1);
    assert_eq!(first.snapshot.wal.len(), 1);
    assert!(matches!(
        m.claim_job(&i, "job_one", "other", Duration::from_secs(30))
            .await,
        Err(Error::Fenced)
    ));
    clock.advance(30_000);
    let expired_publish = m.publish_job_manifest(&first.token, &manifest(1, 1)).await;
    assert!(
        matches!(expired_publish, Err(Error::LeaseExpired)),
        "expired publication returned {expired_publish:?}"
    );
    assert_eq!(
        m.lifecycle_view(&i).await.unwrap().jobs[0].record.phase,
        JobPhase::Running,
        "expired claim still protects base"
    );
    let second = m
        .claim_job(&i, "job_one", "other", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(second.token.epoch, 2);
    assert!(matches!(
        m.publish_job_manifest(&first.token, &manifest(1, 1)).await,
        Err(Error::Fenced)
    ));
    let takeover = m.claim_writer(&i, "takeover").await.unwrap();
    assert!(matches!(
        m.publish_job_manifest(&second.token, &manifest(1, 2)).await,
        Err(Error::Invalid(_))
    ));
    assert!(m.snapshot(&i).await.unwrap().manifest.is_none());
    assert_eq!(
        m.publish_job_manifest(&second.token, &manifest(1, 1))
            .await
            .unwrap(),
        manifest(1, 1)
    );
    commit(m.as_ref(), &i, &takeover, "three").await;
    m.enqueue_job(&i, "job_two").await.unwrap();
    let third = m
        .claim_job(&i, "job_two", "other", Duration::from_secs(30))
        .await
        .unwrap();
    m.publish_job_manifest(&third.token, &manifest(2, 3))
        .await
        .unwrap();
    assert_eq!(
        m.publish_job_manifest(&second.token, &manifest(1, 1))
            .await
            .unwrap(),
        manifest(1, 1)
    );
    assert_eq!(
        m.snapshot(&i).await.unwrap().manifest.unwrap().generation,
        2
    );
    assert!(
        matches!(
            m.publish_job_manifest(&first.token, &manifest(1, 1)).await,
            Err(Error::Fenced)
        ),
        "completed retry requires original winning token"
    );
    m.enqueue_job(&i, "job_three").await.unwrap();
    m.enqueue_job(&i, "job_four").await.unwrap();
    let a = m
        .claim_job(&i, "job_three", "a", Duration::from_secs(30))
        .await
        .unwrap();
    let b = m
        .claim_job(&i, "job_four", "b", Duration::from_secs(30))
        .await
        .unwrap();
    let proposed = manifest(3, 3);
    let (ra, rb) = tokio::join!(
        m.publish_job_manifest(&a.token, &proposed),
        m.publish_job_manifest(&b.token, &proposed)
    );
    assert!(matches!(
        (&ra, &rb),
        (Ok(_), Err(Error::GenerationConflict)) | (Err(Error::GenerationConflict), Ok(_))
    ));
    let loser = if ra.is_err() { &a.token } else { &b.token };
    assert_eq!(
        m.fail_job(loser, JobFailure::GenerationConflict)
            .await
            .unwrap()
            .phase,
        JobPhase::Failed
    );
    assert_eq!(
        m.fail_job(loser, JobFailure::GenerationConflict)
            .await
            .unwrap()
            .failure,
        Some(JobFailure::GenerationConflict)
    );
    let pinid = uuid::Uuid::new_v4().to_string();
    let pin = m
        .acquire_pin(&i, &pinid, PinKind::Reader, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(pin.snapshot.cursor, 3);
    let duplicate = m
        .acquire_pin(&i, &pinid, PinKind::Reader, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(pin.token, duplicate.token);
    assert!(matches!(
        m.acquire_pin(&i, &pinid, PinKind::Checkpoint, Duration::from_secs(30))
            .await,
        Err(Error::IdempotencyConflict)
    ));
    clock.advance(29_000);
    let renewed = m
        .renew_pin(&pin.token, Duration::from_secs(30))
        .await
        .unwrap();
    clock.advance(1000);
    assert!(renewed.expires_at_ms > pin.token.expires_at_ms);
    m.validate_pin(&pin.token).await.unwrap();
    m.release_pin(&pin.token).await.unwrap();
    assert!(matches!(
        m.validate_pin(&pin.token).await,
        Err(Error::Fenced)
    ));
    let replacement = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(replacement.token.slot, pin.token.slot);
    assert!(replacement.token.epoch > pin.token.epoch);
    assert!(matches!(
        m.validate_pin(&pin.token).await,
        Err(Error::Fenced)
    ));
    m.validate_pin(&replacement.token).await.unwrap();
    let expired_reader = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    clock.advance(30_000);
    assert!(matches!(
        m.validate_pin(&expired_reader.token).await,
        Err(Error::LeaseExpired)
    ));
    m.release_pin(&expired_reader.token).await.unwrap();
    let remaining = m.lifecycle_view(&i).await.unwrap().pins;
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].token, replacement.token);
    for ttl in [Duration::from_secs(29), Duration::from_secs(301)] {
        assert!(matches!(
            m.acquire_pin(&i, &uuid::Uuid::new_v4().to_string(), PinKind::Reader, ttl)
                .await,
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        m.acquire_pin(&i, "not_uuid", PinKind::Reader, Duration::from_secs(30))
            .await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        m.lifecycle_view(&i).await.unwrap().retained_manifests.len(),
        3
    );
}
#[tokio::test]
async fn lifecycle_memory_contract() {
    let clock = Arc::new(ManualClock(AtomicU64::new(1000)));
    contract(Arc::new(MemoryMetadata::with_clock(clock.clone())), clock).await;
}
#[tokio::test]
async fn lifecycle_capacity_and_invalid_requests_do_not_mutate() {
    let clock = Arc::new(ManualClock(AtomicU64::new(1000)));
    let m = MemoryMetadata::with_clock(clock.clone());
    let i = id("capacity");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    for n in 0..MAX_JOBS {
        m.enqueue_job(&i, &format!("job_{n}")).await.unwrap();
    }
    assert!(matches!(
        m.enqueue_job(&i, "overflow").await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(m.lifecycle_view(&i).await.unwrap().jobs.len(), 64);
    let mut pins = Vec::new();
    for _ in 0..MAX_PIN_SLOTS {
        pins.push(
            m.acquire_pin(
                &i,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                Duration::from_secs(30),
            )
            .await
            .unwrap(),
        );
    }
    assert!(matches!(
        m.acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30)
        )
        .await,
        Err(Error::Capacity(_))
    ));
    m.release_pin(&pins[0].token).await.unwrap();
    m.acquire_pin(
        &i,
        &uuid::Uuid::new_v4().to_string(),
        PinKind::Reader,
        Duration::from_secs(300),
    )
    .await
    .unwrap();
    assert_eq!(m.lifecycle_view(&i).await.unwrap().pins.len(), 128);
    clock.0.store(u64::MAX - 1, Ordering::SeqCst);
    assert!(matches!(
        m.acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30)
        )
        .await,
        Err(Error::Invalid(_))
    ));
}
#[tokio::test]
async fn expired_identity_reacquired_in_another_slot_is_valid() {
    let clock = Arc::new(ManualClock(AtomicU64::new(1000)));
    let m = MemoryMetadata::with_clock(clock.clone());
    let i = id("expired_identity");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let a = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(300),
        )
        .await
        .unwrap();
    let bid = uuid::Uuid::new_v4().to_string();
    let b = m
        .acquire_pin(&i, &bid, PinKind::Reader, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(b.token.slot, 1);
    m.release_pin(&a.token).await.unwrap();
    clock.advance(30_000);
    let newer = m
        .acquire_pin(&i, &bid, PinKind::Reader, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(newer.token.slot, 0);
    m.validate_pin(&newer.token).await.unwrap();
    assert!(matches!(
        m.validate_pin(&b.token).await,
        Err(Error::LeaseExpired)
    ));
    let view = m.lifecycle_view(&i).await.unwrap();
    assert_eq!(view.pins.len(), 2);
    assert!(view.pins.iter().any(|p| p.token == newer.token));
}
#[tokio::test]
async fn released_pin_slots_have_no_lifetime_acquisition_limit() {
    let m = MemoryMetadata::new();
    let i = id("reuse");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let mut first = None;
    for epoch in 1..=4097 {
        let pin = m
            .acquire_pin(
                &i,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                Duration::from_secs(30),
            )
            .await
            .unwrap();
        assert_eq!(pin.token.slot, 0);
        assert_eq!(pin.token.epoch, epoch);
        if first.is_none() {
            first = Some(pin.token.clone());
        }
        m.release_pin(&pin.token).await.unwrap();
    }
    assert!(matches!(
        m.validate_pin(&first.unwrap()).await,
        Err(Error::Fenced)
    ));
    assert!(m.lifecycle_view(&i).await.unwrap().pins.is_empty());
}

async fn compaction_contract(m: Arc<dyn Metadata>) {
    use s3search::metadata::{PublishManifestRequest, RetirementRequest};
    let i = id("compaction");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    let make_object = |name: &str| ObjectRef {
        key: format!("v1/tenants/{}/indexes/{}/wal/{name}", i.tenant, i.index),
        sha256: "a".repeat(64),
        bytes: 32,
    };
    for n in 0..MAX_WAL_BATCHES {
        let name = format!("batch_{n}");
        let o = make_object(&name);
        m.commit(CommitRequest {
            id: &i,
            writer: &w,
            schema_version: 1,
            request_id: &name,
            digest: &"b".repeat(64),
            object: &o,
            mutation_count: 256,
        })
        .await
        .unwrap();
    }
    let old_pin = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    let oldjob = m.enqueue_job(&i, "old_job").await.unwrap();
    assert_eq!(oldjob.base.manifest, None);
    let c = (MAX_WAL_BATCHES * 256) as u64;
    let first = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: c,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(PublishManifestRequest {
        id: &i,
        writer: &w,
        expected_generation: 0,
        manifest: &first,
    })
    .await
    .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let t = m
        .compact_index(&i, &uuid::Uuid::new_v4().to_string(), rev)
        .await
        .unwrap();
    assert_eq!(t.wal_floor, 0);
    assert!(t.objects.is_empty());
    m.complete_retirement_ticket(&i, &t.ticket_id)
        .await
        .unwrap();
    m.release_pin(&old_pin.token).await.unwrap();
    let claim = m
        .claim_job(&i, "old_job", "worker", Duration::from_secs(30))
        .await
        .unwrap();
    m.fail_job(&claim.token, JobFailure::Dependency)
        .await
        .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let tid = uuid::Uuid::new_v4().to_string();
    let ticket = m.compact_index(&i, &tid, rev).await.unwrap();
    assert_eq!(ticket.wal_floor, c);
    assert_eq!(ticket.objects.len(), 256);
    let s = m.snapshot(&i).await.unwrap();
    assert_eq!(s.wal_floor, c);
    assert!(s.wal.is_empty());
    assert_eq!(s.cursor, c);
    assert!(m.lifecycle_view(&i).await.unwrap().jobs.is_empty());
    assert_eq!(m.job(&i, "old_job").await.unwrap().phase, JobPhase::Failed);
    assert_eq!(
        m.enqueue_job(&i, "old_job").await.unwrap().phase,
        JobPhase::Failed,
        "archived identity cannot requeue"
    );
    assert_eq!(
        m.compact_index(&i, &tid, rev).await.unwrap(),
        ticket,
        "same ticket identity reconciles before stale revision"
    );
    assert_eq!(m.compact_index(&i, &tid, rev + 1).await.unwrap(), ticket);
    assert_eq!(m.compact_current(&i, &tid).await.unwrap(), ticket);
    assert_eq!(
        m.lookup_request(&i, "batch_0", &"b".repeat(64))
            .await
            .unwrap()
            .unwrap()
            .first_sequence,
        1
    );
    assert!(matches!(
        m.lookup_request(&i, "batch_0", &"c".repeat(64)).await,
        Err(Error::IdempotencyConflict)
    ));
    let o = make_object("next");
    let token = m
        .commit(CommitRequest {
            id: &i,
            writer: &w,
            schema_version: 1,
            request_id: "next",
            digest: &"b".repeat(64),
            object: &o,
            mutation_count: 1,
        })
        .await
        .unwrap();
    assert_eq!(token.first_sequence, c + 1);
    assert!(matches!(
        m.compact_index(&i, &uuid::Uuid::new_v4().to_string(), rev)
            .await,
        Err(Error::GenerationConflict)
    ));
    assert!(matches!(
        m.complete_retirement_ticket(&i, &tid).await,
        Err(Error::Invalid(_))
    ));
    for next in 0..ticket.objects.len() {
        m.advance_retirement_ticket(&i, &tid, next).await.unwrap();
        m.advance_retirement_ticket(&i, &tid, next).await.unwrap();
    }
    m.complete_retirement_ticket(&i, &tid).await.unwrap();
    assert!(m.retirement_ticket(&i, &tid).await.unwrap().completed);
    let mut second = first.clone();
    second.generation = 2;
    second.indexed_through = c + 1;
    second.object.key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
        i.tenant,
        i.index,
        uuid::Uuid::new_v4()
    );
    m.publish_manifest(PublishManifestRequest {
        id: &i,
        writer: &w,
        expected_generation: 1,
        manifest: &second,
    })
    .await
    .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let rt = uuid::Uuid::new_v4().to_string();
    let generations = [1];
    let refs = [first.object.clone()];
    let request = RetirementRequest {
        id: &i,
        ticket_id: &rt,
        expected_revision: rev,
        generations: &generations,
        objects: &refs,
    };
    let retired = m.retire_manifests(request).await.unwrap();
    assert_eq!(retired.generations, vec![1]);
    assert_eq!(
        m.lifecycle_view(&i).await.unwrap().retained_manifests,
        vec![second.clone()]
    );
    assert_eq!(m.retire_manifests(request).await.unwrap(), retired);
    assert!(matches!(
        m.publish_manifest(PublishManifestRequest {
            id: &i,
            writer: &w,
            expected_generation: 0,
            manifest: &first
        })
        .await,
        Err(Error::GenerationConflict)
    ));
    let mut revived = first.clone();
    revived.generation = 3;
    revived.indexed_through = c + 1;
    assert!(matches!(
        m.publish_manifest(PublishManifestRequest {
            id: &i,
            writer: &w,
            expected_generation: 2,
            manifest: &revived
        })
        .await,
        Err(Error::GenerationConflict)
    ));
    m.advance_retirement_ticket(&i, &rt, 0).await.unwrap();
    m.complete_retirement_ticket(&i, &rt).await.unwrap();
    for n in 0..65 {
        let name = format!("cycle_{n}");
        m.enqueue_job(&i, &name).await.unwrap();
        let claim = m
            .claim_job(&i, &name, "worker", Duration::from_secs(30))
            .await
            .unwrap();
        m.fail_job(&claim.token, JobFailure::Dependency)
            .await
            .unwrap();
        let rev = m.lifecycle_view(&i).await.unwrap().revision;
        let tid = uuid::Uuid::new_v4().to_string();
        let ticket = m.compact_index(&i, &tid, rev).await.unwrap();
        for next in 0..ticket.objects.len() {
            m.advance_retirement_ticket(&i, &tid, next).await.unwrap();
        }
        m.complete_retirement_ticket(&i, &tid).await.unwrap();
    }
    assert_eq!(m.job(&i, "cycle_0").await.unwrap().phase, JobPhase::Failed);
    assert_eq!(m.job(&i, "cycle_64").await.unwrap().phase, JobPhase::Failed);
    assert!(m.lifecycle_view(&i).await.unwrap().jobs.is_empty());
}
#[tokio::test]
async fn memory_compaction_receipts_retirement_and_job_capacity_recovery() {
    compaction_contract(Arc::new(MemoryMetadata::new())).await;
}

async fn generation_retention_contract(m: Arc<dyn Metadata>) {
    use s3search::metadata::{PublishManifestRequest, RetirementRequest};
    let i = id("generation_reuse");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    let mut prior: Option<ManifestRef> = None;
    for generation in 1..=258 {
        let current = ManifestRef {
            format_version: 1,
            generation,
            indexed_through: 0,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                    i.tenant,
                    i.index,
                    uuid::Uuid::new_v4()
                ),
                sha256: "a".repeat(64),
                bytes: 32,
            },
        };
        m.publish_manifest(PublishManifestRequest {
            id: &i,
            writer: &w,
            expected_generation: generation - 1,
            manifest: &current,
        })
        .await
        .unwrap();
        if let Some(old) = prior {
            let rev = m.lifecycle_view(&i).await.unwrap().revision;
            let tid = uuid::Uuid::new_v4().to_string();
            m.retire_manifests(RetirementRequest {
                id: &i,
                ticket_id: &tid,
                expected_revision: rev,
                generations: &[old.generation],
                objects: &[old.object],
            })
            .await
            .unwrap();
            m.advance_retirement_ticket(&i, &tid, 0).await.unwrap();
            m.complete_retirement_ticket(&i, &tid).await.unwrap();
        }
        prior = Some(current);
    }
    let view = m.lifecycle_view(&i).await.unwrap();
    assert_eq!(view.retained_manifests.len(), 1);
    assert_eq!(view.current.manifest.unwrap().generation, 258);
    assert!(view.pending_tickets.is_empty());
}
#[tokio::test]
async fn generation_is_monotonic_without_lifetime_capacity_limit() {
    generation_retention_contract(Arc::new(MemoryMetadata::new())).await;
}

async fn reap_contract(m: Arc<dyn Metadata>, clock: Arc<ManualClock>) {
    let i = id("reader_reap");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let reader = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    let checkpoint = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    let before = clock.now_ms().unwrap();
    clock.advance(30_000);
    let revision = m.lifecycle_view(&i).await.unwrap().revision;
    assert_eq!(m.reap_expired_readers(&i).await.unwrap(), 1);
    assert!(m.lifecycle_view(&i).await.unwrap().revision > revision);
    let reaped_revision = m.lifecycle_view(&i).await.unwrap().revision;
    assert_eq!(m.reap_expired_readers(&i).await.unwrap(), 0);
    assert_eq!(
        m.lifecycle_view(&i).await.unwrap().revision,
        reaped_revision
    );
    clock.0.store(before, Ordering::SeqCst);
    assert!(matches!(
        m.validate_pin(&reader.token).await,
        Err(Error::Fenced)
    ));
    m.validate_pin(&checkpoint.token).await.unwrap();
    let view = m.lifecycle_view(&i).await.unwrap();
    assert_eq!(view.pins.len(), 1);
    assert_eq!(view.pins[0].token, checkpoint.token);
}
#[tokio::test]
async fn reader_reaping_does_not_revive_after_clock_rollback() {
    let clock = Arc::new(ManualClock(AtomicU64::new(1000)));
    reap_contract(Arc::new(MemoryMetadata::with_clock(clock.clone())), clock).await;
}
async fn pending_cursor_contract(m: Arc<dyn Metadata>) -> String {
    let i = id("pending_cursor");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let writer = m.claim_writer(&i, "writer").await.unwrap();
    for name in ["one", "two"] {
        m.commit(CommitRequest {
            id: &i,
            writer: &writer,
            schema_version: 1,
            request_id: name,
            digest: &"b".repeat(64),
            object: &ObjectRef {
                key: format!("v1/tenants/{}/indexes/{}/wal/{name}", i.tenant, i.index),
                sha256: "a".repeat(64),
                bytes: 32,
            },
            mutation_count: 1,
        })
        .await
        .unwrap();
    }
    let mf = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 2,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(s3search::metadata::PublishManifestRequest {
        id: &i,
        writer: &writer,
        expected_generation: 0,
        manifest: &mf,
    })
    .await
    .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let tid = uuid::Uuid::new_v4().to_string();
    m.compact_index(&i, &tid, rev).await.unwrap();
    assert!(matches!(
        m.advance_retirement_ticket(&i, &tid, 1).await,
        Err(Error::GenerationConflict)
    ));
    m.advance_retirement_ticket(&i, &tid, 0).await.unwrap();
    m.advance_retirement_ticket(&i, &tid, 0).await.unwrap();
    assert_eq!(m.retirement_ticket(&i, &tid).await.unwrap().next_object, 1);
    assert!(matches!(
        m.complete_retirement_ticket(&i, &tid).await,
        Err(Error::Invalid(_))
    ));
    tid
}
#[tokio::test]
async fn deletion_cursor_is_atomic_and_retry_safe() {
    let m = Arc::new(MemoryMetadata::new());
    let tid = pending_cursor_contract(m.clone()).await;
    m.advance_retirement_ticket(&id("pending_cursor"), &tid, 1)
        .await
        .unwrap();
    m.complete_retirement_ticket(&id("pending_cursor"), &tid)
        .await
        .unwrap();
    assert!(
        m.retirement_ticket(&id("pending_cursor"), &tid)
            .await
            .unwrap()
            .completed
    );
}

async fn claim_rotation_contract(m: Arc<dyn Metadata>, clock: Arc<ManualClock>) {
    let i = id("claim_rotation");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    m.enqueue_job(&i, "job").await.unwrap();
    let mut first = None;
    for epoch in 1..=258 {
        let claimed = m
            .claim_job(&i, "job", "worker", Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(claimed.token.epoch, epoch);
        if first.is_none() {
            first = Some(claimed.token);
        }
        clock.advance(30_000);
    }
    assert!(matches!(
        m.fail_job(&first.unwrap(), JobFailure::Dependency).await,
        Err(Error::Fenced)
    ));
    assert_eq!(m.job(&i, "job").await.unwrap().claim.unwrap().epoch, 258);
}
#[tokio::test]
async fn claims_recover_beyond_old_history_capacity() {
    let clock = Arc::new(ManualClock(AtomicU64::new(1000)));
    claim_rotation_contract(Arc::new(MemoryMetadata::with_clock(clock.clone())), clock).await;
}

async fn long_identity_compaction_contract(m: Arc<dyn Metadata>) {
    let i = IndexId {
        tenant: "t".repeat(128),
        index: "i".repeat(128),
    };
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    for n in 0..256 {
        m.commit(CommitRequest {
            id: &i,
            writer: &w,
            schema_version: 1,
            request_id: &format!("request_{n}"),
            digest: &"a".repeat(64),
            object: &ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/wal/{}",
                    i.tenant,
                    i.index,
                    uuid::Uuid::new_v4()
                ),
                sha256: "b".repeat(64),
                bytes: 32,
            },
            mutation_count: 1,
        })
        .await
        .unwrap();
    }
    let mf = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 256,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "b".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(s3search::metadata::PublishManifestRequest {
        id: &i,
        writer: &w,
        expected_generation: 0,
        manifest: &mf,
    })
    .await
    .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let first = m
        .compact_index(&i, &uuid::Uuid::new_v4().to_string(), rev)
        .await
        .unwrap();
    assert!(
        first.wal_floor > 0 && first.wal_floor < 256,
        "first ticket must split long references"
    );
    assert!(serde_json::to_vec(&first).unwrap().len() < 90_000);
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let second = m
        .compact_index(&i, &uuid::Uuid::new_v4().to_string(), rev)
        .await
        .unwrap();
    assert_eq!(second.wal_floor, 256);
    assert_eq!(first.objects.len() + second.objects.len(), 256);
    assert!(m.snapshot(&i).await.unwrap().wal.is_empty());
}
#[tokio::test]
async fn long_index_id_compaction_makes_bounded_prefix_progress() {
    long_identity_compaction_contract(Arc::new(MemoryMetadata::new())).await;
}

async fn concurrent_compaction_commit_contract(m: Arc<dyn Metadata>) {
    let i = id("compact_race");
    m.create_index(
        &i,
        &IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        },
    )
    .await
    .unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    let object = |name: &str| ObjectRef {
        key: format!("v1/tenants/{}/indexes/{}/wal/{name}", i.tenant, i.index),
        sha256: "a".repeat(64),
        bytes: 32,
    };
    m.commit(CommitRequest {
        id: &i,
        writer: &w,
        schema_version: 1,
        request_id: "one",
        digest: &"b".repeat(64),
        object: &object("one"),
        mutation_count: 1,
    })
    .await
    .unwrap();
    let mf = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 1,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(s3search::metadata::PublishManifestRequest {
        id: &i,
        writer: &w,
        expected_generation: 0,
        manifest: &mf,
    })
    .await
    .unwrap();
    let rev = m.lifecycle_view(&i).await.unwrap().revision;
    let tid = uuid::Uuid::new_v4().to_string();
    let barrier = tokio::sync::Barrier::new(2);
    let two = object("two");
    let digest = "b".repeat(64);
    let (compact, write) = tokio::join!(
        async {
            barrier.wait().await;
            m.compact_index(&i, &tid, rev).await
        },
        async {
            barrier.wait().await;
            m.commit(CommitRequest {
                id: &i,
                writer: &w,
                schema_version: 1,
                request_id: "two",
                digest: &digest,
                object: &two,
                mutation_count: 1,
            })
            .await
        }
    );
    assert_eq!(write.unwrap().last_sequence, 2);
    let s = m.snapshot(&i).await.unwrap();
    assert_eq!(s.cursor, 2);
    match compact {
        Ok(ticket) => {
            assert_eq!(ticket.wal_floor, 1);
            assert_eq!(s.wal_floor, 1);
            assert_eq!(s.wal.len(), 1);
            assert_eq!(s.wal[0].request_id, "two");
        }
        Err(Error::GenerationConflict) => {
            assert_eq!(s.wal_floor, 0);
            assert_eq!(s.wal.len(), 2);
            assert!(matches!(
                m.retirement_ticket(&i, &tid).await,
                Err(Error::NotFound)
            ));
            let ticket = m.compact_current(&i, &tid).await.unwrap();
            assert_eq!(ticket.wal_floor, 1);
            let current = m.snapshot(&i).await.unwrap();
            assert_eq!(current.wal.len(), 1);
            assert_eq!(current.wal[0].request_id, "two");
        }
        other => panic!("unexpected race outcome: {other:?}"),
    };
    assert_eq!(
        m.lookup_request(&i, "one", &digest)
            .await
            .unwrap()
            .unwrap()
            .first_sequence,
        1
    );
}
#[tokio::test]
async fn ingestion_racing_compaction_preserves_tail_and_original_receipt() {
    concurrent_compaction_commit_contract(Arc::new(MemoryMetadata::new())).await;
}
