use async_trait::async_trait;
use bytes::Bytes;
use object_store::{ObjectStoreExt, memory::InMemory, path::Path};
use s3search::{
    Error, Result,
    checkpoint::{checkpoint_references, save_checkpoint},
    lifecycle::{plan_gc, prepare_retirement, validate_retirement_ticket},
    model::*,
    storage::{BlobStore, ObjectStoreBlob, checksum},
    text::{TextArchive, TextFile},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "lifecycle".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn snapshot(manifest: Option<ManifestRef>) -> Snapshot {
    Snapshot {
        schema: schema(),
        wal_floor: 0,
        cursor: 0,
        wal: vec![],
        manifest,
        slot_cut: None,
    }
}
struct CountStore {
    inner: ObjectStoreBlob,
    reads: AtomicUsize,
}
#[async_trait]
impl BlobStore for CountStore {
    async fn put(&self, key: &str, payload: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, payload).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get(reference).await
    }
}
async fn fixture() -> (Arc<InMemory>, CountStore, LifecycleView) {
    let backend = Arc::new(InMemory::new());
    let store = CountStore {
        inner: ObjectStoreBlob::new(backend.clone()),
        reads: AtomicUsize::new(0),
    };
    let mut manifests = Vec::new();
    for generation in 1..=3 {
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "segment.store".into(),
                bytes: vec![generation as u8],
            }],
        };
        let object = save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &archive)
            .await
            .unwrap();
        manifests.push(ManifestRef {
            format_version: 1,
            generation,
            indexed_through: 0,
            object,
        });
    }
    let wal_key = format!(
        "v1/tenants/synthetic/indexes/lifecycle/wal/{}",
        uuid::Uuid::new_v4()
    );
    let object = store
        .put(
            &wal_key,
            Bytes::from_static(b"synthetic retained WAL reference payload"),
        )
        .await
        .unwrap();
    let wal = WalRef {
        object,
        token: CommitToken {
            first_sequence: 1,
            last_sequence: 1,
        },
        request_id: "retained_request".into(),
        digest: checksum(b"synthetic retained WAL reference payload"),
        slot: None,
    };
    let mut current = snapshot(Some(manifests[2].clone()));
    current.cursor = 1;
    current.wal = vec![wal];
    let pin = SnapshotPin {
        token: PinToken {
            index: id(),
            pin_id: "reader_pin".into(),
            slot: 0,
            epoch: 1,
            kind: PinKind::Reader,
            expires_at_ms: 10_000,
        },
        snapshot: snapshot(Some(manifests[0].clone())),
    };
    let job_snapshot = snapshot(Some(manifests[1].clone()));
    let job = JobView {
        record: JobRecord {
            job_id: "queued_job".into(),
            phase: JobPhase::Queued,
            base: JobBase {
                schema: schema(),
                cursor: 0,
                manifest: job_snapshot.manifest.clone(),
                expected_generation: 2,
                slot_cut: None,
            },
            claim: None,
            completed: None,
            failure: None,
        },
        snapshot: Some(job_snapshot),
    };
    (
        backend,
        store,
        LifecycleView {
            revision: 1,
            pending_tickets: vec![],
            current,
            retained_manifests: manifests,
            jobs: vec![job],
            pins: vec![pin],
        },
    )
}

#[tokio::test]
async fn current_reader_and_queued_job_closures_plus_all_wal_are_protected() {
    let (_, store, view) = fixture().await;
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.counts.protected_objects, 7);
    assert_eq!(report.counts.candidate_objects, 0);
    assert_eq!(report.counts.retained_generations, 3);
    assert_eq!(report.counts.active_pins, 1);
    assert_eq!(report.counts.jobs, 1);
    assert!(!report.deletion_authorized);
    assert!(
        report
            .stale_view_warning
            .contains("not deletion authorization")
    );
    assert_eq!(
        store.reads.load(Ordering::SeqCst),
        3,
        "only three manifest GETs, no descendant/WAL payloads"
    );
    assert!(report.protected.contains(&view.current.wal[0].object));
}

#[tokio::test]
async fn expired_pin_view_and_terminal_job_make_old_outputs_report_candidates() {
    let (_, store, mut view) = fixture().await;
    // Coordinator removes expired pins; planner never interprets a second clock.
    view.pins.clear();
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.candidates.len(), 2);
    assert_eq!(report.protected.len(), 5);
    assert!(
        report
            .candidate_reasons
            .iter()
            .all(|reason| reason.generations == [1]
                && reason.reason.contains("no deletion permitted"))
    );
    view.jobs[0].snapshot = None;
    view.jobs[0].record.phase = JobPhase::Failed;
    view.jobs[0].record.claim = Some(JobClaim {
        owner: "worker".into(),
        epoch: 1,
        expires_at_ms: 1,
    });
    view.jobs[0].record.failure = Some(JobFailure::Dependency);
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.candidates.len(), 4);
    assert_eq!(report.protected.len(), 3);
    assert_eq!(report.candidate_reasons.len(), report.candidates.len());
    assert!(!report.deletion_authorized);
    assert!(report.protected.contains(&view.current.wal[0].object));
}

#[tokio::test]
async fn job_phase_combinations_fail_closed_before_object_reads() {
    let (_, store, view) = fixture().await;
    for phase in [
        JobPhase::Queued,
        JobPhase::Running,
        JobPhase::Completed,
        JobPhase::Failed,
    ] {
        for fields in 0u8..8 {
            let mut candidate = view.clone();
            candidate.jobs[0].snapshot = if matches!(phase, JobPhase::Completed | JobPhase::Failed)
            {
                None
            } else {
                view.jobs[0].snapshot.clone()
            };
            let record = &mut candidate.jobs[0].record;
            record.phase = phase;
            record.claim = (fields & 1 != 0).then(|| JobClaim {
                owner: "worker".into(),
                epoch: 1,
                expires_at_ms: 1,
            });
            record.completed = (fields & 2 != 0).then(|| view.retained_manifests[2].clone());
            record.failure = (fields & 4 != 0).then_some(JobFailure::Dependency);
            let valid = matches!(
                (phase, fields),
                (JobPhase::Queued, 0)
                    | (JobPhase::Running, 1)
                    | (JobPhase::Completed, 3)
                    | (JobPhase::Failed, 5)
            );
            store.reads.store(0, Ordering::SeqCst);
            let result = plan_gc(&store, &id(), &candidate).await;
            if valid {
                assert!(
                    result.is_ok(),
                    "phase={phase:?}, fields={fields}: {result:?}"
                );
                assert_eq!(
                    store.reads.load(Ordering::SeqCst),
                    3,
                    "phase={phase:?}, fields={fields}"
                );
            } else {
                assert!(
                    matches!(result, Err(Error::Corrupt(_))),
                    "phase={phase:?}, fields={fields}: {result:?}"
                );
                assert_eq!(
                    store.reads.load(Ordering::SeqCst),
                    0,
                    "phase={phase:?}, fields={fields}"
                );
            }
        }
    }
}

#[tokio::test]
async fn invalid_job_claim_and_completion_identity_fail_before_get() {
    let (_, store, view) = fixture().await;
    for case in [
        "owner",
        "epoch",
        "expiry",
        "completion_generation",
        "completion_cursor",
    ] {
        let mut bad = view.clone();
        bad.jobs[0].snapshot = None;
        let record = &mut bad.jobs[0].record;
        record.phase = JobPhase::Completed;
        record.claim = Some(JobClaim {
            owner: "worker".into(),
            epoch: 1,
            expires_at_ms: 1,
        });
        record.completed = Some(view.retained_manifests[2].clone());
        match case {
            "owner" => record.claim.as_mut().unwrap().owner = "bad/owner".into(),
            "epoch" => record.claim.as_mut().unwrap().epoch = 0,
            "expiry" => record.claim.as_mut().unwrap().expires_at_ms = 0,
            "completion_generation" => record.completed = Some(view.retained_manifests[0].clone()),
            "completion_cursor" => record.completed.as_mut().unwrap().indexed_through = 1,
            _ => unreachable!(),
        }
        let result = plan_gc(&store, &id(), &bad).await;
        assert!(
            matches!(result, Err(Error::Corrupt(_))),
            "{case}: {result:?}"
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 0, "{case}");
    }
}

#[tokio::test]
async fn running_job_keeps_base_protected_even_when_claim_has_expired() {
    let (_, store, mut view) = fixture().await;
    view.pins.clear();
    view.jobs[0].record.phase = JobPhase::Running;
    view.jobs[0].record.claim = Some(JobClaim {
        owner: "worker".into(),
        epoch: 1,
        expires_at_ms: 1,
    });
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.candidates.len(), 2);
    assert!(
        report
            .protected
            .contains(&view.retained_manifests[1].object)
    );
}

#[tokio::test]
async fn shared_immutable_checkpoint_output_is_deduplicated_and_stays_protected() {
    let (_, store, mut view) = fixture().await;
    view.pins.clear();
    view.jobs.clear();
    view.retained_manifests[0].object = view.retained_manifests[2].object.clone();
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.protected.len(), 3);
    assert_eq!(report.candidates.len(), 2);
    assert_eq!(report.retireable_generations, vec![1, 2]);
    assert_eq!(
        store.reads.load(Ordering::SeqCst),
        2,
        "shared manifest is fetched once"
    );
    assert!(
        report
            .candidate_reasons
            .iter()
            .all(|reason| reason.generations == [2])
    );
}

#[tokio::test]
async fn cross_scope_and_conflicting_reference_fail_before_get() {
    let (_, store, view) = fixture().await;
    for name in [
        "pin_tenant",
        "manifest_tenant",
        "wal_tenant",
        "conflicting_hash",
        "job_base",
        "unknown_generation",
    ] {
        let mut bad = view.clone();
        match name {
            "pin_tenant" => bad.pins[0].token.index.tenant = "other".into(),
            "manifest_tenant" => {
                bad.retained_manifests[0].object.key = bad.retained_manifests[0]
                    .object
                    .key
                    .replace("/synthetic/", "/other/")
            }
            "wal_tenant" => {
                bad.current.wal[0].object.key = bad.current.wal[0]
                    .object
                    .key
                    .replace("/synthetic/", "/other/")
            }
            "conflicting_hash" => {
                bad.retained_manifests[0].object =
                    bad.current.manifest.as_ref().unwrap().object.clone();
                bad.retained_manifests[0].object.sha256 = "0".repeat(64);
            }
            "job_base" => bad.jobs[0].record.base.cursor = 1,
            "unknown_generation" => bad.pins[0].snapshot.manifest.as_mut().unwrap().generation = 4,
            _ => unreachable!(),
        }
        assert!(
            matches!(plan_gc(&store, &id(), &bad).await, Err(Error::Corrupt(_))),
            "{name}"
        );
        assert_eq!(
            store.reads.load(Ordering::SeqCst),
            0,
            "{name}: validation must precede manifest GET"
        );
    }
}

#[tokio::test]
async fn missing_or_corrupt_old_manifest_fails_entire_report() {
    let (backend, store, mut view) = fixture().await;
    view.pins.clear();
    view.jobs.clear();
    let key = view.retained_manifests[0].object.key.clone();
    backend
        .put(
            &Path::from(key.clone()),
            Bytes::from_static(b"corrupt synthetic bytes").into(),
        )
        .await
        .unwrap();
    assert!(matches!(
        plan_gc(&store, &id(), &view).await,
        Err(Error::Corrupt(_))
    ));
    backend.delete(&Path::from(key)).await.unwrap();
    assert!(matches!(
        plan_gc(&store, &id(), &view).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn reference_helper_does_not_claim_descendant_existence() {
    let (backend, store, view) = fixture().await;
    let manifest = &view.retained_manifests[0];
    let references = checkpoint_references(&store, &id(), &schema(), 0, &manifest.object)
        .await
        .unwrap();
    assert_eq!(references.len(), 2);
    assert_eq!(references[0], manifest.object);
    backend
        .delete(&Path::from(references[1].key.clone()))
        .await
        .unwrap();
    store.reads.store(0, Ordering::SeqCst);
    let references_again = checkpoint_references(&store, &id(), &schema(), 0, &manifest.object)
        .await
        .unwrap();
    assert_eq!(references_again, references);
    assert_eq!(
        store.reads.load(Ordering::SeqCst),
        1,
        "helper fetches manifest, not child body"
    );
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert!(
        report
            .stale_view_warning
            .contains("payload existence/integrity is unverified")
    );
    assert!(!report.deletion_authorized);
}

#[tokio::test]
async fn empty_view_and_view_limits_are_explicit() {
    let store = CountStore {
        inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
        reads: AtomicUsize::new(0),
    };
    let view = LifecycleView {
        revision: 1,
        pending_tickets: vec![],
        current: snapshot(None),
        retained_manifests: vec![],
        jobs: vec![],
        pins: vec![],
    };
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert!(report.protected.is_empty());
    assert!(report.candidates.is_empty());
    assert_eq!(report.counts.retained_generations, 0);
    let (_, _, mut bad) = fixture().await;
    bad.pins = vec![bad.pins[0].clone(); 129];
    assert!(matches!(
        plan_gc(&store, &id(), &bad).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(store.reads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn retirement_preparation_fences_roots_and_protects_shared_generations() {
    let (_, store, mut view) = fixture().await;
    for generation in [1, 2, 3, 99] {
        let result = prepare_retirement(&store, &id(), &view, &[generation]).await;
        assert!(
            matches!(result, Err(Error::GenerationConflict)),
            "generation={generation}: {result:?}"
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 0);
    }
    // Expired occupied pins remain protection; metadata does not infer release.
    view.pins[0].token.expires_at_ms = 1;
    assert!(matches!(
        prepare_retirement(&store, &id(), &view, &[1]).await,
        Err(Error::GenerationConflict)
    ));
    view.pins.clear();
    view.jobs.clear();
    let objects = prepare_retirement(&store, &id(), &view, &[1])
        .await
        .unwrap();
    assert_eq!(objects.len(), 2);
    assert!(objects.contains(&view.retained_manifests[0].object));
    view.retained_manifests[0].object = view.retained_manifests[1].object.clone();
    assert_eq!(
        plan_gc(&store, &id(), &view)
            .await
            .unwrap()
            .retireable_generations,
        vec![1, 2]
    );
    assert!(
        prepare_retirement(&store, &id(), &view, &[1])
            .await
            .unwrap()
            .is_empty(),
        "unselected generation still references both objects"
    );
    assert_eq!(
        prepare_retirement(&store, &id(), &view, &[1, 2])
            .await
            .unwrap()
            .len(),
        2
    );
}

#[tokio::test]
async fn retired_ticket_survives_deleted_manifest_without_get_and_sparse_history() {
    let (_, store, mut view) = fixture().await;
    view.pins.clear();
    view.jobs.clear();
    let objects = prepare_retirement(&store, &id(), &view, &[1])
        .await
        .unwrap();
    let ticket = RetirementTicket {
        kind: RetirementKind::Manifests,
        next_object: 0,
        ticket_id: uuid::Uuid::new_v4().to_string(),
        index: id(),
        revision: 2,
        wal_floor: 0,
        generations: vec![1],
        objects: objects.clone(),
        completed: false,
    };
    validate_retirement_ticket(&id(), &ticket).unwrap();
    for object in &objects {
        store.inner.delete(&id(), object).await.unwrap();
    }
    view.revision = 2;
    view.retained_manifests.remove(0);
    view.pending_tickets.push(ticket);
    store.reads.store(0, Ordering::SeqCst);
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(store.reads.load(Ordering::SeqCst), 2);
    assert_eq!(report.pending_deletions, objects);
    assert_eq!(report.counts.pending_tickets, 1);
    assert_eq!(report.counts.pending_objects, 2);
    assert_eq!(report.observed_revision, 2);
    assert!(!report.deletion_authorized);
}

#[tokio::test]
async fn retirement_ticket_preflight_and_live_overlap_fail_closed() {
    let (_, store, mut view) = fixture().await;
    let ticket = RetirementTicket {
        kind: RetirementKind::Manifests,
        next_object: 0,
        ticket_id: uuid::Uuid::new_v4().to_string(),
        index: id(),
        revision: 1,
        wal_floor: 0,
        generations: vec![4],
        objects: vec![view.current.manifest.as_ref().unwrap().object.clone()],
        completed: false,
    };
    for case in [
        "scope",
        "generation_duplicate",
        "object_duplicate",
        "future_revision",
        "completed",
        "active_generation",
        "kind_generations",
        "kind_namespace",
        "cursor_overflow",
        "premature_completion",
    ] {
        let mut bad = view.clone();
        let mut ticket = ticket.clone();
        match case {
            "scope" => ticket.index.tenant = "other".into(),
            "generation_duplicate" => ticket.generations.push(4),
            "object_duplicate" => ticket.objects.push(ticket.objects[0].clone()),
            "future_revision" => ticket.revision += 1,
            "completed" => ticket.completed = true,
            "active_generation" => ticket.generations = vec![1],
            "cursor_overflow" => ticket.next_object = ticket.objects.len() + 1,
            "premature_completion" => {
                ticket.completed = true;
                ticket.next_object = 0;
            }
            "kind_generations" => ticket.kind = RetirementKind::WalCompaction,
            "kind_namespace" => {
                ticket.kind = RetirementKind::WalCompaction;
                ticket.generations.clear();
            }
            _ => unreachable!(),
        }
        bad.pending_tickets = vec![ticket];
        assert!(
            matches!(
                plan_gc(&store, &id(), &bad).await,
                Err(Error::Corrupt(_) | Error::Unauthorized)
            ),
            "{case}"
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 0, "{case}");
    }
    view.pending_tickets = vec![ticket];
    assert!(
        matches!(plan_gc(&store, &id(), &view).await, Err(Error::Corrupt(_))),
        "ticket must never overlap live checkpoint"
    );
}

#[tokio::test]
async fn compacted_wal_floor_and_large_sparse_generation_are_valid() {
    let (_, store, mut view) = fixture().await;
    view.pins.clear();
    view.jobs.clear();
    view.current.wal_floor = 1;
    view.current.wal.clear();
    // Historical identities may precede the retained WAL floor.
    view.retained_manifests[2].generation = 1_000;
    view.current.manifest = Some(view.retained_manifests[2].clone());
    let report = plan_gc(&store, &id(), &view).await.unwrap();
    assert_eq!(report.protected.len(), 2);
    assert_eq!(report.candidates.len(), 4);
}
