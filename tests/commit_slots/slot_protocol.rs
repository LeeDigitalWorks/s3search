use crate::support::object_coordinator::{Fixture, schema};
use s3search::metadata::Metadata;
use s3search::model::{CommitToken, IndexId, WalBatch};
use s3v_objstore::{BlobStore, ObjectStoreBlob};

fn batch(id: &IndexId, request_id: &str, vector: [f32; 2]) -> (WalBatch, String) {
    named_batch(id, request_id, "near", vector)
}

fn named_batch(id: &IndexId, request_id: &str, key: &str, vector: [f32; 2]) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        request_id,
        vec![s3search::model::Mutation::Upsert {
            document: s3search::model::Document {
                key: key.into(),
                vector: vector.into(),
                metadata: Default::default(),
                text: None,
            },
        }],
    )
    .unwrap()
    .into_parts();
    (batch, digest)
}

async fn one_slot_write(fixture: &Fixture, request_id: &str) -> (WalBatch, String, CommitToken) {
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id, request_id, [1.0, 0.0]);
    fixture.store.reset_stats();
    let token = metadata
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .expect("native slot protocol is enabled");
    (batch, digest, token)
}

#[tokio::test]
async fn concurrent_index_creation_reconciles_the_winning_root() {
    use s3v_format::layout::{CoordinationKind, coordination_context};
    let fixture = Fixture::new("concurrent_initialization").await;
    let id = &fixture.id;
    let control =
        coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
    let hold = fixture.store.hold_next_update(control.object_key.into());
    let original = fixture.slots();
    let other = fixture.slots();
    let expected = schema();
    let mut creating = Box::pin(original.create_index(id, &expected));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            r = &mut creating => panic!("initializer escaped the control hold: {r:?}"),
        }
        other.create_index(id, &expected).await.unwrap();
        let owner = other.claim_writer(id, "owner").await.unwrap();
        let (row, digest) = batch(id, "during-create", [1., 0.]);
        let ack = other
            .commit_slot(id, &owner, &row, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        hold.release();
        creating.await.unwrap();
        let reopened = fixture.slots();
        assert_eq!(reopened.schema(id).await.unwrap(), expected);
        assert_eq!(
            reopened
                .lookup_request(id, "during-create", &digest)
                .await
                .unwrap(),
            Some(ack)
        );
        assert_eq!(reopened.snapshot(id).await.unwrap().cursor, 1);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn losing_initializer_recovers_while_successor_has_no_root() {
    use s3v_format::layout::{CoordinationKind, coordination_context};
    for different_schema in [false, true] {
        let fixture = Fixture::new("rootless_initializer_race").await;
        let id = &fixture.id;
        let key = coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl)
            .unwrap()
            .object_key;
        let first = fixture.slots();
        let second = fixture.slots();
        let expected = schema();
        let mut competing_schema = expected.clone();
        if different_schema {
            competing_schema.dimension += 1;
        }
        let root_put = fixture.store.hold_next_update(key.clone().into());
        let mut a = Box::pin(first.create_index(id, &expected));
        let mut b = Box::pin(second.create_index(id, &competing_schema));
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                _ = root_put.entered.notified() => (),
                r = &mut a => panic!("expected held first lifecycle Root: {r:?}"),
            }
            let allocation = fixture.store.hold_applied_update_response(key.into());
            tokio::select! {
                _ = allocation.entered.notified() => (),
                r = &mut b => panic!("expected the second rootless allocation: {r:?}"),
            }
            assert!(matches!(
                first.schema(id).await,
                Err(s3search::Error::NotFound)
            ));
            let before = fixture.store.stats().conditional_rejections;
            root_put.release();
            a.await.unwrap();
            assert!(fixture.store.stats().conditional_rejections > before);
            assert_eq!(first.schema(id).await.unwrap(), expected);
            allocation.release();
            if different_schema {
                assert!(matches!(b.await, Err(s3search::Error::AlreadyExists)));
            } else {
                b.await.unwrap();
            }
            let owner = first.claim_writer(id, "owner").await.unwrap();
            let (row, digest) = batch(id, "after-rootless-create", [1., 0.]);
            let ack = first
                .commit_slot(id, &owner, &row, &digest, &[])
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                second
                    .lookup_request(id, "after-rootless-create", &digest)
                    .await
                    .unwrap(),
                Some(ack)
            );
        })
        .await
        .expect("bounded rootless initialization");
    }
}

#[tokio::test]
async fn writer_transfer_recovers_lost_allocation_and_fence_responses_without_sharing_attempts() {
    use s3v_commit::{CommitError, ObjectMetadata};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    for lost_update in [0, 1] {
        for restart in [false, true] {
            let fixture = Fixture::new("transfer_response_loss").await;
            let id = &fixture.id;
            let open =
                || ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
            let original = open();
            original.create_index(id, &schema()).await.unwrap();
            let prior = original.claim_writer(id, "original").await.unwrap();
            let (first, first_digest) = batch(id, "before", [1., 0.]);
            let first_ack = original
                .commit_slot(id, &prior, &first, &first_digest)
                .await
                .unwrap();
            let worker = open();
            let transfer = worker.writer_transfer(id, &prior, "scheduled").unwrap();
            let control =
                coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl)
                    .unwrap();
            fixture.store.lose_path_put_response_with_read_outage(
                &control.object_key,
                lost_update,
                2,
            );
            assert!(matches!(
                transfer.execute().await,
                Err(CommitError::UnknownOutcome)
            ));
            assert_eq!(fixture.store.consumed_faults(), 1);
            fixture.store.clear_read_faults();
            let replacement = open();
            let allocated = replacement
                .slot_closure(id)
                .await
                .unwrap()
                .control
                .allocation;
            assert!(
                matches!(allocated, s3v_proto::SlotAllocation::Allocated { writer } if writer.owner == "scheduled" && writer.epoch == prior.epoch + 1)
            );
            // A fresh runtime using the same advertised identity has no
            // authority to attach to a living process's private attempt.
            assert!(matches!(
                replacement
                    .writer_transfer(id, &prior, "scheduled")
                    .unwrap()
                    .execute()
                    .await,
                Err(CommitError::Fenced)
            ));
            let (after, digest) = batch(id, "after", [0., 1.]);
            assert!(matches!(
                original.commit_slot(id, &prior, &after, &digest).await,
                Err(CommitError::Fenced)
            ));

            let (active, next) = if restart {
                // The authority has withdrawn this assignment after worker loss.
                // Its replacement gets a distinct fence even for the same name.
                let next = replacement.claim_writer(id, "scheduled").await.unwrap();
                assert_eq!(next.epoch, prior.epoch + 2);
                assert!(matches!(transfer.execute().await, Err(CommitError::Fenced)));
                (&replacement, next)
            } else {
                let next = transfer.execute().await.unwrap();
                assert_eq!(next.epoch, prior.epoch + 1);
                assert_eq!(transfer.execute().await.unwrap(), next);
                (&worker, next)
            };
            let after_ack = active
                .commit_slot(id, &next, &after, &digest)
                .await
                .unwrap();
            assert_eq!(after_ack.first_sequence, first_ack.last_sequence + 1);
            let reader = open();
            assert_eq!(
                reader.lookup_request_receipt(id, "before").await.unwrap(),
                Some(first_ack)
            );
            assert_eq!(
                reader.lookup_request_receipt(id, "after").await.unwrap(),
                Some(after_ack)
            );
        }
    }
}

#[tokio::test]
async fn assigned_writer_recovers_its_own_uncertain_claim_and_fences_an_identical_process() {
    use s3v_commit::{CommitError, ObjectMetadata};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    for lost_update in [0, 1] {
        let fixture = Fixture::new("assigned_response_loss").await;
        let id = &fixture.id;
        let open = || ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
        let first = open();
        first.create_index(id, &schema()).await.unwrap();
        let init = s3search::model::WriterToken {
            owner: "index_initializer".into(),
            epoch: 1,
        };
        let old = first.assigned_api_writer(id, &init, "alpha").await.unwrap();
        assert_eq!(old.epoch, 2);
        let worker = open();
        let control =
            coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
        fixture
            .store
            .lose_path_put_response_with_read_outage(&control.object_key, lost_update, 2);
        assert!(matches!(
            worker.assigned_api_writer(id, &old, "beta").await,
            Err(CommitError::UnknownOutcome)
        ));
        fixture.store.clear_read_faults();
        assert!(matches!(
            open().assigned_api_writer(id, &old, "beta").await,
            Err(CommitError::Fenced)
        ));
        let active = worker.assigned_api_writer(id, &old, "beta").await.unwrap();
        assert_eq!(active.epoch, 3);
        assert_eq!(
            worker.assigned_api_writer(id, &old, "beta").await.unwrap(),
            active
        );
        assert!(matches!(
            first.assigned_api_writer(id, &init, "alpha").await,
            Err(CommitError::Fenced)
        ));
        let returned = first
            .assigned_api_writer(id, &active, "alpha")
            .await
            .unwrap();
        assert_eq!(returned.epoch, 4);
    }
}

#[tokio::test]
async fn serial_slot_write_publishes_an_authenticated_snapshot() {
    let fixture = Fixture::new("serial_slot_write").await;
    let (batch, digest, token) = one_slot_write(&fixture, "serial-request").await;
    assert_eq!(token.first_sequence, 1);
    assert_eq!(token.last_sequence, 1);
    let metadata = fixture.slots();
    assert_eq!(
        metadata
            .lookup_request(&fixture.id, &batch.request_id, &digest)
            .await
            .unwrap(),
        Some(token.clone())
    );
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(snapshot.wal.len(), 1);
    assert!(snapshot.slot_cut.is_some());
    assert_eq!(snapshot.wal[0].slot, Some(3));
    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    let body = blobs.get(&snapshot.wal[0].object).await.unwrap();
    assert_eq!(
        s3v_query::decode_wal_payload(&fixture.id, &schema(), &snapshot.wal[0], &body).unwrap(),
        batch
    );
    assert!(
        fixture.store.stats().put_calls <= 12,
        "{:?}",
        fixture.store.stats()
    );
}

#[tokio::test]
async fn takeover_at_the_slot_after_verified_data_fences_the_unselected_append() {
    for create_first in [false, true] {
        verify_fence_after_slot_transfer(create_first).await;
    }
}

async fn verify_fence_after_slot_transfer(create_first: bool) {
    use s3v_commit::{CommitError, ObjectMetadata};
    let fixture = Fixture::new("verified_slot_takeover").await;
    let id = &fixture.id;
    let open = || {
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_create_first_publication(create_first)
    };
    let original = open();
    original.create_index(id, &schema()).await.unwrap();
    let old = original.claim_writer(id, "old").await.unwrap();
    let (first, first_digest) = batch(id, "first", [0., 1.]);
    let first_ack = original
        .commit_slot(id, &old, &first, &first_digest)
        .await
        .unwrap();
    let terminal = original
        .snapshot(id)
        .await
        .unwrap()
        .slot_cut
        .unwrap()
        .terminal_slot;
    let slot_path: object_store::path::Path = s3v_format::layout::slot_key(id, terminal + 1)
        .unwrap()
        .into();
    let held = if create_first {
        fixture.store.hold_applied_create_response(slot_path)
    } else {
        fixture.store.hold_get_at(slot_path, 2)
    };
    let (pending, digest) = batch(id, "pending", [1., 0.]);
    let mut write = Box::pin(original.commit_slot(id, &old, &pending, &digest));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            _ = held.entered.notified() => (),
            result = &mut write => panic!("append skipped the following slot: {result:?}"),
        }
        let replacement = open();
        let new = replacement.claim_writer(id, "new").await.unwrap();
        held.release();
        assert!(matches!(write.await, Err(CommitError::Fenced)));
        let reopened = open();
        assert_eq!(
            reopened.snapshot(id).await.unwrap().cursor,
            first_ack.last_sequence
        );
        assert_eq!(
            reopened
                .lookup_request_receipt(id, &first.request_id)
                .await
                .unwrap(),
            Some(first_ack.clone())
        );
        assert_eq!(
            reopened
                .lookup_request_receipt(id, &pending.request_id)
                .await
                .unwrap(),
            None
        );
        let (next, next_digest) = batch(id, "replacement", [1., 1.]);
        let ack = replacement
            .commit_slot(id, &new, &next, &next_digest)
            .await
            .unwrap();
        assert_eq!(ack.first_sequence, first_ack.last_sequence + 1);
        assert_eq!(
            reopened.snapshot(id).await.unwrap().cursor,
            ack.last_sequence
        );
    })
    .await
    .expect("verified-slot takeover must finish");
}

#[tokio::test]
async fn append_preserves_a_pin_acquired_during_preparation() {
    let fixture = Fixture::new("append_pin_rebase").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id, "preparing", [0., 1.]);
    let key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        &batch.request_id,
    )
    .unwrap()
    .object_key;
    let held = fixture
        .store
        .hold_get_at(object_store::path::Path::from(key), 0);
    let append = tokio::spawn({
        let metadata = metadata.clone();
        let id = fixture.id.clone();
        async move {
            metadata
                .commit_slot(&id, &writer, &batch, &digest, &[])
                .await
        }
    });
    let timeout = std::time::Duration::from_secs(5);
    tokio::time::timeout(timeout, held.entered.notified())
        .await
        .unwrap();
    let pin = tokio::time::timeout(
        timeout,
        metadata.acquire_pin(
            &fixture.id,
            &uuid::Uuid::new_v4().to_string(),
            s3search::model::PinKind::Reader,
            std::time::Duration::from_secs(120),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    held.release();
    assert_eq!(append.await.unwrap().unwrap().unwrap().last_sequence, 1);
    metadata.validate_pin(&pin.token).await.unwrap();
    metadata.release_pin(&pin.token).await.unwrap();
}

fn first_manifest(id: &IndexId) -> s3search::model::ManifestRef {
    use s3search::model::{FORMAT_VERSION, ManifestRef, ObjectRef};
    ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "b".repeat(64),
            bytes: 32,
        },
    }
}

#[tokio::test]
async fn staged_compaction_cannot_displace_a_winning_ticket_or_an_acknowledged_append() {
    use s3search::metadata::PublishManifestRequest;
    use s3v_format::layout::{CoordinationKind, coordination_context};
    for cancel in [false, true] {
        let fixture = Fixture::new("staged_compaction").await;
        let id = &fixture.id;
        let publisher = fixture.slots();
        publisher.create_index(id, &schema()).await.unwrap();
        let writer = publisher.claim_writer(id, "writer").await.unwrap();
        let (first, digest) = batch(id, "first", [0., 1.]);
        let first_ack = publisher
            .commit_slot(id, &writer, &first, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        publisher
            .publish_manifest(PublishManifestRequest {
                id,
                writer: &writer,
                expected_generation: 0,
                manifest: &first_manifest(id),
            })
            .await
            .unwrap();
        let revision = publisher.lifecycle_view(id).await.unwrap().revision;
        let staged = uuid::Uuid::new_v4().to_string();
        let winning = uuid::Uuid::new_v4().to_string();
        let root =
            coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
        let held = fixture.store.hold_next_update(root.object_key.into());
        let worker = fixture.slots();
        let attempt = tokio::spawn({
            let (worker, id, staged) = (worker.clone(), id.clone(), staged.clone());
            async move { worker.compact_index(&id, &staged, revision).await }
        });
        let timeout = std::time::Duration::from_secs(5);
        tokio::time::timeout(timeout, held.entered.notified())
            .await
            .unwrap();

        // Same worker and backend, independent index: a blocked Root CAS must leave it runnable.
        let peer = IndexId {
            tenant: id.tenant.clone(),
            index: "peer".into(),
        };
        tokio::time::timeout(timeout, async {
            worker.create_index(&peer, &schema()).await.unwrap();
            let owner = worker.claim_writer(&peer, "peer-writer").await.unwrap();
            let (row, digest) = batch(&peer, "peer-put", [1., 0.]);
            assert_eq!(
                worker
                    .commit_slot(&peer, &owner, &row, &digest, &[])
                    .await
                    .unwrap()
                    .unwrap()
                    .last_sequence,
                1
            );
        })
        .await
        .unwrap();

        let winner = fixture.slots();
        let ticket = tokio::time::timeout(timeout, winner.compact_index(id, &winning, revision))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ticket.wal_floor, 1);
        let (next, next_digest) = batch(id, "after-compaction", [1., 0.]);
        let ack = publisher
            .commit_slot(id, &writer, &next, &next_digest, &[])
            .await
            .unwrap()
            .unwrap();
        if cancel {
            attempt.abort();
            assert!(attempt.await.unwrap_err().is_cancelled());
        } else {
            held.release();
            assert!(matches!(
                tokio::time::timeout(timeout, attempt)
                    .await
                    .unwrap()
                    .unwrap(),
                Err(s3search::Error::GenerationConflict)
            ));
        }
        let reopened = fixture.slots();
        assert!(matches!(
            reopened.retirement_ticket(id, &staged).await,
            Err(s3search::Error::NotFound)
        ));
        assert_eq!(
            reopened.retirement_ticket(id, &winning).await.unwrap(),
            ticket
        );
        let snapshot = reopened.snapshot(id).await.unwrap();
        assert_eq!(
            (snapshot.wal_floor, snapshot.cursor, snapshot.wal.len()),
            (1, 2, 1)
        );
        assert_eq!(snapshot.wal[0].request_id, next.request_id);
        assert_eq!(
            reopened
                .lookup_request(id, &first.request_id, &digest)
                .await
                .unwrap(),
            Some(first_ack)
        );
        assert_eq!(
            reopened
                .lookup_request(id, &next.request_id, &next_digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

struct ClaimClock(std::sync::atomic::AtomicU64);
impl s3v_commit::Clock for ClaimClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(std::sync::atomic::Ordering::SeqCst))
    }
}

#[tokio::test]
async fn open_worker_precheck_observes_current_reader_pins_and_retirement() {
    use s3search::metadata::{OpenWorkerAction, object::ObjectMetadata};
    use s3search::model::PinKind;
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };
    let fixture = Fixture::new("reap_precheck").await;
    let id = &fixture.id;
    let clock = Arc::new(ClaimClock(1000.into()));
    let open = |precheck| {
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_reader_reap_precheck(precheck)
    };
    let control = open(false);
    let candidate = open(true);
    control.create_index(id, &schema()).await.unwrap();
    fixture.store.reset_stats();
    assert_eq!(
        control.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::ReapThenRun
    );
    assert_eq!(control.reap_expired_readers(id).await.unwrap(), 0);
    let control_reads = fixture.store.stats().get_calls;
    fixture.store.reset_stats();
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::Run
    );
    let candidate_reads = fixture.store.stats().get_calls;
    assert!(candidate_reads > 0 && candidate_reads < control_reads);
    let checkpoint = control
        .acquire_pin(
            id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            Duration::from_secs(120),
        )
        .await
        .unwrap();
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::Run
    );
    let reader = control
        .acquire_pin(
            id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::ReapThenRun
    );
    assert_eq!(candidate.reap_expired_readers(id).await.unwrap(), 0);
    control.validate_pin(&reader.token).await.unwrap();
    clock.0.store(reader.token.expires_at_ms, Ordering::SeqCst);
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::ReapThenRun
    );
    assert_eq!(candidate.reap_expired_readers(id).await.unwrap(), 1);
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::Run
    );
    control.validate_pin(&checkpoint.token).await.unwrap();
    control.release_pin(&checkpoint.token).await.unwrap();
    control.retire_resource(id).await.unwrap();
    assert_eq!(
        candidate.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::SkipClosed
    );
    assert_eq!(
        control.open_worker_action(id).await.unwrap(),
        OpenWorkerAction::SkipClosed
    );
}

#[tokio::test(start_paused = true)]
async fn checkpoint_load_wait_preserves_claim_and_acknowledged_tail() {
    use s3search::{Error, metadata::object::ObjectMetadata};
    use s3v_objstore::ImmutableIoBudget;
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    for takeover in [false, true] {
        let fixture = Fixture::new("checkpoint_load_wait").await;
        let id = &fixture.id;
        let clock = Arc::new(ClaimClock(1000.into()));
        let open = || {
            ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                .unwrap()
                .with_clock(clock.clone())
        };
        let budget = ImmutableIoBudget::with_concurrency(8).unwrap();
        let immediate = open().with_shared_immutable_io_budget(&budget);
        let waiting = open()
            .with_shared_immutable_io_budget(&budget)
            .with_checkpoint_load_wait(Duration::from_millis(20));
        let independent = open();
        independent.create_index(id, &schema()).await.unwrap();
        let writer = independent.claim_writer(id, "writer").await.unwrap();
        let (first, digest) = batch(id, "before", [1., 0.]);
        let ack1 = independent
            .commit_slot(id, &writer, &first, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        independent
            .enqueue_scheduled_job(id, "checkpoint", 0)
            .await
            .unwrap();
        let claim = independent
            .claim_job(id, "checkpoint", "original", Duration::from_secs(60))
            .await
            .unwrap();
        // Only coordination is under test. Signed fixtures verify the actual checkpoint bytes.
        let manifest = first_manifest(id);
        let full = budget.pending_owner().try_acquire_many_owned(16).unwrap();
        let before = fixture.store.stats();
        assert!(matches!(
            immediate
                .publish_job_manifest(&claim.token, &manifest)
                .await,
            Err(Error::Capacity(_))
        ));
        let mut publish = Box::pin(waiting.publish_job_manifest(&claim.token, &manifest));
        assert!(futures::poll!(&mut publish).is_pending());
        let after = fixture.store.stats();
        // Both attempts selected control, then stopped before the first immutable GET.
        assert_eq!(after.get_calls - before.get_calls, 4);
        assert_eq!(after.put_calls, before.put_calls);

        let (second, digest2) = batch(id, "during", [0., 1.]);
        let ack2 = independent
            .commit_slot(id, &writer, &second, &digest2, &[])
            .await
            .unwrap()
            .unwrap();
        if takeover {
            clock.0.store(61_000, Ordering::SeqCst);
            let successor = independent
                .claim_job(id, "checkpoint", "replacement", Duration::from_secs(60))
                .await
                .unwrap();
            drop(full);
            assert!(matches!(
                publish.await,
                Err(Error::LeaseExpired | Error::Fenced)
            ));
            assert!(independent.snapshot(id).await.unwrap().manifest.is_none());
            independent
                .publish_job_manifest(&successor.token, &manifest)
                .await
                .unwrap();
        } else {
            drop(full);
            assert_eq!(publish.await.unwrap(), manifest);
            assert!(fixture.store.stats().conditional_rejections > after.conditional_rejections);
        }
        let view = independent.snapshot(id).await.unwrap();
        assert_eq!(view.manifest, Some(manifest));
        assert_eq!(view.cursor, ack2.last_sequence);
        assert_eq!(ack2.first_sequence, ack1.last_sequence + 1);
        assert_eq!(
            independent
                .lookup_request(id, "before", &digest)
                .await
                .unwrap(),
            Some(ack1)
        );
        assert_eq!(
            independent
                .lookup_request(id, "during", &digest2)
                .await
                .unwrap(),
            Some(ack2)
        );
        assert_eq!(budget.pending_owner().available_permits(), 16);
    }
}

#[tokio::test]
async fn checkpoint_build_takeover_after_output_upload_selects_one_manifest_and_keeps_wal_tail() {
    use futures::TryStreamExt;
    use object_store::ObjectStore;
    use s3search::{
        engine::{Engine, Principal},
        metadata::object::ObjectMetadata,
        model::{JobFailure, JobPhase, JobToken},
    };
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use std::sync::{Arc, atomic::Ordering};

    for cancel in [true, false] {
        let fixture = Fixture::new("checkpoint_build_takeover").await;
        let id = &fixture.id;
        let clock = Arc::new(ClaimClock(1000.into()));
        let metadata = || {
            Arc::new(
                ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                    .unwrap()
                    .with_clock(clock.clone()),
            )
        };
        let engine = || {
            Engine::new(
                metadata(),
                Arc::new(s3search::storage::ObjectStoreBlob::new(
                    fixture.store.clone(),
                )),
            )
            .with_vector_only_checkpoints(true)
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let publisher = engine();
        publisher
            .create_index(&principal, id, &schema())
            .await
            .unwrap();
        let writer = publisher
            .claim_writer(&principal, id, "writer")
            .await
            .unwrap();
        let (first, digest1) = batch(id, "before", [1., 0.]);
        let ack1 = publisher
            .apply(&principal, id, &writer, &first.request_id, first.mutations)
            .await
            .unwrap();
        let job = metadata()
            .enqueue_scheduled_job(id, "first_cut", 0)
            .await
            .unwrap();
        let root =
            coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
        let hold = fixture.store.hold_update_after(root.object_key.into(), 1);
        let mut old = tokio::spawn({
            let (worker, id, principal) = (engine(), id.clone(), principal.clone());
            async move { worker.worker_tick(&principal, &id, "original").await }
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), hold.entered.notified())
            .await
            .unwrap();
        let prefix = object_store::path::Path::from(format!(
            "v1/tenants/{}/indexes/{}/checkpoints",
            id.tenant, id.index
        ));
        let staged: Vec<_> = fixture
            .store
            .list(Some(&prefix))
            .try_collect()
            .await
            .unwrap();
        let staged_manifests: Vec<_> = staged
            .iter()
            .filter(|obj| obj.location.as_ref().ends_with("/manifest"))
            .collect();
        assert_eq!(staged_manifests.len(), 1);
        assert!(metadata().snapshot(id).await.unwrap().manifest.is_none());
        if cancel {
            old.abort();
            assert!(matches!((&mut old).await, Err(error) if error.is_cancelled()));
        }
        let (second, digest2) = batch(id, "during", [0., 1.]);
        let ack2 = publisher
            .apply(
                &principal,
                id,
                &writer,
                &second.request_id,
                second.mutations,
            )
            .await
            .unwrap();

        // A scheduler that observed a later cursor must join the original job.
        let active = metadata()
            .enqueue_scheduled_job(id, "second_cut", 0)
            .await
            .unwrap();
        assert_eq!(active.job_id, job.job_id);
        assert_eq!(active.base.cursor, 1);
        let claim = active.claim.unwrap();
        let original_token = JobToken {
            index: id.clone(),
            job_id: active.job_id,
            owner: claim.owner,
            epoch: claim.epoch,
        };
        let expiry = claim.expires_at_ms;
        clock.0.store(expiry - 1, Ordering::SeqCst);
        assert!(
            engine()
                .worker_tick(&principal, id, "replacement")
                .await
                .unwrap()
                .busy
        );
        clock.0.store(expiry, Ordering::SeqCst);
        let winner = engine()
            .worker_tick(&principal, id, "replacement")
            .await
            .unwrap()
            .manifest
            .unwrap();
        assert_eq!((winner.generation, winner.indexed_through), (1, 1));
        assert_ne!(
            winner.object.key.as_str(),
            staged_manifests[0].location.as_ref()
        );
        let reopened = metadata();
        assert!(matches!(
            reopened.enqueue_scheduled_job(id, "stale_poll", 0).await,
            Err(s3search::Error::GenerationConflict)
        ));
        // Reserve a different job on the replacement manifest before letting
        // the stale worker resume. Its captured cursor includes the second ACK.
        let queued = reopened.enqueue_job(id, "after_takeover").await.unwrap();
        assert_eq!(queued.phase, JobPhase::Queued);
        assert_eq!(
            (queued.base.expected_generation, queued.base.cursor),
            (1, 2)
        );
        let revision = reopened.lifecycle_view(id).await.unwrap().revision;
        if !cancel {
            hold.release();
            // worker_tick translates only a fenced run into this busy result.
            assert!(old.await.unwrap().unwrap().busy);
            // Replay the deferred failure with the token from the original job.
            assert!(matches!(
                reopened
                    .fail_job(&original_token, JobFailure::Capacity)
                    .await,
                Err(s3search::Error::Fenced)
            ));
            assert_eq!(
                reopened.lifecycle_view(id).await.unwrap().revision,
                revision
            );
        }
        let receipt = reopened.job(id, &job.job_id).await.unwrap();
        assert_eq!(receipt.phase, JobPhase::Completed);
        assert_eq!(receipt.completed.as_ref(), Some(&winner));
        assert_eq!(receipt.claim.unwrap().epoch, 2);
        let view = reopened.lifecycle_view(id).await.unwrap();
        assert_eq!(view.current.manifest, Some(winner.clone()));
        assert_eq!(view.retained_manifests, vec![winner]);
        assert_eq!(view.jobs.len(), 2);
        assert_eq!(reopened.job(id, "after_takeover").await.unwrap(), queued);
        assert_eq!(
            reopened
                .lookup_request(id, "before", &digest1)
                .await
                .unwrap(),
            Some(ack1.clone())
        );
        assert_eq!(
            reopened
                .lookup_request(id, "during", &digest2)
                .await
                .unwrap(),
            Some(ack2.clone())
        );
        let visible = engine().read(&principal, id).await.unwrap();
        assert_eq!(visible.cursor, 2);
        assert_eq!(visible.records["near"].document.vector, vec![0., 1.]);

        let next = engine()
            .worker_tick(&principal, id, "next_worker")
            .await
            .unwrap();
        assert_eq!(next.job_id.as_deref(), Some("after_takeover"));
        let next = next.manifest.unwrap();
        assert_eq!((next.generation, next.indexed_through), (2, 2));
        assert_eq!(reopened.snapshot(id).await.unwrap().manifest, Some(next));
        assert_eq!(
            reopened
                .lookup_request(id, "before", &digest1)
                .await
                .unwrap(),
            Some(ack1)
        );
        assert_eq!(
            reopened
                .lookup_request(id, "during", &digest2)
                .await
                .unwrap(),
            Some(ack2)
        );
        let visible = engine().read(&principal, id).await.unwrap();
        assert_eq!(visible.records["near"].sequence, 2);
        assert_eq!(visible.records["near"].document.vector, vec![0., 1.]);
    }
}

#[tokio::test]
async fn compaction_takeover_after_upload_preserves_generation_fencing_and_acknowledged_data() {
    use futures::TryStreamExt;
    use object_store::ObjectStore;
    use s3search::{
        engine::{Engine, Principal},
        metadata::object::ObjectMetadata,
    };
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use std::sync::{Arc, atomic::Ordering};
    for (cancel, newer_manifest) in [(true, false), (false, false), (false, true)] {
        let fixture = Fixture::new("compaction_worker_claim").await;
        let id = &fixture.id;
        let time = Arc::new(ClaimClock(1000.into()));
        let metadata = || {
            Arc::new(
                ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                    .unwrap()
                    .with_clock(time.clone())
                    .with_optimistic_compaction_attempts(1),
            )
        };
        let engine = || {
            Engine::new(
                metadata(),
                Arc::new(s3search::storage::ObjectStoreBlob::new(
                    fixture.store.clone(),
                )),
            )
            .with_vector_only_checkpoints(true)
            .with_compaction_worker_claims(true)
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let publisher = engine();
        publisher
            .create_index(&principal, id, &schema())
            .await
            .unwrap();
        let writer = publisher
            .claim_writer(&principal, id, "writer")
            .await
            .unwrap();
        let (first, digest1) = batch(id, "before", [1., 0.]);
        let ack1 = publisher
            .apply(&principal, id, &writer, &first.request_id, first.mutations)
            .await
            .unwrap();
        publisher
            .checkpoint(&principal, id, &writer, 0)
            .await
            .unwrap();
        let prefix = object_store::path::Path::from(format!(
            "v1/tenants/{}/indexes/{}/slot-cuts",
            id.tenant, id.index
        ));
        let cuts = || fixture.store.list(Some(&prefix)).try_collect::<Vec<_>>();
        let prior_count = cuts().await.unwrap().len();
        let root =
            coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
        let hold = fixture.store.hold_update_after(root.object_key.into(), 1); // Claim succeeds; hold publication.
        let mut attempt = tokio::spawn({
            let (worker, id, principal) = (engine(), id.clone(), principal.clone());
            async move { worker.compact_if_needed(&principal, &id).await }
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), hold.entered.notified())
            .await
            .unwrap();
        assert_eq!(cuts().await.unwrap().len(), prior_count + 1);
        assert_eq!(metadata().snapshot(id).await.unwrap().wal_floor, 0);
        let selected = metadata()
            .slot_closure(id)
            .await
            .unwrap()
            .control
            .root
            .unwrap();
        let blobs = ObjectStoreBlob::new(fixture.store.clone());
        let root_body = blobs.get(&selected.object).await.unwrap();
        let root_json: serde_json::Value = serde_json::from_slice(&root_body).unwrap();
        let original_job = root_json["core"]["compaction_claim"]["ticket_id"]
            .as_str()
            .unwrap();
        if cancel {
            attempt.abort();
            assert!((&mut attempt).await.unwrap_err().is_cancelled());
        }
        let (second, digest2) = batch(id, "during", [0., 1.]);
        let ack2 = publisher
            .apply(
                &principal,
                id,
                &writer,
                &second.request_id,
                second.mutations,
            )
            .await
            .unwrap();
        let replacement = engine();
        time.0
            .store(if newer_manifest { 1000 } else { 60_999 }, Ordering::SeqCst);
        assert!(
            replacement
                .compact_if_needed(&principal, id)
                .await
                .unwrap()
                .is_none()
        );
        if newer_manifest {
            publisher
                .checkpoint(&principal, id, &writer, 1)
                .await
                .unwrap();
        } else {
            time.0.store(61_000, Ordering::SeqCst);
        }
        let contender = engine();
        let (a, b) = tokio::join!(
            replacement.compact_if_needed(&principal, id),
            contender.compact_if_needed(&principal, id)
        );
        let winners: Vec<_> = [a.unwrap(), b.unwrap()].into_iter().flatten().collect();
        assert_eq!(winners.len(), 1);
        let ticket = &winners[0];
        if newer_manifest {
            assert_ne!(ticket.ticket_id, original_job);
        } else {
            assert_eq!(ticket.ticket_id, original_job);
        }
        assert_eq!(ticket.wal_floor, if newer_manifest { 2 } else { 1 });
        if !cancel {
            hold.release();
            assert!(matches!(
                attempt.await.unwrap(),
                Err(s3search::Error::Fenced)
            ));
        }
        let reopened = metadata();
        let view = reopened.lifecycle_view(id).await.unwrap();
        assert_eq!(view.pending_tickets.len(), 1);
        assert_eq!(view.pending_tickets[0].ticket_id, ticket.ticket_id);
        let generation = view.current.manifest.as_ref().unwrap().generation;
        assert_eq!(generation, if newer_manifest { 2 } else { 1 });
        assert_eq!(
            view.current
                .slot_cut
                .as_ref()
                .unwrap()
                .compaction_generation,
            generation
        );
        assert_eq!(view.current.wal_floor, ticket.wal_floor);
        assert_eq!(view.current.cursor, 2);
        if newer_manifest {
            assert!(view.current.wal.is_empty());
        } else {
            assert_eq!(view.current.wal.len(), 1);
            assert_eq!(view.current.wal[0].request_id, "during");
        }
        assert!(
            engine()
                .compact_if_needed(&principal, id)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            reopened
                .lookup_request(id, "before", &digest1)
                .await
                .unwrap(),
            Some(ack1)
        );
        assert_eq!(
            reopened
                .lookup_request(id, "during", &digest2)
                .await
                .unwrap(),
            Some(ack2)
        );
        let visible = engine().read(&principal, id).await.unwrap();
        assert_eq!(visible.records["near"].document.vector, vec![0., 1.]);
        assert_eq!(visible.cursor, 2);
    }
}

#[tokio::test]
async fn compaction_recomputes_the_safe_floor_after_a_remote_reader_releases() {
    use s3search::metadata::PublishManifestRequest;
    use s3search::model::PinKind;

    let fixture = Fixture::new("compaction_pin_race").await;
    let id = &fixture.id;
    let metadata = fixture.slots();
    let reader = fixture.slots();
    metadata.create_index(id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(id, "writer").await.unwrap();
    let (first, digest) = batch(id, "first", [0., 1.]);
    metadata
        .commit_slot(id, &writer, &first, &digest, &[])
        .await
        .unwrap();
    let pin = reader
        .acquire_pin(
            id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            std::time::Duration::from_secs(120),
        )
        .await
        .unwrap();
    let revision = metadata.lifecycle_view(id).await.unwrap().revision;
    metadata
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        metadata.compact_index(id, &ticket, revision).await,
        Err(s3search::Error::GenerationConflict)
    ));
    let key = s3v_format::layout::request_coordination_context(&fixture.namespace, id, "first")
        .unwrap()
        .object_key;
    let held = fixture
        .store
        .hold_get_at(object_store::path::Path::from(key), 0);
    let compact = tokio::spawn({
        let metadata = metadata.clone();
        let id = id.clone();
        let ticket = ticket.clone();
        async move { metadata.compact_current(&id, &ticket).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), held.entered.notified())
        .await
        .unwrap();
    reader.release_pin(&pin.token).await.unwrap();
    held.release();
    let retired = compact.await.unwrap().unwrap();
    assert_eq!(retired.objects.len(), 1);
    assert_eq!(metadata.snapshot(id).await.unwrap().wal_floor, 1);
    assert_eq!(
        metadata.compact_current(id, &ticket).await.unwrap(),
        retired
    );
}

#[tokio::test]
async fn extending_a_locally_finalized_cut_does_not_reread_old_receipts() {
    let fixture = Fixture::new("finalized_receipt_reads").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (first, first_digest) = batch(&fixture.id, "first", [1., 0.]);
    let first_token = metadata
        .commit_slot(&fixture.id, &writer, &first, &first_digest, &[])
        .await
        .unwrap();
    let key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        &first.request_id,
    )
    .unwrap()
    .object_key;
    fixture.store.fail_next_get_at(&key);
    let (second, digest) = batch(&fixture.id, "second", [0., 1.]);
    assert_eq!(
        metadata
            .commit_slot(&fixture.id, &writer, &second, &digest, &[])
            .await
            .unwrap()
            .unwrap()
            .last_sequence,
        2
    );

    // The injected GET failure must still be pending. Receipt lookup always
    // reads the authoritative record, including after a process restart.
    let reopened = fixture.slots();
    assert!(
        reopened
            .lookup_request(&fixture.id, &first.request_id, &first_digest)
            .await
            .is_err()
    );
    assert_eq!(
        reopened
            .lookup_request(&fixture.id, &first.request_id, &first_digest)
            .await
            .unwrap(),
        first_token
    );
}

#[tokio::test]
async fn slot_fault_matrix_reconciles_without_duplicate_publication() {
    for (create_first, planned_version, fresh_projections) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        reconcile_publication_faults(create_first, planned_version, fresh_projections).await;
    }
}

async fn reconcile_publication_faults(
    create_first: bool,
    planned_version: bool,
    fresh_projections: bool,
) {
    let measurement = Fixture::new("fault_put_count").await;
    let metadata = measurement.publication_slots(create_first, planned_version, fresh_projections);
    metadata
        .create_index(&measurement.id, &schema())
        .await
        .unwrap();
    let writer = metadata
        .claim_writer(&measurement.id, "writer")
        .await
        .unwrap();
    let (probe, digest) = batch(&measurement.id, "request", [1.0, 0.0]);
    measurement.store.reset_stats();
    metadata
        .commit_slot(&measurement.id, &writer, &probe, &digest, &[])
        .await
        .unwrap();
    let puts = measurement.store.stats().put_calls;
    assert!(puts > 0 && puts <= 12, "{:?}", measurement.store.stats());

    for after in 0..puts {
        let fixture = Fixture::new(&format!("slot_fault_{after}")).await;
        let metadata = fixture.publication_slots(create_first, planned_version, fresh_projections);
        metadata.create_index(&fixture.id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
        let (batch, digest) = batch(&fixture.id, "replayed-request", [1.0, 0.0]);
        fixture.store.reset_stats();
        fixture.store.lose_put_response_after(after, false);
        let first = metadata
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await;
        assert!(fixture.store.stats().applied_faults == 1, "fault {after}");
        match first {
            Ok(token) => {
                assert_eq!(
                    token.expect("slot backend returns a token").last_sequence,
                    1,
                    "fault {after}"
                )
            }
            Err(s3search::Error::UnknownOutcome) => {}
            Err(error) => panic!("unexpected error at fault {after}: {error}"),
        }

        let reopened = fixture.publication_slots(create_first, planned_version, fresh_projections);
        let writer = reopened.claim_writer(&fixture.id, "writer").await.unwrap();
        let token = reopened
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await
            .unwrap_or_else(|error| panic!("reconciliation failed at fault {after}: {error}"))
            .expect("native slot protocol is enabled");
        assert_eq!(token.last_sequence, 1, "fault {after}");
        assert_eq!(
            reopened
                .lookup_request(&fixture.id, &batch.request_id, &digest)
                .await
                .unwrap(),
            Some(token),
            "fault {after}"
        );
        let snapshot = reopened.snapshot(&fixture.id).await.unwrap();
        assert_eq!(snapshot.cursor, 1, "fault {after}");
        assert_eq!(snapshot.wal.len(), 1, "fault {after}");
        assert_eq!(
            snapshot.wal[0].request_id, batch.request_id,
            "fault {after}"
        );
        assert!(snapshot.wal[0].slot.is_some(), "fault {after}");
        let body = ObjectStoreBlob::new(fixture.store.clone())
            .get(&snapshot.wal[0].object)
            .await
            .unwrap();
        assert_eq!(
            s3v_query::decode_wal_payload(&fixture.id, &schema(), &snapshot.wal[0], &body).unwrap(),
            batch,
            "fault {after}"
        );
    }
}

#[tokio::test]
async fn changed_request_content_preserves_idempotency_conflict() {
    let fixture = Fixture::new("slot_idempotency_conflict").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (first, first_digest) = batch(&fixture.id, "same-request", [1.0, 0.0]);
    assert_eq!(
        metadata
            .commit_slot(&fixture.id, &writer, &first, &first_digest, &[])
            .await
            .unwrap()
            .expect("native slot protocol is enabled")
            .last_sequence,
        1
    );
    let (changed, changed_digest) = batch(&fixture.id, "same-request", [3.0, 4.0]);
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &changed, &changed_digest, &[])
            .await,
        Err(s3search::Error::IdempotencyConflict)
    ));
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
}

#[tokio::test]
async fn append_precheck_miss_then_group_commit_reconciles_original_member() {
    for overlap in [false, true] {
        check_member_replay_after_precheck_miss(overlap).await;
    }
}

async fn check_member_replay_after_precheck_miss(overlap: bool) {
    let f = Fixture::new("member_precheck").await;
    let open = || {
        s3search::metadata::object::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_overlapping_receipt_precheck(overlap)
    };
    let metadata = open();
    metadata.create_index(&f.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&f.id, "writer").await.unwrap();
    let a = uuid::Uuid::new_v4().to_string();
    let b = uuid::Uuid::new_v4().to_string();
    let (first, digest) = batch(&f.id, &a, [1.0, 0.0]);
    let (second, _) = batch(&f.id, &b, [2.0, 0.0]);

    f.store.reset_stats();
    assert_eq!(
        metadata
            .lookup_before_append(&f.id, &a, &digest)
            .await
            .unwrap(),
        None
    );
    assert_eq!(f.store.stats().get_calls, 2);
    assert_eq!(f.store.stats().put_calls, 0);

    // Another publisher operation wins after the optimistic miss. The
    // standalone append must now resolve its original member sequence.
    let group_id = s3v_commit::encode_queued_group_id([(a.as_str(), 1), (b.as_str(), 1)]).unwrap();
    let mut mutations = first.mutations.clone();
    mutations.extend(second.mutations);
    let (group, _, group_digest) =
        s3v_ingest::prepare_batch(&f.id, &schema(), &group_id, mutations)
            .unwrap()
            .into_parts();
    metadata
        .commit_slot(&f.id, &writer, &group, &group_digest, &[])
        .await
        .unwrap()
        .unwrap();
    let selected = metadata
        .commit_slot(&f.id, &writer, &first, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!((selected.first_sequence, selected.last_sequence), (1, 1));
    let observer = open();
    assert_eq!(
        observer
            .lookup_before_append(&f.id, &a, &digest)
            .await
            .unwrap(),
        Some(selected)
    );
    let (_, changed) = batch(&f.id, &a, [3.0, 4.0]);
    assert!(matches!(
        observer.lookup_before_append(&f.id, &a, &changed).await,
        Err(s3search::Error::IdempotencyConflict)
    ));
    assert_eq!(observer.snapshot(&f.id).await.unwrap().cursor, 2);
}

#[tokio::test]
async fn sequential_slot_writes_reuse_one_execution_tenure() {
    let fixture = Fixture::new("sequential_tenure").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    for sequence in 1..=3u64 {
        let (batch, digest) = batch(
            &fixture.id,
            &format!("write-{sequence}"),
            [sequence as f32, 0.0],
        );
        let token = metadata
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .expect("slot-backed metadata");
        assert_eq!(token.last_sequence, sequence);
    }
    let conditional = s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let raw = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap();
    let control: s3v_proto::SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
    assert!(matches!(
        control.allocation,
        s3v_proto::SlotAllocation::Allocated { writer: ref tenure }
            if tenure.epoch == writer.epoch
    ));
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 3);
    assert_eq!(snapshot.wal.len(), 3);
    let identity = snapshot.slot_cut.unwrap();
    let body = ObjectStoreBlob::new(fixture.store.clone())
        .get(&identity.object)
        .await
        .unwrap();
    let cut = s3v_format::control::decode_cut(&body, &fixture.id, &schema(), &identity.object.key)
        .unwrap();
    let own_fences = s3v_format::control::cut_members(&cut)
        .iter()
        .filter(|member| {
            matches!(
                member,
                s3v_proto::CutMember::Fence { fence, .. } if fence.header.epoch == writer.epoch
            )
        })
        .count();
    assert_eq!(own_fences, 1);
}

#[tokio::test]
async fn slot_load_uses_one_versioned_control_read() {
    let fixture = Fixture::new("slot_single_control_read").await;
    one_slot_write(&fixture, "one-control").await;
    let metadata = fixture.slots();
    fixture.store.reset_stats();
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(
        fixture.store.stats().get_calls,
        4,
        "head check, control, sealed cut and lifecycle Root"
    );
}

#[tokio::test]
async fn prepared_append_rechecks_compaction_fence_and_resource_retirement() {
    for reuse in [false, true] {
        check_prepared_append_races(reuse).await;
    }
}

async fn check_prepared_append_races(reuse: bool) {
    use s3search::metadata::PublishManifestRequest;
    use s3v_format::layout::{CoordinationKind, coordination_context};

    for race in ["compact", "replace", "retire", "cancel", "exhaust"] {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let fixture = Fixture::new(race).await;
            let id = &fixture.id;
            let first = s3search::metadata::object::ObjectMetadata::new(
                fixture.store.clone(),
                &fixture.namespace,
                None,
            )
            .unwrap()
            .with_create_first_publication(race == "compact")
            .with_verified_retry_slot(reuse)
            .with_planned_request_version(reuse);
            let other = fixture.slots();
            first.create_index(id, &schema()).await.unwrap();
            let owner = first.claim_writer(id, "old").await.unwrap();
            let (seed, digest) = batch(id, "seed", [1., 0.]);
            let seed_ack = first
                .commit_slot(id, &owner, &seed, &digest, &[])
                .await
                .unwrap()
                .unwrap();
            let manifest = first_manifest(id);
            let checkpoint = || {
                other.publish_manifest(PublishManifestRequest {
                    id,
                    writer: &owner,
                    expected_generation: 0,
                    manifest: &manifest,
                })
            };
            if race == "compact" {
                checkpoint().await.unwrap();
            }
            let key = coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl)
                .unwrap()
                .object_key;
            let held = fixture.store.hold_next_update(key.clone().into());
            fixture.store.reset_stats();
            let (pending, digest) = batch(id, "pending", [0., 1.]);
            let commit = || first.commit_slot(id, &owner, &pending, &digest, &[]);
            let mut writing = Box::pin(commit());
            tokio::select! {
                _=held.entered.notified()=>{},
                r=&mut writing=>panic!("append unexpectedly finished {r:?}"),
            }
            let receipt = || other.lookup_request(id, "pending", &digest);
            match race {
                "retire" => {
                    let tombstone = other.retire_resource(id).await.unwrap();
                    held.release();
                    assert!(matches!(writing.await, Err(s3search::Error::NotFound)));
                    assert_eq!(
                        other.resource_retirement(id).await.unwrap(),
                        Some(tombstone)
                    );
                    assert_eq!(
                        other
                            .retired_lifecycle_view(id)
                            .await
                            .unwrap()
                            .current
                            .cursor,
                        1
                    );
                    return;
                }
                "replace" => {
                    let new_owner = other.claim_writer(id, "new").await.unwrap();
                    let before = other.snapshot(id).await.unwrap();
                    let selected = receipt().await.unwrap();
                    held.release();
                    match selected {
                        Some(token) => assert_eq!(writing.await.unwrap(), Some(token)),
                        None => assert!(matches!(writing.await, Err(s3search::Error::Fenced))),
                    }
                    let after = other.snapshot(id).await.unwrap();
                    assert_eq!(after.slot_cut, before.slot_cut);
                    assert_eq!(after.cursor, before.cursor);
                    let (next, digest) = batch(id, "next", [2., 0.]);
                    assert!(matches!(
                        first.commit_slot(id, &owner, &next, &digest, &[]).await,
                        Err(s3search::Error::Fenced)
                    ));
                    let ack = other
                        .commit_slot(id, &new_owner, &next, &digest, &[])
                        .await
                        .unwrap()
                        .unwrap();
                    assert_eq!(ack.first_sequence, before.cursor + 1);
                    return;
                }
                "compact" => {
                    let previous_cut = other.snapshot(id).await.unwrap().slot_cut.unwrap();
                    let revision = other.lifecycle_view(id).await.unwrap().revision;
                    let ticket = other
                        .compact_index(id, &uuid::Uuid::new_v4().to_string(), revision)
                        .await
                        .unwrap();
                    assert_eq!(ticket.wal_floor, 1);
                    let compacted = other.snapshot(id).await.unwrap();
                    assert_eq!(compacted.cursor, seed_ack.last_sequence);
                    let compacted_cut = compacted.slot_cut.unwrap();
                    assert!(
                        compacted_cut.compaction_generation > previous_cut.compaction_generation
                    );
                    assert_eq!(fixture.store.stats().slot_put_calls, 1);
                    held.release();
                    assert_eq!(writing.await.unwrap().unwrap().last_sequence, 2);
                    let reopened = fixture.slots();
                    let snapshot = reopened.snapshot(id).await.unwrap();
                    assert_eq!(snapshot.wal_floor, 1);
                    assert_eq!(
                        snapshot.slot_cut.unwrap().compaction_generation,
                        compacted_cut.compaction_generation
                    );
                    let wal = snapshot
                        .wal
                        .iter()
                        .find(|wal| wal.request_id == pending.request_id)
                        .unwrap();
                    let body = ObjectStoreBlob::new(fixture.store.clone())
                        .get(&wal.object)
                        .await
                        .unwrap();
                    assert_eq!(
                        s3v_query::decode_wal_payload(id, &schema(), wal, &body).unwrap(),
                        pending
                    );

                    assert_eq!(
                        fixture.store.stats().slot_put_calls,
                        if reuse { 1 } else { 2 }
                    );
                }
                "cancel" => {
                    checkpoint().await.unwrap();
                    let second = fixture.store.hold_next_update(key.into());
                    held.release();
                    tokio::select! {
                        _=second.entered.notified()=>{},
                        r=&mut writing=>panic!("expected retry at control update: {r:?}"),
                    }
                    drop(writing);
                    assert_eq!(other.snapshot(id).await.unwrap().cursor, 1);
                    assert_eq!(commit().await.unwrap().unwrap().last_sequence, 2);
                }
                "exhaust" => {
                    fixture.store.reset_stats();
                    fixture.store.reject_conditional_puts_at(&key, 8);
                    held.release();
                    assert!(matches!(
                        writing.await,
                        Err(s3search::Error::UnknownOutcome)
                    ));
                    assert_eq!(fixture.store.stats().conditional_rejections, 8);
                    assert_eq!(other.snapshot(id).await.unwrap().cursor, 1);
                    assert_eq!(commit().await.unwrap().unwrap().last_sequence, 2);
                }
                _ => unreachable!(),
            }
            let token = receipt().await.unwrap().unwrap();
            assert_eq!(
                (token.first_sequence, token.last_sequence),
                (seed_ack.last_sequence + 1, 2)
            );
            assert_eq!(other.snapshot(id).await.unwrap().cursor, 2);
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn prepared_creators_reconcile_the_existing_winner() {
    use bytes::Bytes;
    let fixture = Fixture::new("prepared_creators").await;
    let adapter = || ObjectStoreBlob::new(fixture.store.clone()).with_conditional_blobs();
    let first = adapter();
    let second = adapter();
    let key = "race/canonical";
    let winner = Bytes::from_static(b"winner");
    let a = first.prepare_put(key, winner.clone()).await.unwrap();
    let same = second.prepare_put(key, winner.clone()).await.unwrap();
    let other = second
        .prepare_put(key, Bytes::from_static(b"loser"))
        .await
        .unwrap();
    // Both adapters prepared before there was a winner. Publish in a fixed order.
    fixture.store.reset_stats();
    let reference = first.create_prepared(a).await.unwrap();
    assert_eq!(fixture.store.stats().get_calls, 0);
    assert_eq!(second.create_prepared(same).await.unwrap(), reference);
    assert!(matches!(
        second.create_prepared(other).await,
        Err(s3v_objstore::Error::IdempotencyConflict)
    ));
    let stats = fixture.store.stats();
    assert_eq!((stats.creates, stats.get_calls), (3, 2));
    assert_eq!(first.get(&reference).await.unwrap(), winner);
    let unconditional = ObjectStoreBlob::new(fixture.store.clone());
    let p = unconditional
        .prepare_put(key, Bytes::from_static(b"overwrite"))
        .await
        .unwrap();
    assert!(matches!(
        unconditional.create_prepared(p).await,
        Err(s3v_objstore::Error::Invalid(_))
    ));
    assert_eq!(first.get(&reference).await.unwrap(), winner);
}

#[tokio::test]
async fn planned_create_returns_only_its_own_version() {
    use bytes::Bytes;
    use s3v_objstore::{ConditionalState, Error};
    let fixture = Fixture::new("planned_reply").await;
    let id = &fixture.id;
    let state = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let body = Bytes::from_static(b"planned");
    for (request, etag, gets) in [
        ("ordinary", None, 0),
        ("missing", Some(None), 1),
        ("wildcard", Some(Some("*")), 1),
    ] {
        if let Some(tag) = etag {
            fixture.store.replace_next_reply_etag(tag);
        }
        fixture.store.reset_stats();
        let version = state
            .create_request_version(id, request, body.clone())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fixture.store.stats().get_calls, gets);
        assert!(version.same_revision(&state.read_request(id, request).await.unwrap().unwrap()));
        assert!(
            state
                .create_request_version(id, request, body.clone())
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            state
                .write_request(id, request, Some(&version), body.clone())
                .await
                .unwrap()
        );
        assert!(
            !state
                .write_request(id, request, Some(&version), Bytes::from_static(b"stale"))
                .await
                .unwrap()
        );
    }
    fixture.store.reset_stats();
    fixture.store.lose_put_response_after(0, false);
    let own = state
        .create_request_version(id, "lost", body.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            fixture.store.stats().applied_faults,
            fixture.store.stats().get_calls
        ),
        (1, 1)
    );
    assert!(own.same_revision(&state.read_request(id, "lost").await.unwrap().unwrap()));
    fixture.store.lose_put_response_after(0, true);
    assert!(matches!(
        state
            .create_request_version(id, "outage", body.clone())
            .await,
        Err(Error::UnknownOutcome)
    ));
    let key = s3v_format::layout::request_coordination_context(&fixture.namespace, id, "race")
        .unwrap()
        .object_key;
    let hold = fixture.store.hold_get_at(key.into(), 0);
    fixture.store.replace_next_reply_etag(None);
    let mut creating = Box::pin(state.create_request_version(id, "race", body.clone()));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select!{ _ = hold.entered.notified()=>{}, r=&mut creating=>panic!("expected blocked readback, resolved: {}",r.is_ok()) }
        let original = state.read_request(id,"race").await.unwrap().unwrap();
        assert!(state.write_request(id,"race",Some(&original),body.clone()).await.unwrap());
        hold.release();
        assert!(matches!(creating.await,Err(Error::UnknownOutcome)));
        assert!(!state.read_request(id,"race").await.unwrap().unwrap().same_revision(&original));
    }).await.unwrap();
    let spaces = state.with_spaces_etags(true);
    fixture
        .store
        .replace_next_reply_etag(Some("unusable-spaces-tag"));
    fixture.store.reset_stats();
    let observed = spaces
        .create_request_version(id, "spaces-tag", body.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fixture.store.stats().get_calls, 1);
    // This fixture's backend uses its own quoted If-Match convention. Compare the
    // normalized create evidence with the normal Spaces-mode authenticated read.
    assert!(
        observed.same_revision(
            &spaces
                .read_request(id, "spaces-tag")
                .await
                .unwrap()
                .unwrap()
        )
    );
}

#[tokio::test]
async fn delayed_planned_create_reply_cannot_publish_after_takeover() {
    use s3v_commit::{CommitError, ObjectMetadata};
    let fixture = Fixture::new("planned_takeover").await;
    let id = &fixture.id;
    let open = || {
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_planned_request_version(true)
    };
    let first = open();
    first.create_index(id, &schema()).await.unwrap();
    let old = first.claim_writer(id, "first").await.unwrap();
    let (seed, seed_digest) = batch(id, "seed", [1., 0.]);
    let seed_ack = first
        .commit_slot(id, &old, &seed, &seed_digest)
        .await
        .unwrap();
    let (pending, digest) = batch(id, "pending", [0., 1.]);
    let key = s3v_format::layout::request_coordination_context(&fixture.namespace, id, "pending")
        .unwrap()
        .object_key;
    let hold = fixture.store.hold_applied_create_response(key.into());
    let mut appending = Box::pin(first.commit_slot(id, &old, &pending, &digest));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select!{_ = hold.entered.notified()=>{}, r=&mut appending=>panic!("expected held planned create: {r:?}")}
        let second = open();
        let owner = second.claim_writer(id, "second").await.unwrap();
        let (next, next_digest) = batch(id,"new-owner",[1.,1.]);
        let ack = second.commit_slot(id,&owner,&next,&next_digest).await.unwrap();
        assert_eq!(ack.first_sequence, seed_ack.last_sequence + 1);
        hold.release();
        assert!(matches!(appending.await,Err(CommitError::UnknownOutcome | CommitError::Fenced)));
        let fresh = open();
        assert_eq!(fresh.snapshot(id).await.unwrap().cursor, ack.last_sequence);
        assert_eq!(fresh.lookup_request_receipt(id,"pending").await.unwrap(),None);
        assert_eq!(fresh.lookup_request_receipt(id,"seed").await.unwrap(),Some(seed_ack));
        assert_eq!(fresh.lookup_request_receipt(id,"new-owner").await.unwrap(),Some(ack));
    }).await.unwrap();
}

#[tokio::test]
async fn committing_reply_is_stale_after_another_owner_replays_the_request() {
    use s3v_commit::ObjectMetadata;
    use s3v_objstore::ConditionalState;
    let fixture = Fixture::new("committing_takeover").await;
    let id = &fixture.id;
    let open = || {
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_planned_request_version(true)
            .with_committing_request_version(true)
    };
    let requests = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let old = open();
    old.create_index(id, &schema()).await.unwrap();
    let old_writer = old.claim_writer(id, "first").await.unwrap();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let seed_ack = old
        .commit_slot(id, &old_writer, &seed, &digest)
        .await
        .unwrap();
    let (pending, digest) = batch(id, "pending", [0., 1.]);
    let key = s3v_format::layout::request_coordination_context(&fixture.namespace, id, "pending")
        .unwrap()
        .object_key;
    let hold = fixture.store.hold_applied_update_response(key.into());
    let mut writing = Box::pin(old.commit_slot(id, &old_writer, &pending, &digest));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            _ = hold.entered.notified() => {},
            result = &mut writing => panic!("expected held committing update: {result:?}"),
        }
        let stale = requests.read_request(id, "pending").await.unwrap().unwrap();
        let next = open();
        let owner = next.claim_writer(id, "second").await.unwrap();
        let ack = next
            .commit_slot(id, &owner, &pending, &digest)
            .await
            .unwrap();
        assert_eq!(ack.first_sequence, seed_ack.last_sequence + 1);
        let selected = requests.read_request(id, "pending").await.unwrap().unwrap();
        assert!(!stale.same_revision(&selected));
        assert!(
            !requests
                .write_request(id, "pending", Some(&stale), stale.bytes.clone())
                .await
                .unwrap()
        );
        hold.release();
        assert_eq!(writing.await.unwrap(), ack);
        let fresh = open();
        let snapshot = fresh.snapshot(id).await.unwrap();
        assert_eq!(snapshot.cursor, ack.last_sequence);
        let wal = snapshot
            .wal
            .iter()
            .find(|wal| wal.request_id == pending.request_id)
            .unwrap();
        let body = ObjectStoreBlob::new(fixture.store.clone())
            .get(&wal.object)
            .await
            .unwrap();
        assert_eq!(
            s3v_query::decode_wal_payload(id, &schema(), wal, &body).unwrap(),
            pending
        );
        assert_eq!(
            fresh.lookup_request_receipt(id, "pending").await.unwrap(),
            Some(ack)
        );
        assert_eq!(
            fresh.lookup_request_receipt(id, "seed").await.unwrap(),
            Some(seed_ack)
        );
        assert!(
            selected.same_revision(&requests.read_request(id, "pending").await.unwrap().unwrap())
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn committing_version_reconciles_lost_and_unusable_replies() {
    use bytes::Bytes;
    use s3v_objstore::{ConditionalState, Error};
    let fixture = Fixture::new("committing_version").await;
    let state = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    for case in ["confirmed", "missing", "lost", "outage"] {
        let planned = state
            .create_request_version(&fixture.id, case, Bytes::from_static(b"planned"))
            .await
            .unwrap()
            .unwrap();
        fixture.store.reset_stats();
        match case {
            "missing" => fixture.store.replace_next_reply_etag(None),
            "lost" | "outage" => fixture.store.lose_put_response_after(0, case == "outage"),
            _ => {}
        }
        let body = Bytes::from_static(b"committing");
        let response = state
            .write_request_version(&fixture.id, case, Some(&planned), body.clone())
            .await;
        assert_eq!(
            fixture.store.stats().get_calls,
            usize::from(case != "confirmed")
        );
        let observed = state
            .read_request(&fixture.id, case)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(observed.bytes, body);
        if case == "outage" {
            assert!(matches!(response, Err(Error::UnknownOutcome)));
        } else {
            assert!(observed.same_revision(&response.unwrap().unwrap()));
        }
        assert!(
            state
                .write_request_version(&fixture.id, case, Some(&planned), body)
                .await
                .unwrap()
                .is_none()
        );
    }
}

#[tokio::test]
async fn overlapping_writer_reads_share_budget_release_on_cancel_and_reject_damage() {
    use s3v_objstore::{ConditionalState, ImmutableIoBudget};
    use std::{sync::Arc, time::Duration};
    let f = Fixture::new("parallel_writer").await;
    let io = ImmutableIoBudget::default();
    let m = s3search::metadata::object::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_shared_immutable_io_budget(&io)
        .with_overlapping_control_reads(true)
        .with_overlapping_writer_reads(true);
    m.create_index(&f.id, &schema()).await.unwrap();
    let token = m.claim_writer(&f.id, "owner").await.unwrap();
    let state = ConditionalState::new(
        f.store.clone(),
        &f.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let raw = state.read(&f.id, "slot-control").await.unwrap().unwrap();
    let control: s3v_proto::SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
    let cut_key = control.sealed_cut.object.key;
    let root_key = control.root.unwrap().object.key;
    let resolve = || m.publication_writer_schema(&f.id, "owner", None);
    for cancel in [true, false] {
        // Leave just one pending slot for the serial-fallback case.
        let reserved = if cancel { 0 } else { io.capacity().1 - 1 };
        let _other = io
            .pending_owner()
            .acquire_many_owned(reserved as u32)
            .await
            .unwrap();
        let hold = f.store.hold_get_at(cut_key.clone().into(), 0);
        f.store.reset_stats();
        let mut request = Box::pin(resolve());
        tokio::time::timeout(Duration::from_secs(3),async {
            tokio::select!{_=hold.entered.notified()=>(), r=&mut request=>panic!("cut was not held: {r:?}")}
            if cancel {
                while f.store.stats().root_get_calls==0 {
                    tokio::select!{_=tokio::task::yield_now()=>(), r=&mut request=>panic!("returned without cut: {r:?}")}
                }
                drop(request);
                hold.release();
            } else {
                assert_eq!(f.store.stats().root_get_calls,0);
                hold.release();
                assert_eq!(request.await.unwrap(),Some((token.clone(),schema())));
                assert_eq!(f.store.stats().root_get_calls,1);
            }
        }).await.unwrap();
        assert_eq!(io.available_pending(), io.capacity().1 - reserved);
        assert_eq!(io.active_owner().available_permits(), io.capacity().0);
    }
    for key in [&cut_key, &root_key] {
        f.store.fail_next_get_at(key);
        assert!(resolve().await.is_err());
        assert_eq!(resolve().await.unwrap(), Some((token.clone(), schema())));
    }
    use object_store::ObjectStoreExt;
    for key in [&cut_key, &root_key] {
        let path = object_store::path::Path::from(key.clone());
        let original = f.store.get(&path).await.unwrap().bytes().await.unwrap();
        f.store.delete(&path).await.unwrap();
        assert!(resolve().await.is_err());
        f.store
            .put(&path, bytes::Bytes::from_static(b"damaged").into())
            .await
            .unwrap();
        assert!(resolve().await.is_err());
        f.store.put(&path, original.into()).await.unwrap();
    }

    // Advance control while the old cut is being read. The original observation
    // can resolve, but can never authorize publication with the old tenure.
    let hold = f.store.hold_get_at(cut_key.into(), 0);
    let mut request = Box::pin(resolve());
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            r = &mut request => panic!("expected a held old cut, got {r:?}"),
        }
        let successor = f.slots();
        let next = successor
            .assigned_api_writer(&f.id, &token, "replacement")
            .await
            .unwrap();
        hold.release();
        assert_eq!(request.await.unwrap(), Some((token.clone(), schema())));
        let (stale, digest) = batch(&f.id, "stale-overlap", [1., 0.]);
        assert!(matches!(
            m.commit_slot(&f.id, &token, &stale, &digest, &[]).await,
            Err(s3search::Error::Fenced)
        ));
        assert!(
            successor
                .lookup_request(&f.id, "stale-overlap", &digest)
                .await
                .unwrap()
                .is_none()
        );
        let (fresh, digest) = batch(&f.id, "fresh-overlap", [0., 1.]);
        let ack = successor
            .commit_slot(&f.id, &next, &fresh, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!((ack.first_sequence, ack.last_sequence), (1, 1));
        assert_eq!(
            successor
                .lookup_request(&f.id, "fresh-overlap", &digest)
                .await
                .unwrap(),
            Some(ack)
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn independent_encrypted_projection_creators_reconcile_actual_winner() {
    use bytes::Bytes;
    use s3search::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use s3v_objstore::Error;
    use std::sync::Arc;

    let fixture = Fixture::new("projection_create").await;
    let open = || {
        let manager = LocalKeyManager::new(
            fixture.id.tenant.clone(),
            "retained".into(),
            SecretKey::new([17; 32]),
        )
        .unwrap();
        ObjectStoreBlob::new(fixture.store.clone())
            .with_conditional_blobs()
            .with_encryption(Arc::new(EnvelopeCodec::new(Arc::new(manager))))
    };
    let key = |slot| {
        s3v_format::layout::slot_cut_object_key(
            &fixture.id,
            slot,
            "12d85177-a661-4a3a-9419-b734aa207090",
        )
        .unwrap()
    };
    let payload = Bytes::from_static(b"projection");
    let first = open();
    let second = open();
    let held = fixture.store.hold_applied_create_response(key(1).into());
    let mut creating = Box::pin(first.create_verified_projection(key(1), payload.clone()));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! { _ = held.entered.notified() => {}, r = &mut creating => panic!("create escaped hold: {r:?}") }
        let winner = second.create_verified_projection(key(1), payload.clone()).await.unwrap();
        held.release();
        assert_eq!(creating.await.unwrap(), winner);
        assert!(matches!(second.create_verified_projection(key(1), Bytes::from_static(b"conflict")).await, Err(Error::IdempotencyConflict)));
        assert_eq!(first.observe_object(key(1)).await.unwrap(), Some((winner, payload.clone())));
    }).await.unwrap();
    fixture
        .store
        .lose_path_put_response_with_read_outage(&key(2), 0, 0);
    let recovered = first
        .create_verified_projection(key(2), payload.clone())
        .await
        .unwrap();
    assert_eq!(
        second.observe_object(key(2)).await.unwrap(),
        Some((recovered, payload.clone()))
    );
    fixture
        .store
        .lose_path_put_response_with_read_outage(&key(3), 0, 2);
    assert!(matches!(
        first
            .create_verified_projection(key(3), payload.clone())
            .await,
        Err(Error::UnknownOutcome)
    ));
    fixture.store.clear_read_faults();
    second
        .create_verified_projection(key(3), payload.clone())
        .await
        .unwrap();
    fixture.store.fail_path_put(&key(4), false);
    assert!(matches!(
        second.create_verified_projection(key(4), payload).await,
        Err(Error::UnknownOutcome)
    ));
    assert!(first.observe_object(key(4)).await.unwrap().is_none());

    use object_store::ObjectStoreExt;
    let original = fixture
        .store
        .get(&key(1).into())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    for (target, bytes) in [(5, original), (6, Bytes::from_static(b"damaged"))] {
        fixture
            .store
            .put(&key(target).into(), bytes.into())
            .await
            .unwrap();
        assert!(matches!(
            second
                .create_verified_projection(key(target), Bytes::from_static(b"projection"))
                .await,
            Err(Error::Cipher(_) | Error::Corrupt(_) | Error::Unauthorized)
        ));
    }
}

#[tokio::test]
async fn overlapping_control_reads_preserve_exclusion_and_conditional_budget() {
    use bytes::Bytes;
    use object_store::ObjectStoreExt;
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use s3v_objstore::{ConditionalOperationBudget, ConditionalState};
    use std::{sync::Arc, time::Duration};

    let f = Fixture::new("parallel_control").await;
    let budget = ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(2),
    ));
    let m = s3search::metadata::object::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_shared_conditional_budget(&budget)
        .with_overlapping_control_reads(true);
    m.create_index(&f.id, &schema()).await.unwrap();
    let token = m.claim_writer(&f.id, "owner").await.unwrap();
    let path = |kind| {
        object_store::path::Path::from(
            coordination_context(&f.namespace, &f.id, kind)
                .unwrap()
                .object_key,
        )
    };
    let head = path(CoordinationKind::Head);
    let control = path(CoordinationKind::SlotControl);
    let resolve = || m.publication_writer_schema(&f.id, "owner", None);
    for reserved in [0, 1] {
        let _other = budget
            .operations()
            .clone()
            .acquire_many_owned(reserved)
            .await
            .unwrap();
        let hold = f.store.hold_get_at(head.clone(), 0);
        f.store.reset_stats();
        let mut request = Box::pin(resolve());
        tokio::time::timeout(Duration::from_secs(3), async {
            tokio::select! { _ = hold.entered.notified() => (), r = &mut request => panic!("head was not held: {r:?}") }
            assert!(futures::poll!(&mut request).is_pending());
            assert_eq!(f.store.stats().get_calls, if reserved == 0 {2} else {1});
            if reserved == 0 { drop(request); hold.release(); }
            else { hold.release(); assert_eq!(request.await.unwrap(),Some((token.clone(),schema()))); }
        }).await.unwrap();
        assert_eq!(
            budget.operations().available_permits(),
            2 - reserved as usize
        );
    }
    for key in [&head, &control] {
        f.store.fail_next_get_at(key.as_ref());
        assert!(resolve().await.is_err());
    }
    let original = f.store.get(&control).await.unwrap().bytes().await.unwrap();
    f.store.delete(&control).await.unwrap();
    assert!(matches!(resolve().await, Err(s3search::Error::NotFound)));
    f.store
        .put(&control, Bytes::from_static(b"broken").into())
        .await
        .unwrap();
    assert!(resolve().await.is_err());
    f.store.put(&control, original.into()).await.unwrap();
    let legacy = ConditionalState::new(
        f.store.clone(),
        &f.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    assert!(
        legacy
            .write(&f.id, "head", None, Bytes::from_static(b"legacy"))
            .await
            .unwrap()
    );
    assert!(matches!(
        resolve().await,
        Err(s3search::Error::AlreadyExists)
    ));
    // Force the speculative control read to fail before the legacy head returns.
    let hold = f.store.hold_get_at(head, 0);
    f.store.fail_next_get_at(control.as_ref());
    f.store.reset_stats();
    let mut request = Box::pin(resolve());
    tokio::time::timeout(Duration::from_secs(3), async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            r = &mut request => panic!("failed before checking the head: {r:?}"),
        }
        assert!(futures::poll!(&mut request).is_pending());
        assert_eq!(f.store.stats().get_calls, 2);
        hold.release();
        assert!(matches!(request.await, Err(s3search::Error::AlreadyExists)));
    })
    .await
    .unwrap();
    let _held_budget = budget
        .operations()
        .clone()
        .acquire_many_owned(2)
        .await
        .unwrap();
    f.store.reset_stats();
    assert!(matches!(resolve().await, Err(s3search::Error::Capacity(_))));
    assert_eq!(f.store.stats().get_calls, 0);
}

#[tokio::test]
async fn same_runtime_append_during_compaction_preparation_preserves_floor_and_ticket() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::{SlotArchiveKind, slot_archive_path};
    use std::{sync::Arc, time::Duration};
    for (prepare, fail_retry_read) in [(false, false), (true, false), (true, true)] {
        let f = Fixture::new("compact_preparation_race").await;
        let id = &f.id;
        let m = Arc::new(
            ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                .unwrap()
                .with_optimistic_compaction_attempts(usize::from(prepare))
                .with_compaction_membership_reuse(fail_retry_read),
        );
        m.create_index(id, &schema()).await.unwrap();
        let writer = m.claim_writer(id, "writer").await.unwrap();
        let (seed, seed_digest) = batch(id, "seed", [1., 0.]);
        let first = m
            .commit_slot(id, &writer, &seed, &seed_digest, &[])
            .await
            .unwrap()
            .unwrap();
        m.publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let key = slot_archive_path(id, SlotArchiveKind::Ticket, &ticket_id)
            .unwrap()
            .object_key;
        let hold = f.store.hold_get_at(key.clone().into(), 0);
        let timeout = Duration::from_secs(5);
        let mut compacting = Box::pin(m.compact_current(id, &ticket_id));
        let race = async {
            tokio::select! {
                _ = hold.entered.notified() => (),
                result = &mut compacting => panic!("ticket lookup escaped hold: {result:?}"),
            }
            let (row, digest) = batch(id, "during", [0., 1.]);
            let mut appending = Box::pin(m.commit_slot(id, &writer, &row, &digest, &[]));
            let (ticket, ack) = if prepare {
                let ack = (&mut appending).await.unwrap().unwrap();
                let view = f.slots().snapshot(id).await.unwrap();
                assert_eq!((view.wal_floor, view.cursor), (0, 2));
                if fail_retry_read {
                    // The next ticket lookup is on a fresh load after the
                    // optimistic selection lost its exact predecessor.
                    let retry = f.store.hold_get_at(key.into(), 0);
                    hold.release();
                    tokio::select! {
                        _ = retry.entered.notified() => (),
                        r = &mut compacting => panic!("missing compaction retry: {r:?}"),
                    }
                    let receipt =
                        s3v_format::layout::request_coordination_context(&f.namespace, id, "seed")
                            .unwrap();
                    f.store.fail_next_get_at(&receipt.object_key);
                    retry.release();
                    assert!(compacting.await.is_err());
                    let unchanged = f.slots().lifecycle_view(id).await.unwrap();
                    assert_eq!(
                        (unchanged.current.wal_floor, unchanged.current.cursor),
                        (0, 2)
                    );
                    assert!(unchanged.pending_tickets.is_empty());
                    (m.compact_current(id, &ticket_id).await.unwrap(), ack)
                } else {
                    hold.release();
                    (compacting.await.unwrap(), ack)
                }
            } else {
                assert!(
                    tokio::time::timeout(Duration::from_millis(50), &mut appending)
                        .await
                        .is_err()
                );
                hold.release();
                let (t, a) = tokio::join!(compacting, appending);
                (t.unwrap(), a.unwrap().unwrap())
            };
            assert_eq!(ticket.wal_floor, 1);
            assert_eq!(ack.first_sequence, first.last_sequence + 1);
            let reopened = f.slots();
            assert_eq!(
                reopened.retirement_ticket(id, &ticket_id).await.unwrap(),
                ticket
            );
            let view = reopened.lifecycle_view(id).await.unwrap();
            assert_eq!(view.pending_tickets.len(), 1);
            assert_eq!(
                (
                    view.current.wal_floor,
                    view.current.cursor,
                    view.current.wal.len()
                ),
                (1, 2, 1)
            );
            assert_eq!(view.current.wal[0].request_id, "during");
            assert_eq!(
                reopened
                    .lookup_request(id, "seed", &seed_digest)
                    .await
                    .unwrap(),
                Some(first)
            );
            assert_eq!(
                reopened
                    .lookup_request(id, "during", &digest)
                    .await
                    .unwrap(),
                Some(ack)
            );
        };
        tokio::time::timeout(timeout, race).await.unwrap();
    }
}

#[tokio::test]
async fn compaction_retry_reuses_only_verified_historical_membership() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::{SlotArchiveKind, slot_archive_path};
    use std::time::Duration;

    for (reuse, fail_mutable_receipt, cross_visit) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (false, true, true),
    ] {
        let f = Fixture::new("retry_historical_cut").await;
        let id = &f.id;
        let metadata = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_optimistic_compaction_attempts(1)
            .with_compaction_membership_reuse(reuse)
            .with_cross_visit_compaction_proofs(cross_visit);
        metadata.create_index(id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(id, "writer").await.unwrap();
        let append = |name| {
            let (row, digest) = batch(id, name, [1., 0.]);
            let (metadata, writer) = (&metadata, &writer);
            async move {
                let ack = metadata
                    .commit_slot(id, writer, &row, &digest, &[])
                    .await
                    .unwrap()
                    .unwrap();
                (row.request_id, digest, ack)
            }
        };
        let first = append("seed").await;
        let history = metadata.snapshot(id).await.unwrap().slot_cut.unwrap();
        let second = append("tail").await;
        metadata
            .publish_manifest(PublishManifestRequest {
                id,
                writer: &writer,
                expected_generation: 0,
                manifest: &first_manifest(id),
            })
            .await
            .unwrap();
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let key = slot_archive_path(id, SlotArchiveKind::Ticket, &ticket_id)
            .unwrap()
            .object_key;
        let hold = f.store.hold_get_at(key.clone().into(), 0);
        let mut compaction = Box::pin(metadata.compact_current(id, &ticket_id));
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                _ = hold.entered.notified() => (),
                r = &mut compaction => panic!("first attempt escaped hold: {r:?}"),
            }
            let third = append("during").await;
            let retry = f.store.hold_get_at(key.into(), 0);
            hold.release();
            tokio::select! {
                _ = retry.entered.notified() => (),
                r = &mut compaction => panic!("missing locked retry: {r:?}"),
            }
            let failure_key = if fail_mutable_receipt {
                s3v_format::layout::request_coordination_context(&f.namespace, id, &first.0)
                    .unwrap()
                    .object_key
            } else {
                history.object.key.clone()
            };
            f.store.fail_next_get_at(&failure_key);
            retry.release();
            let result = compaction.await;
            let ticket = if reuse && !fail_mutable_receipt {
                let ticket = result.unwrap();
                // The injected failure remains armed for the historical GET.
                assert!(
                    ObjectStoreBlob::new(f.store.clone())
                        .get(&history.object)
                        .await
                        .is_err()
                );
                ticket
            } else {
                assert!(result.is_err());
                let view = f.slots().lifecycle_view(id).await.unwrap();
                assert_eq!((view.current.wal_floor, view.current.cursor), (0, 3));
                assert!(view.pending_tickets.is_empty());
                if cross_visit {
                    // The second invocation must still check the mutable receipt
                    // but may reuse the historical proof completed before the stale CAS.
                    f.store.fail_next_get_at(&history.object.key);
                }
                let ticket = metadata.compact_current(id, &ticket_id).await.unwrap();
                if cross_visit {
                    assert!(
                        ObjectStoreBlob::new(f.store.clone())
                            .get(&history.object)
                            .await
                            .is_err()
                    );
                }
                ticket
            };
            let reopened = f.slots();
            assert_eq!(ticket.wal_floor, 1);
            let view = reopened.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (1, 3));
            assert_eq!(view.pending_tickets.len(), 1);
            for (name, digest, ack) in [first, second, third] {
                assert_eq!(
                    reopened.lookup_request(id, &name, &digest).await.unwrap(),
                    Some(ack)
                );
            }
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
#[ignore = "controlled receipt GET hold during a stale compaction retry"]
async fn blocked_receipt_during_locked_compaction() {
    for hint in [false, true] {
        eprintln!("blocked_receipt_case start hint={hint}");
        blocked_receipt_case(hint).await;
    }
}

async fn blocked_receipt_case(hint: bool) {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::{SlotArchiveKind, request_coordination_context, slot_archive_path};
    use std::time::Duration;
    let f = Fixture::new("blocked_compaction_receipt").await;
    let id = &f.id;
    let m = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_optimistic_compaction_attempts(1)
        .with_stale_compaction_hint(hint);
    m.create_index(id, &schema()).await.unwrap();
    let writer = m.claim_writer(id, "writer").await.unwrap();
    let append = |name| {
        let (row, digest) = batch(id, name, [1., 0.]);
        let (m, writer) = (&m, &writer);
        async move {
            let token = m
                .commit_slot(id, writer, &row, &digest, &[])
                .await
                .unwrap()
                .unwrap();
            (row.request_id, digest, token)
        }
    };
    let first = append("seed").await;
    m.publish_manifest(PublishManifestRequest {
        id,
        writer: &writer,
        expected_generation: 0,
        manifest: &first_manifest(id),
    })
    .await
    .unwrap();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let key = slot_archive_path(id, SlotArchiveKind::Ticket, &ticket_id)
        .unwrap()
        .object_key;
    let gate = f.store.hold_get_at(key.clone().into(), 0);
    let mut compaction = Box::pin(m.compact_current(id, &ticket_id));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            _ = gate.entered.notified() => (),
            r = &mut compaction => panic!("missing preparation: {r:?}"),
        }
        let second = append("invalidate-base").await;
        let retry = f.store.hold_get_at(key.into(), 0);
        gate.release();
        tokio::select! {
            _ = retry.entered.notified() => (),
            r = &mut compaction => panic!("missing retry: {r:?}"),
        }
        let receipt = request_coordination_context(&f.namespace, id, "seed").unwrap();
        let read = f.store.hold_get_at(receipt.object_key.into(), 0);
        retry.release();
        tokio::select! {
            _ = read.entered.notified() => (),
            r = &mut compaction => panic!("retry skipped mutable receipt: {r:?}"),
        }
        let mut waiting = Box::pin(append("waiting"));
        assert!(
            tokio::time::timeout(Duration::from_millis(40), &mut waiting)
                .await
                .is_err()
        );
        read.release();
        let (ticket, third) = tokio::join!(compaction, waiting);
        let ticket = ticket.unwrap();
        let reopened = f.slots();
        assert_eq!(
            reopened.retirement_ticket(id, &ticket_id).await.unwrap(),
            ticket
        );
        let view = reopened.lifecycle_view(id).await.unwrap();
        assert_eq!(
            (
                view.current.wal_floor,
                view.current.cursor,
                view.pending_tickets.len()
            ),
            (1, 3, 1)
        );
        for (seq, (name, digest, token)) in (1..).zip([first, second, third]) {
            assert_eq!((token.first_sequence, token.last_sequence), (seq, seq));
            assert_eq!(
                reopened.lookup_request(id, &name, &digest).await.unwrap(),
                Some(token)
            );
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn scheduled_retirement_keeps_appended_cut_for_archive_and_retires_next_checkpoint() {
    use s3search::{metadata::PublishManifestRequest, model::JobFailure};
    use std::time::Duration;

    let f = Fixture::new("retirement_archive").await;
    let id = &f.id;
    let m = f.slots();
    m.create_index(id, &schema()).await.unwrap();
    let owner = m.claim_writer(id, "owner").await.unwrap();
    let (seed, seed_digest) = batch(id, "seed", [1., 0.]);
    let first_ack = m
        .commit_slot(id, &owner, &seed, &seed_digest, &[])
        .await
        .unwrap();
    let first = first_manifest(id);
    m.publish_manifest(PublishManifestRequest {
        id,
        writer: &owner,
        expected_generation: 0,
        manifest: &first,
    })
    .await
    .unwrap();
    let retire = || async {
        let revision = m.lifecycle_view(id).await.unwrap().revision;
        s3v_objstore::with_wal_retirement_index(id, true, m.compact_scheduled(id, revision))
            .await
            .unwrap()
            .unwrap()
    };
    assert_eq!(retire().await.wal_floor, 1);
    let (tail, digest) = batch(id, "tail", [0., 1.]);
    let second_ack = m
        .commit_slot(id, &owner, &tail, &digest, &[])
        .await
        .unwrap();
    let appended = m.snapshot(id).await.unwrap().slot_cut.unwrap();
    for name in ["dead_a", "dead_b"] {
        m.enqueue_job(id, name).await.unwrap();
        let claim = m
            .claim_job(id, name, "builder", Duration::from_secs(30))
            .await
            .unwrap();
        m.fail_job(&claim.token, JobFailure::Dependency)
            .await
            .unwrap();
    }
    let ticket = retire().await;
    assert!(ticket.completed && ticket.objects.is_empty());
    let reopened = f.slots();
    let archived = reopened.lifecycle_view(id).await.unwrap();
    assert_eq!(archived.current.slot_cut.as_ref(), Some(&appended));
    assert!(archived.jobs.is_empty());
    for name in ["dead_a", "dead_b"] {
        assert_eq!(
            reopened.job(id, name).await.unwrap().phase,
            s3search::model::JobPhase::Failed
        );
    }
    let mut next = first_manifest(id);
    next.generation = 2;
    next.indexed_through = 2;
    m.publish_manifest(PublishManifestRequest {
        id,
        writer: &owner,
        expected_generation: 1,
        manifest: &next,
    })
    .await
    .unwrap();
    let ticket = retire().await;
    assert_eq!(ticket.wal_floor, 2);
    assert_eq!(ticket.objects.len(), 1);
    let snapshot = reopened.snapshot(id).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_ne!(snapshot.slot_cut.as_ref(), Some(&appended));
    assert_eq!(
        reopened
            .lookup_request(id, "seed", &seed_digest)
            .await
            .unwrap(),
        first_ack
    );
    assert_eq!(
        reopened.lookup_request(id, "tail", &digest).await.unwrap(),
        second_ack
    );
}

#[tokio::test]
async fn compaction_claim_expiring_during_receipt_verification_cannot_select() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::request_coordination_context;
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    let f = Fixture::new("expiry_before_selection").await;
    let id = &f.id;
    let time = Arc::new(ClaimClock(1000.into()));
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_clock(time.clone())
            .with_optimistic_compaction_attempts(1)
    };
    let m = open();
    m.create_index(id, &schema()).await.unwrap();
    let owner = m.claim_writer(id, "owner").await.unwrap();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let ack = m
        .commit_slot(id, &owner, &seed, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    m.publish_manifest(PublishManifestRequest {
        id,
        writer: &owner,
        expected_generation: 0,
        manifest: &first_manifest(id),
    })
    .await
    .unwrap();
    let revision = m.lifecycle_view(id).await.unwrap().revision;
    let key = request_coordination_context(&f.namespace, id, "seed")
        .unwrap()
        .object_key;
    let hold = f.store.hold_get_at(key.into(), 0);
    let mut compacting = Box::pin(m.compact_scheduled(id, revision));
    let race = async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            result = &mut compacting => panic!("expected held receipt verification: {result:?}"),
        }
        time.0.store(61_000, Ordering::SeqCst);
        hold.release();
        assert!(matches!(
            compacting.await,
            Err(s3search::Error::LeaseExpired)
        ));
        let recovered = open();
        let view = recovered.lifecycle_view(id).await.unwrap();
        assert!(view.pending_tickets.is_empty());
        assert_eq!((view.current.wal_floor, view.current.cursor), (0, 1));
        let ticket = recovered
            .compact_scheduled(id, view.revision)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ticket.wal_floor, 1);
        assert_eq!(
            recovered.lookup_request(id, "seed", &digest).await.unwrap(),
            Some(ack)
        );
    };
    tokio::time::timeout(Duration::from_secs(5), race)
        .await
        .unwrap();
}

#[tokio::test]
async fn full_cut_refuses_fresh_writes_before_storage_and_preserves_retry_order() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::{
        control,
        layout::{SlotArchiveKind, slot_archive_path},
    };
    use std::time::Duration;
    let fixture = Fixture::new("full_cut_during_compaction").await;
    let id = &fixture.id;
    let metadata = ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
        .unwrap()
        .with_optimistic_compaction_attempts(1);
    metadata.create_index(id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(id, "owner").await.unwrap();
    // The first data publication removes the initializer's superseded fence.
    let (seed, seed_digest) = batch(id, "fill-0", [1., 0.]);
    metadata
        .commit_slot(id, &writer, &seed, &seed_digest, &[])
        .await
        .unwrap()
        .unwrap();
    let identity = metadata.snapshot(id).await.unwrap().slot_cut.unwrap();
    let bytes = ObjectStoreBlob::new(fixture.store.clone())
        .get(&identity.object)
        .await
        .unwrap();
    let cut = control::decode_cut(&bytes, id, &schema(), &identity.object.key).unwrap();
    let capacity = 1 + s3v_proto::MAX_CUT_MEMBERS - control::cut_members(&cut).len();
    for i in 1..capacity {
        let (row, digest) = batch(id, &format!("fill-{i}"), [1., 0.]);
        let ack = metadata
            .commit_slot(id, &writer, &row, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ack.last_sequence, (i + 1) as u64);
    }
    let mut manifest = first_manifest(id);
    manifest.indexed_through = capacity as u64;
    metadata
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &manifest,
        })
        .await
        .unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    let key = slot_archive_path(id, SlotArchiveKind::Ticket, &ticket)
        .unwrap()
        .object_key;
    let hold = fixture.store.hold_get_at(key.into(), 0);
    let mut compaction = Box::pin(metadata.compact_current(id, &ticket));
    let race = async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            result = &mut compaction => panic!("compaction ended before ticket read: {result:?}"),
        }
        let (first, digest) = batch(id, "at-limit", [0., 1.]);
        let (second, second_digest) = batch(id, "following", [0., 1.]);
        fixture.store.reset_stats();
        for (row, hash) in [(&first, &digest), (&second, &second_digest)] {
            let result = metadata.commit_slot(id, &writer, row, hash, &[]).await;
            assert!(
                matches!(result, Err(s3search::Error::Capacity(ref reason)) if reason.contains("sealed cut membership limit")),
                "{result:?}"
            );
            assert!(
                metadata
                    .lookup_request(id, &row.request_id, hash)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(fixture.store.stats().put_calls, 0);
        hold.release();
        assert_eq!(compaction.await.unwrap().wal_floor, capacity as u64);
        let next = metadata
            .commit_slot(id, &writer, &second, &second_digest, &[])
            .await
            .unwrap()
            .unwrap();
        let recovered = fixture.slots();
        assert_eq!(next.first_sequence, capacity as u64 + 1);
        assert!(
            recovered
                .lookup_request(id, "at-limit", &digest)
                .await
                .unwrap()
                .is_none()
        );
        let first_ack = metadata
            .commit_slot(id, &writer, &first, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first_ack.first_sequence, next.last_sequence + 1);
        assert_eq!(
            recovered
                .lookup_request(id, "at-limit", &digest)
                .await
                .unwrap(),
            Some(first_ack.clone())
        );
        assert_eq!(
            recovered
                .lookup_request(id, "following", &second_digest)
                .await
                .unwrap(),
            Some(next)
        );
        assert_eq!(
            metadata
                .commit_slot(id, &writer, &first, &digest, &[])
                .await
                .unwrap(),
            Some(first_ack)
        );
        assert_eq!(
            recovered.snapshot(id).await.unwrap().cursor,
            capacity as u64 + 2
        );
    };
    tokio::time::timeout(Duration::from_secs(30), race)
        .await
        .unwrap();
}

#[tokio::test]
async fn compaction_checks_eight_receipts_before_advancing_the_floor() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use std::{num::NonZeroUsize, time::Duration};

    let f = Fixture::new("wide_receipt_verification").await;
    let id = &f.id;
    let metadata = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_compaction_receipt_reads(NonZeroUsize::new(8).unwrap());
    metadata.create_index(id, &schema()).await.unwrap();
    let owner = metadata.claim_writer(id, "writer").await.unwrap();
    let mut receipts = Vec::new();
    for i in 0..8 {
        let request = format!("receipt-{i}");
        let (row, digest) = batch(id, &request, [0., 1.]);
        let ack = metadata
            .commit_slot(id, &owner, &row, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        receipts.push((request, digest, ack));
    }
    let mut manifest = first_manifest(id);
    manifest.indexed_through = 8;
    metadata
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &owner,
            expected_generation: 0,
            manifest: &manifest,
        })
        .await
        .unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    let last_key =
        s3v_format::layout::request_coordination_context(&f.namespace, id, &receipts[7].0)
            .unwrap()
            .object_key;
    f.store.fail_next_get_at(&last_key);
    assert!(metadata.compact_current(id, &ticket).await.is_err());
    let reopened = f.slots();
    let view = reopened.lifecycle_view(id).await.unwrap();
    assert!(view.pending_tickets.is_empty());
    assert_eq!((view.current.wal_floor, view.current.cursor), (0, 8));

    f.store.synchronize_reads_containing("/requests/", 8);
    let retired = tokio::time::timeout(
        Duration::from_secs(5),
        metadata.compact_current(id, &ticket),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(f.store.synchronized_reads_completed());
    let view = reopened.lifecycle_view(id).await.unwrap();
    assert_eq!(view.pending_tickets.len(), 1);
    assert_eq!(
        (
            retired.wal_floor,
            view.current.wal_floor,
            view.current.cursor
        ),
        (8, 8, 8)
    );
    for (request, digest, ack) in receipts {
        assert_eq!(
            reopened
                .lookup_request(id, &request, &digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

#[tokio::test]
async fn full_cut_historical_read_limit_advances_floor_with_mixed_readers() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_objstore::ImmutableIoBudget;
    use std::{num::NonZeroUsize, time::Duration};

    let f = Fixture::new("full_cut_history").await;
    let id = &f.id;
    let quiet = IndexId {
        tenant: "quiet".into(),
        index: "other".into(),
    };
    let io = ImmutableIoBudget::default().with_admission_trace();
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_shared_immutable_io_budget(&io)
            .with_compaction_receipt_reads(NonZeroUsize::new(8).unwrap())
    };
    let writer = open();
    writer.create_index(id, &schema()).await.unwrap();
    writer.create_index(&quiet, &schema()).await.unwrap();
    let owner = writer.claim_writer(id, "owner").await.unwrap();
    let mut historical_keys = Vec::new();
    let mut receipts = Vec::new();
    for ordinal in 0..s3v_proto::MAX_CUT_MEMBERS {
        let request = format!("row-{ordinal}");
        let (row, digest) = batch(id, &request, [1., 0.]);
        match writer.commit_slot(id, &owner, &row, &digest, &[]).await {
            Ok(Some(ack)) => receipts.push((request, digest, ack)),
            Err(s3search::Error::Capacity(reason))
                if reason.contains("sealed cut membership limit") =>
            {
                break;
            }
            other => panic!("unexpected setup put {other:?}"),
        }
        if ordinal < 8 {
            historical_keys.push(
                writer
                    .snapshot(id)
                    .await
                    .unwrap()
                    .slot_cut
                    .unwrap()
                    .object
                    .key,
            );
        }
    }
    let snapshot = writer.snapshot(id).await.unwrap();
    let cut_ref = snapshot.slot_cut.unwrap().object;
    let body = ObjectStoreBlob::new(f.store.clone())
        .get(&cut_ref)
        .await
        .unwrap();
    let cut = s3v_format::control::decode_cut(&body, id, &schema(), &cut_ref.key).unwrap();
    assert_eq!(
        s3v_format::control::cut_members(&cut).len(),
        s3v_proto::MAX_CUT_MEMBERS
    );
    let mut manifest = first_manifest(id);
    manifest.indexed_through = snapshot.cursor;
    writer
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &owner,
            expected_generation: 0,
            manifest: &manifest,
        })
        .await
        .unwrap();

    // Hold twelve of the real sixteen pending permits throughout both attempts.
    // Eight mutable receipt GETs must overlap before any can complete.
    let _busy = io.pending_owner().acquire_many_owned(12).await.unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    let historical_gate = || {
        f.store
            .hold_reads_at(historical_keys.iter().cloned().map(Into::into))
    };
    let gate = historical_gate();
    let mut control = Box::pin(writer.compact_current(id, &ticket));
    tokio::time::timeout(Duration::from_secs(30), async {
        // Leave actual provider GETs blocked until a further proof is refused by
        // the shared budget. An early ordered error may cancel the blocked GETs.
        let result = tokio::select! {
            result = &mut control => Some(result),
            () = async {
                while io.admission_refusals().unwrap().0.is_empty() {
                    tokio::task::yield_now().await;
                }
            } => None,
        };
        assert!(!io.admission_refusals().unwrap().0.is_empty());
        gate.release();
        let result = match result { Some(result) => result, None => control.await };
        assert!(matches!(result, Err(s3search::Error::Capacity(ref reason)) if reason == "storage pending operation limit"), "{result:?}");
        let before = writer.lifecycle_view(id).await.unwrap();
        assert_eq!(before.current.wal_floor, 0);
        assert!(before.pending_tickets.is_empty());

        let bounded = open().with_historical_membership_reads(NonZeroUsize::new(2).unwrap());
        let refusal_count = io.admission_refusals().unwrap().0.len();
        for cancel in [true, false] {
            let gate = historical_gate();
            f.store.synchronize_reads_containing("/requests/", 8);
            let mut compact = Box::pin(bounded.compact_current(id, &ticket));
            tokio::select! {
                () = gate.wait_for(2) => (),
                result = &mut compact => panic!("historical reads did not overlap: {result:?}"),
            }
            assert!(f.store.synchronized_reads_completed());
            assert_eq!(io.available_pending(), 2);
            // The two remaining permits serve a different tenant and a hot post-ACK lookup.
            let (request, digest, ack) = receipts.last().unwrap();
            let (cold, direct) = tokio::join!(writer.snapshot(&quiet), writer.lookup_request(id, request, digest));
            assert_eq!(cold.unwrap().cursor, 0);
            assert_eq!(direct.unwrap().as_ref(), Some(ack));
            if cancel {
                drop(compact);
                assert_eq!(io.available_pending(), 4);
                assert_eq!(writer.lifecycle_view(id).await.unwrap().current.wal_floor, 0);
                gate.release();
            } else {
                gate.release();
                assert_eq!(compact.await.unwrap().wal_floor, snapshot.cursor);
            }
        }
        assert_eq!(io.admission_refusals().unwrap().0.len(), refusal_count);
    }).await.unwrap();

    let restored = open();
    let after = restored.lifecycle_view(id).await.unwrap();
    assert_eq!(after.current.wal_floor, snapshot.cursor);
    assert_eq!(after.pending_tickets.len(), 1);
    for (request, digest, ack) in receipts {
        assert_eq!(
            restored
                .lookup_request(id, &request, &digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

#[tokio::test]
async fn overlapping_receipt_precheck_respects_replay_and_shared_capacity() {
    use s3search::metadata::object::ObjectMetadata;
    use s3v_format::layout::{request_coordination_context, request_member_context};
    use s3v_objstore::ConditionalOperationBudget;
    use std::{sync::Arc, time::Duration};

    let f = Fixture::new("parallel_precheck").await;
    let id = &f.id;
    let budget = ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(2),
    ));
    let m = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_shared_conditional_budget(&budget)
        .with_overlapping_receipt_precheck(true);
    m.create_index(id, &schema()).await.unwrap();
    let writer = m.claim_writer(id, "owner").await.unwrap();
    let request = uuid::Uuid::new_v4().to_string();
    let (row, digest) = batch(id, &request, [1., 0.]);
    let key = request_coordination_context(&f.namespace, id, &request)
        .unwrap()
        .object_key;
    let member = request_member_context(&f.namespace, id, &request)
        .unwrap()
        .object_key;
    let lookup = || m.lookup_before_append(id, &request, &digest);
    for reserved in [0, 1] {
        let _reserved = budget
            .operations()
            .clone()
            .acquire_many_owned(reserved)
            .await
            .unwrap();
        let hold = f.store.hold_get_at(key.clone().into(), 0);
        f.store.reset_stats();
        let mut check = Box::pin(lookup());
        let run = async {
            tokio::select! {
                _ = hold.entered.notified() => (),
                r = &mut check => panic!("standalone probe escaped hold: {r:?}"),
            }
            if reserved == 0 {
                while f.store.stats().get_calls < 2 {
                    tokio::select! {
                        _ = tokio::task::yield_now() => (),
                        r = &mut check => panic!("miss before both probes: {r:?}"),
                    }
                }
            } else {
                assert_eq!(f.store.stats().get_calls, 1);
            }
            hold.release();
            assert_eq!(check.await.unwrap(), None);
        };
        tokio::time::timeout(Duration::from_secs(5), run)
            .await
            .unwrap();
        assert_eq!(f.store.stats().get_calls, 2);
        assert_eq!(f.store.stats().put_calls, 0);
    }
    f.store.fail_next_get_at(&member);
    assert!(lookup().await.is_err());
    let ack = m
        .commit_slot(id, &writer, &row, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    let hold = f.store.hold_get_at(key.clone().into(), 0);
    f.store.fail_next_get_at(&member);
    f.store.reset_stats();
    let mut check = Box::pin(lookup());
    let run = async {
        tokio::select! {
            _ = hold.entered.notified() => (),
            r = &mut check => panic!("receipt read escaped hold: {r:?}"),
        }
        while f.store.stats().get_calls < 2 {
            tokio::select! {
                _ = tokio::task::yield_now() => (),
                r = &mut check => panic!("speculative error escaped before receipt: {r:?}"),
            }
        }
        hold.release();
        assert_eq!(check.await.unwrap(), Some(ack.clone()));
    };
    tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .unwrap();
    // A known standalone receipt can finish while the speculative member read
    // is blocked. Another reader releases the standalone response barrier.
    use object_store::ObjectStoreExt;
    let path = object_store::path::Path::from(key);
    f.store.synchronize_control_reads(path.clone());
    let slow_member = f.store.hold_get_at(member.into(), 0);
    let mut replay = Box::pin(lookup());
    let run = async {
        tokio::select! {
            _ = slow_member.entered.notified() => (),
            r = &mut replay => panic!("member read did not overlap the standalone read: {r:?}"),
        }
        let (_, result) = tokio::join!(f.store.get(&path), &mut replay);
        assert_eq!(result.unwrap(), Some(ack));
    };
    tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .unwrap();
    slow_member.release();
    assert_eq!(budget.operations().available_permits(), 2);
}

#[tokio::test]
async fn group_committing_record_conflict_reconciles_original_members() {
    use s3v_commit::{CommitError, ObjectMetadata};
    for (use_version, lasting) in [(false, false), (true, false), (false, true), (true, true)] {
        let f = Fixture::new("group_record_conflict").await;
        let open = || {
            ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                .unwrap()
                .with_planned_request_version(true)
                .with_committing_request_version(use_version)
        };
        let metadata = open();
        let id = &f.id;
        metadata.create_index(id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(id, "owner").await.unwrap();
        let members = [
            uuid::Uuid::new_v4().to_string(),
            uuid::Uuid::new_v4().to_string(),
        ];
        let group =
            s3v_commit::encode_queued_group_id(members.iter().map(|m| (m.as_str(), 1))).unwrap();
        let (first, first_digest) = batch(id, &members[0], [1., 0.]);
        let (second, second_digest) = batch(id, &members[1], [0., 1.]);
        let mutations = [first.mutations.clone(), second.mutations.clone()].concat();
        let (both, _, digest) = s3v_ingest::prepare_batch(id, &schema(), &group, mutations)
            .unwrap()
            .into_parts();
        let key = s3v_format::layout::request_coordination_context(&f.namespace, id, &group)
            .unwrap()
            .object_key;
        // Only updates match. The initial Planned create and both original-member
        // locators are durable before the first Committing conditional update.
        let rejects = if lasting { 8 } else { 1 };
        f.store.reject_conditional_puts_at(&key, rejects);
        let result = metadata.commit_slot(id, &writer, &both, &digest).await;
        if lasting {
            assert!(
                matches!(result, Err(CommitError::UnknownOutcome)),
                "{result:?}"
            );
            assert_eq!(open().snapshot(id).await.unwrap().cursor, 0);
        } else {
            assert_eq!(result.unwrap().last_sequence, 2);
        }
        assert!(f.store.all_counted_rejections_consumed());
        let (follower, digest) = batch(id, "following", [1., 1.]);
        assert_eq!(
            metadata
                .commit_slot(id, &writer, &follower, &digest)
                .await
                .unwrap()
                .first_sequence,
            3
        );
        let reopened = open();
        for (i, (member, digest)) in members
            .iter()
            .zip([first_digest, second_digest])
            .enumerate()
        {
            let token = reopened
                .lookup_request(id, member, &digest)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                (token.first_sequence, token.last_sequence),
                (1 + i as u64, 1 + i as u64)
            );
        }
        let snapshot = reopened.snapshot(id).await.unwrap();
        assert_eq!(snapshot.cursor, 3);
        let wal = snapshot.wal.iter().find(|w| w.request_id == group).unwrap();
        let payload = ObjectStoreBlob::new(f.store.clone())
            .get(&wal.object)
            .await
            .unwrap();
        assert_eq!(
            s3v_query::decode_wal_payload(id, &schema(), wal, &payload).unwrap(),
            both
        );
    }
}

#[tokio::test]
async fn grouped_append_recovers_pre_cas_refresh_refusal() {
    use s3v_commit::{CommitError, ObjectMetadata};
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    use s3v_objstore::ImmutableIoBudget;

    for release_on_next_read in [true, false] {
        let f = Fixture::new("group_refresh_pressure").await;
        let id = &f.id;
        let io = ImmutableIoBudget::default().with_admission_trace();
        let open = || {
            ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                .unwrap()
                .with_planned_request_version(true)
                .with_committing_request_version(true)
        };
        let metadata = open().with_shared_immutable_io_budget(&io);
        metadata.create_index(id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(id, "owner").await.unwrap();
        let members = [
            uuid::Uuid::new_v4().to_string(),
            uuid::Uuid::new_v4().to_string(),
        ];
        let group =
            s3v_commit::encode_queued_group_id(members.iter().map(|m| (m.as_str(), 1))).unwrap();
        let (first, d1) = named_batch(id, &members[0], "a", [1., 0.]);
        let (second, d2) = named_batch(id, &members[1], "b", [0., 1.]);
        let (both, _, digest) = s3v_ingest::prepare_batch(
            id,
            &schema(),
            &group,
            [first.mutations.clone(), second.mutations.clone()].concat(),
        )
        .unwrap()
        .into_parts();
        let key = request_coordination_context(&f.namespace, id, &group)
            .unwrap()
            .object_key;
        let committing = f.store.hold_applied_update_response(key.into());
        let mut writing = Box::pin(metadata.commit_slot(id, &writer, &both, &digest));
        let next = open();
        let race = async {
            tokio::select! {
                _ = committing.entered.notified() => (),
                result = &mut writing => panic!("missing committing update: {result:?}"),
            }
            // Change the lifecycle Root without selecting the group's immutable slot.
            next.enqueue_job(id, "concurrent-job").await.unwrap();
            assert_eq!(next.snapshot(id).await.unwrap().cursor, 0);
            let held = io
                .pending_owner()
                .acquire_many_owned(io.capacity().1 as u32)
                .await
                .unwrap();
            let control =
                coordination_context(&f.namespace, id, CoordinationKind::SlotControl).unwrap();
            let retry = f.store.hold_get_at(control.object_key.into(), 1);
            committing.release();
            tokio::select! {
                _ = retry.entered.notified() => (),
                result = &mut writing => panic!("missing second control read: {result:?}"),
            }
            let (refusals, dropped) = io.admission_refusals().unwrap();
            assert_eq!((refusals.len(), dropped), (1, 0));
            assert_eq!(refusals[0].pending_used, io.capacity().1);
            assert_eq!(next.snapshot(id).await.unwrap().cursor, 0);
            retry.release();
            let result = if release_on_next_read {
                drop(held);
                writing.await
            } else {
                let result = writing.await;
                drop(held);
                result
            };
            let token = if release_on_next_read {
                result.expect("the original submission should ACK when admission returns")
            } else {
                assert!(
                    matches!(result, Err(CommitError::UnknownOutcome)),
                    "{result:?}"
                );
                assert_eq!(next.snapshot(id).await.unwrap().cursor, 0);
                let successor = next.claim_writer(id, "successor").await.unwrap();
                next.commit_slot(id, &successor, &both, &digest)
                    .await
                    .unwrap()
            };
            assert_eq!((token.first_sequence, token.last_sequence), (1, 2));
            let reader = s3search::engine::Engine::new(
                f.slots(),
                std::sync::Arc::new(s3search::storage::ObjectStoreBlob::new(f.store.clone())),
            );
            let principal = s3search::engine::Principal::local(id.tenant.clone()).unwrap();
            let observed = reader.read(&principal, id).await.unwrap();
            assert_eq!(observed.cursor, 2);
            assert_eq!(observed.records["a"].document.vector, [1., 0.]);
            assert_eq!(observed.records["b"].document.vector, [0., 1.]);
            let fresh = open();
            for (i, (member, digest)) in members.iter().zip([d1, d2]).enumerate() {
                let receipt = fresh
                    .lookup_request(id, member, &digest)
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    (receipt.first_sequence, receipt.last_sequence),
                    (1 + i as u64, 1 + i as u64)
                );
            }
            let snapshot = fresh.snapshot(id).await.unwrap();
            assert_eq!(snapshot.cursor, 2);
            assert_eq!(snapshot.wal.len(), 1);
            let wal = &snapshot.wal[0];
            let bytes = ObjectStoreBlob::new(f.store.clone())
                .get(&wal.object)
                .await
                .unwrap();
            assert_eq!(
                s3v_query::decode_wal_payload(id, &schema(), wal, &bytes).unwrap(),
                both
            );
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), race)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn sealed_cut_refusal_after_durable_slot_reconciles_exact_write() {
    use s3v_commit::{CommitError, ObjectMetadata};
    use s3v_format::layout::{CoordinationKind, coordination_context, slot_key};
    use s3v_objstore::ImmutableIoBudget;

    for transient in [true, false] {
        let f = Fixture::new("sealed_cut_pressure").await;
        let id = &f.id;
        let io = ImmutableIoBudget::default().with_admission_trace();
        let open = || ObjectMetadata::new(f.store.clone(), &f.namespace, None).unwrap();
        let metadata = open().with_shared_immutable_io_budget(&io);
        metadata.create_index(id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(id, "owner").await.unwrap();
        let terminal = metadata
            .snapshot(id)
            .await
            .unwrap()
            .slot_cut
            .unwrap()
            .terminal_slot;
        let following = f
            .store
            .hold_get_at(slot_key(id, terminal + 1).unwrap().into(), 2);
        let (row, digest) = batch(id, "sealed-cut-pressure", [1., 0.]);
        let mut writing = Box::pin(metadata.commit_slot(id, &writer, &row, &digest));
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                _ = following.entered.notified() => (),
                result = &mut writing => panic!("missing following-slot discovery: {result:?}"),
            }
            let fresh = open();
            assert_eq!(fresh.snapshot(id).await.unwrap().cursor, 0);
            // Reserve all permits as soon as the in-flight discovery GET exits.
            let mut reserve = Box::pin(
                io.pending_owner()
                    .acquire_many_owned(io.capacity().1 as u32),
            );
            assert!(futures::poll!(&mut reserve).is_pending());
            let control =
                coordination_context(&f.namespace, id, CoordinationKind::SlotControl).unwrap();
            let reload = f.store.hold_get_at(control.object_key.into(), 0);
            following.release();
            tokio::select! {
                _ = reload.entered.notified() => (),
                result = &mut writing => panic!("missing post-refusal reload: {result:?}"),
            }
            let held = reserve.await.unwrap();
            let (samples, dropped) = io.admission_refusals().unwrap();
            assert_eq!((samples.len(), dropped), (1, 0));
            assert_eq!(samples[0].pending_used, io.capacity().1);
            reload.release();
            let token = if transient {
                drop(held);
                writing
                    .await
                    .expect("original submission should finish once admission returns")
            } else {
                let result = writing.await;
                assert!(
                    matches!(result, Err(CommitError::UnknownOutcome)),
                    "{result:?}"
                );
                drop(held);
                assert_eq!(fresh.snapshot(id).await.unwrap().cursor, 0);
                let replacement = fresh.claim_writer(id, "successor").await.unwrap();
                fresh
                    .commit_slot(id, &replacement, &row, &digest)
                    .await
                    .unwrap()
            };
            assert_eq!((token.first_sequence, token.last_sequence), (1, 1));
            let reopened = open();
            assert_eq!(
                reopened
                    .lookup_request(id, &row.request_id, &digest)
                    .await
                    .unwrap(),
                Some(token)
            );
            let view = reopened.snapshot(id).await.unwrap();
            assert_eq!((view.cursor, view.wal.len()), (1, 1));
            let wal = &view.wal[0];
            let body = ObjectStoreBlob::new(f.store.clone())
                .get(&wal.object)
                .await
                .unwrap();
            assert_eq!(
                s3v_query::decode_wal_payload(id, &schema(), wal, &body).unwrap(),
                row
            );
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn compaction_preload_rechecks_generation_and_mutable_receipts() {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::request_coordination_context;
    use s3v_objstore::ConditionalState;
    use std::{sync::Arc, time::Duration};
    for (change_generation, fail_receipt) in [(false, false), (false, true), (true, false)] {
        let f = Fixture::new("preload_compaction").await;
        let id = &f.id;
        let m = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_optimistic_compaction_attempts(0)
            .with_compaction_preload(true);
        m.create_index(id, &schema()).await.unwrap();
        let writer = m.claim_writer(id, "owner").await.unwrap();
        let append = |name| {
            let (row, digest) = batch(id, name, [1., 0.]);
            let (m, writer) = (&m, &writer);
            async move {
                let ack = m
                    .commit_slot(id, writer, &row, &digest, &[])
                    .await
                    .unwrap()
                    .unwrap();
                (row.request_id, digest, ack)
            }
        };
        let mut receipts = vec![append("seed").await];
        m.publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
        let state = ConditionalState::new(
            f.store.clone(),
            &f.namespace,
            None::<Arc<s3search::crypto::EnvelopeCodec>>,
        )
        .unwrap();
        let raw = state.read(id, "slot-control").await.unwrap().unwrap();
        let control: s3v_proto::SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
        let root = control.root.unwrap().object;
        let hold = f.store.hold_get_at(root.key.clone().into(), 0);
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let mut work = Box::pin(m.compact_current(id, &ticket_id));
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                _ = hold.entered.notified() => (),
                r = &mut work => panic!("missing preloaded Root GET: {r:?}"),
            }
            if change_generation {
                // This same-runtime write must finish while the preloaded Root GET is suspended.
                receipts.push(append("next").await);
                let mut next = first_manifest(id);
                next.generation = 2;
                next.indexed_through = 2;
                m.publish_manifest(PublishManifestRequest {
                    id,
                    writer: &writer,
                    expected_generation: 1,
                    manifest: &next,
                })
                .await
                .unwrap();
                receipts.push(append("tail").await);
            } else if fail_receipt {
                let key = request_coordination_context(&f.namespace, id, "seed")
                    .unwrap()
                    .object_key;
                f.store.fail_next_get_at(&key);
            } else {
                // A matching revision reuses the authenticated Root exactly once.
                f.store.fail_next_get_at(&root.key);
            }
            hold.release();
            let result = work.await;
            let reopened = f.slots();
            if fail_receipt {
                result.unwrap_err();
                let view = reopened.lifecycle_view(id).await.unwrap();
                assert_eq!((view.current.wal_floor, view.current.cursor), (0, 1));
                assert!(view.pending_tickets.is_empty());
            } else {
                let ticket = result.unwrap();
                if !change_generation {
                    assert!(
                        ObjectStoreBlob::new(f.store.clone())
                            .get(&root)
                            .await
                            .is_err()
                    );
                }
                assert_eq!(
                    reopened.retirement_ticket(id, &ticket_id).await.unwrap(),
                    ticket
                );
                let view = reopened.lifecycle_view(id).await.unwrap();
                let floor = if change_generation { 2 } else { 1 };
                assert_eq!(ticket.wal_floor, floor);
                assert_eq!(
                    (view.current.wal_floor, view.current.cursor),
                    (floor, receipts.len() as u64)
                );
                assert_eq!(view.pending_tickets.len(), 1);
                if change_generation {
                    assert_eq!(view.current.wal.len(), 1);
                    assert_eq!(view.current.wal[0].request_id, "tail");
                }
            }
            for (request_id, digest, ack) in receipts {
                assert_eq!(
                    reopened
                        .lookup_request(id, &request_id, &digest)
                        .await
                        .unwrap(),
                    Some(ack)
                );
            }
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn exhausted_compaction_selection_allows_immediate_takeover_after_concurrent_append() {
    compaction_selection_with_concurrent_append(SelectionFault::EightConflicts).await;
}

#[tokio::test]
async fn uncertain_compaction_selection_preserves_the_published_ticket_and_concurrent_append() {
    compaction_selection_with_concurrent_append(SelectionFault::LostResponse).await;
}

#[tokio::test]
async fn conflicting_claim_release_falls_back_to_original_expiry() {
    compaction_selection_with_concurrent_append(SelectionFault::ConflictOnRelease).await;
}

#[tokio::test]
async fn stale_compaction_release_cannot_expire_a_successors_claim() {
    compaction_selection_with_concurrent_append(SelectionFault::SuccessorDuringRelease).await;
}

#[tokio::test]
async fn historical_membership_admission_refusal_recovers_with_original_ticket_and_receipts() {
    for persistent in [false, true] {
        compaction_selection_with_concurrent_append(SelectionFault::MembershipRefusal {
            persistent,
        })
        .await;
    }
}

#[tokio::test]
async fn fenced_release_retries_lost_cas_preserving_ticket_successor_and_acks() {
    for fault in [
        SelectionFault::ConflictOnRelease,
        SelectionFault::SuccessorDuringRelease,
        SelectionFault::LostResponse,
    ] {
        s3v_objstore::with_fenced_retirement_release(compaction_selection_with_concurrent_append(
            fault,
        ))
        .await;
    }
}

#[tokio::test]
async fn fenced_release_recovers_first_metadata_read_refusal_before_expiry() {
    s3v_objstore::with_fenced_retirement_release(compaction_selection_with_concurrent_append(
        SelectionFault::InitialMetadataRefusal,
    ))
    .await;
}

enum SelectionFault {
    InitialMetadataRefusal,
    MembershipRefusal { persistent: bool },
    SuccessorDuringRelease,
    EightConflicts,
    ConflictOnRelease,
    LostResponse,
}

async fn compaction_selection_with_concurrent_append(fault: SelectionFault) {
    use s3search::metadata::{PublishManifestRequest, object::ObjectMetadata};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    let f = Fixture::new("claim_after_conflicts").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(1000.into()));
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_optimistic_compaction_attempts(1)
    };
    let publisher = open();
    publisher.create_index(id, &schema()).await.unwrap();
    let writer = publisher.claim_writer(id, "owner").await.unwrap();
    let (row, digest) = batch(id, "seed", [1., 0.]);
    let ack = publisher
        .commit_slot(id, &writer, &row, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    publisher
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
    let revision = publisher.lifecycle_view(id).await.unwrap().revision;
    let control = coordination_context(&f.namespace, id, CoordinationKind::SlotControl).unwrap();
    let held = f
        .store
        .hold_applied_update_response(control.object_key.clone().into());
    let io = s3v_objstore::ImmutableIoBudget::default().with_admission_trace();
    let worker = open().with_shared_immutable_io_budget(&io);
    let mut work = Box::pin(worker.compact_scheduled(id, revision));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            _ = held.entered.notified() => (),
            r = &mut work => panic!("expected published claim: {r:?}"),
        }
        let root = publisher.slot_closure(id).await.unwrap().control.root.unwrap().object;
        let body = ObjectStoreBlob::new(f.store.clone()).get(&root).await.unwrap();
        let projection: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let claim = &projection["core"]["compaction_claim"];
        let original_ticket = claim["ticket_id"].as_str().unwrap();
        assert!(claim["expires_at_ms"].as_u64().unwrap() > clock.0.load(Ordering::SeqCst));
        let (later, later_digest) = batch(id, "concurrent", [0., 1.]);
        let later_ack = publisher.commit_slot(id, &writer, &later, &later_digest, &[]).await.unwrap().unwrap();
        let ticket = if matches!(fault, SelectionFault::InitialMetadataRefusal) {
            let permits = io.pending_owner().acquire_many_owned(io.capacity().1 as u32).await.unwrap();
            // The selection reads control once, then refuses its first immutable GET.
            // Pause the release's fresh control read before returning capacity.
            let release = f.store.hold_get_at(control.object_key.clone().into(), 1);
            held.release();
            tokio::select! {
                _ = release.entered.notified() => (),
                result = &mut work => panic!("expected release after failed first immutable read: {result:?}"),
            }
            let (refusals, dropped) = io.admission_refusals().unwrap();
            assert_eq!((refusals.len(), dropped), (1, 0));
            drop(permits);
            release.release();
            assert!(matches!(work.await, Err(s3search::Error::Capacity(reason)) if reason == "storage pending operation limit"));
            let replacement = open();
            let view = replacement.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (0, 2));
            assert!(view.pending_tickets.is_empty());
            assert_eq!(clock.0.load(Ordering::SeqCst), 1000);
            replacement.compact_scheduled(id, view.revision).await.unwrap().unwrap()
        } else if let SelectionFault::MembershipRefusal { persistent } = fault {
            let receipt = s3v_format::layout::request_coordination_context(&f.namespace, id, "seed").unwrap();
            let checking = f.store.hold_get_at(receipt.object_key.into(), 0);
            held.release();
            tokio::select! {
                _ = checking.entered.notified() => (),
                result = &mut work => panic!("expected seed receipt verification: {result:?}"),
            }
            let permits = io.pending_owner().acquire_many_owned(io.capacity().1 as u32).await.unwrap();
            let releasing = f.store.hold_get_at(control.object_key.clone().into(), 0);
            checking.release();
            tokio::select! {
                _ = releasing.entered.notified() => (),
                result = &mut work => panic!("expected fenced claim recovery: {result:?}"),
            }
            let (refusals, dropped) = io.admission_refusals().unwrap();
            assert_eq!((refusals.len(), dropped), (1, 0));
            assert_eq!(refusals[0].pending_used, io.capacity().1);
            let replacement = open();
            let view = replacement.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (0, 2));
            assert!(view.pending_tickets.is_empty());
            releasing.release();
            let result = if persistent {
                let result = work.await;
                drop(permits);
                assert!(replacement.compact_scheduled(id, view.revision).await.unwrap().is_none());
                clock.0.store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
                result
            } else {
                drop(permits);
                work.await
            };
            assert!(matches!(result, Err(s3search::Error::Capacity(reason)) if reason == "storage pending operation limit"));
            replacement.compact_scheduled(id, view.revision).await.unwrap().unwrap()
        } else if matches!(fault, SelectionFault::LostResponse) {
            f.store.lose_path_put_response_with_read_outage(&control.object_key, 0, 2);
            held.release();
            assert!(matches!(work.await, Err(s3search::Error::UnknownOutcome)));
            f.store.clear_read_faults();
            let view = open().lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (1, 2));
            assert_eq!(view.pending_tickets.len(), 1);
            view.pending_tickets.into_iter().next().unwrap()
        } else if matches!(fault, SelectionFault::SuccessorDuringRelease) {
            f.store.reject_conditional_puts_at(&control.object_key, 8);
            let releasing = f.store.hold_update_after(control.object_key.clone().into(), 8);
            held.release();
            tokio::select! {
                _ = releasing.entered.notified() => (),
                result = &mut work => panic!("expected pending claim release: {result:?}"),
            }
            assert!(f.store.all_counted_rejections_consumed());
            clock.0.store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
            let successor = open();
            let revision = successor.lifecycle_view(id).await.unwrap().revision;
            let acquiring = f.store.hold_applied_update_response(control.object_key.clone().into());
            let mut job = Box::pin(successor.compact_scheduled(id, revision));
            tokio::select! {
                _ = acquiring.entered.notified() => (),
                result = &mut job => panic!("expected selected successor: {result:?}"),
            }
            releasing.release();
            assert!(matches!(work.await, Err(s3search::Error::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION));
            let observer = open();
            let view = observer.lifecycle_view(id).await.unwrap();
            assert!(observer.compact_scheduled(id, view.revision).await.unwrap().is_none());
            acquiring.release();
            job.await.unwrap().unwrap()
        } else {
            let release_conflicts = matches!(fault, SelectionFault::ConflictOnRelease);
            f.store.reject_conditional_puts_at(&control.object_key, if release_conflicts { 9 } else { 8 });
            held.release();
            assert!(matches!(work.await, Err(s3search::Error::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION));
            assert!(f.store.all_counted_rejections_consumed());
            let replacement = open();
            let view = replacement.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (0, 2));
            assert!(view.pending_tickets.is_empty());
            assert_eq!(clock.0.load(Ordering::SeqCst), 1000);
            if release_conflicts && !s3v_objstore::fenced_retirement_release() {
                assert!(replacement.compact_scheduled(id, view.revision).await.unwrap().is_none());
                clock.0.store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
            }
            replacement.compact_scheduled(id, view.revision).await.unwrap().unwrap()
        };
        assert_eq!(ticket.ticket_id, original_ticket);
        assert_eq!(ticket.wal_floor, 1);
        let fresh = open();
        assert_eq!(fresh.lifecycle_view(id).await.unwrap().pending_tickets.len(), 1);
        assert_eq!(fresh.lookup_request(id, "concurrent", &later_digest).await.unwrap(), Some(later_ack));
        assert_eq!(fresh.lookup_request(id, "seed", &digest).await.unwrap(), Some(ack));
    }).await.unwrap();
}

#[tokio::test]
async fn post_seal_cpu_refusals_reconcile_one_original_batch() {
    use bytes::Bytes;
    use s3search::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use s3v_commit::{CommitError, ObjectMetadata};
    use s3v_format::layout::ScopedContext;
    use s3v_format::layout::request_coordination_context;
    use s3v_objstore::{CipherIdentity, ObjectCipher};
    use std::{
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    struct CpuFault {
        codec: EnvelopeCodec,
        cpu: Arc<tokio::sync::Semaphore>,
        refusals: AtomicUsize,
        refused_key: Mutex<Option<String>>,
    }
    #[async_trait::async_trait]
    impl ObjectCipher for CpuFault {
        async fn encrypt(&self, ctx: &ScopedContext, bytes: &[u8]) -> s3v_objstore::Result<Bytes> {
            if self
                .refusals
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                let _busy = self.cpu.clone().try_acquire_many_owned(4).unwrap();
                let result = ObjectCipher::encrypt(&self.codec, ctx, bytes).await;
                assert!(
                    matches!(&result, Err(s3v_objstore::Error::Capacity(reason)) if reason == "encryption CPU tasks")
                );
                *self.refused_key.lock().unwrap() = Some(ctx.object_key.clone());
                result
            } else {
                ObjectCipher::encrypt(&self.codec, ctx, bytes).await
            }
        }
        async fn decrypt(&self, ctx: &ScopedContext, bytes: Bytes) -> s3v_objstore::Result<Bytes> {
            ObjectCipher::decrypt(&self.codec, ctx, bytes).await
        }
        fn inspect(bytes: &[u8]) -> s3v_objstore::Result<CipherIdentity> {
            <EnvelopeCodec as ObjectCipher>::inspect(bytes)
        }
    }
    for (committing_selected, retry_cpu, refusals, lose_commit_response) in [
        (false, false, 1, false),
        (true, false, 1, false),
        (false, true, 1, false),
        (false, true, 2, false),
        (true, true, 1, false),
        (false, true, 1, true),
    ] {
        let f = Fixture::new("post_seal_cpu").await;
        let id = &f.id;
        let cpu = Arc::new(tokio::sync::Semaphore::new(4));
        let keys =
            LocalKeyManager::new(id.tenant.clone(), "v1".into(), SecretKey::new([35; 32])).unwrap();
        let codec = Arc::new(CpuFault {
            codec: EnvelopeCodec::with_cpu_budget(Arc::new(keys), cpu.clone()),
            cpu,
            refusals: 0.into(),
            refused_key: Mutex::default(),
        });
        let open = || {
            ObjectMetadata::new(f.store.clone(), &f.namespace, Some(codec.clone()))
                .unwrap()
                .with_create_first_publication(true)
                .with_planned_request_version(true)
                .with_committing_request_version(true)
                .with_committing_cpu_retry(retry_cpu)
        };
        let publisher = open();
        publisher.create_index(id, &schema()).await.unwrap();
        let writer = publisher.claim_writer(id, "owner").await.unwrap();
        let (initial, digest) = batch(id, "original", [1., 0.]);
        let key = request_coordination_context(&f.namespace, id, "original")
            .unwrap()
            .object_key;
        let hold = if committing_selected {
            f.store.hold_applied_update_response(key.clone().into())
        } else {
            let slot = publisher
                .snapshot(id)
                .await
                .unwrap()
                .slot_cut
                .unwrap()
                .terminal_slot
                + 1;
            f.store.hold_applied_create_in(
                format!(
                    "v1/tenants/{}/indexes/{}/slot-cuts/{slot:020}",
                    id.tenant, id.index
                )
                .into(),
            )
        };
        let race = async {
            let mut write = Box::pin(publisher.commit_slot(id, &writer, &initial, &digest));
            tokio::select! {
                _ = hold.entered.notified() => (),
                result = &mut write => panic!("post-seal barrier missed: {result:?}"),
            }
            if lose_commit_response {
                f.store.lose_path_put_response_with_read_outage(&key, 0, 1);
            }
            codec.refusals.store(refusals, Ordering::SeqCst);
            hold.release();
            let recovers_in_place =
                retry_cpu && !committing_selected && refusals == 1 && !lose_commit_response;
            let result = write.await;
            if recovers_in_place {
                let ack = result.unwrap();
                assert_eq!((ack.first_sequence, ack.last_sequence), (1, 1));
            } else if lose_commit_response {
                assert!(
                    matches!(
                        result,
                        Err(CommitError::Object(s3v_objstore::Error::UnknownOutcome))
                    ),
                    "{result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(CommitError::UnknownOutcome)),
                    "{result:?}"
                );
            }
            assert_eq!(codec.refusals.load(Ordering::SeqCst), 0);
            assert_eq!(
                f.store.stats().applied_faults,
                usize::from(lose_commit_response)
            );
            let refused = codec.refused_key.lock().unwrap().take().unwrap();
            if committing_selected {
                assert!(refused.contains("/slot-roots/"), "{refused}");
            } else {
                assert_eq!(refused, key);
            }
            let replacement = open();
            assert_eq!(
                replacement.snapshot(id).await.unwrap().cursor,
                u64::from(recovers_in_place)
            );
            let (next, next_digest) = batch(id, "following", [0., 1.]);
            let ack = publisher
                .commit_slot(id, &writer, &next, &next_digest)
                .await
                .unwrap();
            assert_eq!((ack.first_sequence, ack.last_sequence), (2, 2));
            let reopened = open();
            let recovered = reopened
                .lookup_request(id, "original", &digest)
                .await
                .unwrap()
                .unwrap();
            assert_eq!((recovered.first_sequence, recovered.last_sequence), (1, 1));
            assert_eq!(
                publisher
                    .commit_slot(id, &writer, &initial, &digest)
                    .await
                    .unwrap(),
                recovered
            );
            assert_eq!(
                reopened
                    .lookup_request(id, "following", &next_digest)
                    .await
                    .unwrap(),
                Some(ack)
            );
            let snapshot = reopened.snapshot(id).await.unwrap();
            assert_eq!((snapshot.cursor, snapshot.wal.len()), (2, 2));
            let wal = &snapshot.wal[0];
            let bytes = ObjectStoreBlob::new(f.store.clone())
                .with_encryption(codec.clone())
                .get(&wal.object)
                .await
                .unwrap();
            assert_eq!(
                s3v_query::decode_wal_payload(id, &schema(), wal, &bytes).unwrap(),
                initial
            );
        };
        tokio::time::timeout(Duration::from_secs(5), race)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn compaction_yields_once_to_a_waiting_append_and_rechecks_its_cut() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{SlotArchiveKind, request_coordination_context, slot_archive_path};
    use std::time::Duration;

    for (enabled, overlap) in [(false, false), (true, false), (true, true)] {
        let f = Fixture::new("yield_to_append").await;
        let id = &f.id;
        let m = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_optimistic_compaction_attempts(0)
            .with_compaction_append_yield(enabled)
            .with_overlapping_compaction_resume_reads(overlap);
        m.create_index(id, &schema()).await.unwrap();
        let writer = m.claim_writer(id, "writer").await.unwrap();
        let (seed, seed_digest) = batch(id, "seed", [1., 0.]);
        let seed_ack = m
            .commit_slot(id, &writer, &seed, &seed_digest)
            .await
            .unwrap();
        m.publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
        let observer = f.slots();
        let root = observer
            .slot_closure(id)
            .await
            .unwrap()
            .control
            .root
            .unwrap()
            .object;
        let base = f.store.hold_get_at(root.key.into(), 0);
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let mut compact = Box::pin(m.compact_current(id, &ticket_id));
        let race = async {
            tokio::select! {
                _ = base.entered.notified() => (),
                r = &mut compact => panic!("missing fallback load: {r:?}"),
            }
            let (append, digest) = batch(id, "waiting", [0., 1.]);
            let request = request_coordination_context(&f.namespace, id, "waiting").unwrap();
            let committing = f
                .store
                .hold_applied_update_response(request.object_key.into());
            let mut writing = Box::pin(m.commit_slot(id, &writer, &append, &digest));
            tokio::select! {
                _ = committing.entered.notified() => (),
                r = &mut writing => panic!("missing committing record: {r:?}"),
            }
            committing.release();
            assert!(
                tokio::time::timeout(Duration::from_millis(25), &mut writing)
                    .await
                    .is_err()
            );
            let key = slot_archive_path(id, SlotArchiveKind::Ticket, &ticket_id)
                .unwrap()
                .object_key;
            let preparing = f.store.hold_get_at(key.into(), 0);
            base.release();
            let mut ack = None;
            loop {
                tokio::select! {
                    _ = preparing.entered.notified() => break,
                    r = &mut writing, if ack.is_none() => ack = Some(r.unwrap()),
                    r = &mut compact => panic!("missing ticket verification: {r:?}"),
                }
            }
            assert_eq!(
                observer.snapshot(id).await.unwrap().cursor,
                if enabled { 2 } else { 1 }
            );
            preparing.release();
            let (ticket, ack) = tokio::join!(compact, async {
                match ack {
                    Some(ack) => ack,
                    None => writing.await.unwrap(),
                }
            });
            assert_eq!(ticket.unwrap().wal_floor, 1);
            let view = observer.lifecycle_view(id).await.unwrap();
            assert_eq!(
                (
                    view.current.cursor,
                    view.current.wal_floor,
                    view.pending_tickets.len()
                ),
                (2, 1, 1)
            );
            assert_eq!(view.current.wal[0].request_id, "waiting");
            assert_eq!(
                observer
                    .lookup_request(id, "seed", &seed_digest)
                    .await
                    .unwrap(),
                Some(seed_ack)
            );
            assert_eq!(
                observer
                    .lookup_request(id, "waiting", &digest)
                    .await
                    .unwrap(),
                Some(ack)
            );
        };
        tokio::time::timeout(Duration::from_secs(5), race)
            .await
            .unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn claimed_compaction_writer_turn_preserves_suffix_on_completion_and_loss() {
    use s3v_commit::{CommitError, ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::request_coordination_context;
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    for (lose_worker, replace_writer) in [(false, false), (true, false), (false, true)] {
        let f = Fixture::new("claimed_writer_turn").await;
        let id = &f.id;
        let clock = Arc::new(ClaimClock(1000.into()));
        let open = || {
            ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                .unwrap()
                .with_clock(clock.clone())
                .with_compaction_writer_turn(Duration::from_millis(200))
        };
        let publisher = open();
        publisher.create_index(id, &schema()).await.unwrap();
        let writer = publisher.claim_writer(id, "owner").await.unwrap();
        let (seed, digest) = batch(id, "seed", [1., 0.]);
        let seed_ack = publisher
            .commit_slot(id, &writer, &seed, &digest)
            .await
            .unwrap();
        publisher
            .publish_manifest(PublishManifestRequest {
                id,
                writer: &writer,
                expected_generation: 0,
                manifest: &first_manifest(id),
            })
            .await
            .unwrap();
        let peer = IndexId {
            tenant: id.tenant.clone(),
            index: "other".into(),
        };
        publisher.create_index(&peer, &schema()).await.unwrap();
        let peer_writer = publisher.claim_writer(&peer, "other").await.unwrap();
        let worker = open();
        let revision = worker.lifecycle_view(id).await.unwrap().revision;
        let seed_key = request_coordination_context(&f.namespace, id, "seed")
            .unwrap()
            .object_key;
        let checking = f.store.hold_get_at(seed_key.into(), 0);
        let mut compaction = Box::pin(worker.compact_scheduled(id, revision));
        tokio::select! {
            _ = checking.entered.notified() => (),
            result = &mut compaction => panic!("expected active claim and receipt verification: {result:?}"),
        }
        let (later, later_digest) = batch(id, "later", [0., 1.]);
        let mut writing = Box::pin(publisher.commit_slot(id, &writer, &later, &later_digest));
        let began = tokio::time::Instant::now();
        assert!(
            tokio::time::timeout(Duration::from_millis(190), &mut writing)
                .await
                .is_err()
        );
        let reader = open();
        assert_eq!(reader.snapshot(id).await.unwrap().cursor, 1);
        // No reservation or resource for the peer index waits on the hot turn.
        let (other, other_digest) = batch(&peer, "peer", [1., 1.]);
        let other_ack = publisher
            .commit_slot(&peer, &peer_writer, &other, &other_digest)
            .await
            .unwrap();
        assert_eq!(
            reader
                .lookup_request(&peer, "peer", &other_digest)
                .await
                .unwrap(),
            Some(other_ack)
        );
        assert_eq!(began.elapsed(), Duration::from_millis(190));
        if lose_worker {
            drop(compaction);
            checking.release();
            drop(worker);
        } else {
            checking.release();
            assert_eq!(compaction.await.unwrap().unwrap().wal_floor, 1);
        }
        let ack = if replace_writer {
            let successor = open();
            let token = successor.claim_writer(id, "replacement").await.unwrap();
            assert!(matches!(writing.await, Err(CommitError::Fenced)));
            successor
                .commit_slot(id, &token, &later, &later_digest)
                .await
                .unwrap()
        } else {
            writing.await.unwrap()
        };
        assert_eq!(began.elapsed(), Duration::from_millis(200));
        if lose_worker {
            clock.0.store(62_000, Ordering::SeqCst);
            let view = reader.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.cursor, view.current.wal_floor), (2, 0));
            assert_eq!(
                open()
                    .compact_scheduled(id, view.revision)
                    .await
                    .unwrap()
                    .unwrap()
                    .wal_floor,
                1
            );
        }
        let view = reader.lifecycle_view(id).await.unwrap();
        assert_eq!(
            (
                view.current.cursor,
                view.current.wal_floor,
                view.pending_tickets.len()
            ),
            (2, 1, 1)
        );
        assert_eq!(view.current.wal[0].request_id, "later");
        assert_eq!(
            reader.lookup_request(id, "seed", &digest).await.unwrap(),
            Some(seed_ack)
        );
        assert_eq!(
            reader
                .lookup_request(id, "later", &later_digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn claim_during_committing_append_does_not_delay_or_discard_its_receipt() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    use std::time::Duration;

    let f = Fixture::new("claim_after_committing").await;
    let id = &f.id;
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_compaction_writer_turn(Duration::from_millis(200))
    };
    let publisher = open();
    publisher.create_index(id, &schema()).await.unwrap();
    let writer = publisher.claim_writer(id, "writer").await.unwrap();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let seed_ack = publisher
        .commit_slot(id, &writer, &seed, &digest)
        .await
        .unwrap();
    publisher
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &writer,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
    let (tail, tail_digest) = batch(id, "in-flight", [0., 1.]);
    let request = request_coordination_context(&f.namespace, id, "in-flight").unwrap();
    let committing = f
        .store
        .hold_applied_update_response(request.object_key.into());
    let mut writing = Box::pin(publisher.commit_slot(id, &writer, &tail, &tail_digest));
    tokio::select! {
        _ = committing.entered.notified() => (),
        r = &mut writing => panic!("expected durable request in progress: {r:?}"),
    }
    let worker = open();
    let revision = worker.lifecycle_view(id).await.unwrap().revision;
    let control = coordination_context(&f.namespace, id, CoordinationKind::SlotControl).unwrap();
    let claimed = f
        .store
        .hold_applied_update_response(control.object_key.into());
    let mut compact = Box::pin(worker.compact_scheduled(id, revision));
    tokio::select! {
        _ = claimed.entered.notified() => (),
        r = &mut compact => panic!("expected worker claim: {r:?}"),
    }
    committing.release();
    let ack = tokio::time::timeout(Duration::from_millis(100), writing)
        .await
        .unwrap()
        .unwrap();
    claimed.release();
    assert_eq!(compact.await.unwrap().unwrap().wal_floor, 1);
    let reader = open();
    let view = reader.lifecycle_view(id).await.unwrap();
    assert_eq!(
        (
            view.current.cursor,
            view.current.wal_floor,
            view.pending_tickets.len()
        ),
        (2, 1, 1)
    );
    assert_eq!(view.current.wal[0].request_id, "in-flight");
    assert_eq!(
        reader.lookup_request(id, "seed", &digest).await.unwrap(),
        Some(seed_ack)
    );
    assert_eq!(
        reader
            .lookup_request(id, "in-flight", &tail_digest)
            .await
            .unwrap(),
        Some(ack)
    );
}

#[derive(Clone, Copy, Debug)]
enum PreparedTurnRace {
    RecoveryHold,
    ManifestChange,
    VerifiedAppend,
    AppendChain(usize),
    InterruptedChain,
    UnreadableChain,
    LostChainResponse,
    CommittingSuffix,
    StaleAfterAppend,
    LateAppend,
    WorkerLoss,
    WriterReplacement,
    MissingPrivateFence,
    LostSelectionResponse,
    AppliedSelectionTimeout,
    PreselectionTimeout,
}

#[tokio::test]
async fn prepared_compaction_turn_recovers_one_ticket_and_preserves_appends() {
    use PreparedTurnRace::*;
    for race in [
        StaleAfterAppend,
        LateAppend,
        WorkerLoss,
        WriterReplacement,
        MissingPrivateFence,
        LostSelectionResponse,
        AppliedSelectionTimeout,
        PreselectionTimeout,
    ] {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            Box::pin(prepared_turn_race(race, false)),
        )
        .await
        .unwrap_or_else(|_| panic!("missed barrier: {race:?}"));
    }
}

#[tokio::test]
async fn worker_verified_prefix_preserves_authority_through_append_and_loss() {
    use PreparedTurnRace::*;
    for race in [
        VerifiedAppend,
        AppendChain(2),
        AppendChain(5),
        AppendChain(6),
        InterruptedChain,
        UnreadableChain,
        LostChainResponse,
        CommittingSuffix,
        RecoveryHold,
        ManifestChange,
        WorkerLoss,
        WriterReplacement,
        MissingPrivateFence,
        LostSelectionResponse,
        AppliedSelectionTimeout,
    ] {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            Box::pin(prepared_turn_race(race, true)),
        )
        .await
        .unwrap_or_else(|_| panic!("missed worker barrier: {race:?}"));
    }
}

#[derive(Clone, Copy, Debug)]
enum RetryTurnRace {
    Unprotected,
    Protected,
    ContenderPreparedFirst,
    PredecessorCas,
    PredecessorCasAppliedDeadline,
    ExternalRecoveryHold,
    WorkerLost,
    PreparationDeadline,
    AppliedSelectionDeadline,
}

#[tokio::test]
async fn compaction_retry_turn_preserves_in_flight_append() {
    for race in [
        RetryTurnRace::Unprotected,
        RetryTurnRace::Protected,
        RetryTurnRace::ContenderPreparedFirst,
    ] {
        run_compaction_retry_race(race).await;
    }
}

#[tokio::test]
async fn compaction_retry_turn_releases_writer_on_deadline_and_worker_loss() {
    for race in [
        RetryTurnRace::PreparationDeadline,
        RetryTurnRace::WorkerLost,
    ] {
        run_compaction_retry_race(race).await;
    }
}

#[tokio::test]
async fn compaction_retry_turn_reconciles_applied_selection_once() {
    run_compaction_retry_race(RetryTurnRace::AppliedSelectionDeadline).await;
}

#[tokio::test]
async fn compaction_retry_predecessor_cas_skips_one_read_and_rejects_a_stale_control() {
    for race in [
        RetryTurnRace::PredecessorCas,
        RetryTurnRace::ExternalRecoveryHold,
        RetryTurnRace::PredecessorCasAppliedDeadline,
    ] {
        run_compaction_retry_race(race).await;
    }
}

async fn run_compaction_retry_race(race: RetryTurnRace) {
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        Box::pin(compaction_retry_race(race)),
    )
    .await
    .unwrap_or_else(|_| panic!("missed protected retry barrier: {race:?}"));
}

async fn compaction_retry_race(race: RetryTurnRace) {
    use s3v_commit::{CommitError, ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    use std::sync::{Arc, atomic::Ordering};

    let f = Fixture::new("compaction_retry_turn").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(1000.into()));
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
    };
    let owner = open();
    let worker = open()
        .with_preverified_owner_receipts(true)
        .with_compaction_append_links(5)
        .with_compaction_retry_turn(!matches!(race, RetryTurnRace::Unprotected))
        .with_retry_predecessor_cas(matches!(
            race,
            RetryTurnRace::PredecessorCas
                | RetryTurnRace::ExternalRecoveryHold
                | RetryTurnRace::PredecessorCasAppliedDeadline
        ));
    owner.create_index(id, &schema()).await.unwrap();
    let token = owner.claim_writer(id, "owner").await.unwrap();
    let mut receipts = Vec::new();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let ack = owner.commit_slot(id, &token, &seed, &digest).await.unwrap();
    receipts.push(("seed", digest, ack));
    owner
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();

    let revision = owner.lifecycle_view(id).await.unwrap().revision;
    let cut = owner.snapshot(id).await.unwrap().slot_cut.unwrap();
    let dir = cut.object.key.rsplit_once('/').unwrap().0;
    let initial_output = f.store.hold_applied_create_in(dir.into());
    let mut work = Box::pin(worker.compact_scheduled_on_owner(id, revision, &owner));
    tokio::select! {
        _ = initial_output.entered.notified() => (),
        r = &mut work => panic!("first preparation finished before concurrent appends: {r:?}"),
    }
    let root = owner
        .slot_closure(id)
        .await
        .unwrap()
        .control
        .root
        .unwrap()
        .object;
    let body = ObjectStoreBlob::new(f.store.clone())
        .get(&root)
        .await
        .unwrap();
    let root: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let claim = &root["core"]["compaction_claim"];
    let ticket_id = claim["ticket_id"].as_str().unwrap();

    let mut intermediate_key = None;
    for name in ["suffix-one", "suffix-two"] {
        let (row, digest) = batch(id, name, [0., 1.]);
        let ack = owner.commit_slot(id, &token, &row, &digest).await.unwrap();
        receipts.push((name, digest, ack));
        if intermediate_key.is_none() {
            intermediate_key = Some(
                owner
                    .snapshot(id)
                    .await
                    .unwrap()
                    .slot_cut
                    .unwrap()
                    .object
                    .key,
            );
        }
    }
    let (row, digest) = batch(id, "contender", [1., 1.]);
    let mut writing = Box::pin(owner.commit_slot(id, &token, &row, &digest));
    let at_committing = async {
        let key = request_coordination_context(&f.namespace, id, "contender")
            .unwrap()
            .object_key;
        let durable = f.store.hold_applied_update_response(key.clone().into());
        tokio::select! {
            _ = durable.entered.notified() => (),
            r = &mut writing => panic!("contender missed its committing-record update: {r:?}"),
        }
        let state = s3v_objstore::ConditionalState::new(
            f.store.clone(),
            &f.namespace,
            None::<Arc<s3search::crypto::EnvelopeCodec>>,
        )
        .unwrap();
        let record = state.read_request(id, "contender").await.unwrap().unwrap();
        let record =
            s3v_format::slot::decode_request(&record.bytes, &f.namespace, id, &schema(), &key)
                .unwrap();
        assert!(matches!(
            record.decision,
            s3v_proto::RequestDecision::Committing { .. }
        ));
        durable
    };
    let at_retry = async {
        // Only the retry walks this intermediate cut. The initial stale proposal
        // has already been rejected when the historical GET enters the test store.
        let proof = f.store.hold_get_at(intermediate_key.unwrap().into(), 0);
        initial_output.release();
        tokio::select! {
            _ = proof.entered.notified() => (),
            r = &mut work => panic!("missing two-link verification on retry: {r:?}"),
        }
        proof
    };
    let (durable, proof) = if matches!(race, RetryTurnRace::ContenderPreparedFirst) {
        // The write has uploaded its immutable slot and persisted the
        // Committing record before compaction starts its protected retry.
        let durable = at_committing.await;
        (durable, at_retry.await)
    } else {
        let proof = at_retry.await;
        (at_committing.await, proof)
    };
    durable.release();

    let ack = if matches!(race, RetryTurnRace::Unprotected) {
        // Same stalled proof, same contender. With the old policy the write
        // can ACK before compaction gets a second chance at publication.
        let ack = writing.await.unwrap();
        proof.release();
        assert!(
            matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION)
        );
        ack
    } else {
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), &mut writing)
                .await
                .is_err(),
            "contender selected while retry proof was stalled"
        );
        match race {
            RetryTurnRace::Protected | RetryTurnRace::ContenderPreparedFirst => {
                proof.release();
                let (ticket, ack) = tokio::join!(work, writing);
                assert_eq!(ticket.unwrap().unwrap().ticket_id, ticket_id);
                ack.unwrap()
            }
            RetryTurnRace::PredecessorCas => {
                let key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                    .unwrap()
                    .object_key;
                let redundant_read = f.store.hold_get_at(key.into(), 0);
                proof.release();
                tokio::select! {
                    _ = redundant_read.entered.notified() => panic!("protected selection reread control"),
                    r = &mut work => assert_eq!(r.unwrap().unwrap().ticket_id, ticket_id),
                }
                redundant_read.release();
                writing.await.unwrap()
            }
            RetryTurnRace::ExternalRecoveryHold => {
                // Another participant has its own publication mutex. It can change
                // the control after the retry authenticated the old predecessor.
                let point = uuid::Uuid::new_v4().to_string();
                let independent = open();
                independent.capture_slot_recovery(id, &point).await.unwrap();
                let key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                    .unwrap()
                    .object_key;
                let cas = f.store.hold_update_after(key.clone().into(), 0);
                proof.release();
                tokio::select! {
                    _ = cas.entered.notified() => (),
                    r = &mut work => panic!("stale conditional publication was never submitted: {r:?}"),
                }
                let rejected = f.store.stats().conditional_rejections;
                let release_claim = f.store.hold_get_at(key.into(), 0);
                cas.release();
                tokio::select! {
                    _ = release_claim.entered.notified() => (),
                    r = &mut work => panic!("missing post-conflict reload: {r:?}"),
                }
                assert_eq!(f.store.stats().conditional_rejections, rejected + 1);
                release_claim.release();
                assert!(
                    matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION)
                );
                let ack = writing.await.unwrap();
                let view = independent.lifecycle_view(id).await.unwrap();
                assert_eq!(view.current.wal_floor, 0);
                assert!(view.pending_tickets.is_empty());
                independent.release_slot_recovery(id, &point).await.unwrap();
                ack
            }
            RetryTurnRace::PreparationDeadline => {
                assert!(
                    matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::COMPACTION_OWNER_DEADLINE)
                );
                // Keep the reader barrier closed until this ACK proves the
                // writer guard was released on the pre-submission timeout.
                let ack = writing.await.unwrap();
                proof.release();
                ack
            }
            RetryTurnRace::WorkerLost => {
                drop(work);
                let ack = writing.await.unwrap();
                proof.release();
                clock
                    .0
                    .store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
                ack
            }
            RetryTurnRace::AppliedSelectionDeadline
            | RetryTurnRace::PredecessorCasAppliedDeadline => {
                let key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                    .unwrap()
                    .object_key;
                let applied = f.store.hold_applied_update_response(key.into());
                proof.release();
                tokio::select! {
                    _ = applied.entered.notified() => (),
                    r = &mut work => panic!("retry missed its applied selection: {r:?}"),
                }
                assert!(matches!(work.await, Err(CommitError::UnknownOutcome)));
                let ack = writing.await.unwrap();
                applied.release();
                ack
            }
            RetryTurnRace::Unprotected => unreachable!(),
        }
    };
    assert_eq!((ack.first_sequence, ack.last_sequence), (4, 4));
    receipts.push(("contender", digest, ack));
    let fresh = open();
    let view = fresh.lifecycle_view(id).await.unwrap();
    if matches!(
        race,
        RetryTurnRace::Unprotected
            | RetryTurnRace::WorkerLost
            | RetryTurnRace::PreparationDeadline
            | RetryTurnRace::ExternalRecoveryHold
    ) {
        assert!(view.pending_tickets.is_empty());
        assert_eq!(view.current.wal_floor, 0);
        let recovered = fresh
            .compact_scheduled_on_owner(id, view.revision, &owner)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(recovered.ticket_id, ticket_id);
    }
    let view = fresh.lifecycle_view(id).await.unwrap();
    assert_eq!((view.current.wal_floor, view.current.cursor), (1, 4));
    assert_eq!(view.pending_tickets.len(), 1);
    assert_eq!(view.pending_tickets[0].ticket_id, ticket_id);
    for (name, digest, ack) in receipts {
        assert_eq!(
            fresh.lookup_request(id, name, &digest).await.unwrap(),
            Some(ack)
        );
    }
}

async fn prepared_turn_race(race: PreparedTurnRace, preverify: bool) {
    use PreparedTurnRace::*;
    use s3v_commit::{CommitError, ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    let f = Fixture::new("prepared_turn").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(1000.into()));
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
    };
    let owner = open();
    let worker = open()
        .with_preverified_owner_receipts(preverify)
        .with_compaction_append_links(5);
    owner.create_index(id, &schema()).await.unwrap();
    let token = owner.claim_writer(id, "owner").await.unwrap();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let seed_ack = owner.commit_slot(id, &token, &seed, &digest).await.unwrap();
    owner
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 0,
            manifest: &first_manifest(id),
        })
        .await
        .unwrap();
    let revision = owner.lifecycle_view(id).await.unwrap().revision;
    let cut = owner.snapshot(id).await.unwrap().slot_cut.unwrap();
    let cut_dir = cut.object.key.rsplit_once('/').unwrap().0;
    let uploaded = f.store.hold_applied_create_in(cut_dir.into());
    let unaffiliated = open();
    let requested_owner = if matches!(race, MissingPrivateFence) {
        &unaffiliated
    } else {
        &owner
    };
    let mut work = Box::pin(worker.compact_scheduled_on_owner(id, revision, requested_owner));
    tokio::select! {
        _ = uploaded.entered.notified() => (),
        r = &mut work => panic!("expected prepared cut: {race:?} {r:?}"),
    }
    let root = owner
        .slot_closure(id)
        .await
        .unwrap()
        .control
        .root
        .unwrap()
        .object;
    let body = ObjectStoreBlob::new(f.store.clone())
        .get(&root)
        .await
        .unwrap();
    let projection: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let claim = &projection["core"]["compaction_claim"];
    let ticket_id = claim["ticket_id"].as_str().unwrap();
    let (append, suffix_digest) = batch(id, "suffix", [0., 1.]);
    let successor = open();
    let mut active = &owner;
    let suffix_ack;
    match race {
        RecoveryHold | ManifestChange => {
            let point_id = uuid::Uuid::new_v4().to_string();
            if matches!(race, RecoveryHold) {
                owner.capture_slot_recovery(id, &point_id).await.unwrap();
            } else {
                let mut next = first_manifest(id);
                next.generation = 2;
                owner
                    .publish_manifest(PublishManifestRequest {
                        id,
                        writer: &token,
                        expected_generation: 1,
                        manifest: &next,
                    })
                    .await
                    .unwrap();
            }
            uploaded.release();
            assert!(
                matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION)
            );
            let view = owner.lifecycle_view(id).await.unwrap();
            assert!(view.pending_tickets.is_empty());
            assert_eq!(view.current.wal_floor, 0);
            assert_eq!(
                open().lookup_request(id, "seed", &digest).await.unwrap(),
                Some(seed_ack)
            );
            if matches!(race, RecoveryHold) {
                assert!(matches!(
                    worker
                        .compact_scheduled_on_owner(id, view.revision, &owner)
                        .await,
                    Err(CommitError::RecoveryProtected)
                ));
                owner.release_slot_recovery(id, &point_id).await.unwrap();
            } else {
                assert_eq!(view.current.manifest.unwrap().generation, 2);
            }
            return;
        }
        AppendChain(_) | InterruptedChain | UnreadableChain | LostChainResponse => {
            let count = match race {
                AppendChain(n) => n,
                _ => 2,
            };
            let mut receipts = vec![("seed".to_string(), digest.clone(), seed_ack.clone())];
            let mut intermediate = None;
            for i in 0..count {
                let name = format!("suffix-{i}");
                let (row, digest) = batch(id, &name, [0., 1.]);
                let ack = owner.commit_slot(id, &token, &row, &digest).await.unwrap();
                receipts.push((name, digest, ack));
                if i == 0 && matches!(race, InterruptedChain) {
                    owner
                        .capture_slot_recovery(id, &uuid::Uuid::new_v4().to_string())
                        .await
                        .unwrap();
                }
                if i == 0 && matches!(race, UnreadableChain) {
                    intermediate = Some(
                        owner
                            .snapshot(id)
                            .await
                            .unwrap()
                            .slot_cut
                            .unwrap()
                            .object
                            .key,
                    );
                }
            }
            if let Some(key) = intermediate {
                f.store.fail_next_get_at(&key);
            }
            let response = if matches!(race, LostChainResponse) {
                let key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                    .unwrap()
                    .object_key;
                Some(f.store.hold_applied_update_response(key.into()))
            } else {
                None
            };
            uploaded.release();
            let result = if let Some(hold) = response {
                tokio::select! {
                    _ = hold.entered.notified() => (),
                    r = &mut work => panic!("expected applied rebased selection: {r:?}"),
                }
                let result = work.await;
                hold.release();
                result
            } else {
                work.await
            };
            let view = open().lifecycle_view(id).await.unwrap();
            if matches!(race, AppendChain(2 | 5)) {
                assert_eq!(result.unwrap().unwrap().ticket_id, ticket_id);
                assert_eq!(view.pending_tickets.len(), 1);
                assert_eq!(view.current.wal_floor, 1);
            } else if matches!(race, LostChainResponse) {
                assert!(matches!(result, Err(CommitError::UnknownOutcome)));
                assert_eq!(view.pending_tickets.len(), 1);
                assert_eq!(view.pending_tickets[0].ticket_id, ticket_id);
                assert_eq!(view.current.wal_floor, 1);
            } else {
                assert!(result.is_err(), "{race:?}: {result:?}");
                assert!(view.pending_tickets.is_empty());
                assert_eq!(view.current.wal_floor, 0);
            }
            assert_eq!(view.current.cursor, count as u64 + 1);
            for (name, digest, expected) in receipts {
                assert_eq!(
                    open().lookup_request(id, &name, &digest).await.unwrap(),
                    Some(expected)
                );
            }
            return;
        }
        VerifiedAppend | CommittingSuffix => {
            let key = request_coordination_context(&f.namespace, id, "seed")
                .unwrap()
                .object_key;
            let checking = f.store.hold_get_at(key.clone().into(), 0);
            uploaded.release();
            tokio::select! {
                _ = checking.entered.notified() => (),
                r = &mut work => panic!("worker missed seed receipt: {r:?}"),
            }
            let suffix_key = request_coordination_context(&f.namespace, id, "suffix")
                .unwrap()
                .object_key;
            let stalled_receipt = matches!(race, CommittingSuffix)
                .then(|| f.store.hold_update_after(suffix_key.into(), 1));
            let mut writing = Box::pin(owner.commit_slot(id, &token, &append, &suffix_digest));
            let ack = if let Some(hold) = &stalled_receipt {
                tokio::select! {
                    _ = hold.entered.notified() => None,
                    r = &mut writing => panic!("expected unfinalized selected suffix: {r:?}"),
                }
            } else {
                Some((&mut writing).await.unwrap())
            };
            let duplicate = f.store.hold_get_at(key.into(), 0);
            checking.release();
            tokio::select! {
                _ = duplicate.entered.notified() => panic!("worker reread a terminal prefix on direct append"),
                r = &mut work => assert_eq!(r.unwrap().unwrap().ticket_id, ticket_id),
            }
            duplicate.release();
            suffix_ack = if let Some(hold) = stalled_receipt {
                let state = s3v_objstore::ConditionalState::new(
                    f.store.clone(),
                    &f.namespace,
                    None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
                )
                .unwrap();
                let record = state.read_request(id, "suffix").await.unwrap().unwrap();
                let key = request_coordination_context(&f.namespace, id, "suffix")
                    .unwrap()
                    .object_key;
                let record = s3v_format::slot::decode_request(
                    &record.bytes,
                    &f.namespace,
                    id,
                    &schema(),
                    &key,
                )
                .unwrap();
                assert!(matches!(
                    record.decision,
                    s3v_proto::RequestDecision::Committed { .. }
                ));
                hold.release();
                writing.await.unwrap()
            } else {
                ack.unwrap()
            };
        }
        MissingPrivateFence => {
            uploaded.release();
            assert!(matches!(work.await, Err(CommitError::Fenced)));
            let view = owner.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (0, 1));
            assert!(view.pending_tickets.is_empty());
            assert!(
                open()
                    .compact_scheduled_on_owner(id, view.revision, &owner)
                    .await
                    .unwrap()
                    .is_none()
            );
            clock
                .0
                .store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
            suffix_ack = owner
                .commit_slot(id, &token, &append, &suffix_digest)
                .await
                .unwrap();
            let revision = owner.lifecycle_view(id).await.unwrap().revision;
            assert_eq!(
                open()
                    .compact_scheduled_on_owner(id, revision, &owner)
                    .await
                    .unwrap()
                    .unwrap()
                    .ticket_id,
                ticket_id
            );
        }
        StaleAfterAppend | WriterReplacement | WorkerLoss => {
            let token = if matches!(race, WriterReplacement) {
                active = &successor;
                successor.claim_writer(id, "next").await.unwrap()
            } else {
                token
            };
            suffix_ack = active
                .commit_slot(id, &token, &append, &suffix_digest)
                .await
                .unwrap();
            if matches!(race, WorkerLoss) {
                drop(work);
                clock
                    .0
                    .store(claim["expires_at_ms"].as_u64().unwrap(), Ordering::SeqCst);
            } else {
                uploaded.release();
                assert!(
                    matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::SLOT_CONTROL_CONTENTION)
                );
            }
            let view = active.lifecycle_view(id).await.unwrap();
            assert_eq!((view.current.wal_floor, view.current.cursor), (0, 2));
            assert!(view.pending_tickets.is_empty());
            let ticket = open()
                .compact_scheduled_on_owner(id, view.revision, active)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(ticket.ticket_id, ticket_id);
        }
        LateAppend | LostSelectionResponse | AppliedSelectionTimeout | PreselectionTimeout => {
            let receipt = request_coordination_context(&f.namespace, id, "seed").unwrap();
            let checking = f.store.hold_get_at(receipt.object_key.into(), 0);
            uploaded.release();
            tokio::select! {
                _ = checking.entered.notified() => (),
                r = &mut work => panic!("expected owner receipt check: {race:?} {r:?}"),
            }
            if matches!(race, LateAppend) {
                let request = request_coordination_context(&f.namespace, id, "suffix").unwrap();
                let committing = f
                    .store
                    .hold_applied_update_response(request.object_key.into());
                let mut writing = Box::pin(owner.commit_slot(id, &token, &append, &suffix_digest));
                tokio::select! {
                    _ = committing.entered.notified() => (),
                    r = &mut writing => panic!("expected durable suffix request during owner check: {r:?}"),
                }
                committing.release();
                assert!(
                    tokio::time::timeout(Duration::from_millis(10), &mut writing)
                        .await
                        .is_err()
                );
                let peer = IndexId {
                    index: "peer".into(),
                    ..id.clone()
                };
                owner.create_index(&peer, &schema()).await.unwrap();
                let peer_token = owner.claim_writer(&peer, "owner").await.unwrap();
                let (peer_row, peer_digest) = batch(&peer, "peer-write", [1., 1.]);
                assert_eq!(
                    owner
                        .commit_slot(&peer, &peer_token, &peer_row, &peer_digest)
                        .await
                        .unwrap()
                        .last_sequence,
                    1
                );
                checking.release();
                let (result, ack) = tokio::join!(work, writing);
                assert_eq!(result.unwrap().unwrap().ticket_id, ticket_id);
                suffix_ack = ack.unwrap();
            } else {
                if matches!(race, LostSelectionResponse) {
                    let control =
                        coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                            .unwrap();
                    f.store
                        .lose_path_put_response_with_read_outage(&control.object_key, 0, 2);
                    checking.release();
                    assert!(matches!(
                        work.await,
                        Err(CommitError::UnknownOutcome)
                            | Err(CommitError::Object(s3v_objstore::Error::UnknownOutcome))
                    ));
                    f.store.clear_read_faults();
                } else if matches!(race, AppliedSelectionTimeout) {
                    let control =
                        coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                            .unwrap();
                    let applied = f
                        .store
                        .hold_applied_update_response(control.object_key.into());
                    checking.release();
                    tokio::select! {
                        _ = applied.entered.notified() => (),
                        r = &mut work => panic!("expected applied selection: {r:?}"),
                    }
                    assert!(matches!(work.await, Err(CommitError::UnknownOutcome)));
                    applied.release();
                    assert_eq!(
                        open().lifecycle_view(id).await.unwrap().pending_tickets[0].ticket_id,
                        ticket_id
                    );
                } else {
                    assert!(
                        matches!(work.await, Err(CommitError::Capacity(reason)) if reason == s3v_commit::COMPACTION_OWNER_DEADLINE)
                    );
                    checking.release();
                    let view = owner.lifecycle_view(id).await.unwrap();
                    assert!(view.pending_tickets.is_empty());
                    assert_eq!(
                        open()
                            .compact_scheduled_on_owner(id, view.revision, &owner)
                            .await
                            .unwrap()
                            .unwrap()
                            .ticket_id,
                        ticket_id
                    );
                }
                suffix_ack = owner
                    .commit_slot(id, &token, &append, &suffix_digest)
                    .await
                    .unwrap();
            }
        }
    }
    let fresh = open();
    let view = fresh.lifecycle_view(id).await.unwrap();
    assert_eq!((view.current.wal_floor, view.current.cursor), (1, 2));
    assert_eq!(view.pending_tickets.len(), 1);
    assert_eq!(view.pending_tickets[0].ticket_id, ticket_id);
    assert_eq!(
        fresh.lookup_request(id, "seed", &digest).await.unwrap(),
        Some(seed_ack)
    );
    assert_eq!(
        fresh
            .lookup_request(id, "suffix", &suffix_digest)
            .await
            .unwrap(),
        Some(suffix_ack)
    );
}

#[tokio::test]
async fn terminal_receipt_revision_survives_delayed_finalization_and_compaction() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use s3v_format::{layout::request_coordination_context, slot::decode_request};
    use s3v_proto::RequestDecision;
    let f = Fixture::new("terminal_receipt_race").await;
    let id = &f.id;
    let open = || ObjectMetadata::new(f.store.clone(), &f.namespace, None).unwrap();
    let owner = open();
    let worker = open();
    let state = s3v_objstore::ConditionalState::new(
        f.store.clone(),
        &f.namespace,
        None::<std::sync::Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    owner.create_index(id, &schema()).await.unwrap();
    let writer = owner.claim_writer(id, "owner").await.unwrap();
    let (seed, digest) = batch(id, "seed", [1., 0.]);
    let key = request_coordination_context(&f.namespace, id, "seed")
        .unwrap()
        .object_key;
    let before_receipt = f.store.hold_update_after(key.clone().into(), 1);
    let mut writing = Box::pin(owner.commit_slot(id, &writer, &seed, &digest));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            _ = before_receipt.entered.notified() => (),
            r = &mut writing => panic!("expected selected mutation awaiting terminal receipt: {r:?}"),
        }
        let read = || state.read_request(id, "seed");
        let decode = |raw: &s3v_objstore::Versioned| decode_request(&raw.bytes, &f.namespace, id, &schema(), &key).unwrap().decision;
        let pending = read().await.unwrap().unwrap();
        assert!(matches!(decode(&pending), RequestDecision::Committing { .. }));
        let seed_ack = worker.lookup_request_receipt(id, "seed").await.unwrap().unwrap();
        assert!(pending.same_revision(&read().await.unwrap().unwrap()));
        assert_eq!(worker.lookup_request(id, "seed", &digest).await.unwrap(), Some(seed_ack.clone()));
        let terminal = read().await.unwrap().unwrap();
        assert!(!pending.same_revision(&terminal));
        assert!(matches!(decode(&terminal), RequestDecision::Committed { .. }));
        owner.publish_manifest(PublishManifestRequest {id, writer: &writer, expected_generation: 0, manifest: &first_manifest(id)}).await.unwrap();
        let revision = owner.lifecycle_view(id).await.unwrap().revision;
        let ticket = worker.compact_scheduled_on_owner(id, revision, &owner).await.unwrap().unwrap();
        assert_eq!(ticket.wal_floor, seed_ack.last_sequence);
        before_receipt.release();
        assert_eq!(writing.await.unwrap(), seed_ack);
        assert_eq!(owner.commit_slot(id,&writer,&seed,&digest).await.unwrap(), seed_ack);
        assert!(terminal.same_revision(&read().await.unwrap().unwrap()));
        assert_eq!(open().lookup_request(id, "seed", &digest).await.unwrap(),Some(seed_ack));
    }).await.expect("terminal receipt race must reach all barriers");
}

#[tokio::test]
async fn worker_verified_full_cut_recovers_capacity_and_every_receipt() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    let f = Fixture::new("verified_full_cut").await;
    let id = &f.id;
    let open = || ObjectMetadata::new(f.store.clone(), &f.namespace, None).unwrap();
    let owner = open();
    let worker = open().with_preverified_owner_receipts(true);
    owner.create_index(id, &schema()).await.unwrap();
    let token = owner.claim_writer(id, "owner").await.unwrap();
    let mut receipts = Vec::new();
    let tail = loop {
        let name = format!("row-{}", receipts.len());
        let (row, digest) = batch(id, &name, [1., 0.]);
        match owner.commit_slot(id, &token, &row, &digest).await {
            Ok(ack) => {
                assert!(receipts.len() < s3v_proto::MAX_CUT_MEMBERS);
                receipts.push((name, digest, ack));
            }
            Err(s3v_commit::CommitError::Capacity(reason))
                if reason.contains("sealed cut membership limit") =>
            {
                break (row, digest);
            }
            other => panic!("unexpected fill outcome: {other:?}"),
        }
    };
    assert_eq!(receipts.len() + 1, s3v_proto::MAX_CUT_MEMBERS);
    let mut manifest = first_manifest(id);
    manifest.indexed_through = receipts.last().unwrap().2.last_sequence;
    owner
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 0,
            manifest: &manifest,
        })
        .await
        .unwrap();
    let revision = owner.lifecycle_view(id).await.unwrap().revision;
    let key = s3v_format::layout::request_coordination_context(&f.namespace, id, "row-0")
        .unwrap()
        .object_key;
    let checking = f.store.hold_get_at(key.into(), 0);
    let mut job = Box::pin(worker.compact_scheduled_on_owner(id, revision, &owner));
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        tokio::select! {
            _ = checking.entered.notified() => (),
            r = &mut job => panic!("missed verification at full cut: {r:?}"),
        }
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(250), &mut job)
                .await
                .is_err()
        );
        checking.release();
        assert_eq!(
            job.await.unwrap().unwrap().wal_floor,
            manifest.indexed_through
        );
    })
    .await
    .unwrap();
    assert_eq!(
        owner
            .commit_slot(id, &token, &tail.0, &tail.1)
            .await
            .unwrap()
            .first_sequence,
        manifest.indexed_through + 1
    );
    let reopened = open();
    assert_eq!(
        reopened
            .lifecycle_view(id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        1
    );
    for (idempotency_key, digest, ack) in receipts {
        assert_eq!(
            reopened
                .lookup_request(id, &idempotency_key, &digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

#[tokio::test]
async fn cleanup_revision_bumps_at_fixed_cut_preserve_verified_compaction_prefix() {
    use object_store::ObjectStoreExt;
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    use std::sync::{Arc, atomic::Ordering};

    for optimistic in [None, Some(1usize), Some(2usize)] {
        for fail_requests in [false, true] {
            let f = Fixture::new("cleanup_prefix_reuse").await;
            let id = &f.id;
            let clock = Arc::new(ClaimClock(1_000.into()));
            let open = || {
                ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                    .unwrap()
                    .with_clock(clock.clone())
            };
            let owner = open();
            let cleanup = open();
            owner.create_index(id, &schema()).await.unwrap();
            let token = owner.claim_writer(id, "owner").await.unwrap();

            let commit = |name: &str| {
                let (row, digest) = batch(id, name, [1., 0.]);
                let (owner, token) = (&owner, &token);
                async move { owner.commit_slot(id, token, &row, &digest).await.unwrap() }
            };

            let ack0 = commit("hist-0").await;
            let ack1 = commit("hist-1").await;
            let ack2 = commit("hist-2").await;
            let history = owner.snapshot(id).await.unwrap().slot_cut.unwrap();
            let ack3 = commit("tail-3").await;
            assert_eq!(
                (
                    ack0.last_sequence,
                    ack1.last_sequence,
                    ack2.last_sequence,
                    ack3.last_sequence
                ),
                (1, 2, 3, 4)
            );

            let mut m1 = first_manifest(id);
            m1.indexed_through = ack1.last_sequence;
            owner
                .publish_manifest(PublishManifestRequest {
                    id,
                    writer: &token,
                    expected_generation: 0,
                    manifest: &m1,
                })
                .await
                .unwrap();
            let seed_ticket = uuid::Uuid::new_v4().to_string();
            let compacted = owner.compact_current(id, &seed_ticket).await.unwrap();
            assert_eq!(compacted.objects.len(), 2);
            let grace = owner.retirement_grace(id, &seed_ticket).await.unwrap();
            clock.0.store(grace, Ordering::SeqCst);

            let mut m2 = first_manifest(id);
            m2.generation = 2;
            m2.indexed_through = ack2.last_sequence;
            owner
                .publish_manifest(PublishManifestRequest {
                    id,
                    writer: &token,
                    expected_generation: 1,
                    manifest: &m2,
                })
                .await
                .unwrap();

            let revision = owner.lifecycle_view(id).await.unwrap().revision;
            let control_key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
                .unwrap()
                .object_key;
            let hist2_key = request_coordination_context(&f.namespace, id, "hist-2")
                .unwrap()
                .object_key;

            // Pause attempt 0 right at its CONTROL CAS (after full receipt verification).
            let cas = f
                .store
                .hold_update_after(control_key.into(), usize::from(optimistic.is_none()));
            let ticket_id = uuid::Uuid::new_v4().to_string();
            let worker = match optimistic {
                None => open().with_preverified_owner_receipts(true),
                Some(attempts) => open().with_optimistic_compaction_attempts(attempts),
            };
            let mut job = Box::pin(async {
                if optimistic.is_none() {
                    worker
                        .compact_scheduled_on_owner(id, revision, &owner)
                        .await
                        .unwrap()
                        .unwrap()
                } else {
                    worker.compact_current(id, &ticket_id).await.unwrap()
                }
            });

            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                tokio::select! {
                    _ = cas.entered.notified() => (),
                    ticket = &mut job => panic!("compaction finished before cleanup bumps: {ticket:?}"),
                }
                // Concurrent cleanup-only revision bumps after attempt 0 finished verification.
                cleanup
                    .advance_retirement_ticket_to(id, &seed_ticket, 0, 1)
                    .await
                    .unwrap();
                cleanup
                    .advance_retirement_ticket_to(id, &seed_ticket, 1, 2)
                    .await
                    .unwrap();
                cleanup
                    .complete_retirement_ticket(id, &seed_ticket)
                    .await
                    .unwrap();

                // Arm GET failure on either historical cuts or mutable receipts before retry runs.
                f.store.fail_next_get_at(if fail_requests {
                    "/requests/"
                } else {
                    &history.object.key
                });
                cas.release();

                let result = job.await;
                assert_eq!(result.wal_floor, ack2.last_sequence);

                // The armed GET failure remains unconsumed, proving retry skipped re-reading
                // historical cuts and mutable receipts on the same-cut cleanup-only successor.
                if fail_requests {
                    assert!(
                        f.store
                            .get(&object_store::path::Path::from(hist2_key))
                            .await
                            .is_err()
                    );
                } else {
                    let blobs = ObjectStoreBlob::new(f.store.clone());
                    assert!(blobs.get(&history.object).await.is_err());
                }
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn full_cut_advances_concurrently_with_retirement_ticket_drain() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use std::sync::{Arc, atomic::Ordering};

    let f = Fixture::new("full_cut_concurrent_drain").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(1_000.into()));
    let open = || {
        ObjectMetadata::new(f.store.clone(), &f.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
    };
    let owner = open();
    let cleanup = open();
    let worker = open().with_preverified_owner_receipts(true);
    owner.create_index(id, &schema()).await.unwrap();
    let token = owner.claim_writer(id, "owner").await.unwrap();

    // Seed an earlier retirement ticket to drain concurrently with full-cut compaction.
    let mut seed_receipts = Vec::new();
    for i in 0..2 {
        let name = format!("seed-{i}");
        let (row, digest) = batch(id, &name, [1., 0.]);
        let ack = owner.commit_slot(id, &token, &row, &digest).await.unwrap();
        seed_receipts.push((name, digest, ack));
    }
    let mut m1 = first_manifest(id);
    m1.indexed_through = seed_receipts.last().unwrap().2.last_sequence;
    owner
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 0,
            manifest: &m1,
        })
        .await
        .unwrap();
    let old_ticket = uuid::Uuid::new_v4().to_string();
    let old_compacted = owner.compact_current(id, &old_ticket).await.unwrap();
    assert_eq!(old_compacted.objects.len(), 2);
    let grace = owner.retirement_grace(id, &old_ticket).await.unwrap();
    clock.0.store(grace, Ordering::SeqCst);

    // Fill the current cut to MAX_CUT_MEMBERS capacity.
    let mut receipts = Vec::new();
    let tail = loop {
        let name = format!("row-{}", receipts.len());
        let (row, digest) = batch(id, &name, [1., 0.]);
        match owner.commit_slot(id, &token, &row, &digest).await {
            Ok(ack) => {
                assert!(receipts.len() < s3v_proto::MAX_CUT_MEMBERS);
                receipts.push((name, digest, ack));
            }
            Err(s3v_commit::CommitError::Capacity(reason))
                if reason.contains("sealed cut membership limit") =>
            {
                break (row, digest);
            }
            other => panic!("unexpected fill outcome: {other:?}"),
        }
    };
    assert_eq!(receipts.len() + 1, s3v_proto::MAX_CUT_MEMBERS);

    let mut m2 = first_manifest(id);
    m2.generation = 2;
    m2.indexed_through = receipts.last().unwrap().2.last_sequence;
    owner
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 1,
            manifest: &m2,
        })
        .await
        .unwrap();

    let revision = owner.lifecycle_view(id).await.unwrap().revision;
    let control_key = s3v_format::layout::coordination_context(
        &f.namespace,
        id,
        s3v_format::layout::CoordinationKind::SlotControl,
    )
    .unwrap()
    .object_key;
    let cas = f.store.hold_update_after(control_key.into(), 1);
    let mut job = Box::pin(worker.compact_scheduled_on_owner(id, revision, &owner));
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        tokio::select! {
            _ = cas.entered.notified() => (),
            r = &mut job => panic!("missed full-cut CAS hold: {r:?}"),
        }
        // Drain and complete the earlier retirement ticket while the 255-member cut compacts.
        cleanup
            .advance_retirement_ticket_to(id, &old_ticket, 0, 2)
            .await
            .unwrap();
        cleanup
            .complete_retirement_ticket(id, &old_ticket)
            .await
            .unwrap();
        cas.release();

        let new_ticket = job.await.unwrap().unwrap();
        assert_eq!(new_ticket.wal_floor, m2.indexed_through);
    })
    .await
    .unwrap();

    // Cut capacity recovered: committing the 256th+ batch now succeeds.
    assert_eq!(
        owner
            .commit_slot(id, &token, &tail.0, &tail.1)
            .await
            .unwrap()
            .first_sequence,
        m2.indexed_through + 1
    );
    let reopened = open();
    let view = reopened.lifecycle_view(id).await.unwrap();
    assert_eq!(view.pending_tickets.len(), 1);
    for (idempotency_key, digest, ack) in seed_receipts.into_iter().chain(receipts) {
        assert_eq!(
            reopened
                .lookup_request(id, &idempotency_key, &digest)
                .await
                .unwrap(),
            Some(ack)
        );
    }
}

#[tokio::test]
async fn concurrent_appends_and_retirement_grace_stamping_avoid_contention_failure() {
    use s3v_commit::{ObjectMetadata, PublishManifestRequest};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use std::{
        sync::{Arc, atomic::Ordering},
        time::Duration,
    };

    let f = Fixture::new("grace_stamping_tenure").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(1_000.into()));
    let metadata = ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_clock(clock.clone())
        .with_prompt_retirement_grace(true);
    metadata.create_index(id, &schema()).await.unwrap();
    let token = metadata.claim_writer(id, "writer").await.unwrap();

    let (seed, seed_digest) = batch(id, "seed", [1., 0.]);
    let seed_ack = metadata
        .commit_slot(id, &token, &seed, &seed_digest)
        .await
        .unwrap();
    let mut manifest = first_manifest(id);
    manifest.indexed_through = seed_ack.last_sequence;
    metadata
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 0,
            manifest: &manifest,
        })
        .await
        .unwrap();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    metadata.compact_current(id, &ticket_id).await.unwrap();

    // 1. Hold an active commit_slot at its CONTROL CAS while holding index tenure, and
    // verify retirement_grace waits on tenure instead of exhausting CAS attempts.
    let control_key = coordination_context(&f.namespace, id, CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    let held_append = f.store.hold_update_after(control_key.clone().into(), 0);
    let (busy, busy_digest) = batch(id, "busy-append", [0., 1.]);
    let mut appending = Box::pin(metadata.commit_slot(id, &token, &busy, &busy_digest));
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            _ = held_append.entered.notified() => (),
            r = &mut appending => panic!("commit_slot escaped CAS hold: {r:?}"),
        }
        let mut stamping = Box::pin(metadata.retirement_grace(id, &ticket_id));
        assert!(
            tokio::time::timeout(Duration::from_millis(30), &mut stamping)
                .await
                .is_err(),
            "retirement_grace must queue behind active append tenure"
        );
        held_append.release();
        let (ack, deadline) = tokio::join!(appending, stamping);
        ack.unwrap();
        assert_eq!(deadline.unwrap(), 1_000 + s3v_proto::RECLAIM_GRACE_MS);
    })
    .await
    .unwrap();

    // 2. Race compaction_planning_view + concurrent appends + one forced CAS rejection so
    // stamp_selected_retirement_grace exercises its tenure-guarded reload+retry path.
    let (next_row, next_digest) = batch(id, "compaction-seed-2", [1., 1.]);
    let next_ack = metadata
        .commit_slot(id, &token, &next_row, &next_digest)
        .await
        .unwrap();
    let mut m2 = first_manifest(id);
    m2.generation = 2;
    m2.indexed_through = next_ack.last_sequence;
    metadata
        .publish_manifest(PublishManifestRequest {
            id,
            writer: &token,
            expected_generation: 1,
            manifest: &m2,
        })
        .await
        .unwrap();
    let second_ticket = uuid::Uuid::new_v4().to_string();
    metadata.compact_current(id, &second_ticket).await.unwrap();

    clock.0.store(2_500, Ordering::SeqCst);
    f.store.reject_conditional_puts_at(&control_key, 1);
    let append_stream = async {
        for i in 0..8 {
            let (row, digest) = batch(id, &format!("concurrent-{i}"), [1., 0.]);
            metadata
                .commit_slot(id, &token, &row, &digest)
                .await
                .unwrap();
        }
    };
    let (view_res, ()) = tokio::join!(metadata.compaction_planning_view(id), append_stream);
    view_res.unwrap();
    assert!(f.store.all_counted_rejections_consumed());
    // Both paths succeeded cleanly and stamped the second ticket without slot_control_contention.
    let deadline2 = metadata.retirement_grace(id, &second_ticket).await.unwrap();
    assert_eq!(deadline2, 2_500 + s3v_proto::RECLAIM_GRACE_MS);
}

#[tokio::test]
async fn writer_lease_supports_renewal_blocks_active_takeover_and_allows_expired_failover() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    use std::time::Duration;

    let f = Fixture::new("lease-cas").await;
    let id = &f.id;
    let clock = Arc::new(ClaimClock(AtomicU64::new(10_000)));
    let metadata = s3v_commit::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
        .unwrap()
        .with_clock(clock.clone());
    metadata.create_index(id, &schema()).await.unwrap();

    // (a) Active holder acquires via If-None-Match: * and renews smoothly via If-Match.
    let ttl = Duration::from_secs(10);
    let acquired = metadata
        .acquire_writer_lease(id, "owner-a", "https://owner-a.internal:8443", ttl)
        .await
        .unwrap();
    assert_eq!(acquired.format, 1);
    assert_eq!(acquired.owner, "owner-a");
    assert_eq!(acquired.epoch, 1);
    assert_eq!(acquired.acquired_at_ms, 10_000);
    assert_eq!(acquired.expires_at_ms, 20_000);

    clock.0.store(15_000, Ordering::SeqCst);
    let renewed = metadata
        .renew_writer_lease(id, "owner-a", 1, "https://owner-a.internal:8443", ttl)
        .await
        .unwrap();
    assert_eq!(renewed.epoch, 1);
    assert_eq!(renewed.acquired_at_ms, 10_000);
    assert_eq!(renewed.expires_at_ms, 25_000);

    // (b) Standby takeover fails closed strictly before TTL expiry.
    clock.0.store(24_999, Ordering::SeqCst);
    assert!(matches!(
        metadata
            .takeover_expired_writer_lease(id, "owner-b", "https://owner-b.internal:8443", ttl)
            .await,
        Err(s3v_commit::CommitError::GenerationConflict)
    ));
    assert!(matches!(
        metadata
            .acquire_writer_lease(id, "owner-b", "https://owner-b.internal:8443", ttl)
            .await,
        Err(s3v_commit::CommitError::GenerationConflict)
    ));
    let observed = metadata.read_writer_lease(id).await.unwrap().unwrap();
    assert_eq!(observed.owner, "owner-a");
    assert_eq!(observed.epoch, 1);

    // (c) Once clock advances to/past expires_at_ms, standby takes over with higher epoch,
    // and stale holder's renew fails closed with GenerationConflict.
    clock.0.store(25_000, Ordering::SeqCst);
    let taken_over = metadata
        .takeover_expired_writer_lease(id, "owner-b", "https://owner-b.internal:8443", ttl)
        .await
        .unwrap();
    assert_eq!(taken_over.owner, "owner-b");
    assert_eq!(taken_over.epoch, 2);
    assert_eq!(taken_over.acquired_at_ms, 25_000);
    assert_eq!(taken_over.expires_at_ms, 35_000);

    assert!(matches!(
        metadata
            .renew_writer_lease(id, "owner-a", 1, "https://owner-a.internal:8443", ttl)
            .await,
        Err(s3v_commit::CommitError::GenerationConflict)
    ));

    // Graceful release preserves monotonic epoch for the next acquire.
    let released = metadata
        .release_writer_lease(id, "owner-b", 2)
        .await
        .unwrap();
    assert_eq!(released.expires_at_ms, 0);
    assert!(matches!(
        metadata.release_writer_lease(id, "owner-a", 1).await,
        Err(s3v_commit::CommitError::GenerationConflict)
    ));
    let reacquired = metadata
        .acquire_writer_lease(id, "owner-c", "https://owner-c.internal:8443", ttl)
        .await
        .unwrap();
    assert_eq!(reacquired.owner, "owner-c");
    assert_eq!(reacquired.epoch, 3);
}
