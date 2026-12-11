use crate::support::object_coordinator::{Fixture, schema};
use object_store::ObjectStoreExt as _;
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::Metadata,
    model::{Document, IndexId, Mutation, WalBatch},
};
use s3v_objstore::{BlobStore, ConditionalState, ObjectStoreBlob};
use std::{sync::Arc, time::Duration};

fn make_batch(id: &IndexId, request_id: &str, vector: [f32; 2]) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        request_id,
        vec![Mutation::Upsert {
            document: Document {
                key: "near".into(),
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

fn losing_claim_or_panic(error: Error) -> Option<s3search::model::WriterToken> {
    assert!(
        matches!(error, Error::Fenced),
        "unexpected claim failure: {error:?}"
    );
    None
}

#[tokio::test]
async fn concurrent_same_requests_confirm_one_sealed_result() {
    let fixture = Fixture::new("concurrent_same_request").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = make_batch(&fixture.id, "same-request", [1.0, 0.0]);
    let (first, second) = tokio::join!(
        metadata.commit_slot(&fixture.id, &writer, &batch, &digest, &[]),
        metadata.commit_slot(&fixture.id, &writer, &batch, &digest, &[])
    );
    let first = first.unwrap().unwrap();
    let second = second.unwrap().unwrap();
    assert_eq!(first, second);
    assert_eq!(first.last_sequence, 1);
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(snapshot.wal.len(), 1);
    assert_eq!(fixture.store.stats().overwrites, 0);

    let (first, first_digest) = make_batch(&fixture.id, "changed-request", [1.0, 0.0]);
    let (second, second_digest) = make_batch(&fixture.id, "changed-request", [3.0, 4.0]);
    let (first_result, second_result) = tokio::join!(
        metadata.commit_slot(&fixture.id, &writer, &first, &first_digest, &[]),
        metadata.commit_slot(&fixture.id, &writer, &second, &second_digest, &[])
    );
    assert!(matches!(
        (&first_result, &second_result),
        (Ok(Some(_)), Err(Error::IdempotencyConflict))
            | (Err(Error::IdempotencyConflict), Ok(Some(_)))
    ));
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_eq!(snapshot.wal.len(), 2);
    let body = ObjectStoreBlob::new(fixture.store.clone())
        .get(&snapshot.wal[1].object)
        .await
        .unwrap();
    let decoded =
        s3v_query::decode_wal_payload(&fixture.id, &schema(), &snapshot.wal[1], &body).unwrap();
    assert!(decoded == first || decoded == second);
}

#[tokio::test]
async fn fence_probes_admit_slot_256_and_reject_overflow_before_allocation() {
    let fixture = Fixture::new("fence_probe_boundaries").await;
    let claims = s3v_commit::SlotClaims::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<dyn s3v_objstore::ObjectCipher>>,
    )
    .unwrap();
    let conditional = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let initial = claims
        .claim(&fixture.id, &schema(), "incumbent")
        .await
        .unwrap();
    for ordinal in 2..s3v_proto::MAX_CUT_MEMBERS as u64 {
        let fence = s3v_proto::SlotRecord::Fence(s3v_proto::SlotFence {
            header: s3v_proto::SlotHeader {
                slot_format_version: s3v_proto::SLOT_FORMAT_VERSION,
                index: fixture.id.clone(),
                slot: ordinal,
                kind: s3v_proto::SlotKind::Fence,
                epoch: ordinal,
                owner: "historical".into(),
                attempt_id: uuid::Uuid::new_v4().to_string(),
            },
            predecessor_frontier: initial.frontier.clone(),
        });
        let key = s3v_format::layout::slot_key(&fixture.id, ordinal).unwrap();
        let body = s3v_format::slot::encode_slot(&fence, &fixture.id, &schema()).unwrap();
        ObjectStoreBlob::new(fixture.store.clone())
            .put(&key, body)
            .await
            .unwrap();
    }

    // This rootless standalone fixture has allocated attempts and immutable
    // fences only. No other lifecycle Root is synthesized or adopted.
    let raw = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap();
    let mut control: s3v_proto::SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
    let (_, last_body) = ObjectStoreBlob::new(fixture.store.clone())
        .observe_slot(&fixture.id, 255)
        .await
        .unwrap()
        .unwrap();
    let last_key = s3v_format::layout::slot_key(&fixture.id, 255).unwrap();
    let last_fence =
        match s3v_format::slot::decode_slot(&last_body, &fixture.id, &schema(), &last_key).unwrap()
        {
            s3v_proto::SlotRecord::Fence(fence) => fence,
            s3v_proto::SlotRecord::Data(_) => panic!("last historical observation must be a fence"),
        };
    control.revision = 255;
    control.allocation = s3v_proto::SlotAllocation::Allocated {
        writer: s3v_proto::WriterAttempt {
            epoch: 255,
            owner: last_fence.header.owner,
            attempt_id: last_fence.header.attempt_id,
        },
    };
    assert!(
        conditional
            .write(
                &fixture.id,
                "slot-control",
                Some(&raw),
                serde_json::to_vec(&control).unwrap().into(),
            )
            .await
            .unwrap()
    );
    let last = claims
        .claim(&fixture.id, &schema(), "boundary")
        .await
        .unwrap();
    assert_eq!(last.writer.epoch, 256);
    assert_eq!(
        last.fence.key,
        s3v_format::layout::slot_key(&fixture.id, 256).unwrap()
    );

    let before = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap()
        .bytes;
    fixture.store.reset_stats();
    assert!(matches!(
        claims.claim(&fixture.id, &schema(), "over-limit").await,
        Err(s3v_commit::CommitError::Capacity(message))
            if message == "sealed cut membership limit; compaction required"
    ));
    assert_eq!(
        conditional
            .read(&fixture.id, "slot-control")
            .await
            .unwrap()
            .unwrap()
            .bytes,
        before
    );
    let stats = fixture.store.stats();
    assert_eq!(
        stats.put_calls, 0,
        "capacity rejection must precede every PUT"
    );
    assert!(
        (65..=260).contains(&stats.get_calls),
        "unbounded or skipped probe reads: {stats:?}"
    );
}

#[tokio::test]
async fn competing_claims_preserve_the_sealed_winner() {
    let fixture = Fixture::new("competing_slot_claims").await;
    let first = fixture.slots();
    let second = fixture.slots();
    first.create_index(&fixture.id, &schema()).await.unwrap();
    let control_key = s3v_format::layout::coordination_context(
        &fixture.namespace,
        &fixture.id,
        s3v_format::layout::CoordinationKind::SlotControl,
    )
    .unwrap()
    .object_key;
    fixture
        .store
        .synchronize_control_reads(control_key.as_str().into());
    let (a, b) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(
            first.claim_writer(&fixture.id, "alpha"),
            second.claim_writer(&fixture.id, "beta")
        )
    })
    .await
    .expect("competing claims must finish");
    let returned = [a.ok(), b.ok()];
    assert!(
        returned.iter().any(Option::is_some),
        "at least one claim must succeed"
    );
    if let (Some(a), Some(b)) = (&returned[0], &returned[1]) {
        assert_ne!(a.epoch, b.epoch);
    }
    let conditional = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let raw = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap();
    let control: s3v_proto::SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
    let selected = match control.allocation {
        s3v_proto::SlotAllocation::Allocated { writer } => writer,
        s3v_proto::SlotAllocation::Vacant {} => panic!("a claimant must be allocated"),
    };
    let winner = returned
        .iter()
        .position(|writer| {
            writer.as_ref().is_some_and(|writer| {
                writer.epoch == selected.epoch && writer.owner == selected.owner
            })
        })
        .expect("one returned or completed attempt must own current control");
    let metadata = [first, second];
    let executing = &metadata[winner];
    let (batch, digest) = make_batch(&fixture.id, "takeover", [1.0, 0.0]);
    let token = executing
        .commit_slot(
            &fixture.id,
            returned[winner].as_ref().unwrap(),
            &batch,
            &digest,
            &[],
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(token.last_sequence, 1);
    let snapshot = executing.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(snapshot.wal.len(), 1);
    assert!(snapshot.wal[0].slot.is_some());
    let current_epoch = returned[winner].as_ref().unwrap().epoch;
    if returned[1 - winner]
        .as_ref()
        .is_some_and(|writer| writer.epoch < current_epoch)
    {
        let stale = returned[1 - winner].as_ref().unwrap();
        let (stale_batch, stale_digest) = make_batch(&fixture.id, "stale", [3.0, 4.0]);
        assert!(matches!(
            metadata[1 - winner]
                .commit_slot(&fixture.id, stale, &stale_batch, &stale_digest, &[])
                .await,
            Err(Error::Fenced)
        ));
        assert_eq!(executing.snapshot(&fixture.id).await.unwrap().cursor, 1);
    }
}

#[tokio::test]
async fn nearly_full_uncheckpointed_cut_preserves_the_incumbent_write() {
    let fixture = Fixture::new("nearly_full_uncheckpointed").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let initial = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    // Fill live membership, not merely the physical prefix. Rolled-up stale
    // fences do not make an otherwise empty cut full or require a checkpoint.
    for ordinal in 0..253u64 {
        let (batch, digest) = make_batch(
            &fixture.id,
            &format!("live-{ordinal}"),
            [ordinal as f32, 0.0],
        );
        let token = metadata
            .commit_slot(&fixture.id, &initial, &batch, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(token.first_sequence, ordinal + 1);
        assert_eq!(token.last_sequence, ordinal + 1);
    }
    let incumbent = fixture.slots();
    let writer = incumbent
        .claim_writer(&fixture.id, "incumbent")
        .await
        .unwrap();
    let before = incumbent.snapshot(&fixture.id).await.unwrap();
    assert_eq!(before.cursor, 253);
    assert_eq!(before.wal.len(), 253);
    assert_eq!(before.slot_cut.unwrap().terminal_slot, 256);
    assert!(before.manifest.is_none());

    // Leave the final immutable upload and lifecycle write uncertain. Existing
    // committed history must remain visible while a successor stays unadmitted.
    let (batch, digest) = make_batch(&fixture.id, "incumbent-data", [1.0, 0.0]);
    fixture.store.fail_path_put("/slot-control/", false);
    assert!(matches!(
        incumbent
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));
    let conditional = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let control_before = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap()
        .bytes;

    // Full live membership needs a checkpoint before allocating a writer. The
    // guard must return before probing either the late payload or its successor.
    let late = fixture.slots();
    let slot_257 = s3v_format::layout::slot_key(&fixture.id, 257).unwrap();
    fixture.store.fail_next_get_at(&slot_257);
    assert!(matches!(
        late.claim_writer(&fixture.id, "late-claim").await,
        Err(Error::Capacity(message)) if message.contains("checkpoint")
    ));
    assert_eq!(
        conditional
            .read(&fixture.id, "slot-control")
            .await
            .unwrap()
            .unwrap()
            .bytes,
        control_before
    );
    fixture.store.clear_read_faults();

    let reclaimed = incumbent
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reclaimed.first_sequence, 254);
    assert_eq!(reclaimed.last_sequence, 254);
    let snapshot = incumbent.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 254);
    assert_eq!(snapshot.wal.len(), 254);
    assert_eq!(snapshot.slot_cut.unwrap().terminal_slot, 257);
}

#[tokio::test]
async fn interrupted_takeovers_checkpoint_compaction_and_later_writes_converge() {
    let fixture = Fixture::new("interrupted_takeover_compaction").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let initial = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = make_batch(&fixture.id, "initial", [1.0, 0.0]);
    metadata
        .commit_slot(&fixture.id, &initial, &batch, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    let first_wal = metadata.snapshot(&fixture.id).await.unwrap().wal[0]
        .object
        .clone();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(s3search::storage::ObjectStoreBlob::new(
            fixture.store.clone(),
        )),
    )
    .with_vector_only_checkpoints(true);
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    engine
        .worker_tick(&principal, &fixture.id, "writer")
        .await
        .unwrap()
        .manifest
        .expect("one real vector must produce a checkpoint");
    let anchored = metadata
        .snapshot(&fixture.id)
        .await
        .unwrap()
        .slot_cut
        .expect("the committed initial cut is selected");

    // Each failed admission leaves some immutable observations. Publication of
    // a neutral page is required to observe more than one page beyond its base;
    // an unapplied Root fault must not create logical commit progress.
    for attempt in 0..252 {
        fixture
            .store
            .fail_path_put_after("/slot-control/", 1, false);
        let outcome = fixture
            .slots()
            .claim_writer(&fixture.id, &format!("interrupted-{attempt}"))
            .await;
        assert!(matches!(outcome, Err(Error::UnknownOutcome)));
        assert_eq!(fixture.store.consumed_faults(), attempt + 1);
        assert_eq!(
            metadata.snapshot(&fixture.id).await.unwrap().slot_cut,
            Some(anchored.clone())
        );
    }
    let completed = fixture.slots();
    completed
        .claim_writer(&fixture.id, "at-limit")
        .await
        .unwrap();
    let snapshot = completed.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(snapshot.slot_cut.unwrap().terminal_slot, 68);

    // Covered committed history can now be compacted. The checkpoint remains
    // the replay base, while its sparse cut admits a real successor write.
    let ticket = engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(ticket.objects.contains(&first_wal));
    let compacted = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(compacted.cursor, 1);
    assert_eq!(compacted.wal_floor, 1);
    assert!(compacted.wal.is_empty());
    assert_eq!(
        compacted
            .manifest
            .as_ref()
            .map(|manifest| manifest.indexed_through),
        Some(1)
    );

    let following = fixture.slots();
    let writer = following
        .claim_writer(&fixture.id, "after-compaction")
        .await
        .unwrap();
    let (batch, digest) = make_batch(&fixture.id, "after-compaction", [3.0, 4.0]);
    following
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    let snapshot = following.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_eq!(snapshot.slot_cut.unwrap().terminal_slot, 70);
    let retained = snapshot
        .wal
        .iter()
        .find(|entry| entry.request_id == "after-compaction")
        .expect("the later write must remain replayable");
    assert!(following.schema(&fixture.id).await.is_ok());
    let body = ObjectStoreBlob::new(fixture.store.clone())
        .get(&retained.object)
        .await
        .unwrap();
    let decoded = s3v_query::decode_wal_payload(&fixture.id, &schema(), retained, &body).unwrap();
    assert_eq!(decoded.request_id, "after-compaction");
}

#[tokio::test]
async fn multipage_takeover_revalidates_an_authoritative_empty_tail() {
    let fixture = Fixture::new("multipage_takeover").await;
    let initial = fixture.slots();
    initial.create_index(&fixture.id, &schema()).await.unwrap();
    initial.claim_writer(&fixture.id, "initial").await.unwrap();
    // Each interrupted execution establishes durable ownership and a physical
    // fence, but the second control write fails before its Root can publish.
    for attempt in 0..65 {
        fixture
            .store
            .fail_path_put_after("/slot-control/", 1, false);
        assert!(
            fixture
                .slots()
                .claim_writer(&fixture.id, &format!("interrupted-{attempt}"))
                .await
                .is_err()
        );
    }

    fixture
        .store
        .fail_next_get_at(&s3v_format::layout::slot_key(&fixture.id, 40).unwrap());
    assert!(
        fixture
            .slots()
            .claim_writer(&fixture.id, "mid-page-failure")
            .await
            .is_err()
    );
    // The failed read cannot become an authoritative empty tail.
    assert_eq!(initial.snapshot(&fixture.id).await.unwrap().cursor, 0);

    let completed = fixture.slots();
    fixture.store.reset_stats();
    let writer = completed
        .claim_writer(&fixture.id, "completed")
        .await
        .unwrap();
    assert!(writer.epoch >= 65);
    let reads = fixture.store.stats().get_calls;
    assert!(reads > 64, "discovery did not span one page: {reads}");
    assert!(reads <= 512, "unbounded completed discovery: {reads}");
    for _ in 0..3 {
        assert_eq!(completed.snapshot(&fixture.id).await.unwrap().cursor, 0);
        assert!(
            completed
                .snapshot(&fixture.id)
                .await
                .unwrap()
                .wal
                .is_empty()
        );
    }
}

#[tokio::test]
async fn same_owner_claims_never_adopt_another_private_attempt() {
    for attempt in 0..4 {
        let fixture = Fixture::new(&format!("same_owner_claim_{attempt}")).await;
        let first = fixture.slots();
        let second = fixture.slots();
        first.create_index(&fixture.id, &schema()).await.unwrap();
        let control_key = s3v_format::layout::coordination_context(
            &fixture.namespace,
            &fixture.id,
            s3v_format::layout::CoordinationKind::SlotControl,
        )
        .unwrap()
        .object_key;
        fixture
            .store
            .synchronize_control_reads(control_key.as_str().into());
        let (left, right) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(
                first.claim_writer(&fixture.id, "same-owner"),
                second.claim_writer(&fixture.id, "same-owner")
            )
        })
        .await
        .expect("same-owner claims must converge");
        let writers = [
            left.map_or_else(losing_claim_or_panic, Some),
            right.map_or_else(losing_claim_or_panic, Some),
        ];
        assert!(writers.iter().any(Option::is_some));
        if let (Some(left), Some(right)) = (&writers[0], &writers[1]) {
            assert_ne!(
                left.epoch, right.epoch,
                "different runtimes must never activate one private attempt"
            );
        }
        let (left_batch, left_digest) = make_batch(&fixture.id, "same-owner-left", [1.0, 0.0]);
        let (right_batch, right_digest) = make_batch(&fixture.id, "same-owner-right", [3.0, 4.0]);
        let left_metadata = first.clone();
        let right_metadata = second.clone();
        let left_call = async {
            match writers[0].as_ref() {
                Some(writer) => left_metadata
                    .commit_slot(&fixture.id, writer, &left_batch, &left_digest, &[])
                    .await
                    .map(|token| {
                        let token = token.expect("native slot adapter must return a receipt");
                        assert_eq!(token.first_sequence, token.last_sequence);
                        1u64
                    }),
                None => Ok(0),
            }
        };
        let right_call = async {
            match writers[1].as_ref() {
                Some(writer) => right_metadata
                    .commit_slot(&fixture.id, writer, &right_batch, &right_digest, &[])
                    .await
                    .map(|token| {
                        let token = token.expect("native slot adapter must return a receipt");
                        assert_eq!(token.first_sequence, token.last_sequence);
                        1u64
                    }),
                None => Ok(0),
            }
        };
        let (left_result, right_result) = tokio::join!(left_call, right_call);
        let mut committed = 0u64;
        for result in [left_result, right_result] {
            match result {
                Ok(count) => committed += count,
                Err(Error::Fenced) => {}
                Err(error) => {
                    panic!("distinct same-owner requests were not reconciled: {error}")
                }
            }
        }
        let snapshot = first.snapshot(&fixture.id).await.unwrap();
        assert_eq!(snapshot.cursor, committed);
        assert_eq!(snapshot.wal.len(), committed as usize);
    }
}

async fn physical_fence_header(fixture: &Fixture, ordinal: u64) -> s3v_proto::SlotHeader {
    let key = s3v_format::layout::slot_key(&fixture.id, ordinal).unwrap();
    let encoded = fixture
        .store
        .get(&object_store::path::Path::from(key.clone()))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let body = s3v_format::layout::decode_envelope(encoded).unwrap();
    let record = s3v_format::slot::decode_slot(&body, &fixture.id, &schema(), &key).unwrap();
    match record {
        s3v_proto::SlotRecord::Fence(fence) => fence.header,
        s3v_proto::SlotRecord::Data(_) => panic!("slot {ordinal} must remain an immutable fence"),
    }
}

#[tokio::test]
async fn long_interrupted_prefix_resumes_from_an_applied_neutral_page() {
    let fixture = Fixture::new("long_interrupted_prefix").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();

    // State model: durable physical observations are never rewritten; only the
    // selected Root cut advances discovery. Control faults leave that selected
    // checkpoint unchanged. Whenever the unselected prefix fills one page, a
    // failed neutral-page retry is followed by a clean multi-step claimant.
    let mut physical = 1u64; // the initial authenticating fence
    let mut neutral_retries = 0;
    let mut faults = 0;
    while physical < 324 {
        let selected = metadata
            .snapshot(&fixture.id)
            .await
            .unwrap()
            .slot_cut
            .unwrap();
        fixture
            .store
            .fail_path_put_after("/slot-control/", 1, false);
        let outcome = fixture
            .slots()
            .claim_writer(&fixture.id, &format!("interrupted-{physical}"))
            .await;
        assert!(matches!(outcome, Err(Error::UnknownOutcome)));
        faults += 1;
        assert_eq!(fixture.store.consumed_faults(), faults);
        let mut after = metadata
            .snapshot(&fixture.id)
            .await
            .unwrap()
            .slot_cut
            .unwrap();
        assert_eq!(after, selected, "an unapplied Root fault changed progress");
        let needs_neutral_page = physical - selected.terminal_slot == 64;
        if needs_neutral_page {
            neutral_retries += 1;
        } else {
            // The immutable fence succeeded; its qualifying Root did not.
            physical += 1;
        }
        if needs_neutral_page {
            let writer = fixture
                .slots()
                .claim_writer(&fixture.id, "page-advance")
                .await
                .unwrap();
            assert!(writer.epoch > selected.terminal_slot);
            physical += 1;
            after = metadata
                .snapshot(&fixture.id)
                .await
                .unwrap()
                .slot_cut
                .unwrap();
            assert_eq!(after.terminal_slot, physical);
        }
        assert!(
            (0..=64).contains(&(physical - after.terminal_slot)),
            "discovery gap regressed: physical={physical}, before={}, after={}",
            selected.terminal_slot,
            after.terminal_slot
        );
    }
    assert_eq!(neutral_retries, 4);

    // Lose a genuinely applied page's response and its next reconciliation
    // read. The fresh runtime must recover that exact selected page, not infer
    // authority from the public owner or resume from the original prefix.
    fixture
        .store
        .lose_path_put_response_after("/slot-control/", 1);
    let neutral = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(neutral.cursor, 0);
    assert_eq!(neutral.slot_cut.unwrap().terminal_slot, 260);
    let outcome = fixture
        .slots()
        .claim_writer(&fixture.id, "lost-neutral-page")
        .await;
    assert!(
        matches!(outcome, Err(Error::UnknownOutcome)),
        "lost neutral page returned {outcome:?}"
    );
    // The conditional write reconciliation consumes the injected read failure.
    // Prove selection advanced despite the caller's UnknownOutcome; a later
    // claim must still establish a new private attempt.
    assert!(fixture.store.stats().applied_faults >= 1);
    let checkpoint = fixture.slots().snapshot(&fixture.id).await.unwrap();
    assert!(checkpoint.wal.is_empty());
    assert_eq!(checkpoint.cursor, 0);
    assert_eq!(checkpoint.slot_cut.unwrap().terminal_slot, 324);

    let early_fence = physical_fence_header(&fixture, 320).await;
    let resumed = fixture.slots();
    fixture.store.reset_stats();
    let writer = resumed
        .claim_writer(&fixture.id, "resumed-from-page")
        .await
        .unwrap();
    assert!(writer.epoch > early_fence.epoch);
    let discovery = fixture.store.stats();
    assert_eq!(
        discovery.slot_get_calls, 4,
        "the only new physical slot must be observed, created and read back"
    );
    assert_eq!(discovery.put_calls, 5);
    assert_eq!(discovery.overwrites, 0);
    assert!(
        discovery.get_calls < 128,
        "recovery must not rescan the long physical prefix: {discovery:?}"
    );
    let current = resumed.snapshot(&fixture.id).await.unwrap();
    assert!(current.wal.is_empty());
    assert_eq!(current.cursor, 0);
    assert_eq!(current.slot_cut.unwrap().terminal_slot, 325);

    let (batch, digest) = make_batch(&fixture.id, "resumed-request", [1.0, 0.0]);
    let token = resumed
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(token.first_sequence, 1);
    assert_eq!(token.last_sequence, 1);
    let fresh = fixture.slots();
    assert_eq!(
        fresh
            .lookup_request(&fixture.id, "resumed-request", &digest)
            .await
            .unwrap()
            .expect("the exact sealed request has a durable receipt"),
        token
    );
    let snapshot = fresh.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    assert_eq!(snapshot.wal.len(), 1);
    assert_eq!(snapshot.slot_cut.unwrap().terminal_slot, 326);
    let body = ObjectStoreBlob::new(fixture.store.clone())
        .get(&snapshot.wal[0].object)
        .await
        .unwrap();
    let decoded =
        s3v_query::decode_wal_payload(&fixture.id, &schema(), &snapshot.wal[0], &body).unwrap();
    assert_eq!(decoded.request_id, "resumed-request");
}
