use crate::support::object_coordinator::{Fixture, TestStore, schema};
use object_store::ObjectStoreExt as _;
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::Metadata,
    model::{Document, IndexId, Mutation, WalBatch},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::Arc;

fn batch(id: &IndexId) -> (WalBatch, String) {
    batch_request(id, "recovery-request")
}

fn batch_request(id: &IndexId, request_id: &str) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        request_id,
        vec![Mutation::Upsert {
            document: Document {
                key: "near".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    )
    .unwrap()
    .into_parts();
    (batch, digest)
}

const MEMBER_A: &str = "9380e69b-4bfd-49fe-8d84-c57db698444b";
const MEMBER_B: &str = "5244e520-ae4d-4554-89fa-74ea2ae73f11";
const MEMBER_C: &str = "50eb659a-ebb7-4a39-8b24-3bee2b2ad67e";

fn group_member(id: &IndexId, request_id: &str, keys: &[&str]) -> (WalBatch, String) {
    let mutations = keys
        .iter()
        .enumerate()
        .map(|(offset, key)| Mutation::Upsert {
            document: Document {
                key: (*key).into(),
                vector: vec![1.0, offset as f32],
                metadata: Default::default(),
                text: None,
            },
        })
        .collect();
    let (batch, _, digest) = s3v_ingest::prepare_batch(id, &schema(), request_id, mutations)
        .unwrap()
        .into_parts();
    (batch, digest)
}

fn group_batch(id: &IndexId, members: &[&WalBatch], paired: bool) -> (WalBatch, String) {
    let group_id = if paired {
        format!(
            "g1_{}_{}_{}_{}",
            members[0].request_id,
            members[0].mutations.len(),
            members[1].request_id,
            members[1].mutations.len(),
        )
    } else {
        s3v_commit::encode_queued_group_id(
            members
                .iter()
                .map(|batch| (batch.request_id.as_str(), batch.mutations.len())),
        )
        .unwrap()
    };
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        &group_id,
        members
            .iter()
            .flat_map(|batch| batch.mutations.iter().cloned())
            .collect(),
    )
    .unwrap()
    .into_parts();
    (batch, digest)
}

fn assert_unknown_group_outcome(result: s3v_commit::Result<s3v_proto::CommitToken>) {
    use s3v_commit::CommitError;
    assert!(
        matches!(
            result,
            Err(CommitError::UnknownOutcome
                | CommitError::Object(s3v_objstore::Error::UnknownOutcome))
        ),
        "unexpected group outcome: {result:?}"
    );
}

#[tokio::test]
async fn grouped_members_replay_after_lost_root_response_and_compaction() {
    for paired in [false, true] {
        let fixture = Fixture::new("grouped_lost_root").await;
        let original =
            s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                .unwrap();
        original.create_index(&fixture.id, &schema()).await.unwrap();
        let writer = original
            .claim_writer(&fixture.id, "original")
            .await
            .unwrap();
        let (a, digest_a) = group_member(&fixture.id, MEMBER_A, &["a", "a-next"]);
        let (b, digest_b) = group_member(&fixture.id, MEMBER_B, &["b"]);
        let (group, digest) = group_batch(&fixture.id, &[&a, &b], paired);
        fixture.store.uncertain_path_put("/slot-control/");
        assert_unknown_group_outcome(
            original
                .commit_slot(&fixture.id, &writer, &group, &digest)
                .await,
        );
        assert!(matches!(
            request_record(&fixture, &group.request_id).await.decision,
            s3v_proto::RequestDecision::Committing { .. }
        ));
        drop(original);

        let replacement =
            s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                .unwrap();
        assert_eq!(
            replacement
                .lookup_request_receipt(&fixture.id, MEMBER_A)
                .await
                .unwrap(),
            Some(s3v_proto::CommitToken {
                first_sequence: 1,
                last_sequence: 2,
            })
        );
        assert!(matches!(
            request_record(&fixture, &group.request_id).await.decision,
            s3v_proto::RequestDecision::Committing { .. }
        ));
        let writer = replacement
            .claim_writer(&fixture.id, "replacement")
            .await
            .unwrap();
        let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
        let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
        let engine = Engine::new(fixture.slots(), blobs).with_vector_only_checkpoints(true);
        for compacted in [false, true] {
            if compacted {
                engine
                    .worker_tick(&principal, &fixture.id, "checkpoint")
                    .await
                    .unwrap();
                engine
                    .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
                    .await
                    .unwrap();
                assert!(!has_request(
                    &selected_members(&fixture).await,
                    &group.request_id
                ));
            }
            for (member, digest, (first_sequence, last_sequence)) in
                [(&a, &digest_a, (1, 2)), (&b, &digest_b, (3, 3))]
            {
                let expected = s3v_proto::CommitToken {
                    first_sequence,
                    last_sequence,
                };
                assert_eq!(
                    replacement
                        .lookup_request_receipt(&fixture.id, &member.request_id)
                        .await
                        .unwrap(),
                    Some(expected.clone())
                );
                assert_eq!(
                    replacement
                        .commit_slot(&fixture.id, &writer, member, digest)
                        .await
                        .unwrap(),
                    expected
                );
            }
            assert_eq!(replacement.snapshot(&fixture.id).await.unwrap().cursor, 3);
        }
        let conflicting_digest = "f".repeat(64);
        assert!(matches!(
            replacement
                .lookup_request(&fixture.id, MEMBER_A, &conflicting_digest)
                .await,
            Err(s3v_commit::CommitError::IdempotencyConflict)
        ));
    }
}

#[tokio::test]
async fn eight_member_publication_recovers_after_lost_root_response() {
    let fixture = Fixture::new("wide_lost_root").await;
    let open = || {
        s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap()
    };
    let original = open();
    original.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = original
        .claim_writer(&fixture.id, "original")
        .await
        .unwrap();
    let members: Vec<_> = (1..=8u128)
        .map(|n| {
            group_member(
                &fixture.id,
                &uuid::Uuid::from_u128(n).to_string(),
                &[&format!("wide-{n}")],
            )
        })
        .collect();
    let batches: Vec<_> = members.iter().map(|(b, _)| b).collect();
    let (group, digest) = group_batch(&fixture.id, &batches, false);
    fixture.store.uncertain_path_put("/slot-control/");
    assert_unknown_group_outcome(
        original
            .commit_slot(&fixture.id, &writer, &group, &digest)
            .await,
    );
    drop(original);
    let next = open();
    let writer = next.claim_writer(&fixture.id, "replacement").await.unwrap();
    for (n, (member, digest)) in members.iter().enumerate() {
        let expected = s3v_proto::CommitToken {
            first_sequence: n as u64 + 1,
            last_sequence: n as u64 + 1,
        };
        assert_eq!(
            next.lookup_request_receipt(&fixture.id, &member.request_id)
                .await
                .unwrap(),
            Some(expected.clone())
        );
        assert_eq!(
            next.commit_slot(&fixture.id, &writer, member, digest)
                .await
                .unwrap(),
            expected
        );
    }
    assert_eq!(next.snapshot(&fixture.id).await.unwrap().cursor, 8);
}

#[tokio::test]
async fn grouped_publications_reserve_members_with_two_conditional_permits() {
    use s3v_objstore::ConditionalOperationBudget;
    use std::time::Duration;
    use tokio::sync::Semaphore;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    for width in [2, 4, 8] {
        let store = Arc::new(TestStore::new().with_io_delay(Duration::from_millis(1)));
        let budget =
            ConditionalOperationBudget::from_shared_operations(Arc::new(Semaphore::new(2)));
        let open = || {
            s3v_commit::ObjectMetadata::new(store.clone(), "grouped_small_budget", None)
                .unwrap()
                .with_shared_conditional_budget(&budget)
        };
        let original = open();
        original.create_index(&id, &schema()).await.unwrap();
        let writer = original.claim_writer(&id, "writer").await.unwrap();
        let members: Vec<_> = (1..=width)
            .map(|member| {
                group_member(
                    &id,
                    &uuid::Uuid::from_u128(member).to_string(),
                    &[&format!("key-{member}")],
                )
            })
            .collect();
        let batches: Vec<_> = members.iter().map(|(batch, _)| batch).collect();
        let (group, digest) = group_batch(&id, &batches, width == 2);
        assert_eq!(
            original
                .commit_slot(&id, &writer, &group, &digest)
                .await
                .unwrap(),
            s3v_proto::CommitToken {
                first_sequence: 1,
                last_sequence: width as u64,
            },
        );
        drop(original);

        let reopened = open();
        let snapshot = reopened.snapshot(&id).await.unwrap();
        assert_eq!(snapshot.cursor, width as u64);
        assert_eq!(snapshot.wal.len(), 1);
        assert_eq!(snapshot.wal[0].request_id, group.request_id);
        for (position, (member, digest)) in members.iter().enumerate() {
            let sequence = position as u64 + 1;
            assert_eq!(
                reopened
                    .lookup_request(&id, &member.request_id, digest)
                    .await
                    .unwrap(),
                Some(s3v_proto::CommitToken {
                    first_sequence: sequence,
                    last_sequence: sequence,
                }),
            );
        }
    }
}

#[tokio::test]
async fn grouped_member_ranges_survive_an_independent_ciphertext_copy() {
    use futures::TryStreamExt;
    use object_store::{ObjectStore, memory::InMemory};
    use s3search::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};

    let id = IndexId {
        tenant: "copy-tenant".into(),
        index: "copy-index".into(),
    };
    let namespace = "grouped_copy";
    let open_codec = || {
        Arc::new(EnvelopeCodec::new(Arc::new(
            LocalKeyManager::new(
                id.tenant.clone(),
                "retained".into(),
                SecretKey::new([17; 32]),
            )
            .unwrap(),
        )))
    };
    let source = Arc::new(InMemory::new());
    let destination = Arc::new(InMemory::new());
    let native =
        s3v_commit::ObjectMetadata::new(source.clone(), namespace, Some(open_codec())).unwrap();
    native.create_index(&id, &schema()).await.unwrap();
    let writer = native.claim_writer(&id, "api").await.unwrap();
    let (a, digest_a) = group_member(&id, MEMBER_A, &["a", "b"]);
    let (b, digest_b) = group_member(&id, MEMBER_B, &["c"]);
    let (group, digest) = group_batch(&id, &[&a, &b], false);
    native
        .commit_slot(&id, &writer, &group, &digest)
        .await
        .unwrap();
    let mut before = Vec::new();
    for (member, digest, expected_range) in [(&a, digest_a, (1, 2)), (&b, digest_b, (3, 3))] {
        let token = native
            .lookup_request_receipt(&id, &member.request_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!((token.first_sequence, token.last_sequence), expected_range);
        before.push((member, digest, token));
    }
    drop(native);

    // Only stored bytes cross the boundary. The restored runtime constructs
    // fresh clients and an independent codec using the retained tenant key.
    let inventory: Vec<_> = source.list(None).try_collect().await.unwrap();
    let mut member_objects = Vec::new();
    for entry in inventory {
        let bytes = source
            .get(&entry.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        destination
            .put(&entry.location, bytes.into())
            .await
            .unwrap();
        if entry.location.as_ref().contains("/request-members/") {
            member_objects.push(entry.location);
        }
    }
    assert_eq!(member_objects.len(), before.len());
    drop(source);

    let restored =
        s3v_commit::ObjectMetadata::new(destination.clone(), namespace, Some(open_codec()))
            .unwrap();
    let writer = restored.claim_writer(&id, "api").await.unwrap();
    for (member, digest, expected) in &before {
        assert_eq!(
            restored
                .lookup_request_receipt(&id, &member.request_id)
                .await
                .unwrap()
                .as_ref(),
            Some(expected)
        );
        assert_eq!(
            restored
                .commit_slot(&id, &writer, member, digest)
                .await
                .unwrap(),
            *expected
        );
    }
    assert_eq!(restored.snapshot(&id).await.unwrap().cursor, 3);
    let codec = open_codec();
    let reader = Engine::new(
        Arc::new(
            s3search::metadata::object::ObjectMetadata::new(
                destination.clone(),
                namespace,
                Some(codec.clone()),
            )
            .unwrap(),
        ),
        Arc::new(ObjectStoreBlob::new(destination.clone()).with_encryption(codec)),
    );
    let view = reader
        .read(&Principal::local(id.tenant.clone()).unwrap(), &id)
        .await
        .unwrap();
    assert_eq!(view.cursor, 3);
    assert_eq!(view.records.len(), 3);
    for (key, sequence, vector) in [
        ("a", 1, [1.0, 0.0]),
        ("b", 2, [1.0, 1.0]),
        ("c", 3, [1.0, 0.0]),
    ] {
        assert_eq!(view.records[key].sequence, sequence);
        assert_eq!(view.records[key].document.vector, vector);
    }
    // An archive containing only physical receipts can retain the grouped
    // write but cannot resolve the original member IDs.
    for location in member_objects {
        destination.delete(&location).await.unwrap();
    }
    assert!(
        restored
            .lookup_request_receipt(&id, &group.request_id)
            .await
            .unwrap()
            .is_some()
    );
    for (member, _, _) in before {
        assert_eq!(
            restored
                .lookup_request_receipt(&id, &member.request_id)
                .await
                .unwrap(),
            None
        );
    }
}

#[tokio::test]
async fn partial_member_reservation_cannot_publish_and_replacement_can_regroup() {
    let fixture = Fixture::new("grouped_partial_reservation").await;
    let native = || {
        s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap()
    };
    let original = native();
    original.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = original
        .claim_writer(&fixture.id, "original")
        .await
        .unwrap();
    let (a, _) = group_member(&fixture.id, MEMBER_A, &["a", "a-next"]);
    let (b, digest_b) = group_member(&fixture.id, MEMBER_B, &["b"]);
    let (c, _) = group_member(&fixture.id, MEMBER_C, &["c"]);
    let (group, digest) = group_batch(&fixture.id, &[&a, &b], false);
    let locator = |request_id| {
        s3v_format::layout::request_member_context(&fixture.namespace, &fixture.id, request_id)
            .unwrap()
    };
    fixture
        .store
        .fail_path_put(&locator(MEMBER_B).object_key, false);
    use s3v_objstore::provider_timing::{PublicationStage, publication_scope};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static UNKNOWN_LOCATORS: AtomicUsize = AtomicUsize::new(0);
    let result = publication_scope(
        true,
        &group.request_id,
        Some(|event| {
            UNKNOWN_LOCATORS.store(
                event
                    .stages
                    .iter()
                    .filter(|step| {
                        step.stage == PublicationStage::MemberLocatorWrite
                            && step.outcome == "unknown"
                    })
                    .count(),
                Ordering::Relaxed,
            );
        }),
        Box::pin(original.commit_slot(&fixture.id, &writer, &group, &digest)),
    )
    .await;
    assert!(result.is_err());
    assert_eq!(UNKNOWN_LOCATORS.load(Ordering::Relaxed), 1);
    assert!(
        conditional(&fixture)
            .read_context(&locator(MEMBER_A))
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        conditional(&fixture)
            .read_context(&locator(MEMBER_B))
            .await
            .unwrap()
            .is_none()
    );
    drop(original);

    let replacement = native();
    let writer = replacement
        .claim_writer(&fixture.id, "replacement")
        .await
        .unwrap();
    for member in [MEMBER_A, MEMBER_B] {
        assert_eq!(
            replacement
                .lookup_request_receipt(&fixture.id, member)
                .await
                .unwrap(),
            None
        );
    }
    assert_eq!(replacement.snapshot(&fixture.id).await.unwrap().cursor, 0);
    let (regrouped, digest_regrouped) = group_batch(&fixture.id, &[&c, &a], false);
    let token = replacement
        .commit_slot(&fixture.id, &writer, &regrouped, &digest_regrouped)
        .await
        .unwrap();
    assert_eq!((token.first_sequence, token.last_sequence), (1, 3));
    let replay = replacement
        .lookup_request_receipt(&fixture.id, MEMBER_A)
        .await
        .unwrap()
        .unwrap();
    assert_eq!((replay.first_sequence, replay.last_sequence), (2, 3));
    assert_eq!(
        replacement
            .commit_slot(&fixture.id, &writer, &b, &digest_b)
            .await
            .unwrap()
            .last_sequence,
        4
    );
    assert!(matches!(
        replacement
            .commit_slot(&fixture.id, &writer, &group, &digest)
            .await,
        Err(s3v_commit::CommitError::IdempotencyConflict)
    ));
    assert_eq!(replacement.snapshot(&fixture.id).await.unwrap().cursor, 4);
}

#[tokio::test]
async fn replacement_excludes_unselected_group_before_accepting_member_replays() {
    let fixture = Fixture::new("grouped_unselected_root").await;
    let native = || {
        s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap()
    };
    let original = native();
    original.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = original
        .claim_writer(&fixture.id, "original")
        .await
        .unwrap();
    let (a, digest_a) = group_member(&fixture.id, MEMBER_A, &["a", "a-next"]);
    let (b, digest_b) = group_member(&fixture.id, MEMBER_B, &["b"]);
    let (group, digest) = group_batch(&fixture.id, &[&a, &b], false);
    fixture.store.fail_path_put("/slot-control/", false);
    assert_unknown_group_outcome(
        original
            .commit_slot(&fixture.id, &writer, &group, &digest)
            .await,
    );
    assert!(matches!(
        request_record(&fixture, &group.request_id).await.decision,
        s3v_proto::RequestDecision::Committing { .. }
    ));

    let replacement = native();
    let successor = replacement
        .claim_writer(&fixture.id, "replacement")
        .await
        .unwrap();
    assert!(matches!(
        original
            .commit_slot(&fixture.id, &writer, &group, &digest)
            .await,
        Err(s3v_commit::CommitError::Fenced)
    ));
    for member in [MEMBER_A, MEMBER_B] {
        assert_eq!(
            replacement
                .lookup_request_receipt(&fixture.id, member)
                .await
                .unwrap(),
            None
        );
    }
    assert_eq!(replacement.snapshot(&fixture.id).await.unwrap().cursor, 0);

    let token_b = replacement
        .commit_slot(&fixture.id, &successor, &b, &digest_b)
        .await
        .unwrap();
    assert_eq!((token_b.first_sequence, token_b.last_sequence), (1, 1));
    let token_a = replacement
        .commit_slot(&fixture.id, &successor, &a, &digest_a)
        .await
        .unwrap();
    assert_eq!((token_a.first_sequence, token_a.last_sequence), (2, 3));
    let snapshot = replacement.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 3);
    let mut wal = snapshot.wal.iter();
    for (batch, token) in [(&b, &token_b), (&a, &token_a)] {
        let entry = wal.next().unwrap();
        assert_eq!(&entry.token, token);
        let slot = ObjectStoreBlob::new(fixture.store.clone())
            .get(&entry.object)
            .await
            .unwrap();
        let decoded =
            s3v_format::slot::decode_slot(&slot, &fixture.id, &schema(), &entry.object.key)
                .unwrap();
        let s3v_proto::SlotRecord::Data(data) = decoded else {
            panic!("WAL entry must reference data");
        };
        assert_eq!(&data.batch, batch);
    }
    assert!(wal.next().is_none());
}

fn conditional(fixture: &Fixture) -> s3v_objstore::ConditionalState {
    s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap()
}

async fn request_record(fixture: &Fixture, request_id: &str) -> s3v_proto::RequestRecord {
    let prior = conditional(fixture)
        .read_request(&fixture.id, request_id)
        .await
        .unwrap()
        .expect("the interrupted request record must be retained");
    let key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        request_id,
    )
    .unwrap()
    .object_key;
    s3v_format::slot::decode_request(
        &prior.bytes,
        &fixture.namespace,
        &fixture.id,
        &schema(),
        &key,
    )
    .unwrap()
}

async fn selected_cut_with_frontier(
    fixture: &Fixture,
) -> (s3v_proto::SealedCut, s3v_proto::SlotFrontier) {
    let metadata = fixture.slots();
    let selected = metadata
        .snapshot(&fixture.id)
        .await
        .unwrap()
        .slot_cut
        .unwrap();
    let body = ObjectStoreBlob::new(fixture.store.clone())
        .get(&selected.object)
        .await
        .unwrap();
    let cut = s3v_format::control::decode_cut(&body, &fixture.id, &schema(), &selected.object.key)
        .unwrap();
    let frontier = s3v_format::control::validate_cut(&cut, &fixture.id, &schema()).unwrap();
    (cut, frontier)
}

async fn selected_members(fixture: &Fixture) -> Vec<s3v_proto::CutMember> {
    s3v_format::control::cut_members(&selected_cut_with_frontier(fixture).await.0).to_vec()
}

fn has_request(members: &[s3v_proto::CutMember], request_id: &str) -> bool {
    members.iter().any(|member| {
        matches!(member, s3v_proto::CutMember::Data { plan, .. }
            if plan.request_id == request_id)
    })
}

#[tokio::test]
async fn discovery_resumes_after_accepted_data_at_the_empty_endpoint() {
    let fixture = Fixture::new("resumed_empty_endpoint").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id);
    let terminal = metadata
        .snapshot(&fixture.id)
        .await
        .unwrap()
        .slot_cut
        .unwrap()
        .terminal_slot;
    fixture.store.fail_path_put("slot-cuts/", false);
    let interrupted = metadata
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await;
    assert!(
        matches!(interrupted, Err(Error::UnknownOutcome)),
        "unexpected interrupted result: {interrupted:?}"
    );
    assert!(matches!(
        request_record(&fixture, &batch.request_id).await.decision,
        s3v_proto::RequestDecision::Planned { .. }
    ));

    // Fail the exclusive-empty-endpoint read during Claim after discovering the
    // unselected Data slot at terminal + 1 so DiscoveryCursor is cached at endpoint.
    let endpoint = terminal + 2;
    fixture
        .store
        .fail_next_get_at(&s3v_format::layout::slot_key(&fixture.id, endpoint).unwrap());
    assert!(
        metadata
            .claim_writer(&fixture.id, "takeover")
            .await
            .is_err()
    );
    assert!(metadata.snapshot(&fixture.id).await.unwrap().wal.is_empty());

    fixture.store.reset_stats();
    let replacement = metadata
        .claim_writer(&fixture.id, "takeover")
        .await
        .unwrap();
    assert!(
        fixture.store.stats().get_calls <= 64,
        "{:?}",
        fixture.store.stats()
    );
    let token = metadata
        .commit_slot(&fixture.id, &replacement, &batch, &digest, &[])
        .await
        .unwrap()
        .expect("slot-backed metadata");
    assert_eq!(token.last_sequence, 1);
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.wal.len(), 1);
    assert_eq!(snapshot.wal[0].token, token);
}

#[tokio::test]
async fn capacity_before_slot_creation_stays_backpressure() {
    let fixture = Fixture::new("append_preflight_capacity").await;
    let resources = Arc::new(tokio::sync::Semaphore::new(1));
    let budget =
        s3v_objstore::ConditionalOperationBudget::from_shared_operations(resources.clone());
    let metadata = s3search::metadata::object::ObjectMetadata::new(
        fixture.store.clone(),
        &fixture.namespace,
        None,
    )
    .unwrap()
    .with_shared_conditional_budget(&budget);
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id);
    let permit = resources.try_acquire().unwrap();
    assert!(matches!(
        metadata.commit_slot(&fixture.id, &writer, &batch, &digest, &[]).await,
        Err(Error::Capacity(reason)) if reason == "object coordination operations"
    ));
    drop(permit);
    assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 0);
    assert!(
        conditional(&fixture)
            .read_request(&fixture.id, &batch.request_id)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn four_member_visibility_before_and_after_the_next_append() {
    enum Fault {
        Locator,
        BeforeSelection,
        AfterSelection,
    }
    for fault in [
        Fault::Locator,
        Fault::BeforeSelection,
        Fault::AfterSelection,
    ] {
        let fixture = Fixture::new("four_member_visibility").await;
        let id = &fixture.id;
        let native =
            s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
                .unwrap();
        native.create_index(id, &schema()).await.unwrap();
        let writer = native.claim_writer(id, "owner").await.unwrap();
        let reader = Engine::new(
            fixture.slots(),
            Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
        );
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let members: Vec<_> = [
            MEMBER_A,
            MEMBER_B,
            MEMBER_C,
            "be7443e6-2af4-4467-8590-f9f7fee051f1",
        ]
        .iter()
        .enumerate()
        .map(|(i, uuid)| {
            let keys: Vec<_> = (0..4).map(|k| format!("member-{i}-{k}")).collect();
            group_member(
                id,
                uuid,
                &keys.iter().map(String::as_str).collect::<Vec<_>>(),
            )
        })
        .collect();
        let (group, digest) = group_batch(
            id,
            &members.iter().map(|(m, _)| m).collect::<Vec<_>>(),
            false,
        );
        fixture.store.reset_stats();
        match fault {
            Fault::Locator => {
                let locator =
                    s3v_format::layout::request_member_context(&fixture.namespace, id, MEMBER_B)
                        .unwrap();
                fixture.store.fail_path_put(&locator.object_key, false);
            }
            Fault::BeforeSelection => fixture
                .store
                .reject_conditional_puts_at("/slot-control/", 8),
            Fault::AfterSelection => fixture.store.uncertain_path_put("/slot-control/"),
        }
        assert_unknown_group_outcome(native.commit_slot(id, &writer, &group, &digest).await);
        match fault {
            Fault::BeforeSelection => assert_eq!(fixture.store.stats().conditional_rejections, 8),
            _ => assert_eq!(fixture.store.consumed_faults(), 1),
        }

        // Independently observe data and read-only receipts before advancement,
        // after an unrelated append in the same tenure, and after exact retry.
        let (unrelated, other_digest) = batch_request(id, "unrelated");
        let mut offset = 0;
        for phase in 0..3 {
            if phase == 1 {
                let other = native
                    .commit_slot(id, &writer, &unrelated, &other_digest)
                    .await
                    .unwrap();
                assert_eq!(
                    other.first_sequence,
                    if matches!(fault, Fault::Locator) {
                        1
                    } else {
                        17
                    }
                );
            }
            if phase == 2 {
                offset = u64::from(matches!(fault, Fault::Locator));
                let token = native
                    .commit_slot(id, &writer, &group, &digest)
                    .await
                    .unwrap();
                assert_eq!(
                    (token.first_sequence, token.last_sequence),
                    (offset + 1, offset + 16)
                );
            }
            let visible = match fault {
                Fault::Locator => phase == 2,
                Fault::BeforeSelection => phase >= 1,
                Fault::AfterSelection => true,
            };
            let observed = reader.read(&principal, id).await.unwrap();
            assert_eq!(
                observed.cursor,
                16 * u64::from(visible) + u64::from(phase >= 1)
            );
            for (i, (member, _)) in members.iter().enumerate() {
                let first = offset + 4 * i as u64 + 1;
                let receipt = native
                    .lookup_request_receipt(id, &member.request_id)
                    .await
                    .unwrap();
                assert_eq!(
                    receipt.map(|r| (r.first_sequence, r.last_sequence)),
                    visible.then_some((first, first + 3))
                );
                for (k, mutation) in member.mutations.iter().enumerate() {
                    let Mutation::Upsert { document } = mutation else {
                        unreachable!()
                    };
                    assert_eq!(
                        observed
                            .records
                            .get(&document.key)
                            .map(|r| (&r.document, r.sequence)),
                        visible.then_some((document, first + k as u64))
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn contended_root_leaves_an_unknown_write_that_the_next_append_can_finish() {
    let fixture = Fixture::new("contended_append").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (first, digest) = batch(&fixture.id);
    fixture.store.reset_stats();
    fixture
        .store
        .reject_conditional_puts_at("/slot-control/", 8);
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &first, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));
    assert_eq!(fixture.store.stats().conditional_rejections, 8);
    assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 0);
    assert_eq!(
        metadata
            .lookup_request(&fixture.id, &first.request_id, &digest)
            .await
            .unwrap(),
        None
    );

    let (next, next_digest) = batch_request(&fixture.id, "next-request");
    let token = metadata
        .commit_slot(&fixture.id, &writer, &next, &next_digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(token.first_sequence, 2);
    let original = metadata
        .commit_slot(&fixture.id, &writer, &first, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(original.last_sequence, 1);
    assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 2);
}

#[tokio::test]
async fn superseded_planned_slot_retries_within_the_same_writer_tenure() {
    for compacted in [false, true] {
        let fixture = Fixture::new("superseded_planned_slot").await;
        let metadata = fixture.slots();
        metadata.create_index(&fixture.id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
        let (first, digest) = batch(&fixture.id);
        fixture.store.fail_path_put("/wal/slots/", false);
        assert!(matches!(
            metadata
                .commit_slot(&fixture.id, &writer, &first, &digest, &[])
                .await,
            Err(Error::UnknownOutcome)
        ));
        let reserved = request_record(&fixture, &first.request_id).await;
        assert!(matches!(
            reserved.decision,
            s3v_proto::RequestDecision::Planned { .. }
        ));
        let key = s3v_format::layout::slot_key(&fixture.id, reserved.plan().header.slot).unwrap();
        assert!(matches!(
            fixture
                .store
                .get(&object_store::path::Path::from(key))
                .await,
            Err(object_store::Error::NotFound { .. })
        ));

        let (next, next_digest) = batch_request(&fixture.id, "next-request");
        let token = metadata
            .commit_slot(&fixture.id, &writer, &next, &next_digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(token.first_sequence, reserved.plan().token.first_sequence);
        assert_eq!(
            request_record(&fixture, &next.request_id)
                .await
                .plan()
                .header
                .slot,
            reserved.plan().header.slot
        );
        if compacted {
            let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
            let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
            let engine = Engine::new(metadata.clone(), blobs).with_vector_only_checkpoints(true);
            engine
                .worker_tick(&principal, &fixture.id, "checkpoint")
                .await
                .unwrap();
            engine
                .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
                .await
                .unwrap();
            assert!(!has_request(
                &selected_members(&fixture).await,
                &next.request_id
            ));
        }

        let replay = metadata
            .commit_slot(&fixture.id, &writer, &first, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(replay.first_sequence, token.last_sequence + 1);
        assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 2);
        let committed = request_record(&fixture, &first.request_id).await;
        assert!(committed.plan().header.slot > reserved.plan().header.slot);
        assert_eq!(
            committed.plan().header.attempt_id,
            reserved.plan().header.attempt_id
        );
        assert_eq!(
            metadata
                .lookup_request(&fixture.id, &first.request_id, &digest)
                .await
                .unwrap(),
            Some(replay)
        );
    }
}

#[tokio::test]
async fn selected_write_acknowledges_after_reconciling_a_terminal_receipt_fault() {
    for accepted in [false, true] {
        let fixture = Fixture::new("selected_receipt_fault").await;
        let metadata = fixture.slots();
        metadata.create_index(&fixture.id, &schema()).await.unwrap();
        let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
        let (batch, digest) = batch(&fixture.id);
        if accepted {
            fixture.store.lose_path_put_response_after("/requests/", 2);
        } else {
            fixture.store.fail_path_put_after("/requests/", 2, false);
        }
        let token = metadata
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fixture.store.consumed_faults(), 1);
        assert_eq!(token.last_sequence, 1);
        assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 1);
        assert!(matches!(
            request_record(&fixture, &batch.request_id).await.decision,
            s3v_proto::RequestDecision::Committed { .. }
        ));
        assert_eq!(
            metadata
                .lookup_request(&fixture.id, &batch.request_id, &digest)
                .await
                .unwrap(),
            Some(token)
        );
    }
}

#[tokio::test]
async fn terminal_receipt_refreshes_a_stale_reader_during_owner_replacement() {
    use std::sync::Arc;
    use std::time::Duration;

    use s3search::engine::{Engine, Principal};
    use s3search::model::{Mutation, VersionedDocument};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use s3v_proto::RequestDecision;

    tokio::time::timeout(Duration::from_secs(15), async {
        let fixture = Fixture::new("stale_receipt_owner_replacement").await;
        let id = &fixture.id;
        let metadata = fixture.slots();
        metadata.create_index(id, &schema()).await.unwrap();
        let original_owner = metadata.claim_writer(id, "original").await.unwrap();
        let (batch, digest) = batch_request(id, "before-owner-loss");
        let expected = batch
            .mutations
            .iter()
            .enumerate()
            .map(|(ordinal, mutation)| match mutation {
                Mutation::Upsert { document } => (
                    document.key.clone(),
                    VersionedDocument {
                        sequence: ordinal as u64 + 1,
                        document: document.clone(),
                    },
                ),
                _ => panic!("the exact-scenario batch must contain only upserts"),
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let open_engine = || {
            Engine::new(
                fixture.slots(),
                Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
            )
        };

        // Keep this reader's loaded Root at cursor zero, before the request
        // lookup. The receipt it eventually observes must authenticate that
        // receipt against the replacement's current Root, not grant authority
        // to the interrupted writer or blindly accept the newer sequence.
        let request_key = s3v_format::layout::request_coordination_context(
            &fixture.namespace,
            id,
            &batch.request_id,
        )
        .unwrap()
        .object_key;
        let request_read = fixture.store.hold_get_at(request_key.into(), 0);
        let stale_reader = fixture.slots();
        let mut stale_lookup = Box::pin(stale_reader.lookup_request(
            id,
            &batch.request_id,
            &digest,
        ));
        tokio::select! {
            entered = tokio::time::timeout(Duration::from_secs(5), request_read.entered.notified()) => {
                entered.unwrap();
            }
            outcome = &mut stale_lookup => {
                panic!("stale lookup completed before its request read was controlled: {outcome:?}");
            }
        }

        // The selected Root has been durably applied, but its response has not
        // returned to the original caller. Do not spawn an unbounded blocked
        // task: dropping either pinned future on a failed assertion cancels it.
        let control = coordination_context(
            &fixture.namespace,
            id,
            CoordinationKind::SlotControl,
        )
        .unwrap()
        .object_key;
        let selected_response = fixture.store.hold_applied_update_response(control.into());
        let mut original_append = Box::pin(s3v_commit::trace_publication(
            true,
            "phase-original-stale-owner",
            metadata.commit_slot(id, &original_owner, &batch, &digest, &[]),
        ));
        tokio::select! {
            entered = tokio::time::timeout(Duration::from_secs(5), selected_response.entered.notified()) => {
                entered.unwrap();
            }
            outcome = &mut original_append => {
                panic!("original append completed despite the selected-response hold: {outcome:?}");
            }
        }

        let selected_snapshot = fixture.slots().snapshot(id).await.unwrap();
        assert_eq!(selected_snapshot.cursor, 1);
        assert!(has_request(&selected_members(&fixture).await, &batch.request_id));
        assert!(matches!(
            request_record(&fixture, &batch.request_id).await.decision,
            RequestDecision::Committing { .. }
        ));
        let selected_object = selected_snapshot.wal[0].object.clone();
        let selected_payload = ObjectStoreBlob::new(fixture.store.clone())
            .get(&selected_object)
            .await
            .unwrap();
        assert_eq!(
            s3v_query::decode_wal_payload(id, &schema(), &selected_snapshot.wal[0], &selected_payload)
                .unwrap(),
            batch
        );
        let selected_read = open_engine().read(&principal, id).await.unwrap();
        assert_eq!(selected_read.cursor, selected_snapshot.cursor);
        assert_eq!(
            fixture.slots().snapshot(id).await.unwrap().slot_cut,
            selected_snapshot.slot_cut
        );
        assert_eq!(selected_read.records, expected);

        // An independent runtime reconciles the exact selected membership and
        // durably promotes only the terminal receipt; the original caller is
        // still waiting and no second WAL allocation is authorized.
        let token = s3v_commit::trace_publication(
            true,
            "phase-reconciler-stale-owner",
            fixture
                .slots()
                .lookup_request(id, &batch.request_id, &digest),
        )
        .await
        .unwrap()
        .expect("reconciliation must expose the selected exact request");
        assert_eq!(token.first_sequence, 1);
        assert_eq!(token.last_sequence, 1);
        let receipt = request_record(&fixture, &batch.request_id).await;
        let RequestDecision::Committed { plan, slot, sealed_cut } = receipt.decision else {
            panic!("independent receipt recovery did not persist a terminal record");
        };
        assert_eq!(slot, selected_object);
        assert_eq!(plan.token, token);
        assert_eq!(plan.batch_digest, digest);
        let (selected_cut, selected_frontier) = selected_cut_with_frontier(&fixture).await;
        assert_eq!(sealed_cut.cut_id, selected_cut.cut_id);
        assert_eq!(sealed_cut.compaction_generation, selected_cut.compaction_generation);
        assert_eq!(sealed_cut.terminal_slot, selected_frontier.last_sealed_slot);
        assert_eq!(
            sealed_cut.object,
            selected_snapshot.slot_cut.as_ref().unwrap().object
        );

        let replacement = fixture.slots();
        let replacement_owner = replacement.claim_writer(id, "replacement").await.unwrap();
        assert_eq!(replacement_owner.epoch, original_owner.epoch + 1);
        assert_eq!(
            selected_cut_with_frontier(&fixture)
                .await
                .1
                .nearest_fence_epoch,
            replacement_owner.epoch
        );
        assert_eq!(selected_frontier.next_sequence, token.last_sequence + 1);

        // Releasing the request read now pairs the reader's old Root with the
        // newer terminal receipt. It must refresh and re-authenticate, not
        // report corruption or infer an acknowledgment from stale state.
        request_read.release();
        let stale_token = tokio::time::timeout(Duration::from_secs(5), &mut stale_lookup)
            .await
            .expect("stale-reader reconciliation exceeded its deadline")
            .expect("a committed receipt newer than the loaded Root requires reconciliation")
            .expect("durable selected membership must have an exact receipt");
        assert_eq!(stale_token, token);

        selected_response.release();
        let late_ack = tokio::time::timeout(Duration::from_secs(5), &mut original_append)
            .await
            .expect("late original acknowledgment exceeded its deadline")
            .unwrap()
            .expect("native slot protocol must be enabled");
        assert_eq!(late_ack, token);
        let replay = replacement
            .commit_slot(id, &replacement_owner, &batch, &digest, &[])
            .await
            .unwrap()
            .expect("idempotent replay must preserve the original acknowledgment");
        assert_eq!(replay, token);

        let (next_batch, next_digest) = batch_request(id, "after-owner-replacement");
        let next = replacement
            .commit_slot(id, &replacement_owner, &next_batch, &next_digest, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(next.first_sequence, token.last_sequence + 1);
        assert_eq!(next.last_sequence, 2);
        let (old_owner_batch, old_owner_digest) = batch_request(id, "different-old-owner-write");
        assert!(matches!(
            metadata
                .commit_slot(
                    id,
                    &original_owner,
                    &old_owner_batch,
                    &old_owner_digest,
                    &[],
                )
                .await,
            Err(Error::Fenced)
        ));

        let final_snapshot = replacement.snapshot(id).await.unwrap();
        assert_eq!(final_snapshot.cursor, 2);
        assert_eq!(final_snapshot.wal.len(), 2);
        assert!(!has_request(
            &selected_members(&fixture).await,
            &old_owner_batch.request_id
        ));
        let mut expected = expected;
        expected.insert("near".to_owned(), {
            let Mutation::Upsert { document } = &next_batch.mutations[0] else {
                unreachable!();
            };
            VersionedDocument {
                sequence: next.first_sequence,
                document: document.clone(),
            }
        });
        for _ in 0..2 {
            let root = fixture.slots().snapshot(id).await.unwrap();
            let observed = open_engine().read(&principal, id).await.unwrap();
            assert_eq!(observed.cursor, final_snapshot.cursor);
            assert_eq!(root.slot_cut, final_snapshot.slot_cut);
            assert_eq!(root.wal, final_snapshot.wal);
            assert_eq!(observed.records, expected);
            assert_eq!(
                fixture
                    .slots()
                    .lookup_request(id, &batch.request_id, &digest)
                    .await
                    .unwrap()
                    .as_ref(),
                Some(&token)
            );
        }
    })
    .await
    .expect("owner-replacement race exceeded its bounded deadline");
}

#[tokio::test]
async fn committing_receipt_recovers_without_a_claim_and_survives_compaction() {
    let fixture = Fixture::new("receipt_compaction_recovery").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id);
    fixture.store.uncertain_path_put("/slot-control/");
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 1);
    let selected = snapshot.slot_cut.clone().unwrap();
    let conditional = conditional(&fixture);
    let prior = conditional
        .read_request(&fixture.id, &batch.request_id)
        .await
        .unwrap()
        .unwrap();
    let key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        &batch.request_id,
    )
    .unwrap()
    .object_key;
    let receipt = s3v_format::slot::decode_request(
        &prior.bytes,
        &fixture.namespace,
        &fixture.id,
        &schema(),
        &key,
    )
    .unwrap();
    assert!(matches!(
        receipt.decision,
        s3v_proto::RequestDecision::Committing { ref sealed_cut, .. }
            if sealed_cut == &selected
    ));

    // A restarted runtime has no private attempt. Exact sealed membership,
    // rather than another writer claim, must make this receipt recoverable.
    let restarted = fixture.slots();
    assert_eq!(
        restarted
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .map(|token| token.last_sequence),
        Some(1)
    );

    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    engine
        .worker_tick(&principal, &fixture.id, "worker")
        .await
        .unwrap();
    let ticket = engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    for (position, object) in ticket.objects.iter().enumerate() {
        s3search::storage::BlobStore::delete(&*blobs, &fixture.id, object)
            .await
            .unwrap();
        metadata
            .advance_retirement_ticket(&fixture.id, &ticket.ticket_id, position)
            .await
            .unwrap();
    }
    metadata
        .complete_retirement_ticket(&fixture.id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(blobs.get(&snapshot.wal[0].object).await.is_err());

    let reopened = fixture.slots();
    let recovered = reopened
        .lookup_request(&fixture.id, &batch.request_id, &digest)
        .await
        .unwrap();
    assert_eq!(recovered.as_ref().map(|token| token.last_sequence), Some(1));
    assert_eq!(
        reopened
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await
            .unwrap(),
        recovered
    );
    assert_eq!(reopened.snapshot(&fixture.id).await.unwrap().cursor, 1);
}

#[tokio::test]
async fn compaction_keeps_selected_membership_until_terminal_evidence_is_valid() {
    let fixture = Fixture::new("terminal_evidence_before_compaction").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (first, digest) = batch(&fixture.id);
    metadata
        .commit_slot(&fixture.id, &writer, &first, &digest, &[])
        .await
        .unwrap();
    let (second, digest) = batch_request(&fixture.id, "later");
    metadata
        .commit_slot(&fixture.id, &writer, &second, &digest, &[])
        .await
        .unwrap();
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    )
    .with_vector_only_checkpoints(true);
    engine
        .worker_tick(&principal, &fixture.id, "checkpoint")
        .await
        .unwrap();
    let before = metadata.snapshot(&fixture.id).await.unwrap();
    let state = conditional(&fixture);
    let prior = state
        .read_request(&fixture.id, &first.request_id)
        .await
        .unwrap()
        .unwrap();
    let mut record = request_record(&fixture, &first.request_id).await;
    let s3v_proto::RequestDecision::Committed { sealed_cut, .. } = &mut record.decision else {
        panic!("expected a terminal receipt");
    };
    sealed_cut.object.sha256 = "0".repeat(64);
    let invalid = s3v_format::slot::encode_request(&record, &fixture.id, &schema()).unwrap();
    assert!(
        state
            .write_request(&fixture.id, &first.request_id, Some(&prior), invalid)
            .await
            .unwrap()
    );
    assert!(
        engine
            .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
            .await
            .is_err()
    );
    let after = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(after.slot_cut, before.slot_cut);
    assert_eq!(after.wal_floor, before.wal_floor);
}

#[tokio::test]
async fn committing_receipt_requires_exact_sealed_membership() {
    let fixture = Fixture::new("committing_membership_mismatch").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, digest) = batch(&fixture.id);
    fixture.store.uncertain_path_put("/slot-control/");
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));

    let conditional = conditional(&fixture);
    let prior = conditional
        .read_request(&fixture.id, &batch.request_id)
        .await
        .unwrap()
        .unwrap();
    let key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        &batch.request_id,
    )
    .unwrap()
    .object_key;
    let mut record = s3v_format::slot::decode_request(
        &prior.bytes,
        &fixture.namespace,
        &fixture.id,
        &schema(),
        &key,
    )
    .unwrap();
    let s3v_proto::RequestDecision::Committing { slot, .. } = &mut record.decision else {
        panic!("lost control response must leave a Committing receipt");
    };
    slot.sha256 = "0".repeat(64);
    let mismatched = s3v_format::slot::encode_request(&record, &fixture.id, &schema()).unwrap();
    assert!(
        conditional
            .write_request(
                &fixture.id,
                &batch.request_id,
                Some(&prior),
                mismatched.clone(),
            )
            .await
            .unwrap()
    );

    // Neither retry path may acknowledge a record whose slot differs from the
    // selected cut's exact immutable member, even when its cut identity agrees.
    let restarted = fixture.slots();
    let retry = restarted
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await;
    assert!(matches!(retry, Err(Error::Corrupt(_))), "{retry:?}");
    assert!(matches!(
        restarted
            .lookup_request(&fixture.id, &batch.request_id, &digest)
            .await,
        Err(Error::Corrupt(_))
    ));
    let (next, next_digest) = batch_request(&fixture.id, "next-request");
    let before = metadata.snapshot(&fixture.id).await.unwrap();
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &next, &next_digest, &[])
            .await,
        Err(Error::Corrupt(_))
    ));
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let engine = Engine::new(metadata.clone(), blobs).with_vector_only_checkpoints(true);
    engine
        .worker_tick(&principal, &fixture.id, "checkpoint")
        .await
        .unwrap();
    assert!(matches!(
        engine
            .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(
        metadata.snapshot(&fixture.id).await.unwrap().slot_cut,
        before.slot_cut
    );
    let after = conditional
        .read_request(&fixture.id, &batch.request_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(after.bytes, mismatched);
}

#[tokio::test]
async fn advanced_cut_requires_exact_older_committing_descriptor() {
    let fixture = Fixture::new("advanced_committing_descriptor").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (first, digest) = batch(&fixture.id);
    fixture.store.uncertain_path_put("/slot-control/");
    assert!(matches!(
        metadata
            .commit_slot(&fixture.id, &writer, &first, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));
    let original = request_record(&fixture, &first.request_id).await;
    let (next, next_digest) = batch_request(&fixture.id, "next-request");
    metadata
        .commit_slot(&fixture.id, &writer, &next, &next_digest, &[])
        .await
        .unwrap()
        .unwrap();
    let conditional = conditional(&fixture);
    let valid_receipt = conditional
        .read_request(&fixture.id, &first.request_id)
        .await
        .unwrap()
        .unwrap()
        .bytes;

    // Simulate a persisted older Committing record after the selection has
    // advanced. Also simulate a legacy cut that already pruned the member.
    for (malformed, compacted) in [(false, false), (true, false), (true, true)] {
        let writer = if compacted {
            let prior = conditional
                .read_request(&fixture.id, &first.request_id)
                .await
                .unwrap()
                .unwrap();
            assert!(
                conditional
                    .write_request(
                        &fixture.id,
                        &first.request_id,
                        Some(&prior),
                        valid_receipt.clone()
                    )
                    .await
                    .unwrap()
            );
            let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
            let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
            let engine = Engine::new(metadata.clone(), blobs).with_vector_only_checkpoints(true);
            engine
                .worker_tick(&principal, &fixture.id, "checkpoint")
                .await
                .unwrap();
            engine
                .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
                .await
                .unwrap();
            assert!(!has_request(
                &selected_members(&fixture).await,
                &first.request_id
            ));
            metadata
                .claim_writer(&fixture.id, "replacement")
                .await
                .unwrap()
        } else {
            writer.clone()
        };
        let before = metadata.snapshot(&fixture.id).await.unwrap();
        let mut record = original.clone();
        let s3v_proto::RequestDecision::Committing {
            slot, sealed_cut, ..
        } = &mut record.decision
        else {
            panic!("expected committing evidence");
        };
        assert_ne!(Some(&*sealed_cut), before.slot_cut.as_ref());
        if malformed {
            slot.sha256 = "0".repeat(64);
        }
        let prior = conditional
            .read_request(&fixture.id, &first.request_id)
            .await
            .unwrap()
            .unwrap();
        assert!(
            conditional
                .write_request(
                    &fixture.id,
                    &first.request_id,
                    Some(&prior),
                    s3v_format::slot::encode_request(&record, &fixture.id, &schema()).unwrap()
                )
                .await
                .unwrap()
        );
        if malformed {
            if !compacted {
                assert!(matches!(
                    metadata
                        .lookup_request(&fixture.id, &first.request_id, &digest)
                        .await,
                    Err(Error::Corrupt(_))
                ));
            }
            assert!(matches!(
                metadata
                    .commit_slot(&fixture.id, &writer, &first, &digest, &[])
                    .await,
                Err(Error::Corrupt(_))
            ));
            assert_eq!(request_record(&fixture, &first.request_id).await, record);
        } else {
            assert_eq!(
                metadata
                    .lookup_request(&fixture.id, &first.request_id, &digest)
                    .await
                    .unwrap(),
                Some(original.plan().token.clone())
            );
            assert!(matches!(
                request_record(&fixture, &first.request_id).await.decision,
                s3v_proto::RequestDecision::Committed { .. }
            ));
        }
        assert_eq!(
            metadata.snapshot(&fixture.id).await.unwrap().slot_cut,
            before.slot_cut
        );
    }
}

#[tokio::test]
async fn abandoned_planned_request_survives_unselected_history_pruning() {
    let fixture = Fixture::new("abandoned_exclusion_pruning").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata
        .claim_writer(&fixture.id, "writer-a")
        .await
        .unwrap();
    let (initial, initial_digest) = batch_request(&fixture.id, "initial");
    metadata
        .commit_slot(&fixture.id, &writer, &initial, &initial_digest, &[])
        .await
        .unwrap()
        .unwrap();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    Engine::new(metadata.clone(), blobs.clone())
        .with_vector_only_checkpoints(true)
        .worker_tick(&principal, &fixture.id, "checkpoint")
        .await
        .unwrap();

    // Persist the request plan and immutable tentative data, but lose its
    // reconciliation read before any Committing transition or sealed append.
    let (abandoned, abandoned_digest) = batch_request(&fixture.id, "abandoned");
    fixture.store.uncertain_path_put("/wal/slots/");
    let interrupted = metadata
        .commit_slot(&fixture.id, &writer, &abandoned, &abandoned_digest, &[])
        .await;
    assert!(
        matches!(interrupted, Err(Error::UnknownOutcome)),
        "{interrupted:?}; {:?}",
        fixture.store.stats()
    );

    let successor = fixture.slots();
    let successor_writer = successor
        .claim_writer(&fixture.id, "writer-b")
        .await
        .unwrap();
    let record = request_record(&fixture, &abandoned.request_id).await;
    assert!(matches!(
        &record.decision,
        s3v_proto::RequestDecision::Planned { .. }
    ));
    let held = record.plan().clone();
    let (cut, frontier) = selected_cut_with_frontier(&fixture).await;
    assert!(!has_request(
        s3v_format::control::cut_members(&cut),
        &abandoned.request_id
    ));
    assert!(held.header.slot < frontier.last_sealed_slot);
    assert_eq!(frontier.nearest_fence_epoch, successor_writer.epoch);
    assert!(held.header.epoch < successor_writer.epoch);
    let preserved_key = s3v_format::layout::slot_key(&fixture.id, held.header.slot).unwrap();

    let engine = Engine::new(successor.clone(), blobs).with_vector_only_checkpoints(true);
    engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let after = selected_members(&fixture).await;
    assert!(!has_request(&after, &abandoned.request_id));
    // Pruning selection must not delete the unmatched immutable upload. The
    // newer fence and physical frontier, not an Excluded tag, prove loss now.
    assert!(
        fixture
            .store
            .get(&object_store::path::Path::from(preserved_key))
            .await
            .is_ok()
    );

    let recovered = successor
        .commit_slot(
            &fixture.id,
            &successor_writer,
            &abandoned,
            &abandoned_digest,
            &[],
        )
        .await
        .expect("pruned exclusion evidence must not strand an abandoned request")
        .expect("slot-backed metadata");
    assert_eq!(recovered.first_sequence, 2);
    assert_eq!(recovered.last_sequence, 2);
    assert_eq!(successor.snapshot(&fixture.id).await.unwrap().cursor, 2);
    assert!(has_request(
        &selected_members(&fixture).await,
        &abandoned.request_id
    ));
}

#[tokio::test]
async fn unselected_committing_request_recovers_after_fenced_takeover_and_compaction() {
    let fixture = Fixture::new("unselected_committing_recovery").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata
        .claim_writer(&fixture.id, "writer-a")
        .await
        .unwrap();
    let (initial, initial_digest) = batch_request(&fixture.id, "initial");
    metadata
        .commit_slot(&fixture.id, &writer, &initial, &initial_digest, &[])
        .await
        .unwrap()
        .unwrap();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    Engine::new(metadata.clone(), blobs.clone())
        .with_vector_only_checkpoints(true)
        .worker_tick(&principal, &fixture.id, "checkpoint")
        .await
        .unwrap();

    // Reach Committing, but do not select its sealed cut. This is different
    // from the applied-but-lost Root receipt-recovery case.
    let (request, digest) = batch_request(&fixture.id, "unselected-committing");
    fixture.store.fail_path_put("/slot-control/", false);
    let interrupted = metadata
        .commit_slot(&fixture.id, &writer, &request, &digest, &[])
        .await;
    assert!(matches!(interrupted, Err(Error::UnknownOutcome)));
    let selected_before = metadata
        .snapshot(&fixture.id)
        .await
        .unwrap()
        .slot_cut
        .unwrap();
    let record = request_record(&fixture, &request.request_id).await;
    assert!(matches!(
        &record.decision,
        s3v_proto::RequestDecision::Committing { sealed_cut, .. }
            if sealed_cut != &selected_before
    ));
    let held = record.plan().clone();

    let successor = fixture.slots();
    let successor_writer = successor
        .claim_writer(&fixture.id, "writer-b")
        .await
        .unwrap();
    assert!(successor_writer.epoch > held.header.epoch);
    let (takeover, frontier) = selected_cut_with_frontier(&fixture).await;
    assert!(!has_request(
        s3v_format::control::cut_members(&takeover),
        &request.request_id
    ));
    assert!(held.header.slot < frontier.last_sealed_slot);
    assert_eq!(frontier.nearest_fence_epoch, successor_writer.epoch);

    let engine = Engine::new(successor.clone(), blobs).with_vector_only_checkpoints(true);
    engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let compacted = successor.snapshot(&fixture.id).await.unwrap();
    assert_eq!(compacted.cursor, 1);
    assert_eq!(compacted.wal_floor, 1);
    assert_eq!(compacted.wal_floor + 1, frontier.next_sequence);

    let recovered = successor
        .commit_slot(&fixture.id, &successor_writer, &request, &digest, &[])
        .await
        .expect("a fenced Committing candidate must be replayable")
        .expect("slot-backed metadata");
    assert_eq!(recovered.first_sequence, 2);
    assert_eq!(recovered.last_sequence, 2);
    assert_eq!(successor.snapshot(&fixture.id).await.unwrap().cursor, 2);
    assert!(has_request(
        &selected_members(&fixture).await,
        &request.request_id
    ));
    let final_record = request_record(&fixture, &request.request_id).await;
    assert!(matches!(
        &final_record.decision,
        s3v_proto::RequestDecision::Committed { plan, .. }
            if plan.header.epoch > held.header.epoch
    ));
    assert_eq!(
        fixture
            .slots()
            .lookup_request(&fixture.id, &request.request_id, &digest)
            .await
            .unwrap(),
        Some(recovered)
    );
}

#[tokio::test]
async fn manifest_wide_g4_group_commits_32_members_and_rejects_digest_mismatch() {
    use sha2::{Digest, Sha256};

    let fixture = Fixture::new("g4-wide").await;
    let metadata =
        s3v_commit::ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "owner-a").await.unwrap();

    let group_id = s3v_commit::encode_manifest_group_id(uuid::Uuid::new_v4());
    assert_eq!(group_id.len(), 39);
    assert!(s3v_format::queued_group::is_manifest_group_id(&group_id));

    let member_ids: Vec<String> = (1..=32)
        .map(|n| uuid::Uuid::from_u128(n).to_string())
        .collect();
    let mut all_mutations = Vec::new();
    let mut member_counts = Vec::with_capacity(32);
    let mut member_digests = Vec::with_capacity(32);
    for (idx, member_id) in member_ids.iter().enumerate() {
        let count = if idx % 2 == 0 { 2 } else { 1 };
        let mut member_mutations = Vec::with_capacity(count);
        for sub in 0..count {
            let mutation = Mutation::Upsert {
                document: Document {
                    key: format!("wide-{idx}-{sub}"),
                    vector: vec![idx as f32, sub as f32],
                    metadata: Default::default(),
                    text: None,
                },
            };
            member_mutations.push(mutation.clone());
            all_mutations.push(mutation);
        }
        let (_, _, member_digest) =
            s3v_ingest::prepare_batch(&fixture.id, &schema(), member_id, member_mutations)
                .unwrap()
                .into_parts();
        member_counts.push((member_id.as_str(), count));
        member_digests.push((member_id.as_str(), count as u64, member_digest));
    }

    let (group_batch, _, group_digest) =
        s3v_ingest::prepare_batch(&fixture.id, &schema(), &group_id, all_mutations)
            .unwrap()
            .into_parts();
    let total_mutations = group_batch.mutations.len() as u64;
    let group_token = metadata
        .commit_grouped_manifest_slot(
            &fixture.id,
            &writer,
            &group_batch,
            &group_digest,
            &member_counts,
        )
        .await
        .unwrap();
    assert_eq!(group_token.first_sequence, 1);
    assert_eq!(group_token.last_sequence, total_mutations);

    let mut expected_first = 1_u64;
    for (member_id, count, member_digest) in &member_digests {
        let resolved = metadata
            .lookup_request(&fixture.id, member_id, member_digest)
            .await
            .unwrap()
            .expect("member locator must resolve");
        assert_eq!(
            resolved,
            s3search::model::CommitToken {
                first_sequence: expected_first,
                last_sequence: expected_first + *count - 1,
            }
        );
        expected_first += *count;
    }
    assert_eq!(expected_first, total_mutations + 1);

    let wrong_digest = s3v_format::encode_hex_lower(&Sha256::digest(b"mismatched-payload"));
    assert!(matches!(
        metadata
            .lookup_request(&fixture.id, &member_ids[0], &wrong_digest)
            .await,
        Err(s3v_commit::CommitError::IdempotencyConflict)
    ));
    assert!(matches!(
        metadata
            .commit_grouped_manifest_slot(
                &fixture.id,
                &writer,
                &group_batch,
                &wrong_digest,
                &member_counts,
            )
            .await,
        Err(s3v_commit::CommitError::IdempotencyConflict)
    ));
}
