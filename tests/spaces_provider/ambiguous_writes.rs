//! Opt-in publication fault injection around real SFO3 conditional requests.
use crate::object_coordinator::{TestStore, schema};
use object_store::{path::Path, prefix::PrefixStore};
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{CommitToken, Document, IndexId, Mutation, WalBatch, WriterToken},
    storage::{BlobStore, ObjectStoreBlob, S3Config},
};
use std::{sync::Arc, time::Duration};

const ENDPOINT: &str = "https://sfo3.digitaloceanspaces.com";
const REQUEST: &str = "ambiguous";
const FAULTS: [Fault; 6] = [
    Fault::SlotAcknowledgment,
    Fault::SlotAcknowledgmentAndRead,
    Fault::BeforePublication,
    Fault::PublicationAcknowledgmentAndRead,
    Fault::RepeatedRootContention,
    Fault::ReceiptAcknowledgmentAndRead,
];

#[derive(Clone, Copy)]
enum Fault {
    SlotAcknowledgment,
    SlotAcknowledgmentAndRead,
    BeforePublication,
    PublicationAcknowledgmentAndRead,
    RepeatedRootContention,
    ReceiptAcknowledgmentAndRead,
}

impl Fault {
    fn name(self) -> &'static str {
        match self {
            Self::SlotAcknowledgment => "slot-ack",
            Self::SlotAcknowledgmentAndRead => "slot-ack-and-read",
            Self::BeforePublication => "before-publication",
            Self::PublicationAcknowledgmentAndRead => "publication-ack-and-read",
            Self::RepeatedRootContention => "repeated-root-contention",
            Self::ReceiptAcknowledgmentAndRead => "receipt-ack-and-read",
        }
    }

    fn arm(self, store: &TestStore) {
        match self {
            Self::SlotAcknowledgment => store.fail_path_put("/wal/slots/", true),
            Self::SlotAcknowledgmentAndRead => store.uncertain_path_put("/wal/slots/"),
            Self::BeforePublication => store.fail_path_put("/slot-control/", false),
            Self::PublicationAcknowledgmentAndRead => store.uncertain_path_put("/slot-control/"),
            Self::RepeatedRootContention => store.reject_conditional_puts_at("/slot-control/", 8),
            Self::ReceiptAcknowledgmentAndRead => {
                store.lose_path_put_response_after("/requests/", 2)
            }
        }
    }
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("required provider-test variable {name} missing"))
}

fn checked<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| panic!("provider operation failed: {error}"))
}

#[tokio::test]
#[ignore = "requires an explicitly authorized SFO3 bucket and fresh synthetic prefix"]
async fn spaces_ambiguous_writes_reconcile_across_takeover_and_compaction() {
    assert_eq!(env("S3SEARCH_SPACES_TESTS"), "1");
    assert_eq!(env("S3SEARCH_ENDPOINT"), ENDPOINT);
    let prefix = env("S3SEARCH_SPACES_PREFIX");
    let unique = prefix
        .strip_prefix("s3search-provider-tests/")
        .expect("synthetic provider-test prefix required");
    let uuid = uuid::Uuid::parse_str(unique).expect("prefix must contain exactly one UUID");
    assert_eq!(unique, uuid.to_string(), "canonical UUID prefix required");
    let bucket = env("S3SEARCH_BUCKET");
    assert!(!bucket.is_empty(), "explicit bucket required");
    let provider = checked(
        s3v_objstore::ObjectStoreBlob::s3(S3Config {
            endpoint: ENDPOINT.into(),
            region: "sfo3".into(),
            bucket,
            access_key_id: env("S3SEARCH_ACCESS_KEY_ID"),
            secret_access_key: env("S3SEARCH_SECRET_ACCESS_KEY"),
            allow_http: false,
            virtual_hosted_style: true,
        })
        .map_err(Error::from),
    );
    for fault in FAULTS {
        let scope = format!("{prefix}/ambiguous-writes/{}", fault.name());
        let backend = Arc::new(PrefixStore::new(
            provider.conditional_backend(),
            Path::from(scope.as_str()),
        ));
        let store = Arc::new(TestStore::wrapping(backend));
        tokio::time::timeout(Duration::from_secs(90), verify(store, fault, true))
            .await
            .unwrap_or_else(|_| panic!("provider case timed out at {scope}"));
        println!("Spaces {} passed at {scope}", fault.name());
    }
}

#[tokio::test]
async fn ambiguous_write_qualification_fixture_runs_in_memory() {
    for fault in FAULTS {
        verify(Arc::new(TestStore::new()), fault, false).await;
    }
}

fn open(store: &Arc<TestStore>, spaces_etags: bool) -> Arc<ObjectMetadata> {
    Arc::new(
        checked(ObjectMetadata::new(store.clone(), "qualification", None))
            .with_spaces_etags(spaces_etags),
    )
}

fn make_batch(id: &IndexId, request_id: &str, vector: [f32; 2]) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        request_id,
        vec![Mutation::Upsert {
            document: Document {
                key: request_id.into(),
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

async fn commit(
    metadata: &ObjectMetadata,
    id: &IndexId,
    writer: &WriterToken,
    batch: &WalBatch,
    digest: &str,
) -> CommitToken {
    checked(metadata.commit_slot(id, writer, batch, digest, &[]).await)
        .expect("slot-backed metadata must return a commit token")
}

async fn verify(store: Arc<TestStore>, fault: Fault, spaces_etags: bool) {
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "ambiguous-writes".into(),
    };
    let metadata = open(&store, spaces_etags);
    checked(metadata.create_index(&id, &schema()).await);
    let writer = checked(metadata.claim_writer(&id, "initial-writer").await);
    let (seed, seed_digest) = make_batch(&id, "seed", [1.0, 0.0]);
    let seed_token = commit(&metadata, &id, &writer, &seed, &seed_digest).await;
    assert_eq!(seed_token.last_sequence, 1);

    let (request, digest) = make_batch(&id, REQUEST, [0.0, 1.0]);
    let (changed, changed_digest) = make_batch(&id, REQUEST, [1.0, 1.0]);
    assert_ne!(digest, changed_digest);
    fault.arm(&store);
    let outcome = metadata
        .commit_slot(&id, &writer, &request, &digest, &[])
        .await;
    let immediate = match fault {
        Fault::SlotAcknowledgment | Fault::ReceiptAcknowledgmentAndRead => {
            Some(checked(outcome).expect("exact reconciliation token"))
        }
        Fault::SlotAcknowledgmentAndRead
        | Fault::BeforePublication
        | Fault::PublicationAcknowledgmentAndRead
        | Fault::RepeatedRootContention => {
            assert!(matches!(outcome, Err(Error::UnknownOutcome)));
            None
        }
    };
    let contention = matches!(fault, Fault::RepeatedRootContention);
    assert_eq!(store.consumed_faults(), usize::from(!contention));
    if contention {
        assert!(store.stats().conditional_rejections >= 8);
    }
    let interrupted_put_applied = !matches!(
        fault,
        Fault::BeforePublication | Fault::RepeatedRootContention
    );
    assert_eq!(
        store.stats().applied_faults,
        usize::from(interrupted_put_applied)
    );
    let visible = matches!(
        fault,
        Fault::SlotAcknowledgment
            | Fault::PublicationAcknowledgmentAndRead
            | Fault::ReceiptAcknowledgmentAndRead
    );
    let interrupted = checked(open(&store, spaces_etags).snapshot(&id).await);
    assert_eq!(interrupted.cursor, if visible { 2 } else { 1 });
    assert_eq!(interrupted.wal.len() as u64, interrupted.cursor);
    if visible {
        assert_eq!(interrupted.wal[1].request_id, REQUEST);
    }
    if !interrupted_put_applied {
        assert!(
            checked(
                open(&store, spaces_etags)
                    .lookup_request(&id, REQUEST, &digest)
                    .await
            )
            .is_none()
        );
    }
    assert!(matches!(
        metadata
            .commit_slot(&id, &writer, &changed, &changed_digest, &[])
            .await,
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(
        checked(metadata.snapshot(&id).await).cursor,
        interrupted.cursor
    );

    // Keep this runtime's private writer attempt for an uploaded but unselected slot.
    let before_takeover = if !matches!(fault, Fault::BeforePublication) {
        let replay = commit(&metadata, &id, &writer, &request, &digest).await;
        assert_eq!(replay.first_sequence, 2);
        assert_eq!(replay.last_sequence, 2);
        if let Some(token) = immediate {
            assert_eq!(replay, token);
        }
        if visible {
            assert_eq!(replay, interrupted.wal[1].token);
        }
        Some(replay)
    } else {
        None
    };

    let checkpointed_cursor = if before_takeover.is_some() { 2 } else { 1 };
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let principal = checked(Principal::local(id.tenant.clone()));
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let checkpoint = checked(engine.worker_tick(&principal, &id, "checkpoint").await)
        .manifest
        .expect("synthetic vectors must produce a checkpoint");
    assert_eq!(checkpoint.indexed_through, checkpointed_cursor);

    let successor = open(&store, spaces_etags);
    let next_writer = checked(successor.claim_writer(&id, "successor").await);
    assert!(next_writer.epoch > writer.epoch);
    let taken_over = checked(successor.snapshot(&id).await);
    assert_eq!(taken_over.cursor, checkpointed_cursor);
    if let Some(token) = &before_takeover {
        assert_eq!(
            &commit(&successor, &id, &writer, &request, &digest).await,
            token
        );
    } else {
        assert!(checked(successor.lookup_request(&id, REQUEST, &digest).await).is_none());
    }

    let ticket = checked(
        engine
            .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
            .await,
    );
    assert!(
        !ticket.objects.is_empty(),
        "checkpointed WAL must be retired"
    );
    for entry in &taken_over.wal {
        assert!(ticket.objects.contains(&entry.object));
    }
    for (position, object) in ticket.objects.iter().enumerate() {
        checked(blobs.delete(&id, object).await);
        checked(
            metadata
                .advance_retirement_ticket(&id, &ticket.ticket_id, position)
                .await,
        );
    }
    checked(
        metadata
            .complete_retirement_ticket(&id, &ticket.ticket_id)
            .await,
    );
    for entry in &taken_over.wal {
        assert!(matches!(
            blobs.get(&entry.object).await,
            Err(Error::Corrupt(_))
        ));
    }
    let reopened = open(&store, spaces_etags);
    let compacted = checked(reopened.snapshot(&id).await);
    assert_eq!(compacted.cursor, checkpointed_cursor);
    assert_eq!(compacted.wal_floor, checkpointed_cursor);
    assert!(compacted.wal.is_empty());
    assert_eq!(
        checked(reopened.lookup_request(&id, "seed", &seed_digest).await),
        Some(seed_token)
    );

    let replay = if let Some(token) = before_takeover {
        assert_eq!(
            checked(reopened.lookup_request(&id, REQUEST, &digest).await),
            Some(token.clone())
        );
        assert_eq!(
            commit(&reopened, &id, &writer, &request, &digest).await,
            token
        );
        token
    } else {
        commit(&successor, &id, &next_writer, &request, &digest).await
    };
    assert_eq!(replay.first_sequence, 2);
    assert_eq!(replay.last_sequence, 2);
    assert_eq!(checked(reopened.snapshot(&id).await).cursor, 2);
    assert!(matches!(
        successor
            .commit_slot(&id, &next_writer, &changed, &changed_digest, &[])
            .await,
        Err(Error::IdempotencyConflict)
    ));

    let (distinct, distinct_digest) = make_batch(&id, "distinct", [2.0, 1.0]);
    let distinct_token = commit(&successor, &id, &next_writer, &distinct, &distinct_digest).await;
    assert_eq!(distinct_token.first_sequence, 3);
    assert_eq!(distinct_token.last_sequence, 3);
    let final_snapshot = checked(open(&store, spaces_etags).snapshot(&id).await);
    assert_eq!(final_snapshot.cursor, 3);
    assert_eq!(final_snapshot.wal.last().unwrap().token, distinct_token);
    assert_eq!(
        checked(reopened.lookup_request(&id, REQUEST, &digest).await),
        Some(replay)
    );
    let stats = store.stats();
    assert_eq!(stats.overwrites, 0);
    assert_eq!(stats.updates_without_etag, 0);
}
