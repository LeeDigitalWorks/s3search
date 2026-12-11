//! SFO3 qualification for the native retention path with bounded snapshots and durable recovery holds.
use crate::object_coordinator::{TestStore, schema};
use object_store::{ObjectStore, ObjectStoreExt, path::Path, prefix::PrefixStore};
use s3search::{
    Error, Result,
    checkpoint::checkpoint_references,
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, IndexId, Mutation, ObjectRef},
    storage::{BlobStore, ObjectStoreBlob, S3Config},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

const ENDPOINT: &str = "https://sfo3.digitaloceanspaces.com";
const TENANT: &str = "synthetic";

fn env(key: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| panic!("required provider-test variable {key} missing"))
}

fn checked<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| panic!("retention operation failed: {error}"))
}

fn point_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

struct TestClock(AtomicU64);

impl s3v_commit::Clock for TestClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

#[tokio::test]
async fn retention_scenario_on_memory_backend() {
    qualify(Arc::new(object_store::memory::InMemory::new()), false).await;
}

#[tokio::test]
#[ignore = "requires an explicitly authorized SFO3 bucket and unique synthetic prefix"]
async fn sfo3_retention_preserves_selected_reads_and_fences_partial_cleanup() {
    assert_eq!(env("S3SEARCH_SPACES_TESTS"), "1");
    assert_eq!(env("S3SEARCH_ENDPOINT"), ENDPOINT);
    let prefix = env("S3SEARCH_SPACES_PREFIX");
    let unique = prefix
        .strip_prefix("s3search-provider-tests/")
        .expect("synthetic provider-test prefix required");
    assert_eq!(uuid::Uuid::parse_str(unique).unwrap().to_string(), unique);
    let provider = s3v_objstore::ObjectStoreBlob::s3(S3Config {
        endpoint: ENDPOINT.into(),
        region: "sfo3".into(),
        bucket: env("S3SEARCH_BUCKET"),
        access_key_id: env("S3SEARCH_ACCESS_KEY_ID"),
        secret_access_key: env("S3SEARCH_SECRET_ACCESS_KEY"),
        allow_http: false,
        virtual_hosted_style: true,
    })
    .unwrap_or_else(|error| panic!("provider configuration failed: {error}"));
    let scoped = Arc::new(PrefixStore::new(
        provider.conditional_backend(),
        prefix.as_str(),
    ));
    tokio::time::timeout(
        Duration::from_secs(240),
        qualify(scoped, provider.uses_spaces_etags()),
    )
    .await
    .expect("retention qualification exceeded the watchdog");
    println!("SFO3 retention checks passed under {prefix}");
}

async fn assert_absent(backend: &dyn ObjectStore, object: &ObjectRef) {
    let path = Path::from(object.key.as_str());
    assert!(
        matches!(
            backend.head(&path).await,
            Err(object_store::Error::NotFound { .. })
        ),
        "expected provider-side absence of {path}"
    );
}

fn upsert(key: &str) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: Default::default(),
            text: None,
        },
    }
}

async fn qualify(backend: Arc<dyn ObjectStore>, spaces_etags: bool) {
    let store = Arc::new(TestStore::wrapping(backend.clone()));
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(checked(LocalKeyManager::new(
        TENANT.into(),
        "qualification".into(),
        SecretKey::new([17; 32]),
    )))));
    let clock = Arc::new(TestClock(AtomicU64::new(1_000_000)));
    let reopen = || {
        Arc::new(
            checked(ObjectMetadata::new(
                store.clone(),
                "spaces-retention",
                Some(codec.clone()),
            ))
            .with_spaces_etags(spaces_etags)
            .with_clock(clock.clone()),
        )
    };
    let open_blobs = || {
        Arc::new(
            ObjectStoreBlob::new(store.clone())
                .with_encryption(codec.clone())
                .with_conditional_blobs(),
        )
    };
    let metadata = reopen();
    checked(metadata.verify_provider(TENANT).await);
    let blobs = open_blobs();
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = checked(Principal::local(TENANT.into()));
    let id = IndexId {
        tenant: TENANT.into(),
        index: "retention".into(),
    };
    let schema = schema();
    checked(engine.create_index(&principal, &id, &schema).await);
    let writer = checked(engine.claim_writer(&principal, &id, "writer").await);
    checked(
        engine
            .apply(&principal, &id, &writer, "first", vec![upsert("old")])
            .await,
    );
    let old = checked(engine.checkpoint(&principal, &id, &writer, 0).await);
    let old_graph = checked(
        checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema,
            old.indexed_through,
            &old.object,
        )
        .await,
    );
    let point = point_id();
    let capture = checked(metadata.capture_recovery_hold(&id, &point).await);
    let original_capture = serde_json::to_vec(&capture).unwrap();
    let baseline = store.deleted_targets();

    // Block the query on the selected cut before its actual immutable manifest GET.
    // The publication and attempted retirement below still use real provider I/O.
    let gate = store.hold_get_at(Path::from(old.object.key.as_str()), 0);
    let reader = Engine::new(reopen(), open_blobs());
    let pending = tokio::spawn({
        let id = id.clone();
        let principal = principal.clone();
        async move { reader.search(&principal, &id, &[1.0, 0.0], 2, None).await }
    });
    tokio::time::timeout(Duration::from_secs(10), gate.entered.notified())
        .await
        .expect("selected query did not reach provider manifest GET");
    let selected = checked(metadata.lifecycle_view(&id).await);
    assert_eq!(selected.current.manifest, Some(old.clone()));
    assert!(selected.pins.is_empty());
    checked(
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "second",
                vec![Mutation::Delete { key: "old".into() }, upsert("new")],
            )
            .await,
    );
    let current = checked(
        engine
            .checkpoint(&principal, &id, &writer, old.generation)
            .await,
    );
    let current_graph = checked(
        checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema,
            current.indexed_through,
            &current.object,
        )
        .await,
    );
    let ticket_id = point_id();
    assert!(matches!(
        engine
            .retire_manifests(&principal, &id, &ticket_id, &[old.generation])
            .await,
        Err(Error::RecoveryProtected)
    ));
    assert!(matches!(
        metadata.retirement_ticket(&id, &ticket_id).await,
        Err(Error::NotFound)
    ));
    let plan = checked(engine.gc_plan(&principal, &id).await);
    assert!(!plan.deletion_authorized);
    assert_eq!(store.deleted_targets(), baseline);
    gate.release();
    let original = checked(pending.await.unwrap());
    assert_eq!(original.hits.len(), 1);
    assert_eq!(original.hits[0].key, "old");

    // Reopen to verify that the recovery hold survives the read and process restart.
    let reopened = reopen();
    // Checkpoint progress after each delete so hold_delete_after(1) exposes partial.next_object == 1.
    let reopened_engine =
        Engine::new(reopened.clone(), open_blobs()).with_retirement_delete_batch(1);
    assert!(checked(reopened.lifecycle_view(&id).await).pins.is_empty());
    assert!(matches!(
        reopened_engine
            .retire_manifests(&principal, &id, &ticket_id, &[old.generation])
            .await,
        Err(Error::RecoveryProtected)
    ));
    assert!(matches!(
        reopened_engine.compact(&principal, &id, &point_id()).await,
        Err(Error::RecoveryProtected)
    ));
    assert!(matches!(
        reopened.retirement_ticket(&id, &ticket_id).await,
        Err(Error::NotFound)
    ));
    let recovered = checked(reopened.read_recovery_capture(&id, &point).await);
    assert_eq!(serde_json::to_vec(&recovered).unwrap(), original_capture);
    let read = checked(
        reopened_engine
            .read_recovery_capture(&principal, &recovered)
            .await,
    );
    assert_eq!(read.records.len(), 1);
    assert!(read.records.contains_key("old"));
    for object in &old_graph {
        checked(blobs.get(object).await);
    }
    assert_eq!(store.deleted_targets(), baseline);
    println!("Bounded query and reopened recovery capture both read the older checkpoint");

    checked(reopened.release_recovery_hold(&id, &point).await);
    let ticket = checked(
        reopened_engine
            .retire_manifests(&principal, &id, &ticket_id, &[old.generation])
            .await,
    );
    assert!(ticket.objects.len() >= 2);
    assert!(
        ticket
            .objects
            .iter()
            .all(|object| old_graph.contains(object))
    );
    assert!(
        ticket
            .objects
            .iter()
            .all(|object| !current_graph.contains(object))
    );
    let checkpoint_deadline = checked(reopened.retirement_grace(&id, &ticket_id).await);
    let now = clock.0.load(Ordering::SeqCst);
    assert!(checkpoint_deadline >= now + s3v_proto::RECLAIM_GRACE_MS);
    // Advance only the application clock. Provider operations and their timeouts
    // continue to run on real time.
    clock.0.store(checkpoint_deadline, Ordering::SeqCst);

    let second_delete = store.hold_delete_after(1);
    let draining = tokio::spawn({
        let id = id.clone();
        let principal = principal.clone();
        let ticket_id = ticket_id.clone();
        async move {
            reopened_engine
                .delete_retired(&principal, &id, &ticket_id)
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(30), second_delete.entered.notified())
        .await
        .expect("second provider delete was not reached");
    draining.abort();
    assert!(draining.await.unwrap_err().is_cancelled());

    let resumed = reopen();
    let partial = checked(resumed.retirement_ticket(&id, &ticket_id).await);
    assert_eq!(partial.next_object, 1);
    assert!(!partial.completed);
    let view = checked(resumed.lifecycle_view(&id).await);
    assert_eq!(view.pending_tickets.len(), 1);
    assert_eq!(view.pending_tickets[0].ticket_id, ticket_id);
    assert_absent(backend.as_ref(), &partial.objects[0]).await;
    for object in partial.objects.iter().skip(1).chain(&current_graph) {
        checked(blobs.get(object).await);
    }
    let next_point = point_id();
    assert!(matches!(
        resumed.capture_recovery_hold(&id, &next_point).await,
        Err(Error::RecoveryProtected)
    ));
    assert!(matches!(
        resumed.read_recovery_capture(&id, &next_point).await,
        Err(Error::NotFound)
    ));
    println!("Aborted cleanup after one provider delete and verified cursor 1 after reopen");

    let resumed_engine = Engine::new(resumed.clone(), open_blobs());
    let complete = checked(
        resumed_engine
            .delete_retired(&principal, &id, &ticket_id)
            .await,
    );
    assert!(complete.completed);
    assert_eq!(complete.next_object, ticket.objects.len());
    assert_eq!(
        store.deleted_targets()[baseline.len()..],
        ticket
            .objects
            .iter()
            .map(|object| object.key.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        checked(
            resumed_engine
                .delete_retired(&principal, &id, &ticket_id)
                .await
        )
        .completed
    );
    assert_eq!(
        store.deleted_targets().len(),
        baseline.len() + ticket.objects.len()
    );
    let admitted = checked(resumed.capture_recovery_hold(&id, &next_point).await);
    assert!(!admitted.hold.released);
    checked(resumed.release_recovery_hold(&id, &next_point).await);

    let wal_ticket = checked(resumed_engine.compact(&principal, &id, &point_id()).await);
    assert_eq!(wal_ticket.objects.len(), 2);
    for object in &wal_ticket.objects {
        checked(blobs.get(object).await);
    }
    let wal_deadline = checked(resumed.retirement_grace(&id, &wal_ticket.ticket_id).await);
    assert!(wal_deadline >= checkpoint_deadline + s3v_proto::RECLAIM_GRACE_MS);
    clock.0.store(wal_deadline, Ordering::SeqCst);
    let complete_wal = checked(
        resumed_engine
            .delete_retired(&principal, &id, &wal_ticket.ticket_id)
            .await,
    );
    assert!(complete_wal.completed);
    let expected = ticket
        .objects
        .iter()
        .chain(&wal_ticket.objects)
        .map(|object| object.key.clone())
        .collect::<Vec<_>>();
    assert_eq!(store.deleted_targets()[baseline.len()..], expected);
    for object in ticket.objects.iter().chain(&wal_ticket.objects) {
        assert_absent(backend.as_ref(), object).await;
    }
    for object in &current_graph {
        checked(blobs.get(object).await);
    }
    let fresh = checked(resumed_engine.read(&principal, &id).await);
    assert_eq!(fresh.records.len(), 1);
    assert!(fresh.records.contains_key("new"));
    let final_point = point_id();
    let newer_capture = checked(resumed.capture_recovery_hold(&id, &final_point).await);
    let newer = checked(
        resumed_engine
            .read_recovery_capture(&principal, &newer_capture)
            .await,
    );
    assert_eq!(newer.records.len(), 1);
    assert!(newer.records.contains_key("new"));
    checked(resumed.release_recovery_hold(&id, &final_point).await);
    println!(
        "Reclaimed {} obsolete checkpoint objects and {} covered WAL objects; the current graph remained readable",
        ticket.objects.len(),
        wal_ticket.objects.len()
    );
}
