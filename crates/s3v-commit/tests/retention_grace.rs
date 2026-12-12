//! Durable native retention deadlines, with controlled clocks and real Roots.
use object_store::memory::InMemory;
use s3v_commit::{Clock, CommitError, ObjectMetadata};
use s3v_proto::*;
use sha2::{Digest, Sha256};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::watch;

struct TestClock {
    now: AtomicU64,
    reads: AtomicUsize,
    reads_tx: watch::Sender<usize>,
}
impl TestClock {
    fn new(now: u64) -> Self {
        let (reads_tx, _) = watch::channel(0);
        Self {
            now: AtomicU64::new(now),
            reads: AtomicUsize::new(0),
            reads_tx,
        }
    }
    fn set(&self, now: u64) {
        self.now.store(now, Ordering::SeqCst);
    }
}
impl Clock for TestClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        let reads = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
        self.reads_tx.send_replace(reads);
        Ok(self.now.load(Ordering::SeqCst))
    }
}

/// One genuine native slot commit, a released reader lease, and a closed-WAL
/// retirement ticket. The checkpoint graph and Root are the production format.
#[tokio::test(start_paused = true)]
async fn deadline_includes_latest_pin_survives_reopen_and_expires_exactly() {
    const NAMESPACE: &str = "native_retention_grace";
    let id = IndexId {
        tenant: "tenant".into(),
        index: "retention".into(),
    };
    let backend = Arc::new(InMemory::new());
    let clock = Arc::new(TestClock::new(1_000_000));
    let metadata = ObjectMetadata::new(backend.clone(), NAMESPACE, None)
        .unwrap()
        .with_clock(clock.clone());
    metadata
        .create_index(
            &id,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let writer = metadata
        .claim_writer(&id, "retention_writer")
        .await
        .unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: 1,
        request_id: "retained_record".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "retained".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    metadata
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let pin = metadata
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(300),
        )
        .await
        .unwrap();
    let latest_expiry = pin.token.expires_at_ms;
    metadata.release_pin(&pin.token).await.unwrap();
    metadata.retire_resource(&id).await.unwrap();
    let view = metadata.retired_lifecycle_view(&id).await.unwrap();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = metadata
        .retire_closed_wal(&id, &ticket_id, view.revision)
        .await
        .unwrap();
    assert_eq!(ticket.objects.len(), 1);
    let deadline = metadata.retirement_grace(&id, &ticket_id).await.unwrap();
    assert_eq!(deadline, latest_expiry + RECLAIM_GRACE_MS);
    let revision = metadata.retired_lifecycle_view(&id).await.unwrap().revision;
    assert_eq!(
        metadata.retirement_grace(&id, &ticket_id).await.unwrap(),
        deadline
    );
    assert_eq!(
        metadata.retired_lifecycle_view(&id).await.unwrap().revision,
        revision
    );

    let reopened = Arc::new(
        ObjectMetadata::new(backend.clone(), NAMESPACE, None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    assert_eq!(
        reopened.retirement_grace(&id, &ticket_id).await.unwrap(),
        deadline,
        "reopen reads, rather than renews, the ticket deadline"
    );
    let before_reads = clock.reads.load(Ordering::SeqCst);
    let waiter = tokio::spawn({
        let reopened = reopened.clone();
        let id = id.clone();
        let ticket_id = ticket_id.clone();
        async move { reopened.await_retirement_grace(&id, &ticket_id).await }
    });
    // One read initializes/reconciles the deadline and one observes its
    // remaining wait. Channel synchronization makes entering the wait precise.
    let mut reads = clock.reads_tx.subscribe();
    while *reads.borrow_and_update() < before_reads + 2 {
        tokio::time::timeout(Duration::from_secs(2), reads.changed())
            .await
            .expect("deadline wait must be entered within a bound")
            .unwrap();
    }
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(!waiter.is_finished());
    assert_eq!(
        reopened
            .retirement_ticket(&id, &ticket_id)
            .await
            .unwrap()
            .next_object,
        0,
        "premature waiting cannot advance physical deletion"
    );
    clock.set(deadline - 1);
    tokio::time::advance(Duration::from_millis(RECLAIM_GRACE_MS + 300_002)).await;
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .unwrap()
            .unwrap(),
        Err(CommitError::GenerationConflict)
    ));
    assert_eq!(
        reopened
            .retirement_ticket(&id, &ticket_id)
            .await
            .unwrap()
            .next_object,
        0
    );
    clock.set(deadline);
    assert_eq!(
        reopened
            .await_retirement_grace(&id, &ticket_id)
            .await
            .unwrap(),
        deadline,
        "exact deadline equality expires the wait without another interval"
    );
    let reopened_again = ObjectMetadata::new(backend.clone(), NAMESPACE, None)
        .unwrap()
        .with_clock(clock);
    assert_eq!(
        reopened_again
            .retirement_grace(&id, &ticket_id)
            .await
            .unwrap(),
        deadline
    );
}
