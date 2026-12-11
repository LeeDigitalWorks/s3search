use super::*;
use crate::{
    crypto::{LocalKeyManager, SecretKey},
    metadata::Metadata as _,
    model::IndexId,
};
use futures::poll;
use object_store::{ObjectStoreExt as _, path::Path};
use s3v_objstore::{BlobStore as _, ConditionalOperationBudget};
use std::{collections::BTreeMap, sync::Arc, time::Duration};

type WaitSamples = BTreeMap<&'static str, (u64, f64)>;

fn wait_samples(metrics: &crate::metrics::Metrics) -> WaitSamples {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    ["acquired", "deadline", "cancelled", "closed"]
        .into_iter()
        .map(|outcome| {
            let sample = |suffix: &str| {
                let prefix = format!(
                    "s3search_immutable_io_active_wait_duration_seconds_{suffix}{{outcome=\"{outcome}\"}}"
                );
                text.lines()
                    .find(|line| line.starts_with(&prefix))
                    .unwrap_or_else(|| panic!("missing wait sample: {prefix}"))
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .to_owned()
            };
            (
                outcome,
                (
                    sample("count").parse::<u64>().unwrap(),
                    sample("sum").parse::<f64>().unwrap(),
                ),
            )
        })
        .collect()
}

fn assert_wait_delta(
    before: &WaitSamples,
    after: &WaitSamples,
    outcome: &'static str,
    count: u64,
    seconds: f64,
) {
    assert_eq!(
        after[outcome].0 - before[outcome].0,
        count,
        "{outcome} count"
    );
    let actual = after[outcome].1 - before[outcome].1;
    assert!(
        (actual - seconds).abs() < 1e-9,
        "{outcome} must add {seconds}s, measured {actual}s"
    );
}

#[allow(dead_code)]
mod object_coordinator {
    use crate as s3search;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/object_coordinator.rs"
    ));
}
use object_coordinator::TestStore;

struct Fixture {
    store: ObjectStoreBlob,
    backend: Arc<TestStore>,
    id: IndexId,
    budget: ImmutableIoBudget,
}

fn fixture(conditional: bool, encrypted: bool) -> Fixture {
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "index".into(),
    };
    let backend = Arc::new(TestStore::new());
    let budget = ImmutableIoBudget::with_concurrency(1).unwrap();
    let mut store =
        ObjectStoreBlob::with_limits(backend.clone(), 1, Duration::from_secs(30)).unwrap();
    if conditional {
        store = store.with_conditional_blobs();
    }
    if encrypted {
        let keys = Arc::new(
            LocalKeyManager::new(
                id.tenant.clone(),
                "synthetic:k1".into(),
                SecretKey::new([41; 32]),
            )
            .unwrap(),
        );
        store = store.with_encryption(Arc::new(EnvelopeCodec::new(keys)));
    }
    Fixture {
        store: store.with_shared_io_budget(&budget),
        backend,
        id,
        budget,
    }
}

fn key(id: &IndexId) -> String {
    format!(
        "v1/tenants/{}/indexes/{}/wal/{}",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    )
}

fn assert_io_metrics(metrics: &crate::metrics::Metrics, active: i64, pending: i64) {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for (kind, value) in [
        ("active_capacity", 1),
        ("active_in_use", active),
        ("pending_capacity", 2),
        ("pending_in_use", pending),
    ] {
        assert!(
            text.contains(&format!(
                "s3search_immutable_io_permits{{kind=\"{kind}\"}} {value}\n"
            )),
            "{kind} must be {value}"
        );
    }
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("s3search_immutable_io_permits{"))
            .count(),
        4
    );
}

fn rejection_samples(
    metrics: &crate::metrics::Metrics,
) -> BTreeMap<(&'static str, &'static str), u64> {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    let prefix = "s3search_conditional_operation_admission_rejections_total{";
    let samples = [
        ("read", "capacity"),
        ("read", "closed"),
        ("write", "capacity"),
        ("write", "closed"),
    ]
    .into_iter()
    .map(|(operation, reason)| {
        let operation_label = format!("operation=\"{operation}\"");
        let reason_label = format!("reason=\"{reason}\"");
        let matching: Vec<_> = text
            .lines()
            .filter(|line| {
                line.starts_with(prefix)
                    && line.contains(&operation_label)
                    && line.contains(&reason_label)
            })
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "missing or duplicate {operation}/{reason}"
        );
        let value = matching[0]
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        ((operation, reason), value)
    })
    .collect();
    assert_eq!(
        text.lines().filter(|line| line.starts_with(prefix)).count(),
        4
    );
    samples
}

fn assert_rejection_counts(
    samples: &BTreeMap<(&'static str, &'static str), u64>,
    read_capacity: u64,
    read_closed: u64,
    write_capacity: u64,
    write_closed: u64,
) {
    let expected = [
        (("read", "capacity"), read_capacity),
        (("read", "closed"), read_closed),
        (("write", "capacity"), write_capacity),
        (("write", "closed"), write_closed),
    ]
    .into_iter()
    .collect();
    assert_eq!(samples, &expected);
}

#[tokio::test]
async fn conditional_io_metrics_follow_real_operations_without_wait_queue() {
    let fixture = object_coordinator::Fixture::new("conditional_io_metrics").await;
    let operations = Arc::new(tokio::sync::Semaphore::new(1));
    let budget = ConditionalOperationBudget::from_shared_operations(operations.clone());
    let metrics = Arc::new(crate::metrics::Metrics::default());
    metrics
        .register_observed_conditional_operation_budget(&budget, 1)
        .unwrap();
    let metadata = crate::metadata::object::ObjectMetadata::new(
        fixture.store.clone(),
        &fixture.namespace,
        None,
    )
    .unwrap()
    .with_shared_conditional_budget(&budget);
    assert!(metadata.conditional_budget().shares_with(&budget));
    assert!(Arc::ptr_eq(
        &metadata.coordination_operation_budget(),
        &operations
    ));
    metadata
        .create_index(&fixture.id, &object_coordinator::schema())
        .await
        .unwrap();
    assert_rejection_counts(&rejection_samples(&metrics), 0, 0, 0, 0);
    let observe = |capacity, in_use| {
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for (kind, expected) in [("capacity", capacity), ("in_use", in_use)] {
            assert!(
                text.contains(&format!(
                    "s3search_conditional_operation_permits{{kind=\"{kind}\"}} {expected}\n"
                )),
                "{kind} must be {expected}"
            );
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("s3search_conditional_operation_permits{"))
                .count(),
            2
        );
    };
    observe(1, 0);

    let control = s3v_format::layout::coordination_context(
        &fixture.namespace,
        &fixture.id,
        s3v_format::layout::CoordinationKind::SlotControl,
    )
    .unwrap();
    let held = fixture.store.hold_get_at(Path::from(control.object_key), 0);
    let mut read = Box::pin(metadata.snapshot(&fixture.id));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut read => panic!("conditional read did not reach its provider gate: {result:?}")
        }
    })
    .await
    .expect("the admitted conditional GET must reach its provider gate");
    observe(1, 1);
    let reads_before = fixture.store.stats().get_calls;
    let error = metadata.snapshot(&fixture.id).await.unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(
        fixture.store.stats().get_calls,
        reads_before,
        "full conditional ownership must reject before another provider GET"
    );
    observe(1, 1);
    assert_rejection_counts(&rejection_samples(&metrics), 1, 0, 0, 0);

    held.release();
    read.await.unwrap();
    observe(1, 0);
    assert_rejection_counts(&rejection_samples(&metrics), 1, 0, 0, 0);
    let replacement = ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(2),
    ));
    let duplicate = metrics
        .register_observed_conditional_operation_budget(&replacement, 2)
        .unwrap_err();
    assert!(matches!(
        duplicate,
        Error::Invalid(message) if message == "conditional operation metrics registration failed"
    ));
    // Raw and full collectors overlap at the gauge descriptor. The real
    // registry must reject both attempts without attaching the replacement.
    assert!(matches!(
        metrics.register_conditional_operation_budget(&Arc::new(tokio::sync::Semaphore::new(2)), 2),
        Err(Error::Invalid(message)) if message == "conditional operation metrics registration failed"
    ));
    for error in [
        metrics
            .register_conditional_operation_budget(&operations, 0)
            .unwrap_err(),
        metrics
            .register_observed_conditional_operation_budget(&replacement, 0)
            .unwrap_err(),
    ] {
        assert!(matches!(
            error,
            Error::Invalid(message) if message == "conditional operation capacity must be positive"
        ));
    }
    assert_eq!(operations.available_permits(), 1);
    observe(1, 0);
    assert_rejection_counts(&rejection_samples(&metrics), 1, 0, 0, 0);

    // The failed registration must not attach this replacement budget either.
    let replacement_state = s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<EnvelopeCodec>>,
    )
    .unwrap()
    .with_shared_conditional_budget(&replacement);
    let replacement_permits = replacement.operations().try_acquire_many(2).unwrap();
    let reads_before = fixture.store.stats().get_calls;
    let error = replacement_state
        .read(&fixture.id, "head")
        .await
        .err()
        .unwrap();
    assert!(matches!(
        error,
        s3v_objstore::Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(fixture.store.stats().get_calls, reads_before);
    drop(replacement_permits);
    assert_rejection_counts(&rejection_samples(&metrics), 1, 0, 0, 0);

    // An event after a failed replacement registration confirms the original
    // weak observer is still installed and its counter was not reset.
    let reads_before = fixture.store.stats().get_calls;
    operations.close();
    let error = metadata.snapshot(&fixture.id).await.unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(fixture.store.stats().get_calls, reads_before);
    observe(1, 0);
    assert_rejection_counts(&rejection_samples(&metrics), 1, 1, 0, 0);
    let weak_metrics = Arc::downgrade(&metrics);
    drop(metrics);
    assert!(
        weak_metrics.upgrade().is_none(),
        "the budget must not keep its metrics registry alive"
    );
}

#[test]
fn raw_conditional_registration_remains_gauge_only() {
    let metrics = crate::metrics::Metrics::default();
    let operations = Arc::new(tokio::sync::Semaphore::new(64));
    metrics
        .register_conditional_operation_budget(&operations, 64)
        .unwrap();
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for (kind, value) in [("capacity", 64), ("in_use", 0)] {
        assert!(text.contains(&format!(
            "s3search_conditional_operation_permits{{kind=\"{kind}\"}} {value}\n"
        )));
    }
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("s3search_conditional_operation_permits{"))
            .count(),
        2
    );
    assert!(
        !text.contains("s3search_conditional_operation_admission_rejections_total"),
        "raw registration cannot publish the unobserved rejection family"
    );
}

#[tokio::test]
async fn conditional_write_rejections_preserve_retry_conflict_and_closed_outcomes() {
    let fixture = object_coordinator::Fixture::new("conditional_write_admission").await;
    let operations = Arc::new(tokio::sync::Semaphore::new(1));
    let budget = ConditionalOperationBudget::from_shared_operations(operations.clone());
    let metrics = Arc::new(crate::metrics::Metrics::default());
    metrics
        .register_observed_conditional_operation_budget(&budget, 1)
        .unwrap();
    let state = s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<EnvelopeCodec>>,
    )
    .unwrap()
    .with_shared_conditional_budget(&budget);
    let held = operations.try_acquire().unwrap();
    let before = fixture.store.stats();
    let error = state
        .write(&fixture.id, "head", None, Bytes::from_static(b"first"))
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        s3v_objstore::Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(
        fixture.store.stats(),
        before,
        "no admission means no provider call"
    );
    let error = state
        .write(
            &fixture.id,
            "head",
            None,
            Bytes::from(vec![0; s3v_proto::MAX_BATCH_BYTES]),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        s3v_objstore::Error::Capacity(message) if message == "object coordination size"
    ));
    assert_eq!(fixture.store.stats(), before);
    assert_rejection_counts(&rejection_samples(&metrics), 0, 0, 1, 0);

    drop(held);
    fixture.store.reset_stats();
    assert!(
        state
            .write(&fixture.id, "head", None, Bytes::from_static(b"first"),)
            .await
            .unwrap(),
        "the previously unadmitted write must be retryable after release"
    );
    let predecessor = state.read(&fixture.id, "head").await.unwrap().unwrap();
    assert_eq!(predecessor.bytes, Bytes::from_static(b"first"));
    assert!(
        state
            .write(
                &fixture.id,
                "head",
                Some(&predecessor),
                Bytes::from_static(b"second"),
            )
            .await
            .unwrap()
    );
    assert!(
        !state
            .write(
                &fixture.id,
                "head",
                Some(&predecessor),
                Bytes::from_static(b"stale"),
            )
            .await
            .unwrap(),
        "a definitive optimistic conflict is not an admission rejection"
    );
    assert_eq!(fixture.store.stats().get_calls, 1);
    assert_eq!(fixture.store.stats().put_calls, 3);
    assert_eq!(fixture.store.stats().conditional_rejections, 1);
    assert_rejection_counts(&rejection_samples(&metrics), 0, 0, 1, 0);

    let before = fixture.store.stats();
    operations.close();
    for error in [
        state.read(&fixture.id, "head").await.err().unwrap(),
        state
            .write(
                &fixture.id,
                "head",
                Some(&predecessor),
                Bytes::from_static(b"closed"),
            )
            .await
            .unwrap_err(),
    ] {
        assert!(matches!(
            error,
            s3v_objstore::Error::Capacity(message) if message == "object coordination operations"
        ));
    }
    assert_eq!(fixture.store.stats(), before);
    assert_rejection_counts(&rejection_samples(&metrics), 0, 1, 1, 1);
}

struct CloseOnArmedEncryption {
    codec: Arc<EnvelopeCodec>,
    budget: ConditionalOperationBudget,
    armed: std::sync::atomic::AtomicBool,
}

#[async_trait::async_trait]
impl s3v_objstore::ObjectCipher for CloseOnArmedEncryption {
    async fn encrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        plaintext: &[u8],
    ) -> s3v_objstore::Result<Bytes> {
        let encoded =
            s3v_objstore::ObjectCipher::encrypt(self.codec.as_ref(), context, plaintext).await?;
        if self.armed.load(std::sync::atomic::Ordering::SeqCst) {
            self.budget.operations().close();
        }
        Ok(encoded)
    }

    async fn decrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: Bytes,
    ) -> s3v_objstore::Result<Bytes> {
        s3v_objstore::ObjectCipher::decrypt(self.codec.as_ref(), context, encoded).await
    }

    fn inspect(encoded: &[u8]) -> s3v_objstore::Result<s3v_objstore::CipherIdentity> {
        <EnvelopeCodec as s3v_objstore::ObjectCipher>::inspect(encoded)
    }
}

#[tokio::test]
async fn closed_reconciliation_preserves_unknown_outcome_without_provider_read() {
    let fixture = object_coordinator::Fixture::new("closed_conditional_reconciliation").await;
    let keys = Arc::new(
        LocalKeyManager::new(
            fixture.id.tenant.clone(),
            "synthetic:k1".into(),
            SecretKey::new([41; 32]),
        )
        .unwrap(),
    );
    let budget = ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(1),
    ));
    let metrics = Arc::new(crate::metrics::Metrics::default());
    metrics
        .register_observed_conditional_operation_budget(&budget, 1)
        .unwrap();
    let codec = Arc::new(CloseOnArmedEncryption {
        codec: Arc::new(EnvelopeCodec::new(keys)),
        budget: budget.clone(),
        armed: std::sync::atomic::AtomicBool::new(false),
    });
    let state = s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        Some(codec.clone()),
    )
    .unwrap()
    .with_shared_conditional_budget(&budget);
    assert!(
        state
            .write(&fixture.id, "head", None, Bytes::from_static(b"first"),)
            .await
            .unwrap()
    );
    let predecessor = state.read(&fixture.id, "head").await.unwrap().unwrap();
    assert_eq!(predecessor.bytes, Bytes::from_static(b"first"));
    assert_rejection_counts(&rejection_samples(&metrics), 0, 0, 0, 0);

    // Close only after encryption has returned. The actual PUT is admitted and
    // applied, its response is lost, then reconciliation tries its own read.
    fixture.store.uncertain_commit(false);
    codec.armed.store(true, std::sync::atomic::Ordering::SeqCst);
    let before = fixture.store.stats();
    let error = state
        .write(
            &fixture.id,
            "head",
            Some(&predecessor),
            Bytes::from_static(b"second"),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, s3v_objstore::Error::UnknownOutcome));
    let after = fixture.store.stats();
    assert_eq!(
        after.put_calls,
        before.put_calls + 1,
        "the original PUT ran"
    );
    assert_eq!(after.applied_faults, before.applied_faults + 1);
    assert_eq!(
        after.get_calls, before.get_calls,
        "the closed reconciliation admission cannot issue another GET"
    );
    assert_rejection_counts(&rejection_samples(&metrics), 0, 1, 0, 0);
    assert_eq!(
        budget.operations().available_permits(),
        1,
        "the original write permit is released after the ambiguous response"
    );
}

#[tokio::test(start_paused = true)]
async fn immutable_io_metrics_follow_owned_capacity_and_recovery() {
    let fixture = fixture(true, false);
    let metrics = crate::metrics::Metrics::default();
    metrics
        .register_immutable_io_budget(&fixture.store.io_budget())
        .unwrap();
    assert_io_metrics(&metrics, 0, 0);

    let payload = Bytes::from_static(b"immutable io metric observation");
    let reference = fixture
        .store
        .put(&key(&fixture.id), payload.clone())
        .await
        .unwrap();
    let held = fixture
        .backend
        .hold_get_at(Path::from(reference.key.clone()), 0);
    let mut reader = Box::pin(fixture.store.get(&reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut reader => panic!("active read did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the budgeted read must reach its provider gate");
    assert_io_metrics(&metrics, 1, 1);

    let mut queued = Box::pin(fixture.store.get(&reference));
    assert!(futures::poll!(&mut queued).is_pending());
    assert_io_metrics(&metrics, 1, 2);
    let reads_before = fixture.backend.stats().get_calls;
    let error = fixture.store.get(&reference).await.unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == "storage pending operation limit"
    ));
    assert_eq!(
        fixture.backend.stats().get_calls,
        reads_before,
        "full pending admission must reject before another provider read"
    );
    drop(queued);
    assert_io_metrics(&metrics, 1, 1);

    held.release();
    assert_eq!(reader.await.unwrap(), payload);
    assert_io_metrics(&metrics, 0, 0);

    // A different adapter sharing the owner reports through the same collector.
    let sibling =
        ObjectStoreBlob::new(fixture.backend.clone()).with_shared_io_budget(&fixture.budget);
    assert!(sibling.shares_io_budget(&fixture.budget));
    let held = fixture
        .backend
        .hold_get_at(Path::from(reference.key.clone()), 0);
    let mut sibling_reader = Box::pin(sibling.get(&reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut sibling_reader => panic!("sibling read did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the sibling must share the monitored owner");
    assert_io_metrics(&metrics, 1, 1);
    let before_active_cancellation = wait_samples(&metrics);
    assert_eq!(before_active_cancellation["cancelled"].0, 1);
    assert!(before_active_cancellation["acquired"].0 > 0);
    drop(sibling_reader);
    assert_io_metrics(&metrics, 0, 0);
    assert_eq!(wait_samples(&metrics), before_active_cancellation);

    // Duplicate attachment cannot replace the owner's capacity or attribution.
    let alternative = ImmutableIoBudget::with_concurrency(3).unwrap();
    assert!(matches!(
        metrics.register_immutable_io_budget(&alternative),
        Err(Error::Invalid(_))
    ));
    assert_io_metrics(&metrics, 0, 0);
}

#[tokio::test(start_paused = true)]
async fn immutable_io_wait_metrics_follow_shared_owner_outcomes() {
    let fixture = fixture(true, false);
    let metrics = crate::metrics::Metrics::default();
    metrics
        .register_immutable_io_budget(&fixture.store.io_budget())
        .unwrap();
    let initial = wait_samples(&metrics);
    for outcome in ["acquired", "deadline", "cancelled", "closed"] {
        assert_eq!(initial[outcome], (0, 0.0), "{outcome} starts idle");
    }

    let payload = Bytes::from_static(b"immutable active wait observation");
    let reference = fixture
        .store
        .put(&key(&fixture.id), payload.clone())
        .await
        .unwrap();
    let after_write = wait_samples(&metrics);
    assert_wait_delta(&initial, &after_write, "acquired", 1, 0.0);

    // This holder has a longer outer deadline than the 30-second queued reader.
    // It keeps active ownership without timing out during the event sequence.
    let holder = ObjectStoreBlob::with_limits(fixture.backend.clone(), 1, Duration::from_secs(60))
        .unwrap()
        .with_shared_io_budget(&fixture.budget);
    let held = fixture
        .backend
        .hold_get_at(Path::from(reference.key.clone()), 0);
    let mut active = Box::pin(holder.get(&reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut active => panic!("active holder did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the holder must enter the provider");
    let reads_before = fixture.backend.stats().get_calls;
    let inventory = s3v_objstore::ObjectStoreBlob::with_limits(
        fixture.backend.clone(),
        1,
        Duration::from_secs(30),
    )
    .unwrap()
    .with_shared_io_budget(&fixture.budget)
    .for_inventory();
    let mut queued = Box::pin(inventory.get(&reference));
    assert!(futures::poll!(&mut queued).is_pending());
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    tokio::time::advance(Duration::from_secs(7)).await;
    assert!(futures::poll!(&mut queued).is_pending());

    let before = wait_samples(&metrics);
    held.release();
    assert_eq!(active.await.unwrap(), payload);
    assert_eq!(queued.await.unwrap(), payload);
    let after = wait_samples(&metrics);
    assert_wait_delta(&before, &after, "acquired", 1, 7.0);

    let held = fixture
        .backend
        .hold_get_at(Path::from(reference.key.clone()), 0);
    let mut active = Box::pin(holder.get(&reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut active => panic!("next holder did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the next holder must enter the provider");
    let reads_before = fixture.backend.stats().get_calls;
    let mut queued = Box::pin(inventory.get(&reference));
    assert!(futures::poll!(&mut queued).is_pending());
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    tokio::time::advance(Duration::from_secs(3)).await;
    assert!(futures::poll!(&mut queued).is_pending());
    let before = wait_samples(&metrics);
    drop(queued);
    let after = wait_samples(&metrics);
    assert_wait_delta(&before, &after, "cancelled", 1, 3.0);
    assert_eq!(fixture.backend.stats().get_calls, reads_before);

    // Cancellation restored pending admission, so this future reaches the same
    // original active deadline and retains its read-specific typed error.
    let mut queued = Box::pin(inventory.get(&reference));
    assert!(futures::poll!(&mut queued).is_pending());
    let before = wait_samples(&metrics);
    tokio::time::advance(Duration::from_secs(30)).await;
    assert!(matches!(
        queued.await,
        Err(s3v_objstore::Error::Dependency(message)) if message == "object read deadline exceeded"
    ));
    let after = wait_samples(&metrics);
    assert_wait_delta(&before, &after, "deadline", 1, 30.0);
    assert_eq!(fixture.backend.stats().get_calls, reads_before);

    // Full pending admission rejects without either a provider read or an
    // invented active-wait observation.
    let mut queued = Box::pin(inventory.get(&reference));
    assert!(futures::poll!(&mut queued).is_pending());
    let before = wait_samples(&metrics);
    assert!(matches!(
        fixture.store.get(&reference).await,
        Err(Error::Capacity(message)) if message == "storage pending operation limit"
    ));
    assert_eq!(wait_samples(&metrics), before);
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    drop(queued);

    held.release();
    assert_eq!(active.await.unwrap(), payload);
    let reads_before = fixture.backend.stats().get_calls;
    fixture.budget.active_owner().close();
    let before = wait_samples(&metrics);
    assert!(matches!(
        fixture.store.get(&reference).await,
        Err(Error::Dependency(message)) if message == "storage is closed"
    ));
    let after = wait_samples(&metrics);
    assert_wait_delta(&before, &after, "closed", 1, 0.0);
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
}

#[tokio::test]
async fn preparation_interval_allows_independent_object_progress() {
    for conditional in [false, true] {
        let fixture = fixture(conditional, true);
        let prepared = fixture
            .store
            .prepare_put(&key(&fixture.id), Bytes::from_static(b"first"))
            .await
            .unwrap();

        // Holding here models the caller's durable metadata-reservation wait.
        // Independent work must not wait on the returned preparation's lock.
        let other = tokio::time::timeout(
            Duration::from_secs(2),
            fixture
                .store
                .put(&key(&fixture.id), Bytes::from_static(b"second")),
        )
        .await
        .unwrap_or_else(|_| panic!("independent upload blocked: conditional={conditional}"))
        .unwrap();
        assert_eq!(
            fixture.store.get(&other).await.unwrap(),
            Bytes::from_static(b"second")
        );
        fixture.store.put_prepared(prepared).await.unwrap();
        assert_eq!(fixture.backend.stats().put_calls, 2);
    }
}

#[tokio::test(start_paused = true)]
async fn encrypted_preparation_respects_active_limit_and_its_deadline() {
    let fixture = fixture(false, true);
    let existing = fixture
        .store
        .put(&key(&fixture.id), Bytes::from_static(b"existing"))
        .await
        .unwrap();
    let held = fixture
        .backend
        .hold_get_at(Path::from(existing.key.clone()), 0);
    let mut reader = Box::pin(fixture.store.get(&existing));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut reader => panic!("active read did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("active read did not reach its controlled gate");
    let reads_before = fixture.backend.stats().get_calls;

    let deferred_key = key(&fixture.id);
    let mut preparation = Box::pin(
        fixture
            .store
            .prepare_put(&deferred_key, Bytes::from_static(b"deferred")),
    );
    let _ = poll!(&mut preparation);
    assert_eq!(
        fixture.backend.stats().get_calls,
        reads_before,
        "preparation must not start another backend read while the active read is held"
    );
    assert!(matches!(
        fixture.store.get(&existing).await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    tokio::time::advance(Duration::from_secs(31)).await;
    assert!(matches!(preparation.await, Err(Error::Dependency(_))));
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    {
        let cancelled_key = key(&fixture.id);
        let mut cancelled = Box::pin(
            fixture
                .store
                .prepare_put(&cancelled_key, Bytes::from_static(b"cancelled")),
        );
        let _ = poll!(&mut cancelled);
        assert_eq!(fixture.backend.stats().get_calls, reads_before);
    }
    {
        let replacement_key = key(&fixture.id);
        let mut replacement = Box::pin(
            fixture
                .store
                .prepare_put(&replacement_key, Bytes::from_static(b"replacement")),
        );
        assert!(
            poll!(&mut replacement).is_pending(),
            "cancelled preparation must release its pending admission"
        );
        assert_eq!(fixture.backend.stats().get_calls, reads_before);
    }
    assert!(matches!(reader.await, Err(Error::Dependency(_))));
    held.release();

    // Once the earlier operations release their guards, normal preparation
    // completes under the real clock and still publishes the exact reference.
    tokio::time::resume();
    let prepared = fixture
        .store
        .prepare_put(&key(&fixture.id), Bytes::from_static(b"after"))
        .await
        .unwrap();
    let reference = fixture.store.put_prepared(prepared).await.unwrap();
    assert_eq!(
        fixture.store.get(&reference).await.unwrap(),
        Bytes::from_static(b"after")
    );
}

#[tokio::test]
async fn separately_prepared_ciphertext_cannot_replace_an_exact_winner() {
    for conditional in [false, true] {
        let fixture = fixture(conditional, true);
        let upload_key = key(&fixture.id);
        let first = fixture
            .store
            .prepare_put(&upload_key, Bytes::from_static(b"same plaintext"))
            .await
            .unwrap();
        let second = fixture
            .store
            .prepare_put(&upload_key, Bytes::from_static(b"same plaintext"))
            .await
            .unwrap();
        assert_ne!(first.encoded(), second.encoded());

        let winner = fixture.store.put_prepared(first).await.unwrap();
        assert!(matches!(
            fixture.store.put_prepared(second).await,
            Err(Error::IdempotencyConflict)
        ));
        assert_eq!(
            fixture.store.get(&winner).await.unwrap(),
            Bytes::from_static(b"same plaintext")
        );
        assert_eq!(fixture.backend.stats().put_calls, 1);
    }
}

#[tokio::test]
async fn publication_and_delete_preserve_progress_when_encrypted_preparation_blocks() {
    for conditional in [false, true] {
        let fixture = fixture(conditional, true);
        let deleted_reference = fixture
            .store
            .put(&key(&fixture.id), Bytes::from_static(b"delete me"))
            .await
            .unwrap();
        let upload_key = key(&fixture.id);
        let held = fixture
            .backend
            .hold_get_at(Path::from(upload_key.clone()), 0);
        let mut publisher = Box::pin(
            fixture
                .store
                .put(&upload_key, Bytes::from_static(b"publish me")),
        );
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                _ = held.entered.notified() => {}
                result = &mut publisher => panic!("preparation did not reach the held read: {result:?}")
            }
        })
        .await
        .expect("preparation did not reach its controlled read");

        let mut deletion = Box::pin(fixture.store.delete(&fixture.id, &deleted_reference));
        assert!(
            poll!(&mut deletion).is_pending(),
            "deletion must wait behind the active direct publication: conditional={conditional}"
        );
        let reads_before = fixture.backend.stats().get_calls;
        assert!(matches!(
            fixture.store.get(&deleted_reference).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(fixture.backend.stats().get_calls, reads_before);

        held.release();
        let (published, deleted) = tokio::time::timeout(
            Duration::from_secs(2),
            futures::future::join(publisher, deletion),
        )
        .await
        .unwrap_or_else(|_| {
            panic!("publication and deletion did not both finish: conditional={conditional}")
        });
        let published = published.unwrap();
        deleted.unwrap();
        assert_eq!(
            fixture.store.get(&published).await.unwrap(),
            Bytes::from_static(b"publish me")
        );
        assert!(matches!(
            fixture.store.get(&deleted_reference).await,
            Err(Error::Corrupt(_))
        ));
    }
}

#[tokio::test(start_paused = true)]
async fn immutable_io_wait_metrics_exclude_prepared_caller_holds_and_rechecks() {
    for (conditional, same_payload) in [(false, false), (false, true), (true, false), (true, true)]
    {
        let fixture = fixture(conditional, false);
        let metrics = crate::metrics::Metrics::default();
        metrics
            .register_immutable_io_budget(&fixture.store.io_budget())
            .unwrap();
        let upload_key = key(&fixture.id);
        let prepared_payload = Bytes::from_static(b"first representation");
        let prepared = fixture
            .store
            .prepare_put(&upload_key, prepared_payload.clone())
            .await
            .unwrap();
        let after_preparation = wait_samples(&metrics);
        assert_io_metrics(&metrics, 0, 1);

        // Caller-held preparation retains pending admission, not active I/O or
        // active-wait duration. This models an intervening metadata reservation.
        tokio::time::advance(Duration::from_secs(4)).await;
        assert_eq!(wait_samples(&metrics), after_preparation);
        assert_io_metrics(&metrics, 0, 1);
        let winner_payload = if same_payload {
            prepared_payload
        } else {
            Bytes::from_static(b"different representation")
        };
        let winner = fixture
            .store
            .put(&upload_key, winner_payload.clone())
            .await
            .unwrap();
        let after_winner = wait_samples(&metrics);
        assert_wait_delta(&after_preparation, &after_winner, "acquired", 1, 0.0);

        let holder =
            ObjectStoreBlob::with_limits(fixture.backend.clone(), 1, Duration::from_secs(60))
                .unwrap()
                .with_shared_io_budget(&fixture.budget);
        let held = fixture
            .backend
            .hold_get_at(Path::from(upload_key.clone()), 0);
        let mut active = Box::pin(holder.get(&winner));
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                _ = held.entered.notified() => {}
                result = &mut active => panic!("holder did not reach its gate: {result:?}")
            }
        })
        .await
        .expect("the holder must enter the provider");
        assert_io_metrics(&metrics, 1, 2);
        let before_publication = wait_samples(&metrics);
        let mut publication = Box::pin(fixture.store.put_prepared(prepared));
        assert!(futures::poll!(&mut publication).is_pending());
        let reads_before = fixture.backend.stats().get_calls;
        tokio::time::advance(Duration::from_secs(5)).await;
        assert!(futures::poll!(&mut publication).is_pending());
        assert_eq!(fixture.backend.stats().get_calls, reads_before);

        held.release();
        assert_eq!(active.await.unwrap(), winner_payload);
        let result = publication.await;
        if same_payload {
            assert_eq!(result.unwrap(), winner);
        } else {
            assert!(matches!(result, Err(Error::IdempotencyConflict)));
        }
        assert_eq!(
            fixture.backend.stats().put_calls,
            1,
            "reconciliation must neither overwrite nor duplicate the winner"
        );
        let after_publication = wait_samples(&metrics);
        assert_wait_delta(&before_publication, &after_publication, "acquired", 1, 5.0);
    }
}

#[tokio::test]
async fn prepared_upload_preserves_same_key_outcomes_after_preparation() {
    for (conditional, same_payload) in [(false, false), (true, false), (true, true)] {
        let fixture = fixture(conditional, false);
        let upload_key = key(&fixture.id);
        let prepared = fixture
            .store
            .prepare_put(&upload_key, Bytes::from_static(b"first"))
            .await
            .unwrap();
        let second = if same_payload {
            Bytes::from_static(b"first")
        } else {
            Bytes::from_static(b"second")
        };
        let existing = tokio::time::timeout(
            Duration::from_secs(2),
            fixture.store.put(&upload_key, second.clone()),
        )
        .await
        .unwrap_or_else(|_| panic!("second writer was blocked: conditional={conditional}"))
        .unwrap();
        let result = fixture.store.put_prepared(prepared).await;
        if same_payload {
            assert_eq!(result.unwrap(), existing);
        } else {
            assert!(matches!(result, Err(Error::IdempotencyConflict)));
        }
        assert_eq!(fixture.store.get(&existing).await.unwrap(), second);
        assert_eq!(
            fixture.backend.stats().put_calls,
            1,
            "a deferred publication must not overwrite or duplicate the winner"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn prepared_active_wait_cancels_without_retaining_admission() {
    let fixture = fixture(false, false);
    let existing = fixture
        .store
        .put(&key(&fixture.id), Bytes::from_static(b"existing"))
        .await
        .unwrap();
    let prepared = fixture
        .store
        .prepare_put(&key(&fixture.id), Bytes::from_static(b"cancelled"))
        .await
        .unwrap();
    let held = fixture
        .backend
        .hold_get_at(Path::from(existing.key.clone()), 0);
    let mut reader = Box::pin(fixture.store.get(&existing));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut reader => panic!("active read did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("active read did not reach its controlled gate");
    {
        let mut publication = Box::pin(fixture.store.put_prepared(prepared));
        assert!(poll!(&mut publication).is_pending());
        let reads_before = fixture.backend.stats().get_calls;
        assert!(matches!(
            fixture.store.get(&existing).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(fixture.backend.stats().get_calls, reads_before);
        // Dropping this active wait must release pending admission so another
        // operation can enqueue while the reader keeps active capacity occupied.
    }
    {
        let replacement_key = key(&fixture.id);
        let mut replacement = Box::pin(
            fixture
                .store
                .prepare_put(&replacement_key, Bytes::from_static(b"replacement")),
        );
        assert!(
            poll!(&mut replacement).is_pending(),
            "cancelled publication must restore pending admission"
        );
    }
    held.release();
    assert_eq!(reader.await.unwrap(), Bytes::from_static(b"existing"));
    let replacement = fixture
        .store
        .put(&key(&fixture.id), Bytes::from_static(b"replacement"))
        .await
        .unwrap();
    assert_eq!(
        fixture.store.get(&replacement).await.unwrap(),
        Bytes::from_static(b"replacement")
    );
}

#[tokio::test(start_paused = true)]
async fn prepared_active_wait_and_prior_expiry_keep_their_error_contracts() {
    let fixture = fixture(false, false);
    let existing = fixture
        .store
        .put(&key(&fixture.id), Bytes::from_static(b"existing"))
        .await
        .unwrap();
    let prepared = fixture
        .store
        .prepare_put(&key(&fixture.id), Bytes::from_static(b"deferred"))
        .await
        .unwrap();
    let held = fixture
        .backend
        .hold_get_at(Path::from(existing.key.clone()), 0);
    let mut reader = Box::pin(fixture.store.get(&existing));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut reader => panic!("active read did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("active read did not reach its controlled gate");
    let mut publication = Box::pin(fixture.store.put_prepared(prepared));
    assert!(poll!(&mut publication).is_pending());
    let reads_before = fixture.backend.stats().get_calls;

    tokio::time::advance(Duration::from_secs(31)).await;
    assert!(matches!(publication.await, Err(Error::UnknownOutcome)));
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    assert!(matches!(reader.await, Err(Error::Dependency(_))));
    held.release();

    let prepared = fixture
        .store
        .prepare_put(&key(&fixture.id), Bytes::from_static(b"expired"))
        .await
        .unwrap();
    tokio::time::advance(Duration::from_secs(31)).await;
    assert!(matches!(
        fixture.store.put_prepared(prepared).await,
        Err(Error::Dependency(_))
    ));
    let after = fixture
        .store
        .put(&key(&fixture.id), Bytes::from_static(b"after"))
        .await
        .unwrap();
    assert_eq!(
        fixture.store.get(&after).await.unwrap(),
        Bytes::from_static(b"after")
    );
}

#[tokio::test(start_paused = true)]
async fn raw_readiness_head_retains_ownership_until_response_or_deadline() {
    let fixture = fixture(false, false);
    let budget = fixture.budget.with_raw_read_sharing(true);
    let store = fixture.store.with_shared_io_budget(&budget);
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let key = Path::from("health/inventory");
    fixture
        .backend
        .put(&key, Bytes::from_static(b"ready").into())
        .await
        .unwrap();
    let held = fixture.backend.hold_get_at(key.clone(), 0);
    let mut first = Box::pin(store.probe(&key));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut first => panic!("first HEAD did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the raw-read-enabled HEAD must enter its provider gate");
    assert_io_metrics(&metrics, 1, 1);
    let reads_before = fixture.backend.stats().get_calls;

    let mut cancelled = Box::pin(store.probe(&key));
    assert!(futures::poll!(&mut cancelled).is_pending());
    assert_eq!(
        budget.pending_owner().available_permits(),
        0,
        "cancelled HEAD queue"
    );
    assert_io_metrics(&metrics, 1, 2);
    assert!(matches!(
        store.probe(&key).await,
        Err(Error::Dependency(message)) if message == "object readiness check failed"
    ));
    assert_eq!(
        fixture.backend.stats().get_calls,
        reads_before,
        "pending rejection must not enter another raw HEAD"
    );
    let before_cancellation = wait_samples(&metrics);
    drop(cancelled);
    assert_io_metrics(&metrics, 1, 1);
    assert_wait_delta(
        &before_cancellation,
        &wait_samples(&metrics),
        "cancelled",
        1,
        0.0,
    );

    let mut timed = Box::pin(store.probe(&key));
    assert!(futures::poll!(&mut timed).is_pending());
    assert_io_metrics(&metrics, 1, 2);
    let before_deadline = wait_samples(&metrics);
    tokio::time::advance(Duration::from_secs(1)).await;
    assert!(matches!(
        timed.await,
        Err(Error::Dependency(message)) if message == "object readiness check failed"
    ));
    let after_deadline = wait_samples(&metrics);
    assert_wait_delta(&before_deadline, &after_deadline, "deadline", 1, 1.0);
    assert_eq!(fixture.backend.stats().get_calls, reads_before);
    assert_io_metrics(&metrics, 1, 1);

    held.release();
    first.await.unwrap();
    assert_io_metrics(&metrics, 0, 0);
    assert_eq!(wait_samples(&metrics), after_deadline);
    store.probe(&key).await.unwrap();
    assert_eq!(fixture.backend.stats().get_calls, reads_before + 1);
    assert_io_metrics(&metrics, 0, 0);
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);
}

#[tokio::test(start_paused = true)]
async fn raw_read_sharing_keeps_retirement_delete_in_one_immutable_operation() {
    let fixture = fixture(false, false);
    let budget = fixture.budget.with_raw_read_sharing(true);
    let store = fixture.store.with_shared_io_budget(&budget);
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let reference = store
        .put(&key(&fixture.id), Bytes::from_static(b"retire me"))
        .await
        .unwrap();
    let after_put = wait_samples(&metrics);
    let reads_after_put = fixture.backend.stats().get_calls;
    let held = fixture.backend.hold_delete_after(0);
    let mut deletion = Box::pin(store.delete(&fixture.id, &reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut deletion => panic!("identity-read/delete did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("retirement identity validation and delete must reach their gate");
    assert_eq!(fixture.backend.stats().get_calls, reads_after_put + 1);
    assert_eq!(fixture.backend.stats().delete_calls, 1);
    // The identity read and physical delete are one existing active acquisition;
    // raw-read sharing must not add a nested owner or a second wait event.
    let after_entry = wait_samples(&metrics);
    assert_wait_delta(&after_put, &after_entry, "acquired", 1, 0.0);
    assert_io_metrics(&metrics, 1, 1);
    assert_eq!(fixture.backend.deleted_targets(), Vec::<String>::new());

    tokio::time::advance(Duration::from_secs(30)).await;
    assert!(matches!(deletion.await, Err(Error::UnknownOutcome)));
    // The operation stays UnknownOutcome; timeout adds no wait outcome or charge.
    assert_eq!(wait_samples(&metrics), after_entry);
    assert_io_metrics(&metrics, 0, 0);
    // A local timeout does not establish whether the provider delete completed.
    // A fresh controlled operation must nevertheless regain all ownership.
    store.delete(&fixture.id, &reference).await.unwrap();
    assert_eq!(fixture.backend.stats().delete_calls, 2);
    assert_eq!(fixture.backend.deleted_targets(), vec![reference.key]);
    assert_wait_delta(&after_put, &wait_samples(&metrics), "acquired", 2, 0.0);
    assert_io_metrics(&metrics, 0, 0);
}

#[tokio::test]
async fn raw_readiness_http_timeout_cancels_acquired_head_without_retry() {
    let fixture = fixture(false, false);
    let budget = fixture.budget.with_raw_read_sharing(true);
    let store = Arc::new(fixture.store.with_shared_io_budget(&budget));
    let metrics = Arc::new(crate::metrics::Metrics::default());
    metrics.register_immutable_io_budget(&budget).unwrap();
    let key = Path::from("health/inventory");
    fixture
        .backend
        .put(&key, Bytes::from_static(b"ready").into())
        .await
        .unwrap();
    let held = fixture.backend.hold_get_at(key.clone(), 0);
    let ready: crate::metrics::Readiness = Arc::new({
        let store = store.clone();
        move || {
            let (store, key) = (store.clone(), key.clone());
            Box::pin(async move { store.probe(&key).await })
        }
    });
    let server = crate::metrics::MetricsServer::bind_with_readiness(
        "127.0.0.1:0".parse().unwrap(),
        metrics.clone(),
        Some(ready),
    )
    .await
    .unwrap();
    let before = wait_samples(&metrics);
    let mut request = tokio::spawn(crate::metrics::parser_tests::probe(
        server.local_addr(),
        "/readyz",
    ));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut request => panic!("HEAD did not reach the actual readiness gate: {result:?}")
        }
    })
    .await
    .expect("the production HTTP timeout must enclose this acquired HEAD");
    assert_io_metrics(&metrics, 1, 1);
    assert_eq!(fixture.backend.stats().get_calls, 1);

    let response = tokio::time::timeout(Duration::from_secs(2), request)
        .await
        .expect("outer HTTP readiness timeout must remain bounded")
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 503 Service Unavailable"));
    assert!(response.ends_with("unready\n"));
    let after = wait_samples(&metrics);
    assert_eq!(after["acquired"].0, before["acquired"].0 + 1);
    assert_eq!(after["cancelled"], (0, 0.0));
    assert_eq!(after["deadline"], (0, 0.0));
    assert_eq!(after["closed"], (0, 0.0));
    assert_eq!(fixture.backend.stats().get_calls, 1);
    assert_io_metrics(&metrics, 0, 0);
    server.shutdown().await.unwrap();
    // The controlled gate was cancelled locally, not a remote completion result.
}

fn cleanup_metadata(
    backend: Arc<dyn object_store::ObjectStore>,
    immutable_io: &ImmutableIoBudget,
) -> Arc<crate::metadata::object::ObjectMetadata> {
    let metadata =
        crate::metadata::object::ObjectMetadata::new(backend, "startup_probe_cleanup", None)
            .unwrap()
            .with_shared_coordination_operations(Arc::new(tokio::sync::Semaphore::new(2)));
    // Attaching cleanup I/O must preserve the slot control's conditional owner.
    let conditional_owner = metadata.coordination_operation_budget();
    let metadata = metadata.with_shared_immutable_io_budget(immutable_io);
    assert!(Arc::ptr_eq(
        &conditional_owner,
        &metadata.coordination_operation_budget()
    ));
    assert!(metadata.shares_cleanup_io_budget(immutable_io));
    Arc::new(metadata)
}

#[derive(Clone, Copy, Debug)]
enum ConditionalProbeInterference {
    Create,
    Update,
    StaleUpdate,
}

/// A controlled provider violation for startup's enforcement checks only.
/// Normal delegated reads, writes and deletion still reach the real TestStore.
#[derive(Debug)]
struct NonEnforcingProbeStore {
    inner: Arc<TestStore>,
    interference: ConditionalProbeInterference,
    update_calls: std::sync::atomic::AtomicUsize,
    enforce: std::sync::atomic::AtomicBool,
}

impl std::fmt::Display for NonEnforcingProbeStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("non-enforcing startup probe test store")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for NonEnforcingProbeStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: object_store::PutPayload,
        mut options: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        if !self.enforce.load(std::sync::atomic::Ordering::SeqCst) {
            let violate = match &options.mode {
                object_store::PutMode::Create => {
                    matches!(self.interference, ConditionalProbeInterference::Create)
                }
                object_store::PutMode::Update(_) => {
                    let call = self
                        .update_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    match self.interference {
                        ConditionalProbeInterference::Update => call < 2,
                        ConditionalProbeInterference::StaleUpdate => call == 2,
                        ConditionalProbeInterference::Create => false,
                    }
                }
                object_store::PutMode::Overwrite => false,
            };
            if violate {
                options.mode = object_store::PutMode::Overwrite;
            }
        }
        object_store::ObjectStore::put_opts(self.inner.as_ref(), location, payload, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        object_store::ObjectStore::get_opts(self.inner.as_ref(), location, options).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        object_store::ObjectStore::delete_stream(self.inner.as_ref(), locations)
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        object_store::ObjectStore::put_multipart_opts(self.inner.as_ref(), location, options).await
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        object_store::ObjectStore::list(self.inner.as_ref(), prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<object_store::ListResult> {
        object_store::ObjectStore::list_with_delimiter(self.inner.as_ref(), prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        object_store::ObjectStore::copy_opts(self.inner.as_ref(), from, to, options).await
    }
}

#[tokio::test(start_paused = true)]
async fn startup_probe_cleanup_shares_io_without_rebudgeting_conditional_work() {
    for raw_read_sharing in [false, true] {
        let fixture = fixture(false, false);
        let budget = fixture.budget.with_raw_read_sharing(raw_read_sharing);
        let metrics = crate::metrics::Metrics::default();
        metrics.register_immutable_io_budget(&budget).unwrap();
        let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
        let conditional_owner = metadata.coordination_operation_budget();
        let held = fixture.backend.hold_delete_after(0);
        let mut first = Box::pin(metadata.verify_provider("synthetic"));
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                _ = held.entered.notified() => {}
                result = &mut first => panic!("cleanup did not reach its DELETE gate: {result:?}")
            }
        })
        .await
        .unwrap_or_else(|_| panic!("cleanup entry must reach its gate: raw={raw_read_sharing}"));
        assert_io_metrics(&metrics, 1, 1);
        assert_eq!(
            conditional_owner.available_permits(),
            2,
            "every conditional permit must drain before the raw DELETE"
        );
        let initial = wait_samples(&metrics);
        assert_wait_delta(
            &WaitSamples::from_iter([
                ("acquired", (0, 0.0)),
                ("cancelled", (0, 0.0)),
                ("deadline", (0, 0.0)),
                ("closed", (0, 0.0)),
            ]),
            &initial,
            "acquired",
            1,
            0.0,
        );
        let stats = fixture.backend.stats();
        assert_eq!(
            (stats.put_calls, stats.get_calls, stats.delete_calls),
            (5, 2, 1)
        );
        assert_eq!(stats.creates, 2);
        assert_eq!(stats.updates, 3);

        // Another real probe completes its conditional phase while cleanup owns
        // immutable capacity, then waits for the one available active permit.
        let second = tokio::spawn({
            let metadata = metadata.clone();
            async move { metadata.verify_provider("synthetic").await }
        });
        let pending = budget.pending_owner();
        tokio::time::timeout(
            Duration::from_secs(2),
            futures::future::poll_fn(|context| {
                if pending.available_permits() == 0 {
                    std::task::Poll::Ready(())
                } else {
                    context.waker().wake_by_ref();
                    std::task::Poll::Pending
                }
            }),
        )
        .await
        .expect("probe conditional phases must progress beneath a held cleanup");
        assert_eq!(
            conditional_owner.available_permits(),
            2,
            "the queued second probe must also have drained its conditional work"
        );
        assert_io_metrics(&metrics, 1, 2);
        let stats = fixture.backend.stats();
        assert_eq!(
            (stats.put_calls, stats.get_calls, stats.delete_calls),
            (10, 4, 1)
        );
        drop(pending);
        assert_wait_delta(&initial, &wait_samples(&metrics), "acquired", 0, 0.0);

        // A third probe reaches cleanup admission but cannot take pending
        // permission or issue its physical DELETE. Earlier conditional work
        // remains conditional; pending exhaustion has the shared typed error.
        let error = metadata.verify_provider("synthetic").await.unwrap_err();
        assert!(matches!(
            error,
            Error::Capacity(message) if message == "storage pending operation limit"
        ));
        assert_eq!(fixture.backend.stats().delete_calls, 1);
        assert_wait_delta(&initial, &wait_samples(&metrics), "acquired", 0, 0.0);
        assert_eq!(wait_samples(&metrics)["deadline"], (0, 0.0));
        assert_eq!(wait_samples(&metrics)["cancelled"], (0, 0.0));

        held.release();
        let (first, second) =
            tokio::time::timeout(Duration::from_secs(2), futures::future::join(first, second))
                .await
                .expect("released cleanup and its queued probe must both complete");
        first.unwrap();
        second.unwrap().unwrap();
        assert_eq!(conditional_owner.available_permits(), 2);
        assert_io_metrics(&metrics, 0, 0);

        // A fresh unique probe can recover; a failed cleanup is not asserted to
        // have removed any remote object or to be automatically reconciled.
        metadata.verify_provider("synthetic").await.unwrap();
        assert_eq!(fixture.backend.deleted_targets().len(), 3);
        assert_io_metrics(&metrics, 0, 0);
        assert_wait_delta(&initial, &wait_samples(&metrics), "acquired", 2, 0.0);
        assert_eq!(wait_samples(&metrics)["cancelled"], (0, 0.0));
        assert_eq!(wait_samples(&metrics)["deadline"], (0, 0.0));
    }
}

async fn assert_cleanup_wait_outcome(outcome: &'static str) {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
    let reference = fixture
        .store
        .put(
            &key(&fixture.id),
            Bytes::from_static(b"hold immutable ownership"),
        )
        .await
        .unwrap();
    let held = fixture
        .backend
        .hold_get_at(Path::from(reference.key.clone()), 0);
    let mut reader = Box::pin(fixture.store.get(&reference));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut reader => panic!("holder did not enter its gate: {result:?}")
        }
    })
    .await
    .expect("the holder must occupy immutable I/O");
    let before = wait_samples(&metrics);
    let probe = tokio::spawn({
        let metadata = metadata.clone();
        async move { metadata.verify_provider("synthetic").await }
    });
    let pending = budget.pending_owner();
    tokio::time::timeout(
        Duration::from_secs(2),
        futures::future::poll_fn(|context| {
            if pending.available_permits() == 0 {
                std::task::Poll::Ready(())
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }),
    )
    .await
    .expect("conditional work must reach cleanup active acquisition");
    drop(pending);
    assert_io_metrics(&metrics, 1, 2);
    assert_eq!(fixture.backend.stats().delete_calls, 0);

    if outcome == "closed" {
        budget.active_owner().close();
        let error = tokio::time::timeout(Duration::from_secs(2), probe)
            .await
            .expect("closing the owner must wake the queued cleanup")
            .unwrap()
            .unwrap_err();
        assert!(matches!(
            error,
            Error::Dependency(message) if message == "storage is closed"
        ));
    } else if outcome == "deadline" {
        tokio::time::advance(Duration::from_secs(5)).await;
        let error = probe.await.unwrap().unwrap_err();
        assert!(matches!(
            error,
            Error::Dependency(message) if message == "could not remove conditional write probe"
        ));
    } else if outcome == "cancelled" {
        probe.abort();
        assert!(probe.await.unwrap_err().is_cancelled());
    } else {
        panic!("unsupported controlled cleanup wait outcome: {outcome}");
    }
    let after = wait_samples(&metrics);
    assert_wait_delta(
        &before,
        &after,
        outcome,
        1,
        if outcome == "deadline" { 5.0 } else { 0.0 },
    );
    assert_eq!(fixture.backend.stats().delete_calls, 0);
    assert_io_metrics(&metrics, 1, 1);
    held.release();
    assert_eq!(
        reader.await.unwrap(),
        Bytes::from_static(b"hold immutable ownership")
    );
    assert_io_metrics(&metrics, 0, 0);
    if outcome == "closed" {
        // Closing does not revoke the acquired reader's provider work, but no
        // later cleanup may bypass ownership or issue its physical DELETE.
        let error = metadata.verify_provider("synthetic").await.unwrap_err();
        assert!(matches!(
            error,
            Error::Dependency(message) if message == "storage is closed"
        ));
        assert_eq!(
            metadata.coordination_operation_budget().available_permits(),
            2
        );
        assert_eq!(fixture.backend.stats().delete_calls, 0);
        assert_wait_delta(&after, &wait_samples(&metrics), "closed", 1, 0.0);
        return;
    }
    metadata.verify_provider("synthetic").await.unwrap();
    assert_eq!(fixture.backend.stats().delete_calls, 1);
    assert_io_metrics(&metrics, 0, 0);
    assert_wait_delta(&after, &wait_samples(&metrics), "acquired", 1, 0.0);
}

#[tokio::test(start_paused = true)]
async fn startup_probe_cleanup_wait_outcomes_prevent_provider_delete() {
    for outcome in ["cancelled", "deadline", "closed"] {
        assert_cleanup_wait_outcome(outcome).await;
    }
}

#[tokio::test(start_paused = true)]
async fn startup_probe_provider_timeout_preserves_cleanup_error_and_releases_ownership() {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
    let held = fixture.backend.hold_delete_after(0);
    let mut probe = Box::pin(metadata.verify_provider("synthetic"));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut probe => panic!("cleanup did not reach its gate: {result:?}")
        }
    })
    .await
    .expect("the conditional probe must reach raw cleanup");
    let during = wait_samples(&metrics);
    assert_io_metrics(&metrics, 1, 1);
    tokio::time::advance(Duration::from_secs(5)).await;
    assert!(matches!(
        probe.await,
        Err(Error::Dependency(message)) if message == "could not remove conditional write probe"
    ));
    assert_eq!(wait_samples(&metrics), during);
    assert_io_metrics(&metrics, 0, 0);
    // Do not infer whether the remote DELETE finished from the local timeout.
    metadata.verify_provider("synthetic").await.unwrap();
    assert_eq!(fixture.backend.stats().delete_calls, 2);
    assert_io_metrics(&metrics, 0, 0);
    assert_wait_delta(&during, &wait_samples(&metrics), "acquired", 1, 0.0);
}

#[tokio::test(start_paused = true)]
async fn startup_probe_unknown_outcome_precedes_admitted_cleanup_results() {
    for mode in ["success", "failure", "deadline"] {
        let fixture = fixture(false, false);
        let budget = fixture.budget;
        let metrics = crate::metrics::Metrics::default();
        metrics.register_immutable_io_budget(&budget).unwrap();
        let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
        fixture.backend.uncertain_commit(true);
        if mode == "failure" {
            fixture.backend.fail_next_delete();
        }
        let held = (mode != "failure").then(|| fixture.backend.hold_delete_after(0));
        let before = wait_samples(&metrics);
        for outcome in ["acquired", "deadline", "cancelled", "closed"] {
            assert_eq!(before[outcome], (0, 0.0), "fresh wait baseline: {outcome}");
        }
        let outcome = if let Some(held) = held {
            let mut probe = Box::pin(metadata.verify_provider("synthetic"));
            tokio::time::timeout(Duration::from_secs(2), async {
                tokio::select! {
                    _ = held.entered.notified() => {}
                    result = &mut probe => panic!("uncertain probe did not reach cleanup: {result:?}")
                }
            })
            .await
            .unwrap_or_else(|_| panic!("admitted cleanup must reach DELETE: {mode}"));
            assert_eq!(
                metadata.coordination_operation_budget().available_permits(),
                2
            );
            assert_io_metrics(&metrics, 1, 1);
            if mode == "deadline" {
                tokio::time::advance(Duration::from_secs(5)).await;
            } else {
                held.release();
            }
            let outcome = tokio::time::timeout(Duration::from_secs(2), probe)
                .await
                .unwrap_or_else(|_| panic!("held cleanup must finish: {mode}"))
                .expect_err("the conditional write remains uncertain");
            if mode == "deadline" {
                // Drive the expired cleanup to completion before the release;
                // releasing first could let the inner DELETE succeed instead.
                assert!(
                    fixture.backend.deleted_targets().is_empty(),
                    "the gated DELETE target must not be reached before its deadline"
                );
                // This releases only the local gate after local cancellation.
                // It is not evidence of remote completion or remote cancellation.
                held.release();
            }
            outcome
        } else {
            tokio::time::timeout(
                Duration::from_secs(2),
                metadata.verify_provider("synthetic"),
            )
            .await
            .expect("immediate DELETE failure must remain bounded")
            .expect_err("the conditional write remains uncertain")
        };
        assert_eq!(fixture.backend.stats().delete_calls, 1);
        assert!(
            matches!(outcome, Error::UnknownOutcome),
            "the original outcome must survive cleanup {mode}"
        );
        assert_eq!(fixture.backend.consumed_faults(), 1);
        assert_eq!(
            metadata.coordination_operation_budget().available_permits(),
            2
        );
        assert_io_metrics(&metrics, 0, 0);
        let after = wait_samples(&metrics);
        assert_wait_delta(&before, &after, "acquired", 1, 0.0);
        for outcome in ["deadline", "cancelled", "closed"] {
            assert_wait_delta(&before, &after, outcome, 0, 0.0);
        }

        // The separate fresh probe uses a new identity. No remote completion or
        // reconciliation of the timed-out or cancelled deletion is inferred.
        metadata.verify_provider("synthetic").await.unwrap();
        assert_eq!(fixture.backend.stats().delete_calls, 2);
        assert_eq!(
            metadata.coordination_operation_budget().available_permits(),
            2
        );
        assert_io_metrics(&metrics, 0, 0);
        assert_wait_delta(&after, &wait_samples(&metrics), "acquired", 1, 0.0);
    }
}

#[tokio::test(start_paused = true)]
async fn startup_probe_capability_failure_precedes_cleanup_and_restores_ownership() {
    for (interference, expected_puts, expected_gets) in [
        (ConditionalProbeInterference::Create, 2, 0),
        (ConditionalProbeInterference::Update, 4, 1),
        // A successful stale write fails the probe before its later read.
        (ConditionalProbeInterference::StaleUpdate, 5, 1),
    ] {
        let fixture = fixture(false, false);
        let budget = fixture.budget;
        let metrics = crate::metrics::Metrics::default();
        metrics.register_immutable_io_budget(&budget).unwrap();
        let backend = Arc::new(NonEnforcingProbeStore {
            inner: fixture.backend.clone(),
            interference,
            update_calls: std::sync::atomic::AtomicUsize::new(0),
            enforce: std::sync::atomic::AtomicBool::new(false),
        });
        let metadata = cleanup_metadata(backend.clone(), &budget);
        fixture.backend.fail_next_delete();
        let before = wait_samples(&metrics);
        let error = metadata.verify_provider("synthetic").await.unwrap_err();
        assert!(
            matches!(
                error,
                Error::Dependency(message)
                    if message == "object store did not enforce conditional writes"
            ),
            "original capability failure must survive cleanup: {interference:?}"
        );
        let stats = fixture.backend.stats();
        assert_eq!(
            (stats.put_calls, stats.get_calls, stats.delete_calls),
            (expected_puts, expected_gets, 1),
            "the controlled violation must reach its intended phase: {interference:?}"
        );
        assert_eq!(
            metadata.coordination_operation_budget().available_permits(),
            2
        );
        assert_io_metrics(&metrics, 0, 0);
        let after = wait_samples(&metrics);
        assert_wait_delta(&before, &after, "acquired", 1, 0.0);
        for outcome in ["deadline", "cancelled", "closed"] {
            assert_wait_delta(&before, &after, outcome, 0, 0.0);
        }

        // Restore conditional semantics in the fixture before exercising the
        // fresh probe; no real provider's compatibility is changed or claimed.
        backend
            .enforce
            .store(true, std::sync::atomic::Ordering::SeqCst);
        metadata.verify_provider("synthetic").await.unwrap();
        assert_eq!(fixture.backend.stats().delete_calls, 2);
        assert_eq!(
            metadata.coordination_operation_budget().available_permits(),
            2
        );
        assert_io_metrics(&metrics, 0, 0);
        assert_wait_delta(&after, &wait_samples(&metrics), "acquired", 1, 0.0);
    }
}

#[tokio::test(start_paused = true)]
async fn startup_probe_error_precedes_cleanup_failure_and_releases_ownership() {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
    fixture.backend.fail_next_get_at("/probe/");
    let held = fixture.backend.hold_delete_after(0);
    let mut probe = Box::pin(metadata.verify_provider("synthetic"));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut probe => panic!("failed probe did not reach cleanup: {result:?}")
        }
    })
    .await
    .expect("cleanup must still be attempted after a conditional read failure");
    assert_eq!(fixture.backend.stats().delete_calls, 1);
    assert_io_metrics(&metrics, 1, 1);
    let during = wait_samples(&metrics);
    tokio::time::advance(Duration::from_secs(5)).await;
    match probe.await.unwrap_err() {
        Error::ObjectStorage { category, .. } => assert_eq!(category, "coordination read"),
        other => panic!("original probe error was not preserved: {other:?}"),
    }
    assert_eq!(wait_samples(&metrics), during);
    assert_io_metrics(&metrics, 0, 0);
    metadata.verify_provider("synthetic").await.unwrap();
    assert_io_metrics(&metrics, 0, 0);
    assert_wait_delta(&during, &wait_samples(&metrics), "acquired", 1, 0.0);
}

#[tokio::test(start_paused = true)]
async fn startup_probe_unknown_outcome_survives_cleanup_capacity_rejection() {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
    let pending_reservation = budget.pending_owner().try_acquire_many_owned(2).unwrap();
    fixture.backend.uncertain_commit(true);
    let before = wait_samples(&metrics);
    let error = metadata.verify_provider("synthetic").await.unwrap_err();
    assert!(matches!(error, Error::UnknownOutcome));
    assert_eq!(fixture.backend.consumed_faults(), 1);
    assert_eq!(fixture.backend.stats().delete_calls, 0);
    assert_eq!(wait_samples(&metrics), before);
    drop(pending_reservation);
    assert_io_metrics(&metrics, 0, 0);
    metadata.verify_provider("synthetic").await.unwrap();
    assert_eq!(fixture.backend.stats().delete_calls, 1);
    assert_io_metrics(&metrics, 0, 0);
    assert_wait_delta(&before, &wait_samples(&metrics), "acquired", 1, 0.0);
}

#[tokio::test(start_paused = true)]
async fn startup_probe_cancelling_an_acquired_delete_releases_ownership_without_wait_event() {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
    let held = fixture.backend.hold_delete_after(0);
    let probe = tokio::spawn({
        let metadata = metadata.clone();
        async move { metadata.verify_provider("synthetic").await }
    });
    tokio::time::timeout(Duration::from_secs(2), held.entered.notified())
        .await
        .expect("the probe DELETE must reach its gate before cancellation");
    let during = wait_samples(&metrics);
    assert_wait_delta(
        &WaitSamples::from_iter([("acquired", (0, 0.0))]),
        &during,
        "acquired",
        1,
        0.0,
    );
    assert_io_metrics(&metrics, 1, 1);
    probe.abort();
    assert!(probe.await.unwrap_err().is_cancelled());
    assert_eq!(wait_samples(&metrics), during);
    assert_io_metrics(&metrics, 0, 0);
    assert_eq!(fixture.backend.deleted_targets(), Vec::<String>::new());
    // Local cancellation owns no conclusion about a remote deletion attempt.
    held.release();
    metadata.verify_provider("synthetic").await.unwrap();
    assert_eq!(fixture.backend.stats().delete_calls, 2);
    assert_eq!(fixture.backend.deleted_targets().len(), 1);
    assert_io_metrics(&metrics, 0, 0);
    assert_wait_delta(&during, &wait_samples(&metrics), "acquired", 1, 0.0);
}

#[tokio::test(start_paused = true)]
async fn startup_probe_delete_preserves_missing_failure_and_closed_outcomes() {
    for mode in ["missing", "failure", "closed"] {
        let fixture = fixture(false, false);
        let budget = fixture.budget;
        let metrics = crate::metrics::Metrics::default();
        metrics.register_immutable_io_budget(&budget).unwrap();
        let metadata = cleanup_metadata(fixture.backend.clone(), &budget);
        match mode {
            "missing" => fixture.backend.missing_next_delete(),
            "failure" => fixture.backend.fail_next_delete(),
            "closed" => budget.active_owner().close(),
            other => unreachable!("unknown controlled cleanup mode: {other}"),
        }
        let error = metadata.verify_provider("synthetic").await.err();
        match mode {
            "missing" => assert!(error.is_none()),
            "failure" => assert!(matches!(
                error,
                Some(Error::Dependency(message)) if message == "could not remove conditional write probe"
            )),
            "closed" => {
                assert!(matches!(
                    error,
                    Some(Error::Dependency(message)) if message == "storage is closed"
                ));
                assert_eq!(budget.pending_owner().available_permits(), 2);
                assert_eq!(fixture.backend.stats().delete_calls, 0);
            }
            other => unreachable!("unknown controlled cleanup mode: {other}"),
        }
        assert_eq!(
            wait_samples(&metrics)["closed"].0,
            u64::from(mode == "closed")
        );
        if mode != "closed" {
            assert_io_metrics(&metrics, 0, 0);
            assert_eq!(fixture.backend.stats().delete_calls, 1);
            metadata.verify_provider("synthetic").await.unwrap();
            assert_io_metrics(&metrics, 0, 0);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn startup_probe_unattached_defaults_keep_independent_cleanup_admission() {
    let fixture = fixture(false, false);
    let budget = fixture.budget;
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&budget).unwrap();
    let backend = fixture.backend.clone();
    let metadata =
        crate::metadata::object::ObjectMetadata::new(backend, "startup_probe_unattached", None)
            .unwrap();
    assert!(!metadata.shares_cleanup_io_budget(&budget));
    let _active = budget.active_owner().try_acquire_owned().unwrap();
    let _pending = budget.pending_owner().try_acquire_many_owned(2).unwrap();
    let held = fixture.backend.hold_delete_after(0);
    let mut probe = Box::pin(metadata.verify_provider("synthetic"));
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = held.entered.notified() => {}
            result = &mut probe => panic!("unattached cleanup did not reach DELETE: {result:?}")
        }
    })
    .await
    .unwrap_or_else(|_| panic!("unattached cleanup must not acquire immutable capacity"));
    assert_eq!(fixture.backend.stats().delete_calls, 1);
    assert_eq!(wait_samples(&metrics)["acquired"], (0, 0.0));
    assert_eq!(wait_samples(&metrics)["cancelled"], (0, 0.0));
    assert_eq!(wait_samples(&metrics)["deadline"], (0, 0.0));
    assert_eq!(wait_samples(&metrics)["closed"], (0, 0.0));
    held.release();
    probe.await.unwrap();
    assert_eq!(fixture.backend.deleted_targets().len(), 1);
    assert_eq!(wait_samples(&metrics)["acquired"], (0, 0.0));
}
