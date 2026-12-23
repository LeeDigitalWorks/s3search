use super::*;

pub(super) struct NoopFactory;
#[async_trait::async_trait]
impl ProtectedCheckpointFactory for NoopFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)> {
        unreachable!()
    }
    async fn records(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, u64)> {
        unreachable!()
    }
    async fn keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &str,
        _: usize,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn open_view(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<ProtectedView> {
        unreachable!()
    }
}

#[test]
fn zero_budget_never_retains_plaintext() {
    let cache = ReadCache::new(0);
    assert_eq!(*cache.remember("page", "decoded", 0), "decoded");
    assert!(cache.get(&"page").is_none());
}

fn wal_key(index: &IndexId, schema: &IndexSchema, sequence: u64) -> WalKey {
    WalKey {
        index: index.clone(),
        schema: schema.clone(),
        reference: WalRef {
            object: ObjectRef {
                key: format!("wal/{sequence}"),
                sha256: "0".repeat(64),
                bytes: 64,
            },
            token: CommitToken {
                first_sequence: sequence,
                last_sequence: sequence,
            },
            request_id: sequence.to_string(),
            digest: "0".repeat(64),
            slot: None,
        },
    }
}

#[tokio::test]
async fn wal_sharing_bounds_participants_and_recovers_from_failed_or_cancelled_reads() {
    use bytes::Bytes;
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let key = wal_key(&id, &schema, 1);
    let loads = WalLoads {
        participants: Semaphore::new(3),
        fetch_slots: None,
        loads: Mutex::default(),
    };
    for finish in ["success", "failure", "cancel"] {
        let (release, started) = tokio::sync::oneshot::channel();
        let mut leader = Box::pin(loads.read(&key, async {
            started.await.unwrap();
            if finish == "failure" {
                Err(Error::Dependency("injected".into()))
            } else {
                Ok(Bytes::from_static(b"payload"))
            }
        }));
        assert!(futures::poll!(&mut leader).is_pending());
        let mut other_object = key.clone();
        other_object.reference.object.sha256 = "1".repeat(64);
        let mut other_tenant = key.clone();
        other_tenant.index.tenant = "other".into();
        let mut other_schema = key.clone();
        other_schema.schema.dimension += 1;
        for distinct in [other_object, other_tenant, other_schema] {
            let mut read =
                Box::pin(loads.read(&distinct, async { Ok(Bytes::from_static(b"distinct")) }));
            assert!(
                matches!(futures::poll!(&mut read), std::task::Poll::Ready(Ok(value)) if value == b"distinct"[..])
            );
        }
        let calls = AtomicU64::default();
        let retry = || async {
            calls.fetch_add(1, Relaxed);
            Ok(Bytes::from_static(b"payload"))
        };
        let mut follower = Box::pin(loads.read(&key, retry()));
        let mut cancelled = Box::pin(loads.read(&key, retry()));
        assert!(futures::poll!(&mut follower).is_pending());
        assert!(futures::poll!(&mut cancelled).is_pending());
        assert_eq!(loads.participants.available_permits(), 0);
        loads.read(&key, retry()).await.unwrap(); // overflow uses ordinary admission
        drop(cancelled);
        assert_eq!(loads.participants.available_permits(), 1);
        if finish == "cancel" {
            drop(leader);
        } else {
            release.send(()).unwrap();
            assert_eq!(leader.await.is_ok(), finish == "success");
        }
        assert_eq!(follower.await.unwrap(), &b"payload"[..]);
        assert_eq!(calls.load(Relaxed), if finish == "success" { 1 } else { 2 });
        assert_eq!(loads.participants.available_permits(), 3);
        // A later request must fetch again even after a successful flight.
        loads.read(&key, retry()).await.unwrap();
        assert_eq!(calls.load(Relaxed), if finish == "success" { 2 } else { 3 });
    }
}

#[test]
fn wal_cache_fits_one_full_tail_without_entry_churn() {
    let cache = SnapshotCache::new(
        128 * 1024 * 1024,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
    );
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "wal".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let key = |sequence| wal_key(&index, &schema, sequence);
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    for sequence in 1..=MAX_WAL_BATCHES as u64 {
        cache.wal.remember(
            key(sequence),
            budget
                .retain(
                    WalBatch {
                        format_version: 1,
                        index: index.clone(),
                        schema_version: 1,
                        request_id: sequence.to_string(),
                        mutations: vec![],
                    },
                    64,
                )
                .unwrap(),
            1024,
        );
    }
    for sequence in 1..=MAX_WAL_BATCHES as u64 {
        assert!(
            cache.wal.get(&key(sequence)).is_some(),
            "missing batch {sequence}"
        );
    }
}

#[test]
fn summary_growth_reclaims_only_required_decoded_lru_entries() {
    let mut cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let batch = WalBatch {
        format_version: 1,
        index: id.clone(),
        schema_version: 1,
        request_id: "example".into(),
        mutations: vec![],
    };
    for seq in 1..=8 {
        cache.wal.remember(
            wal_key(&id, &schema, seq),
            budget.retain(batch.clone(), 64).unwrap(),
            1024,
        );
    }
    cache.enable_wal_key_summaries();
    assert_eq!(cache.wal.bytes(), 8192);
    // Touch the first decoded batch so growing summaries must evict the second.
    assert!(cache.wal.get(&wal_key(&id, &schema, 1)).is_some());
    let mut key = wal_key(&id, &schema, 9);
    key.reference.slot = Some(9);
    let summaries = cache.wal_key_summaries.as_ref().unwrap();
    WalKeySummary::remember(summaries, &cache.wal, &key, &batch);
    assert_eq!(cache.wal_key_summary_usage().0, 1);
    assert_eq!(cache.wal.bytes(), 7168);
    assert!(cache.wal.get(&wal_key(&id, &schema, 2)).is_none());
    assert!(cache.wal.get(&wal_key(&id, &schema, 1)).is_some());
    // A duplicate reservation cannot evict another batch.
    WalKeySummary::remember(summaries, &cache.wal, &key, &batch);
    assert_eq!(cache.wal.bytes(), 7168);
}

#[test]
fn byte_and_entry_limits_evict_least_recently_used_entries() {
    let cache = ReadCache::with_capacity(10, 2);
    cache.remember("first", 1, 4);
    cache.remember("second", 2, 4);
    assert_eq!(cache.get(&"first").as_deref(), Some(&1));
    cache.remember("third", 3, 4);
    assert!(cache.get(&"second").is_none());
    cache.remember("large", 4, 9);
    assert!(cache.get(&"first").is_none());
    assert!(cache.get(&"third").is_none());
    assert_eq!(cache.get(&"large").as_deref(), Some(&4));
    cache.remember("oversized", 5, 11);
    assert!(cache.get(&"oversized").is_none());
    assert_eq!(cache.get(&"large").as_deref(), Some(&4));
}

#[cfg(test)]
mod wal_batch_lifetime {
    use super::*;
    use crate::snapshot::wal_batch_budget::{ReplayControl, ReplayEvent, ReplayGate};
    use bytes::Bytes;
    use std::{
        collections::HashMap,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct WalFixture {
        id: IndexId,
        snapshot: Snapshot,
        payload: Bytes,
    }

    impl WalFixture {
        fn new(name: &str) -> Self {
            let id = IndexId {
                tenant: "synthetic".into(),
                index: "wal-lifetime".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            };
            let batch = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: schema.version,
                request_id: format!("batch-{name}"),
                mutations: vec![Mutation::Upsert {
                    document: Document {
                        key: format!("record-{name}"),
                        vector: vec![1.0, 0.0],
                        text: None,
                        metadata: BTreeMap::new(),
                    },
                }],
            };
            let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
            let digest = s3v_format::layout::checksum(&payload);
            let object = ObjectRef {
                key: format!("v1/tenants/synthetic/indexes/wal-lifetime/wal/{name}"),
                sha256: digest.clone(),
                bytes: payload.len() as u64,
            };
            let reference = WalRef {
                object,
                token: CommitToken {
                    first_sequence: 1,
                    last_sequence: 1,
                },
                request_id: batch.request_id,
                digest,
                slot: None,
            };
            Self {
                id,
                snapshot: Snapshot {
                    schema,
                    cursor: 1,
                    wal_floor: 0,
                    manifest: None,
                    slot_cut: None,
                    wal: vec![reference],
                },
                payload,
            }
        }

        fn cost(&self) -> usize {
            self.snapshot.wal[0].object.bytes as usize
        }
    }

    type ObjectReadGate = Option<(
        String,
        tokio::sync::oneshot::Sender<()>,
        tokio::sync::oneshot::Receiver<()>,
    )>;

    #[derive(Default)]
    struct WalStore {
        payloads: HashMap<String, Bytes>,
        reads: AtomicUsize,
        gate: tokio::sync::Mutex<ObjectReadGate>,
    }

    impl WalStore {
        fn new(fixtures: &[&WalFixture]) -> Self {
            Self {
                payloads: fixtures
                    .iter()
                    .map(|fixture| {
                        (
                            fixture.snapshot.wal[0].object.key.clone(),
                            fixture.payload.clone(),
                        )
                    })
                    .collect(),
                ..Self::default()
            }
        }

        async fn gate_on(
            &self,
            key: String,
        ) -> (
            tokio::sync::oneshot::Receiver<()>,
            tokio::sync::oneshot::Sender<()>,
        ) {
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *self.gate.lock().await = Some((key, started_tx, release_rx));
            (started_rx, release_tx)
        }
    }

    #[async_trait::async_trait]
    impl SnapshotRead for WalStore {
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            let payload = self
                .payloads
                .get(&reference.key)
                .expect("fixture contains the selected WAL object")
                .clone();
            let gated = self
                .gate
                .lock()
                .await
                .as_ref()
                .is_some_and(|(key, ..)| key == &reference.key);
            if gated {
                let (_, started, release) = self.gate.lock().await.take().unwrap();
                started.send(()).unwrap();
                release.await.unwrap();
            }
            Ok(payload)
        }
    }

    #[tokio::test]
    async fn concurrent_wal_window_replays_in_order_and_releases_cancelled_reads() {
        let mut first = WalFixture::new("one");
        let second = WalFixture::new("two");
        let third = WalFixture::new("three");
        let store = WalStore::new(&[&first, &second, &third]);
        for (fixture, sequence) in [(&second, 2), (&third, 3)] {
            let mut reference = fixture.snapshot.wal[0].clone();
            reference.token = CommitToken {
                first_sequence: sequence,
                last_sequence: sequence,
            };
            first.snapshot.wal.push(reference);
        }
        first.snapshot.cursor = 3;
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver))
            .with_fetch_width(2)
            .unwrap();
        let key = first.snapshot.wal[0].object.key.clone();
        let release = {
            let (started, release) = store.gate_on(key.clone()).await;
            let mut timing = MaterializationTiming::default();
            let mut read = Box::pin(load_wal(
                &store,
                &first.id,
                &first.snapshot,
                None,
                &budget,
                Some(&mut timing),
            ));
            assert!(futures::poll!(&mut read).is_pending());
            started.await.unwrap();
            assert_eq!(store.reads.load(Ordering::SeqCst), 2);
            drop(read);
            assert_eq!(timing.wal_blob_fetches, 2);
            assert_eq!(timing.wal_batch_bytes, 0);
            release
        };
        assert!(release.send(()).is_err());
        assert_eq!(budget.reserved_bytes(), 0);

        let (started, release) = store.gate_on(key).await;
        let mut read = Box::pin(load_wal(
            &store,
            &first.id,
            &first.snapshot,
            None,
            &budget,
            None,
        ));
        assert!(futures::poll!(&mut read).is_pending());
        started.await.unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 4);
        release.send(()).unwrap();
        let batches = read.await.unwrap();
        let records = crate::replay_borrowed(
            &first.snapshot,
            batches.iter().map(|batch| batch.batch()),
            0,
            BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(records["record-one"].sequence, 1);
        assert_eq!(records["record-two"].sequence, 2);
        assert_eq!(records["record-three"].sequence, 3);
        assert_eq!(store.reads.load(Ordering::SeqCst), 5);
        drop(batches);
        first.snapshot.wal[1].digest = "0".repeat(64);
        let result = load_wal(&store, &first.id, &first.snapshot, None, &budget, None).await;
        assert!(matches!(result, Err(Error::Corrupt(_))));
        assert_eq!(budget.reserved_bytes(), 0);
    }

    fn native_fixture(name: &str, slot: u64, sequence: u64) -> WalFixture {
        let mut fixture = WalFixture::new(name);
        let reference = &mut fixture.snapshot.wal[0];
        reference.slot = Some(slot);
        reference.token = CommitToken {
            first_sequence: sequence,
            last_sequence: sequence,
        };
        let batch = serde_json::from_slice(&fixture.payload).unwrap();
        let record = SlotRecord::Data(SlotData {
            plan: SlotPlan {
                header: SlotHeader {
                    slot_format_version: SLOT_FORMAT_VERSION,
                    index: fixture.id.clone(),
                    slot,
                    kind: SlotKind::Data,
                    epoch: 1,
                    owner: "writer".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: FORMAT_VERSION,
                request_id: reference.request_id.clone(),
                batch_digest: reference.digest.clone(),
                token: reference.token.clone(),
            },
            batch,
        });
        fixture.payload =
            s3v_format::slot::encode_slot(&record, &fixture.id, &fixture.snapshot.schema).unwrap();
        reference.object = ObjectRef {
            key: s3v_format::layout::slot_key(&fixture.id, slot).unwrap(),
            bytes: fixture.payload.len() as u64,
            sha256: s3v_format::layout::checksum(&fixture.payload),
        };
        fixture
    }

    #[tokio::test]
    async fn protected_ann_wal_groups_share_live_batches_across_cuts_and_recover_after_cancel() {
        for cancel in [false, true] {
            let first = native_fixture("first", 2, 1);
            let next = native_fixture("next", 17, 2);
            let extended = [first.snapshot.wal[0].clone(), next.snapshot.wal[0].clone()];
            let store = WalStore::new(&[&first, &next]);
            let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
            let mut cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
                128 << 20,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            cache
                .enable_protected_ann_wal_sharing(budget.clone())
                .unwrap();
            let (entered, release) = store
                .gate_on(first.snapshot.wal[0].object.key.clone())
                .await;
            let mut leader = Box::pin(cache.load_ann_wal_refs(
                &store,
                &first.id,
                &first.snapshot.schema,
                &first.snapshot.wal,
                &budget,
                None,
            ));
            assert!(futures::poll!(&mut leader).is_pending());
            entered.await.unwrap();
            let mut timing = MaterializationTiming::default();
            let mut follower = Box::pin(cache.load_ann_wal_refs(
                &store,
                &first.id,
                &first.snapshot.schema,
                &extended,
                &budget,
                Some(&mut timing),
            ));
            assert!(futures::poll!(&mut follower).is_pending());
            assert_eq!(store.reads.load(Ordering::SeqCst), 1);
            let held = if cancel {
                drop(leader);
                assert!(release.send(()).is_err());
                None
            } else {
                release.send(()).unwrap();
                Some(leader.await.unwrap())
            };
            let result = follower.await.unwrap();
            let records = crate::replay_selected_refs(
                &first.snapshot.schema,
                2,
                &extended,
                result.iter().map(|b| b.batch()),
                0,
                BTreeMap::new(),
                crate::validate_wal_pair_identity,
            )
            .unwrap();
            assert_eq!(records["record-first"].sequence, 1);
            assert_eq!(records["record-next"].sequence, 2);
            assert_eq!(timing.ann_shared_wal_batches, usize::from(!cancel));
            assert_eq!(store.reads.load(Ordering::SeqCst), 2 + usize::from(cancel));
            let mut altered = extended.clone();
            altered[0].request_id.push('x');
            let invalid = cache
                .load_ann_wal_refs(
                    &store,
                    &first.id,
                    &first.snapshot.schema,
                    &altered,
                    &budget,
                    None,
                )
                .await;
            assert!(matches!(invalid, Err(Error::Corrupt(_))));
            drop((result, held));
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn protected_ann_wal_smaller_groups_deliver_prefix_before_slow_get() {
        // Two ANN readers share the first six slots of a growing cut. Pause the
        // initializer on slot 7 and observe the prefix *before* releasing it.
        let fixtures: Vec<_> = (2..=7)
            .chain([17])
            .enumerate()
            .map(|(i, slot)| native_fixture(&format!("doc-{slot}"), slot, i as u64 + 1))
            .collect();
        let refs: Vec<_> = fixtures.iter().map(|f| f.snapshot.wal[0].clone()).collect();
        let first = &fixtures[0];
        let id = &first.id;
        let schema = &first.snapshot.schema;
        for slots in [16, 4] {
            let store = WalStore::new(&fixtures.iter().collect::<Vec<_>>());
            // Exactly one reservation for each distinct value; duplicate decoded
            // ownership would exhaust this budget.
            let capacity = fixtures.iter().map(WalFixture::cost).sum();
            let budget =
                SharedWalBatchBudget::with_capacity(capacity, Arc::new(UnitObserver)).unwrap();
            let mut cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
                128 << 20,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            for invalid in [0, 17] {
                assert!(
                    cache
                        .enable_protected_ann_wal_group_slots(budget.clone(), invalid)
                        .is_err()
                );
            }
            cache
                .enable_protected_ann_wal_group_slots(budget.clone(), slots)
                .unwrap();
            let (entered, release) = store.gate_on(refs[5].object.key.clone()).await;
            let mut leader =
                Box::pin(cache.load_ann_wal_refs(&store, id, schema, &refs[..6], &budget, None));
            assert!(futures::poll!(&mut leader).is_pending());
            entered.await.unwrap();
            let mut timing = MaterializationTiming::default();
            let mut follower = Box::pin(cache.load_ann_wal_refs(
                &store,
                id,
                schema,
                &refs,
                &budget,
                Some(&mut timing),
            ));
            assert!(futures::poll!(&mut follower).is_pending());
            assert_eq!(store.reads.load(Ordering::SeqCst), 6);

            // A concurrent ordinary exact read can borrow the first verified batch
            // in both modes. At width four the second ANN reader already owns it too.
            let point = load_wal(&store, id, &first.snapshot, Some(&cache), &budget, None)
                .await
                .unwrap();
            assert_eq!(point[0].request_id, refs[0].request_id);
            assert_eq!(
                Arc::strong_count(point[0].as_arc()),
                if slots == 4 { 3 } else { 2 }
            );
            assert_eq!(store.reads.load(Ordering::SeqCst), 6);
            drop(point);

            release.send(()).unwrap();
            let previous = leader.await.unwrap();
            let current = follower.await.unwrap();
            assert_eq!(timing.ann_shared_wal_batches, 6);
            assert_eq!(timing.wal_blob_fetches, 1);
            assert_eq!(store.reads.load(Ordering::SeqCst), 7);
            assert_eq!(budget.reserved_bytes(), capacity);
            let rows = crate::replay_selected_refs(
                schema,
                7,
                &refs,
                current.iter().map(|b| b.batch()),
                0,
                BTreeMap::new(),
                crate::validate_wal_pair_identity,
            )
            .unwrap();
            assert_eq!(rows.len(), 7);
            assert_eq!(rows["record-doc-17"].sequence, 7);
            drop((previous, current));
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn load_wal_retains_tracked_guards_across_eviction() {
        let fixture = WalFixture::new("evicted-wal");
        let store = WalStore::new(&[&fixture]);
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cache = SnapshotCache::new_with_replay_cache(
            128 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );

        let first = load_wal(
            &store,
            &fixture.id,
            &fixture.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(first.len(), 1);
        let loaded_stats = cache.stats();
        assert!(loaded_stats.total_bytes > 0);
        assert_eq!(loaded_stats.pinned_bytes, 0);

        let second = load_wal(
            &store,
            &fixture.id,
            &fixture.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        drop(first);

        assert!(cache.evict_tenant(&fixture.id.tenant) >= 1);
        let while_held = cache.stats();
        assert_eq!(while_held.total_bytes, 0);
        assert!(while_held.pinned_bytes > 0);
        assert_eq!(while_held.pinned_bytes, while_held.live_bytes);

        drop(second);
        let after_drop = cache.stats();
        assert_eq!(after_drop.pinned_bytes, 0);
        assert_eq!(after_drop.live_bytes, 0);
    }

    #[tokio::test]
    async fn live_wal_reuse_after_wal_eviction_retains_tracked_guard_until_reuser_drops() {
        let first_fix = WalFixture::new("live-evict-a");
        let filler_fix = WalFixture::new("live-evict-b");
        let store = WalStore::new(&[&first_fix, &filler_fix]);
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let mut cache = SnapshotCache::new_with_replay_cache(
            128 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        cache.enable_verified_wal_decode_reuse();
        assert!(cache.live_wal.is_some());

        // Reader 1 loads and holds `first_fix`, installing it in both `wal` and `live_wal`.
        let reader1 = load_wal(
            &store,
            &first_fix.id,
            &first_fix.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);
        let charge_per_batch = cache.wal.live_bytes();
        assert!(charge_per_batch > 0);

        // Force LRU eviction of `first_fix` from `cache.wal` while `reader1` and `live_wal` still track it.
        let filler_key = WalKey {
            index: filler_fix.id.clone(),
            schema: filler_fix.snapshot.schema.clone(),
            reference: filler_fix.snapshot.wal[0].clone(),
        };
        let filler_batch = crate::decode_wal_payload(
            &filler_fix.id,
            &filler_fix.snapshot.schema,
            &filler_fix.snapshot.wal[0],
            &filler_fix.payload,
        )
        .unwrap();
        let evicting_charge = cache.wal.budget;
        let _filler = cache.wal.remember_with_budget(
            filler_key,
            budget
                .retain(filler_batch, filler_fix.snapshot.wal[0].object.bytes)
                .unwrap(),
            evicting_charge,
            cache.wal.budget,
            None,
        );
        let evicted_key = WalKey {
            index: first_fix.id.clone(),
            schema: first_fix.snapshot.schema.clone(),
            reference: first_fix.snapshot.wal[0].clone(),
        };
        assert!(cache.wal.get(&evicted_key).is_none());

        // Reader 2 hits `live_wal` (0 additional store GETs) and upgrades WeakTrackedArc.
        let reader2 = load_wal(
            &store,
            &first_fix.id,
            &first_fix.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);

        // Keep filler alive in cache while reader2 also reads from `live_wal`.
        let filler_wal_bytes = cache.wal.live_bytes() - charge_per_batch;
        let stats_before_drop = cache.stats();
        let filler_resident_bytes = stats_before_drop.total_bytes;
        assert!(filler_resident_bytes > 0);

        // Reader 1 and filler drop; Reader 2 alone must keep the evicted batch pinned & live.
        drop((reader1, _filler));
        let while_reader2_holds = cache.stats();
        assert!(cache.wal.get(&evicted_key).is_none());
        assert_eq!(while_reader2_holds.total_bytes, filler_resident_bytes);
        assert!(while_reader2_holds.pinned_bytes >= charge_per_batch);
        assert!(while_reader2_holds.live_bytes >= filler_resident_bytes + charge_per_batch);
        assert_eq!(cache.wal.live_bytes(), filler_wal_bytes + charge_per_batch);

        drop(reader2);
        let after_reader2_drop = cache.stats();
        assert_eq!(after_reader2_drop.pinned_bytes, 0);
        assert_eq!(cache.wal.live_bytes(), filler_wal_bytes);
        assert_eq!(after_reader2_drop.live_bytes, filler_resident_bytes);
    }

    #[tokio::test]
    async fn protected_ann_loader_prefetch_is_ordered_and_releases_on_cancel() {
        struct LimitedStore<'a> {
            inner: &'a WalStore,
            slots: Semaphore,
        }
        #[async_trait::async_trait]
        impl SnapshotRead for LimitedStore<'_> {
            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                let _permit = self.slots.acquire().await.unwrap();
                self.inner.get(reference).await
            }
        }

        let first = native_fixture("first", 2, 1);
        let second = native_fixture("second", 3, 2);
        let refs = [
            first.snapshot.wal[0].clone(),
            second.snapshot.wal[0].clone(),
        ];
        for width in [1, 2] {
            let raw = WalStore::new(&[&first, &second]);
            let store = LimitedStore {
                inner: &raw,
                slots: Semaphore::new(2),
            };
            let budget = SharedWalBatchBudget::with_capacity(
                first.cost() + second.cost(),
                Arc::new(UnitObserver),
            )
            .unwrap();
            let mut cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
                128 << 20,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            cache
                .enable_protected_ann_wal_sharing(budget.clone())
                .unwrap();
            cache.set_ann_wal_loader_width(width).unwrap();
            let (entered, release) = raw.gate_on(refs[0].object.key.clone()).await;
            let read = || {
                cache.load_ann_wal_refs(
                    &store,
                    &first.id,
                    &first.snapshot.schema,
                    &refs,
                    &budget,
                    None,
                )
            };
            let mut leader = Box::pin(read());
            assert!(futures::poll!(&mut leader).is_pending());
            entered.await.unwrap();
            // Width two already returned slot 3, even though slot 2 is held.
            assert_eq!(raw.reads.load(Ordering::SeqCst), width);
            assert_eq!(store.slots.available_permits(), 1);
            let mut follower = Box::pin(read());
            assert!(futures::poll!(&mut follower).is_pending());
            drop(leader);
            assert!(release.send(()).is_err());
            assert_eq!(store.slots.available_permits(), 2);
            assert_eq!(budget.reserved_bytes(), 0);
            let rows = follower.await.unwrap();
            assert_eq!(rows[0].request_id, refs[0].request_id);
            assert_eq!(rows[1].request_id, refs[1].request_id);
            assert_eq!(raw.reads.load(Ordering::SeqCst), width + 2);
            assert_eq!(budget.reserved_bytes(), first.cost() + second.cost());
            drop(rows);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(store.slots.available_permits(), 2);
        }
    }

    #[test]
    fn protected_same_cut_replay_metadata_fits_small_reader_budgets() {
        for bytes in [0, 1024, 16 * 1024, 1024 * 1024, 128 * 1024 * 1024] {
            let mut cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
                bytes,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            let weak_bytes = cache.verified_wal_decode_directory_usage().2;
            assert_eq!(cache.protected_replay_key_limit, weak_bytes);
            assert!(weak_bytes + cache.protected_replay_key_limit <= bytes / 8);
            assert_eq!(
                cache
                    .enable_protected_same_cut_replay(SharedWalBatchBudget::new(Arc::new(
                        UnitObserver
                    )))
                    .is_ok(),
                weak_bytes > 0
            );
        }
    }

    #[tokio::test]
    async fn verified_wal_decode_flights_share_get_and_reservation_and_survive_cancellation() {
        for cancel_leader in [false, true] {
            let fixture = WalFixture::new("large");
            let store = WalStore::new(&[&fixture]);
            let budget =
                SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver))
                    .unwrap();
            let other = SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver))
                .unwrap();
            let mut cache =
                SnapshotCache::new(24 << 10, Arc::new(NoopFactory), Arc::new(UnitObserver));
            cache.enable_verified_wal_decode_reuse();
            cache
                .enable_verified_wal_decode_flights(budget.clone())
                .unwrap();
            let (entered, release) = store
                .gate_on(fixture.snapshot.wal[0].object.key.clone())
                .await;
            let read = |owner| {
                load_wal(
                    &store,
                    &fixture.id,
                    &fixture.snapshot,
                    Some(&cache),
                    owner,
                    None,
                )
            };
            let mut leader = Box::pin(read(&budget));
            assert!(futures::poll!(&mut leader).is_pending());
            entered.await.unwrap();
            let mut follower = Box::pin(read(&budget));
            assert!(futures::poll!(&mut follower).is_pending());
            assert_eq!(store.reads.load(Ordering::SeqCst), 1);
            // A different live owner must take its own GET and permit even on the identical reference.
            let foreign = read(&other).await.unwrap();
            assert_eq!(store.reads.load(Ordering::SeqCst), 2);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(other.reserved_bytes(), fixture.cost());
            drop(foreign);
            let value = if cancel_leader {
                drop(leader);
                assert!(release.send(()).is_err());
                let value = follower.await.unwrap();
                assert_eq!(store.reads.load(Ordering::SeqCst), 3);
                value
            } else {
                release.send(()).unwrap();
                let first = leader.await.unwrap();
                let second = follower.await.unwrap();
                assert!(TrackedArc::ptr_eq(&first[0], &second[0]));
                assert_eq!(store.reads.load(Ordering::SeqCst), 2);
                second
            };
            assert_eq!(budget.reserved_bytes(), fixture.cost());
            drop(value);
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(
                cache
                    .wal_decode_flights
                    .as_ref()
                    .unwrap()
                    .1
                    .available_permits(),
                16
            );
            let mut wrong_receipt = fixture.snapshot.clone();
            wrong_receipt.wal[0].digest = "0".repeat(64);
            assert!(matches!(
                load_wal(
                    &store,
                    &fixture.id,
                    &wrong_receipt,
                    Some(&cache),
                    &budget,
                    None
                )
                .await,
                Err(Error::Corrupt(_))
            ));
            assert_eq!(budget.reserved_bytes(), 0);
            assert!(read(&budget).await.is_ok());
        }
        let owner = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let mut protected = SnapshotCache::new_uncached_with_verified_wal_reuse(
            2 << 20,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        assert!(protected.enable_verified_wal_decode_flights(owner).is_err());
    }

    #[tokio::test]
    async fn verified_wal_decode_flights_custom_participants_coalesces_large_spawn_blocking_decode()
    {
        for cancel_leader in [false, true] {
            let id = IndexId {
                tenant: "synthetic".into(),
                index: "wal-offload".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            };
            let mutations: Vec<Mutation> = (0..40)
                .map(|i| Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{i:03}"),
                        vector: vec![1.0, i as f32],
                        text: Some("x".repeat(120)),
                        metadata: BTreeMap::new(),
                    },
                })
                .collect();
            let batch = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: schema.version,
                request_id: "batch-large-offload".into(),
                mutations,
            };
            let payload = Bytes::from(serde_json::to_vec(&batch).unwrap());
            assert!(
                payload.len() >= 4096,
                "fixture must cross WAL_DECODE_OFFLOAD_BYTES, got {}",
                payload.len()
            );
            let digest = s3v_format::layout::checksum(&payload);
            let object = ObjectRef {
                key: "v1/tenants/synthetic/indexes/wal-offload/wal/large".into(),
                sha256: digest.clone(),
                bytes: payload.len() as u64,
            };
            let reference = WalRef {
                object,
                token: CommitToken {
                    first_sequence: 1,
                    last_sequence: 40,
                },
                request_id: batch.request_id,
                digest,
                slot: None,
            };
            let snapshot = Snapshot {
                schema,
                cursor: 40,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![reference],
            };
            let cost = snapshot.wal[0].object.bytes as usize;
            let fixture = WalFixture {
                id: id.clone(),
                snapshot,
                payload,
            };
            let store = WalStore::new(&[&fixture]);
            let budget = SharedWalBatchBudget::with_capacity(cost, Arc::new(UnitObserver)).unwrap();
            let mut cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            cache.enable_verified_wal_decode_reuse();
            assert!(
                cache
                    .enable_verified_wal_decode_flights_with_participants(budget.clone(), 0)
                    .is_err()
            );
            cache
                .enable_verified_wal_decode_flights_with_participants(budget.clone(), 32)
                .unwrap();
            let (entered, release) = store
                .gate_on(fixture.snapshot.wal[0].object.key.clone())
                .await;
            let read = || {
                load_wal(
                    &store,
                    &fixture.id,
                    &fixture.snapshot,
                    Some(&cache),
                    &budget,
                    None,
                )
            };
            let mut joined = Vec::new();
            for _ in 0..32 {
                let mut f = Box::pin(read());
                assert!(futures::poll!(&mut f).is_pending());
                joined.push(f);
            }
            entered.await.unwrap();
            assert_eq!(store.reads.load(Ordering::SeqCst), 1);
            let value = if cancel_leader {
                drop(joined.remove(0));
                assert!(release.send(()).is_err());
                let mut results = Vec::new();
                for f in joined {
                    results.push(f.await.unwrap());
                }
                for r in &results[1..] {
                    assert!(TrackedArc::ptr_eq(&results[0][0], &r[0]));
                }
                assert_eq!(store.reads.load(Ordering::SeqCst), 2);
                results.pop().unwrap()
            } else {
                release.send(()).unwrap();
                let mut results = Vec::new();
                for f in joined {
                    results.push(f.await.unwrap());
                }
                for r in &results[1..] {
                    assert!(TrackedArc::ptr_eq(&results[0][0], &r[0]));
                }
                assert_eq!(store.reads.load(Ordering::SeqCst), 1);
                results.pop().unwrap()
            };
            assert_eq!(value[0].mutations.len(), 40);
            assert_eq!(budget.reserved_bytes(), cost);
            drop(value);
            // The 4 MiB cache retains the decoded batch after the caller drops its handle.
            assert_eq!(budget.reserved_bytes(), cost);
            assert_eq!(
                cache
                    .wal_decode_flights
                    .as_ref()
                    .unwrap()
                    .1
                    .available_permits(),
                32
            );
            drop(cache);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn verified_wal_decode_flights_bound_joiners_before_get_admission() {
        let fixture = WalFixture::new("bounded");
        let store = WalStore::new(&[&fixture]);
        let budget =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        let mut cache = SnapshotCache::new(24 << 10, Arc::new(NoopFactory), Arc::new(UnitObserver));
        cache.enable_verified_wal_decode_reuse();
        cache
            .enable_verified_wal_decode_flights(budget.clone())
            .unwrap();
        let (entered, release) = store
            .gate_on(fixture.snapshot.wal[0].object.key.clone())
            .await;
        let read = || {
            load_wal(
                &store,
                &fixture.id,
                &fixture.snapshot,
                Some(&cache),
                &budget,
                None,
            )
        };
        let mut joined = Vec::new();
        for _ in 0..16 {
            let mut participant = Box::pin(read());
            assert!(futures::poll!(&mut participant).is_pending());
            joined.push(participant);
        }
        entered.await.unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);
        // Overflow still needs its own ordinary GET and live-value permit.
        let overflow = read().await.unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 2);
        assert_eq!(budget.reserved_bytes(), fixture.cost());
        drop(overflow);
        drop(joined);
        assert!(release.send(()).is_err());
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(
            cache
                .wal_decode_flights
                .as_ref()
                .unwrap()
                .1
                .available_permits(),
            16
        );
    }

    #[tokio::test]
    async fn protected_wal_reuse_retains_only_weak_identities() {
        let fixture = WalFixture::new("protected");
        let store = WalStore::new(&[&fixture]);
        let owner =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        let mut cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
            2 << 20,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        cache.enable_wal_key_summaries();
        assert!(cache.wal_key_summaries.is_none());
        assert_eq!(cache.wal.budget, 0);
        assert_eq!(cache.checkpoints.budget, 0);
        assert_eq!(cache.centroid_pages.budget, 0);
        let read = || {
            load_wal(
                &store,
                &fixture.id,
                &fixture.snapshot,
                Some(&cache),
                &owner,
                None,
            )
        };
        let first = read().await.unwrap();
        let second = read().await.unwrap();
        assert!(TrackedArc::ptr_eq(&first[0], &second[0]));
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);
        assert_eq!(owner.reserved_bytes(), fixture.cost());
        drop((first, second));
        assert_eq!(owner.reserved_bytes(), 0);
        let (entries, bytes, capacity) = cache.verified_wal_decode_directory_usage();
        assert_eq!((entries, capacity), (1, 128 << 10));
        assert!((1..=capacity).contains(&bytes));
        drop(read().await.unwrap());
        assert_eq!(store.reads.load(Ordering::SeqCst), 2);
        assert_eq!(owner.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn verified_wal_reuse_checks_identity_and_owner_and_expires_after_readers_release() {
        let fixture = WalFixture::new("one");
        let store = WalStore::new(&[&fixture]);
        let owner =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        // The entry's ordinary decoded-cache charge is larger than its slice;
        // this isolates the weak directory from all strong-cache hits.
        let mut cache =
            SnapshotCache::new(24 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        let allocation = cache.wal.budget;
        cache.enable_wal_key_summaries();
        let summary_budget = cache.wal_key_summaries.as_ref().unwrap().budget;
        cache.enable_verified_wal_decode_reuse();
        cache.enable_verified_wal_decode_reuse();
        assert_eq!(
            cache.wal.budget + cache.live_wal.as_ref().unwrap().budget,
            allocation
        );
        assert_eq!(
            cache.wal_key_summaries.as_ref().unwrap().budget,
            summary_budget
        );
        let read = |budget| {
            load_wal(
                &store,
                &fixture.id,
                &fixture.snapshot,
                Some(&cache),
                budget,
                None,
            )
        };

        // One GET is already active when another reader publishes the verified
        // value. Its completion and a subsequent lookup both avoid a second decode.
        let (started, release) = store
            .gate_on(fixture.snapshot.wal[0].object.key.clone())
            .await;
        let mut first_timing = MaterializationTiming::default();
        let first = load_wal(
            &store,
            &fixture.id,
            &fixture.snapshot,
            Some(&cache),
            &owner,
            Some(&mut first_timing),
        );
        let mut first = Box::pin(first);
        assert!(futures::poll!(&mut first).is_pending());
        started.await.unwrap();
        let live = read(&owner).await.unwrap();
        assert_eq!(cache.wal.bytes(), 0);
        release.send(()).unwrap();
        let completed = first.await.unwrap();
        assert!(TrackedArc::ptr_eq(&live[0], &completed[0]));
        assert_eq!(first_timing.wal_retention.decoded_batches, 0);
        assert_eq!(first_timing.wal_retention.live_hits_after_fetch, 1);
        let mut timing = MaterializationTiming::default();
        let early = load_wal(
            &store,
            &fixture.id,
            &fixture.snapshot,
            Some(&cache),
            &owner,
            Some(&mut timing),
        )
        .await
        .unwrap();
        assert!(TrackedArc::ptr_eq(&live[0], &early[0]));
        assert_eq!(
            (
                timing.wal_blob_fetches,
                timing.wal_retention.live_decode_hits
            ),
            (0, 1)
        );
        assert_eq!(owner.reserved_bytes(), fixture.cost());

        // A changed digest, tenant or schema cannot borrow the live value.
        let mut changed = fixture.snapshot.clone();
        changed.wal[0].digest = "0".repeat(64);
        assert!(
            load_wal(&store, &fixture.id, &changed, Some(&cache), &owner, None)
                .await
                .is_err()
        );
        let foreign = IndexId {
            tenant: "other".into(),
            ..fixture.id.clone()
        };
        assert!(
            load_wal(
                &store,
                &foreign,
                &fixture.snapshot,
                Some(&cache),
                &owner,
                None
            )
            .await
            .is_err()
        );
        changed = fixture.snapshot.clone();
        changed.schema.dimension += 1;
        assert!(
            load_wal(&store, &fixture.id, &changed, Some(&cache), &owner, None)
                .await
                .is_err()
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 5);

        let separate =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        let independent = read(&separate).await.unwrap();
        assert!(!TrackedArc::ptr_eq(&independent[0], &live[0]));
        assert_eq!(separate.reserved_bytes(), fixture.cost());
        drop((independent, live, completed, early));
        assert_eq!((owner.reserved_bytes(), separate.reserved_bytes()), (0, 0));
        let mut expired = MaterializationTiming::default();
        load_wal(
            &store,
            &fixture.id,
            &fixture.snapshot,
            Some(&cache),
            &owner,
            Some(&mut expired),
        )
        .await
        .unwrap();
        assert_eq!(
            (
                expired.wal_blob_fetches,
                expired.wal_retention.decoded_batches
            ),
            (1, 1)
        );
        assert_eq!(owner.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn refused_wal_get_counts_an_attempt_without_plaintext() {
        struct Refused;
        #[async_trait::async_trait]
        impl SnapshotRead for Refused {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                Err(Error::Capacity("storage pending operation limit".into()))
            }
        }
        let fixture = WalFixture::new("one");
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let mut timing = MaterializationTiming::default();
        let result = load_wal(
            &Refused,
            &fixture.id,
            &fixture.snapshot,
            None,
            &budget,
            Some(&mut timing),
        )
        .await;
        assert!(matches!(result, Err(Error::Capacity(_))));
        assert_eq!(timing.wal_blob_fetches, 1);
        assert_eq!(timing.wal_cache_hits, 0);
        assert_eq!(timing.wal_batch_bytes, 0);
    }

    #[tokio::test]
    async fn cached_and_outstanding_batches_share_one_charge_until_last_release() {
        let first = WalFixture::new("one");
        let second = WalFixture::new("two");
        let capacity = first.cost();
        assert!(capacity > 0 && capacity == second.cost());
        let store = WalStore::new(&[&first, &second]);
        let budget = SharedWalBatchBudget::with_capacity(capacity, Arc::new(UnitObserver)).unwrap();
        let cache = SnapshotCache::new(1024 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        let batches = load_wal(
            &store,
            &first.id,
            &first.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        let second_load = load_wal(
            &store,
            &first.id,
            &first.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert!(TrackedArc::ptr_eq(&batches[0], &second_load[0]));
        assert_eq!(budget.reserved_bytes(), capacity);
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);
        let replayed = crate::replay_borrowed(
            &first.snapshot,
            batches.iter().map(|batch| batch.batch()),
            0,
            BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(replayed["record-one"].sequence, 1);

        // The outstanding query values outlive cache destruction. A different
        // valid batch still performs its read/decode before immediate capacity
        // rejection; object I/O and decode transients are separate ownership.
        drop(cache);
        assert_eq!(budget.reserved_bytes(), capacity);
        let error = match load_wal(&store, &second.id, &second.snapshot, None, &budget, None).await
        {
            Err(error) => error,
            Ok(batches) => panic!("unexpected pressure bypass: {} batches", batches.len()),
        };
        assert!(matches!(error, Error::Capacity(message) if message == "decoded WAL batch bytes"));
        assert_eq!(store.reads.load(Ordering::SeqCst), 2);
        drop(batches);
        assert_eq!(budget.reserved_bytes(), capacity);
        drop(second_load);
        assert_eq!(budget.reserved_bytes(), 0);

        let recovered = load_wal(&store, &second.id, &second.snapshot, None, &budget, None)
            .await
            .unwrap();
        assert_eq!(recovered[0].request_id, "batch-two");
        assert_eq!(store.reads.load(Ordering::SeqCst), 3);
        drop(recovered);
        assert_eq!(budget.reserved_bytes(), 0);
        // Replayed records are independent clones, not budget-owned batch data.
        assert_eq!(replayed["record-one"].document.vector, [1.0, 0.0]);
    }

    #[tokio::test]
    async fn shared_owner_covers_wal_misses_hits_eviction_and_recovery() {
        let first = WalFixture::new("one");
        let second = WalFixture::new("two");
        let third = WalFixture::new("tri");
        let cost = first.cost();
        assert_eq!(cost, second.cost());
        assert_eq!(cost, third.cost());
        let store = WalStore::new(&[&first, &second, &third]);
        let owner = Arc::new(SharedDecodedValueBudget::with_capacity(cost * 2).unwrap());
        let budget =
            SharedWalBatchBudget::with_shared_budget(owner.clone(), Arc::new(UnitObserver));
        let mut cache =
            SnapshotCache::new(1024 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        cache.wal.budget = 1024 + first.payload.len() * 4 + 512;

        let batches = load_wal(
            &store,
            &first.id,
            &first.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        let hit = load_wal(
            &store,
            &first.id,
            &first.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert!(TrackedArc::ptr_eq(&batches[0], &hit[0]));
        assert_eq!(owner.reserved_bytes(), cost);
        assert!(budget.shares_decoded_value_budget(&owner));
        assert_eq!(store.reads.load(Ordering::SeqCst), 1);

        let second_batches = load_wal(
            &store,
            &second.id,
            &second.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        let second_hit = load_wal(
            &store,
            &second.id,
            &second.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert!(TrackedArc::ptr_eq(&second_batches[0], &second_hit[0]));
        assert_eq!(store.reads.load(Ordering::SeqCst), 2);
        assert_eq!(owner.reserved_bytes(), cost * 2);
        let first_key = WalKey {
            index: first.id.clone(),
            schema: first.snapshot.schema.clone(),
            reference: first.snapshot.wal[0].clone(),
        };
        assert!(cache.wal.get(&first_key).is_none());

        // A duplicate miss still authenticates and fully decodes before its
        // per-type capacity error. The other value class shares this exact pool.
        let error = match load_wal(
            &store,
            &third.id,
            &third.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        {
            Ok(_) => panic!("two live WAL values must exhaust the shared owner"),
            Err(error) => error,
        };
        assert!(matches!(error, Error::Capacity(message) if message == "decoded WAL batch bytes"));
        assert_eq!(store.reads.load(Ordering::SeqCst), 3);
        assert_eq!(owner.reserved_bytes(), cost * 2);
        drop(second_hit);
        drop(batches);
        assert_eq!(owner.reserved_bytes(), cost * 2);
        drop(hit);
        assert_eq!(owner.reserved_bytes(), cost);

        // Reloading the evicted value charges once again, even while the prior
        // evicted value is outstanding in its reader. Dropping that reader and
        // then the last cached Arc follows the exact lifetimes, not request IDs.
        let recovered = load_wal(
            &store,
            &first.id,
            &first.snapshot,
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(store.reads.load(Ordering::SeqCst), 4);
        assert_eq!(owner.reserved_bytes(), cost * 2);
        drop(second_batches);
        assert_eq!(owner.reserved_bytes(), cost);
        drop(recovered);
        assert_eq!(owner.reserved_bytes(), cost);
        drop(cache);
        assert_eq!(owner.reserved_bytes(), 0);

        let recovered = load_wal(&store, &third.id, &third.snapshot, None, &budget, None)
            .await
            .unwrap();
        assert_eq!(recovered[0].request_id, "batch-tri");
        assert_eq!(store.reads.load(Ordering::SeqCst), 5);
        assert_eq!(owner.reserved_bytes(), cost);
        drop(recovered);
        assert_eq!(owner.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn cancelling_an_uncached_partial_load_releases_and_can_retry() {
        for shared in [false, true] {
            let first = WalFixture::new("one");
            let second = WalFixture::new("two");
            let store = WalStore::new(&[&first, &second]);
            let capacity = first.cost() + second.cost();
            let budget = if shared {
                SharedWalBatchBudget::with_shared_budget(
                    Arc::new(SharedDecodedValueBudget::with_capacity(capacity).unwrap()),
                    Arc::new(UnitObserver),
                )
            } else {
                SharedWalBatchBudget::with_capacity(capacity, Arc::new(UnitObserver)).unwrap()
            };
            assert_eq!(budget.has_shared_budget(), shared);
            let mut snapshot = first.snapshot.clone();
            snapshot.cursor = 2;
            let mut second_reference = second.snapshot.wal[0].clone();
            second_reference.token.first_sequence = 2;
            second_reference.token.last_sequence = 2;
            snapshot.wal.push(second_reference);
            let (started, release) = store
                .gate_on(second.snapshot.wal[0].object.key.clone())
                .await;
            let mut work = Box::pin(load_wal(&store, &first.id, &snapshot, None, &budget, None));
            tokio::select! {
                _ = started => {}
                result = &mut work => match result {
                    Ok(batches) => panic!("load completed before the second read was released: {} batches", batches.len()),
                    Err(error) => panic!("load failed before the intended read gate: {error:?}"),
                },
            }
            assert_eq!(budget.reserved_bytes(), first.cost());
            assert_eq!(store.reads.load(Ordering::SeqCst), 2);
            drop(work);
            assert_eq!(budget.reserved_bytes(), 0);
            assert!(release.send(()).is_err());

            let batches = load_wal(&store, &first.id, &snapshot, None, &budget, None)
                .await
                .unwrap();
            assert_eq!(batches.len(), 2);
            assert_eq!(budget.reserved_bytes(), capacity);
            let replayed = crate::replay_borrowed(
                &snapshot,
                batches.iter().map(|batch| batch.batch()),
                0,
                BTreeMap::new(),
            )
            .unwrap();
            assert_eq!(replayed.len(), 2);
            drop(batches);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    type ReplayFuture<'a> = futures::future::BoxFuture<'a, Result<(u64, TrackedArc<Records>)>>;

    async fn wait_for_replay(
        control: ReplayControl,
        expected: ReplayEvent,
        work: Option<&mut ReplayFuture<'_>>,
    ) -> ReplayControl {
        let waiter = tokio::task::spawn_blocking(move || {
            let actual = control
                .events
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|error| panic!("replay must reach {expected:?}: {error}"));
            assert_eq!(actual, expected);
            control
        });
        match work {
            Some(work) => {
                tokio::select! {
                    control = waiter => control.unwrap(),
                    result = work => panic!("replay future must not finish while gated at {expected:?}: {result:?}"),
                }
            }
            None => waiter.await.unwrap(),
        }
    }

    async fn advance_replay(
        control: ReplayControl,
        expected: ReplayEvent,
        work: Option<&mut ReplayFuture<'_>>,
    ) -> ReplayControl {
        control.release.send(()).unwrap();
        wait_for_replay(control, expected, work).await
    }

    fn replay_work<'a>(
        store: &'a WalStore,
        factory: &'a NoopFactory,
        fixture: &'a WalFixture,
        cpu: Arc<Semaphore>,
        budget: &'a SharedWalBatchBudget,
    ) -> ReplayFuture<'a> {
        Box::pin(materialize_vector_snapshot(
            store,
            factory,
            &fixture.id,
            fixture.snapshot.clone(),
            cpu,
            None,
            budget,
            None,
        ))
    }

    #[tokio::test]
    async fn replay_cpu_refusal_releases_decoded_wal() {
        let fixture = WalFixture::new("one");
        let store = WalStore::new(&[&fixture]);
        let budget =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        let cpu = Arc::new(Semaphore::new(1));
        let held = cpu.acquire().await.unwrap();
        let mut timing = MaterializationTiming::default();
        let result = materialize_vector_snapshot(
            &store,
            &NoopFactory,
            &fixture.id,
            fixture.snapshot.clone(),
            cpu.clone(),
            None,
            &budget,
            Some(&mut timing),
        )
        .await;
        assert!(matches!(result, Err(Error::Capacity(reason)) if reason == "CPU operations"));
        assert_eq!(timing.cpu_refusal, Some("wal_replay"));
        assert!(timing.wal_blob_fetches > 0);
        assert_eq!(budget.reserved_bytes(), 0);
        drop(held);
        replay_work(&store, &NoopFactory, &fixture, cpu, &budget)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn materialized_read_wait_keeps_one_cpu_budget_and_releases_decoded_wal() {
        let fixture = WalFixture::new("one");
        let store = WalStore::new(&[&fixture]);
        let budget =
            SharedWalBatchBudget::with_capacity(fixture.cost(), Arc::new(UnitObserver)).unwrap();
        let cpu = Arc::new(Semaphore::new(1));
        let held = cpu.acquire().await.unwrap();
        // The in-memory WAL store is ready immediately. The charged decoded
        // batch proves the read reached replay before we cancel or release.
        let factory = NoopFactory;
        let waiting = || {
            Box::pin(with_materialized_read_cpu_wait(
                Duration::from_millis(50),
                replay_work(&store, &factory, &fixture, cpu.clone(), &budget),
            ))
        };
        let mut cancelled = waiting();
        assert!(futures::poll!(&mut cancelled).is_pending());
        assert_eq!(budget.reserved_bytes(), fixture.cost());
        drop(cancelled);
        assert_eq!(budget.reserved_bytes(), 0);
        let mut timing = MaterializationTiming::default();
        let timeout = with_materialized_read_cpu_wait(
            Duration::from_millis(1),
            materialize_vector_snapshot(
                &store,
                &factory,
                &fixture.id,
                fixture.snapshot.clone(),
                cpu.clone(),
                None,
                &budget,
                Some(&mut timing),
            ),
        )
        .await;
        assert!(matches!(timeout, Err(Error::Capacity(_))));
        assert_eq!(timing.read_cpu_waits, 1);
        assert!(timing.read_cpu_wait >= Duration::from_millis(1));
        assert_eq!(timing.cpu_refusal, Some("wal_replay"));
        assert_eq!(budget.reserved_bytes(), 0);
        let mut resumed = waiting();
        assert!(futures::poll!(&mut resumed).is_pending());
        assert_eq!(budget.reserved_bytes(), fixture.cost());
        drop(held);
        resumed.await.unwrap();
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(cpu.available_permits(), 1);
    }

    async fn check_cancelled_replay(fail: bool) {
        let fixture = WalFixture::new("one");
        let store = WalStore::new(&[&fixture]);
        let factory = NoopFactory;
        let capacity = fixture.cost();
        let (gate, mut control) = ReplayGate::channel();
        control.fail.store(fail, Ordering::SeqCst);
        let mut budget =
            SharedWalBatchBudget::with_capacity(capacity, Arc::new(UnitObserver)).unwrap();
        budget.set_replay_gate(gate);
        let cpu = Arc::new(Semaphore::new(1));
        let mut work = replay_work(&store, &factory, &fixture, cpu.clone(), &budget);
        control = wait_for_replay(control, ReplayEvent::Completed, Some(&mut work)).await;
        assert_eq!(budget.reserved_bytes(), capacity);
        assert_eq!(cpu.available_permits(), 0);
        drop(work);
        assert_eq!(budget.reserved_bytes(), capacity);
        assert_eq!(cpu.available_permits(), 0);

        control = advance_replay(control, ReplayEvent::BatchesReleased, None).await;
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(cpu.available_permits(), 0);
        control.release.send(()).unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(5), cpu.clone().acquire_owned())
            .await
            .expect("detached replay must finish")
            .unwrap();
        drop(permit);
        assert_eq!(budget.reserved_bytes(), 0);

        if fail {
            let mut work = replay_work(&store, &factory, &fixture, cpu.clone(), &budget);
            control = wait_for_replay(control, ReplayEvent::Completed, Some(&mut work)).await;
            control = advance_replay(control, ReplayEvent::BatchesReleased, Some(&mut work)).await;
            assert_eq!(budget.reserved_bytes(), 0);
            assert_eq!(cpu.available_permits(), 0);
            control.release.send(()).unwrap();
            let error = work.await.unwrap_err();
            assert!(
                matches!(error, Error::Dependency(message) if message == "injected WAL replay failure")
            );
        }
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(cpu.available_permits(), 1);
    }

    #[tokio::test]
    async fn cancelled_successful_replay_releases_batches_before_cpu() {
        check_cancelled_replay(false).await;
    }

    #[tokio::test]
    async fn cancelled_failing_replay_releases_batches_before_cpu() {
        check_cancelled_replay(true).await;
    }
}

#[tokio::test]
async fn distinct_wal_admission_counts_initializers_and_releases_cancelled_slots() {
    use bytes::Bytes;
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let a = wal_key(&id, &schema, 1);
    let b = wal_key(&id, &schema, 2);
    let loads = WalLoads {
        participants: Semaphore::new(3),
        fetch_slots: Some(Semaphore::new(1)),
        loads: Mutex::default(),
    };
    let mut leader = Box::pin(loads.read(&a, std::future::pending()));
    assert!(futures::poll!(&mut leader).is_pending());
    let mut follower = Box::pin(loads.read(&a, async { Ok(Bytes::from_static(b"a")) }));
    assert!(futures::poll!(&mut follower).is_pending());
    let calls = AtomicU64::default();
    let second = || async {
        calls.fetch_add(1, Relaxed);
        Ok(Bytes::from_static(b"b"))
    };
    let mut waiter = Box::pin(loads.read(&b, second()));
    assert!(futures::poll!(&mut waiter).is_pending());
    assert!(matches!(
        loads.read(&b, second()).await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(waiter.await, Err(Error::Capacity(_))));
    assert_eq!(calls.load(Relaxed), 0);
    drop(leader);
    assert_eq!(follower.await.unwrap(), b"a"[..]);
    assert_eq!(loads.read(&b, second()).await.unwrap(), b"b"[..]);
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(loads.participants.available_permits(), 3);
}

#[test]
fn wal_retention_records_bypass_reuse_and_eviction() {
    let cache = ReadCache::with_capacity(10, 2);
    let mut trace = WalRetentionTiming::default();
    for (key, charge, budget) in [(1, 6, 10), (1, 6, 10), (2, 8, 7), (2, 7, 7)] {
        cache.remember_with_budget(key, (), charge, budget, Some(&mut trace));
    }
    assert_eq!(trace.inserted, 2);
    assert_eq!(trace.already_present, 1);
    assert_eq!(trace.bypassed, 1);
    assert_eq!(trace.evicted_on_insert, 1);
    assert_eq!(trace.maximum_charge, 8);
    assert_eq!(trace.minimum_budget, Some(7));
    assert!(cache.get(&1).is_none());
    assert!(cache.get(&2).is_some());
}

#[tokio::test]
async fn coalesced_checkpoint_loads_enforce_participant_cap_timeout_and_telemetry() {
    use tokio::sync::Notify;

    let loads = CoalescedLoads::<u64, Arc<u64>>::new(3, Duration::from_millis(50));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());

    let leader = {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        loads.get_or_init(42, || {}, async move {
            entered.notify_waiters();
            release.notified().await;
            Ok(Arc::new(777))
        })
    };
    let mut leader = Box::pin(leader);
    assert!(futures::poll!(&mut leader).is_pending());

    let mut follower1 = Box::pin(loads.get_or_init(42, || {}, async { unreachable!() }));
    assert!(futures::poll!(&mut follower1).is_pending());
    let mut follower2 = Box::pin(loads.get_or_init(42, || {}, async { unreachable!() }));
    assert!(futures::poll!(&mut follower2).is_pending());

    // 4th participant exceeds the 3-participant cap cleanly.
    let overflow = loads.get_or_init(42, || {}, async { unreachable!() }).await;
    assert!(matches!(overflow, Err(Error::Capacity(_))));

    let snap = loads.telemetry();
    assert_eq!(snap.overlaps, 2);
    assert_eq!(snap.overflows, 1);
    assert_eq!(snap.active_waiters, 2);
    assert_eq!(snap.peak_waiters, 2);

    // Waiters time out cleanly after waiter_timeout while leader is still blocked.
    assert!(matches!(follower1.await, Err(Error::Capacity(_))));
    assert!(matches!(follower2.await, Err(Error::Capacity(_))));
    let after_timeout = loads.telemetry();
    assert_eq!(after_timeout.timeouts, 2);
    assert_eq!(after_timeout.active_waiters, 0);

    release.notify_waiters();
    assert_eq!(*leader.await.unwrap(), 777);
    assert_eq!(loads.participants.available_permits(), 3);
}

#[tokio::test]
async fn sharded_read_cache_preserves_exact_accounting_and_per_tenant_lru_under_concurrency() {
    use std::collections::HashSet;

    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let mut cache = ReadCache::<ScopedKey, u64>::with_capacity(4_000, 32);
    cache.set_per_tenant_budget(Some(2_000));

    // Verify keys hash across multiple stripes rather than collapsing to one stripe.
    let mut distinct_stripes = HashSet::new();
    for seq in 0..(READ_CACHE_STRIPES as u64) {
        let key = ScopedKey {
            id: IndexId {
                tenant: format!("t-{}", seq % 3),
                index: "idx".into(),
            },
            seq,
        };
        distinct_stripes.insert(cache_stripe_index(&key));
    }
    assert!(
        distinct_stripes.len() >= READ_CACHE_STRIPES / 2,
        "expected keys to spread across stripes, got {}",
        distinct_stripes.len()
    );

    // Concurrent writers/readers across multiple tasks must never exceed global or per-tenant caps.
    let mut handles = Vec::new();
    for worker in 0..8u64 {
        let cache = cache.clone();
        handles.push(tokio::spawn(async move {
            let tenant = format!("tenant-{}", worker % 3);
            let id = IndexId {
                tenant,
                index: "idx".into(),
            };
            for step in 0..200u64 {
                let key = ScopedKey {
                    id: id.clone(),
                    seq: worker * 1_000 + step,
                };
                cache.remember(key.clone(), step, 125);
                let _ = cache.get(&key);
            }
        }));
    }
    for handle in handles {
        handle.await.unwrap();
    }

    assert!(cache.bytes() <= 4_000);
    assert!(cache.len() <= 32);
    let stripe_bytes: usize = cache.stripes.iter().map(|s| s.read().bytes).sum();
    let stripe_entries: usize = cache.stripes.iter().map(|s| s.read().entries.len()).sum();
    assert_eq!(cache.bytes(), stripe_bytes);
    assert_eq!(cache.len(), stripe_entries);
    for t in ["tenant-0", "tenant-1", "tenant-2"] {
        assert!(cache.tenant_bytes(t) <= 2_000);
    }

    // Repeated gets on a single hot key trigger tombstone compaction and keep O(1) eviction exact.
    let mut compact_cache = ReadCache::<ScopedKey, u64>::with_capacity(500, 32);
    compact_cache.set_per_tenant_budget(Some(250));
    let hot_id = IndexId {
        tenant: "noisy".into(),
        index: "idx".into(),
    };
    let hot_key = ScopedKey {
        id: hot_id.clone(),
        seq: 1,
    };
    let cold_key = ScopedKey {
        id: hot_id.clone(),
        seq: 2,
    };
    compact_cache.remember(hot_key.clone(), 1, 100);
    compact_cache.remember(cold_key.clone(), 2, 100);
    for _ in 0..200 {
        assert!(compact_cache.get(&hot_key).is_some());
    }
    compact_cache.remember(ScopedKey { id: hot_id, seq: 3 }, 3, 150);
    assert!(compact_cache.get(&hot_key).is_some());
    assert!(compact_cache.get(&cold_key).is_none());
    assert_eq!(compact_cache.tenant_bytes("noisy"), 250);
    let hot_stripe = &compact_cache.stripes[cache_stripe_index(&hot_key)];
    let queue_len = hot_stripe
        .read()
        .tenant_order
        .get("noisy")
        .map_or(0, VecDeque::len);
    assert!(
        queue_len <= 64,
        "expected tombstone compaction to bound tenant_order, got {queue_len}"
    );
}

#[test]
fn read_cache_concurrent_fast_path_and_eviction_inserts_converge_under_tight_budget() {
    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let cache = Arc::new(ReadCache::<ScopedKey, u64>::with_capacity(600, 8));
    let threads = 4usize;
    let barrier = Arc::new(std::sync::Barrier::new(threads));
    std::thread::scope(|scope| {
        for tid in 0..threads {
            let cache = Arc::clone(&cache);
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                for seq in 0..200u64 {
                    let key = ScopedKey {
                        id: IndexId {
                            tenant: format!("tenant-{}", seq % 3),
                            index: format!("idx-{tid}"),
                        },
                        seq: seq + (tid as u64) * 1_000,
                    };
                    let charge = 150 + ((seq as usize) % 3) * 75;
                    let value = cache.remember(key, seq, charge);
                    assert_eq!(*value, seq);
                }
            });
        }
    });
    assert!(cache.bytes() <= 600);
    assert!(cache.len() <= 8);
    let stripe_bytes: usize = cache.stripes.iter().map(|s| s.read().bytes).sum();
    let stripe_entries: usize = cache.stripes.iter().map(|s| s.read().entries.len()).sum();
    assert_eq!(cache.bytes(), stripe_bytes);
    assert_eq!(cache.len(), stripe_entries);
}

#[test]
fn snapshot_cache_scales_compact_and_directory_entry_caps_with_budget() {
    struct StubBatch(Vec<u8>);

    impl ProtectedCandidateBatch for StubBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                0,
                CandidateFrame::from_plaintext(&self.0, s3v_index::Encoding::Int8),
            )])
        }
    }

    struct StubView;

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for StubView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            0
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            false
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    let budget = 512 * 1024 * 1024;
    let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    for i in 0..2000usize {
        let idx_id = IndexId {
            tenant: "t".into(),
            index: format!("shard-{i}"),
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1,
            object: ObjectRef {
                key: format!("checkpoints/{i}/manifest"),
                sha256: "a".into(),
                bytes: 256,
            },
        };
        let ckpt = CheckpointKey::new(idx_id, schema.clone(), manifest);
        let page_key = CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: ObjectRef {
                key: format!("checkpoints/{i}/page"),
                sha256: "b".into(),
                bytes: 512,
            },
        };
        cache.compact_candidates.remember(
            page_key.clone(),
            CachedCandidateBatch(Arc::new(StubBatch(vec![0u8; 64]))),
            1024,
        );
        cache.compact_rerank_pages.remember(
            page_key,
            crate::snapshot::CachedRerankPage::from_records(Records::new()),
            1024,
        );
        cache.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt.clone()),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            1024,
        );
        if i < 600 {
            cache
                .centroid_directories
                .remember(ckpt, Arc::new(StubView), 1024);
        }
    }

    assert_eq!(cache.compact_candidates.len(), 2000);
    assert_eq!(cache.compact_rerank_pages.len(), 2000);
    assert_eq!(cache.hierarchical_l1_partitions.len(), 2000);
    assert_eq!(cache.centroid_directories.len(), 600);
    assert!(cache.centroid_directories.bytes() <= cache.centroid_directories.budget);

    // Byte budget still strictly bounds entries.
    let small = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    for i in 0..40usize {
        let ckpt = CheckpointKey::new(
            IndexId {
                tenant: "t".into(),
                index: format!("small-{i}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: "a".into(),
                    bytes: 128,
                },
            },
        );
        small
            .centroid_directories
            .remember(ckpt, Arc::new(StubView), 1024);
    }
    assert!(small.centroid_directories.bytes() <= small.centroid_directories.budget);
}

#[test]
#[ignore = "Wave 5 ReadCache hit throughput microbenchmark"]
fn wave5_read_cache_hit_microbench() {
    use std::hash::{Hash, Hasher};

    let schema = IndexSchema {
        version: 1,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let make_keys = |count: usize| -> Vec<CheckpointPageKey> {
        (0..count)
            .map(|i| CheckpointPageKey {
                checkpoint: Arc::new(CheckpointKey::new(
                    IndexId {
                        tenant: format!("tenant-{}", i % 4),
                        index: format!("idx-{:04}", i % 16),
                    },
                    schema.clone(),
                    ManifestRef {
                        format_version: FORMAT_VERSION,
                        generation: 1,
                        indexed_through: 100,
                        object: ObjectRef {
                            key: format!(
                                "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/manifest",
                                i % 4,
                                i % 16,
                                i
                            ),
                            sha256: "a".repeat(64),
                            bytes: 4096,
                        },
                    },
                )),
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/l1-postings/0/{i}/0",
                        i % 4,
                        i % 16,
                        i
                    ),
                    sha256: "b".repeat(64),
                    bytes: 65536,
                },
            })
            .collect()
    };

    let keys = make_keys(64);
    let shared_cache = ReadCache::<CheckpointPageKey, u64>::with_capacity(64 * 1024 * 1024, 1024);
    let mut per_tenant_cache =
        ReadCache::<CheckpointPageKey, u64>::with_capacity(64 * 1024 * 1024, 1024);
    per_tenant_cache.set_per_tenant_budget(Some(32 * 1024 * 1024));
    for (i, k) in keys.iter().enumerate() {
        shared_cache.remember(k.clone(), i as u64, 1024);
        per_tenant_cache.remember(k.clone(), i as u64, 1024);
    }

    let iters = 200_000_usize;
    let t_sip = std::time::Instant::now();
    let mut sip_acc = 0_u64;
    for i in 0..iters {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        keys[i & 63].hash(&mut h);
        sip_acc ^= h.finish();
    }
    let sip_dt = t_sip.elapsed();

    let t_fast = std::time::Instant::now();
    let mut fast_acc = 0_usize;
    for i in 0..iters {
        fast_acc ^= cache_stripe_index(&keys[i & 63]);
    }
    let fast_dt = t_fast.elapsed();

    let t_shared = std::time::Instant::now();
    let mut shared_acc = 0_u64;
    for i in 0..iters {
        if let Some(v) = shared_cache.get(&keys[i & 63]) {
            shared_acc += *v;
        }
    }
    let shared_dt = t_shared.elapsed();

    let t_tenant = std::time::Instant::now();
    let mut tenant_acc = 0_u64;
    for i in 0..iters {
        if let Some(v) = per_tenant_cache.get(&keys[i & 63]) {
            tenant_acc += *v;
        }
    }
    let tenant_dt = t_tenant.elapsed();

    std::hint::black_box((sip_acc, fast_acc, shared_acc, tenant_acc));
    println!(
        "wave5_read_cache_hit_microbench ({iters} ops, CheckpointPageKey): siphash_only={:.1} ns/op | fasthash_only={:.1} ns/op | shared_get={:.1} ns/hit | per_tenant_get={:.1} ns/hit",
        sip_dt.as_nanos() as f64 / iters as f64,
        fast_dt.as_nanos() as f64 / iters as f64,
        shared_dt.as_nanos() as f64 / iters as f64,
        tenant_dt.as_nanos() as f64 / iters as f64,
    );
}

#[test]
fn rerank_records_charge_accounts_decoded_ram_without_encoded_double_count() {
    let empty = CachedRerankPage::from_sorted_vec(Vec::new());
    assert_eq!(
        crate::snapshot::compact_search::rerank_records_charge(&empty),
        1024
    );

    let metadata = BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]);
    let metadata_json_len = serde_json::to_vec(&metadata).unwrap().len();
    let doc = VersionedDocument {
        sequence: 7,
        document: Document {
            key: "doc-0001".into(),
            vector: vec![0.25_f32; 768],
            metadata,
            text: Some("hello".into()),
        },
    };
    let page = CachedRerankPage::from_sorted_vec(vec![doc]);
    assert!(page.is_f16(), "0.25_f32 coordinates pack losslessly as F16");
    let expected = std::mem::size_of::<CachedRerankPage>()
        + "doc-0001".len()
        + std::mem::size_of::<u32>()
        + std::mem::size_of::<u64>()
        + 768 * std::mem::size_of::<u16>()
        + metadata_json_len
        + std::mem::size_of::<u32>()
        + "hello".len()
        + std::mem::size_of::<u32>()
        + 1
        + page.meta_bytes();
    let charge = crate::snapshot::compact_search::rerank_records_charge(&page);
    assert_eq!(charge, page.resident_bytes_estimate());
    assert_eq!(charge, expected.max(1024));
    assert!(
        charge < 768 * std::mem::size_of::<f32>() + 300,
        "slab-packed page must avoid per-doc Arc/BTreeMap/String heap overhead (charge={charge})"
    );
}

#[test]
fn read_cache_scan_resistant_cyclic_working_set_retains_hot_entries() {
    use super::read_cache::{CacheEntry, PrehashedLru, cache_key_hash};

    let capacity = 100usize;
    let hot_count = 90usize;
    let working_set = 120usize; // 120% of capacity
    let charge = 1024usize;
    let budget = capacity * charge;

    // 1. PrehashedLru directly: >= 70% hit rate under 2-bit CLOCK on 120% cyclic working set.
    let mut lru = PrehashedLru::<usize, usize>::default();
    let mut seq = 1u64;
    for key in 0..hot_count {
        let hash = cache_key_hash(&key);
        lru.put_hashed(
            hash,
            CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
        );
        seq += 1;
        assert!(lru.get_mut_hashed(hash, &key).is_some());
        assert!(lru.get_mut_hashed(hash, &key).is_some());
    }
    let mut clock_hits = 0usize;
    let mut clock_lookups = 0usize;
    for cycle in 0..4 {
        for key in 0..working_set {
            let hash = cache_key_hash(&key);
            let hit = if let Some(entry) = lru.get_mut_hashed(hash, &key) {
                entry.set_access_seq(seq);
                seq += 1;
                true
            } else {
                if lru.len() >= capacity {
                    let _ = lru.pop_lru_with_clock(|_| {
                        let s = seq;
                        seq += 1;
                        s
                    });
                }
                lru.put_hashed(
                    hash,
                    CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
                );
                seq += 1;
                false
            };
            if cycle >= 1 {
                clock_lookups += 1;
                if hit {
                    clock_hits += 1;
                }
            }
        }
    }
    assert_eq!(clock_lookups, 3 * working_set);
    let prehashed_pct = (clock_hits * 100) / clock_lookups;
    assert!(
        prehashed_pct >= 70,
        "expected >= 70% hit rate under 2-bit CLOCK PrehashedLru, got {prehashed_pct}% ({clock_hits}/{clock_lookups})"
    );

    // 2. Full 64-stripe ReadCache (both per-tenant and shared lockless read-hit modes).
    let run_read_cache = |per_tenant: Option<usize>| -> (usize, usize, ReadCache<usize, usize>) {
        let mut cache = ReadCache::<usize, usize>::with_capacity(budget, capacity);
        if let Some(cap) = per_tenant {
            cache.set_per_tenant_budget(Some(cap));
        }
        for key in 0..hot_count {
            cache.remember(key, key, charge);
            assert!(cache.get(&key).is_some());
            assert!(cache.get(&key).is_some());
        }
        let mut hits = 0usize;
        let mut lookups = 0usize;
        for cycle in 0..4 {
            for key in 0..working_set {
                let hit = cache.get(&key).is_some();
                if !hit {
                    cache.remember(key, key, charge);
                }
                if cycle >= 1 {
                    lookups += 1;
                    if hit {
                        hits += 1;
                    }
                }
            }
        }
        (hits, lookups, cache)
    };

    let (rc_clock_hits, rc_clock_lookups, rc_clock_cache) = run_read_cache(Some(budget));
    let rc_pct = (rc_clock_hits * 100) / rc_clock_lookups;
    assert!(
        rc_pct >= 70,
        "expected >= 70% hit rate under 2-bit CLOCK ReadCache, got {rc_pct}% ({rc_clock_hits}/{rc_clock_lookups})"
    );
    assert!(rc_clock_cache.bytes() <= budget);
    assert!(rc_clock_cache.len() <= capacity);

    let (shared_clock_hits, shared_clock_lookups, shared_clock_cache) = run_read_cache(None);
    let shared_pct = (shared_clock_hits * 100) / shared_clock_lookups;
    assert!(
        shared_pct >= 70,
        "expected >= 70% hit rate under lockless shared_get 2-bit CLOCK ReadCache, got {shared_pct}% ({shared_clock_hits}/{shared_clock_lookups})"
    );
    assert!(shared_clock_cache.bytes() <= budget);
    assert!(shared_clock_cache.len() <= capacity);
}

#[test]
fn read_cache_scan_resistant_per_tenant_invariants_remain_exact() {
    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let mut cache = ReadCache::<ScopedKey, u64>::with_capacity(1_000, 16);
    cache.set_per_tenant_budget(Some(500));
    let a = IndexId {
        tenant: "tenant-a".into(),
        index: "idx".into(),
    };
    let b = IndexId {
        tenant: "tenant-b".into(),
        index: "idx".into(),
    };
    let k = |id: &IndexId, seq: u64| ScopedKey {
        id: id.clone(),
        seq,
    };

    // Warm A's hot keys (freq = 2) and insert cold scan keys for A and B.
    for seq in 0..3u64 {
        cache.remember(k(&a, seq), seq, 100);
        assert!(cache.get(&k(&a, seq)).is_some());
        assert!(cache.get(&k(&a, seq)).is_some());
    }
    cache.remember(k(&a, 10), 10, 100); // cold for A (total A = 400 <= 500)
    cache.remember(k(&b, 1), 1, 300); // cold for B (total B = 300 <= 500)

    // Exceed A's per-tenant budget: cold key (10) must evict before hot keys (0..3).
    cache.remember(k(&a, 11), 11, 200);
    assert!(cache.get(&k(&a, 10)).is_none());
    for seq in 0..3u64 {
        assert!(cache.get(&k(&a, seq)).is_some());
    }
    assert!(cache.tenant_bytes("tenant-a") <= 500);
    assert_eq!(cache.tenant_bytes("tenant-b"), 300);

    let stripe_bytes: usize = cache.stripes.iter().map(|s| s.read().bytes).sum();
    let stripe_entries: usize = cache.stripes.iter().map(|s| s.read().entries.len()).sum();
    assert_eq!(cache.bytes(), stripe_bytes);
    assert_eq!(cache.len(), stripe_entries);
}

#[tokio::test]
async fn read_cache_scan_resistant_per_tenant_concurrent_warm_reads_preserve_invariants() {
    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let mut cache = ReadCache::<ScopedKey, u64>::with_capacity(2_000, 64);
    cache.set_per_tenant_budget(Some(1_000));
    let hot_id = IndexId {
        tenant: "tenant-hot".into(),
        index: "idx".into(),
    };
    let noisy_id = IndexId {
        tenant: "tenant-noisy".into(),
        index: "idx".into(),
    };
    for seq in 0..4u64 {
        let k = ScopedKey {
            id: hot_id.clone(),
            seq,
        };
        cache.remember(k.clone(), seq, 100);
        // Promote to warm (freq > 0) so concurrent hits stay on the RwLock::read() fast path.
        assert_eq!(cache.get(&k).as_deref(), Some(&seq));
        assert_eq!(cache.get(&k).as_deref(), Some(&seq));
    }

    let mut handles = Vec::new();
    for worker in 0..8u64 {
        let cache = cache.clone();
        let hot_id = hot_id.clone();
        let noisy_id = noisy_id.clone();
        handles.push(tokio::spawn(async move {
            for step in 0..250u64 {
                let hot_key = ScopedKey {
                    id: hot_id.clone(),
                    seq: step % 4,
                };
                assert!(cache.get(&hot_key).is_some());
                let scan_key = ScopedKey {
                    id: noisy_id.clone(),
                    seq: worker * 1_000 + step,
                };
                cache.remember(scan_key.clone(), step, 125);
                let _ = cache.get(&scan_key);
                let miss_key = ScopedKey {
                    id: hot_id.clone(),
                    seq: 100_000 + step,
                };
                assert!(cache.get(&miss_key).is_none());
            }
        }));
    }
    for handle in handles {
        handle.await.unwrap();
    }

    assert!(cache.bytes() <= 2_000);
    assert!(cache.len() <= 64);
    assert!(cache.tenant_bytes("tenant-hot") <= 1_000);
    assert!(cache.tenant_bytes("tenant-noisy") <= 1_000);
    for seq in 0..4u64 {
        let k = ScopedKey {
            id: hot_id.clone(),
            seq,
        };
        assert_eq!(cache.get(&k).as_deref(), Some(&seq));
    }
    let stripe_bytes: usize = cache.stripes.iter().map(|s| s.read().bytes).sum();
    let stripe_entries: usize = cache.stripes.iter().map(|s| s.read().entries.len()).sum();
    assert_eq!(cache.bytes(), stripe_bytes);
    assert_eq!(cache.len(), stripe_entries);
}

#[test]
fn snapshot_cache_disables_per_tenant_tracking_when_cap_covers_budget_and_rebalances_rerank() {
    let budget = 8192usize;
    let mut cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    assert_eq!(cache.compact_candidates.budget, budget * 3 / 4);
    assert_eq!(cache.compact_rerank_pages.budget, budget / 2);
    assert_eq!(
        cache.hierarchical_l1_partitions.budget,
        super::read_cache::SharedSnapshotBytePool::meta_ceiling(budget).max(budget / 6)
    );
    assert_eq!(cache.centroid_directories.budget, budget / 4);
    assert_eq!(cache.delta_overlays.budget, budget / 4);
    assert!(
        cache.compact_candidates.budget <= budget
            && cache.compact_rerank_pages.budget <= budget
            && cache.hierarchical_l1_partitions.budget <= budget
            && cache.centroid_directories.budget <= budget
            && cache.delta_overlays.budget <= budget,
        "all elastic ANN sub-cache ceilings must fit within aggregate pool budget"
    );

    // Equal cap (8192 == 8192) disables per-tenant tracking, unlocking lockless shared_get.
    cache.set_per_tenant_budget(8192);
    assert_eq!(cache.checkpoints.per_tenant_budget, None);
    assert_eq!(cache.compact_rerank_pages.per_tenant_budget, None);
    assert_eq!(cache.wal.per_tenant_budget, None);

    // Greater cap (16384 >= 8192) also keeps per-tenant tracking disabled.
    cache.set_per_tenant_budget(16384);
    assert_eq!(cache.checkpoints.per_tenant_budget, None);
    assert_eq!(cache.compact_rerank_pages.per_tenant_budget, None);

    // Smaller cap (< configured_budget) enforces strict proportional per-tenant caps.
    cache.set_per_tenant_budget(4096);
    assert_eq!(
        cache.checkpoints.per_tenant_budget,
        Some(cache.checkpoints.budget / 2)
    );
    assert_eq!(
        cache.compact_rerank_pages.per_tenant_budget,
        Some(cache.compact_rerank_pages.budget / 2)
    );

    // Zero cap strictly enforces zero-byte per-tenant cap.
    cache.set_per_tenant_budget(0);
    assert_eq!(cache.checkpoints.per_tenant_budget, Some(0));
    assert_eq!(cache.compact_rerank_pages.per_tenant_budget, Some(0));
}

#[test]
fn snapshot_cache_enforces_aggregate_budget_across_modes_and_subcaches() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let budget = 256 * 1024usize;
    for reuse_replay in [false, true] {
        for cache_pages in [false, true] {
            let mut cache = SnapshotCache::new_with_replay_cache(
                budget,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
                reuse_replay,
            );
            cache.share_checkpoint_loads(cache_pages);
            assert!(
                cache.checkpoints.budget
                    + cache.packed_manifests.budget
                    + cache.packed_pages.budget
                    + cache.packed_point_records.budget
                    <= budget,
                "canonical packed/checkpoint budgets exceeded total budget (reuse_replay={reuse_replay}, cache_pages={cache_pages})"
            );

            for i in 0..48usize {
                let id = IndexId {
                    tenant: format!("t-{}", i % 3),
                    index: format!("s-{i}"),
                };
                let manifest = ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{i}/manifest"),
                        sha256: format!("{i:064x}"),
                        bytes: 128,
                    },
                };
                let ckpt = CheckpointKey::new(id.clone(), schema.clone(), manifest);
                let page_key = CheckpointPageKey {
                    checkpoint: Arc::new(ckpt.clone()),
                    object: ObjectRef {
                        key: format!("checkpoints/{i}/page"),
                        sha256: format!("{i:064x}"),
                        bytes: 256,
                    },
                };
                cache
                    .checkpoints
                    .remember(ckpt.clone(), Records::new(), 4096);
                cache
                    .packed_pages
                    .remember(page_key.clone(), Records::new(), 4096);
                cache.compact_rerank_pages.remember(
                    page_key.clone(),
                    crate::snapshot::CachedRerankPage::from_records(Records::new()),
                    4096,
                );
                cache.hierarchical_l1_partitions.remember(
                    HierarchicalPartitionKey {
                        checkpoint: Arc::new(ckpt.clone()),
                        l0: 0,
                    },
                    HierarchicalL1Partition::new(0, Vec::new(), None, false),
                    4096,
                );
                cache.delta_overlays.remember(
                    ckpt.clone(),
                    crate::snapshot::replay_cache::ReplayOverlay {
                        changed: Default::default(),
                        records: Default::default(),
                    },
                    4096,
                );
                cache.centroid_directories.remember(
                    ckpt.clone(),
                    Arc::new(TestSummaryView {
                        packed: true,
                        has_delta: Some(false),
                        pages: Vec::new(),
                        obj: page_key.object.clone(),
                    }),
                    2048,
                );
                cache.columnar_rerank_indexes().put(
                    format!("idx-sha-{i}"),
                    Arc::new(crate::snapshot::cache::CachedColumnarRerankIndex {
                        header: s3v_format::ColumnarRerankHeader {
                            index: id,
                            schema: schema.clone(),
                            cursor: 1,
                            precision: s3v_format::VectorStoragePrecision::F32,
                            row_count: 4,
                            total_bytes: 64,
                            key_offsets_offset: 0,
                            key_offsets_len: 8,
                            sorted_keys_offset: 8,
                            sorted_keys_len: 8,
                            sequences_offset: 16,
                            sequences_len: 32,
                            vectors_offset: 48,
                            vectors_len: 32,
                            metadata_offsets_offset: 80,
                            metadata_offsets_len: 8,
                            metadata_blob_offset: 88,
                            metadata_blob_len: 0,
                        },
                        keys: vec![format!("key-{i}"); 8],
                        sequences: vec![1, 2, 3, 4],
                    }),
                );
                assert!(
                    cache.resident_bytes() <= budget,
                    "aggregate resident bytes {} exceeded budget {budget} at step {i} (reuse_replay={reuse_replay}, cache_pages={cache_pages})",
                    cache.resident_bytes()
                );
            }
        }
    }
}

#[test]
#[ignore = "Wave 7 scan-resistant ReadCache cyclic working-set microbenchmark"]
fn wave7_read_cache_scan_resistant_microbench() {
    let capacity = 1000usize;
    let hot_count = 900usize;
    let working_set = 1200usize; // 120% of capacity
    let charge = 1024usize;
    let budget = capacity * charge;
    let cycles = 12usize;

    let cache = ReadCache::<usize, usize>::with_capacity(budget, capacity);
    for key in 0..hot_count {
        cache.remember(key, key, charge);
        let _ = cache.get(&key);
        let _ = cache.get(&key);
    }
    let start = std::time::Instant::now();
    let mut hits = 0usize;
    let mut lookups = 0usize;
    for cycle in 0..cycles {
        for key in 0..working_set {
            let hit = cache.get(&key).is_some();
            if !hit {
                cache.remember(key, key, charge);
            }
            if cycle >= 1 {
                lookups += 1;
                if hit {
                    hits += 1;
                }
            }
        }
    }
    let dt = start.elapsed();
    std::hint::black_box(cache.bytes());
    println!(
        "wave7_read_cache_scan_resistant_microbench (cap={capacity}, ws={working_set}): clock_2bit_hit={:.1}% ({:.2} ms)",
        hits as f64 * 100.0 / lookups as f64,
        dt.as_secs_f64() * 1e3,
    );
}

#[test]
fn read_cache_scan_resistant_concurrent_shared_reads_promotions_evictions_and_budget_transitions() {
    use super::read_cache::cache_key_hash;

    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let make_key = |tenant: &str, index: &str, seq: u64| ScopedKey {
        id: IndexId {
            tenant: tenant.into(),
            index: index.into(),
        },
        seq,
    };
    let assert_accounting =
        |cache: &ReadCache<ScopedKey, u64>, max_bytes: usize, max_len: usize| {
            assert!(cache.bytes() <= max_bytes);
            assert!(cache.len() <= max_len);
            let stripe_bytes: usize = cache.stripes.iter().map(|s| s.read().bytes).sum();
            let stripe_entries: usize = cache.stripes.iter().map(|s| s.read().entries.len()).sum();
            assert_eq!(cache.bytes(), stripe_bytes);
            assert_eq!(cache.len(), stripe_entries);
        };

    let budget = 3_200usize;
    let max_entries = 32usize;
    let cache = ReadCache::<ScopedKey, u64>::with_capacity(budget, max_entries);
    assert!(cache.per_tenant_budget.is_none());

    // Preload 12 hot keys and saturate them to f == 3 so concurrent readers hit the zero-atomic-write fast path.
    let hot_keys: Vec<ScopedKey> = (0..12u64)
        .map(|seq| make_key("tenant-hot", "idx-hot", seq))
        .collect();
    for (i, key) in hot_keys.iter().enumerate() {
        cache.remember(key.clone(), i as u64, 100);
        for _ in 0..3 {
            assert_eq!(*cache.get(key).unwrap(), i as u64);
        }
        let hash = cache_key_hash(key);
        let stripe = cache.stripes[cache_stripe_index(key)].read();
        let (freq, _) = stripe.entries.peek_hashed_with_freq(hash, key).unwrap();
        assert_eq!(freq, 3, "hot key must saturate at freq == 3");
    }

    // Insert 8 cold keys (freq == 0) that concurrent readers will promote from f=0 -> f=1+.
    let cold_keys: Vec<ScopedKey> = (100..108u64)
        .map(|seq| make_key("tenant-cold", "idx-cold", seq))
        .collect();
    for (i, key) in cold_keys.iter().enumerate() {
        cache.remember(key.clone(), 100 + i as u64, 100);
        let hash = cache_key_hash(key);
        let stripe = cache.stripes[cache_stripe_index(key)].read();
        let (freq, _) = stripe.entries.peek_hashed_with_freq(hash, key).unwrap();
        assert_eq!(freq, 0, "fresh key must start cold (freq == 0)");
    }

    // Multi-threaded phase: hot f=3 shared reads, misses, cold->hot promotions, eviction inserts, and evict_tenant/evict_index.
    let shared_cache = Arc::new(cache);
    let threads = 8usize;
    let barrier = Arc::new(std::sync::Barrier::new(threads));
    std::thread::scope(|scope| {
        for tid in 0..threads {
            let cache = Arc::clone(&shared_cache);
            let barrier = Arc::clone(&barrier);
            let hot_keys = &hot_keys;
            let cold_keys = &cold_keys;
            let make_key = &make_key;
            scope.spawn(move || {
                barrier.wait();
                for step in 0..400u64 {
                    // Shared-read hot hit (f=3)
                    let hot_idx = (step as usize + tid) % hot_keys.len();
                    if let Some(val) = cache.get(&hot_keys[hot_idx]) {
                        assert_eq!(*val, hot_idx as u64);
                    }
                    // Shared-read miss
                    let miss_key = make_key("tenant-miss", "idx-miss", 9_000_000 + step);
                    assert!(cache.get(&miss_key).is_none());

                    // Cold->hot promotions
                    let cold_idx = (step as usize + tid) % cold_keys.len();
                    if let Some(val) = cache.get(&cold_keys[cold_idx]) {
                        assert_eq!(*val, 100 + cold_idx as u64);
                    }

                    // Scan inserts forcing evictions
                    if step % 4 == 0 {
                        let tenant = if tid % 2 == 0 {
                            "tenant-scan-a"
                        } else {
                            "tenant-scan-b"
                        };
                        let idx_name = if step % 8 == 0 {
                            "idx-drop"
                        } else {
                            "idx-keep"
                        };
                        let scan_key = make_key(tenant, idx_name, (tid as u64) * 10_000 + step);
                        let val = cache.remember(scan_key, step, 100);
                        assert_eq!(*val, step);
                    }

                    if step % 80 == 40 && tid == 0 {
                        let _ = cache.evict_tenant("tenant-scan-a");
                    }
                    if step % 80 == 60 && tid == 1 {
                        let _ = cache.evict_index(&IndexId {
                            tenant: "tenant-scan-b".into(),
                            index: "idx-drop".into(),
                        });
                    }
                }
            });
        }
    });

    let mut cache =
        Arc::try_unwrap(shared_cache).unwrap_or_else(|_| panic!("all worker handles joined"));
    assert_accounting(&cache, budget, max_entries);

    // Transition None -> Some(cap): must rebuild tenant_order and trim over-budget tenants cleanly.
    cache.remember(make_key("tenant-burst", "idx-1", 1), 1, 600);
    cache.remember(make_key("tenant-burst", "idx-1", 2), 2, 600);
    cache.set_per_tenant_budget(Some(700));
    assert!(cache.tenant_bytes("tenant-burst") <= 700);
    assert_accounting(&cache, budget, max_entries);

    // Exercise per-tenant write-locked reads + evictions under Some(cap), then transition back to None.
    for seq in 10..30u64 {
        let key = make_key("tenant-burst", "idx-1", seq);
        cache.remember(key.clone(), seq, 200);
        let _ = cache.get(&key);
    }
    assert!(cache.tenant_bytes("tenant-burst") <= 700);
    assert_accounting(&cache, budget, max_entries);

    cache.set_per_tenant_budget(None);
    assert!(cache.per_tenant_budget.is_none());
    let resumed_key = make_key("tenant-resumed", "idx-1", 777);
    cache.remember(resumed_key.clone(), 777, 100);
    assert_eq!(*cache.get(&resumed_key).unwrap(), 777); // f=0 -> 1
    assert_eq!(*cache.get(&resumed_key).unwrap(), 777); // f=1 -> 2
    assert_eq!(*cache.get(&resumed_key).unwrap(), 777); // f=2 -> 3
    assert_eq!(*cache.get(&resumed_key).unwrap(), 777); // f=3 shared read hit
    assert_accounting(&cache, budget, max_entries);
}

#[test]
fn cached_rerank_page_precomputes_inv_norms_and_prevalidated_flag() {
    let make_doc = |key: &str, vec: Vec<f32>, seq: u64| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector: vec,
            metadata: BTreeMap::new(),
            text: None,
        },
    };

    let d1 = make_doc("doc-a", vec![3.0, 4.0], 1);
    let d2 = make_doc("doc-b", vec![0.0, 5.0, 12.0], 2);

    // Cosine validated sorted vec: inv_norms populated, prevalidated = true.
    let cosine_page =
        CachedRerankPage::from_validated_sorted_vec(vec![d1.clone(), d2.clone()], Metric::Cosine);
    assert_eq!(
        cosine_page.inv_norms_bytes(),
        2 * std::mem::size_of::<f64>()
    );
    let row_a = cosine_page.lookup_row_by_key("doc-a").unwrap();
    assert_eq!(cosine_page.sequence_at(row_a), 1);
    assert_eq!(cosine_page.vector_cow_at(row_a).as_ref(), &[3.0, 4.0]);
    assert!(cosine_page.prevalidated());
    assert!((cosine_page.inv_norm_at(row_a).unwrap() - (1.0 / 5.0)).abs() < 1e-12);
    let row_b = cosine_page.lookup_row_by_key("doc-b").unwrap();
    assert_eq!(cosine_page.sequence_at(row_b), 2);
    assert_eq!(cosine_page.vector_cow_at(row_b).as_ref(), &[0.0, 5.0, 12.0]);
    assert!((cosine_page.inv_norm_at(row_b).unwrap() - (1.0 / 13.0)).abs() < 1e-12);
    assert!(cosine_page.lookup_row_by_key("missing").is_none());

    // Euclidean validated sorted vec: inv_norms = None, inv_norms_bytes = 0, prevalidated = true.
    let euclid_page = CachedRerankPage::from_validated_sorted_vec(
        vec![d1.clone(), d2.clone()],
        Metric::Euclidean,
    );
    assert_eq!(euclid_page.inv_norms_bytes(), 0);
    let row_euc = euclid_page.lookup_row_by_key("doc-a").unwrap();
    assert!(euclid_page.inv_norm_at(row_euc).is_none());
    assert!(euclid_page.prevalidated());

    // Validated records (BTreeMap -> sorted).
    let mut records = Records::new();
    records.insert("doc-b".into(), d2.clone());
    records.insert("doc-a".into(), d1.clone());
    let validated_records_page =
        CachedRerankPage::from_validated_records(records.clone(), Metric::Cosine);
    assert_eq!(
        validated_records_page.inv_norms_bytes(),
        2 * std::mem::size_of::<f64>()
    );
    let rec_row = validated_records_page.lookup_row_by_key("doc-b").unwrap();
    assert!(validated_records_page.prevalidated());
    assert!((validated_records_page.inv_norm_at(rec_row).unwrap() - (1.0 / 13.0)).abs() < 1e-12);

    // Unvalidated constructors remain compatible with inv_norms = None, prevalidated = false.
    let unval_records = CachedRerankPage::from_records(records);
    assert_eq!(unval_records.inv_norms_bytes(), 0);
    let u_row = unval_records.lookup_row_by_key("doc-a").unwrap();
    assert_eq!(unval_records.sequence_at(u_row), 1);
    assert!(unval_records.inv_norm_at(u_row).is_none());
    assert!(!unval_records.prevalidated());

    let unval_vec = CachedRerankPage::from_sorted_vec(vec![d1, d2]);
    assert_eq!(unval_vec.inv_norms_bytes(), 0);
    let uv_row = unval_vec.lookup_row_by_key("doc-b").unwrap();
    assert!(unval_vec.inv_norm_at(uv_row).is_none());
    assert!(!unval_vec.prevalidated());
}

#[test]
#[ignore = "Wave 8 concurrent ReadCache shared RwLock vs write-lock hits microbenchmark"]
fn wave8_read_cache_concurrent_hits_microbench() {
    let schema = IndexSchema {
        version: 1,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let keys: Vec<CheckpointPageKey> = (0..64usize)
        .map(|i| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: format!("tenant-{}", i % 4),
                    index: format!("idx-{:04}", i % 16),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 100,
                    object: ObjectRef {
                        key: format!(
                            "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/manifest",
                            i % 4,
                            i % 16,
                            i
                        ),
                        sha256: "a".repeat(64),
                        bytes: 4096,
                    },
                },
            )),
            object: ObjectRef {
                key: format!(
                    "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/l1-postings/0/{i}/0",
                    i % 4,
                    i % 16,
                    i
                ),
                sha256: "b".repeat(64),
                bytes: 65536,
            },
        })
        .collect();

    let shared_cache = ReadCache::<CheckpointPageKey, u64>::with_capacity(64 * 1024 * 1024, 1024);
    let mut per_tenant_cache =
        ReadCache::<CheckpointPageKey, u64>::with_capacity(64 * 1024 * 1024, 1024);
    per_tenant_cache.set_per_tenant_budget(Some(32 * 1024 * 1024));

    for (i, k) in keys.iter().enumerate() {
        shared_cache.remember(k.clone(), i as u64, 1024);
        per_tenant_cache.remember(k.clone(), i as u64, 1024);
        for _ in 0..3 {
            assert!(shared_cache.get(k).is_some());
            assert!(per_tenant_cache.get(k).is_some());
        }
    }

    let threads = 8usize;
    let ops_per_thread = 200_000usize;
    let run_bench = |cache: &ReadCache<CheckpointPageKey, u64>| -> (std::time::Duration, u64) {
        let barrier = std::sync::Barrier::new(threads);
        let t0 = std::time::Instant::now();
        let total_acc: u64 = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let barrier = &barrier;
                let keys = &keys;
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    let mut acc = 0_u64;
                    let start = tid * 7;
                    for i in 0..ops_per_thread {
                        if let Some(v) = cache.get(&keys[(start + i) & 63]) {
                            acc = acc.wrapping_add(*v);
                        }
                    }
                    acc
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .fold(0_u64, u64::wrapping_add)
        });
        (t0.elapsed(), total_acc)
    };

    let (shared_dt, shared_acc) = run_bench(&shared_cache);
    let (tenant_dt, tenant_acc) = run_bench(&per_tenant_cache);
    std::hint::black_box((shared_acc, tenant_acc));
    let total_ops = (threads * ops_per_thread) as f64;
    let shared_mops = total_ops / shared_dt.as_secs_f64() / 1e6;
    let tenant_mops = total_ops / tenant_dt.as_secs_f64() / 1e6;
    println!(
        "wave8_read_cache_concurrent_hits_microbench ({threads}x{ops_per_thread}={total_ops:.0} hot hits): shared_rwlock_read={:.2} ms ({:.1} ns/hit, {:.2} M hits/s) | per_tenant_rwlock_read={:.2} ms ({:.1} ns/hit, {:.2} M hits/s) | ratio={:.2}x",
        shared_dt.as_secs_f64() * 1e3,
        shared_dt.as_nanos() as f64 / total_ops,
        shared_mops,
        tenant_dt.as_secs_f64() * 1e3,
        tenant_dt.as_nanos() as f64 / total_ops,
        tenant_mops,
        tenant_dt.as_secs_f64() / shared_dt.as_secs_f64(),
    );
}

#[test]
#[ignore = "Wave 11 release microbenchmark for zero-alloc borrowed CheckpointPageKeyRef ReadCache lookups"]
fn wave11_read_cache_borrowed_key_microbench() {
    let schema = IndexSchema {
        version: 1,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let keys: Vec<CheckpointPageKey> = (0..64usize)
        .map(|i| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: format!("tenant-{}", i % 4),
                    index: format!("idx-{:04}", i % 16),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 100,
                    object: ObjectRef {
                        key: format!(
                            "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/manifest",
                            i % 4,
                            i % 16,
                            i
                        ),
                        sha256: "a".repeat(64),
                        bytes: 4096,
                    },
                },
            )),
            object: ObjectRef {
                key: format!(
                    "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/l1-postings/0/{i}/0",
                    i % 4,
                    i % 16,
                    i
                ),
                sha256: "b".repeat(64),
                bytes: 65536,
            },
        })
        .collect();
    let cache = ReadCache::<CheckpointPageKey, u64>::with_capacity(64 * 1024 * 1024, 1024);
    for (i, k) in keys.iter().enumerate() {
        cache.remember(k.clone(), i as u64, 1024);
        assert!(cache.get(k).is_some());
    }

    let iters = 200_000usize;
    let t_owned = std::time::Instant::now();
    let mut acc_owned = 0u64;
    for i in 0..iters {
        let base = &keys[i & 63];
        let owned = CheckpointPageKey {
            checkpoint: base.checkpoint.clone(),
            object: base.object.clone(),
        };
        if let Some(v) = cache.get(&owned) {
            acc_owned = acc_owned.wrapping_add(*v);
        }
    }
    let dt_owned = t_owned.elapsed();

    let t_borrowed = std::time::Instant::now();
    let mut acc_borrowed = 0u64;
    for i in 0..iters {
        let base = &keys[i & 63];
        let borrowed = CheckpointPageKeyRef {
            checkpoint: &base.checkpoint,
            object: &base.object,
        };
        if let Some(v) = cache.get_ref(&borrowed) {
            acc_borrowed = acc_borrowed.wrapping_add(*v);
        }
    }
    let dt_borrowed = t_borrowed.elapsed();
    assert_eq!(acc_owned, acc_borrowed);
    std::hint::black_box((acc_owned, acc_borrowed));

    println!(
        "wave11_read_cache_borrowed_key_microbench ({iters} ops, CheckpointPageKey): owned_clone_get={:.1} ns/hit | borrowed_get_ref={:.1} ns/hit | speedup={:.2}x",
        dt_owned.as_nanos() as f64 / iters as f64,
        dt_borrowed.as_nanos() as f64 / iters as f64,
        dt_owned.as_secs_f64() / dt_borrowed.as_secs_f64(),
    );
}

#[test]
fn borrowed_cache_keys_match_owned_hashes_and_equivalence() {
    use super::read_cache::{KeyEquivalent, cache_key_hash};

    let schema = IndexSchema {
        version: 1,
        dimension: 64,
        metric: Metric::Cosine,
    };
    let make_checkpoint = |tenant: &str, index: &str, generation: u64| {
        CheckpointKey::new(
            IndexId {
                tenant: tenant.into(),
                index: index.into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation,
                indexed_through: 100 + generation,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/{tenant}/indexes/{index}/checkpoints/{generation}/manifest"
                    ),
                    sha256: format!("{generation:064x}"),
                    bytes: 4096,
                },
            },
        )
    };
    let make_object = |name: &str, byte_len: u64| ObjectRef {
        key: format!("objects/{name}"),
        sha256: "b".repeat(64),
        bytes: byte_len,
    };

    let ckpt_a = make_checkpoint("tenant-a", "idx-1", 1);
    let ckpt_b = make_checkpoint("tenant-b", "idx-2", 2);
    let obj_1 = make_object("page-1", 1024);
    let obj_2 = make_object("page-2", 2048);

    for (ckpt, obj, other_ckpt, other_obj) in [
        (&ckpt_a, &obj_1, &ckpt_b, &obj_2),
        (&ckpt_b, &obj_2, &ckpt_a, &obj_1),
    ] {
        let owned_page = CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: obj.clone(),
        };
        let borrowed_page = CheckpointPageKeyRef {
            checkpoint: ckpt,
            object: obj,
        };
        assert_eq!(cache_key_hash(&owned_page), cache_key_hash(&borrowed_page));
        assert!(borrowed_page.equivalent(&owned_page));
        assert_eq!(borrowed_page.tenant(), CacheScope::tenant(&owned_page));
        assert_eq!(borrowed_page.tenant(), KeyEquivalent::tenant(&owned_page));
        assert!(
            !CheckpointPageKeyRef {
                checkpoint: other_ckpt,
                object: obj,
            }
            .equivalent(&owned_page)
        );
        assert!(
            !CheckpointPageKeyRef {
                checkpoint: ckpt,
                object: other_obj,
            }
            .equivalent(&owned_page)
        );
    }

    for (ckpt, l0, other_ckpt, other_l0) in [
        (&ckpt_a, 0usize, &ckpt_b, 1usize),
        (&ckpt_b, 42usize, &ckpt_a, 7usize),
    ] {
        let owned_part = HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt.clone()),
            l0,
        };
        let borrowed_part = HierarchicalPartitionKeyRef {
            checkpoint: ckpt,
            l0,
        };
        assert_eq!(cache_key_hash(&owned_part), cache_key_hash(&borrowed_part));
        assert!(borrowed_part.equivalent(&owned_part));
        assert_eq!(borrowed_part.tenant(), CacheScope::tenant(&owned_part));
        assert_eq!(borrowed_part.tenant(), KeyEquivalent::tenant(&owned_part));
        assert!(
            !HierarchicalPartitionKeyRef {
                checkpoint: other_ckpt,
                l0,
            }
            .equivalent(&owned_part)
        );
        assert!(
            !HierarchicalPartitionKeyRef {
                checkpoint: ckpt,
                l0: other_l0,
            }
            .equivalent(&owned_part)
        );
    }
}

#[test]
fn read_cache_get_ref_and_get_charged_ref_parity_in_shared_and_per_tenant_modes() {
    use super::read_cache::cache_key_hash;

    let schema = IndexSchema {
        version: 1,
        dimension: 32,
        metric: Metric::Euclidean,
    };
    let make_checkpoint = |tenant: &str, index: &str, generation: u64| {
        CheckpointKey::new(
            IndexId {
                tenant: tenant.into(),
                index: index.into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation,
                indexed_through: generation,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/{tenant}/indexes/{index}/checkpoints/{generation}/manifest"
                    ),
                    sha256: format!("{generation:064x}"),
                    bytes: 2048,
                },
            },
        )
    };
    let make_object = |name: &str| ObjectRef {
        key: format!("pages/{name}"),
        sha256: "c".repeat(64),
        bytes: 4096,
    };

    let ckpt_a = make_checkpoint("tenant-a", "idx-a", 1);
    let ckpt_b = make_checkpoint("tenant-b", "idx-b", 2);

    // 1. CheckpointPageKey / CheckpointPageKeyRef under both shared and per-tenant modes.
    for per_tenant in [None, Some(300usize)] {
        let mut cache = ReadCache::<CheckpointPageKey, String>::with_capacity(1_000, 32);
        cache.set_per_tenant_budget(per_tenant);

        let obj_hot = make_object("hot");
        let obj_cold = make_object("cold");
        let obj_miss = make_object("miss");

        let owned_hot = CheckpointPageKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            object: obj_hot.clone(),
        };
        let borrowed_hot = CheckpointPageKeyRef {
            checkpoint: &ckpt_a,
            object: &obj_hot,
        };
        let owned_cold = CheckpointPageKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            object: obj_cold.clone(),
        };
        let borrowed_cold = CheckpointPageKeyRef {
            checkpoint: &ckpt_a,
            object: &obj_cold,
        };
        let owned_miss = CheckpointPageKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            object: obj_miss.clone(),
        };
        let borrowed_miss = CheckpointPageKeyRef {
            checkpoint: &ckpt_a,
            object: &obj_miss,
        };

        assert!(cache.get(&owned_miss).is_none());
        assert!(cache.get_ref(&borrowed_miss).is_none());
        assert!(cache.get_charged(&owned_miss).is_none());
        assert!(cache.get_charged_ref(&borrowed_miss).is_none());

        cache.remember(owned_hot.clone(), "val-hot".into(), 100);
        cache.remember(owned_cold.clone(), "val-cold".into(), 100);

        // Cold hit (freq 0 -> 1 via write-lock path), then warm hits (freq 1 -> 2 -> 3 via read-lock path in shared mode).
        let (v1, c1) = cache.get_charged_ref(&borrowed_hot).unwrap();
        assert_eq!(c1, 100);
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 1);
        }
        let v2 = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&v1, &v2));
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 2);
        }
        let v3 = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&v1, &v3));
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 3);
        }
        let owned_val = cache.get(&owned_hot).unwrap();
        let borrowed_val = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&owned_val, &borrowed_val));
        let (owned_c_val, owned_charge) = cache.get_charged(&owned_hot).unwrap();
        let (borrowed_c_val, borrowed_charge) = cache.get_charged_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&owned_c_val, &borrowed_c_val));
        assert_eq!(owned_charge, 100);
        assert_eq!(borrowed_charge, 100);

        // Cross-tenant isolation and eviction behavior when per_tenant_budget is active.
        if per_tenant.is_some() {
            let obj_b = make_object("tenant-b");
            let owned_b = CheckpointPageKey {
                checkpoint: Arc::new(ckpt_b.clone()),
                object: obj_b.clone(),
            };
            let borrowed_b = CheckpointPageKeyRef {
                checkpoint: &ckpt_b,
                object: &obj_b,
            };
            cache.remember(owned_b.clone(), "val-b".into(), 200);
            assert_eq!(
                cache
                    .get_charged_ref(&borrowed_b)
                    .map(|(v, c)| ((*v).clone(), c)),
                cache.get_charged(&owned_b).map(|(v, c)| ((*v).clone(), c))
            );

            // Pushing tenant-a over 300 bytes must evict cold `owned_cold` (freq=0) while keeping `owned_hot` (freq=3).
            let obj_new = make_object("new");
            cache.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(ckpt_a.clone()),
                    object: obj_new,
                },
                "val-new".into(),
                200,
            );
            assert!(cache.get_ref(&borrowed_cold).is_none());
            assert!(cache.get(&owned_cold).is_none());
            assert!(cache.get_ref(&borrowed_hot).is_some());
            assert!(cache.get_ref(&borrowed_b).is_some());
        }
    }

    // 2. HierarchicalPartitionKey / HierarchicalPartitionKeyRef under both shared and per-tenant modes.
    for per_tenant in [None, Some(300usize)] {
        let mut cache = ReadCache::<HierarchicalPartitionKey, String>::with_capacity(1_000, 32);
        cache.set_per_tenant_budget(per_tenant);

        let owned_hot = HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            l0: 3,
        };
        let borrowed_hot = HierarchicalPartitionKeyRef {
            checkpoint: &ckpt_a,
            l0: 3,
        };
        let owned_cold = HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            l0: 9,
        };
        let borrowed_cold = HierarchicalPartitionKeyRef {
            checkpoint: &ckpt_a,
            l0: 9,
        };
        let owned_miss = HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            l0: 99,
        };
        let borrowed_miss = HierarchicalPartitionKeyRef {
            checkpoint: &ckpt_a,
            l0: 99,
        };

        assert!(cache.get(&owned_miss).is_none());
        assert!(cache.get_ref(&borrowed_miss).is_none());
        assert!(cache.get_charged(&owned_miss).is_none());
        assert!(cache.get_charged_ref(&borrowed_miss).is_none());

        cache.remember(owned_hot.clone(), "part-3".into(), 100);
        cache.remember(owned_cold.clone(), "part-9".into(), 100);

        let (v1, c1) = cache.get_charged_ref(&borrowed_hot).unwrap();
        assert_eq!(c1, 100);
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 1);
        }
        let v2 = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&v1, &v2));
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 2);
        }
        let v3 = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&v1, &v3));
        {
            let stripe = cache.stripes[cache_stripe_index(&owned_hot)].read();
            let (freq, _) = stripe
                .entries
                .peek_hashed_with_freq(cache_key_hash(&borrowed_hot), &borrowed_hot)
                .unwrap();
            assert_eq!(freq, 3);
        }
        let owned_val = cache.get(&owned_hot).unwrap();
        let borrowed_val = cache.get_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&owned_val, &borrowed_val));
        let (owned_c_val, owned_charge) = cache.get_charged(&owned_hot).unwrap();
        let (borrowed_c_val, borrowed_charge) = cache.get_charged_ref(&borrowed_hot).unwrap();
        assert!(TrackedArc::ptr_eq(&owned_c_val, &borrowed_c_val));
        assert_eq!(owned_charge, 100);
        assert_eq!(borrowed_charge, 100);

        if per_tenant.is_some() {
            let owned_b = HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt_b.clone()),
                l0: 1,
            };
            let borrowed_b = HierarchicalPartitionKeyRef {
                checkpoint: &ckpt_b,
                l0: 1,
            };
            cache.remember(owned_b.clone(), "part-b".into(), 200);
            assert_eq!(
                cache
                    .get_charged_ref(&borrowed_b)
                    .map(|(v, c)| ((*v).clone(), c)),
                cache.get_charged(&owned_b).map(|(v, c)| ((*v).clone(), c))
            );

            cache.remember(
                HierarchicalPartitionKey {
                    checkpoint: Arc::new(ckpt_a.clone()),
                    l0: 10,
                },
                "part-10".into(),
                200,
            );
            assert!(cache.get_ref(&borrowed_cold).is_none());
            assert!(cache.get(&owned_cold).is_none());
            assert!(cache.get_ref(&borrowed_hot).is_some());
            assert!(cache.get_ref(&borrowed_b).is_some());
        }
    }
}

#[test]
fn snapshot_cache_borrowed_probe_helpers_hit_cached_entries() {
    let cache = SnapshotCache::new(
        4 * 1024 * 1024,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
    );
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/1/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 512,
            },
        },
    );
    let page_ref = ObjectRef {
        key: "checkpoints/1/centroid-page-0".into(),
        sha256: "b".repeat(64),
        bytes: 1024,
    };

    assert!(cache.cached_hierarchical_l1_partition(&ckpt, 5).is_none());
    let inserted_part = cache.hierarchical_l1_partitions.remember(
        HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt.clone()),
            l0: 5,
        },
        HierarchicalL1Partition::new(5, Vec::new(), None, false),
        1024,
    );
    let hit_part = cache.cached_hierarchical_l1_partition(&ckpt, 5).unwrap();
    assert!(TrackedArc::ptr_eq(&inserted_part, &hit_part));

    assert!(cache.cached_centroid_page(&ckpt, &page_ref).is_none());
    let inserted_page = cache.centroid_pages.remember(
        CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: page_ref.clone(),
        },
        CentroidPageData::from_records(Vec::new(), 128),
        1024,
    );
    let hit_page = cache.cached_centroid_page(&ckpt, &page_ref).unwrap();
    assert!(TrackedArc::ptr_eq(&inserted_page, &hit_page));
}

#[test]
fn hierarchical_partition_charge_accounts_lazy_center_tables() {
    use crate::snapshot::cache::hierarchical_partition_charge;
    use s3v_index::centroid_blocks::{Cluster, ClusterFieldHint, ClusterFilterHints};

    let empty = HierarchicalL1Partition::new(0, Vec::new(), None, false);
    assert!(hierarchical_partition_charge(&empty) >= 1024);

    let meta_sample = s3v_format::ColumnarRerankPageMeta {
        row_count: 1,
        first_cluster_row: 0,
        precision: s3v_format::VectorStoragePrecision::F16,
        sequences_offset: 0,
        vectors_offset: 8,
        metadata_offsets_offset: 16,
        metadata_blob_offset: 24,
        metadata_blob_len: 0,
        total_plaintext_bytes: 64,
    };

    for dim in [513usize, 768usize, 1025usize] {
        let mut fields = BTreeMap::new();
        for f in 0..8usize {
            fields.insert(
                format!("meta_field_long_name_{f}"),
                ClusterFieldHint {
                    present_count: 64,
                    numeric_count: 64,
                    min_number: Some(serde_json::Number::from(0)),
                    max_number: Some(serde_json::Number::from(100)),
                },
            );
        }
        let obj = ObjectRef {
            key: "checkpoints/tenant/idx/l1-postings/very/long/object/path/0001".into(),
            sha256: "a".repeat(64),
            bytes: 1024,
        };
        let rerank_obj = ObjectRef {
            key: "checkpoints/tenant/idx/l1-rerank/very/long/object/path/0001".into(),
            sha256: "b".repeat(64),
            bytes: 2048,
        };
        let clusters: Vec<Cluster> = (0..8)
            .map(|_| Cluster {
                center: vec![0.1_f64; dim],
                pages: vec![obj.clone()],
                encoding: Some(s3v_index::Encoding::ExRaBitQ4),
                rerank_pages: vec![rerank_obj.clone()],
                filter_terms: Some(vec![42u64; 128]),
                filter_hints: Some(ClusterFilterHints {
                    row_count: 64,
                    fields: fields.clone(),
                    fields_truncated: false,
                }),
                colocated_rerank: false,
                columnar_rerank_meta: vec![meta_sample.clone(); 4],
                posting_row_offsets: vec![0u32; 64],
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        let populated =
            HierarchicalL1Partition::new(0, clusters, Some(s3v_index::Encoding::ExRaBitQ4), false);

        // Force initialization of every lazy center table representation.
        let _flat = populated.flat_centers().expect("flat centers");
        let shared = populated.shared_centers();
        let rotated = populated
            .rotated_centers_f32(dim)
            .expect("rotated f32 centers");
        assert_eq!(shared.len(), 8);
        assert_eq!(shared[0].len(), dim);
        assert_eq!(rotated.len(), 8);

        let rot_dim = dim.next_power_of_two();
        let per_cluster_actual = dim * size_of::<f64>()
            + dim * size_of::<f32>()
            + dim * size_of::<f64>()
            + rot_dim * size_of::<f32>()
            + 128 * size_of::<u64>()
            + 8 * (24 + size_of::<ClusterFieldHint>())
            + 4 * size_of::<s3v_format::ColumnarRerankPageMeta>()
            + 64 * size_of::<u32>()
            + 2 * (size_of::<ObjectRef>() + obj.key.len() + obj.sha256.len());
        let expected_min = 8 * per_cluster_actual;
        let charge = hierarchical_partition_charge(&populated);
        assert!(
            charge >= expected_min,
            "dim={dim} charge {charge} must cover initialized lazy tables and metadata >= {expected_min}"
        );
    }
}

struct TestSummaryView {
    packed: bool,
    has_delta: Option<bool>,
    pages: Vec<(bool, Option<[u64; 4]>)>,
    obj: ObjectRef,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for TestSummaryView {
    fn packed(&self) -> bool {
        self.packed
    }
    fn page_count(&self) -> usize {
        self.pages.len()
    }
    fn page_may_match(&self, ordinal: usize, _filter: &s3v_filter::Filter) -> bool {
        self.pages[ordinal].0
    }
    fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
        CanonicalPageIdentity {
            object: std::borrow::Cow::Borrowed(&self.obj),
            watermark: 1,
            first: "",
            last: "",
            bytes: 0,
            summary: self.pages[ordinal].1,
        }
    }
    fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
        None
    }
    fn has_delta_overlay(&self) -> bool {
        self.has_delta.unwrap_or(true)
    }
    fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
        None
    }
    async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
        unreachable!()
    }
    async fn read_centroid_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_centroid_page_with_budget(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_rerank_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        unreachable!()
    }
    async fn read_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: usize,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: s3v_index::Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        unreachable!()
    }
}

struct DefaultDeltaView(TestSummaryView);

#[async_trait::async_trait]
impl ProtectedCheckpointView for DefaultDeltaView {
    fn packed(&self) -> bool {
        self.0.packed()
    }
    fn page_count(&self) -> usize {
        self.0.page_count()
    }
    fn page_may_match(&self, ordinal: usize, filter: &s3v_filter::Filter) -> bool {
        self.0.page_may_match(ordinal, filter)
    }
    fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
        self.0.page_identity(ordinal)
    }
    fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
        None
    }
    fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
        None
    }
    async fn read_page(&self, s: SnapshotReadRef<'_>, o: usize) -> Result<Records> {
        self.0.read_page(s, o).await
    }
    async fn read_centroid_page(
        &self,
        s: SnapshotReadRef<'_>,
        r: &ObjectRef,
    ) -> Result<CentroidPageData> {
        self.0.read_centroid_page(s, r).await
    }
    async fn read_centroid_page_with_budget(
        &self,
        s: SnapshotReadRef<'_>,
        r: &ObjectRef,
        b: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        self.0.read_centroid_page_with_budget(s, r, b).await
    }
    async fn read_rerank_page(
        &self,
        s: SnapshotReadRef<'_>,
        r: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        self.0.read_rerank_page(s, r).await
    }
    async fn read_page_with_workspace(
        &self,
        s: SnapshotReadRef<'_>,
        o: usize,
        w: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        self.0.read_page_with_workspace(s, o, w).await
    }
    async fn read_rerank_page_with_workspace(
        &self,
        s: SnapshotReadRef<'_>,
        r: &ObjectRef,
        w: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        self.0.read_rerank_page_with_workspace(s, r, w).await
    }
    async fn read_candidate_batch(
        &self,
        s: SnapshotReadRef<'_>,
        r: &ObjectRef,
        e: s3v_index::Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        self.0.read_candidate_batch(s, r, e).await
    }
}

#[test]
fn cached_shard_filter_definitely_empty_enforces_zero_false_negatives() {
    use s3v_filter::Filter;
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let obj = ObjectRef {
        key: "p0".into(),
        sha256: "0".repeat(64),
        bytes: 64,
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let id = IndexId {
        tenant: "t".into(),
        index: "idx".into(),
    };
    let filter = Filter::Eq {
        field: "shard".into(),
        value: serde_json::json!(0),
    };
    let snap_for_gen = |gen_num: u64| {
        let m = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: gen_num,
            indexed_through: 100,
            object: ObjectRef {
                key: format!("checkpoints/{gen_num}/manifest"),
                sha256: "a".repeat(64),
                bytes: 128,
            },
        };
        let s = Snapshot {
            wal_floor: 100,
            schema: schema.clone(),
            cursor: 100,
            wal: Vec::new(),
            manifest: Some(m.clone()),
            slot_cut: None,
        };
        let k = CheckpointKey::new(id.clone(), schema.clone(), m);
        (s, k)
    };
    let (clean_snap, ckpt_key) = snap_for_gen(1);

    // Uncached directory -> false
    let cache = SnapshotCache::new(
        4 * 1024 * 1024,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &clean_snap, &filter));

    // Cached packed directory with clean WAL, no deltas, all summaries present and missing -> true
    cache.centroid_directories.remember(
        ckpt_key,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4])), (false, Some([0; 4]))],
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(cache.cached_shard_filter_definitely_empty(&id, &clean_snap, &filter));

    // Pre-watermark WAL entry (seq <= 100, cursor == 100) still skips safely -> true
    let mut pre_watermark_wal_snap = clean_snap.clone();
    pre_watermark_wal_snap
        .wal
        .push(wal_key(&id, &schema, 100).reference);
    assert!(cache.cached_shard_filter_definitely_empty(&id, &pre_watermark_wal_snap, &filter));

    // Cursor ahead of indexed_through -> false
    let mut cursor_ahead_snap = clean_snap.clone();
    cursor_ahead_snap.cursor = 101;
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &cursor_ahead_snap, &filter));

    // Post-watermark WAL entry (seq 101 > 100) -> false
    let mut wal_snap = clean_snap.clone();
    wal_snap.wal.push(wal_key(&id, &schema, 101).reference);
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &wal_snap, &filter));

    // Delta overlay present -> false
    let (delta_snap, delta_key) = snap_for_gen(2);
    cache.centroid_directories.remember(
        delta_key,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(true),
            pages: vec![(false, Some([0; 4]))],
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &delta_snap, &filter));

    // Missing page summary -> false
    let (nosum_snap, nosum_key) = snap_for_gen(3);
    cache.centroid_directories.remember(
        nosum_key,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4])), (false, None)],
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &nosum_snap, &filter));

    // Non-packed view -> false
    let (unpacked_snap, unpacked_key) = snap_for_gen(4);
    cache.centroid_directories.remember(
        unpacked_key,
        Arc::new(TestSummaryView {
            packed: false,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4]))],
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &unpacked_snap, &filter));

    // Any matching page summary -> false
    let (match_snap, match_key) = snap_for_gen(5);
    cache.centroid_directories.remember(
        match_key,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4])), (true, Some([1; 4]))],
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &match_snap, &filter));

    // Zero packed pages -> vacuously empty -> true
    let (empty_pages_snap, empty_pages_key) = snap_for_gen(6);
    cache.centroid_directories.remember(
        empty_pages_key,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: obj.clone(),
        }),
        1024,
    );
    assert!(cache.cached_shard_filter_definitely_empty(&id, &empty_pages_snap, &filter));

    // Default trait `has_delta_overlay()` fails closed (`true`) -> false
    let (default_delta_snap, default_delta_key) = snap_for_gen(7);
    cache.centroid_directories.remember(
        default_delta_key,
        Arc::new(DefaultDeltaView(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4]))],
            obj,
        })),
        1024,
    );
    assert!(!cache.cached_shard_filter_definitely_empty(&id, &default_delta_snap, &filter));
}

#[test]
fn read_cache_off_lock_eviction_drop_reenters_same_stripe_without_deadlock() {
    use std::sync::{
        Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    enum CacheHandle {
        Weak(Weak<ReadCache<ScopedKey, ReenteringDrop>>),
        Cloned(ReadCache<ScopedKey, ReenteringDrop>),
    }

    impl CacheHandle {
        fn get(&self, key: &ScopedKey) -> Option<TrackedArc<ReenteringDrop>> {
            match self {
                Self::Weak(w) => w.upgrade().and_then(|c| c.get(key)),
                Self::Cloned(c) => c.get(key),
            }
        }

        fn remember(
            &self,
            key: ScopedKey,
            val: ReenteringDrop,
            charge: usize,
        ) -> Option<TrackedArc<ReenteringDrop>> {
            match self {
                Self::Weak(w) => w.upgrade().map(|c| c.remember(key, val, charge)),
                Self::Cloned(c) => Some(c.remember(key, val, charge)),
            }
        }

        fn assert_unlocked(&self, stripe: usize) {
            let assert_cache = |c: &ReadCache<ScopedKey, ReenteringDrop>| {
                assert!(
                    c.stripes[stripe].try_write().is_some(),
                    "stripe lock must be released before dropping evicted entry"
                );
                assert!(
                    c.evict_lock.try_acquire().is_some(),
                    "evict_lock must be released before dropping evicted entry"
                );
            };
            match self {
                Self::Weak(w) => {
                    if let Some(c) = w.upgrade() {
                        assert_cache(&c);
                    }
                }
                Self::Cloned(c) => assert_cache(c),
            }
        }
    }

    struct ReenteringDrop {
        cache: CacheHandle,
        target_stripe: usize,
        probe_key: ScopedKey,
        insert_key: ScopedKey,
        insert_charge: usize,
        dropped_once: Arc<AtomicBool>,
        drop_count: Arc<AtomicUsize>,
        reentered_get: Arc<AtomicBool>,
        reentered_insert: Arc<AtomicBool>,
    }

    impl Drop for ReenteringDrop {
        fn drop(&mut self) {
            self.drop_count.fetch_add(1, Ordering::SeqCst);
            if self.dropped_once.swap(true, Ordering::SeqCst) {
                return;
            }
            self.cache.assert_unlocked(self.target_stripe);

            // Re-enter the SAME stripe via get and remember (insert) during eviction drop.
            let _ = self.cache.get(&self.probe_key);
            self.reentered_get.store(true, Ordering::SeqCst);

            let cloned_handle = match &self.cache {
                CacheHandle::Weak(w) => CacheHandle::Weak(Weak::clone(w)),
                CacheHandle::Cloned(c) => CacheHandle::Cloned(c.clone()),
            };
            let inserted = self.cache.remember(
                self.insert_key.clone(),
                ReenteringDrop {
                    cache: cloned_handle,
                    target_stripe: self.target_stripe,
                    probe_key: self.probe_key.clone(),
                    insert_key: self.insert_key.clone(),
                    insert_charge: self.insert_charge,
                    dropped_once: Arc::new(AtomicBool::new(true)),
                    drop_count: Arc::clone(&self.drop_count),
                    reentered_get: Arc::clone(&self.reentered_get),
                    reentered_insert: Arc::clone(&self.reentered_insert),
                },
                self.insert_charge,
            );
            self.reentered_insert.store(true, Ordering::SeqCst);
            drop(inserted);
        }
    }

    let make_stripe_keys =
        |tenant: &str, index: &str, stripe: usize, count: usize| -> Vec<ScopedKey> {
            let id = IndexId {
                tenant: tenant.into(),
                index: index.into(),
            };
            (0u64..)
                .map(|seq| ScopedKey {
                    id: id.clone(),
                    seq,
                })
                .filter(|k| cache_stripe_index(k) == stripe)
                .take(count)
                .collect()
        };

    // 1. Insert-triggered eviction.
    {
        let keys = make_stripe_keys("tenant-a", "idx-a", 0, 4);
        let cache = Arc::new(ReadCache::<ScopedKey, ReenteringDrop>::with_capacity(
            100, 2,
        ));
        let drop_count = Arc::new(AtomicUsize::new(0));
        let reentered_get = Arc::new(AtomicBool::new(false));
        let reentered_insert = Arc::new(AtomicBool::new(false));

        let noop_val = |dropped_once: bool| ReenteringDrop {
            cache: CacheHandle::Weak(Arc::downgrade(&cache)),
            target_stripe: 0,
            probe_key: keys[1].clone(),
            insert_key: keys[3].clone(),
            insert_charge: 50,
            dropped_once: Arc::new(AtomicBool::new(dropped_once)),
            drop_count: Arc::clone(&drop_count),
            reentered_get: Arc::clone(&reentered_get),
            reentered_insert: Arc::clone(&reentered_insert),
        };

        cache.remember(keys[0].clone(), noop_val(false), 50);
        cache.remember(keys[1].clone(), noop_val(true), 50);
        // Inserting keys[2] in the same stripe evicts keys[0]; Drop re-enters stripe 0 via get + remember.
        cache.remember(keys[2].clone(), noop_val(true), 50);

        assert!(reentered_get.load(Ordering::SeqCst));
        assert!(reentered_insert.load(Ordering::SeqCst));
        assert!(cache.get(&keys[3]).is_some());
        assert!(cache.bytes() <= 100);
        assert!(cache.len() <= 2);
        drop(cache);
        assert_eq!(drop_count.load(Ordering::SeqCst), 4);
    }

    // 2. evict_tenant, evict_index, and set_per_tenant_budget off-lock drops re-entering same stripe.
    for mode in ["evict_tenant", "evict_index", "set_per_tenant_budget"] {
        let keys_a = make_stripe_keys("tenant-a", "idx-a", 3, 3);
        let keys_b = make_stripe_keys("tenant-b", "idx-b", 3, 2);
        let mut cache = ReadCache::<ScopedKey, ReenteringDrop>::with_capacity(500, 16);
        let drop_count = Arc::new(AtomicUsize::new(0));
        let reentered_get = Arc::new(AtomicBool::new(false));
        let reentered_insert = Arc::new(AtomicBool::new(false));

        let val_a = ReenteringDrop {
            cache: CacheHandle::Cloned(cache.clone()),
            target_stripe: 3,
            probe_key: keys_b[0].clone(),
            insert_key: keys_b[1].clone(),
            insert_charge: 50,
            dropped_once: Arc::new(AtomicBool::new(false)),
            drop_count: Arc::clone(&drop_count),
            reentered_get: Arc::clone(&reentered_get),
            reentered_insert: Arc::clone(&reentered_insert),
        };
        let val_b = ReenteringDrop {
            cache: CacheHandle::Cloned(cache.clone()),
            target_stripe: 3,
            probe_key: keys_b[0].clone(),
            insert_key: keys_b[1].clone(),
            insert_charge: 50,
            dropped_once: Arc::new(AtomicBool::new(true)),
            drop_count: Arc::clone(&drop_count),
            reentered_get: Arc::clone(&reentered_get),
            reentered_insert: Arc::clone(&reentered_insert),
        };

        cache.remember(keys_a[0].clone(), val_a, 100);
        cache.remember(keys_b[0].clone(), val_b, 100);

        match mode {
            "evict_tenant" => assert_eq!(cache.evict_tenant("tenant-a"), 1),
            "evict_index" => assert_eq!(cache.evict_index(&keys_a[0].id), 1),
            "set_per_tenant_budget" => cache.set_per_tenant_budget(Some(50)),
            _ => unreachable!(),
        }

        assert!(reentered_get.load(Ordering::SeqCst));
        assert!(reentered_insert.load(Ordering::SeqCst));
        assert!(cache.get(&keys_b[1]).is_some());
        cache.evict_tenant("tenant-a");
        cache.evict_tenant("tenant-b");
        assert_eq!(cache.len(), 0);
        assert_eq!(drop_count.load(Ordering::SeqCst), 3);
    }

    // 3. SharedSnapshotBytePool-backed eviction whose victim destructor re-enters remember()
    //    with insufficient headroom must not deadlock on the per-tier trim mutex.
    {
        use super::read_cache::{PoolEvictionTier, SharedSnapshotBytePool};
        use std::{sync::mpsc, thread, time::Duration};

        let keys = make_stripe_keys("tenant-pool", "idx-pool", 1, 4);
        let pool = SharedSnapshotBytePool::new(100);
        let mut cache_init = ReadCache::<ScopedKey, ReenteringDrop>::with_capacity(100, 16);
        cache_init.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);
        let cache = Arc::new(cache_init);

        let drop_count = Arc::new(AtomicUsize::new(0));
        let reentered_get = Arc::new(AtomicBool::new(false));
        let reentered_insert = Arc::new(AtomicBool::new(false));

        let make_val = |dropped_once: bool| ReenteringDrop {
            cache: CacheHandle::Weak(Arc::downgrade(&cache)),
            target_stripe: 1,
            probe_key: keys[1].clone(),
            insert_key: keys[3].clone(),
            insert_charge: 50,
            dropped_once: Arc::new(AtomicBool::new(dropped_once)),
            drop_count: Arc::clone(&drop_count),
            reentered_get: Arc::clone(&reentered_get),
            reentered_insert: Arc::clone(&reentered_insert),
        };

        cache.remember(keys[0].clone(), make_val(false), 20);
        cache.remember(keys[1].clone(), make_val(true), 80);
        assert_eq!(pool.used_bytes(), 100);

        let cache_bg = Arc::clone(&cache);
        let key2 = keys[2].clone();
        let val2 = make_val(true);
        let (done_tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            cache_bg.remember(key2, val2, 10);
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("pool-backed reentrant drop must not deadlock on per-tier trim_lock");
        handle.join().expect("worker thread completes");

        assert!(reentered_get.load(Ordering::SeqCst));
        assert!(reentered_insert.load(Ordering::SeqCst));
        assert!(cache.get(&keys[2]).is_some());
        assert!(cache.get(&keys[3]).is_some());
        assert_eq!(cache.bytes(), 60);
        assert_eq!(pool.used_bytes(), 60);
        drop(cache);
        assert_eq!(drop_count.load(Ordering::SeqCst), 4);
    }
}

#[test]
fn read_cache_strict_lru_read_lock_paths_do_not_take_write_lock_on_misses_or_current_head() {
    let cache = ReadCache::<usize, usize>::with_capacity(1_000, 8);
    let keys: Vec<usize> = (0usize..)
        .filter(|k| cache_stripe_index(k) == 0)
        .take(3)
        .collect();
    cache.remember(keys[0], 10, 100);
    // Advance access_seq of keys[0] to current access_clock via first get.
    assert_eq!(cache.get(&keys[0]).as_deref(), Some(&10));

    // Hold a read lock on stripe 0; misses and current-head hits/duplicate-remember must succeed
    // under read lock without attempting to acquire the stripe write lock.
    let _read_guard = cache.stripes[0].read();
    assert!(cache.get(&keys[1]).is_none());
    assert_eq!(cache.get(&keys[0]).as_deref(), Some(&10));
    assert_eq!(*cache.remember(keys[0], 999, 100), 10);
}

#[test]
fn stripe_slot_len_stays_exact_across_mutations_unwind_and_concurrency() {
    use super::read_cache::{CacheEntry, cache_key_hash};

    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let make_key = |tenant: &str, index: &str, seq: u64| ScopedKey {
        id: IndexId {
            tenant: tenant.into(),
            index: index.into(),
        },
        seq,
    };
    let assert_stripes_exact = |cache: &ReadCache<ScopedKey, usize>| {
        let mut total = 0usize;
        for slot in cache.stripes.iter() {
            let guard = slot.read();
            assert_eq!(slot.len_hint(), guard.entries.len());
            assert_eq!(slot.is_empty_hint(), guard.entries.is_empty());
            total += guard.entries.len();
        }
        assert_eq!(cache.len(), total);
    };

    let cache = ReadCache::<ScopedKey, usize>::with_capacity(600, 6);
    assert_stripes_exact(&cache);

    // 1. Inserts + duplicate remember + direct put_hashed overwrite on StripeWriteGuard.
    let s0_keys: Vec<ScopedKey> = (0u64..)
        .map(|seq| make_key("tenant-a", "idx-1", seq))
        .filter(|k| cache_stripe_index(k) == 0)
        .take(3)
        .collect();
    cache.remember(s0_keys[0].clone(), 1, 100);
    cache.remember(s0_keys[1].clone(), 2, 100);
    assert_eq!(cache.stripes[0].len_hint(), 2);
    assert_eq!(*cache.remember(s0_keys[0].clone(), 99, 100), 1);
    assert_eq!(cache.stripes[0].len_hint(), 2);
    {
        let hash = cache_key_hash(&s0_keys[0]);
        let mut guard = cache.stripes[0].write();
        let replaced = guard.entries.put_hashed(
            hash,
            CacheEntry::new(Arc::new(s0_keys[0].clone()), Arc::new(42), 100, 999),
        );
        assert!(replaced.is_some());
    }
    assert_eq!(cache.stripes[0].len_hint(), 2);
    assert_eq!(*cache.get(&s0_keys[0]).unwrap(), 42);
    assert_stripes_exact(&cache);

    // 2. Unwind safety: panicking while holding StripeWriteGuard still syncs len on Drop.
    let panic_key = s0_keys[2].clone();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let hash = cache_key_hash(&panic_key);
        let mut guard = cache.stripes[0].write();
        let _ = guard.entries.put_hashed(
            hash,
            CacheEntry::new(Arc::new(panic_key.clone()), Arc::new(77), 0, 1000),
        );
        panic!("simulated panic during stripe write");
    }));
    assert!(res.is_err());
    assert_eq!(cache.stripes[0].len_hint(), 3);
    {
        let hash = cache_key_hash(&s0_keys[2]);
        let mut guard = cache.stripes[0].write();
        assert!(guard.entries.pop_hashed(hash, &s0_keys[2]).is_some());
    }
    assert_stripes_exact(&cache);

    // 3. Evictions, evict_index, evict_tenant, and full trim_to_locked(0) clear.
    for seq in 0..10u64 {
        let tenant = if seq % 2 == 0 { "tenant-a" } else { "tenant-b" };
        let idx = if seq % 4 == 0 { "idx-drop" } else { "idx-keep" };
        cache.remember(make_key(tenant, idx, 1_000 + seq), seq as usize, 100);
        assert_stripes_exact(&cache);
    }
    assert!(
        cache.evict_index(&IndexId {
            tenant: "tenant-a".into(),
            index: "idx-drop".into(),
        }) <= 6
    );
    assert_stripes_exact(&cache);

    let _ = cache.evict_tenant("tenant-b");
    assert_stripes_exact(&cache);

    let _ = cache.trim_to_locked(0);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.bytes(), 0);
    assert_stripes_exact(&cache);

    // 4. Concurrent reads/writes/evictions leave every stripe's len_hint exact.
    let shared = Arc::new(ReadCache::<ScopedKey, usize>::with_capacity(2_000, 16));
    let threads = 6usize;
    let barrier = Arc::new(std::sync::Barrier::new(threads));
    std::thread::scope(|scope| {
        for tid in 0..threads {
            let c = Arc::clone(&shared);
            let b = Arc::clone(&barrier);
            let make_key = &make_key;
            scope.spawn(move || {
                b.wait();
                for step in 0..250u64 {
                    let tenant = if (step + tid as u64).is_multiple_of(2) {
                        "tenant-x"
                    } else {
                        "tenant-y"
                    };
                    let idx = if step.is_multiple_of(3) {
                        "idx-1"
                    } else {
                        "idx-2"
                    };
                    let key = make_key(tenant, idx, step % 24);
                    let _ = c.remember(key.clone(), step as usize, 100);
                    let _ = c.get(&key);
                    let _ = c.peek(&key);
                    if step % 25 == 0 {
                        let _ = c.tenant_bytes(tenant);
                        c.for_each_resident(|_, _| {});
                    }
                    if step % 50 == 10 && tid == 0 {
                        let _ = c.evict_tenant("tenant-x");
                    }
                    if step % 50 == 30 && tid == 1 {
                        let _ = c.evict_index(&IndexId {
                            tenant: "tenant-y".into(),
                            index: "idx-1".into(),
                        });
                    }
                }
            });
        }
    });
    assert_stripes_exact(&shared);
}

#[test]
fn lock_free_empty_stripe_skip_avoids_locking_empty_stripes() {
    #[derive(Clone, Eq, Hash, PartialEq)]
    struct ScopedKey {
        id: IndexId,
        seq: u64,
    }
    impl CacheScope for ScopedKey {
        fn tenant(&self) -> &str {
            &self.id.tenant
        }
        fn index_id(&self) -> &IndexId {
            &self.id
        }
    }
    impl super::read_cache::CacheKeyCharge for ScopedKey {
        fn heap_bytes(&self) -> usize {
            self.id.tenant.capacity() + self.id.index.capacity()
        }
    }

    let keys_in_stripe =
        |tenant: &str, index: &str, stripe: usize, count: usize| -> Vec<ScopedKey> {
            let id = IndexId {
                tenant: tenant.into(),
                index: index.into(),
            };
            (0u64..)
                .map(|seq| ScopedKey {
                    id: id.clone(),
                    seq,
                })
                .filter(|k| cache_stripe_index(k) == stripe)
                .take(count)
                .collect()
        };

    let cache = ReadCache::<ScopedKey, usize>::with_capacity(2_000, 32);
    let s0 = keys_in_stripe("tenant-a", "idx-a", 0, 2);
    let s1_miss = keys_in_stripe("tenant-a", "idx-a", 1, 1);
    let s2 = keys_in_stripe("tenant-b", "idx-b", 2, 2);

    cache.remember(s0[0].clone(), 10, 100);
    cache.remember(s0[1].clone(), 20, 100);
    cache.remember(s2[0].clone(), 30, 150);
    cache.remember(s2[1].clone(), 40, 150);

    // Hold an exclusive write lock on empty stripe 1; every read/scan/evict path must skip
    // stripe 1 via is_empty_hint() without attempting to acquire its RwLock.
    assert!(cache.stripes[1].is_empty_hint());
    let _empty_stripe_write_guard = cache.stripes[1].write();

    assert_eq!(cache.tenant_bytes("tenant-a"), 200);
    assert_eq!(cache.tenant_bytes("tenant-b"), 300);
    assert!(!cache.peek(&s1_miss[0]));
    assert!(cache.get(&s1_miss[0]).is_none());

    let mut seen_resident = 0usize;
    cache.for_each_resident(|_, _| seen_resident += 1);
    assert_eq!(seen_resident, 4);

    let mut seen_entries = 0usize;
    cache.for_each_resident_entry(|_, _, _| seen_entries += 1);
    assert_eq!(seen_entries, 4);

    let expected_max_val = s0
        .iter()
        .zip([10usize, 20])
        .chain(s2.iter().zip([30usize, 40]))
        .max_by_key(|(k, _)| k.seq)
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(
        cache.find_max_by(|_, _| true, |k| k.seq, |_, v| **v),
        Some(expected_max_val)
    );

    let mut evicted = Vec::new();
    let freed = {
        let _evict = cache.evict_lock.acquire();
        cache.evict_across_stripes_for_test(100, None, usize::MAX, &mut evicted)
    };
    assert_eq!(freed, 100);
    assert_eq!(evicted.len(), 1);
    drop(evicted);

    assert_eq!(cache.evict_index(&s2[0].id), 2);
    assert_eq!(cache.evict_tenant("tenant-a"), 1);
    assert_eq!(cache.len(), 0);
}

#[test]
fn batched_eviction_pops_multi_victim_under_single_lock_and_respects_priority_and_caps() {
    use super::read_cache::{PoolEvictionTier, SharedSnapshotBytePool};

    let keys_in_stripe = |stripe: usize, count: usize| -> Vec<usize> {
        (0usize..)
            .filter(|k| cache_stripe_index(k) == stripe)
            .take(count)
            .collect()
    };

    // 1. Single-stripe pressure > MAX_VICTIMS_PER_LOCK_PASS (8): pops all 10 across 2 passes cleanly.
    {
        let cache = ReadCache::<usize, usize>::with_capacity(5_000, 32);
        let keys = keys_in_stripe(0, 12);
        for &k in &keys {
            cache.remember(k, k, 100);
        }
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(1_000, None, usize::MAX, &mut evicted)
        };
        assert_eq!(freed, 1_000);
        assert_eq!(evicted.len(), 10);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes(), 200);
        assert_eq!(cache.stripes[0].len_hint(), 2);
    }

    // 2. Two-stripe batching proof: pass 1 has per_stripe_target = 600.div_ceil(2) = 300 on
    // stripe 0 (pops s0[0..3] under one write lock), then per_stripe_target = 300.div_ceil(2) = 150
    // on stripe 1 (pops s1[0..2] under one write lock), then pass 2 pops s0[3] to reach 600.
    {
        let cache = ReadCache::<usize, usize>::with_capacity(5_000, 32);
        let s0 = keys_in_stripe(0, 4);
        let s1 = keys_in_stripe(1, 4);
        for &k in &s0 {
            cache.remember(k, k, 100);
        }
        for &k in &s1 {
            cache.remember(k, k, 100);
        }
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(600, None, usize::MAX, &mut evicted)
        };
        assert_eq!(freed, 600);
        let evicted_keys: Vec<usize> = evicted.iter().map(|e| *e.key()).collect();
        assert_eq!(
            evicted_keys,
            vec![s0[0], s0[1], s0[2], s1[0], s1[1], s0[3]],
            "expected multi-victim batching within each stripe's single write-lock pass"
        );
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes(), 200);
    }

    // 3. Cold-before-warm priority across stripes with mixed cold and warm entries.
    {
        let cache = ReadCache::<usize, usize>::with_capacity(5_000, 32);
        let s0 = keys_in_stripe(0, 5); // 3 cold, 2 warm
        let s1 = keys_in_stripe(1, 4); // 2 cold, 2 warm
        let s2 = keys_in_stripe(2, 3); // 3 warm
        for &k in &s0 {
            cache.remember(k, k, 100);
        }
        for &k in &s1 {
            cache.remember(k, k, 100);
        }
        for &k in &s2 {
            cache.remember(k, k, 100);
        }
        for &k in &s0[3..] {
            assert!(cache.get(&k).is_some());
        }
        for &k in &s1[2..] {
            assert!(cache.get(&k).is_some());
        }
        for &k in &s2 {
            assert!(cache.get(&k).is_some());
        }

        // Evict 500 bytes: with 5 cold / 12 live, cold excess is drained first down to the
        // 1/8 cold probation reserve (4 cold victims -> 1 cold left out of 8 live), then
        // 1 warm tail victim is taken before breaching the probation floor.
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(500, None, usize::MAX, &mut evicted)
        };
        assert_eq!(freed, 500);
        let first_evicted: BTreeSet<usize> = evicted.iter().map(|e| *e.key()).collect();
        let all_cold: BTreeSet<usize> = s0[..3].iter().chain(&s1[..2]).copied().collect();
        let all_warm: BTreeSet<usize> =
            s0[3..].iter().chain(&s1[2..]).chain(&s2).copied().collect();
        assert_eq!(first_evicted.intersection(&all_cold).count(), 4);
        assert_eq!(first_evicted.intersection(&all_warm).count(), 1);

        // Next 200 bytes sees 1 cold / 7 live (> 1/8), draining the protected cold entry plus
        // 1 more warm entry.
        let mut evicted_warm = Vec::new();
        let freed_warm = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(200, None, usize::MAX, &mut evicted_warm)
        };
        assert_eq!(freed_warm, 200);
        assert_eq!(evicted_warm.len(), 2);
        let second_evicted: BTreeSet<usize> = evicted_warm.iter().map(|e| *e.key()).collect();
        assert_eq!(
            first_evicted
                .union(&second_evicted)
                .filter(|k| all_cold.contains(k))
                .count(),
            all_cold.len()
        );
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.bytes(), 500);
    }

    // 4. hard_cap enforcement with partial batch & byte_pool accounting.
    {
        let pool = SharedSnapshotBytePool::new(1_000);
        let mut cache = ReadCache::<usize, usize>::with_capacity(1_000, 32);
        cache.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);
        let s0 = keys_in_stripe(0, 3);
        let s1 = keys_in_stripe(1, 2);
        cache.remember(s0[0], 0, 40);
        cache.remember(s0[1], 1, 40);
        cache.remember(s0[2], 2, 60);
        cache.remember(s1[0], 3, 30);
        cache.remember(s1[1], 4, 50);

        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(200, Some(100), usize::MAX, &mut evicted)
        };
        assert_eq!(freed, 80);
        assert_eq!(evicted.len(), 2);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.bytes(), 140);
        assert_eq!(pool.used_bytes(), 140);
        assert_eq!(cache.stripes[0].len_hint(), 1);
        assert_eq!(cache.stripes[1].len_hint(), 2);
    }

    // 5. max_victims enforcement across stripes.
    {
        let cache = ReadCache::<usize, usize>::with_capacity(5_000, 32);
        let s0 = keys_in_stripe(0, 5);
        let s1 = keys_in_stripe(1, 5);
        for &k in s0.iter().chain(&s1) {
            cache.remember(k, k, 100);
        }
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_for_test(1_000, None, 3, &mut evicted)
        };
        assert_eq!(freed, 300);
        assert_eq!(evicted.len(), 3);
        assert_eq!(cache.len(), 7);
        assert_eq!(cache.bytes(), 700);
        assert_eq!(cache.stripes[0].len_hint() + cache.stripes[1].len_hint(), 7);
    }
}

#[test]
fn cached_rerank_page_key_index_handles_threshold_hits_misses_and_collisions() {
    use super::read_cache::cache_key_hash;

    let make_doc = |key: String, vec: Vec<f32>, seq: u64| VersionedDocument {
        sequence: seq,
        document: Document {
            key,
            vector: vec,
            metadata: BTreeMap::new(),
            text: None,
        },
    };

    // Below threshold (< 16): binary-search fallback, no key_index allocated, meta_bytes == inv_norms_bytes.
    for count in [0usize, 1, 15] {
        let docs: Vec<VersionedDocument> = (0..count)
            .map(|i| make_doc(format!("small-{i:02}"), vec![3.0, 4.0], i as u64 + 1))
            .collect();
        let cosine_page = CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Cosine);
        assert!(cosine_page.key_index.is_none());
        assert_eq!(
            cosine_page.inv_norms_bytes(),
            count * std::mem::size_of::<f64>()
        );
        assert_eq!(cosine_page.meta_bytes(), cosine_page.inv_norms_bytes());

        let euclid_page =
            CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Euclidean);
        assert!(euclid_page.key_index.is_none());
        assert_eq!(euclid_page.inv_norms_bytes(), 0);
        assert_eq!(euclid_page.meta_bytes(), 0);

        let unval_page = CachedRerankPage::from_sorted_vec(docs);
        assert!(unval_page.key_index.is_none());
        assert_eq!(unval_page.meta_bytes(), 0);

        for i in 0..count {
            let key = format!("small-{i:02}");
            let row = cosine_page.lookup_row_by_key(&key).unwrap();
            assert_eq!(cosine_page.key_at(row), key);
            assert_eq!(cosine_page.sequence_at(row), i as u64 + 1);
            assert!((cosine_page.inv_norm_at(row).unwrap() - 0.2).abs() < 1e-12);
            assert!(cosine_page.prevalidated());

            let erow = euclid_page.lookup_row_by_key(&key).unwrap();
            assert_eq!(euclid_page.key_at(erow), key);
            assert!(euclid_page.inv_norm_at(erow).is_none());
            assert!(euclid_page.prevalidated());

            let urow = unval_page.lookup_row_by_key(&key).unwrap();
            assert_eq!(unval_page.key_at(urow), key);
            assert!(unval_page.inv_norm_at(urow).is_none());
            assert!(!unval_page.prevalidated());
        }
        assert!(cosine_page.lookup_row_by_key("small-missing").is_none());
        assert!(euclid_page.lookup_row_by_key("small-missing").is_none());
    }

    // At and above threshold (>= 16): u32 hash index enabled, power-of-two <= 50% load,
    // inv_norms_bytes unchanged and meta_bytes > inv_norms_bytes.
    for count in [16usize, 17, 33] {
        let expected_cap = (count * 2).next_power_of_two();
        let expected_index_bytes = expected_cap * std::mem::size_of::<u32>();
        let docs: Vec<VersionedDocument> = (0..count)
            .map(|i| make_doc(format!("doc-{i:04}"), vec![0.0, 5.0, 12.0], i as u64 + 10))
            .collect();
        let records: Records = docs
            .iter()
            .cloned()
            .map(|d| (d.document.key.clone(), d))
            .collect();

        let cos_vec = CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Cosine);
        assert!(cos_vec.key_index.is_some());
        assert_eq!(
            cos_vec.inv_norms_bytes(),
            count * std::mem::size_of::<f64>()
        );
        assert_eq!(
            cos_vec.meta_bytes(),
            cos_vec.inv_norms_bytes() + expected_index_bytes
        );
        assert!(cos_vec.meta_bytes() > cos_vec.inv_norms_bytes());

        let euc_vec = CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Euclidean);
        assert_eq!(euc_vec.inv_norms_bytes(), 0);
        assert_eq!(euc_vec.meta_bytes(), expected_index_bytes);

        let cos_rec = CachedRerankPage::from_validated_records(records.clone(), Metric::Cosine);
        assert_eq!(
            cos_rec.meta_bytes(),
            cos_rec.inv_norms_bytes() + expected_index_bytes
        );

        let unval_rec = CachedRerankPage::from_records(records);
        assert_eq!(unval_rec.inv_norms_bytes(), 0);
        assert_eq!(unval_rec.meta_bytes(), expected_index_bytes);

        for i in 0..count {
            let key = format!("doc-{i:04}");
            let row = cos_vec.lookup_row_by_key(&key).unwrap();
            assert_eq!(cos_vec.key_at(row), key);
            assert_eq!(cos_vec.sequence_at(row), i as u64 + 10);
            assert!((cos_vec.inv_norm_at(row).unwrap() - (1.0 / 13.0)).abs() < 1e-12);
            assert!(cos_vec.prevalidated());

            let rrow = cos_rec.lookup_row_by_key(&key).unwrap();
            assert_eq!(cos_rec.key_at(rrow), key);
            assert!((cos_rec.inv_norm_at(rrow).unwrap() - (1.0 / 13.0)).abs() < 1e-12);
            assert!(cos_rec.prevalidated());

            let urow = unval_rec.lookup_row_by_key(&key).unwrap();
            assert_eq!(unval_rec.key_at(urow), key);
            assert!(unval_rec.inv_norm_at(urow).is_none());
            assert!(!unval_rec.prevalidated());
        }
        assert!(cos_vec.lookup_row_by_key("doc-missing").is_none());
        assert!(euc_vec.lookup_row_by_key("").is_none());
    }

    // Explicit bucket collisions: find 4 keys that all map to bucket 0 in a 32-slot index,
    // insert 3 of them into a 16-doc page, and verify all 3 hit while the 4th misses cleanly.
    let mask = 32usize - 1;
    let colliding: Vec<String> = (0usize..)
        .map(|i| format!("collide-{i:04}"))
        .filter(|k| (cache_key_hash(k.as_str()) as usize) & mask == 0)
        .take(4)
        .collect();
    let mut records = Records::new();
    for (seq, key) in colliding[..3].iter().enumerate() {
        records.insert(
            key.clone(),
            make_doc(key.clone(), vec![3.0, 4.0], seq as u64 + 1),
        );
    }
    for i in 0..13usize {
        let key = format!("filler-{i:02}");
        records.insert(key.clone(), make_doc(key, vec![3.0, 4.0], 100 + i as u64));
    }
    let page = CachedRerankPage::from_validated_records(records, Metric::Cosine);
    assert_eq!(page.len(), 16);
    assert!(page.key_index.is_some());
    assert_eq!(
        page.meta_bytes(),
        page.inv_norms_bytes() + 32 * std::mem::size_of::<u32>()
    );
    for (seq, key) in colliding[..3].iter().enumerate() {
        let row = page.lookup_row_by_key(key).unwrap();
        assert_eq!(page.key_at(row), *key);
        assert_eq!(page.sequence_at(row), seq as u64 + 1);
        assert!((page.inv_norm_at(row).unwrap() - 0.2).abs() < 1e-12);
        assert!(page.prevalidated());
    }
    assert!(page.lookup_row_by_key(&colliding[3]).is_none());
}

#[test]
fn object_ref_fast_hash_preserves_owned_and_borrowed_key_contracts() {
    use super::read_cache::{KeyEquivalent, cache_key_hash, hash_object_ref_fast};

    let hash_obj = |obj: &ObjectRef| -> u64 {
        let mut h = super::read_cache::FastHasher::default();
        hash_object_ref_fast(obj, &mut h);
        std::hash::Hasher::finish(&h)
    };

    let schema = IndexSchema {
        version: 1,
        dimension: 32,
        metric: Metric::Cosine,
    };
    let manifest_obj = ObjectRef {
        key: "v1/tenants/t/indexes/i/checkpoints/1/manifest".into(),
        sha256: "0123456789abcdef".repeat(4),
        bytes: 4096,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t".into(),
            index: "i".into(),
        },
        schema.clone(),
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: manifest_obj,
        },
    );

    let obj_base = ObjectRef {
        key: "v1/tenants/t/indexes/i/checkpoints/1/page-0001".into(),
        sha256: "fedcba9876543210".repeat(4),
        bytes: 8192,
    };
    let obj_same_prefix_diff_tail = ObjectRef {
        key: obj_base.key.clone(),
        sha256: format!("{}{}", &obj_base.sha256[..16], "0".repeat(48)),
        bytes: obj_base.bytes,
    };
    let obj_diff_key_same_len = ObjectRef {
        key: "v1/tenants/t/indexes/i/checkpoints/1/page-0002".into(),
        sha256: obj_base.sha256.clone(),
        bytes: obj_base.bytes,
    };
    let obj_diff_sha_prefix = ObjectRef {
        key: obj_base.key.clone(),
        sha256: format!("aa{}", &obj_base.sha256[2..]),
        bytes: obj_base.bytes,
    };
    let obj_diff_bytes = ObjectRef {
        key: obj_base.key.clone(),
        sha256: obj_base.sha256.clone(),
        bytes: obj_base.bytes + 1,
    };
    let obj_diff_key_len = ObjectRef {
        key: format!("{}-extra", obj_base.key),
        sha256: obj_base.sha256.clone(),
        bytes: obj_base.bytes,
    };

    assert_ne!(hash_obj(&obj_base), hash_obj(&obj_diff_sha_prefix));
    assert_ne!(hash_obj(&obj_base), hash_obj(&obj_diff_bytes));
    assert_ne!(hash_obj(&obj_base), hash_obj(&obj_diff_key_len));
    // Intentional fast-hash invariant: hashes agree when only key bytes or sha256 tail differ,
    // while Eq/KeyEquivalent distinguishes every distinct ObjectRef.
    assert_eq!(hash_obj(&obj_base), hash_obj(&obj_same_prefix_diff_tail));
    assert_eq!(hash_obj(&obj_base), hash_obj(&obj_diff_key_same_len));

    // Owned vs borrowed hash parity for CheckpointPageKey / CheckpointPageKeyRef and
    // CheckpointPointKey / CheckpointPointKeyRef, even under colliding fast hashes.
    let page_cache = ReadCache::<CheckpointPageKey, String>::with_capacity(64 * 1024, 32);
    let owned_page = CheckpointPageKey {
        checkpoint: Arc::new(ckpt.clone()),
        object: obj_base.clone(),
    };
    let borrowed_page = CheckpointPageKeyRef {
        checkpoint: &ckpt,
        object: &obj_base,
    };
    assert_eq!(cache_key_hash(&owned_page), cache_key_hash(&borrowed_page));
    assert!(borrowed_page.equivalent(&owned_page));
    page_cache.remember(owned_page.clone(), "base-page".into(), 64);

    assert_eq!(
        page_cache.get_ref(&borrowed_page).as_deref(),
        Some(&"base-page".to_owned())
    );
    for distinct_obj in [
        &obj_same_prefix_diff_tail,
        &obj_diff_key_same_len,
        &obj_diff_sha_prefix,
        &obj_diff_bytes,
        &obj_diff_key_len,
    ] {
        let distinct_ref = CheckpointPageKeyRef {
            checkpoint: &ckpt,
            object: distinct_obj,
        };
        assert!(!distinct_ref.equivalent(&owned_page));
        assert!(page_cache.get_ref(&distinct_ref).is_none());
    }

    let point_cache = ReadCache::<CheckpointPointKey, String>::with_capacity(64 * 1024, 32);
    let owned_point = CheckpointPointKey {
        checkpoint: ckpt.clone(),
        object: obj_base.clone(),
        key: Arc::from("doc-42"),
    };
    let borrowed_point = CheckpointPointKeyRef {
        checkpoint: &ckpt,
        object: &obj_base,
        key: "doc-42",
    };
    assert_eq!(
        cache_key_hash(&owned_point),
        cache_key_hash(&borrowed_point)
    );
    assert!(borrowed_point.equivalent(&owned_point));
    point_cache.remember(owned_point.clone(), "point-val".into(), 64);
    assert_eq!(
        point_cache.get_ref(&borrowed_point).as_deref(),
        Some(&"point-val".to_owned())
    );
    assert!(
        point_cache
            .get_ref(&CheckpointPointKeyRef {
                checkpoint: &ckpt,
                object: &obj_same_prefix_diff_tail,
                key: "doc-42",
            })
            .is_none()
    );
    assert!(
        point_cache
            .get_ref(&CheckpointPointKeyRef {
                checkpoint: &ckpt,
                object: &obj_base,
                key: "doc-99",
            })
            .is_none()
    );

    // Owned vs borrowed parity for HierarchicalPartitionKey / HierarchicalPartitionKeyRef.
    let owned_part = HierarchicalPartitionKey {
        checkpoint: Arc::new(ckpt.clone()),
        l0: 7,
    };
    let borrowed_part = HierarchicalPartitionKeyRef {
        checkpoint: &ckpt,
        l0: 7,
    };
    assert_eq!(cache_key_hash(&owned_part), cache_key_hash(&borrowed_part));
    assert!(borrowed_part.equivalent(&owned_part));

    // WalKey and FilteredPageKey exercise hash_object_ref_fast without panics and preserve Eq.
    let wal_key = WalKey {
        index: ckpt.index.clone(),
        schema: schema.clone(),
        reference: WalRef {
            object: obj_base.clone(),
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 2,
            },
            request_id: "req-1".into(),
            digest: "d".repeat(64),
            slot: Some(1),
        },
    };
    let mut wal_key_diff_tail = wal_key.clone();
    wal_key_diff_tail.reference.object = obj_same_prefix_diff_tail.clone();
    assert_eq!(cache_key_hash(&wal_key), cache_key_hash(&wal_key_diff_tail));
    assert!(wal_key != wal_key_diff_tail);

    let filtered_key = FilteredPageKey {
        index: ckpt.index.clone(),
        object: obj_base,
        schema,
        watermark: 5,
        first: "a".into(),
        last: "z".into(),
        bytes: 128,
        summary: Some([1, 2, 3, 4]),
        filter: Arc::from("true"),
    };
    let mut filtered_key_diff_tail = filtered_key.clone();
    filtered_key_diff_tail.object = obj_same_prefix_diff_tail;
    assert_eq!(
        cache_key_hash(&filtered_key),
        cache_key_hash(&filtered_key_diff_tail)
    );
    assert!(filtered_key != filtered_key_diff_tail);
}

#[test]
fn compact_scratch_pool_reuses_f32_buf_and_targets_capacity_and_drops_refs() {
    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));

    let mut first = cache.checkout_compact_wave_scratch(s3v_index::Encoding::Int8, false, 64);
    assert!(!first.has_tables());
    assert_eq!(first.f32_buf_capacity(), 0);
    first.reserve_targets_for_test(128);
    let targets_cap = first.targets_capacity();
    assert!(targets_cap >= 128);

    let center: Arc<[f64]> = Arc::from(vec![0.5_f64; 64]);
    let c_rot: Arc<[f32]> = Arc::from(vec![0.25_f32; 64]);
    first.push_dummy_target_for_test(Arc::clone(&center), Some(Arc::clone(&c_rot)));
    assert_eq!(Arc::strong_count(&center), 2);
    assert_eq!(Arc::strong_count(&c_rot), 2);

    cache.checkin_compact_wave_scratch(first);
    assert_eq!(Arc::strong_count(&center), 1);
    assert_eq!(Arc::strong_count(&c_rot), 1);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 1);

    let reused = cache.checkout_compact_wave_scratch(s3v_index::Encoding::RaBitQ, true, 256);
    assert!(reused.has_tables());
    assert!(reused.f32_buf_capacity() >= 256);
    assert_eq!(reused.targets_capacity(), targets_cap);
    let f32_cap = reused.f32_buf_capacity();
    cache.checkin_compact_wave_scratch(reused);

    let reused_smaller = cache.checkout_compact_wave_scratch(s3v_index::Encoding::Int8, false, 128);
    assert!(reused_smaller.has_tables());
    assert_eq!(reused_smaller.f32_buf_capacity(), f32_cap);
    assert_eq!(reused_smaller.targets_capacity(), targets_cap);
}

#[test]
fn compact_scratch_pool_bounds_size_to_64() {
    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));

    for _ in 0..80 {
        let scratch = compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
        cache.checkin_compact_wave_scratch(scratch);
    }

    assert_eq!(cache.compact_wave_scratch.lock().len(), 64);
}

#[test]
fn compact_scratch_pool_drops_oversized_buffers_instead_of_pinning() {
    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));

    let mut oversized_f32 =
        compact_search::CompactWaveScratch::new(s3v_index::Encoding::RaBitQ, true, 256);
    oversized_f32.reserve_f32_buf_for_test(9000);
    assert!(oversized_f32.f32_buf_capacity() > 8192);
    cache.checkin_compact_wave_scratch(oversized_f32);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 0);

    let mut oversized_targets =
        compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
    oversized_targets.reserve_targets_for_test(1025);
    assert!(oversized_targets.targets_capacity() > 1024);
    cache.checkin_compact_wave_scratch(oversized_targets);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 0);

    let mut oversized_batches =
        compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
    oversized_batches.reserve_scored_batches_for_test(1025);
    assert!(oversized_batches.scored_batches_capacity() > 1024);
    cache.checkin_compact_wave_scratch(oversized_batches);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 0);

    let mut oversized_nonempty =
        compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
    oversized_nonempty.reserve_wave_nonempty_for_test(1025);
    assert!(oversized_nonempty.wave_nonempty_capacity() > 1024);
    cache.checkin_compact_wave_scratch(oversized_nonempty);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 0);

    let mut fit = compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
    fit.reserve_targets_for_test(64);
    assert!(fit.targets_capacity() <= 1024);
    cache.checkin_compact_wave_scratch(fit);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 1);
}

#[test]
fn compact_scratch_pool_encoding_transitions_leave_no_stale_state() {
    use s3v_index::Encoding;
    use s3v_index::compact_candidates::{decode_owned, encode_with_metric};

    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));

    let cases = [
        (Encoding::Int8, false, 128usize),
        (Encoding::RaBitQ, true, 256usize),
        (Encoding::ExRaBitQ4, true, 256usize),
        (Encoding::Int8, false, 128usize),
    ];

    for (step, (encoding, use_tables, dim)) in cases.into_iter().enumerate() {
        let center: Vec<f64> = (0..dim)
            .map(|i| ((i + step * 3) % 13) as f64 * 0.05 - 0.3)
            .collect();
        let docs: Vec<VersionedDocument> = (0..8usize)
            .map(|r| VersionedDocument {
                sequence: (r + 1) as u64,
                document: Document {
                    key: format!("doc-{step}-{r:02}"),
                    vector: (0..dim)
                        .map(|i| {
                            center[i] as f32 + (((r * 11 + i * 5 + step) % 17) as f32 - 8.0) * 0.02
                        })
                        .collect(),
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let payload = encode_with_metric(
            encoding,
            Metric::Euclidean,
            &center,
            dim,
            docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
        )
        .unwrap();
        let page = decode_owned(&payload, encoding, dim).unwrap();

        let query: Vec<f32> = (0..dim)
            .map(|i| center[i] as f32 + (((i * 7 + step) % 19) as f32 - 9.0) * 0.03)
            .collect();
        let coords = s3v_index::coordinates(Metric::Euclidean, &query);
        let q_rot = use_tables.then(|| s3v_index::rabitq::rotate(dim, &coords).unwrap());
        let q_rot_f32: Option<Vec<f32>> = q_rot
            .as_deref()
            .map(|vals| vals.iter().map(|&v| v as f32).collect());
        let c_rot: Option<Vec<f32>> = use_tables.then(|| {
            s3v_index::rabitq::rotate(dim, &center)
                .unwrap()
                .into_iter()
                .map(|v| v as f32)
                .collect()
        });

        let mut fresh = compact_search::CompactWaveScratch::new(encoding, use_tables, dim);
        let expected = fresh
            .score_owned_page_for_test(
                encoding,
                dim,
                Some(&center),
                Metric::Euclidean,
                &query,
                q_rot.as_deref(),
                q_rot_f32.as_deref(),
                c_rot.as_deref(),
                &page,
            )
            .unwrap();

        let mut scratch = cache.checkout_compact_wave_scratch(encoding, use_tables, dim);
        let got = scratch
            .score_owned_page_for_test(
                encoding,
                dim,
                Some(&center),
                Metric::Euclidean,
                &query,
                q_rot.as_deref(),
                q_rot_f32.as_deref(),
                c_rot.as_deref(),
                &page,
            )
            .unwrap();
        assert_eq!(got, expected, "step {step} ({encoding:?}, dim={dim})");
        cache.checkin_compact_wave_scratch(scratch);
        assert_eq!(cache.compact_wave_scratch.lock().len(), 1);
    }

    // Also verify starting from a table-enabled RaBitQ scratch and transitioning to Int8
    // initializes cluster_scratch cleanly without stale state.
    let cache2 = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let rabitq_scratch = cache2.checkout_compact_wave_scratch(Encoding::RaBitQ, true, 256);
    cache2.checkin_compact_wave_scratch(rabitq_scratch);

    let dim = 128usize;
    let center: Vec<f64> = (0..dim).map(|i| (i % 9) as f64 * 0.05).collect();
    let docs: Vec<VersionedDocument> = (0..4usize)
        .map(|r| VersionedDocument {
            sequence: (r + 1) as u64,
            document: Document {
                key: format!("int8-{r:02}"),
                vector: (0..dim)
                    .map(|i| center[i] as f32 + ((r + i) % 7) as f32 * 0.02)
                    .collect(),
                metadata: BTreeMap::new(),
                text: None,
            },
        })
        .collect();
    let payload = encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &center,
        dim,
        docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
    )
    .unwrap();
    let page = decode_owned(&payload, Encoding::Int8, dim).unwrap();
    let query: Vec<f32> = (0..dim).map(|i| center[i] as f32 + 0.01).collect();
    let mut expected = Vec::new();
    page.score_with_metric(&center, Metric::Euclidean, &query, |p, s, k, d| {
        expected.push((p, s, k.to_string(), d));
    })
    .unwrap();

    let mut int8_scratch = cache2.checkout_compact_wave_scratch(Encoding::Int8, false, dim);
    let got = int8_scratch
        .score_owned_page_for_test(
            Encoding::Int8,
            dim,
            Some(&center),
            Metric::Euclidean,
            &query,
            None,
            None,
            None,
            &page,
        )
        .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn compact_scratch_pool_reuses_shard_buffers_drops_batch_arcs_and_caps_oversized() {
    struct DummyBatch(#[allow(dead_code)] Arc<()>);

    impl ProtectedCandidateBatch for DummyBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(Vec::new())
        }
    }

    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));

    let mut first = cache.checkout_compact_wave_scratch(s3v_index::Encoding::Int8, false, 64);
    first.reserve_ranked_for_test(128);
    first.reserve_cluster_batch_pairs_for_test(64);
    first.reserve_batch_ranges_for_test(32);
    first.reserve_batch_items_for_test(32);
    first.reserve_misses_for_test(16);
    first.reserve_nonempty_for_test(128);

    let ranked_cap = first.ranked_capacity();
    let pairs_cap = first.cluster_batch_pairs_capacity();
    let ranges_cap = first.batch_ranges_capacity();
    let items_cap = first.batch_items_capacity();
    let misses_cap = first.misses_capacity();
    let nonempty_cap = first.nonempty_capacity();

    let batch_token = Arc::new(());
    let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(DummyBatch(Arc::clone(&batch_token)));
    first.push_dummy_batch_item_for_test(Arc::clone(&batch));
    assert_eq!(Arc::strong_count(&batch_token), 2);
    drop(batch);
    assert_eq!(Arc::strong_count(&batch_token), 2);

    cache.checkin_compact_wave_scratch(first);
    assert_eq!(Arc::strong_count(&batch_token), 1);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 1);

    let reused = cache.checkout_compact_wave_scratch(s3v_index::Encoding::Int8, false, 64);
    assert_eq!(reused.ranked_capacity(), ranked_cap);
    assert_eq!(reused.cluster_batch_pairs_capacity(), pairs_cap);
    assert_eq!(reused.batch_ranges_capacity(), ranges_cap);
    assert_eq!(reused.batch_items_capacity(), items_cap);
    assert_eq!(reused.misses_capacity(), misses_cap);
    assert_eq!(reused.nonempty_capacity(), nonempty_cap);
    cache.checkin_compact_wave_scratch(reused);
    assert_eq!(cache.compact_wave_scratch.lock().len(), 1);

    // Oversized new shard buffers must be dropped (not pooled) and still release Arcs.
    let cache_caps = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    type GrowScratchFn = fn(&mut compact_search::CompactWaveScratch);
    let cases: &[(&str, GrowScratchFn)] = &[
        ("ranked", |s| s.reserve_ranked_for_test(16_385)),
        ("nonempty", |s| s.reserve_nonempty_for_test(16_385)),
        ("cluster_batch_pairs", |s| {
            s.reserve_cluster_batch_pairs_for_test(1025)
        }),
        ("batch_ranges", |s| s.reserve_batch_ranges_for_test(1025)),
        ("batch_items", |s| s.reserve_batch_items_for_test(1025)),
        ("misses", |s| s.reserve_misses_for_test(1025)),
    ];
    for &(name, grow) in cases {
        let mut scratch =
            compact_search::CompactWaveScratch::new(s3v_index::Encoding::Int8, false, 64);
        let token = Arc::new(());
        scratch.push_dummy_batch_item_for_test(Arc::new(DummyBatch(Arc::clone(&token))));
        grow(&mut scratch);
        cache_caps.checkin_compact_wave_scratch(scratch);
        assert_eq!(
            Arc::strong_count(&token),
            1,
            "{name}: batch_items Arc leaked on oversized reject"
        );
        assert_eq!(
            cache_caps.compact_wave_scratch.lock().len(),
            0,
            "{name}: oversized scratch must not be pooled"
        );
    }
}

#[test]
fn cached_rerank_page_get_with_inv_norm_hinted_handles_hits_fallbacks_and_mismatches() {
    let make_doc = |key: String, vector: Vec<f32>, sequence: u64| VersionedDocument {
        sequence,
        document: Document {
            key,
            vector,
            metadata: BTreeMap::new(),
            text: None,
        },
    };

    for (page_label, count, metric, expected_inv) in [
        ("small_cosine", 4usize, Metric::Cosine, Some(1.0 / 5.0)),
        ("small_euclidean", 4usize, Metric::Euclidean, None),
        ("indexed_cosine", 20usize, Metric::Cosine, Some(1.0 / 5.0)),
        ("indexed_euclidean", 20usize, Metric::Euclidean, None),
    ] {
        let docs: Vec<VersionedDocument> = (0..count)
            .map(|i| make_doc(format!("doc-{i:03}"), vec![3.0, 4.0], (i as u64 + 1) * 10))
            .collect();
        let page = CachedRerankPage::from_validated_sorted_vec(docs, metric);

        let cases: &[(&str, &str, u64, Option<u32>, bool)] = &[
            ("valid_hint_first", "doc-000", 10, Some(0), true),
            (
                "valid_hint_last",
                if count == 4 { "doc-003" } else { "doc-019" },
                (count as u64) * 10,
                Some((count - 1) as u32),
                true,
            ),
            ("no_hint_fallback", "doc-002", 30, None, true),
            ("wrong_row_hint_fallback", "doc-002", 30, Some(0), true),
            ("oob_row_hint_fallback", "doc-001", 20, Some(9999), true),
            (
                "sequence_mismatch_with_matching_hint",
                "doc-000",
                999,
                Some(0),
                false,
            ),
            (
                "sequence_mismatch_without_hint",
                "doc-001",
                999,
                None,
                false,
            ),
            ("missing_key_with_hint", "doc-missing", 10, Some(0), false),
            ("missing_key_without_hint", "doc-missing", 10, None, false),
        ];

        for &(case_name, key, seq, hint, expect_hit) in cases {
            let result = page.lookup_row(key, seq, hint);
            if expect_hit {
                let row =
                    result.unwrap_or_else(|| panic!("{page_label}/{case_name}: expected hit"));
                assert_eq!(page.key_at(row), key, "{page_label}/{case_name} key");
                assert_eq!(page.sequence_at(row), seq, "{page_label}/{case_name} seq");
                assert_eq!(
                    page.vector_cow_at(row).as_ref(),
                    &[3.0, 4.0],
                    "{page_label}/{case_name} vec"
                );
                assert!(page.prevalidated(), "{page_label}/{case_name} prevalidated");
                let doc = page.materialize_document_at(row).unwrap();
                assert_eq!(doc.document.key, key);
                assert_eq!(doc.sequence, seq);
                match (page.inv_norm_at(row), expected_inv) {
                    (Some(got), Some(exp)) => {
                        assert!(
                            (got - exp).abs() < 1e-12,
                            "{page_label}/{case_name} inv_norm"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("{page_label}/{case_name}: unexpected inv_norm presence"),
                }
            } else {
                assert!(result.is_none(), "{page_label}/{case_name}: expected None");
            }
        }
    }
}

#[test]
fn cached_rerank_page_slab_round_trip_filters_and_corrupt_json_fail_closed() {
    let make_doc = |key: &str,
                    seq: u64,
                    vector: Vec<f32>,
                    metadata: BTreeMap<String, serde_json::Value>,
                    text: Option<&str>| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector,
            metadata,
            text: text.map(str::to_owned),
        },
    };

    let docs = vec![
        make_doc("d0", 10, vec![1.0, 2.0, 3.0], BTreeMap::new(), Some("")),
        make_doc(
            "d1",
            20,
            vec![4.0, 5.0, 6.0],
            BTreeMap::from([
                ("tag".into(), serde_json::json!("keep")),
                ("score".into(), serde_json::json!(42)),
            ]),
            None,
        ),
        make_doc(
            "d2",
            30,
            vec![7.0, 8.0, 9.0],
            BTreeMap::new(),
            Some("hello slab"),
        ),
    ];

    for metric in [Metric::Cosine, Metric::Euclidean] {
        let page = CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
        assert_eq!(page.len(), 3);
        let filter_keep = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("keep"),
        };
        let filter_empty_neq = s3v_filter::Filter::Ne {
            field: "tag".into(),
            value: serde_json::json!("keep"),
        };
        assert!(!page.matches_filter_at(0, &filter_keep).unwrap());
        assert!(page.matches_filter_at(0, &filter_empty_neq).unwrap());
        assert!(page.matches_filter_at(1, &filter_keep).unwrap());
        assert!(!page.matches_filter_at(2, &filter_keep).unwrap());

        for (row, expected) in docs.iter().enumerate() {
            let materialized = page.materialize_document_at(row).unwrap();
            assert_eq!(&materialized, expected);
        }
    }

    // All-empty metadata and all-None text page uses zero bytes for optional slabs.
    let bare_docs = vec![
        make_doc("b0", 1, vec![1.0, 0.0], BTreeMap::new(), None),
        make_doc("b1", 2, vec![0.0, 1.0], BTreeMap::new(), None),
    ];
    let bare_page =
        CachedRerankPage::from_validated_sorted_vec(bare_docs.clone(), Metric::Euclidean);
    let filter_eq = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("keep"),
    };
    assert!(!bare_page.matches_filter_at(0, &filter_eq).unwrap());
    assert!(!bare_page.matches_filter_at(1, &filter_eq).unwrap());
    assert_eq!(bare_page.materialize_document_at(0).unwrap(), bare_docs[0]);
    assert_eq!(bare_page.materialize_document_at(1).unwrap(), bare_docs[1]);

    // Corrupted JSON metadata fails closed on both filter check and materialization.
    let mut corrupt_page = CachedRerankPage::from_validated_sorted_vec(docs, Metric::Cosine);
    corrupt_page.corrupt_metadata_json_for_test(b"{corrupt");
    assert!(matches!(
        corrupt_page.matches_filter_at(0, &filter_eq),
        Err(crate::QueryError::Corrupt(_))
    ));
    assert!(matches!(
        corrupt_page.materialize_document_at(0),
        Err(crate::QueryError::Corrupt(_))
    ));
}

struct ElasticPoolBatch;

impl ProtectedCandidateBatch for ElasticPoolBatch {
    fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(Vec::new())
    }
}

#[test]
fn snapshot_cache_byte_pool_evicts_bulk_before_metadata_and_allows_elastic_ann_growth() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_ckpt = |i: usize| {
        CheckpointKey::new(
            IndexId {
                tenant: "elastic-tenant".into(),
                index: format!("idx-{i:03}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: format!("{i:064x}"),
                    bytes: 128,
                },
            },
        )
    };
    let make_page_key = |i: usize, kind: &str| CheckpointPageKey {
        checkpoint: Arc::new(make_ckpt(i)),
        object: ObjectRef {
            key: format!("checkpoints/{i}/{kind}"),
            sha256: format!("{i:064x}"),
            bytes: 256,
        },
    };

    // 1. Verify compact_candidates grows elastically beyond budget/2 (44 KiB > 32 KiB)
    // when wal/replayed/filtered are idle, while resident_bytes stays <= budget.
    for i in 0..11usize {
        cache.compact_candidates.remember(
            make_page_key(i, "cand-grow"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        assert!(cache.resident_bytes() <= budget);
    }
    assert_eq!(cache.compact_candidates.bytes(), 44 * 1024);
    assert!(cache.resident_bytes() == 44 * 1024 && cache.resident_bytes() <= budget);

    // 2. Clear and populate Metadata tier (16 KiB dirs + 8 KiB L1 partitions = 24 KiB) + Bulk tier
    // (compact_candidates = 40 KiB) cleanly up to the exact 64 KiB aggregate budget.
    let fresh = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    for i in 0..4usize {
        let ckpt = make_ckpt(i);
        let obj = ckpt.manifest.object.clone();
        fresh.centroid_directories.remember(
            ckpt.clone(),
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
        fresh.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            2048,
        );
    }
    assert_eq!(fresh.centroid_directories.bytes(), 16 * 1024);
    assert_eq!(fresh.hierarchical_l1_partitions.bytes(), 8 * 1024);

    for i in 0..10usize {
        fresh.compact_candidates.remember(
            make_page_key(i, "bulk-cand"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        assert!(fresh.resident_bytes() <= budget);
    }
    assert_eq!(fresh.resident_bytes(), budget);

    // Inserting 24 KiB of Bulk checkpoints must evict Bulk compact_candidates first
    // while keeping ALL Metadata entries (centroid_directories + hierarchical_l1_partitions).
    for i in 0..6usize {
        fresh
            .checkpoints
            .remember(make_ckpt(100 + i), Records::new(), 4096);
        assert!(fresh.resident_bytes() <= budget);
    }
    assert_eq!(
        fresh.centroid_directories.bytes(),
        16 * 1024,
        "centroid_directories must survive Bulk-tier pressure"
    );
    assert_eq!(
        fresh.hierarchical_l1_partitions.bytes(),
        8 * 1024,
        "hierarchical_l1_partitions must survive Bulk-tier pressure"
    );
    assert!(fresh.compact_candidates.bytes() < 40 * 1024);

    // 3. Once a Bulk request needs more room than the entire Bulk ring holds (48 KiB fits
    // compact_candidates' 3/4 ceiling, leaving <= 16 KiB for Metadata), Bulk drains to 0
    // and Metadata trims cleanly so aggregate resident_bytes <= budget always holds.
    fresh.compact_candidates.remember(
        make_page_key(99, "bulk-cand-large"),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        48 * 1024,
    );
    assert!(fresh.resident_bytes() <= budget);
    assert!(
        fresh.checkpoints.bytes() + fresh.hierarchical_l1_partitions.bytes() <= 16 * 1024,
        "Bulk tier must trim down to preserve Metadata and Rerank headroom"
    );
    assert!(
        fresh.centroid_directories.bytes() + fresh.hierarchical_l1_partitions.bytes() < 24 * 1024,
        "Aggregate directory + L1 footprint must contract cleanly under heavy Bulk pressure"
    );
}

#[test]
fn snapshot_cache_byte_pool_evicts_rerank_before_bulk_before_metadata() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_ckpt = |i: usize| {
        CheckpointKey::new(
            IndexId {
                tenant: "tier-tenant".into(),
                index: format!("idx-{i:03}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: format!("{i:064x}"),
                    bytes: 128,
                },
            },
        )
    };
    let make_page_key = |i: usize, kind: &str| CheckpointPageKey {
        checkpoint: Arc::new(make_ckpt(i)),
        object: ObjectRef {
            key: format!("checkpoints/{i}/{kind}"),
            sha256: format!("{i:064x}"),
            bytes: 256,
        },
    };

    // Populate Metadata (16 KiB) + Bulk compact_candidates (24 KiB) + Rerank compact_rerank_pages (24 KiB) = 64 KiB.
    for i in 0..4usize {
        let ckpt = make_ckpt(i);
        let obj = ckpt.manifest.object.clone();
        cache.centroid_directories.remember(
            ckpt,
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
    }
    for i in 0..6usize {
        cache.compact_candidates.remember(
            make_page_key(i, "bulk-cand"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        cache.compact_rerank_pages.remember(
            make_page_key(i, "rerank-page"),
            crate::snapshot::CachedRerankPage::from_records(Records::new()),
            4096,
        );
    }
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);
    assert_eq!(cache.compact_candidates.bytes(), 24 * 1024);
    assert_eq!(cache.compact_rerank_pages.bytes(), 24 * 1024);
    assert_eq!(cache.resident_bytes(), budget);

    // 1. Pressure from Bulk (16 KiB) trims Rerank surplus (24 KiB -> 16 KiB = budget / 4 floor)
    // and then trims cold Bulk entries (keeping Bulk at 32 KiB) while protecting Rerank floor and Metadata.
    for i in 10..14usize {
        cache.compact_candidates.remember(
            make_page_key(i, "bulk-cand-pressure"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        assert!(cache.resident_bytes() <= budget);
    }
    assert_eq!(cache.compact_rerank_pages.bytes(), budget / 4);
    assert_eq!(cache.compact_candidates.bytes(), 32 * 1024);
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);

    // 2. Further Bulk pressure (16 KiB) keeps Rerank protected at budget / 4 (16 KiB)
    // and Metadata untouched at 16 KiB while churning within Bulk's 32 KiB share.
    for i in 20..24usize {
        cache.compact_candidates.remember(
            make_page_key(i, "bulk-cand-pressure-2"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        assert!(cache.resident_bytes() <= budget);
    }
    assert_eq!(cache.compact_rerank_pages.bytes(), budget / 4);
    assert_eq!(cache.compact_candidates.bytes(), 32 * 1024);
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);

    // 3. Only when a single Bulk entry (48 KiB) exceeds budget - Metadata - rerank_floor
    // does Rerank yield below floor so aggregate resident_bytes <= budget always holds.
    cache.compact_candidates.remember(
        make_page_key(99, "bulk-cand-oversized"),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        48 * 1024,
    );
    assert!(cache.resident_bytes() <= budget);
    assert_eq!(cache.compact_rerank_pages.bytes(), 0);
    assert_eq!(cache.compact_candidates.bytes(), 48 * 1024);
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);

    // 3. Oversized Bulk insert (48 KiB) drains remaining Bulk and spills to Metadata.
    cache.compact_candidates.remember(
        make_page_key(99, "bulk-cand-drain"),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        48 * 1024,
    );
    assert!(cache.resident_bytes() <= budget);
    assert_eq!(cache.compact_rerank_pages.bytes(), 0);
    assert_eq!(cache.compact_candidates.bytes(), 48 * 1024);
    assert!(cache.centroid_directories.bytes() <= 16 * 1024);
}

#[test]
fn columnar_rerank_index_cache_duplicate_put_preserves_charge_and_pool() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let budget = 256 * 1024;
    let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_entry = |key_prefix: &str| {
        Arc::new(crate::snapshot::cache::CachedColumnarRerankIndex {
            header: s3v_format::ColumnarRerankHeader {
                index: IndexId {
                    tenant: "t".into(),
                    index: "idx".into(),
                },
                schema: schema.clone(),
                cursor: 1,
                precision: s3v_format::VectorStoragePrecision::F32,
                row_count: 2,
                total_bytes: 128,
                key_offsets_offset: 0,
                key_offsets_len: 8,
                sorted_keys_offset: 8,
                sorted_keys_len: 8,
                sequences_offset: 16,
                sequences_len: 16,
                vectors_offset: 32,
                vectors_len: 64,
                metadata_offsets_offset: 96,
                metadata_offsets_len: 8,
                metadata_blob_offset: 104,
                metadata_blob_len: 24,
            },
            keys: vec![format!("{key_prefix}-0"), format!("{key_prefix}-1")],
            sequences: vec![1, 2],
        })
    };

    let sha = "a".repeat(64);
    let first = make_entry("first");
    cache
        .columnar_rerank_indexes()
        .put(sha.clone(), Arc::clone(&first));
    let initial_stats = cache.stats();
    assert!(initial_stats.columnar_rerank_bytes > 0);
    assert_eq!(
        initial_stats.total_bytes,
        initial_stats.columnar_rerank_bytes
    );

    let different_cap = make_entry("much-longer-duplicate-key-prefix");
    cache
        .columnar_rerank_indexes()
        .put(sha.clone(), different_cap);
    let after_stats = cache.stats();
    assert_eq!(
        after_stats.columnar_rerank_bytes, initial_stats.columnar_rerank_bytes,
        "duplicate put must not drift columnar cache bytes"
    );
    assert_eq!(
        after_stats.total_bytes, initial_stats.total_bytes,
        "duplicate put must not drift pool bytes"
    );
    let got = cache.columnar_rerank_indexes().get(&sha).unwrap();
    assert!(Arc::ptr_eq(&got, &first));
}

#[test]
fn snapshot_cache_stats_and_reporter_match_subcache_bytes() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let budget = 256 * 1024;
    let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let reporter = cache.stats_reporter();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t".into(),
            index: "idx".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/0/manifest".into(),
                sha256: "b".repeat(64),
                bytes: 256,
            },
        },
    );
    let page_key = CheckpointPageKey {
        checkpoint: Arc::new(ckpt.clone()),
        object: ObjectRef {
            key: "checkpoints/0/cand".into(),
            sha256: "c".repeat(64),
            bytes: 512,
        },
    };
    cache.compact_candidates.remember(
        page_key,
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        4096,
    );
    cache.centroid_directories.remember(
        ckpt,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "checkpoints/0/p0".into(),
                sha256: "d".repeat(64),
                bytes: 128,
            },
        }),
        2048,
    );

    let stats = reporter();
    assert_eq!(stats, cache.stats());
    assert_eq!(stats.budget_bytes, budget);
    assert_eq!(stats.compact_candidates_bytes, 4096);
    assert_eq!(stats.centroid_directories_bytes, 2048);
    assert_eq!(stats.total_bytes, 6144);
}

#[tokio::test]
async fn packed_manifest_reuses_cached_centroid_directory_without_duplicating_pool_bytes() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let mut cache = SnapshotCache::new(256 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    cache.share_checkpoint_loads(false);
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let obj = ObjectRef {
        key: "checkpoints/0/manifest".into(),
        sha256: "e".repeat(64),
        bytes: 256,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t".into(),
            index: "idx".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: obj.clone(),
        },
    );
    cache.centroid_directories.remember(
        ckpt.clone(),
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj,
        }),
        4096,
    );
    struct PanicStore;
    #[async_trait::async_trait]
    impl super::SnapshotRead for PanicStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            panic!("packed_manifest must reuse cached centroid_directories without S3 read");
        }
    }
    let manifest = cache.packed_manifest(&PanicStore, ckpt).await.unwrap();
    assert!(manifest.is_some());
    assert_eq!(cache.stats().packed_manifests_bytes, 0);
    assert_eq!(cache.resident_bytes(), 4096);
}

#[tokio::test]
async fn canonical_view_for_planning_opens_cold_non_packed_manifest_once() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingCanonicalFactory {
        canonical_opens: AtomicUsize,
        view_opens: AtomicUsize,
        obj: ObjectRef,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for CountingCanonicalFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.view_opens.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(TestSummaryView {
                packed: false,
                has_delta: Some(false),
                pages: Vec::new(),
                obj: self.obj.clone(),
            }))
        }
        async fn open_canonical_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.canonical_opens.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(TestSummaryView {
                packed: false,
                has_delta: Some(false),
                pages: Vec::new(),
                obj: self.obj.clone(),
            }))
        }
    }

    struct EmptyStore;
    #[async_trait::async_trait]
    impl super::SnapshotRead for EmptyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            unreachable!()
        }
    }

    let obj = ObjectRef {
        key: "checkpoints/0/manifest".into(),
        sha256: "f".repeat(64),
        bytes: 256,
    };
    let factory = Arc::new(CountingCanonicalFactory {
        canonical_opens: AtomicUsize::new(0),
        view_opens: AtomicUsize::new(0),
        obj: obj.clone(),
    });
    let mut cache = SnapshotCache::new(256 * 1024, factory.clone(), Arc::new(UnitObserver));
    cache.share_checkpoint_loads(false);
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t".into(),
            index: "idx-nonpacked".into(),
        },
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        },
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: obj,
        },
    );

    let first = cache
        .canonical_view_for_planning(&EmptyStore, &ckpt)
        .await
        .unwrap();
    assert!(!first.packed());
    assert_eq!(factory.canonical_opens.load(Ordering::SeqCst), 1);
    assert_eq!(factory.view_opens.load(Ordering::SeqCst), 0);

    // Subsequent planning or centroid directory lookup hits cache with zero extra opens.
    let second = cache
        .canonical_view_for_planning(&EmptyStore, &ckpt)
        .await
        .unwrap();
    assert!(!second.packed());
    let _ = cache.centroid_directory(&EmptyStore, &ckpt).await.unwrap();
    assert_eq!(factory.canonical_opens.load(Ordering::SeqCst), 1);
    assert_eq!(factory.view_opens.load(Ordering::SeqCst), 0);
}

#[test]
fn derived_filter_columns_match_canonical_filter_semantics_across_all_operators_and_edge_cases() {
    use serde_json::{Number, json};

    let make_doc = |idx: usize, metadata: BTreeMap<String, serde_json::Value>| VersionedDocument {
        sequence: idx as u64 + 1,
        document: Document {
            key: format!("doc-{idx:04}"),
            vector: vec![1.0, 0.0],
            metadata,
            text: None,
        },
    };

    let two_pow_53 = Number::from(9_007_199_254_740_992_u64);
    let two_pow_53_plus_1 = Number::from(9_007_199_254_740_993_u64);
    let two_pow_53_f64 = Number::from_f64(9_007_199_254_740_992.0).unwrap();
    let neg_zero = Number::from_f64(-0.0).unwrap();

    let docs = vec![
        make_doc(0, BTreeMap::new()),
        make_doc(
            1,
            BTreeMap::from([
                ("tier".into(), json!("gold")),
                ("num".into(), json!(1)),
                ("opt".into(), serde_json::Value::Null),
                ("flag".into(), json!(true)),
            ]),
        ),
        make_doc(
            2,
            BTreeMap::from([
                ("tier".into(), json!("silver")),
                (
                    "num".into(),
                    serde_json::Value::Number(Number::from_f64(1.0).unwrap()),
                ),
                ("opt".into(), json!("present")),
                ("flag".into(), json!(false)),
            ]),
        ),
        make_doc(
            3,
            BTreeMap::from([
                ("tier".into(), json!("gold")),
                ("num".into(), serde_json::Value::Number(two_pow_53.clone())),
                ("flag".into(), json!(0)),
            ]),
        ),
        make_doc(
            4,
            BTreeMap::from([
                ("tier".into(), json!("bronze")),
                (
                    "num".into(),
                    serde_json::Value::Number(two_pow_53_plus_1.clone()),
                ),
                ("opt".into(), json!(0)),
            ]),
        ),
        make_doc(
            5,
            BTreeMap::from([
                ("num".into(), json!(i64::MAX)),
                ("tier".into(), serde_json::Value::Null),
            ]),
        ),
        make_doc(
            6,
            BTreeMap::from([
                ("num".into(), json!(u64::MAX)),
                ("tier".into(), json!("gold")),
            ]),
        ),
        make_doc(
            7,
            BTreeMap::from([
                ("num".into(), json!(i64::MIN)),
                ("opt".into(), serde_json::Value::Number(neg_zero.clone())),
            ]),
        ),
        make_doc(
            8,
            BTreeMap::from([
                ("num".into(), json!(-1.5)),
                ("tier".into(), json!("silver")),
            ]),
        ),
        make_doc(
            9,
            BTreeMap::from([
                (
                    "num".into(),
                    serde_json::Value::Number(Number::from_f64(1e30).unwrap()),
                ),
                ("tier".into(), json!("escaped\"quote")),
            ]),
        ),
    ];

    let page = CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Cosine);

    let filters = vec![
        // Missing vs Null vs Scalar Eq/Ne
        s3v_filter::Filter::Eq {
            field: "opt".into(),
            value: serde_json::Value::Null,
        },
        s3v_filter::Filter::Ne {
            field: "opt".into(),
            value: serde_json::Value::Null,
        },
        s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: json!("gold"),
        },
        s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: json!("escaped\"quote"),
        },
        s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: json!("absent_string"),
        },
        s3v_filter::Filter::Ne {
            field: "tier".into(),
            value: json!("gold"),
        },
        s3v_filter::Filter::Eq {
            field: "flag".into(),
            value: json!(true),
        },
        s3v_filter::Filter::Eq {
            field: "flag".into(),
            value: json!(false),
        },
        s3v_filter::Filter::Exists {
            field: "opt".into(),
            exists: true,
        },
        s3v_filter::Filter::Exists {
            field: "opt".into(),
            exists: false,
        },
        s3v_filter::Filter::Exists {
            field: "never_seen".into(),
            exists: true,
        },
        s3v_filter::Filter::Exists {
            field: "never_seen".into(),
            exists: false,
        },
        // 1 vs 1.0 & -0.0 vs 0
        s3v_filter::Filter::Eq {
            field: "num".into(),
            value: json!(1),
        },
        s3v_filter::Filter::Eq {
            field: "num".into(),
            value: json!(1.0),
        },
        s3v_filter::Filter::Ne {
            field: "num".into(),
            value: json!(1),
        },
        s3v_filter::Filter::NumericEq {
            field: "num".into(),
            value: Number::from_f64(1.0).unwrap(),
        },
        s3v_filter::Filter::NumericNe {
            field: "num".into(),
            value: Number::from(1),
        },
        s3v_filter::Filter::Eq {
            field: "opt".into(),
            value: json!(0),
        },
        s3v_filter::Filter::NumericEq {
            field: "opt".into(),
            value: Number::from(0),
        },
        // 2^53, 2^53+1, i64::MAX, u64::MAX, i64::MIN
        s3v_filter::Filter::Gt {
            field: "num".into(),
            value: two_pow_53_f64.clone(),
        },
        s3v_filter::Filter::Gte {
            field: "num".into(),
            value: two_pow_53_f64.clone(),
        },
        s3v_filter::Filter::Lt {
            field: "num".into(),
            value: two_pow_53_plus_1.clone(),
        },
        s3v_filter::Filter::Lte {
            field: "num".into(),
            value: Number::from(i64::MAX),
        },
        s3v_filter::Filter::Gt {
            field: "num".into(),
            value: Number::from(i64::MAX),
        },
        s3v_filter::Filter::Lte {
            field: "num".into(),
            value: Number::from(u64::MAX),
        },
        s3v_filter::Filter::Lt {
            field: "num".into(),
            value: Number::from(i64::MIN),
        },
        s3v_filter::Filter::Gte {
            field: "num".into(),
            value: Number::from_f64(-1.5).unwrap(),
        },
        // In / Nin across scalars, Null, int==float
        s3v_filter::Filter::In {
            field: "num".into(),
            values: vec![json!(1.0), json!(i64::MAX), serde_json::Value::Null],
        },
        s3v_filter::Filter::Nin {
            field: "num".into(),
            values: vec![json!(1.0), json!(i64::MIN)],
        },
        s3v_filter::Filter::In {
            field: "opt".into(),
            values: vec![serde_json::Value::Null, json!("present")],
        },
        s3v_filter::Filter::Nin {
            field: "opt".into(),
            values: vec![serde_json::Value::Null],
        },
        s3v_filter::Filter::In {
            field: "tier".into(),
            values: vec![json!("gold"), json!("bronze")],
        },
        // Compound And / Or
        s3v_filter::Filter::And {
            filters: vec![
                s3v_filter::Filter::Eq {
                    field: "tier".into(),
                    value: json!("gold"),
                },
                s3v_filter::Filter::Gte {
                    field: "num".into(),
                    value: two_pow_53.clone(),
                },
            ],
        },
        s3v_filter::Filter::Or {
            filters: vec![
                s3v_filter::Filter::Eq {
                    field: "tier".into(),
                    value: json!("bronze"),
                },
                s3v_filter::Filter::Lt {
                    field: "num".into(),
                    value: Number::from(0),
                },
                s3v_filter::Filter::Exists {
                    field: "flag".into(),
                    exists: true,
                },
            ],
        },
    ];

    // Evaluate twice so both first-use column build and warm cached evaluation are checked.
    for pass in 0..2 {
        for (f_idx, filter) in filters.iter().enumerate() {
            for (row, doc) in docs.iter().enumerate() {
                let expected = s3v_filter::matches(filter, &doc.document.metadata);
                let path_a = page
                    .matches_filter_at_with_derived(row, filter, false)
                    .unwrap();
                let path_b = page
                    .matches_filter_at_with_derived(row, filter, true)
                    .unwrap();
                assert_eq!(
                    path_a, expected,
                    "pass={pass} filter={f_idx} row={row} path_a mismatch for {filter:?}"
                );
                assert_eq!(
                    path_b, expected,
                    "pass={pass} filter={f_idx} row={row} path_b mismatch for {filter:?}"
                );
            }
        }
    }
    assert_eq!(page.is_derived_column_fallback("tier"), Some(false));
    assert_eq!(page.is_derived_column_fallback("num"), Some(false));
    assert_eq!(page.is_derived_column_fallback("never_seen"), Some(false));
}

#[test]
fn derived_filter_columns_fallback_on_unsupported_high_cardinality_pool_exhaustion_and_reclaim_on_drop()
 {
    use serde_json::json;

    let make_doc = |idx: usize, metadata: BTreeMap<String, serde_json::Value>| VersionedDocument {
        sequence: idx as u64 + 1,
        document: Document {
            key: format!("doc-{idx:04}"),
            vector: vec![1.0, 0.0],
            metadata,
            text: None,
        },
    };

    // 1. Unsupported (Array / Object) and high-cardinality strings (> len/2 for len >= 16) mark FallbackJson.
    let docs_mixed: Vec<VersionedDocument> = (0..32)
        .map(|i| {
            let mut meta = BTreeMap::from([
                ("tier".into(), json!(format!("t-{}", i % 4))),
                ("unique_id".into(), json!(format!("uuid-{i:04}"))),
            ]);
            if i == 10 {
                meta.insert("nested".into(), json!([1, 2, 3]));
            } else if i == 11 {
                meta.insert("nested".into(), json!({"k": "v"}));
            }
            make_doc(i, meta)
        })
        .collect();
    let pool = super::read_cache::SharedSnapshotBytePool::new(1024 * 1024);
    let derived_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut page = CachedRerankPage::from_validated_sorted_vec(docs_mixed.clone(), Metric::Cosine);
    let base_charge = page.resident_bytes_estimate();
    assert!(pool.try_reserve(super::read_cache::PoolEvictionTier::Rerank, base_charge));
    page.attach_derived_pool(Arc::clone(&pool), Some(Arc::clone(&derived_counter)));

    let f_tier = s3v_filter::Filter::Eq {
        field: "tier".into(),
        value: json!("t-2"),
    };
    let f_uuid = s3v_filter::Filter::Eq {
        field: "unique_id".into(),
        value: json!("uuid-0007"),
    };
    let f_nested = s3v_filter::Filter::Exists {
        field: "nested".into(),
        exists: true,
    };
    for (row, doc) in docs_mixed.iter().enumerate() {
        for filter in [&f_tier, &f_uuid, &f_nested] {
            let expected = s3v_filter::matches(filter, &doc.document.metadata);
            assert_eq!(
                page.matches_filter_at_with_derived(row, filter, true)
                    .unwrap(),
                expected
            );
        }
    }
    assert_eq!(page.is_derived_column_fallback("tier"), Some(false));
    assert_eq!(page.is_derived_column_fallback("unique_id"), Some(true));
    assert_eq!(page.is_derived_column_fallback("nested"), Some(true));
    let reserved_for_tier = page.derived_reserved_bytes();
    assert!(reserved_for_tier > 0);
    assert_eq!(
        derived_counter.load(std::sync::atomic::Ordering::Acquire),
        reserved_for_tier
    );
    assert_eq!(pool.used_bytes(), base_charge + reserved_for_tier);
    drop(page);
    pool.release(super::read_cache::PoolEvictionTier::Rerank, base_charge);
    assert_eq!(
        derived_counter.load(std::sync::atomic::Ordering::Acquire),
        0,
        "derived component counter must return to 0 on Drop"
    );
    assert_eq!(
        pool.used_bytes(),
        0,
        "derived bytes must be released on Drop"
    );

    // Pre-build pool exhaustion guard skips building/storing PoolDenied slots cleanly.
    let full_pool = super::read_cache::SharedSnapshotBytePool::new(128);
    assert!(full_pool.try_reserve(super::read_cache::PoolEvictionTier::Bulk, 128));
    let mut guarded_page =
        CachedRerankPage::from_validated_sorted_vec(docs_mixed.clone(), Metric::Cosine);
    let guarded_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    guarded_page.attach_derived_pool(Arc::clone(&full_pool), Some(Arc::clone(&guarded_counter)));
    assert!(
        !guarded_page
            .matches_filter_at_with_derived(0, &f_tier, true)
            .unwrap()
    );
    assert_eq!(guarded_page.is_derived_column_fallback("tier"), None);
    assert_eq!(
        guarded_counter.load(std::sync::atomic::Ordering::Acquire),
        0
    );
    full_pool.release(super::read_cache::PoolEvictionTier::Bulk, 128);

    // 2. High-cardinality > 1024 distinct strings on large page falls back cleanly.
    let docs_large: Vec<VersionedDocument> = (0..2200)
        .map(|i| {
            make_doc(
                i,
                BTreeMap::from([("big_str".into(), json!(format!("s-{}", i % 1050)))]),
            )
        })
        .collect();
    let large_page =
        CachedRerankPage::from_validated_sorted_vec(docs_large.clone(), Metric::Cosine);
    let f_big = s3v_filter::Filter::Eq {
        field: "big_str".into(),
        value: json!("s-1000"),
    };
    assert!(
        large_page
            .matches_filter_at_with_derived(1000, &f_big, true)
            .unwrap()
    );
    assert_eq!(large_page.is_derived_column_fallback("big_str"), Some(true));

    // 3. Pool-budget exhaustion falls back cleanly without exceeding pool limit, and recovers when room frees.
    let tight_docs: Vec<VersionedDocument> = (0..64)
        .map(|i| {
            make_doc(
                i,
                BTreeMap::from([("tier".into(), json!(format!("t-{}", i % 4)))]),
            )
        })
        .collect();
    let mut tight_page =
        CachedRerankPage::from_validated_sorted_vec(tight_docs.clone(), Metric::Cosine);
    let tight_base = tight_page.resident_bytes_estimate();
    let tight_pool = super::read_cache::SharedSnapshotBytePool::new(tight_base + 4096);
    assert!(tight_pool.try_reserve(
        super::read_cache::PoolEvictionTier::Rerank,
        tight_base + 4064
    ));
    tight_page.attach_derived_pool(Arc::clone(&tight_pool), None);
    for (row, doc) in tight_docs.iter().enumerate() {
        let expected = s3v_filter::matches(&f_tier, &doc.document.metadata);
        assert_eq!(
            tight_page
                .matches_filter_at_with_derived(row, &f_tier, true)
                .unwrap(),
            expected
        );
    }
    assert_eq!(tight_page.derived_reserved_bytes(), 0);
    assert!(tight_pool.used_bytes() <= tight_pool.limit());
    // Free external headroom and verify the same page recovers and caches the column.
    tight_pool.release(super::read_cache::PoolEvictionTier::Rerank, 4064);
    assert_eq!(
        tight_page
            .matches_filter_at_with_derived(0, &f_tier, true)
            .unwrap(),
        s3v_filter::matches(&f_tier, &tight_docs[0].document.metadata)
    );
    assert!(tight_page.derived_reserved_bytes() > 0);
    drop(tight_page);
    tight_pool.release(super::read_cache::PoolEvictionTier::Rerank, tight_base);
    assert_eq!(tight_pool.used_bytes(), 0);

    // 4. Corrupt JSON fails closed on Path B as well.
    let mut corrupt_page =
        CachedRerankPage::from_validated_sorted_vec(docs_mixed[..4].to_vec(), Metric::Cosine);
    corrupt_page.corrupt_metadata_json_for_test(b"{corrupt");
    assert!(matches!(
        corrupt_page.matches_filter_at_with_derived(0, &f_tier, true),
        Err(crate::QueryError::Corrupt(_))
    ));
    assert!(matches!(
        corrupt_page.matches_filter_at_with_derived(
            0,
            &s3v_filter::Filter::Exists {
                field: "tier".into(),
                exists: false,
            },
            true
        ),
        Err(crate::QueryError::Corrupt(_))
    ));
}

#[tokio::test]
async fn derived_filter_columns_task_local_scopes_without_mutating_default() {
    assert!(SnapshotCache::default_derived_filter_columns());
    assert!(super::compact_search::derived_filter_columns_enabled());
    SnapshotCache::with_derived_filter_columns(false, async {
        assert!(!super::compact_search::derived_filter_columns_enabled());
        SnapshotCache::with_derived_filter_columns(true, async {
            assert!(super::compact_search::derived_filter_columns_enabled());
        })
        .await;
        assert!(!super::compact_search::derived_filter_columns_enabled());
    })
    .await;
    assert!(super::compact_search::derived_filter_columns_enabled());
}

#[test]
fn snapshot_cache_protects_rerank_floor_and_recovers_after_filtered_bulk_burst() {
    use s3v_proto::{Metric, VersionedDocument, model::FORMAT_VERSION};

    let budget = 256 * 1024;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    let id = IndexId {
        tenant: "t-burst".into(),
        index: "idx-burst".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 100,
        object: ObjectRef {
            key: "checkpoints/burst/manifest".into(),
            sha256: "a".repeat(64),
            bytes: 128,
        },
    };
    let ckpt = CheckpointKey::new(id, schema, manifest);

    let make_rerank_page = |i: usize| {
        CachedRerankPage::from_validated_sorted_vec(
            vec![VersionedDocument {
                sequence: (i + 1) as u64,
                document: s3v_proto::Document {
                    key: format!("doc-{i:04}"),
                    vector: vec![1.0; 8],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
            Metric::Cosine,
        )
    };

    // 1. Warm Rerank to ~50% of aggregate pool (128 KiB of 256 KiB).
    let entry_charge = 8 * 1024;
    for i in 0..16 {
        let key = CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: ObjectRef {
                key: format!("rerank/hot-{i}"),
                sha256: format!("{i:064x}"),
                bytes: entry_charge as u64,
            },
        };
        cache
            .compact_rerank_pages
            .remember(key, make_rerank_page(i), entry_charge);
    }
    let rerank_warm_bytes = cache.compact_rerank_pages.bytes();
    assert_eq!(rerank_warm_bytes, 128 * 1024);

    // 2. Flood Hierarchical L1 (Metadata tier) + Centroid Pages (Bulk tier) past pool limit.
    let l1_budget = cache.hierarchical_l1_partitions.budget;
    assert_eq!(
        l1_budget,
        super::read_cache::SharedSnapshotBytePool::meta_ceiling(budget).max(budget / 6)
    );
    for i in 0..24 {
        let pk = HierarchicalPartitionKey {
            checkpoint: Arc::new(ckpt.clone()),
            l0: i,
        };
        let part = super::HierarchicalL1Partition::new(i, Vec::new(), None, false);
        cache
            .hierarchical_l1_partitions
            .remember(pk, part, entry_charge);
    }
    for i in 0..16 {
        let pk = CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: ObjectRef {
                key: format!("cand/flood-{i}"),
                sha256: format!("{:064x}", 100 + i),
                bytes: entry_charge as u64,
            },
        };
        cache.centroid_pages.remember(
            pk,
            super::CentroidPageData::from_records(Vec::new(), 64),
            entry_charge,
        );
    }

    // Rerank floor (>= budget / 4 = 64 KiB) must be protected and pool total must never exceed budget.
    let stats_during = cache.stats();
    assert!(
        stats_during.total_bytes <= stats_during.budget_bytes,
        "pool exceeded limit: {:?}",
        stats_during
    );
    assert!(
        stats_during.compact_rerank_bytes >= budget / 4,
        "rerank dropped below floor during filtered/bulk burst: {} < {}",
        stats_during.compact_rerank_bytes,
        budget / 4
    );

    // 3. Simulate draining Rerank below floor externally, then resume Rerank inserts post-burst:
    //    Rerank must reclaim room from Bulk and climb back above `budget / 4` cleanly.
    cache.compact_rerank_pages.trim_to_locked(entry_charge * 2);
    assert!(cache.compact_rerank_pages.bytes() <= entry_charge * 2);
    for i in 100..112 {
        let key = CheckpointPageKey {
            checkpoint: Arc::new(ckpt.clone()),
            object: ObjectRef {
                key: format!("rerank/recover-{i}"),
                sha256: format!("{i:064x}"),
                bytes: entry_charge as u64,
            },
        };
        cache
            .compact_rerank_pages
            .remember(key, make_rerank_page(i), entry_charge);
    }
    let stats_after = cache.stats();
    assert!(
        stats_after.total_bytes <= stats_after.budget_bytes,
        "pool exceeded limit post-burst: {:?}",
        stats_after
    );
    assert!(
        stats_after.compact_rerank_bytes >= budget / 4,
        "rerank failed to recover above floor post-burst (stayed cannibalized): {} < {}",
        stats_after.compact_rerank_bytes,
        budget / 4
    );
}

#[test]
fn derived_filter_mask_path_c_matches_canonical_json_across_all_operators_and_fallbacks() {
    use serde_json::{Number, json};

    let make_doc = |idx: usize, metadata: BTreeMap<String, serde_json::Value>| VersionedDocument {
        sequence: idx as u64 + 1,
        document: Document {
            key: format!("doc-{idx:04}"),
            vector: vec![1.0, 0.0],
            metadata,
            text: None,
        },
    };

    let two_pow_53 = Number::from(9_007_199_254_740_992_u64);
    let two_pow_53_plus_1 = Number::from(9_007_199_254_740_993_u64);
    let neg_zero = Number::from_f64(-0.0).unwrap();

    // 135 rows (> 2 x 64-bit words) exercising missing, null, bool, int/float, 2^53, i64/u64 extremes.
    let docs: Vec<VersionedDocument> = (0..135)
        .map(|i| {
            let mut meta = BTreeMap::new();
            match i % 9 {
                0 => {} // missing all fields
                1 => {
                    meta.insert("tier".into(), json!("gold"));
                    meta.insert("num".into(), json!(1));
                    meta.insert("opt".into(), serde_json::Value::Null);
                    meta.insert("flag".into(), json!(true));
                }
                2 => {
                    meta.insert("tier".into(), json!("silver"));
                    meta.insert(
                        "num".into(),
                        serde_json::Value::Number(Number::from_f64(1.0).unwrap()),
                    );
                    meta.insert("opt".into(), json!("present"));
                    meta.insert("flag".into(), json!(false));
                }
                3 => {
                    meta.insert("tier".into(), json!("gold"));
                    meta.insert("num".into(), serde_json::Value::Number(two_pow_53.clone()));
                }
                4 => {
                    meta.insert("tier".into(), json!("bronze"));
                    meta.insert(
                        "num".into(),
                        serde_json::Value::Number(two_pow_53_plus_1.clone()),
                    );
                    meta.insert("opt".into(), json!(0));
                }
                5 => {
                    meta.insert("num".into(), json!(i64::MAX));
                    meta.insert("tier".into(), serde_json::Value::Null);
                }
                6 => {
                    meta.insert("num".into(), json!(u64::MAX));
                    meta.insert("tier".into(), json!("gold"));
                }
                7 => {
                    meta.insert("num".into(), json!(i64::MIN));
                    meta.insert("opt".into(), serde_json::Value::Number(neg_zero.clone()));
                }
                _ => {
                    meta.insert("num".into(), json!(-1.5));
                    meta.insert("tier".into(), json!("silver"));
                }
            }
            meta.insert("unique_id".into(), json!(format!("u-{i:04}")));
            if i == 70 {
                meta.insert("nested".into(), json!([1, 2]));
            }
            make_doc(i, meta)
        })
        .collect();

    let pool = super::read_cache::SharedSnapshotBytePool::new(4 * 1024 * 1024);
    let derived_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut page = CachedRerankPage::from_validated_sorted_vec(docs.clone(), Metric::Cosine);
    let base_charge = page.resident_bytes_estimate();
    assert!(pool.try_reserve(super::read_cache::PoolEvictionTier::Rerank, base_charge));
    page.attach_derived_pool(Arc::clone(&pool), Some(Arc::clone(&derived_counter)));

    let filters = vec![
        s3v_filter::Filter::Eq {
            field: "opt".into(),
            value: serde_json::Value::Null,
        },
        s3v_filter::Filter::Ne {
            field: "opt".into(),
            value: serde_json::Value::Null,
        },
        s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: json!("gold"),
        },
        s3v_filter::Filter::Ne {
            field: "tier".into(),
            value: json!("gold"),
        },
        s3v_filter::Filter::Eq {
            field: "num".into(),
            value: json!(1),
        },
        s3v_filter::Filter::Eq {
            field: "num".into(),
            value: json!(1.0),
        },
        s3v_filter::Filter::NumericEq {
            field: "num".into(),
            value: Number::from_f64(1.0).unwrap(),
        },
        s3v_filter::Filter::NumericNe {
            field: "num".into(),
            value: Number::from(1),
        },
        s3v_filter::Filter::Gt {
            field: "num".into(),
            value: two_pow_53.clone(),
        },
        s3v_filter::Filter::Lte {
            field: "num".into(),
            value: Number::from(i64::MAX),
        },
        s3v_filter::Filter::In {
            field: "num".into(),
            values: vec![json!(1.0), json!(i64::MAX), serde_json::Value::Null],
        },
        s3v_filter::Filter::Nin {
            field: "opt".into(),
            values: vec![serde_json::Value::Null, json!(0)],
        },
        s3v_filter::Filter::Exists {
            field: "opt".into(),
            exists: true,
        },
        s3v_filter::Filter::Exists {
            field: "opt".into(),
            exists: false,
        },
        s3v_filter::Filter::Exists {
            field: "absent_field".into(),
            exists: false,
        },
        s3v_filter::Filter::And {
            filters: vec![
                s3v_filter::Filter::Or {
                    filters: vec![
                        s3v_filter::Filter::Eq {
                            field: "tier".into(),
                            value: json!("gold"),
                        },
                        s3v_filter::Filter::Lt {
                            field: "num".into(),
                            value: Number::from(0),
                        },
                    ],
                },
                s3v_filter::Filter::Ne {
                    field: "opt".into(),
                    value: serde_json::Value::Null,
                },
            ],
        },
    ];

    let mut mask = Vec::new();
    for pass in 0..2 {
        for (f_idx, filter) in filters.iter().enumerate() {
            assert!(
                page.fill_filter_mask_with_derived(filter, &mut mask)
                    .unwrap(),
                "pass={pass} filter={f_idx} should be supported"
            );
            assert_eq!(mask.len(), docs.len().div_ceil(64));
            for (row, doc) in docs.iter().enumerate() {
                let got = ((mask[row >> 6] >> (row & 63)) & 1) != 0;
                let expected = s3v_filter::matches(filter, &doc.document.metadata);
                assert_eq!(
                    got, expected,
                    "pass={pass} filter={f_idx} row={row} mask mismatch"
                );
            }
        }
    }

    // Subrange + unaligned dest_bit_offset parity
    let mut range_mask = vec![0_u64; (135usize).div_ceil(64)];
    let mut scratch = Vec::new();
    let compound = filters.last().unwrap();
    assert!(
        page.fill_filter_mask_range_with_derived(
            compound,
            10..75,
            5,
            &mut range_mask,
            &mut scratch
        )
        .unwrap()
    );
    for (row, doc) in docs.iter().enumerate().take(75).skip(10) {
        let bit = 5 + (row - 10);
        let got = ((range_mask[bit >> 6] >> (bit & 63)) & 1) != 0;
        let expected = s3v_filter::matches(compound, &doc.document.metadata);
        assert_eq!(got, expected, "range_mask mismatch at row={row}");
    }

    // L1: Destination mask capacity & overflow validation + unaligned word-boundary carry bits.
    let tier_gold = &filters[2];
    let mut short_one_word = [0_u64; 1];
    assert!(matches!(
        page.fill_filter_mask_range_with_derived(
            tier_gold,
            0..10,
            60,
            &mut short_one_word,
            &mut scratch,
        ),
        Err(crate::QueryError::Invalid(_))
    ));
    assert_eq!(short_one_word, [0_u64; 1]);

    let mut short_empty = [];
    assert!(matches!(
        page.fill_filter_mask_range_with_derived(
            tier_gold,
            0..10,
            0,
            &mut short_empty,
            &mut scratch,
        ),
        Err(crate::QueryError::Invalid(_))
    ));

    let mut exact_two_words = [0_u64; 2];
    assert!(
        page.fill_filter_mask_range_with_derived(
            tier_gold,
            0..10,
            60,
            &mut exact_two_words,
            &mut scratch,
        )
        .unwrap()
    );
    for (row, doc) in docs.iter().enumerate().take(10) {
        let bit = 60 + row;
        let got = ((exact_two_words[bit >> 6] >> (bit & 63)) & 1) != 0;
        let expected = s3v_filter::matches(tier_gold, &doc.document.metadata);
        assert_eq!(got, expected, "unaligned carry mismatch at row={row}");
    }
    assert_ne!(
        exact_two_words[1], 0,
        "row 6 ('gold') must carry into word 1 bit 2"
    );

    assert!(matches!(
        page.fill_filter_mask_range_with_derived(
            tier_gold,
            0..10,
            usize::MAX - 2,
            &mut exact_two_words,
            &mut scratch,
        ),
        Err(crate::QueryError::Invalid(_))
    ));

    // All-missing metadata page (metadata_ends.is_empty()) works for any filter
    let empty_docs: Vec<VersionedDocument> =
        (0..70).map(|i| make_doc(i, BTreeMap::new())).collect();
    let empty_page = CachedRerankPage::from_validated_sorted_vec(empty_docs, Metric::Cosine);
    assert!(
        empty_page
            .fill_filter_mask_with_derived(
                &s3v_filter::Filter::Ne {
                    field: "tier".into(),
                    value: json!("gold"),
                },
                &mut mask,
            )
            .unwrap()
    );
    assert_eq!(mask[0], !0_u64);
    assert_eq!(mask[1] & 0b11_1111, 0b11_1111);

    // Unsupported Array/Object and high-cardinality fallback cleanly to Ok(false)
    assert!(
        !page
            .fill_filter_mask_with_derived(
                &s3v_filter::Filter::Eq {
                    field: "nested".into(),
                    value: json!([1, 2]),
                },
                &mut mask,
            )
            .unwrap()
    );
    assert!(
        !page
            .fill_filter_mask_with_derived(
                &s3v_filter::Filter::Eq {
                    field: "unique_id".into(),
                    value: json!("u-0010"),
                },
                &mut mask,
            )
            .unwrap()
    );

    // Pool accounting & reclamation on drop
    let reserved = page.derived_reserved_bytes();
    assert!(reserved > 0);
    assert_eq!(
        derived_counter.load(std::sync::atomic::Ordering::Acquire),
        reserved
    );
    assert_eq!(pool.used_bytes(), base_charge + reserved);
    drop(page);
    pool.release(super::read_cache::PoolEvictionTier::Rerank, base_charge);
    assert_eq!(
        derived_counter.load(std::sync::atomic::Ordering::Acquire),
        0
    );
    assert_eq!(pool.used_bytes(), 0);

    // Corrupt JSON fails closed on fill_filter_mask_with_derived
    let mut corrupt_page =
        CachedRerankPage::from_validated_sorted_vec(docs[..4].to_vec(), Metric::Cosine);
    corrupt_page.corrupt_metadata_json_for_test(b"{corrupt");
    assert!(matches!(
        corrupt_page.fill_filter_mask_with_derived(&filters[2], &mut mask),
        Err(crate::QueryError::Corrupt(_))
    ));
}

#[tokio::test]
async fn compact_search_path_c_prescore_masks_match_path_a_and_b_across_encodings_and_wal() {
    use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
    use s3v_proto::model::FORMAT_VERSION;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DummyStore;
    #[async_trait::async_trait]
    impl super::SnapshotRead for DummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            unreachable!()
        }
    }

    struct PathCTestBatch {
        payload: bytes::Bytes,
        encoding: Encoding,
        dimension: usize,
        decoded: std::sync::OnceLock<s3v_index::compact_candidates::OwnedPage>,
        decode_plaintext: bool,
    }

    impl ProtectedCandidateBatch for PathCTestBatch {
        fn frames(
            &self,
            single_member: usize,
        ) -> Result<Vec<(usize, super::ports::CandidateFrame<'_>)>> {
            if !self.decode_plaintext {
                let owned = self.decoded.get_or_init(|| {
                    compact_candidates::decode_owned(&self.payload, self.encoding, self.dimension)
                        .unwrap()
                });
                Ok(vec![(
                    single_member,
                    super::ports::CandidateFrame::from_decoded(owned),
                )])
            } else {
                Ok(vec![(
                    single_member,
                    super::ports::CandidateFrame::from_plaintext(&self.payload, self.encoding),
                )])
            }
        }
    }

    struct PathCTestView {
        clusters: Vec<Cluster>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        rerank_pages: HashMap<String, Vec<VersionedDocument>>,
        rerank_reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PathCTestView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            0
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            self.clusters.first().and_then(|c| c.encoding)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            self.rerank_reads.fetch_add(1, Ordering::SeqCst);
            Ok(self.rerank_pages.get(&reference.key).cloned().unwrap())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_reads.fetch_add(1, Ordering::SeqCst);
            let docs = self.rerank_pages.get(&reference.key).cloned().unwrap();
            let reservation = workspace
                .select_records_with_payload(docs.len(), 32, true, false)
                .unwrap();
            let map: Records = docs
                .into_iter()
                .map(|d| (d.document.key.clone(), d))
                .collect();
            Ok(CompactPageRecords::new(map, reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    let obj = |key: &str| ObjectRef {
        key: key.to_owned(),
        sha256: format!(
            "{:064x}",
            key.bytes()
                .fold(1u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64))
        ),
        bytes: 256,
    };

    let dim = 32usize;
    let id = IndexId {
        tenant: "t-pathc".into(),
        index: "i-pathc".into(),
    };
    let make_schema = |metric| IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric,
    };
    let manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1000,
        object: obj("manifest"),
    };

    // 1. Cross-encoding parity (decoded & plaintext) + multi-page posting_row_offsets/columnar_rerank_meta
    //    + WAL updates (non-matching->matching & matching->non-matching) + WAL tombstone.
    for encoding in [
        Encoding::Int8,
        Encoding::OneBit,
        Encoding::RaBitQ,
        Encoding::ExRaBitQ2,
        Encoding::ExRaBitQ4,
    ] {
        for decode_plaintext in [false, true] {
            let metric = Metric::Euclidean;
            let schema = make_schema(metric);
            let ckpt_key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
            let center = vec![0.0_f64; dim];
            let docs: Vec<VersionedDocument> = (0..24)
                .map(|i| VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key: format!("doc-{i:04}"),
                        vector: vec![(i as f32 + 1.0) * 0.1; dim],
                        metadata: BTreeMap::from([
                            (
                                "tier".into(),
                                json!(if i % 4 == 0 { "gold" } else { "silver" }),
                            ),
                            ("rank".into(), json!(i as i64)),
                            ("unique_id".into(), json!(format!("u-{i:04}"))),
                            (
                                "nested".into(),
                                if i == 0 { json!([1, 2]) } else { json!(1) },
                            ),
                        ]),
                        text: None,
                    },
                })
                .collect();
            // Split 24 docs into 2 posting pages (0..12, 12..24) and 2 rerank pages (0..10, 10..24)
            // so posting page 0 overlaps BOTH rerank pages!
            let p0 = compact_candidates::encode_with_metric(
                encoding,
                metric,
                &center,
                dim,
                docs[..12]
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (if i < 10 { 0u32 } else { 1u32 }, d)),
            )
            .unwrap();
            let p1 = compact_candidates::encode_with_metric(
                encoding,
                metric,
                &center,
                dim,
                docs[12..].iter().map(|d| (1u32, d)),
            )
            .unwrap();
            let meta0 = s3v_format::ColumnarRerankPageMeta {
                row_count: 10,
                first_cluster_row: 0,
                precision: s3v_format::VectorStoragePrecision::F32,
                sequences_offset: 0,
                vectors_offset: 0,
                metadata_offsets_offset: 0,
                metadata_blob_offset: 0,
                metadata_blob_len: 0,
                total_plaintext_bytes: 256,
            };
            let meta1 = s3v_format::ColumnarRerankPageMeta {
                row_count: 14,
                first_cluster_row: 10,
                ..meta0.clone()
            };
            let cluster = Cluster {
                center: center.clone(),
                pages: vec![obj("cand-0"), obj("cand-1")],
                encoding: Some(encoding),
                rerank_pages: vec![obj("rerank-0"), obj("rerank-1")],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: vec![meta0, meta1],
                posting_row_offsets: vec![0, 12],
                rerank_range_descriptors: Vec::new(),
            };
            let view = PathCTestView {
                clusters: vec![cluster.clone()],
                batches: HashMap::from([
                    (
                        "cand-0".into(),
                        Arc::new(PathCTestBatch {
                            payload: p0,
                            encoding,
                            dimension: dim,
                            decoded: std::sync::OnceLock::new(),
                            decode_plaintext,
                        }) as Arc<dyn ProtectedCandidateBatch>,
                    ),
                    (
                        "cand-1".into(),
                        Arc::new(PathCTestBatch {
                            payload: p1,
                            encoding,
                            dimension: dim,
                            decoded: std::sync::OnceLock::new(),
                            decode_plaintext,
                        }) as Arc<dyn ProtectedCandidateBatch>,
                    ),
                ]),
                rerank_pages: HashMap::from([
                    ("rerank-0".into(), docs[..10].to_vec()),
                    ("rerank-1".into(), docs[10..].to_vec()),
                ]),
                rerank_reads: AtomicUsize::new(0),
            };
            let mut cache = SnapshotCache::new(
                16 * 1024 * 1024,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            cache.cache_packed_pages = true;
            let workspace = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(UnitObserver),
            )
            .unwrap();
            let cpu = Arc::new(Semaphore::new(2));
            let query_vec = vec![0.0_f32; dim];
            let filter = s3v_filter::Filter::And {
                filters: vec![
                    s3v_filter::Filter::Eq {
                        field: "tier".into(),
                        value: json!("gold"),
                    },
                    s3v_filter::Filter::Gte {
                        field: "rank".into(),
                        value: serde_json::Number::from(8),
                    },
                ],
            };
            let request = crate::CentroidQuery {
                vector: &query_vec,
                top_k: 4,
                probes: 1,
                filter: Some(&filter),
            };

            // WAL overlay:
            // - doc-0001 (silver in checkpoint) -> updated to gold, rank=9 (must appear!)
            // - doc-0008 (gold, rank=8 in checkpoint) -> updated to silver (must disappear!)
            // - doc-0012 (gold, rank=12 in checkpoint) -> deleted tombstone (must disappear!)
            let mut overlay_records = Records::new();
            overlay_records.insert(
                "doc-0001".into(),
                VersionedDocument {
                    sequence: 901,
                    document: Document {
                        key: "doc-0001".into(),
                        vector: vec![0.01; dim],
                        metadata: BTreeMap::from([
                            ("tier".into(), json!("gold")),
                            ("rank".into(), json!(9)),
                        ]),
                        text: None,
                    },
                },
            );
            overlay_records.insert(
                "doc-0008".into(),
                VersionedDocument {
                    sequence: 902,
                    document: Document {
                        key: "doc-0008".into(),
                        vector: vec![0.02; dim],
                        metadata: BTreeMap::from([
                            ("tier".into(), json!("silver")),
                            ("rank".into(), json!(8)),
                        ]),
                        text: None,
                    },
                },
            );
            let changed = BTreeSet::from(["doc-0001", "doc-0008", "doc-0012"]);
            let clusters = [&cluster];

            // Cold run (rerank pages not cached): Path C must do 0 extra rerank GETs beyond normal rerank.
            let (hits_cold, _) = SnapshotCache::with_derived_filter_columns(true, async {
                SnapshotCache::with_prescore_filter_masks(true, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(24),
                        overlay_records.clone(),
                        &changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();
            let reads_after_cold = view.rerank_reads.load(Ordering::SeqCst);
            assert!(reads_after_cold <= 2);

            // Warm runs on resident CachedRerankPages: Path A vs Path B vs Path C exact parity.
            let (hits_a, _) = SnapshotCache::with_derived_filter_columns(false, async {
                SnapshotCache::with_prescore_filter_masks(false, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(24),
                        overlay_records.clone(),
                        &changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();
            let (hits_b, _) = SnapshotCache::with_derived_filter_columns(true, async {
                SnapshotCache::with_prescore_filter_masks(false, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(24),
                        overlay_records.clone(),
                        &changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();
            let (hits_c, _) = SnapshotCache::with_derived_filter_columns(true, async {
                SnapshotCache::with_prescore_filter_masks(true, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(24),
                        overlay_records.clone(),
                        &changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();

            assert_eq!(view.rerank_reads.load(Ordering::SeqCst), reads_after_cold);
            assert_eq!(hits_c, hits_cold);
            assert_eq!(hits_a, hits_b);
            assert_eq!(hits_b, hits_c);
            let got_keys: Vec<&str> = hits_c.iter().map(|h| h.key.as_str()).collect();
            assert_eq!(got_keys, vec!["doc-0001", "doc-0016", "doc-0020"]);

            // Unsupported column fallback (high-cardinality string & nested Array in metadata)
            // falls back cleanly on warm Path C with exact parity.
            for (unsup_filter, expected_keys) in [
                (
                    s3v_filter::Filter::Eq {
                        field: "unique_id".into(),
                        value: json!("u-0016"),
                    },
                    vec!["doc-0016"],
                ),
                (
                    s3v_filter::Filter::And {
                        filters: vec![
                            s3v_filter::Filter::Eq {
                                field: "tier".into(),
                                value: json!("gold"),
                            },
                            s3v_filter::Filter::Eq {
                                field: "nested".into(),
                                value: json!(1),
                            },
                        ],
                    },
                    vec!["doc-0004", "doc-0016", "doc-0020"],
                ),
            ] {
                let req_unsup = crate::CentroidQuery {
                    vector: &query_vec,
                    top_k: 4,
                    probes: 1,
                    filter: Some(&unsup_filter),
                };
                let (unsup_hits_b, _) = SnapshotCache::with_derived_filter_columns(true, async {
                    SnapshotCache::with_prescore_filter_masks(false, async {
                        super::compact_search::search_compact_pages(
                            &DummyStore,
                            &cache,
                            cpu.clone(),
                            &workspace,
                            &ckpt_key,
                            &view,
                            encoding,
                            &clusters,
                            req_unsup,
                            Some(24),
                            overlay_records.clone(),
                            &changed,
                        )
                        .await
                    })
                    .await
                })
                .await
                .unwrap();
                let (unsup_hits_c, _) = SnapshotCache::with_derived_filter_columns(true, async {
                    SnapshotCache::with_prescore_filter_masks(true, async {
                        super::compact_search::search_compact_pages(
                            &DummyStore,
                            &cache,
                            cpu.clone(),
                            &workspace,
                            &ckpt_key,
                            &view,
                            encoding,
                            &clusters,
                            req_unsup,
                            Some(24),
                            overlay_records.clone(),
                            &changed,
                        )
                        .await
                    })
                    .await
                })
                .await
                .unwrap();
                assert_eq!(unsup_hits_c, unsup_hits_b);
                let got_unsup: Vec<&str> = unsup_hits_c.iter().map(|h| h.key.as_str()).collect();
                assert_eq!(got_unsup, expected_keys);
            }
        }
    }

    // 2. Uncached zero-extra-GET fallback: when rerank page is NOT resident in RAM and no candidates
    //    survive (or rerank cache is empty), Path C never triggers a remote rerank GET for masking.
    //    Plus Probe-Budget Invariance & Corrupt Metadata fail-closed parity.
    {
        let encoding = Encoding::Int8;
        let metric = Metric::Euclidean;
        let schema = make_schema(metric);
        let ckpt_key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let center0 = vec![0.0_f64; dim];
        let center1 = vec![1.0_f64; dim];
        let center2 = vec![5.0_f64; dim];

        // Cluster 0: 4 rows, NONE match filter (all "silver")
        let docs0: Vec<VersionedDocument> = (0..4)
            .map(|i| VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key: format!("c0-{i:02}"),
                    vector: vec![0.1; dim],
                    metadata: BTreeMap::from([("tier".into(), json!("silver"))]),
                    text: None,
                },
            })
            .collect();
        // Cluster 1: 4 rows, ALL match filter ("gold")
        let docs1: Vec<VersionedDocument> = (0..4)
            .map(|i| VersionedDocument {
                sequence: (i + 10) as u64,
                document: Document {
                    key: format!("c1-{i:02}"),
                    vector: vec![1.0 + i as f32 * 0.01; dim],
                    metadata: BTreeMap::from([("tier".into(), json!("gold"))]),
                    text: None,
                },
            })
            .collect();
        // Cluster 2: 4 rows, ALL match filter ("gold"), closer to 0 if visited, but beyond probes=2!
        let docs2: Vec<VersionedDocument> = (0..4)
            .map(|i| VersionedDocument {
                sequence: (i + 20) as u64,
                document: Document {
                    key: format!("c2-{i:02}"),
                    vector: vec![0.05; dim],
                    metadata: BTreeMap::from([("tier".into(), json!("gold"))]),
                    text: None,
                },
            })
            .collect();

        let make_cluster = |name: &str, c: &[f64], _docs: &[VersionedDocument]| Cluster {
            center: c.to_vec(),
            pages: vec![obj(&format!("cand-{name}"))],
            encoding: Some(encoding),
            rerank_pages: vec![obj(&format!("rerank-{name}"))],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let c0 = make_cluster("0", &center0, &docs0);
        let c1 = make_cluster("1", &center1, &docs1);
        let c2 = make_cluster("2", &center2, &docs2);
        let encode_batch = |c: &[f64], docs: &[VersionedDocument]| {
            let payload = compact_candidates::encode_with_metric(
                encoding,
                metric,
                c,
                dim,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            Arc::new(PathCTestBatch {
                payload,
                encoding,
                dimension: dim,
                decoded: std::sync::OnceLock::new(),
                decode_plaintext: false,
            }) as Arc<dyn ProtectedCandidateBatch>
        };
        let view = PathCTestView {
            clusters: vec![c0.clone(), c1.clone(), c2.clone()],
            batches: HashMap::from([
                ("cand-0".into(), encode_batch(&center0, &docs0)),
                ("cand-1".into(), encode_batch(&center1, &docs1)),
                ("cand-2".into(), encode_batch(&center2, &docs2)),
            ]),
            rerank_pages: HashMap::from([
                ("rerank-0".into(), docs0.clone()),
                ("rerank-1".into(), docs1.clone()),
                ("rerank-2".into(), docs2.clone()),
            ]),
            rerank_reads: AtomicUsize::new(0),
        };
        let mut cache = SnapshotCache::new(
            16 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        cache.cache_packed_pages = true;
        // Pre-populate ONLY rerank-0 and rerank-1 in RAM; leave rerank-2 uncached!
        for (rref, rdocs) in [
            (&c0.rerank_pages[0], docs0.clone()),
            (&c1.rerank_pages[0], docs1.clone()),
        ] {
            let mut rpage = CachedRerankPage::from_validated_sorted_vec(rdocs, metric);
            let charge = rpage.resident_bytes_estimate();
            rpage.attach_derived_pool(
                Arc::clone(&cache.byte_pool),
                Some(Arc::clone(&cache.derived_filter_bytes)),
            );
            cache.compact_rerank_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(ckpt_key.clone()),
                    object: rref.clone(),
                },
                rpage,
                charge,
            );
        }

        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let query_vec = vec![0.0_f32; dim];
        let filter = s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: json!("gold"),
        };
        let request = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 2,
            probes: 2,
            filter: Some(&filter),
        };
        let clusters = [&c0, &c1, &c2];
        let empty_changed = BTreeSet::new();

        // With probes=2 and top_k=2, c0 (all masked out, populated) + c1 (4 matches) consume
        // both probes, so c2 is NEVER visited and rerank_reads remains 0!
        let (hits_b, _) = SnapshotCache::with_derived_filter_columns(true, async {
            SnapshotCache::with_prescore_filter_masks(false, async {
                super::compact_search::search_compact_pages(
                    &DummyStore,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &ckpt_key,
                    &view,
                    encoding,
                    &clusters,
                    request,
                    Some(8),
                    Records::new(),
                    &empty_changed,
                )
                .await
            })
            .await
        })
        .await
        .unwrap();
        let (hits_c, _) = SnapshotCache::with_derived_filter_columns(true, async {
            SnapshotCache::with_prescore_filter_masks(true, async {
                super::compact_search::search_compact_pages(
                    &DummyStore,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &ckpt_key,
                    &view,
                    encoding,
                    &clusters,
                    request,
                    Some(8),
                    Records::new(),
                    &empty_changed,
                )
                .await
            })
            .await
        })
        .await
        .unwrap();
        assert_eq!(hits_b, hits_c);
        assert_eq!(hits_c.len(), 2);
        assert!(hits_c.iter().all(|h| h.key.starts_with("c1-")));
        assert_eq!(view.rerank_reads.load(Ordering::SeqCst), 0);

        // When ALL rows of c0 are WAL-tombstoned (actually unpopulated), Path C expands to c2,
        // and because rerank-2 is uncached, Path C falls back without crashing (reads rerank-2 once).
        let all_c0_tombstoned = BTreeSet::from(["c0-00", "c0-01", "c0-02", "c0-03"]);
        let (hits_tomb_c, _) = SnapshotCache::with_derived_filter_columns(true, async {
            SnapshotCache::with_prescore_filter_masks(true, async {
                super::compact_search::search_compact_pages(
                    &DummyStore,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &ckpt_key,
                    &view,
                    encoding,
                    &clusters,
                    request,
                    Some(8),
                    Records::new(),
                    &all_c0_tombstoned,
                )
                .await
            })
            .await
        })
        .await
        .unwrap();
        assert!(hits_tomb_c.iter().all(|h| h.key.starts_with("c2-")));
        assert_eq!(view.rerank_reads.load(Ordering::SeqCst), 1);

        // Corrupt metadata JSON on resident CachedRerankPage fails closed on Path C.
        let mut corrupt_page = CachedRerankPage::from_validated_sorted_vec(docs0, metric);
        corrupt_page.corrupt_metadata_json_for_test(b"{corrupt");
        let corrupt_ref = obj("rerank-corrupt");
        let mut corrupt_c0 = c0.clone();
        corrupt_c0.rerank_pages = vec![corrupt_ref.clone()];
        let corrupt_charge = corrupt_page.resident_bytes_estimate();
        cache.compact_rerank_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_key.clone()),
                object: corrupt_ref,
            },
            corrupt_page,
            corrupt_charge,
        );
        let err = SnapshotCache::with_derived_filter_columns(true, async {
            SnapshotCache::with_prescore_filter_masks(true, async {
                super::compact_search::search_compact_pages(
                    &DummyStore,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &ckpt_key,
                    &view,
                    encoding,
                    &[&corrupt_c0],
                    request,
                    Some(8),
                    Records::new(),
                    &empty_changed,
                )
                .await
            })
            .await
        })
        .await;
        assert!(matches!(err, Err(crate::QueryError::Corrupt(_))));
    }
}

#[tokio::test]
async fn compact_search_path_c_preserves_path_b_expansion_budget_with_zero_match_cached_cluster() {
    use parking_lot::Mutex;
    use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
    use s3v_proto::model::FORMAT_VERSION;
    use serde_json::json;

    struct DummyStore;
    #[async_trait::async_trait]
    impl super::SnapshotRead for DummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            unreachable!()
        }
    }

    struct MixedCacheBatch {
        payload: bytes::Bytes,
        encoding: Encoding,
        dimension: usize,
        decoded: std::sync::OnceLock<compact_candidates::OwnedPage>,
        decode_plaintext: bool,
    }

    impl ProtectedCandidateBatch for MixedCacheBatch {
        fn frames(
            &self,
            single_member: usize,
        ) -> Result<Vec<(usize, super::ports::CandidateFrame<'_>)>> {
            if !self.decode_plaintext {
                let owned = self.decoded.get_or_init(|| {
                    compact_candidates::decode_owned(&self.payload, self.encoding, self.dimension)
                        .unwrap()
                });
                Ok(vec![(
                    single_member,
                    super::ports::CandidateFrame::from_decoded(owned),
                )])
            } else {
                Ok(vec![(
                    single_member,
                    super::ports::CandidateFrame::from_plaintext(&self.payload, self.encoding),
                )])
            }
        }
    }

    struct MixedCacheView {
        clusters: Vec<Cluster>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        rerank_pages: HashMap<String, Vec<VersionedDocument>>,
        posting_reads: Mutex<Vec<String>>,
        rerank_reads: Mutex<Vec<String>>,
    }

    impl MixedCacheView {
        fn reset_reads(&self) {
            self.posting_reads.lock().clear();
            self.rerank_reads.lock().clear();
        }
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for MixedCacheView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            0
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            self.clusters.first().and_then(|c| c.encoding)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            self.rerank_reads.lock().push(reference.key.clone());
            Ok(self.rerank_pages.get(&reference.key).cloned().unwrap())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_reads.lock().push(reference.key.clone());
            let docs = self.rerank_pages.get(&reference.key).cloned().unwrap();
            let reservation = workspace
                .select_records_with_payload(docs.len(), 32, true, false)
                .unwrap();
            let map: Records = docs
                .into_iter()
                .map(|d| (d.document.key.clone(), d))
                .collect();
            Ok(CompactPageRecords::new(map, reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            self.posting_reads.lock().push(reference.key.clone());
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    let obj = |key: &str| ObjectRef {
        key: key.to_owned(),
        sha256: format!(
            "{:064x}",
            key.bytes()
                .fold(1u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64))
        ),
        bytes: 256,
    };

    let dim = 32usize;
    let encoding = Encoding::Int8;
    let metric = Metric::Euclidean;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric,
    };
    let manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1000,
        object: obj("manifest"),
    };
    let ckpt_key = CheckpointKey::new(
        IndexId {
            tenant: "t-m1".into(),
            index: "i-m1".into(),
        },
        schema,
        manifest,
    );

    let center0 = vec![0.0_f64; dim];
    let center1 = vec![2.0_f64; dim];
    // c0: 4 populated rows, ALL fail filter ("silver")
    let docs0: Vec<VersionedDocument> = (0..4)
        .map(|i| VersionedDocument {
            sequence: (i + 1) as u64,
            document: Document {
                key: format!("c0-{i:02}"),
                vector: vec![0.1 + i as f32 * 0.01; dim],
                metadata: BTreeMap::from([("tier".into(), json!("silver"))]),
                text: None,
            },
        })
        .collect();
    // c1: 4 populated rows, ALL match filter ("gold")
    let docs1: Vec<VersionedDocument> = (0..4)
        .map(|i| VersionedDocument {
            sequence: (i + 10) as u64,
            document: Document {
                key: format!("c1-{i:02}"),
                vector: vec![2.0 + i as f32 * 0.01; dim],
                metadata: BTreeMap::from([("tier".into(), json!("gold"))]),
                text: None,
            },
        })
        .collect();

    let c0 = Cluster {
        center: center0.clone(),
        pages: vec![obj("cand-0")],
        encoding: Some(encoding),
        rerank_pages: vec![obj("rerank-0")],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let c1 = Cluster {
        center: center1.clone(),
        pages: vec![obj("cand-1")],
        encoding: Some(encoding),
        rerank_pages: vec![obj("rerank-1")],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let encode_batch = |c: &[f64], docs: &[VersionedDocument], decode_plaintext: bool| {
        let payload = compact_candidates::encode_with_metric(
            encoding,
            metric,
            c,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        Arc::new(MixedCacheBatch {
            payload,
            encoding,
            dimension: dim,
            decoded: std::sync::OnceLock::new(),
            decode_plaintext,
        }) as Arc<dyn ProtectedCandidateBatch>
    };

    let query_vec = vec![0.0_f32; dim];
    let filter = s3v_filter::Filter::Eq {
        field: "tier".into(),
        value: json!("gold"),
    };
    let clusters = [&c0, &c1];
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let cpu = Arc::new(Semaphore::new(2));

    let make_cache_with_c0_cached = |cache_cand0: bool| {
        let mut cache = SnapshotCache::new(
            16 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        cache.cache_packed_pages = true;
        let mut rpage = CachedRerankPage::from_validated_sorted_vec(docs0.clone(), metric);
        let charge = rpage.resident_bytes_estimate();
        rpage.attach_derived_pool(
            Arc::clone(&cache.byte_pool),
            Some(Arc::clone(&cache.derived_filter_bytes)),
        );
        cache.compact_rerank_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_key.clone()),
                object: c0.rerank_pages[0].clone(),
            },
            rpage,
            charge,
        );
        if cache_cand0 {
            let batch = encode_batch(&center0, &docs0, false);
            cache.compact_candidates.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(ckpt_key.clone()),
                    object: c0.pages[0].clone(),
                },
                super::read_cache::CachedCandidateBatch(batch),
                1024,
            );
        }
        cache
    };

    for decode_plaintext in [false, true] {
        let view = MixedCacheView {
            clusters: vec![c0.clone(), c1.clone()],
            batches: HashMap::from([
                (
                    "cand-0".into(),
                    encode_batch(&center0, &docs0, decode_plaintext),
                ),
                (
                    "cand-1".into(),
                    encode_batch(&center1, &docs1, decode_plaintext),
                ),
            ]),
            rerank_pages: HashMap::from([
                ("rerank-0".into(), docs0.clone()),
                ("rerank-1".into(), docs1.clone()),
            ]),
            posting_reads: Mutex::new(Vec::new()),
            rerank_reads: Mutex::new(Vec::new()),
        };

        struct ExpansionCase<'a> {
            top_k: usize,
            changed: &'a BTreeSet<&'a str>,
            cache_cand0: bool,
            expected_postings: &'a [&'a str],
            expected_reranks: &'a [&'a str],
            expected_hits: usize,
        }

        let empty_changed: BTreeSet<&str> = BTreeSet::new();
        let one_tombstoned = BTreeSet::from(["c0-00"]);

        let cases = [
            // Codex counterexample: probes=1, top_k=1 -> c0 has 4 unchanged zero-match rows -> stop at c0 (0 GETs on c1)
            ExpansionCase {
                top_k: 1,
                changed: &empty_changed,
                cache_cand0: false,
                expected_postings: &["cand-0"],
                expected_reranks: &[],
                expected_hits: 0,
            },
            ExpansionCase {
                top_k: 1,
                changed: &empty_changed,
                cache_cand0: true,
                expected_postings: &[],
                expected_reranks: &[],
                expected_hits: 0,
            },
            // probes=1, top_k=2 -> c0 has 4 unchanged zero-match rows -> stop at c0 (0 GETs on c1)
            ExpansionCase {
                top_k: 2,
                changed: &empty_changed,
                cache_cand0: false,
                expected_postings: &["cand-0"],
                expected_reranks: &[],
                expected_hits: 0,
            },
            ExpansionCase {
                top_k: 2,
                changed: &empty_changed,
                cache_cand0: true,
                expected_postings: &[],
                expected_reranks: &[],
                expected_hits: 0,
            },
            // probes=1, top_k=5 -> c0 has only 4 rows < top_k -> BOTH B and C expand to c1
            ExpansionCase {
                top_k: 5,
                changed: &empty_changed,
                cache_cand0: false,
                expected_postings: &["cand-0", "cand-1"],
                expected_reranks: &["rerank-1"],
                expected_hits: 4,
            },
            ExpansionCase {
                top_k: 5,
                changed: &empty_changed,
                cache_cand0: true,
                expected_postings: &["cand-1"],
                expected_reranks: &["rerank-1"],
                expected_hits: 4,
            },
            // WAL-changed (has_changed=true): 1 row of c0 tombstoned -> 3 unchanged rows remain.
            // top_k=2 stops at c0 (0 GETs on c1); top_k=4 expands to c1 for BOTH B and C.
            ExpansionCase {
                top_k: 2,
                changed: &one_tombstoned,
                cache_cand0: false,
                expected_postings: &["cand-0"],
                expected_reranks: &[],
                expected_hits: 0,
            },
            ExpansionCase {
                top_k: 4,
                changed: &one_tombstoned,
                cache_cand0: false,
                expected_postings: &["cand-0", "cand-1"],
                expected_reranks: &["rerank-1"],
                expected_hits: 4,
            },
        ];

        for case in &cases {
            let ExpansionCase {
                top_k,
                changed,
                cache_cand0,
                expected_postings,
                expected_reranks,
                expected_hits,
            } = *case;
            let request = crate::CentroidQuery {
                vector: &query_vec,
                top_k,
                probes: 1,
                filter: Some(&filter),
            };

            let cache_b = make_cache_with_c0_cached(cache_cand0);
            view.reset_reads();
            let (hits_b, _) = SnapshotCache::with_derived_filter_columns(true, async {
                SnapshotCache::with_prescore_filter_masks(false, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache_b,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(8),
                        Records::new(),
                        changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();
            let postings_b = view.posting_reads.lock().clone();
            let reranks_b = view.rerank_reads.lock().clone();

            let cache_c = make_cache_with_c0_cached(cache_cand0);
            view.reset_reads();
            let (hits_c, _) = SnapshotCache::with_derived_filter_columns(true, async {
                SnapshotCache::with_prescore_filter_masks(true, async {
                    super::compact_search::search_compact_pages(
                        &DummyStore,
                        &cache_c,
                        cpu.clone(),
                        &workspace,
                        &ckpt_key,
                        &view,
                        encoding,
                        &clusters,
                        request,
                        Some(8),
                        Records::new(),
                        changed,
                    )
                    .await
                })
                .await
            })
            .await
            .unwrap();
            let postings_c = view.posting_reads.lock().clone();
            let reranks_c = view.rerank_reads.lock().clone();

            assert_eq!(
                hits_c, hits_b,
                "decode_plaintext={decode_plaintext} top_k={top_k} cache_cand0={cache_cand0}"
            );
            assert_eq!(hits_c.len(), expected_hits);
            assert_eq!(
                postings_b, expected_postings,
                "Path B postings mismatch (decode_plaintext={decode_plaintext} top_k={top_k})"
            );
            assert_eq!(
                postings_c, postings_b,
                "Path C postings/probe mismatch vs Path B (decode_plaintext={decode_plaintext} top_k={top_k})"
            );
            assert_eq!(
                reranks_b, expected_reranks,
                "Path B reranks mismatch (decode_plaintext={decode_plaintext} top_k={top_k})"
            );
            assert_eq!(
                reranks_c, reranks_b,
                "Path C reranks mismatch vs Path B (decode_plaintext={decode_plaintext} top_k={top_k})"
            );
        }
    }
}

#[test]
#[ignore = "Wave 33 Path A vs Path B vs Path C pre-scoring mask selectivity benchmark"]
fn derived_filter_path_a_b_c_selectivity_benchmark() {
    use serde_json::json;

    let pages_count = 16usize;
    let rows_per_page = 512usize;
    let total_rows = pages_count * rows_per_page;
    let dim = 128usize;

    let make_pages = |clustered: bool| -> Vec<Vec<VersionedDocument>> {
        (0..pages_count)
            .map(|p| {
                (0..rows_per_page)
                    .map(|r| {
                        let global = p * rows_per_page + r;
                        // Assign buckets for exact 10%, 1%, 0.1%, 0.01% (1 row), 0% selectivity
                        let bucket = if clustered {
                            // Clustered: matching rows sit in early pages
                            global
                        } else {
                            // Scattered: strided across all pages
                            (global * 997) % total_rows
                        };
                        let mut meta = BTreeMap::new();
                        meta.insert("sel_10".into(), json!(bucket < total_rows / 10));
                        meta.insert("sel_1".into(), json!(bucket < total_rows / 100));
                        meta.insert("sel_0_1".into(), json!(bucket < (total_rows / 1000).max(1)));
                        meta.insert("sel_0_01".into(), json!(bucket == 0));
                        meta.insert("sel_0".into(), json!(false));
                        VersionedDocument {
                            sequence: (global + 1) as u64,
                            document: Document {
                                key: format!("bench-{global:06}"),
                                vector: (0..dim)
                                    .map(|d| (((global + d) % 37) as f32) * 0.03 + 0.1)
                                    .collect(),
                                metadata: meta,
                                text: None,
                            },
                        }
                    })
                    .collect()
            })
            .collect()
    };

    let query: Vec<f32> = (0..dim).map(|d| ((d % 13) as f32) * 0.05 + 0.1).collect();
    let cases: [(&str, Option<s3v_filter::Filter>); 6] = [
        ("unfiltered", None),
        (
            "10%",
            Some(s3v_filter::Filter::Eq {
                field: "sel_10".into(),
                value: json!(true),
            }),
        ),
        (
            "1%",
            Some(s3v_filter::Filter::Eq {
                field: "sel_1".into(),
                value: json!(true),
            }),
        ),
        (
            "0.1%",
            Some(s3v_filter::Filter::Eq {
                field: "sel_0_1".into(),
                value: json!(true),
            }),
        ),
        (
            "0.01%",
            Some(s3v_filter::Filter::Eq {
                field: "sel_0_01".into(),
                value: json!(true),
            }),
        ),
        (
            "0%",
            Some(s3v_filter::Filter::Eq {
                field: "sel_0".into(),
                value: json!(true),
            }),
        ),
    ];

    println!(
        "\n=== Wave 33 Path A vs Path B vs Path C Compact Benchmark ({pages_count} pages x {rows_per_page} rows, dim={dim}) ==="
    );
    println!(
        "{:<10} | {:<10} | {:>7} | {:>7} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7}",
        "Layout",
        "Select",
        "RowsA/B",
        "RowsC",
        "PathA us",
        "PathB us",
        "PathC us",
        "C vs A",
        "C vs B"
    );
    for (layout, clustered) in [("clustered", true), ("scattered", false)] {
        let pages = make_pages(clustered);
        for (label, filter) in &cases {
            if *label == "unfiltered" && !clustered {
                continue;
            }
            let report = SnapshotCache::benchmark_compact_prescore_path_abc(
                &pages,
                s3v_index::Encoding::RaBitQ,
                Metric::Cosine,
                &query,
                filter.as_ref(),
                10,
                128,
                30,
                64 * 1024 * 1024,
            )
            .unwrap();
            println!(
                "{:<10} | {:<10} | {:>7} | {:>7} | {:>8.1} | {:>8.1} | {:>8.1} | {:>6.2}x | {:>6.2}x",
                layout,
                label,
                report["approx_rows_scored_a"].as_u64().unwrap(),
                report["approx_rows_scored_c"].as_u64().unwrap(),
                report["warm_us_a"].as_f64().unwrap(),
                report["warm_us_b"].as_f64().unwrap(),
                report["warm_us_c"].as_f64().unwrap(),
                report["speedup_c_vs_a"].as_f64().unwrap(),
                report["speedup_c_vs_b"].as_f64().unwrap(),
            );
        }
    }
}

#[test]
fn borrowed_key_refs_match_owned_hash_and_key_equivalent() {
    use super::read_cache::{
        CheckpointKeyRef, CheckpointPagePartsRef, KeyEquivalent, WalKeyRef, cache_key_hash,
    };
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let base_index = IndexId {
        tenant: "tenant-a".into(),
        index: "idx-1".into(),
    };
    let base_schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Cosine,
    };
    let base_manifest_obj = ObjectRef {
        key: "checkpoints/1/manifest.json".into(),
        sha256: "a".repeat(64),
        bytes: 4096,
    };
    let base_manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 7,
        indexed_through: 512,
        object: base_manifest_obj.clone(),
    };
    let base_page_obj = ObjectRef {
        key: "checkpoints/1/pages/page-000.bin".into(),
        sha256: "b".repeat(64),
        bytes: 65536,
    };
    let base_wal = WalRef {
        object: ObjectRef {
            key: "wal/000001.bin".into(),
            sha256: "c".repeat(64),
            bytes: 1024,
        },
        token: CommitToken {
            first_sequence: 513,
            last_sequence: 520,
        },
        request_id: "req-513".into(),
        digest: "d".repeat(64),
        slot: Some(11),
    };

    // 1. CheckpointKeyRef <-> CheckpointKey
    let owned_ckpt = CheckpointKey::new(
        base_index.clone(),
        base_schema.clone(),
        base_manifest.clone(),
    );
    let ckpt_ref = CheckpointKeyRef {
        index: &base_index,
        schema: &base_schema,
        manifest: &base_manifest,
    };
    assert_eq!(cache_key_hash(&owned_ckpt), cache_key_hash(&ckpt_ref));
    assert!(ckpt_ref.equivalent(&owned_ckpt));
    assert_eq!(
        KeyEquivalent::tenant(&ckpt_ref),
        KeyEquivalent::tenant(&owned_ckpt)
    );

    let ckpt_mismatches: [(&str, CheckpointKey); 11] = [
        ("tenant", {
            let mut k = owned_ckpt.clone();
            k.index.tenant = "tenant-b".into();
            k
        }),
        ("index", {
            let mut k = owned_ckpt.clone();
            k.index.index = "idx-2".into();
            k
        }),
        ("schema.version", {
            let mut k = owned_ckpt.clone();
            k.schema.version += 1;
            k
        }),
        ("schema.dimension", {
            let mut k = owned_ckpt.clone();
            k.schema.dimension += 1;
            k
        }),
        ("schema.metric", {
            let mut k = owned_ckpt.clone();
            k.schema.metric = Metric::Euclidean;
            k
        }),
        ("manifest.format_version", {
            let mut k = owned_ckpt.clone();
            k.manifest.format_version += 1;
            k
        }),
        ("manifest.generation", {
            let mut k = owned_ckpt.clone();
            k.manifest.generation += 1;
            k
        }),
        ("manifest.indexed_through", {
            let mut k = owned_ckpt.clone();
            k.manifest.indexed_through += 1;
            k
        }),
        ("manifest.object.key", {
            let mut k = owned_ckpt.clone();
            k.manifest.object.key = "checkpoints/2/manifest.json".into();
            k
        }),
        ("manifest.object.sha256", {
            let mut k = owned_ckpt.clone();
            k.manifest.object.sha256 = "f".repeat(64);
            k
        }),
        ("manifest.object.bytes", {
            let mut k = owned_ckpt.clone();
            k.manifest.object.bytes += 1;
            k
        }),
    ];
    for (case, mutated) in &ckpt_mismatches {
        assert!(
            !ckpt_ref.equivalent(mutated),
            "CheckpointKeyRef unexpectedly matched mismatch case '{case}'"
        );
    }

    // 2. CheckpointPagePartsRef <-> CheckpointPageKey
    let owned_page = CheckpointPageKey {
        checkpoint: Arc::new(owned_ckpt.clone()),
        object: base_page_obj.clone(),
    };
    let page_parts_ref = CheckpointPagePartsRef {
        checkpoint: ckpt_ref,
        object: &base_page_obj,
    };
    assert_eq!(cache_key_hash(&owned_page), cache_key_hash(&page_parts_ref));
    assert!(page_parts_ref.equivalent(&owned_page));
    assert_eq!(
        KeyEquivalent::tenant(&page_parts_ref),
        KeyEquivalent::tenant(&owned_page)
    );

    let page_mismatches: [(&str, CheckpointPageKey); 8] = [
        (
            "checkpoint.tenant",
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_mismatches[0].1.clone()),
                object: base_page_obj.clone(),
            },
        ),
        (
            "checkpoint.index",
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_mismatches[1].1.clone()),
                object: base_page_obj.clone(),
            },
        ),
        (
            "checkpoint.schema.metric",
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_mismatches[4].1.clone()),
                object: base_page_obj.clone(),
            },
        ),
        (
            "checkpoint.manifest.generation",
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_mismatches[6].1.clone()),
                object: base_page_obj.clone(),
            },
        ),
        (
            "checkpoint.manifest.object.sha256",
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt_mismatches[9].1.clone()),
                object: base_page_obj.clone(),
            },
        ),
        ("object.key", {
            let mut k = owned_page.clone();
            k.object.key = "checkpoints/1/pages/page-001.bin".into();
            k
        }),
        ("object.sha256", {
            let mut k = owned_page.clone();
            k.object.sha256 = "e".repeat(64);
            k
        }),
        ("object.bytes", {
            let mut k = owned_page.clone();
            k.object.bytes += 1;
            k
        }),
    ];
    for (case, mutated) in &page_mismatches {
        assert!(
            !page_parts_ref.equivalent(mutated),
            "CheckpointPagePartsRef unexpectedly matched mismatch case '{case}'"
        );
    }

    // 3. WalKeyRef <-> WalKey
    let owned_wal = WalKey {
        index: base_index.clone(),
        schema: base_schema.clone(),
        reference: base_wal.clone(),
    };
    let wal_ref = WalKeyRef {
        index: &base_index,
        schema: &base_schema,
        reference: &base_wal,
    };
    assert_eq!(cache_key_hash(&owned_wal), cache_key_hash(&wal_ref));
    assert!(wal_ref.equivalent(&owned_wal));
    assert_eq!(
        KeyEquivalent::tenant(&wal_ref),
        KeyEquivalent::tenant(&owned_wal)
    );

    let wal_mismatches: [(&str, WalKey); 14] = [
        ("tenant", {
            let mut k = owned_wal.clone();
            k.index.tenant = "tenant-b".into();
            k
        }),
        ("index", {
            let mut k = owned_wal.clone();
            k.index.index = "idx-2".into();
            k
        }),
        ("schema.version", {
            let mut k = owned_wal.clone();
            k.schema.version += 1;
            k
        }),
        ("schema.dimension", {
            let mut k = owned_wal.clone();
            k.schema.dimension += 1;
            k
        }),
        ("schema.metric", {
            let mut k = owned_wal.clone();
            k.schema.metric = Metric::Euclidean;
            k
        }),
        ("reference.object.key", {
            let mut k = owned_wal.clone();
            k.reference.object.key = "wal/000002.bin".into();
            k
        }),
        ("reference.object.sha256", {
            let mut k = owned_wal.clone();
            k.reference.object.sha256 = "9".repeat(64);
            k
        }),
        ("reference.object.bytes", {
            let mut k = owned_wal.clone();
            k.reference.object.bytes += 1;
            k
        }),
        ("reference.token.first_sequence", {
            let mut k = owned_wal.clone();
            k.reference.token.first_sequence += 1;
            k
        }),
        ("reference.token.last_sequence", {
            let mut k = owned_wal.clone();
            k.reference.token.last_sequence += 1;
            k
        }),
        ("reference.request_id", {
            let mut k = owned_wal.clone();
            k.reference.request_id = "req-514".into();
            k
        }),
        ("reference.digest", {
            let mut k = owned_wal.clone();
            k.reference.digest = "1".repeat(64);
            k
        }),
        ("reference.slot.some_diff", {
            let mut k = owned_wal.clone();
            k.reference.slot = Some(12);
            k
        }),
        ("reference.slot.none", {
            let mut k = owned_wal.clone();
            k.reference.slot = None;
            k
        }),
    ];
    for (case, mutated) in &wal_mismatches {
        assert!(
            !wal_ref.equivalent(mutated),
            "WalKeyRef unexpectedly matched mismatch case '{case}'"
        );
    }
}

#[test]
fn read_cache_borrowed_peek_methods_preserve_clock_and_eviction_order() {
    use super::read_cache::{
        CheckpointKeyRef, CheckpointPagePartsRef, READ_CACHE_STRIPES, cache_key_hash,
    };
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let make_page_key = |tenant: &str, page_num: usize| -> CheckpointPageKey {
        let index = IndexId {
            tenant: tenant.into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(index, schema, manifest)),
            object: ObjectRef {
                key: format!("page-{page_num}"),
                sha256: format!("{page_num:016x}{:048x}", 0),
                bytes: 128 + page_num as u64,
            },
        }
    };

    let stripe_of = |key: &CheckpointPageKey| -> usize {
        (cache_key_hash(key) as usize) & (READ_CACHE_STRIPES - 1)
    };
    fn as_parts_ref(key: &CheckpointPageKey) -> CheckpointPagePartsRef<'_> {
        CheckpointPagePartsRef {
            checkpoint: CheckpointKeyRef {
                index: &key.checkpoint.index,
                schema: &key.checkpoint.schema,
                manifest: &key.checkpoint.manifest,
            },
            object: &key.object,
        }
    }

    // Pick 3 keys in the exact same stripe so CLOCK/LRU eviction competes deterministically.
    let target_stripe = 0usize;
    let same_stripe: Vec<CheckpointPageKey> = (0usize..)
        .map(|n| make_page_key("tenant-a", n))
        .filter(|k| stripe_of(k) == target_stripe)
        .take(3)
        .collect();
    let k0 = &same_stripe[0];
    let k1 = &same_stripe[1];
    let k2 = &same_stripe[2];
    let other_stripe_key = (0usize..)
        .map(|n| make_page_key("tenant-b", n))
        .find(|k| stripe_of(k) != target_stripe)
        .unwrap();
    let other_stripe = stripe_of(&other_stripe_key);

    // Budget = 200 (fits two 100-byte entries) across 64 stripes.
    let cache = std::sync::Arc::new(ReadCache::<CheckpointPageKey, usize>::with_capacity(
        200, 64,
    ));

    // Empty-stripe lock-free fast path: holding an exclusive write lock on an empty stripe
    // must not block `peek_exists_ref`, `peek_with_ref`, or `peek_ref`. Run the peek calls
    // on a worker thread with a bounded channel timeout and drop the write guard before
    // joining so a regression fails fast instead of deadlocking.
    {
        assert!(cache.stripes[other_stripe].is_empty_hint());
        let write_guard = cache.stripes[other_stripe]
            .try_write()
            .expect("empty stripe write lock");
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_cache = std::sync::Arc::clone(&cache);
        let worker_key = other_stripe_key.clone();
        let handle = std::thread::spawn(move || {
            let empty_ref = CheckpointPagePartsRef {
                checkpoint: CheckpointKeyRef {
                    index: &worker_key.checkpoint.index,
                    schema: &worker_key.checkpoint.schema,
                    manifest: &worker_key.checkpoint.manifest,
                },
                object: &worker_key.object,
            };
            let res = (
                worker_cache.peek_exists_ref(&empty_ref),
                worker_cache.peek_with_ref(&empty_ref, |v| *v),
                worker_cache.peek_ref(&empty_ref).map(|v| *v),
            );
            let _ = tx.send(res);
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(3));
        drop(write_guard);
        handle.join().expect("empty-stripe peek worker join");
        assert_eq!(
            result.expect(
                "empty-stripe borrowed peeks must not block while stripe write lock is held"
            ),
            (false, None, None)
        );
    }

    cache.remember(k0.clone(), 100, 100);
    cache.remember(k1.clone(), 200, 100);

    // Miss on populated stripe (k2 not inserted yet).
    let k2_ref = as_parts_ref(k2);
    assert!(!cache.peek_exists_ref(&k2_ref));
    assert!(cache.peek_with_ref(&k2_ref, |v| *v).is_none());
    assert!(cache.peek_ref(&k2_ref).is_none());

    // Hit checks via both borrowed and owned peek wrappers.
    let k0_ref = as_parts_ref(k0);
    for _ in 0..5 {
        assert!(cache.peek_exists_ref(&k0_ref));
        assert_eq!(cache.peek_with_ref(&k0_ref, |v| *v + 1), Some(101));
        assert_eq!(cache.peek_ref(&k0_ref).as_deref(), Some(&100));
        assert!(cache.peek(k0));
        assert_eq!(cache.peek_with(k0, |v| *v + 2), Some(102));
        assert_eq!(cache.peek_clone(k0).as_deref(), Some(&100));
    }

    // Peeks must leave k0 cold (freq == 0) and as the oldest LRU candidate.
    {
        let stripe = cache.stripes[target_stripe].read();
        let (f0, _) = stripe
            .entries
            .peek_hashed_with_freq(cache_key_hash(&k0_ref), &k0_ref)
            .expect("k0 resident");
        let (f1, _) = stripe
            .entries
            .peek_hashed_with_freq(cache_key_hash(k1), k1)
            .expect("k1 resident");
        assert_eq!(f0, 0, "peek must not increment CLOCK freq");
        assert_eq!(f1, 0);
        let (lru_freq, lru_entry) = stripe.entries.peek_lru_with_freq().unwrap();
        assert_eq!(lru_freq, 0);
        assert!(lru_entry.key() == k0);
    }

    // Inserting k2 when k0 and k1 are both cold evicts k0 (even though k0 was peeked 5x),
    // confirming peeks neither increment freq nor move k0 in LRU order.
    cache.remember(k2.clone(), 300, 100);
    assert!(!cache.peek_exists_ref(&k0_ref));
    assert!(cache.peek_exists_ref(&as_parts_ref(k1)));
    assert!(cache.peek_exists_ref(&k2_ref));

    // Also verify when k1 is warmed via get_ref (freq=1), peeking k2 does not promote k2:
    // inserting k0 back evicts cold k2 rather than warm k1.
    assert_eq!(cache.get_ref(&as_parts_ref(k1)).as_deref(), Some(&200));
    for _ in 0..4 {
        assert!(cache.peek_exists_ref(&k2_ref));
        assert_eq!(cache.peek_with_ref(&k2_ref, |v| *v), Some(300));
        assert_eq!(cache.peek_ref(&k2_ref).as_deref(), Some(&300));
    }
    cache.remember(k0.clone(), 101, 100);
    assert!(cache.peek_exists_ref(&k0_ref));
    assert!(cache.peek_exists_ref(&as_parts_ref(k1)));
    assert!(!cache.peek_exists_ref(&k2_ref));
}

#[test]
fn snapshot_cache_borrowed_residency_and_filter_empty_table_driven() {
    use s3v_filter::Filter;
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let id_a = IndexId {
        tenant: "tenant-a".into(),
        index: "shared-index".into(),
    };
    let id_b = IndexId {
        tenant: "tenant-b".into(),
        index: "shared-index".into(),
    };
    let manifest_obj = ObjectRef {
        key: "checkpoints/1/manifest".into(),
        sha256: "a".repeat(64),
        bytes: 128,
    };
    let manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 100,
        object: manifest_obj,
    };
    let page_hit = ObjectRef {
        key: "pages/000".into(),
        sha256: "b".repeat(64),
        bytes: 256,
    };
    let page_miss = ObjectRef {
        key: "pages/001".into(),
        sha256: "c".repeat(64),
        bytes: 256,
    };
    let wal_hit = wal_key(&id_a, &schema, 99);
    let wal_miss = wal_key(&id_a, &schema, 100);
    let wal_ahead = wal_key(&id_a, &schema, 101);

    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
    );
    let ckpt_a = CheckpointKey::new(id_a.clone(), schema.clone(), manifest.clone());
    cache.packed_manifests.remember(ckpt_a.clone(), None, 1024);
    cache.packed_pages.remember(
        CheckpointPageKey {
            checkpoint: Arc::new(ckpt_a.clone()),
            object: page_hit.clone(),
        },
        Records::new(),
        1024,
    );
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id_a.clone(),
        schema_version: FORMAT_VERSION,
        request_id: wal_hit.reference.request_id.clone(),
        mutations: Vec::new(),
    };
    cache.wal.remember(
        wal_hit.clone(),
        budget.retain(batch, 64).expect("retain wal batch"),
        1024,
    );
    cache.centroid_directories.remember(
        ckpt_a,
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: vec![(false, Some([0; 4])), (false, Some([0; 4]))],
            obj: page_hit.clone(),
        }),
        1024,
    );

    let base_snap = Snapshot {
        wal_floor: 100,
        schema: schema.clone(),
        cursor: 100,
        wal: Vec::new(),
        manifest: Some(manifest),
        slot_cut: None,
    };

    // 1. Table-driven packed_residency checks (note packed_manifests stores None -> false, Some -> true).
    struct ResidencyCase<'a> {
        name: &'a str,
        index: &'a IndexId,
        manifest_present: bool,
        packed_manifest_is_some: Option<bool>,
        wal_refs: Vec<WalRef>,
        expected: (bool, Vec<bool>),
    }
    let ckpt_b = CheckpointKey::new(
        id_b.clone(),
        schema.clone(),
        base_snap.manifest.clone().unwrap(),
    );
    let view_b: ProtectedView = Arc::new(TestSummaryView {
        packed: true,
        has_delta: Some(false),
        pages: Vec::new(),
        obj: page_hit.clone(),
    });
    cache.packed_manifests.remember(ckpt_b, Some(view_b), 1024);
    // Replace tenant-a's None manifest with Some for hit test while keeping a separate miss case without manifest.
    let residency_cases = [
        ResidencyCase {
            name: "tenant-a-none-manifest-mixed-wal",
            index: &id_a,
            manifest_present: true,
            packed_manifest_is_some: Some(false),
            wal_refs: vec![wal_hit.reference.clone(), wal_miss.reference.clone()],
            expected: (false, vec![true, false]),
        },
        ResidencyCase {
            name: "tenant-b-some-manifest-no-wal-leakage-from-a",
            index: &id_b,
            manifest_present: true,
            packed_manifest_is_some: Some(true),
            wal_refs: vec![wal_hit.reference.clone()],
            expected: (true, vec![false]),
        },
        ResidencyCase {
            name: "no-manifest-wal-only",
            index: &id_a,
            manifest_present: false,
            packed_manifest_is_some: None,
            wal_refs: vec![wal_hit.reference.clone()],
            expected: (false, vec![true]),
        },
    ];
    for case in residency_cases {
        let _ = case.packed_manifest_is_some;
        let mut snap = base_snap.clone();
        if !case.manifest_present {
            snap.manifest = None;
        }
        snap.wal = case.wal_refs;
        assert_eq!(
            cache.packed_residency(case.index, &snap),
            case.expected,
            "packed_residency case '{}'",
            case.name
        );
    }

    // 2. Table-driven packed_page_resident checks.
    struct PageResidentCase<'a> {
        name: &'a str,
        index: &'a IndexId,
        manifest_present: bool,
        object: ObjectRef,
        expected: bool,
    }
    let page_cases = [
        PageResidentCase {
            name: "tenant-a-hit",
            index: &id_a,
            manifest_present: true,
            object: page_hit.clone(),
            expected: true,
        },
        PageResidentCase {
            name: "tenant-a-miss",
            index: &id_a,
            manifest_present: true,
            object: page_miss,
            expected: false,
        },
        PageResidentCase {
            name: "tenant-a-bytes-mismatch",
            index: &id_a,
            manifest_present: true,
            object: ObjectRef {
                bytes: page_hit.bytes + 1,
                ..page_hit.clone()
            },
            expected: false,
        },
        PageResidentCase {
            name: "tenant-b-cross-tenant-isolation",
            index: &id_b,
            manifest_present: true,
            object: page_hit.clone(),
            expected: false,
        },
        PageResidentCase {
            name: "no-manifest",
            index: &id_a,
            manifest_present: false,
            object: page_hit,
            expected: false,
        },
    ];
    for case in page_cases {
        let mut snap = base_snap.clone();
        if !case.manifest_present {
            snap.manifest = None;
        }
        assert_eq!(
            cache.packed_page_resident(case.index, &snap, &case.object),
            case.expected,
            "packed_page_resident case '{}'",
            case.name
        );
    }

    // 3. Table-driven cached_shard_filter_definitely_empty_compiled checks.
    let filter_eq = Filter::Eq {
        field: "shard".into(),
        value: serde_json::json!(0),
    };
    let compiled_eq = s3v_format::checkpoint::CompiledPageFilter::compile(&filter_eq);
    let filter_true = Filter::And {
        filters: Vec::new(),
    };
    let compiled_true = s3v_format::checkpoint::CompiledPageFilter::compile(&filter_true);
    struct EmptyCompiledCase<'a> {
        name: &'a str,
        index: &'a IndexId,
        manifest_present: bool,
        cursor: u64,
        wal: Vec<WalRef>,
        filter: &'a Filter,
        compiled: &'a s3v_format::checkpoint::CompiledPageFilter,
        expected: bool,
    }
    let id_c = IndexId {
        tenant: "tenant-c".into(),
        index: "idx-c".into(),
    };
    let empty_cases = [
        EmptyCompiledCase {
            name: "tenant-a-cached-empty-hit",
            index: &id_a,
            manifest_present: true,
            cursor: 100,
            wal: Vec::new(),
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: true,
        },
        EmptyCompiledCase {
            name: "tenant-b-packed-manifest-empty-hit",
            index: &id_b,
            manifest_present: true,
            cursor: 100,
            wal: Vec::new(),
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: true,
        },
        EmptyCompiledCase {
            name: "tenant-a-pre-watermark-wal-still-empty",
            index: &id_a,
            manifest_present: true,
            cursor: 100,
            wal: vec![wal_miss.reference.clone()],
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: true,
        },
        EmptyCompiledCase {
            name: "tenant-a-wal-ahead-not-excluded",
            index: &id_a,
            manifest_present: true,
            cursor: 100,
            wal: vec![wal_ahead.reference],
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: false,
        },
        EmptyCompiledCase {
            name: "tenant-a-cursor-ahead-not-excluded",
            index: &id_a,
            manifest_present: true,
            cursor: 101,
            wal: Vec::new(),
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: false,
        },
        EmptyCompiledCase {
            name: "tenant-a-always-true-filter",
            index: &id_a,
            manifest_present: true,
            cursor: 100,
            wal: Vec::new(),
            filter: &filter_true,
            compiled: &compiled_true,
            expected: false,
        },
        EmptyCompiledCase {
            name: "tenant-a-no-manifest",
            index: &id_a,
            manifest_present: false,
            cursor: 100,
            wal: Vec::new(),
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: false,
        },
        EmptyCompiledCase {
            name: "tenant-c-cross-tenant-no-directory-leak",
            index: &id_c,
            manifest_present: true,
            cursor: 100,
            wal: Vec::new(),
            filter: &filter_eq,
            compiled: &compiled_eq,
            expected: false,
        },
    ];
    for case in empty_cases {
        let mut snap = base_snap.clone();
        snap.cursor = case.cursor;
        snap.wal = case.wal;
        if !case.manifest_present {
            snap.manifest = None;
        }
        assert_eq!(
            cache.cached_shard_filter_definitely_empty_compiled(
                case.index,
                &snap,
                case.compiled,
                case.filter,
            ),
            case.expected,
            "cached_shard_filter_definitely_empty_compiled case '{}'",
            case.name
        );
    }
}

#[test]
fn prehashed_lru_pop_warm_lru_with_clock_bounded_table_driven() {
    use super::read_cache::{CacheEntry, PrehashedLru, cache_key_hash};

    enum Case {
        Empty,
        AllCold,
        AllWarmSecondChanceOrder,
        MixedWarmAndCold,
        MaxChargeRejectsOversizedWarmVictim,
    }

    let charge = 128usize;
    let cases = [
        ("empty", Case::Empty),
        ("all_cold", Case::AllCold),
        ("all_warm_second_chance", Case::AllWarmSecondChanceOrder),
        ("mixed_warm_and_cold", Case::MixedWarmAndCold),
        (
            "max_charge_rejects_oversized",
            Case::MaxChargeRejectsOversizedWarmVictim,
        ),
    ];

    for (name, case) in cases {
        let mut lru = PrehashedLru::<usize, usize>::default();
        let mut seq = 1u64;
        match case {
            Case::Empty => {
                assert!(lru.peek_warm_lru_with_freq().is_none(), "{name}");
                assert!(
                    lru.pop_warm_lru_with_clock_bounded(None, |_| 0).is_none(),
                    "{name}"
                );
                assert_eq!(lru.len(), 0, "{name}");
                assert_eq!(lru.cold_len(), 0, "{name}");
            }
            Case::AllCold => {
                for key in 0..4usize {
                    let h = cache_key_hash(&key);
                    lru.put_hashed(
                        h,
                        CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
                    );
                    seq += 1;
                }
                assert_eq!(lru.len(), 4, "{name}");
                assert_eq!(lru.cold_len(), 4, "{name}");
                assert!(lru.peek_warm_lru_with_freq().is_none(), "{name}");
                assert!(
                    lru.pop_warm_lru_with_clock_bounded(None, |_| 0).is_none(),
                    "{name}"
                );
                assert_eq!(lru.len(), 4, "{name}");
                assert_eq!(lru.cold_len(), 4, "{name}");
            }
            Case::AllWarmSecondChanceOrder => {
                for key in 0..3usize {
                    let h = cache_key_hash(&key);
                    lru.put_hashed(
                        h,
                        CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
                    );
                    seq += 1;
                    // Promote to freq == 3.
                    for _ in 0..3 {
                        assert!(lru.get_mut_hashed(h, &key).is_some(), "{name}");
                    }
                }
                let (freq, peeked) = lru.peek_warm_lru_with_freq().expect("warm tail");
                assert_eq!(freq, 3, "{name}");
                assert_eq!(*peeked.key(), 0, "{name}");

                let mut second_chances = 0usize;
                let (popped_key, _) = lru
                    .pop_warm_lru_with_clock_bounded(None, |_| {
                        second_chances += 1;
                        seq += 1;
                        seq
                    })
                    .expect("evict warm victim");
                assert_eq!(*popped_key, 0, "{name}");
                // All 3 entries start at freq=3: two full sweeps across the 3 entries (6 rotations)
                // drop 0's freq 3 -> 2 -> 1 before removing it.
                assert_eq!(second_chances, 6, "{name}");
                assert_eq!(lru.len(), 2, "{name}");
                assert_eq!(lru.cold_len(), 0, "{name}");
            }
            Case::MixedWarmAndCold => {
                for key in 0..2usize {
                    let h = cache_key_hash(&key);
                    lru.put_hashed(
                        h,
                        CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
                    );
                    seq += 1;
                    for _ in 0..2 {
                        assert!(lru.get_mut_hashed(h, &key).is_some(), "{name}");
                    }
                }
                for key in 10..12usize {
                    let h = cache_key_hash(&key);
                    lru.put_hashed(
                        h,
                        CacheEntry::new(Arc::new(key), Arc::new(key), charge, seq),
                    );
                    seq += 1;
                }
                assert_eq!(lru.len(), 4, "{name}");
                assert_eq!(lru.cold_len(), 2, "{name}");
                let (popped_key, _) = lru
                    .pop_warm_lru_with_clock_bounded(None, |_| {
                        seq += 1;
                        seq
                    })
                    .expect("evict warm victim while sparing cold entries");
                assert_eq!(*popped_key, 0, "{name}");
                assert_eq!(lru.len(), 3, "{name}");
                assert_eq!(
                    lru.cold_len(),
                    2,
                    "cold entries must remain untouched: {name}"
                );
                assert!(lru.peek_hashed(cache_key_hash(&10usize), &10).is_some());
                assert!(lru.peek_hashed(cache_key_hash(&11usize), &11).is_some());
            }
            Case::MaxChargeRejectsOversizedWarmVictim => {
                let h = cache_key_hash(&7usize);
                lru.put_hashed(
                    h,
                    CacheEntry::new(Arc::new(7usize), Arc::new(7usize), 512, seq),
                );
                assert!(lru.get_mut_hashed(h, &7).is_some(), "{name}");
                assert!(
                    lru.pop_warm_lru_with_clock_bounded(Some(256), |_| 0)
                        .is_none(),
                    "{name}"
                );
                assert_eq!(lru.len(), 1, "{name}");
                assert_eq!(lru.cold_len(), 0, "{name}");
            }
        }
    }
}

#[test]
fn read_cache_cold_probation_prevents_working_set_self_eviction() {
    let capacity = 100usize;
    let entry_charge = 1024usize;
    let budget = capacity * entry_charge;
    let cache = ReadCache::<usize, usize>::with_capacity(budget, capacity);

    // Query 0: saturate cache with 100 hot entries (freq = 3).
    for key in 0..capacity {
        cache.remember(key, key, entry_charge);
        for _ in 0..3 {
            assert_eq!(cache.get(&key).as_deref(), Some(&key));
        }
    }
    assert_eq!(cache.len(), capacity);
    assert_eq!(cache.bytes(), budget);

    // Query 1: shift working set to 10 new keys (10% <= 12.5% cold probation quota).
    let new_keys = 1000..1010usize;
    for key in new_keys.clone() {
        cache.remember(key, key, entry_charge);
        assert!(cache.bytes() <= budget);
        assert_eq!(cache.len(), capacity);
    }

    // Query 2: all 10 new keys must survive probation to hit 10/10 and promote to warm.
    let mut hits_q2 = 0usize;
    for key in new_keys.clone() {
        if cache.get(&key).as_deref() == Some(&key) {
            hits_q2 += 1;
        }
    }
    assert_eq!(
        hits_q2, 10,
        "new working set must not self-evict on Query 2"
    );

    let hot_survivors_q2 = (0..capacity).filter(|k| cache.peek(k)).count();
    assert_eq!(hot_survivors_q2, 90);

    // Query 3: all 10 newly promoted entries must remain resident with zero new evictions.
    let mut hits_q3 = 0usize;
    for key in new_keys {
        if cache.get(&key).as_deref() == Some(&key) {
            hits_q3 += 1;
        }
    }
    assert_eq!(hits_q3, 10);
    assert_eq!(cache.len(), capacity);
    assert_eq!((0..capacity).filter(|k| cache.peek(k)).count(), 90);
}

#[test]
fn read_cache_scan_burst_above_probation_quota_preserves_hot_working_set() {
    let entry_charge = 1024usize;
    let hot_count = 80usize;
    let min_hot_survivors = 68usize; // >= 85% of 80 hot entries

    for (name, capacity) in [("exact_80_cap", 80usize), ("padded_100_cap", 100usize)] {
        let budget = capacity * entry_charge;
        let cache = ReadCache::<usize, usize>::with_capacity(budget, capacity);
        for key in 0..hot_count {
            cache.remember(key, key, entry_charge);
            for _ in 0..3 {
                assert_eq!(cache.get(&key).as_deref(), Some(&key), "{name}");
            }
        }
        // Stream 200 one-hit scan entries (> 12.5% probation quota).
        for scan_key in 10_000..10_200usize {
            cache.remember(scan_key, scan_key, entry_charge);
            assert!(cache.bytes() <= budget, "{name}");
        }
        let survivors = (0..hot_count).filter(|k| cache.peek(k)).count();
        assert!(
            survivors >= min_hot_survivors,
            "{name}: expected >= {min_hot_survivors}/80 hot entries to survive scan burst, got {survivors}"
        );
    }
}

#[test]
fn hierarchical_l1_partitions_metadata_tier_survives_compact_pressure() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_ckpt = |i: usize| {
        CheckpointKey::new(
            IndexId {
                tenant: "l1-meta-tenant".into(),
                index: format!("idx-{i:03}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: format!("{i:064x}"),
                    bytes: 128,
                },
            },
        )
    };
    let make_page_key = |i: usize, kind: &str| CheckpointPageKey {
        checkpoint: Arc::new(make_ckpt(i)),
        object: ObjectRef {
            key: format!("checkpoints/{i}/{kind}"),
            sha256: format!("{i:064x}"),
            bytes: 256,
        },
    };

    // Populate Metadata tier: 16 KiB centroid_directories + 8 KiB hierarchical_l1_partitions = 24 KiB.
    for i in 0..4usize {
        let ckpt = make_ckpt(i);
        let obj = ckpt.manifest.object.clone();
        cache.centroid_directories.remember(
            ckpt.clone(),
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
        cache.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            2048,
        );
    }
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);
    assert_eq!(cache.hierarchical_l1_partitions.bytes(), 8 * 1024);

    // Stream sustained Bulk (compact_candidates) + Rerank (compact_rerank_pages) churn.
    for i in 0..16usize {
        cache.compact_candidates.remember(
            make_page_key(i, "bulk-cand"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
        cache.compact_rerank_pages.remember(
            make_page_key(i, "rerank-page"),
            crate::snapshot::CachedRerankPage::from_records(Records::new()),
            4096,
        );
        assert!(cache.resident_bytes() <= budget);
    }
    assert_eq!(
        cache.hierarchical_l1_partitions.bytes(),
        8 * 1024,
        "Metadata L1 partitions must survive Bulk and Rerank pressure"
    );
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);

    // Extreme Bulk exhaustion (48 KiB = compact_candidates.budget) leaves only 16 KiB of the
    // 64 KiB budget, forcing Metadata (24 KiB) to trim cleanly down to <= 16 KiB.
    cache.compact_candidates.remember(
        make_page_key(999, "oversized-bulk-cand"),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        48 * 1024,
    );
    assert!(cache.resident_bytes() <= budget);
    assert!(
        cache.centroid_directories.bytes() + cache.hierarchical_l1_partitions.bytes() <= 16 * 1024,
        "Metadata must yield when Bulk needs budget exceeding Metadata headroom"
    );
}

#[test]
fn read_cache_batch_eviction_re_evaluates_probation_ratio_in_both_directions() {
    use super::read_cache::CacheEntry;

    // Direction A: start at exact 12.5% boundary in a single stripe (56 warm + 8 cold = 64).
    // Trimming 56 entries must maintain the probation ratio downward instead of leaving 8 cold + 0 warm.
    let single_stripe_cache = ReadCache::<usize, usize>::with_capacity(64 * 100, 64);
    for key in 0..56usize {
        let mut stripe0_key = key * 64 + 1_000;
        while (super::read_cache::cache_key_hash(&stripe0_key) & 63) != 0
            || single_stripe_cache.peek(&stripe0_key)
        {
            stripe0_key += 1;
        }
        single_stripe_cache.remember(stripe0_key, stripe0_key, 100);
        assert!(single_stripe_cache.get(&stripe0_key).is_some());
    }
    let mut cold_keys_a = Vec::new();
    let mut candidate = 100_000usize;
    while cold_keys_a.len() < 8 {
        if (super::read_cache::cache_key_hash(&candidate) & 63) == 0 {
            single_stripe_cache.remember(candidate, candidate, 100);
            cold_keys_a.push(candidate);
        }
        candidate += 1;
    }
    assert_eq!(single_stripe_cache.len(), 64);

    let mut evicted_a = Vec::new();
    let freed_a = single_stripe_cache.evict_across_stripes_for_test(
        56 * 100,
        None,
        usize::MAX,
        &mut evicted_a,
    );
    assert_eq!(freed_a, 56 * 100);
    assert_eq!(single_stripe_cache.len(), 8);
    let cold_left_a = cold_keys_a
        .iter()
        .filter(|k| single_stripe_cache.peek(k))
        .count();
    assert_eq!(
        cold_left_a, 1,
        "batch eviction must preserve the 1/8 cold probation reserve (left {cold_left_a}/8 cold)"
    );

    // Direction B: start above threshold (72 warm + 12 cold = 84) and evict 10 entries in one batch.
    // Dynamic probation drains 2 cold -> 3 warm -> 1 cold -> 4 warm across transitions, leaving
    // 9 cold entries out of 74 live (3 cold + 7 warm evicted).
    let cache_b = ReadCache::<usize, usize>::with_capacity(100 * 100, 100);
    for key in 0..72usize {
        cache_b.remember(key, key, 100);
        assert!(cache_b.get(&key).is_some());
    }
    for key in 1000..1012usize {
        cache_b.remember(key, key, 100);
    }
    assert_eq!(cache_b.len(), 84);
    let mut evicted_b: Vec<CacheEntry<usize, usize>> = Vec::new();
    let freed_b = cache_b.evict_across_stripes_for_test(10 * 100, None, usize::MAX, &mut evicted_b);
    assert_eq!(freed_b, 10 * 100);
    assert_eq!(cache_b.len(), 74);
    let cold_left_b = (1000..1012usize).filter(|k| cache_b.peek(k)).count();
    assert_eq!(
        cold_left_b, 9,
        "batch eviction must follow dynamic quota transitions back to 9/74 cold (left {cold_left_b}/12 cold)"
    );
}

#[test]
fn read_cache_capped_pool_eviction_finds_fitting_cold_victim_outside_preferred_batch() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    // 1560-byte pool -> 390-byte rerank floor (`1560 / 4`). Fill 391 bytes of rerank across 40
    // distinct stripes (`35` warm `10B` with `freq = 1` + `4` older cold `10B` + `1` newest cold
    // `1B` = 5/40 = 12.5% exact probation boundary, so `initial_protect_cold == true` and
    // cap-aware selection filters out all 39 oversized `10B` stripes to isolate the single
    // fitting `1B` cold stripe) and 1169 bytes of Bulk. Inserting 1 byte into Bulk must reclaim
    // only the 1-byte cold victim without Bulk spill and without demoting any oversized surviving
    // `freq = 1` warm entries to cold.
    let budget = 1_560usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "capped-spill-tenant".into(),
            index: "idx-000".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/0/manifest".into(),
                sha256: "0".repeat(64),
                bytes: 128,
            },
        },
    );
    let make_key = |label: &str| CheckpointPageKey {
        checkpoint: Arc::new(ckpt.clone()),
        object: ObjectRef {
            key: format!("checkpoints/0/rerank/{label}"),
            sha256: format!("{label:0<64}"),
            bytes: 64,
        },
    };
    let stripe_of = |k: &CheckpointPageKey| {
        (super::read_cache::cache_key_hash(k) as usize)
            & (super::read_cache::READ_CACHE_STRIPES - 1)
    };

    let mut used_stripes = std::collections::HashSet::new();
    let mut n = 0usize;
    let mut warm_keys = Vec::with_capacity(35);
    while warm_keys.len() < 35 {
        let key = make_key(&format!("w{n:04x}"));
        n += 1;
        if used_stripes.insert(stripe_of(&key)) {
            cache.compact_rerank_pages.remember(
                key.clone(),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                10,
            );
            assert!(cache.compact_rerank_pages.get(&key).is_some());
            warm_keys.push(key);
        }
    }
    let mut cold_ten_count = 0usize;
    while cold_ten_count < 4 {
        let key = make_key(&format!("c10-{n:04x}"));
        n += 1;
        if used_stripes.insert(stripe_of(&key)) {
            cache.compact_rerank_pages.remember(
                key,
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                10,
            );
            cold_ten_count += 1;
        }
    }
    let cold_key = loop {
        let key = make_key(&format!("c{n:04x}"));
        n += 1;
        if used_stripes.insert(stripe_of(&key)) {
            break key;
        }
    };
    cache.compact_rerank_pages.remember(
        cold_key.clone(),
        crate::snapshot::CachedRerankPage::from_records(Records::new()),
        1,
    );
    assert_eq!(cache.compact_rerank_pages.bytes(), 391);
    assert_eq!(cache.compact_rerank_pages.cold_len(), 5);

    let bulk_existing = make_key("bulk-1169");
    cache.compact_candidates.remember(
        bulk_existing.clone(),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        1_169,
    );
    assert_eq!(cache.resident_bytes(), budget);

    // Insert 1 byte into Bulk (`1170 == budget * 3 / 4`): Rerank surplus trimmer has hard_cap=1,
    // which filters out the 39 oversized `10B` stripes and reclaims the 40th stripe's 1-byte cold
    // victim without spilling into Bulk or demoting oversized warm entries.
    let bulk_one = make_key("bulk-1");
    cache.compact_candidates.remember(
        bulk_one.clone(),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        1,
    );
    assert_eq!(cache.compact_rerank_pages.bytes(), 390);
    assert!(!cache.compact_rerank_pages.peek(&cold_key));
    for warm_key in &warm_keys {
        assert!(cache.compact_rerank_pages.peek(warm_key));
    }
    assert_eq!(cache.compact_rerank_pages.cold_len(), 4);
    assert!(cache.compact_candidates.peek(&bulk_existing));
    assert!(cache.compact_candidates.peek(&bulk_one));
    assert_eq!(cache.compact_candidates.bytes(), 1_170);
    assert_eq!(cache.resident_bytes(), budget);
}

#[test]
fn compact_rerank_full_load_admission_tracks_pool_pressure_and_evictions() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let make_page_key =
        |tenant: &str, idx_num: usize, page: &str, schema: &IndexSchema| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num:03}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{idx_num}/manifest"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: format!("checkpoints/{idx_num}/l1-rerank/{page}"),
                sha256: format!("{idx_num:064x}"),
                bytes: 256,
            },
        };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    // Exact ceiling check on non-divisible budgets (`limit - limit / 4`):
    // - 1-byte empty pool (`threshold = 1 - 0 = 1`) must remain unpressured when empty (0 < 1)
    //   and promotes on Hit 2 (`compat` sparse read is 4_128 us, < 5_320 us on Hit 1).
    let tiny_empty = SnapshotCache::new_with_replay_cache(
        1,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    let tiny_key = make_page_key("t-tiny", 1, "p0", &schema);
    assert!(!tiny_empty.admit_compact_rerank_full_load(&tiny_key));
    assert!(tiny_empty.admit_compact_rerank_full_load(&tiny_key));

    // - 7-byte pool (`threshold = 7 - 1 = 6`, `rerank_floor = 7 / 4 = 1`):
    //   5 bytes (~71.4%) is unpressured (2nd hit promotes);
    //   1 byte in `compact_rerank_pages` (>= rerank_floor) + 5 bytes in `compact_candidates`
    //   = 6 bytes (~85.7%) activates pressured mode with displacement cost (3rd hit promotes).
    let pool_only_cache = SnapshotCache::new_with_replay_cache(
        7,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    pool_only_cache.compact_candidates.remember(
        make_page_key("t-fill", 1, "c5", &schema),
        CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
        5,
    );
    assert_eq!(pool_only_cache.resident_bytes(), 5);
    let odd_under = make_page_key("t-odd-u", 2, "p0", &schema);
    assert!(!pool_only_cache.admit_compact_rerank_full_load(&odd_under));
    assert!(pool_only_cache.admit_compact_rerank_full_load(&odd_under));

    pool_only_cache.compact_rerank_pages.remember(
        make_page_key("t-fill", 2, "r1", &schema),
        CachedRerankPage::from_records(Records::new()),
        1,
    );
    assert_eq!(pool_only_cache.resident_bytes(), 6);
    let odd_at = make_page_key("t-odd-a", 3, "p0", &schema);
    assert!(!pool_only_cache.admit_compact_rerank_full_load(&odd_at));
    assert!(!pool_only_cache.admit_compact_rerank_full_load(&odd_at));
    assert!(pool_only_cache.admit_compact_rerank_full_load(&odd_at));

    // Exact 64 KiB budget check + eviction reset paths:
    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        false,
    );

    // Unpressured pool (< 75% of 64 KiB): promotes on Hit 2 with compat sparse work.
    let unpressured_key = make_page_key("t-unpressured", 1, "p0", &schema);
    assert!(!cache.admit_compact_rerank_full_load(&unpressured_key));
    assert!(cache.admit_compact_rerank_full_load(&unpressured_key));

    // Pressure the pool to 48 KiB / 64 KiB (exactly 75%) with compact_rerank at rerank_floor (16 KiB).
    for i in 0..4usize {
        cache.compact_rerank_pages.remember(
            make_page_key("t-fill", 50 + i, "rerank", &schema),
            CachedRerankPage::from_records(Records::new()),
            4096,
        );
    }
    for i in 0..8usize {
        cache.compact_candidates.remember(
            make_page_key("t-fill", 100 + i, "cand", &schema),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
    }
    assert_eq!(cache.resident_bytes(), 48 * 1024);
    assert_eq!(
        cache
            .byte_pool
            .policy()
            .class_resident_bytes(crate::snapshot::cache_policy::CacheClass::CompactRerank),
        16 * 1024
    );

    // Pressured pool (>= 75%) with rerank >= rerank_floor: requires 3 hits to promote.
    let pressured_a = make_page_key("t-alpha", 2, "p0", &schema);
    assert!(!cache.admit_compact_rerank_full_load(&pressured_a));
    assert!(!cache.admit_compact_rerank_full_load(&pressured_a));
    assert!(cache.admit_compact_rerank_full_load(&pressured_a));

    // Eviction methods (evict_index / evict_tenant / evict_indexes) reset hit history.
    let k_idx = make_page_key("t-evict", 3, "p0", &schema);
    let k_ten = make_page_key("t-evict-ten", 4, "p0", &schema);
    let k_batch = make_page_key("t-evict-batch", 5, "p0", &schema);
    assert!(!cache.admit_compact_rerank_full_load(&k_idx));
    assert!(!cache.admit_compact_rerank_full_load(&k_ten));
    assert!(!cache.admit_compact_rerank_full_load(&k_batch));
    cache.evict_index(&k_idx.checkpoint.index);
    cache.evict_tenant("t-evict-ten");
    let batch_set: std::collections::HashSet<&IndexId> =
        [&k_batch.checkpoint.index].into_iter().collect();
    cache.evict_indexes(&batch_set);

    for k in [&k_idx, &k_ten, &k_batch] {
        assert!(
            !cache.admit_compact_rerank_full_load(k),
            "hit 1 after evict must not promote"
        );
        assert!(
            !cache.admit_compact_rerank_full_load(k),
            "hit 2 after evict must not promote"
        );
        assert!(
            cache.admit_compact_rerank_full_load(k),
            "hit 3 promotes after reset"
        );
    }
}

#[test]
#[ignore = "Batch 9 Track 2 borrowed-peek vs owned-clone microbenchmark"]
fn borrowed_peek_checkpoint_page_microbenchmark() {
    use super::read_cache::{CheckpointKeyRef, CheckpointPagePartsRef};
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;
    use std::hint::black_box;
    use std::time::Instant;

    const SHARDS: usize = 1024;
    const PAGES_PER_SHARD: usize = 256;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Cosine,
    };
    let cache = ReadCache::<CheckpointPageKey, usize>::with_capacity(
        SHARDS * PAGES_PER_SHARD * 64,
        SHARDS * PAGES_PER_SHARD,
    );

    let shards: Vec<(CheckpointKey, Vec<ObjectRef>)> = (0..SHARDS)
        .map(|s| {
            let ckpt = CheckpointKey::new(
                IndexId {
                    tenant: format!("tenant-{:04}", s % 16),
                    index: format!("shard-{s:04}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10_000,
                    object: ObjectRef {
                        key: format!("tenants/t/indexes/shard-{s:04}/checkpoints/1/manifest.json"),
                        sha256: format!("{s:016x}{:048x}", 0),
                        bytes: 4096,
                    },
                },
            );
            let pages: Vec<ObjectRef> = (0..PAGES_PER_SHARD)
                .map(|p| ObjectRef {
                    key: format!(
                        "tenants/t/indexes/shard-{s:04}/checkpoints/1/pages/page-{p:04}.bin"
                    ),
                    sha256: format!("{:016x}{:048x}", s * PAGES_PER_SHARD + p, 0),
                    bytes: 65_536,
                })
                .collect();
            for (p, obj) in pages.iter().enumerate() {
                // Populate half of pages so both hit and miss paths execute.
                if p % 2 == 0 {
                    cache.remember(
                        CheckpointPageKey {
                            checkpoint: Arc::new(ckpt.clone()),
                            object: obj.clone(),
                        },
                        p,
                        32,
                    );
                }
            }
            (ckpt, pages)
        })
        .collect();

    let total_ops = (SHARDS * PAGES_PER_SHARD) as f64;

    let start_owned = Instant::now();
    let mut owned_hits = 0usize;
    for (ckpt, pages) in &shards {
        for obj in pages {
            let owned = CheckpointPageKey {
                checkpoint: Arc::new(ckpt.clone()),
                object: obj.clone(),
            };
            if cache.peek(black_box(&owned)) {
                owned_hits += 1;
            }
        }
    }
    let owned_elapsed = start_owned.elapsed();

    let start_borrowed_page = Instant::now();
    let mut borrowed_page_hits = 0usize;
    for (ckpt, pages) in &shards {
        for obj in pages {
            let borrowed = CheckpointPageKeyRef {
                checkpoint: ckpt,
                object: obj,
            };
            if cache.peek_exists_ref(black_box(&borrowed)) {
                borrowed_page_hits += 1;
            }
        }
    }
    let borrowed_page_elapsed = start_borrowed_page.elapsed();

    let start_borrowed_parts = Instant::now();
    let mut borrowed_parts_hits = 0usize;
    for (ckpt, pages) in &shards {
        let ckpt_ref = CheckpointKeyRef {
            index: &ckpt.index,
            schema: &ckpt.schema,
            manifest: &ckpt.manifest,
        };
        for obj in pages {
            let borrowed = CheckpointPagePartsRef {
                checkpoint: ckpt_ref,
                object: obj,
            };
            if cache.peek_exists_ref(black_box(&borrowed)) {
                borrowed_parts_hits += 1;
            }
        }
    }
    let borrowed_parts_elapsed = start_borrowed_parts.elapsed();

    assert_eq!(owned_hits, borrowed_page_hits);
    assert_eq!(owned_hits, borrowed_parts_hits);
    let owned_ns = owned_elapsed.as_nanos() as f64 / total_ops;
    let borrowed_page_ns = borrowed_page_elapsed.as_nanos() as f64 / total_ops;
    let borrowed_parts_ns = borrowed_parts_elapsed.as_nanos() as f64 / total_ops;
    println!(
        "\n=== Borrowed Peek Microbenchmark ({SHARDS} shards x {PAGES_PER_SHARD} pages = {} ops, hits={owned_hits}) ===",
        SHARDS * PAGES_PER_SHARD
    );
    println!("owned clone + peek           : {owned_ns:.2} ns/op ({owned_elapsed:?})");
    println!(
        "CheckpointPageKeyRef peek    : {borrowed_page_ns:.2} ns/op ({borrowed_page_elapsed:?}, {:.2}x speedup)",
        owned_ns / borrowed_page_ns
    );
    println!(
        "CheckpointPagePartsRef peek  : {borrowed_parts_ns:.2} ns/op ({borrowed_parts_elapsed:?}, {:.2}x speedup)",
        owned_ns / borrowed_parts_ns
    );
}

#[test]
fn snapshot_cache_byte_pool_caps_metadata_tier_at_three_eighths_and_allows_metadata_only_fill() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_ckpt = |i: usize| {
        CheckpointKey::new(
            IndexId {
                tenant: "meta-ceiling-tenant".into(),
                index: format!("idx-{i:03}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: format!("{i:064x}"),
                    bytes: 128,
                },
            },
        )
    };
    let make_page_key = |i: usize, kind: &str| CheckpointPageKey {
        checkpoint: Arc::new(make_ckpt(i)),
        object: ObjectRef {
            key: format!("checkpoints/{i}/{kind}"),
            sha256: format!("{i:064x}"),
            bytes: 256,
        },
    };

    // Fill Bulk (24 KiB) + Rerank (16 KiB = protected floor) + Metadata (24 KiB = 37.5% ceiling).
    for i in 0..6usize {
        cache.compact_candidates.remember(
            make_page_key(i, "bulk-cand"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
    }
    for i in 0..4usize {
        cache.compact_rerank_pages.remember(
            make_page_key(i, "rerank-page"),
            crate::snapshot::CachedRerankPage::from_records(Records::new()),
            4096,
        );
    }
    for i in 0..4usize {
        let ckpt = make_ckpt(i);
        let obj = ckpt.manifest.object.clone();
        cache.centroid_directories.remember(
            ckpt.clone(),
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
        cache.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            2048,
        );
    }
    assert_eq!(cache.compact_candidates.bytes(), 24 * 1024);
    assert_eq!(cache.compact_rerank_pages.bytes(), 16 * 1024);
    assert_eq!(cache.centroid_directories.bytes(), 16 * 1024);
    assert_eq!(cache.hierarchical_l1_partitions.bytes(), 8 * 1024);
    assert_eq!(cache.resident_bytes(), budget);

    // Burst of Metadata inserts past 37.5% must evict cold Metadata rather than Bulk or Rerank.
    for i in 100..104usize {
        let ckpt = make_ckpt(i);
        let obj = ckpt.manifest.object.clone();
        cache.centroid_directories.remember(
            ckpt.clone(),
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
        cache.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            2048,
        );
        assert!(cache.resident_bytes() <= budget);
    }
    assert_eq!(
        cache.compact_candidates.bytes(),
        24 * 1024,
        "Metadata burst past 37.5% must not evict Bulk"
    );
    assert_eq!(
        cache.compact_rerank_pages.bytes(),
        16 * 1024,
        "Metadata burst past 37.5% must not evict Rerank"
    );
    assert!(
        cache.centroid_directories.bytes() + cache.hierarchical_l1_partitions.bytes() <= 24 * 1024,
        "Metadata aggregate must stay within 37.5% ceiling"
    );

    // Metadata-only pool fills cleanly up to budget / 4 without spurious rejections.
    let meta_only = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    for i in 0..8usize {
        let ckpt = make_ckpt(200 + i);
        let obj = ckpt.manifest.object.clone();
        meta_only.centroid_directories.remember(
            ckpt,
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            2048,
        );
    }
    assert_eq!(meta_only.centroid_directories.bytes(), budget / 4);
    for i in 0..8usize {
        assert!(
            meta_only.centroid_directories.peek(&make_ckpt(200 + i)),
            "Metadata-only pool must retain all entries up to budget / 4"
        );
    }

    // Heterogeneous sizes: full pool at exact 37.5% Metadata ceiling (4 KiB victims) receiving
    // 1 KiB Metadata inserts must evict one cold Metadata victim rather than spilling into Bulk/Rerank.
    let hetero = SnapshotCache::new_with_replay_cache(
        budget,
        Arc::new(NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    for i in 0..6usize {
        hetero.compact_candidates.remember(
            make_page_key(i, "hetero-bulk"),
            CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
            4096,
        );
    }
    for i in 0..4usize {
        hetero.compact_rerank_pages.remember(
            make_page_key(i, "hetero-rerank"),
            crate::snapshot::CachedRerankPage::from_records(Records::new()),
            4096,
        );
    }
    for i in 0..4usize {
        let ckpt = make_ckpt(300 + i);
        let obj = ckpt.manifest.object.clone();
        hetero.centroid_directories.remember(
            ckpt.clone(),
            Arc::new(TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj,
            }),
            4096,
        );
        hetero.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(ckpt),
                l0: 0,
            },
            HierarchicalL1Partition::new(0, Vec::new(), None, false),
            2048,
        );
    }
    assert_eq!(hetero.resident_bytes(), budget);
    for i in 0..8usize {
        hetero.hierarchical_l1_partitions.remember(
            HierarchicalPartitionKey {
                checkpoint: Arc::new(make_ckpt(400 + i)),
                l0: 1,
            },
            HierarchicalL1Partition::new(1, Vec::new(), None, false),
            1024,
        );
        assert!(hetero.resident_bytes() <= budget);
    }
    assert_eq!(
        hetero.compact_candidates.bytes(),
        24 * 1024,
        "1 KiB Metadata inserts against 4 KiB Metadata victims must not spill eviction into Bulk"
    );
    assert_eq!(
        hetero.compact_rerank_pages.bytes(),
        16 * 1024,
        "1 KiB Metadata inserts against 4 KiB Metadata victims must not spill eviction into Rerank"
    );
    assert!(
        hetero.centroid_directories.bytes() + hetero.hierarchical_l1_partitions.bytes()
            <= 24 * 1024,
        "Metadata aggregate must stay <= 37.5% ceiling after heterogeneous admissions"
    );
}

#[test]
fn cached_rerank_page_packs_lossless_f16_and_promotes_non_exact_to_f32() {
    use s3v_proto::{Document, Metric};

    let make_doc = |key: &str, seq: u64, vector: Vec<f32>| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector,
            metadata: BTreeMap::from([("k".into(), serde_json::json!(seq))]),
            text: Some(format!("text-{seq}")),
        },
    };

    // 1. All F16-exact coordinates pack as F16 with half the vector storage and bit-exact round-trip.
    let dim = 128usize;
    let f16_docs: Vec<VersionedDocument> = (0..16usize)
        .map(|row| {
            let mut vec = vec![0.5_f32; dim];
            vec[0] = (row as f32) * 0.25_f32;
            vec[1] = -1.25_f32;
            vec[2] = -0.0_f32;
            make_doc(&format!("f16-{row:02}"), (row + 1) as u64, vec)
        })
        .collect();
    let f16_page = CachedRerankPage::from_validated_sorted_vec(f16_docs.clone(), Metric::Cosine);
    assert!(f16_page.is_f16());
    let mut scratch = Vec::new();
    for (row, expected) in f16_docs.iter().enumerate() {
        assert!(f16_page.vector_f32_slice(row).is_none());
        scratch.clear();
        f16_page.append_vector_into(row, &mut scratch);
        let cow = f16_page.vector_cow_at(row);
        let materialized = f16_page.materialize_document_at(row).unwrap();
        let expected_bits: Vec<u32> = expected
            .document
            .vector
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            scratch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(
            cow.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(
            materialized
                .document
                .vector
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_bits
        );
        let expected_inv = 1.0 / crate::vector_l2_norm(&expected.document.vector);
        assert!((f16_page.inv_norm_at(row).unwrap() - expected_inv).abs() < 1e-12);
    }

    // Equivalent page with a single non-F16-exact coordinate (0.1_f32) promotes to F32.
    let mut f32_docs = f16_docs.clone();
    f32_docs[0].document.vector[3] = 0.1_f32;
    let f32_page = CachedRerankPage::from_validated_sorted_vec(f32_docs.clone(), Metric::Cosine);
    assert!(!f32_page.is_f16());
    assert_eq!(
        f32_page.resident_bytes_estimate() - f16_page.resident_bytes_estimate(),
        f16_docs.len() * dim * (std::mem::size_of::<f32>() - std::mem::size_of::<u16>())
    );

    // 2. Mid-page promotion (prefix F16-exact docs + mixed doc with F16 prefix + 0.1_f32 + trailing doc)
    // and variable-dim page promotion both preserve every coordinate bit-for-bit.
    let mixed_docs = vec![
        make_doc("m-0", 1, vec![1.0_f32, 2.0_f32, -0.5_f32, 4.0_f32]),
        make_doc("m-1", 2, vec![0.25_f32, -3.5_f32, 0.0_f32, 8.0_f32]),
        make_doc("m-2", 3, vec![1.5_f32, 0.1_f32, 0.2_f32, -0.3_f32]),
        make_doc("m-3", 4, vec![2.0_f32, 4.0_f32, 6.0_f32, 8.0_f32]),
    ];
    let mixed_page =
        CachedRerankPage::from_validated_sorted_vec(mixed_docs.clone(), Metric::Cosine);
    assert!(!mixed_page.is_f16());
    for (row, expected) in mixed_docs.iter().enumerate() {
        let slice = mixed_page
            .vector_f32_slice(row)
            .expect("promoted F32 page exposes borrowed slice");
        assert_eq!(
            slice.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
                .document
                .vector
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let materialized = mixed_page.materialize_document_at(row).unwrap();
        assert_eq!(
            materialized
                .document
                .vector
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .document
                .vector
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        let expected_inv = 1.0 / crate::vector_l2_norm(&expected.document.vector);
        assert!((mixed_page.inv_norm_at(row).unwrap() - expected_inv).abs() < 1e-12);
    }

    let ragged_mixed = vec![
        make_doc("r-0", 1, vec![1.0_f32, 2.0_f32]),
        make_doc("r-1", 2, vec![1.0_f32, 0.1_f32, 3.0_f32]),
        make_doc("r-2", 3, vec![4.0_f32]),
    ];
    let ragged_page = CachedRerankPage::from_sorted_vec(ragged_mixed.clone());
    assert!(!ragged_page.is_f16());
    for (row, expected) in ragged_mixed.iter().enumerate() {
        assert_eq!(
            ragged_page
                .materialize_document_at(row)
                .unwrap()
                .document
                .vector,
            expected.document.vector
        );
    }
}

#[test]
fn directory_pool_tier_survives_hierarchical_l1_churn_and_evicts_l1_first_near_ceiling() {
    use s3v_proto::Metric;
    use s3v_proto::model::FORMAT_VERSION;

    let budget = 64 * 1024usize;
    let meta_ceiling = super::read_cache::SharedSnapshotBytePool::meta_ceiling(budget);
    assert_eq!(meta_ceiling, 24 * 1024);

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_ckpt = |i: usize| {
        CheckpointKey::new(
            IndexId {
                tenant: "dir-tier-tenant".into(),
                index: format!("idx-{i:04}"),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{i}/manifest"),
                    sha256: format!("{i:064x}"),
                    bytes: 128,
                },
            },
        )
    };
    let make_page_key = |i: usize, kind: &str| CheckpointPageKey {
        checkpoint: Arc::new(make_ckpt(i)),
        object: ObjectRef {
            key: format!("checkpoints/{i}/{kind}"),
            sha256: format!("{i:064x}"),
            bytes: 256,
        },
    };
    let make_dir_view = |ckpt: &CheckpointKey| -> Arc<dyn ProtectedCheckpointView> {
        Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: ckpt.manifest.object.clone(),
        })
    };

    // Part 1: Table-driven heavy `hierarchical_l1_partitions` churn at pool limit.
    struct ChurnCase {
        name: &'static str,
        bulk_entries: usize,
        rerank_entries: usize,
        dir_entries: usize,
        manifest_entries: usize,
        initial_l1_entries: usize,
        churn_l1_entries: usize,
        churn_l1_charge: usize,
        expect_l1_admitted: bool,
    }
    let churn_cases = [
        ChurnCase {
            name: "l1_churn_at_ceiling_evicts_l1_and_preserves_directory",
            bulk_entries: 6,       // 24 KiB
            rerank_entries: 4,     // 16 KiB (protected floor)
            dir_entries: 2,        // 8 KiB
            manifest_entries: 2,   // 4 KiB
            initial_l1_entries: 6, // 12 KiB -> combined = 24 KiB
            churn_l1_entries: 12,
            churn_l1_charge: 2048,
            expect_l1_admitted: true,
        },
        ChurnCase {
            name: "l1_oversized_burst_above_remaining_ceiling_preserves_directory",
            bulk_entries: 6,       // 24 KiB
            rerank_entries: 4,     // 16 KiB
            dir_entries: 4,        // 16 KiB
            manifest_entries: 3,   // 6 KiB -> dir = 22 KiB
            initial_l1_entries: 1, // 2 KiB -> combined = 24 KiB
            churn_l1_entries: 6,
            churn_l1_charge: 4096, // dir(22K) + 4K = 26K > 24K ceiling
            expect_l1_admitted: false,
        },
    ];

    for case in &churn_cases {
        let cache = SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            true,
        );
        for i in 0..case.bulk_entries {
            cache.compact_candidates.remember(
                make_page_key(i, "bulk"),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                4096,
            );
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        for i in 0..case.rerank_entries {
            cache.compact_rerank_pages.remember(
                make_page_key(i, "rerank"),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                4096,
            );
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        let mut dir_keys = Vec::with_capacity(case.dir_entries);
        for i in 0..case.dir_entries {
            let ckpt = make_ckpt(100 + i);
            cache
                .centroid_directories
                .remember(ckpt.clone(), make_dir_view(&ckpt), 4096);
            dir_keys.push(ckpt);
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        let mut manifest_keys = Vec::with_capacity(case.manifest_entries);
        for i in 0..case.manifest_entries {
            let ckpt = make_ckpt(200 + i);
            cache.packed_manifests.remember(ckpt.clone(), None, 2048);
            manifest_keys.push(ckpt);
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        let mut initial_l1_keys = Vec::with_capacity(case.initial_l1_entries);
        for i in 0..case.initial_l1_entries {
            let l1_key = HierarchicalPartitionKey {
                checkpoint: Arc::new(make_ckpt(300 + i)),
                l0: 0,
            };
            cache.hierarchical_l1_partitions.remember(
                l1_key.clone(),
                HierarchicalL1Partition::new(0, Vec::new(), None, false),
                2048,
            );
            initial_l1_keys.push(l1_key);
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        assert_eq!(cache.byte_pool.used_bytes(), budget, "{}", case.name);

        let mut churn_keys = Vec::with_capacity(case.churn_l1_entries);
        for i in 0..case.churn_l1_entries {
            let l1_key = HierarchicalPartitionKey {
                checkpoint: Arc::new(make_ckpt(400 + i)),
                l0: 1,
            };
            cache.hierarchical_l1_partitions.remember(
                l1_key.clone(),
                HierarchicalL1Partition::new(1, Vec::new(), None, false),
                case.churn_l1_charge,
            );
            churn_keys.push(l1_key);
            assert!(
                cache.byte_pool.used_bytes() <= budget,
                "{}: byte_pool exceeded limit",
                case.name
            );
        }

        for k in &dir_keys {
            assert!(
                cache.centroid_directories.peek(k),
                "{}: centroid_directories entry lost during L1 churn",
                case.name
            );
        }
        for k in &manifest_keys {
            assert!(
                cache.packed_manifests.peek(k),
                "{}: packed_manifests entry lost during L1 churn",
                case.name
            );
        }
        assert_eq!(
            cache.compact_candidates.bytes(),
            case.bulk_entries * 4096,
            "{}: Bulk entries disturbed by L1 churn",
            case.name
        );
        assert_eq!(
            cache.compact_rerank_pages.bytes(),
            case.rerank_entries * 4096,
            "{}: Rerank entries disturbed by L1 churn",
            case.name
        );
        let retained_churn = churn_keys
            .iter()
            .filter(|k| cache.hierarchical_l1_partitions.peek(k))
            .count();
        if case.expect_l1_admitted {
            assert!(
                retained_churn > 0,
                "{}: expected recent L1 churn entries to replace cold L1 entries",
                case.name
            );
        } else {
            assert_eq!(
                retained_churn, 0,
                "{}: oversized L1 burst should be bypassed instead of evicting Directory/Bulk/Rerank",
                case.name
            );
            for k in &initial_l1_keys {
                assert!(
                    cache.hierarchical_l1_partitions.peek(k),
                    "{}: pre-existing L1 entry must survive rejected oversized L1 burst",
                    case.name
                );
            }
        }
    }

    // Part 2: Adaptive `hierarchical_l1_partitions` sub-budget grows above `budget / 6` when
    // Directory is smaller, then contracts cleanly under Bulk/Rerank pressure while keeping Directory 100%.
    {
        let cache = SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            true,
        );
        assert_eq!(cache.hierarchical_l1_partitions.budget, meta_ceiling);
        let dir_ckpt = make_ckpt(900);
        cache
            .centroid_directories
            .remember(dir_ckpt.clone(), make_dir_view(&dir_ckpt), 4096);
        let manifest_ckpt = make_ckpt(901);
        cache
            .packed_manifests
            .remember(manifest_ckpt.clone(), None, 2048);
        // L1 grows to 18 KiB (> budget / 6 = 10,922 B) using unused ceiling/pool space.
        for i in 0..9usize {
            cache.hierarchical_l1_partitions.remember(
                HierarchicalPartitionKey {
                    checkpoint: Arc::new(make_ckpt(910 + i)),
                    l0: 0,
                },
                HierarchicalL1Partition::new(0, Vec::new(), None, false),
                2048,
            );
            assert!(cache.byte_pool.used_bytes() <= budget);
        }
        assert_eq!(cache.hierarchical_l1_partitions.bytes(), 18 * 1024);

        // Now Bulk (24K) + Rerank (22K) push pool to limit, forcing L1 to yield before Directory.
        for i in 0..6usize {
            cache.compact_candidates.remember(
                make_page_key(950 + i, "bulk-grow"),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                4096,
            );
            assert!(cache.byte_pool.used_bytes() <= budget);
        }
        for i in 0..5usize {
            cache.compact_rerank_pages.remember(
                make_page_key(960 + i, "rerank-grow"),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                4096,
            );
            assert!(cache.byte_pool.used_bytes() <= budget);
        }
        assert!(cache.centroid_directories.peek(&dir_ckpt));
        assert!(cache.packed_manifests.peek(&manifest_ckpt));
        assert!(cache.byte_pool.used_bytes() <= budget);
    }

    // Part 3: Table-driven Directory admission (`centroid_directories` or `packed_manifests`) near
    // `meta_ceiling` evicts `hierarchical_l1_partitions` first and preserves existing `Directory` entries.
    #[derive(Clone, Copy)]
    enum DirTarget {
        CentroidDirectories,
        PackedManifests,
    }
    struct DirAdmitCase {
        name: &'static str,
        target: DirTarget,
        bulk_bytes: usize,
        rerank_bytes: usize,
        expected_rerank_bytes: usize,
        expected_l1_bytes: usize,
        dir_entries: usize,
        manifest_entries: usize,
        l1_entries: usize,
        new_charge: usize,
    }
    let admit_cases = [
        DirAdmitCase {
            name: "new_centroid_directory_at_ceiling_evicts_l1_first",
            target: DirTarget::CentroidDirectories,
            bulk_bytes: 24 * 1024,
            rerank_bytes: 16 * 1024,
            expected_rerank_bytes: 16 * 1024,
            expected_l1_bytes: 8 * 1024,
            dir_entries: 2,      // 8 KiB
            manifest_entries: 2, // 4 KiB
            l1_entries: 6,       // 12 KiB -> combined = 24 KiB
            new_charge: 4096,
        },
        DirAdmitCase {
            name: "new_packed_manifest_at_ceiling_evicts_l1_first",
            target: DirTarget::PackedManifests,
            bulk_bytes: 24 * 1024,
            rerank_bytes: 16 * 1024,
            expected_rerank_bytes: 16 * 1024,
            expected_l1_bytes: 8 * 1024,
            dir_entries: 2,      // 8 KiB
            manifest_entries: 2, // 4 KiB
            l1_entries: 6,       // 12 KiB -> combined = 24 KiB
            new_charge: 4096,
        },
        DirAdmitCase {
            name: "new_centroid_directory_near_ceiling_evicts_l1_first",
            target: DirTarget::CentroidDirectories,
            bulk_bytes: 24 * 1024,
            rerank_bytes: 18 * 1024,
            expected_rerank_bytes: 16 * 1024, // 2 KiB Rerank surplus trims after L1 trims to ceiling
            expected_l1_bytes: 10 * 1024,
            dir_entries: 2,      // 8 KiB
            manifest_entries: 1, // 2 KiB
            l1_entries: 6,       // 12 KiB -> combined = 22 KiB (near 24 KiB ceiling)
            new_charge: 4096,    // 22K + 4K = 26K > 24K ceiling -> L1 trims 2K, Rerank surplus 2K
        },
    ];

    for case in &admit_cases {
        let cache = SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            true,
        );
        for i in 0..(case.bulk_bytes / 2048) {
            cache.compact_candidates.remember(
                make_page_key(1000 + i, "bulk-admit"),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                2048,
            );
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        for i in 0..(case.rerank_bytes / 2048) {
            cache.compact_rerank_pages.remember(
                make_page_key(1100 + i, "rerank-admit"),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                2048,
            );
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        let mut existing_dirs = Vec::with_capacity(case.dir_entries);
        for i in 0..case.dir_entries {
            let ckpt = make_ckpt(1200 + i);
            cache
                .centroid_directories
                .remember(ckpt.clone(), make_dir_view(&ckpt), 4096);
            existing_dirs.push(ckpt);
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        let mut existing_manifests = Vec::with_capacity(case.manifest_entries);
        for i in 0..case.manifest_entries {
            let ckpt = make_ckpt(1300 + i);
            cache.packed_manifests.remember(ckpt.clone(), None, 2048);
            existing_manifests.push(ckpt);
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        for i in 0..case.l1_entries {
            cache.hierarchical_l1_partitions.remember(
                HierarchicalPartitionKey {
                    checkpoint: Arc::new(make_ckpt(1400 + i)),
                    l0: 0,
                },
                HierarchicalL1Partition::new(0, Vec::new(), None, false),
                2048,
            );
            assert!(cache.byte_pool.used_bytes() <= budget, "{}", case.name);
        }
        assert_eq!(cache.byte_pool.used_bytes(), budget, "{}", case.name);
        let l1_before = cache.hierarchical_l1_partitions.bytes();

        let new_ckpt = make_ckpt(1999);
        match case.target {
            DirTarget::CentroidDirectories => {
                cache.centroid_directories.remember(
                    new_ckpt.clone(),
                    make_dir_view(&new_ckpt),
                    case.new_charge,
                );
                assert!(
                    cache.centroid_directories.peek(&new_ckpt),
                    "{}: new centroid_directory must be admitted",
                    case.name
                );
            }
            DirTarget::PackedManifests => {
                cache
                    .packed_manifests
                    .remember(new_ckpt.clone(), None, case.new_charge);
                assert!(
                    cache.packed_manifests.peek(&new_ckpt),
                    "{}: new packed_manifest must be admitted",
                    case.name
                );
            }
        }

        assert!(
            cache.byte_pool.used_bytes() <= budget,
            "{}: byte_pool exceeded limit",
            case.name
        );
        assert_eq!(
            cache.hierarchical_l1_partitions.bytes(),
            case.expected_l1_bytes,
            "{}: unexpected L1 bytes after Directory admission (before={})",
            case.name,
            l1_before
        );
        for k in &existing_dirs {
            assert!(
                cache.centroid_directories.peek(k),
                "{}: existing centroid_directories entry evicted",
                case.name
            );
        }
        for k in &existing_manifests {
            assert!(
                cache.packed_manifests.peek(k),
                "{}: existing packed_manifests entry evicted",
                case.name
            );
        }
        assert_eq!(
            cache.compact_candidates.bytes(),
            case.bulk_bytes,
            "{}: Bulk unexpectedly evicted",
            case.name
        );
        assert_eq!(
            cache.compact_rerank_pages.bytes(),
            case.expected_rerank_bytes,
            "{}: Rerank bytes mismatch",
            case.name
        );
    }
}

#[test]
fn read_cache_live_pinned_key_and_table_bytes_track_evicted_caller_arcs() {
    use super::read_cache::{CacheKeyCharge, PrehashedLru};
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let empty_lru: PrehashedLru<CheckpointPageKey, Vec<u8>> = PrehashedLru::default();
    assert_eq!(empty_lru.allocated_bytes(), 0);

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let ckpt = Arc::new(CheckpointKey::new(
        IndexId {
            tenant: "tenant-live-accounting".into(),
            index: "index-live-accounting".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/1/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 256,
            },
        },
    ));
    let k1 = CheckpointPageKey {
        checkpoint: Arc::clone(&ckpt),
        object: ObjectRef {
            key: "checkpoints/1/page-1".into(),
            sha256: "1".repeat(64),
            bytes: 600,
        },
    };
    let k2 = CheckpointPageKey {
        checkpoint: Arc::clone(&ckpt),
        object: ObjectRef {
            key: "checkpoints/1/page-2".into(),
            sha256: "2".repeat(64),
            bytes: 600,
        },
    };

    let cache = ReadCache::<CheckpointPageKey, Vec<u8>>::with_capacity(1_024, 4);
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(cache.live_bytes(), 0);
    assert_eq!(cache.pinned_bytes(), 0);
    assert_eq!(cache.key_bytes(), 0);
    assert_eq!(cache.table_bytes(), 0);

    let held1 = cache.remember(k1.clone(), vec![1u8; 64], 600);
    assert_eq!(cache.resident_bytes(), 600);
    assert_eq!(cache.live_bytes(), 600);
    assert_eq!(cache.pinned_bytes(), 0);
    assert_eq!(
        cache.key_bytes(),
        size_of::<CheckpointPageKey>().saturating_add(k1.heap_bytes())
    );
    assert!(cache.table_bytes() > 0);

    // Inserting k2 evicts k1 from residency while caller still holds `held1`.
    let held2 = cache.remember(k2.clone(), vec![2u8; 64], 600);
    assert!(!cache.peek(&k1));
    assert!(cache.peek(&k2));
    assert_eq!(cache.resident_bytes(), 600);
    assert_eq!(cache.live_bytes(), 1_200);
    assert_eq!(cache.pinned_bytes(), 600);
    assert_eq!(
        cache.key_bytes(),
        size_of::<CheckpointPageKey>().saturating_add(k2.heap_bytes())
    );

    let held1_clone = held1.clone();
    drop(held1);
    assert_eq!(cache.live_bytes(), 1_200);
    assert_eq!(cache.pinned_bytes(), 600);

    drop(held1_clone);
    assert_eq!(cache.resident_bytes(), 600);
    assert_eq!(cache.live_bytes(), 600);
    assert_eq!(cache.pinned_bytes(), 0);

    let k3 = CheckpointPageKey {
        checkpoint: Arc::clone(&ckpt),
        object: ObjectRef {
            key: "checkpoints/1/page-3".into(),
            sha256: "3".repeat(64),
            bytes: 700,
        },
    };
    let held3 = cache.remember(k3.clone(), vec![3u8; 64], 700);
    assert!(!cache.peek(&k2));
    assert!(cache.peek(&k3));
    assert_eq!(cache.resident_bytes(), 700);
    assert_eq!(cache.live_bytes(), 1_300);
    assert_eq!(cache.pinned_bytes(), 600);
    drop(held2);
    assert_eq!(cache.live_bytes(), 700);
    assert_eq!(cache.pinned_bytes(), 0);

    assert_eq!(cache.evict_tenant("tenant-live-accounting"), 1);
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(cache.key_bytes(), 0);
    assert_eq!(cache.live_bytes(), 700);
    assert_eq!(cache.pinned_bytes(), 700);
    drop(held3);
    assert_eq!(cache.live_bytes(), 0);
    assert_eq!(cache.pinned_bytes(), 0);
}

#[test]
fn checkpoint_key_interner_deduplicates_live_keys_and_prunes_dead_weaks() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let make_key = |seq: u64| {
        CheckpointKey::new(
            IndexId {
                tenant: "tenant-intern".into(),
                index: "idx-intern".into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: seq,
                indexed_through: seq,
                object: ObjectRef {
                    key: format!("checkpoints/{seq}/manifest"),
                    sha256: format!("{seq:064x}"),
                    bytes: 128,
                },
            },
        )
    };

    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let k0 = make_key(0);
    let first = cache.intern_checkpoint_key(&k0);
    let second = cache.intern_checkpoint_key(&k0);
    assert!(Arc::ptr_eq(&first, &second));

    // Intern 70 temporary keys without holding strong references so cleanup triggers at len >= 64.
    for seq in 1..=70u64 {
        let _ephemeral = cache.intern_checkpoint_key(&make_key(seq));
    }
    let retained_count = cache.checkpoint_key_interner.len();
    assert!(
        retained_count < 64,
        "expected dead-weak cleanup to prune expired keys below 64, got {retained_count}"
    );
    let third = cache.intern_checkpoint_key(&k0);
    assert!(Arc::ptr_eq(&first, &third));

    // Verify SnapshotCacheStats reflects live, pinned, key, and table bytes across held evicted values.
    let page_key_a = CheckpointPageKey {
        checkpoint: Arc::clone(&first),
        object: ObjectRef {
            key: "checkpoints/0/p0".into(),
            sha256: "a".repeat(64),
            bytes: 4_000,
        },
    };
    let page_key_b = CheckpointPageKey {
        checkpoint: Arc::clone(&first),
        object: ObjectRef {
            key: "checkpoints/0/p1".into(),
            sha256: "b".repeat(64),
            bytes: 4_000,
        },
    };
    let charge = cache.packed_pages.budget * 3 / 4;
    assert!(charge > 0);
    let held = cache
        .packed_pages
        .remember(page_key_a, Records::new(), charge);
    let stats_hot = cache.stats();
    assert_eq!(stats_hot.total_bytes, charge);
    assert_eq!(stats_hot.live_bytes, charge);
    assert_eq!(stats_hot.pinned_bytes, 0);
    assert!(stats_hot.key_bytes > 0);
    assert!(stats_hot.table_bytes > 0);

    let _held_b = cache
        .packed_pages
        .remember(page_key_b, Records::new(), charge);
    let stats_pinned = cache.stats();
    assert_eq!(stats_pinned.total_bytes, charge);
    assert_eq!(stats_pinned.live_bytes, charge * 2);
    assert_eq!(stats_pinned.pinned_bytes, charge);

    drop(held);
    let stats_after_drop = cache.stats();
    assert_eq!(stats_after_drop.live_bytes, charge);
    assert_eq!(stats_after_drop.pinned_bytes, 0);
}

#[derive(Clone, Copy)]
enum TestFlightErrKind {
    Dependency,
    Corrupt,
    Capacity,
    Invalid,
}

fn make_test_flight_error(kind: TestFlightErrKind, msg: &str) -> Error {
    match kind {
        TestFlightErrKind::Dependency => Error::Dependency(msg.into()),
        TestFlightErrKind::Corrupt => Error::Corrupt(msg.into()),
        TestFlightErrKind::Capacity => Error::Capacity(msg.into()),
        TestFlightErrKind::Invalid => Error::Invalid(msg.into()),
    }
}

fn assert_test_flight_error(err: &Error, expected_kind: TestFlightErrKind, expected_msg: &str) {
    match (expected_kind, err) {
        (TestFlightErrKind::Dependency, Error::Dependency(msg))
        | (TestFlightErrKind::Corrupt, Error::Corrupt(msg))
        | (TestFlightErrKind::Capacity, Error::Capacity(msg))
        | (TestFlightErrKind::Invalid, Error::Invalid(msg)) => {
            assert_eq!(msg, expected_msg);
        }
        (_, other) => panic!("unexpected error variant for {expected_msg}: {other:?}"),
    }
}

#[tokio::test]
async fn coalesced_loads_share_exact_leader_errors_handle_cancellation_and_timeout_capacity() {
    use super::flights::CoalescedLoads;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    for (case_idx, (kind, msg)) in [
        (TestFlightErrKind::Dependency, "upstream timeout"),
        (TestFlightErrKind::Corrupt, "bad checksum"),
        (TestFlightErrKind::Capacity, "pool full"),
        (TestFlightErrKind::Invalid, "bad schema"),
    ]
    .into_iter()
    .enumerate()
    {
        let loads = CoalescedLoads::<u64, Arc<u64>>::new(8, Duration::from_secs(1));
        let init_calls = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let key = case_idx as u64;

        let mut leader = Box::pin(loads.get_or_init(key, || {}, {
            let init_calls = Arc::clone(&init_calls);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            async move {
                init_calls.fetch_add(1, Ordering::SeqCst);
                entered.notify_waiters();
                release.notified().await;
                Err(make_test_flight_error(kind, msg))
            }
        }));
        assert!(futures::poll!(&mut leader).is_pending());

        let mut waiters = Vec::new();
        for _ in 0..4 {
            let init_calls = Arc::clone(&init_calls);
            let mut fut = Box::pin(loads.get_or_init(key, || {}, async move {
                init_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(999))
            }));
            assert!(futures::poll!(&mut fut).is_pending());
            waiters.push(fut);
        }

        release.notify_waiters();
        let leader_err = leader.await.unwrap_err();
        assert_test_flight_error(&leader_err, kind, msg);
        for waiter in waiters {
            let waiter_err = waiter.await.unwrap_err();
            assert_test_flight_error(&waiter_err, kind, msg);
        }
        assert_eq!(init_calls.load(Ordering::SeqCst), 1);

        // Error is not permanently poisoned: a fresh call retries cleanly.
        let recovered = loads
            .get_or_init(key, || {}, async move { Ok(Arc::new(123)) })
            .await
            .unwrap();
        assert_eq!(*recovered, 123);
    }

    // Leader cancellation while waiter is waiting lets surviving waiter run initializer once.
    {
        let loads = CoalescedLoads::<u64, Arc<u64>>::new(4, Duration::from_secs(1));
        let entered = Arc::new(Notify::new());
        let gate = Arc::new(Notify::new());
        let mut leader = Box::pin(loads.get_or_init(7, || {}, {
            let entered = Arc::clone(&entered);
            let gate = Arc::clone(&gate);
            async move {
                entered.notify_waiters();
                gate.notified().await;
                Ok(Arc::new(1))
            }
        }));
        assert!(futures::poll!(&mut leader).is_pending());

        let mut survivor = Box::pin(loads.get_or_init(7, || {}, async { Ok(Arc::new(42)) }));
        assert!(futures::poll!(&mut survivor).is_pending());

        drop(leader);
        assert_eq!(*survivor.await.unwrap(), 42);
    }

    // Waiter timeout returns Error::Capacity and bumps SnapshotCache flight timeout counter.
    let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    cache
        .packed_manifest_loads
        .timeouts_handle()
        .fetch_add(2, Ordering::SeqCst);
    assert_eq!(cache.stats().hydration_flight_timeouts, 2);
}

struct FailingFactory {
    dependency_err: bool,
}

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for FailingFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)> {
        unreachable!()
    }
    async fn records(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, u64)> {
        if self.dependency_err {
            Err(Error::Dependency("s3 timeout".into()))
        } else {
            Err(Error::Capacity("s3 overloaded".into()))
        }
    }
    async fn keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &str,
        _: usize,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn open_view(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<ProtectedView> {
        unreachable!()
    }
}

struct EmptySnapshotRead;

#[async_trait::async_trait]
impl SnapshotRead for EmptySnapshotRead {
    async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
        Err(Error::Corrupt(format!("missing {}", reference.key)))
    }
}

#[tokio::test]
async fn cold_hydration_pressure_tracks_permits_bytes_waiters_and_cleanup() {
    use super::cache::ColdHydrationBudget;

    let budget = ColdHydrationBudget::with_test_limits(2, 2, 1_024, Duration::from_millis(40));
    let initial = budget.pressure();
    assert_eq!(initial.leader_headroom, 2);
    assert_eq!(initial.leader_limit, 2);
    assert_eq!(initial.metadata_headroom, 2);
    assert_eq!(initial.metadata_limit, 2);
    assert_eq!(initial.non_metadata_bytes_used, 0);
    assert_eq!(initial.non_metadata_bytes_limit, 768);
    assert_eq!(initial.total_bytes_used, 0);
    assert_eq!(initial.total_bytes_limit, 1_024);
    assert_eq!(initial.active_waiters, 0);

    // Held leader and metadata permits update lock-free counters independently.
    let l1 = budget.acquire_leader(300).await.unwrap();
    let m1 = budget.acquire_metadata(100).await.unwrap();
    let held = budget.pressure();
    assert_eq!(held.leader_headroom, 1);
    assert_eq!(held.metadata_headroom, 1);
    assert_eq!(held.non_metadata_bytes_used, 300);
    assert_eq!(held.total_bytes_used, 400);
    assert_eq!(held.active_waiters, 0);

    // Preserving waiter count across with_centroid_reads_limit keeps pressure coherent.
    let resized = budget.with_centroid_reads_limit(6);
    let resized_p = resized.pressure();
    assert_eq!(resized_p.leader_limit, 6);
    assert_eq!(resized_p.metadata_limit, 6);
    assert_eq!(resized_p.total_bytes_used, 400);
    assert_eq!(resized_p.non_metadata_bytes_used, 300);

    // (a) Contended waiters on leaders, metadata_reserve, and encoded_bytes increment active_waiters
    // and decrement cleanly upon release/acquisition. Poll pinned futures deterministically rather
    // than racing spawned tasks against the acquire timeout.
    let l2 = budget.acquire_leader(468).await.unwrap();
    let m2 = budget.acquire_metadata(100).await.unwrap();
    let full = budget.pressure();
    assert_eq!(full.leader_headroom, 0);
    assert_eq!(full.metadata_headroom, 0);
    assert_eq!(full.non_metadata_bytes_used, 768);
    assert_eq!(full.total_bytes_used, 968);

    {
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        let mut leader_waiter = Box::pin(budget.acquire_leader(10));
        let mut meta_waiter = Box::pin(budget.acquire_metadata(10));
        assert!(leader_waiter.as_mut().poll(&mut cx).is_pending());
        assert!(meta_waiter.as_mut().poll(&mut cx).is_pending());
        assert_eq!(budget.pressure().active_waiters, 2);
        drop((l2, m2));
        let acquired_l = leader_waiter.await.unwrap();
        let acquired_m = meta_waiter.await.unwrap();
        assert_eq!(budget.pressure().active_waiters, 0);
        drop((acquired_l, acquired_m));
    }

    // Byte-budget waiter increments active_waiters after acquiring the leader permit and clears on release.
    drop(l1);
    let l_full_bytes = budget.acquire_leader(768).await.unwrap();
    {
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        let mut byte_waiter = Box::pin(budget.acquire_leader(100));
        assert!(byte_waiter.as_mut().poll(&mut cx).is_pending());
        assert_eq!(budget.pressure().active_waiters, 1);
        assert_eq!(budget.pressure().leader_headroom, 0);
        drop(l_full_bytes);
        let byte_acquired = byte_waiter.await.unwrap();
        assert_eq!(budget.pressure().active_waiters, 0);
        drop(byte_acquired);
    }

    // (b) Timeout decrements active_waiters back to 0.
    let l1 = budget.acquire_leader(1).await.unwrap();
    let l_hold = budget.acquire_leader(1).await.unwrap();
    let timed_out = budget.acquire_leader(1).await;
    assert!(matches!(timed_out, Err(Error::Capacity(_))));
    assert_eq!(budget.pressure().active_waiters, 0);

    // (c) Dropping/cancelling a blocked waiter future decrements active_waiters back to 0.
    {
        let mut fut = Box::pin(budget.acquire_leader(1));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(budget.pressure().active_waiters, 1);
    }
    assert_eq!(budget.pressure().active_waiters, 0);

    // Same cancellation guarantee for metadata reserve and byte-budget waiters, plus byte timeout.
    let m_hold = budget.acquire_metadata(1).await.unwrap();
    {
        let mut fut = Box::pin(budget.acquire_metadata(1));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(budget.pressure().active_waiters, 1);
    }
    assert_eq!(budget.pressure().active_waiters, 0);
    drop((l_hold, m_hold, l1, m1));

    let l_byte_hold = budget.acquire_leader(768).await.unwrap();
    {
        let mut fut = Box::pin(budget.acquire_leader(1));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(budget.pressure().active_waiters, 1);
        assert_eq!(budget.pressure().leader_headroom, 0);
    }
    assert_eq!(budget.pressure().active_waiters, 0);
    let byte_timed_out = budget.acquire_leader(1).await;
    assert!(matches!(byte_timed_out, Err(Error::Capacity(_))));
    assert_eq!(budget.pressure().active_waiters, 0);
    drop(l_byte_hold);
    let final_p = budget.pressure();
    assert_eq!(final_p.leader_headroom, 2);
    assert_eq!(final_p.metadata_headroom, 2);
    assert_eq!(final_p.non_metadata_bytes_used, 0);
    assert_eq!(final_p.total_bytes_used, 0);
    assert_eq!(final_p.active_waiters, 0);
}

#[tokio::test]
async fn cold_hydration_budget_isolates_metadata_bounds_bytes_and_tracks_failures() {
    use super::cache::ColdHydrationBudget;
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let budget = ColdHydrationBudget::with_test_limits(2, 2, 1_024, Duration::from_millis(25));
    assert_eq!(budget.encoded_bytes.limit(), 1_024);
    assert_eq!(budget.encoded_bytes.metadata_reserve_bytes(), 256);
    assert_eq!(budget.encoded_bytes.non_metadata_limit(), 768);
    let odd_budget = ColdHydrationBudget::with_test_limits(1, 1, 5, Duration::from_millis(10));
    assert_eq!(odd_budget.encoded_bytes.metadata_reserve_bytes(), 2);
    assert_eq!(odd_budget.encoded_bytes.non_metadata_limit(), 3);

    // Saturate candidate leaders; metadata reserve must remain independently available.
    let _l1 = budget.acquire_leader(100).await.unwrap();
    let _l2 = budget.acquire_leader(100).await.unwrap();
    let leader_exhausted = budget.acquire_leader(100).await;
    assert!(matches!(leader_exhausted, Err(Error::Capacity(_))));

    let m1 = budget.acquire_metadata(100).await.unwrap();
    let m2 = budget.acquire_metadata(100).await.unwrap();
    let meta_exhausted = budget.acquire_metadata(100).await;
    assert!(matches!(meta_exhausted, Err(Error::Capacity(_))));
    drop((m1, m2));
    drop((_l1, _l2));
    assert_eq!(budget.encoded_bytes.used(), 0);
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 0);

    // Saturating 100% of non_metadata_limit bytes via acquire_leader still leaves
    // metadata_reserve_bytes exclusively available to acquire_metadata.
    let full_non_meta = budget.acquire_leader(768).await.unwrap();
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 768);
    assert_eq!(budget.encoded_bytes.used(), 768);
    let leader_byte_exhausted = budget.acquire_leader(1).await;
    assert!(matches!(leader_byte_exhausted, Err(Error::Capacity(_))));
    let meta_headroom_one = budget.acquire_metadata(1).await.unwrap();
    let meta_headroom_rest = budget.acquire_metadata(255).await.unwrap();
    assert_eq!(budget.encoded_bytes.used(), 1_024);
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 768);
    drop((meta_headroom_one, meta_headroom_rest, full_non_meta));
    assert_eq!(budget.encoded_bytes.used(), 0);
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 0);

    // Bounded encoded byte budget enforces capacity timeout and admits single oversized object cleanly.
    let b1 = budget.acquire_leader(600).await.unwrap();
    assert_eq!(budget.encoded_bytes.used(), 600);
    let b_exhausted = budget.acquire_leader(600).await;
    assert!(matches!(b_exhausted, Err(Error::Capacity(_))));
    drop(b1);
    assert_eq!(budget.encoded_bytes.used(), 0);

    let oversized_leader = budget.acquire_leader(4_096).await.unwrap();
    assert_eq!(budget.encoded_bytes.used(), 768);
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 768);
    drop(oversized_leader);
    assert_eq!(budget.encoded_bytes.used(), 0);

    let oversized_meta = budget.acquire_metadata(4_096).await.unwrap();
    assert_eq!(budget.encoded_bytes.used(), 1_024);
    assert_eq!(budget.encoded_bytes.non_metadata_used(), 0);
    drop(oversized_meta);
    assert_eq!(budget.encoded_bytes.used(), 0);

    // SnapshotCache records dependency vs capacity failures accurately in stats.
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t-err".into(),
            index: "idx-err".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1,
            object: ObjectRef {
                key: "checkpoints/1/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 256,
            },
        },
    );
    let blobs = EmptySnapshotRead;

    let dep_cache = SnapshotCache::new(
        64 * 1024,
        Arc::new(FailingFactory {
            dependency_err: true,
        }),
        Arc::new(UnitObserver),
    );
    assert!(matches!(
        dep_cache.load(&blobs, ckpt.clone()).await,
        Err(Error::Dependency(_))
    ));
    let dep_stats = dep_cache.stats();
    assert_eq!(dep_stats.hydration_dependency_failures, 1);
    assert_eq!(dep_stats.hydration_capacity_failures, 0);

    let cap_cache = SnapshotCache::new(
        64 * 1024,
        Arc::new(FailingFactory {
            dependency_err: false,
        }),
        Arc::new(UnitObserver),
    );
    assert!(matches!(
        cap_cache.load(&blobs, ckpt).await,
        Err(Error::Capacity(_))
    ));
    let cap_stats = cap_cache.stats();
    assert_eq!(cap_stats.hydration_capacity_failures, 1);
    assert_eq!(cap_stats.hydration_dependency_failures, 0);
}

#[derive(Debug)]
struct CustomBackendCapacityError(&'static str);

impl std::fmt::Display for CustomBackendCapacityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for CustomBackendCapacityError {}

#[derive(Debug)]
struct CustomBackendOtherError(&'static str);

impl std::fmt::Display for CustomBackendOtherError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for CustomBackendOtherError {}

fn is_custom_backend_capacity(err: &(dyn std::error::Error + Send + Sync + 'static)) -> bool {
    err.downcast_ref::<CustomBackendCapacityError>().is_some()
}

#[tokio::test]
async fn coalesced_loads_preserve_wrapped_backend_errors_and_classifier_telemetry() {
    use super::flights::CoalescedLoads;
    use s3v_format::layout::LayoutError;
    use s3v_proto::{Metric, model::FORMAT_VERSION};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    let loads = CoalescedLoads::<u64, Arc<u64>>::new(8, Duration::from_secs(1));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let init_calls = Arc::new(AtomicUsize::new(0));

    let mut leader = Box::pin(loads.get_or_init(11, || {}, {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        let init_calls = Arc::clone(&init_calls);
        async move {
            init_calls.fetch_add(1, Ordering::SeqCst);
            entered.notify_waiters();
            release.notified().await;
            Err(Error::backend(LayoutError::Capacity("layout busy".into())))
        }
    }));
    assert!(futures::poll!(&mut leader).is_pending());

    let mut waiters = Vec::new();
    for _ in 0..3 {
        let mut fut = Box::pin(loads.get_or_init(11, || {}, async {
            unreachable!("overlapping waiter must not execute init")
        }));
        assert!(futures::poll!(&mut fut).is_pending());
        waiters.push(fut);
    }

    release.notify_waiters();
    let leader_err = leader.await.unwrap_err();
    assert!(matches!(
        leader_err,
        Error::Backend(ref src)
            if matches!(
                src.downcast_ref::<LayoutError>(),
                Some(LayoutError::Capacity(msg)) if msg == "layout busy"
            )
    ));
    for waiter in waiters {
        let waiter_err = waiter.await.unwrap_err();
        assert!(matches!(
            waiter_err,
            Error::Backend(ref src)
                if matches!(
                    src.downcast_ref::<LayoutError>(),
                    Some(LayoutError::Capacity(msg)) if msg == "layout busy"
                )
        ));
    }
    assert_eq!(init_calls.load(Ordering::SeqCst), 1);

    let mut cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    cache.set_backend_capacity_classifier(is_custom_backend_capacity);

    let custom_cap: Result<()> = Err(Error::backend(CustomBackendCapacityError("custom 429")));
    assert!(cache.observe_hydration_result(custom_cap).is_err());
    let layout_cap: Result<()> = Err(Error::backend(LayoutError::Capacity("layout 429".into())));
    assert!(cache.observe_hydration_result(layout_cap).is_err());
    let other_dep: Result<()> = Err(Error::backend(CustomBackendOtherError("transient 503")));
    assert!(cache.observe_hydration_result(other_dep).is_err());

    let stats = cache.stats();
    assert_eq!(stats.hydration_capacity_failures, 2);
    assert_eq!(stats.hydration_s3_throttle_failures, 1);
    assert_eq!(stats.hydration_dependency_failures, 0);

    // Unused test helper type check.
    let _schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
}

struct ColdHydrationMeterView {
    obj: ObjectRef,
    l1_bytes: u64,
    delta_bytes: u64,
    dir_bytes: u64,
    entered: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    centroid_reads: std::sync::atomic::AtomicUsize,
    fail_centroid: bool,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for ColdHydrationMeterView {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        0
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        false
    }
    fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
        CanonicalPageIdentity {
            object: std::borrow::Cow::Borrowed(&self.obj),
            watermark: 1,
            first: "",
            last: "",
            bytes: 0,
            summary: None,
        }
    }
    fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
        None
    }
    fn hierarchical_l1_encoded_bytes(&self, l0: usize) -> Option<usize> {
        (l0 == 0).then_some(self.l1_bytes as usize)
    }
    fn delta_overlay_encoded_bytes(&self) -> usize {
        self.delta_bytes as usize
    }
    fn checkpoint_directory_objects_bytes(&self) -> usize {
        self.dir_bytes as usize
    }
    async fn with_centroid_coordinates(
        &self,
        _: SnapshotReadRef<'_>,
    ) -> Result<Option<ProtectedView>> {
        self.entered.notify_waiters();
        self.release.notified().await;
        Ok(None)
    }
    async fn load_hierarchical_l1_partition(
        &self,
        _: SnapshotReadRef<'_>,
        l0: usize,
    ) -> Result<Arc<HierarchicalL1Partition>> {
        self.entered.notify_waiters();
        self.release.notified().await;
        Ok(Arc::new(HierarchicalL1Partition::new(
            l0,
            Vec::new(),
            None,
            false,
        )))
    }
    async fn load_delta_overlay(
        &self,
        _: SnapshotReadRef<'_>,
    ) -> Result<(BTreeSet<String>, Records)> {
        self.entered.notify_waiters();
        self.release.notified().await;
        Ok((BTreeSet::new(), BTreeMap::new()))
    }
    async fn load_delta_overlay_for_keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &BTreeSet<&str>,
    ) -> Result<(BTreeSet<String>, Records)> {
        self.entered.notify_waiters();
        self.release.notified().await;
        Ok((BTreeSet::new(), BTreeMap::new()))
    }
    fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
        None
    }
    async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
        unreachable!()
    }
    async fn read_centroid_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_centroid_page_with_budget(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        self.centroid_reads
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.entered.notify_waiters();
        self.release.notified().await;
        if self.fail_centroid {
            return Err(Error::backend(CustomBackendCapacityError("centroid 429")));
        }
        Ok(CentroidPageData::from_records(Vec::new(), 128))
    }
    async fn read_rerank_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        unreachable!()
    }
    async fn read_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: usize,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: s3v_index::Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        unreachable!()
    }
}

#[tokio::test]
async fn cold_hydration_accounts_l1_delta_and_directory_object_bytes_without_deadlock() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t-cold".into(),
            index: "idx-cold".into(),
        },
        schema.clone(),
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1,
            object: ObjectRef {
                key: "checkpoints/1/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 256,
            },
        },
    );
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let view: ProtectedView = Arc::new(ColdHydrationMeterView {
        obj: ObjectRef {
            key: "checkpoints/1/page".into(),
            sha256: "b".repeat(64),
            bytes: 128,
        },
        l1_bytes: 512,
        delta_bytes: 384,
        dir_bytes: 1_024,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        centroid_reads: std::sync::atomic::AtomicUsize::new(0),
        fail_centroid: false,
    });
    let cache = SnapshotCache::new(128 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let blobs = EmptySnapshotRead;

    // 1. hierarchical_l1_partition reserves view.hierarchical_l1_encoded_bytes(0).
    let l1_fut = cache.hierarchical_l1_partition(&blobs, view.as_ref(), &ckpt, 0);
    let mut l1_fut = Box::pin(l1_fut);
    assert!(futures::poll!(&mut l1_fut).is_pending());
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 512);
    assert_eq!(cache.cold_hydration.encoded_bytes.non_metadata_used(), 0);
    release.notify_waiters();
    l1_fut.await.unwrap();
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 0);

    // 2. delta_overlay reserves view.delta_overlay_encoded_bytes().
    let delta_fut = cache.delta_overlay(&blobs, view.as_ref(), &ckpt);
    let mut delta_fut = Box::pin(delta_fut);
    assert!(futures::poll!(&mut delta_fut).is_pending());
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 384);
    assert_eq!(cache.cold_hydration.encoded_bytes.non_metadata_used(), 384);
    release.notify_waiters();
    delta_fut.await.unwrap();
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 0);

    // 3. delta_overlay_for_keys (uncached branch) also reserves delta_overlay_encoded_bytes().
    cache.evict_tenant("t-cold");
    let keys = BTreeSet::from(["k1"]);
    let delta_keys_fut = cache.delta_overlay_for_keys(&blobs, view.as_ref(), &ckpt, &keys);
    let mut delta_keys_fut = Box::pin(delta_keys_fut);
    assert!(futures::poll!(&mut delta_keys_fut).is_pending());
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 384);
    assert_eq!(cache.cold_hydration.encoded_bytes.non_metadata_used(), 384);
    release.notify_waiters();
    delta_keys_fut.await.unwrap();
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 0);

    // 4. centroid_directory_from_view(Some(view)) reserves checkpoint_directory_objects_bytes().
    let dir_fut = cache.centroid_directory_from_view_at_gen(
        &blobs,
        &ckpt,
        Some((Arc::clone(&view), cache.eviction_generation())),
    );
    let mut dir_fut = Box::pin(dir_fut);
    assert!(futures::poll!(&mut dir_fut).is_pending());
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 1_024);
    assert_eq!(cache.cold_hydration.encoded_bytes.non_metadata_used(), 0);
    release.notify_waiters();
    dir_fut.await.unwrap();
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 0);

    // 5. centroid_directory_from_view(None) reserves manifest bytes for open_canonical_view
    //    and then reserves checkpoint_directory_objects_bytes for with_centroid_coordinates.
    struct TwoPhaseFactory {
        canonical_entered: Arc<tokio::sync::Notify>,
        canonical_release: Arc<tokio::sync::Notify>,
        view: ProtectedView,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for TwoPhaseFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!("cold path should open canonical view first")
        }
        async fn open_canonical_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.canonical_entered.notify_waiters();
            self.canonical_release.notified().await;
            Ok(Arc::clone(&self.view))
        }
    }
    let canonical_entered = Arc::new(tokio::sync::Notify::new());
    let canonical_release = Arc::new(tokio::sync::Notify::new());
    let two_phase_cache = SnapshotCache::new(
        128 * 1024,
        Arc::new(TwoPhaseFactory {
            canonical_entered: Arc::clone(&canonical_entered),
            canonical_release: Arc::clone(&canonical_release),
            view: Arc::clone(&view),
        }),
        Arc::new(UnitObserver),
    );
    let mut cold_dir_fut =
        Box::pin(two_phase_cache.centroid_directory_from_view_at_gen(&blobs, &ckpt, None));
    assert!(futures::poll!(&mut cold_dir_fut).is_pending());
    assert_eq!(two_phase_cache.cold_hydration.encoded_bytes.used(), 256);
    assert_eq!(
        two_phase_cache
            .cold_hydration
            .encoded_bytes
            .non_metadata_used(),
        0
    );
    canonical_release.notify_waiters();
    assert!(futures::poll!(&mut cold_dir_fut).is_pending());
    assert_eq!(two_phase_cache.cold_hydration.encoded_bytes.used(), 1_024);
    assert_eq!(
        two_phase_cache
            .cold_hydration
            .encoded_bytes
            .non_metadata_used(),
        0
    );
    release.notify_waiters();
    cold_dir_fut.await.unwrap();
    assert_eq!(two_phase_cache.cold_hydration.encoded_bytes.used(), 0);

    // 6. open_canonical_view reads of external record_directory/centroid_directory chunks
    //    charge ColdByteBudget through BudgetedSnapshotRead during each chunk download.
    let manifest_chunk_obj = ObjectRef {
        key: "checkpoints/chunked/manifest".into(),
        sha256: "1".repeat(64),
        bytes: 128,
    };
    let rec_dir_chunk = ObjectRef {
        key: "checkpoints/chunked/record-dir/0".into(),
        sha256: "2".repeat(64),
        bytes: 400,
    };
    let cent_dir_chunk = ObjectRef {
        key: "checkpoints/chunked/centroid-dir/0".into(),
        sha256: "3".repeat(64),
        bytes: 500,
    };
    let chunk_ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t-chunk".into(),
            index: "idx-chunk".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: 2,
            object: manifest_chunk_obj.clone(),
        },
    );
    struct ChunkStore {
        rec_chunk: ObjectRef,
        cent_chunk: ObjectRef,
        gate_key: String,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }
    #[async_trait::async_trait]
    impl SnapshotRead for ChunkStore {
        async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
            if reference.key == self.gate_key {
                self.entered.notify_waiters();
                self.release.notified().await;
            }
            if reference.key == self.rec_chunk.key || reference.key == self.cent_chunk.key {
                return Ok(bytes::Bytes::from_static(b"chunk"));
            }
            Ok(bytes::Bytes::from_static(b"manifest"))
        }
    }
    struct ChunkReadingFactory {
        rec_chunk: ObjectRef,
        cent_chunk: ObjectRef,
        view: ProtectedView,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for ChunkReadingFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
        async fn open_canonical_view(
            &self,
            store: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            manifest: &ManifestRef,
        ) -> Result<ProtectedView> {
            let _ = store.get(&manifest.object).await?;
            let _ = store.get(&self.rec_chunk).await?;
            let _ = store.get(&self.cent_chunk).await?;
            Ok(Arc::clone(&self.view))
        }
    }
    let chunk_entered = Arc::new(tokio::sync::Notify::new());
    let chunk_release = Arc::new(tokio::sync::Notify::new());
    let zero_coords_release = Arc::new(tokio::sync::Notify::new());
    zero_coords_release.notify_one();
    let zero_coords_view: ProtectedView = Arc::new(ColdHydrationMeterView {
        obj: manifest_chunk_obj.clone(),
        l1_bytes: 0,
        delta_bytes: 0,
        dir_bytes: 0,
        entered: Arc::new(tokio::sync::Notify::new()),
        release: zero_coords_release,
        centroid_reads: std::sync::atomic::AtomicUsize::new(0),
        fail_centroid: false,
    });
    let chunk_cache = SnapshotCache::new(
        128 * 1024,
        Arc::new(ChunkReadingFactory {
            rec_chunk: rec_dir_chunk.clone(),
            cent_chunk: cent_dir_chunk.clone(),
            view: zero_coords_view,
        }),
        Arc::new(UnitObserver),
    );
    let chunk_store = ChunkStore {
        rec_chunk: rec_dir_chunk,
        cent_chunk: cent_dir_chunk.clone(),
        gate_key: cent_dir_chunk.key,
        entered: Arc::clone(&chunk_entered),
        release: Arc::clone(&chunk_release),
    };
    let mut chunk_fut =
        Box::pin(chunk_cache.centroid_directory_from_view_at_gen(&chunk_store, &chunk_ckpt, None));
    assert!(futures::poll!(&mut chunk_fut).is_pending());
    assert_eq!(chunk_cache.cold_hydration.encoded_bytes.used(), 500);
    assert_eq!(
        chunk_cache.cold_hydration.encoded_bytes.non_metadata_used(),
        0
    );
    chunk_release.notify_waiters();
    chunk_fut.await.unwrap();
    assert_eq!(chunk_cache.cold_hydration.encoded_bytes.used(), 0);

    // 7. When share_checkpoint_loads is disabled, packed_manifest, packed_record_manifest,
    //    canonical_view_for_planning, and packed_page still reserve ColdByteBudget.
    struct UnsharedFactory {
        rec_chunk: ObjectRef,
        view: ProtectedView,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for UnsharedFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
        async fn open_canonical_view(
            &self,
            store: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            manifest: &ManifestRef,
        ) -> Result<ProtectedView> {
            let _ = store.get(&manifest.object).await?;
            let _ = store.get(&self.rec_chunk).await?;
            Ok(Arc::clone(&self.view))
        }
        async fn open_record_view(
            &self,
            store: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            manifest: &ManifestRef,
        ) -> Result<ProtectedView> {
            let _ = store.get(&manifest.object).await?;
            let _ = store.get(&self.rec_chunk).await?;
            Ok(Arc::clone(&self.view))
        }
    }
    struct UnsharedPageView {
        obj: ObjectRef,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointView for UnsharedPageView {
        fn packed(&self) -> bool {
            false
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_key_bounds(&self, _: usize) -> (&str, &str) {
            ("a", "z")
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            false
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.obj),
                watermark: 1,
                first: "a",
                last: "z",
                bytes: self.obj.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn read_page(&self, store: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            let _ = store.get(&self.obj).await?;
            Ok(Records::new())
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }
    let unshared_entered = Arc::new(tokio::sync::Notify::new());
    let unshared_release = Arc::new(tokio::sync::Notify::new());
    let rec_only = ObjectRef {
        key: "checkpoints/unshared/record-dir/0".into(),
        sha256: "4".repeat(64),
        bytes: 333,
    };
    let page_only = ObjectRef {
        key: "checkpoints/unshared/page-0".into(),
        sha256: "5".repeat(64),
        bytes: 222,
    };
    let unshared_view: ProtectedView = Arc::new(UnsharedPageView {
        obj: page_only.clone(),
    });
    let unshared_cache = SnapshotCache::new(
        128 * 1024,
        Arc::new(UnsharedFactory {
            rec_chunk: rec_only.clone(),
            view: Arc::clone(&unshared_view),
        }),
        Arc::new(UnitObserver),
    );
    assert!(!unshared_cache.share_checkpoint_loads);
    assert!(!unshared_cache.cache_packed_pages);
    let unshared_chunk_store = ChunkStore {
        rec_chunk: rec_only.clone(),
        cent_chunk: page_only,
        gate_key: rec_only.key.clone(),
        entered: Arc::clone(&unshared_entered),
        release: Arc::clone(&unshared_release),
    };
    for phase in 0..3 {
        let mut fut = match phase {
            0 => Box::pin(async {
                unshared_cache
                    .packed_manifest(&unshared_chunk_store, chunk_ckpt.clone())
                    .await
                    .map(|_| ())
            }) as futures::future::BoxFuture<'_, Result<()>>,
            1 => Box::pin(async {
                unshared_cache
                    .packed_record_manifest(&unshared_chunk_store, chunk_ckpt.clone())
                    .await
                    .map(|_| ())
            }),
            _ => Box::pin(async {
                unshared_cache
                    .canonical_view_for_planning(&unshared_chunk_store, &chunk_ckpt)
                    .await
                    .map(|_| ())
            }),
        };
        let poll = futures::poll!(&mut fut);
        assert!(
            poll.is_pending(),
            "phase {phase} should be pending, got {poll:?}"
        );
        assert_eq!(unshared_cache.cold_hydration.encoded_bytes.used(), 333);
        unshared_release.notify_waiters();
        fut.await.unwrap();
        assert_eq!(unshared_cache.cold_hydration.encoded_bytes.used(), 0);
    }
    let page_gate_store = ChunkStore {
        rec_chunk: rec_only,
        cent_chunk: unshared_view.page_identity(0).object.into_owned(),
        gate_key: "checkpoints/unshared/page-0".into(),
        entered: Arc::clone(&unshared_entered),
        release: Arc::clone(&unshared_release),
    };
    let mut page_fut = Box::pin(unshared_cache.packed_page(
        &page_gate_store,
        &chunk_ckpt,
        unshared_view.as_ref(),
        0,
    ));
    assert!(futures::poll!(&mut page_fut).is_pending());
    assert_eq!(unshared_cache.cold_hydration.encoded_bytes.used(), 222);
    assert_eq!(
        unshared_cache
            .cold_hydration
            .encoded_bytes
            .non_metadata_used(),
        222
    );
    unshared_release.notify_waiters();
    page_fut.await.unwrap();
    assert_eq!(unshared_cache.cold_hydration.encoded_bytes.used(), 0);
}

#[tokio::test]
async fn centroid_page_coalesces_concurrent_cold_reads_and_shares_errors() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};
    use std::sync::atomic::Ordering;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let ckpt = CheckpointKey::new(
        IndexId {
            tenant: "t-cp".into(),
            index: "idx-cp".into(),
        },
        schema,
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1,
            object: ObjectRef {
                key: "checkpoints/1/manifest".into(),
                sha256: "c".repeat(64),
                bytes: 256,
            },
        },
    );
    let reference = ObjectRef {
        key: "checkpoints/1/centroid-page-0".into(),
        sha256: "d".repeat(64),
        bytes: 512,
    };

    // Success path: concurrent callers issue a single read and share the TrackedArc.
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let view = Arc::new(ColdHydrationMeterView {
        obj: reference.clone(),
        l1_bytes: 0,
        delta_bytes: 0,
        dir_bytes: 0,
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        centroid_reads: std::sync::atomic::AtomicUsize::new(0),
        fail_centroid: false,
    });
    let cache = SnapshotCache::new(128 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let blobs = EmptySnapshotRead;

    let mut f1 = Box::pin(cache.centroid_page(&blobs, view.as_ref(), &ckpt, reference.clone()));
    assert!(futures::poll!(&mut f1).is_pending());
    let mut f2 = Box::pin(cache.centroid_page(&blobs, view.as_ref(), &ckpt, reference.clone()));
    assert!(futures::poll!(&mut f2).is_pending());
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 512);
    release.notify_waiters();
    let (r1, r2) = tokio::join!(f1, f2);
    let p1 = r1.unwrap();
    let p2 = r2.unwrap();
    assert!(TrackedArc::ptr_eq(&p1, &p2));
    assert_eq!(view.centroid_reads.load(Ordering::SeqCst), 1);
    assert_eq!(cache.cold_hydration.encoded_bytes.used(), 0);

    // Error path: concurrent waiters share wrapped error and increment capacity telemetry once.
    let mut err_cache =
        SnapshotCache::new(128 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
    err_cache.set_backend_capacity_classifier(is_custom_backend_capacity);
    let err_view = Arc::new(ColdHydrationMeterView {
        obj: reference.clone(),
        l1_bytes: 0,
        delta_bytes: 0,
        dir_bytes: 0,
        entered: Arc::new(tokio::sync::Notify::new()),
        release: Arc::clone(&release),
        centroid_reads: std::sync::atomic::AtomicUsize::new(0),
        fail_centroid: true,
    });
    let mut e1 =
        Box::pin(err_cache.centroid_page(&blobs, err_view.as_ref(), &ckpt, reference.clone()));
    assert!(futures::poll!(&mut e1).is_pending());
    let mut e2 = Box::pin(err_cache.centroid_page(&blobs, err_view.as_ref(), &ckpt, reference));
    assert!(futures::poll!(&mut e2).is_pending());
    release.notify_waiters();
    let (res1, res2) = tokio::join!(e1, e2);
    let err1 = match res1 {
        Ok(_) => panic!("expected error"),
        Err(err) => err,
    };
    let err2 = match res2 {
        Ok(_) => panic!("expected error"),
        Err(err) => err,
    };
    assert!(matches!(
        err1,
        Error::Backend(ref src) if src.downcast_ref::<CustomBackendCapacityError>().is_some()
    ));
    assert!(matches!(
        err2,
        Error::Backend(ref src) if src.downcast_ref::<CustomBackendCapacityError>().is_some()
    ));
    assert_eq!(err_view.centroid_reads.load(Ordering::SeqCst), 1);
    assert_eq!(err_cache.stats().hydration_capacity_failures, 2);
}

struct StubRecordsAndViewFactory {
    obj: ObjectRef,
}

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for StubRecordsAndViewFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)> {
        unreachable!()
    }
    async fn records(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, u64)> {
        let mut records = Records::new();
        records.insert(
            "k".into(),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "k".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        );
        Ok((records, 256))
    }
    async fn keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &str,
        _: usize,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn open_view(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<ProtectedView> {
        Ok(Arc::new(TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: self.obj.clone(),
        }))
    }
}

#[tokio::test]
async fn public_tracked_arcs_and_interner_key_bytes_stay_accurate_across_eviction() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let make_ckpt = |tenant: &str, idx: &str, seq: u64| {
        CheckpointKey::new(
            IndexId {
                tenant: tenant.into(),
                index: idx.into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: seq,
                indexed_through: seq,
                object: ObjectRef {
                    key: format!("checkpoints/{seq}/manifest"),
                    sha256: format!("{seq:064x}"),
                    bytes: 256,
                },
            },
        )
    };
    let obj = ObjectRef {
        key: "checkpoints/1/page".into(),
        sha256: "e".repeat(64),
        bytes: 128,
    };
    let cache = SnapshotCache::new(
        256 * 1024,
        Arc::new(StubRecordsAndViewFactory { obj: obj.clone() }),
        Arc::new(UnitObserver),
    );
    let blobs = EmptySnapshotRead;

    let ckpt_a = make_ckpt("t-pinned", "idx-a", 1);
    let ckpt_b = make_ckpt("t-pinned", "idx-b", 2);

    let held_records = cache.load(&blobs, ckpt_a.clone()).await.unwrap();
    let held_dir = cache.centroid_directory(&blobs, &ckpt_a).await.unwrap();
    let interned = cache.intern_checkpoint_key(&ckpt_b);
    let page = cache.centroid_pages.remember(
        CheckpointPageKey {
            checkpoint: Arc::clone(&interned),
            object: obj,
        },
        CentroidPageData::from_records(Vec::new(), 64),
        512,
    );
    drop(interned);

    let before_evict = cache.stats();
    assert!(before_evict.total_bytes > 0);
    assert_eq!(before_evict.pinned_bytes, 0);
    assert!(cache.checkpoint_key_interner.key_bytes() > 0);
    assert!(before_evict.key_bytes >= cache.checkpoint_key_interner.key_bytes());

    // Evicting tenant drops resident bytes to 0 while held TrackedArcs remain pinned.
    assert!(cache.evict_tenant("t-pinned") >= 3);
    let while_held = cache.stats();
    assert_eq!(while_held.total_bytes, 0);
    assert_eq!(while_held.pinned_bytes, while_held.live_bytes);
    assert!(while_held.pinned_bytes > 0);
    assert_eq!(cache.checkpoint_key_interner.len(), 0);
    assert_eq!(cache.checkpoint_key_interner.key_bytes(), 0);

    // Dropping one TrackedArc and unwrap_or_clone on the other releases all pinned/live bytes.
    drop(held_dir);
    let after_dir_drop = cache.stats();
    assert!(after_dir_drop.pinned_bytes > 0);
    assert!(after_dir_drop.pinned_bytes < while_held.pinned_bytes);

    let owned_records = held_records.unwrap_or_clone();
    assert_eq!(owned_records.len(), 1);
    drop(page);
    let after_all_drop = cache.stats();
    assert_eq!(after_all_drop.live_bytes, 0);
    assert_eq!(after_all_drop.pinned_bytes, 0);
    assert_eq!(after_all_drop.key_bytes, 0);

    // Verify evict_index and evict_indexes also prune dead interner entries.
    let ckpt_c = make_ckpt("t-idx", "idx-c", 3);
    let ckpt_d = make_ckpt("t-idx", "idx-d", 4);
    let interned_c = cache.intern_checkpoint_key(&ckpt_c);
    let interned_d = cache.intern_checkpoint_key(&ckpt_d);
    let mut page_obj = ObjectRef {
        key: "checkpoints/3/page".into(),
        sha256: "f".repeat(64),
        bytes: 64,
    };
    cache.centroid_pages.remember(
        CheckpointPageKey {
            checkpoint: Arc::clone(&interned_c),
            object: page_obj.clone(),
        },
        CentroidPageData::from_records(Vec::new(), 64),
        512,
    );
    page_obj.key = "checkpoints/4/page".into();
    cache.centroid_pages.remember(
        CheckpointPageKey {
            checkpoint: Arc::clone(&interned_d),
            object: page_obj,
        },
        CentroidPageData::from_records(Vec::new(), 64),
        512,
    );
    drop((interned_c, interned_d));
    assert_eq!(cache.checkpoint_key_interner.len(), 2);

    assert_eq!(cache.evict_index(&ckpt_c.index), 1);
    assert_eq!(cache.checkpoint_key_interner.len(), 1);
    let id_set = std::collections::HashSet::from([&ckpt_d.index]);
    assert_eq!(cache.evict_indexes(&id_set), 1);
    assert_eq!(cache.checkpoint_key_interner.len(), 0);
    assert_eq!(cache.checkpoint_key_interner.key_bytes(), 0);
    assert_eq!(cache.stats().key_bytes, 0);
}

#[tokio::test]
async fn packed_page_and_empty_tail_materialization_retain_tracked_guards_across_eviction() {
    use s3v_proto::{Metric, model::FORMAT_VERSION};

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let mut page_records = Records::new();
    page_records.insert(
        "doc-1".into(),
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "doc-1".into(),
                vector: vec![1.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    );
    struct PackedPageFactory {
        page_obj: ObjectRef,
        records: Records,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for PackedPageFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            Ok((self.records.clone(), self.page_obj.bytes))
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            Ok(Arc::new(PackedPageTestView {
                obj: self.page_obj.clone(),
                records: self.records.clone(),
            }))
        }
    }
    struct PackedPageTestView {
        obj: ObjectRef,
        records: Records,
    }
    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PackedPageTestView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_key_bounds(&self, _: usize) -> (&str, &str) {
            ("doc-1", "doc-1")
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.obj),
                watermark: 1,
                first: "doc-1",
                last: "doc-1",
                bytes: self.obj.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            Ok(self.records.clone())
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    let page_obj = ObjectRef {
        key: "checkpoints/1/page-0".into(),
        sha256: "d".repeat(64),
        bytes: 256,
    };
    let manifest_ref = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1,
        object: ObjectRef {
            key: "checkpoints/1/manifest".into(),
            sha256: "c".repeat(64),
            bytes: 128,
        },
    };
    let id = IndexId {
        tenant: "t-retained".into(),
        index: "idx-retained".into(),
    };
    let ckpt = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref.clone());
    let factory = Arc::new(PackedPageFactory {
        page_obj: page_obj.clone(),
        records: page_records.clone(),
    });
    let mut cache = SnapshotCache::new(512 * 1024, factory.clone(), Arc::new(UnitObserver));
    cache.cache_packed_pages = true;
    let blobs = EmptySnapshotRead;
    let view = PackedPageTestView {
        obj: page_obj,
        records: page_records,
    };

    let held_page = cache.packed_page(&blobs, &ckpt, &view, 0).await.unwrap();
    let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let snapshot = Snapshot {
        schema,
        cursor: 1,
        wal_floor: 1,
        manifest: Some(manifest_ref),
        slot_cut: None,
        wal: Vec::new(),
    };
    let cpu = Arc::new(Semaphore::new(2));
    let (_, held_materialized) = materialize_vector_snapshot(
        &blobs,
        factory.as_ref(),
        &id,
        snapshot,
        cpu,
        Some(&cache),
        &wal_budget,
        None,
    )
    .await
    .unwrap();

    assert!(cache.evict_tenant("t-retained") >= 2);
    let evicted = cache.stats();
    assert_eq!(evicted.total_bytes, 0);
    assert!(evicted.pinned_bytes > 0);
    assert_eq!(evicted.pinned_bytes, evicted.live_bytes);

    drop(held_page);
    let after_page = cache.stats();
    assert!(after_page.pinned_bytes > 0);
    assert!(after_page.pinned_bytes < evicted.pinned_bytes);

    drop(held_materialized);
    let after_all = cache.stats();
    assert_eq!(after_all.pinned_bytes, 0);
    assert_eq!(after_all.live_bytes, 0);
}

#[cfg(test)]
mod posting_filter_cache_tests {
    use super::*;
    use bytes::Bytes;
    use s3v_format::{
        EnvelopeRangeDescriptor, PostingFilterClusterInput, PostingFilterEncodeOptions,
        PostingFilterIndex, PostingFilterRef, decode_posting_filter_index,
        encode_posting_filter_index,
    };
    use s3v_index::centroid_blocks::Cluster;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Barrier;

    struct PfCacheEmptyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for PfCacheEmptyFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
    }

    enum PfLoadBehavior {
        Index(Arc<PostingFilterIndex>),
        None,
        Corrupt,
    }

    struct PfCacheView {
        behavior: PfLoadBehavior,
        loads: Arc<AtomicUsize>,
        gate: Option<Arc<tokio::sync::Notify>>,
        entered: Option<Arc<Barrier>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PfCacheView {
        fn packed(&self) -> bool {
            false
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn load_posting_filters(
            &self,
            _: SnapshotReadRef<'_>,
            _: &HierarchicalL1Partition,
        ) -> Result<Option<Arc<PostingFilterIndex>>> {
            self.loads.fetch_add(1, Ordering::SeqCst);
            if let Some(entered) = &self.entered {
                entered.wait().await;
            }
            if let Some(gate) = &self.gate {
                gate.notified().await;
            }
            match &self.behavior {
                PfLoadBehavior::Index(idx) => Ok(Some(Arc::clone(idx))),
                PfLoadBehavior::None => Ok(None),
                PfLoadBehavior::Corrupt => {
                    Err(Error::Corrupt("corrupt posting filter payload".into()))
                }
            }
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    struct DescriptorRecordingRead {
        seen_descriptor: Arc<parking_lot::Mutex<Option<EnvelopeRangeDescriptor>>>,
    }

    #[async_trait::async_trait]
    impl SnapshotRead for DescriptorRecordingRead {
        async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
            Ok(Bytes::from_static(b"0123456789abcdef"))
        }
        async fn get_plaintext_ranges_with_descriptor(
            &self,
            _: &ObjectRef,
            descriptor: Option<&EnvelopeRangeDescriptor>,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            *self.seen_descriptor.lock() = descriptor.cloned();
            Ok(ranges
                .iter()
                .map(|r| Bytes::from(vec![b'x'; (r.end - r.start) as usize]))
                .collect())
        }
    }

    fn build_sample_posting_filter_index(
        l0: usize,
        row_count: usize,
    ) -> (Arc<PostingFilterIndex>, PostingFilterRef) {
        let mut docs = Vec::with_capacity(row_count);
        for i in 0..row_count {
            let mut meta = BTreeMap::new();
            meta.insert("tag".into(), serde_json::json!(format!("v-{}", i % 16)));
            meta.insert("score".into(), serde_json::json!(i as i64));
            docs.push(VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key: format!("doc-{l0}-{i:04}"),
                    vector: vec![1.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        let digest = [l0 as u8; 32];
        let encoded = encode_posting_filter_index(
            l0,
            500,
            digest,
            &[PostingFilterClusterInput {
                rows: &docs,
                posting_row_offsets: &[0],
            }],
            PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let decoded =
            Arc::new(decode_posting_filter_index(encoded.clone(), l0, 500, digest).unwrap());
        let filter_ref = PostingFilterRef {
            object: ObjectRef {
                key: format!("checkpoints/pf-cache/l1-filters/{l0}"),
                bytes: encoded.len() as u64,
                sha256: "f".repeat(64),
            },
            plaintext_bytes: encoded.len() as u32,
            row_count: row_count as u32,
            layout_sha256: digest,
        };
        (decoded, filter_ref)
    }

    fn pf_ckpt_key(tenant: &str, index: &str) -> CheckpointKey {
        CheckpointKey {
            index: IndexId {
                tenant: tenant.into(),
                index: index.into(),
            },
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            manifest: ManifestRef {
                generation: 1,
                format_version: FORMAT_VERSION,
                object: ObjectRef {
                    key: format!("checkpoints/{tenant}-{index}/manifest"),
                    bytes: 256,
                    sha256: "1".repeat(64),
                },
                indexed_through: 500,
            },
        }
    }

    #[tokio::test]
    async fn hierarchical_posting_filters_coalescing_bounded_eviction_and_pinned_tracking() {
        let (pf0, ref0) = build_sample_posting_filter_index(0, 128);
        let ckpt_a = pf_ckpt_key("tenant-a", "idx-1");
        let ckpt_b = pf_ckpt_key("tenant-b", "idx-2");
        let part_none = HierarchicalL1Partition::new(0, Vec::new(), None, false);
        let part0 = HierarchicalL1Partition::new(0, Vec::new(), None, false)
            .with_posting_filters(Some(ref0.clone()));

        let mut cache = SnapshotCache::new(
            256 * 1024,
            Arc::new(PfCacheEmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        let blobs = EmptySnapshotRead;

        // 1. Missing partition.posting_filters returns Ok(None) with zero view calls.
        let loads = Arc::new(AtomicUsize::new(0));
        let view_none_ref = PfCacheView {
            behavior: PfLoadBehavior::Index(Arc::clone(&pf0)),
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        assert!(
            cache
                .hierarchical_posting_filters(&blobs, &ckpt_a, &view_none_ref, &part_none, None)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(loads.load(Ordering::SeqCst), 0);

        // 2. View returning Ok(None) is not cached.
        let view_ok_none = PfCacheView {
            behavior: PfLoadBehavior::None,
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        assert!(
            cache
                .hierarchical_posting_filters(&blobs, &ckpt_a, &view_ok_none, &part0, None)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(
            cache
                .cached_hierarchical_posting_filters(&ckpt_a, 0)
                .is_none()
        );

        // 3. Corrupt view load propagates Error::Corrupt fail-closed.
        let view_corrupt = PfCacheView {
            behavior: PfLoadBehavior::Corrupt,
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        let err = cache
            .hierarchical_posting_filters(&blobs, &ckpt_a, &view_corrupt, &part0, None)
            .await;
        assert!(matches!(err, Err(Error::Corrupt(_))));

        // 4. Single-flight coalescing across 4 concurrent callers performs exactly 1 load.
        let coalesce_loads = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let gate = Arc::new(tokio::sync::Notify::new());
        let view_coalesce = Arc::new(PfCacheView {
            behavior: PfLoadBehavior::Index(Arc::clone(&pf0)),
            loads: Arc::clone(&coalesce_loads),
            gate: Some(Arc::clone(&gate)),
            entered: Some(Arc::clone(&entered)),
        });
        let cache_arc = Arc::new(cache);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let cache_c = Arc::clone(&cache_arc);
            let view_c = Arc::clone(&view_coalesce);
            let ckpt_c = ckpt_a.clone();
            let part_c = part0.clone();
            handles.push(tokio::spawn(async move {
                cache_c
                    .hierarchical_posting_filters(
                        &EmptySnapshotRead,
                        &ckpt_c,
                        view_c.as_ref(),
                        &part_c,
                        None,
                    )
                    .await
            }));
        }
        entered.wait().await;
        tokio::task::yield_now().await;
        gate.notify_waiters();
        let mut held = Vec::new();
        for handle in handles {
            let res = handle
                .await
                .unwrap()
                .unwrap()
                .expect("loaded posting filter");
            assert_eq!(res.row_count(), 128);
            held.push(res);
        }
        assert_eq!(
            coalesce_loads.load(Ordering::SeqCst),
            1,
            "4 concurrent callers must coalesce into 1 posting filter load"
        );

        // 5. TrackedArc keeps pinned_bytes == live_bytes after tenant/index eviction until dropped.
        let stats_resident = cache_arc.stats();
        assert!(stats_resident.total_bytes > 0);
        assert_eq!(stats_resident.pinned_bytes, 0);
        assert_eq!(cache_arc.evict_tenant("tenant-b"), 0);
        assert_eq!(cache_arc.evict_index(&ckpt_a.index), 1);
        let stats_evicted = cache_arc.stats();
        assert_eq!(stats_evicted.total_bytes, 0);
        assert!(stats_evicted.pinned_bytes > 0);
        assert_eq!(stats_evicted.pinned_bytes, stats_evicted.live_bytes);
        drop(held);
        let stats_released = cache_arc.stats();
        assert_eq!(stats_released.pinned_bytes, 0);
        assert_eq!(stats_released.live_bytes, 0);

        // 6. Metadata-tier eviction of posting_filters MUST NOT evict Directory-tier centroid_directories.
        let small_cache = SnapshotCache::new(
            64 * 1024,
            Arc::new(PfCacheEmptyFactory),
            Arc::new(UnitObserver),
        );
        let dir_view: ProtectedView = Arc::new(PfCacheView {
            behavior: PfLoadBehavior::None,
            loads: Arc::new(AtomicUsize::new(0)),
            gate: None,
            entered: None,
        });
        small_cache
            .centroid_directories
            .remember(ckpt_b.clone(), dir_view, 16 * 1024);
        assert!(small_cache.centroid_directories.peek(&ckpt_b));
        for l0 in 0..32usize {
            let (pf, pf_ref) = build_sample_posting_filter_index(l0, 64);
            let part = HierarchicalL1Partition::new(l0, Vec::new(), None, false)
                .with_posting_filters(Some(pf_ref));
            let v = PfCacheView {
                behavior: PfLoadBehavior::Index(pf),
                loads: Arc::new(AtomicUsize::new(0)),
                gate: None,
                entered: None,
            };
            let _ = small_cache
                .hierarchical_posting_filters(&blobs, &ckpt_a, &v, &part, None)
                .await
                .unwrap();
        }
        assert!(
            small_cache.centroid_directories.peek(&ckpt_b),
            "posting_filters bursts in Metadata tier must never evict Directory-tier centroid_directories"
        );
        assert!(small_cache.posting_filters.bytes() <= small_cache.posting_filters.budget);
        assert!(small_cache.evict_tenant("tenant-a") > 0);
        assert_eq!(small_cache.posting_filters.bytes(), 0);
    }

    #[test]
    fn hierarchical_partition_charge_accounts_for_posting_filters_and_range_descriptors() {
        let base_cluster = Cluster {
            center: vec![0.0; 4],
            pages: Vec::new(),
            encoding: Some(s3v_index::Encoding::Int8),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let base_part = HierarchicalL1Partition::new(0, vec![base_cluster.clone()], None, false);
        let base_charge = super::super::cache::hierarchical_partition_charge(&base_part);

        let descriptor = EnvelopeRangeDescriptor::from_verified_header(
            8192,
            4096,
            [0x22u8; 32],
            Bytes::from(vec![0xABu8; 512]),
        )
        .unwrap();
        let (_, filter_ref) = build_sample_posting_filter_index(0, 16);
        let extended_cluster = Cluster {
            rerank_range_descriptors: vec![Some(descriptor.clone()), None],
            ..base_cluster
        };
        let extended_part = HierarchicalL1Partition::new(0, vec![extended_cluster], None, false)
            .with_posting_filters(Some(filter_ref.clone()));
        let extended_charge = super::super::cache::hierarchical_partition_charge(&extended_part);

        let expected_min_delta = descriptor.heap_bytes()
            + size_of::<PostingFilterRef>()
            + filter_ref.object.key.capacity()
            + filter_ref.object.sha256.capacity();
        assert!(
            extended_charge >= base_charge + expected_min_delta,
            "charge delta {} must account for descriptor + posting_filters ref (>= {})",
            extended_charge.saturating_sub(base_charge),
            expected_min_delta
        );
    }

    #[tokio::test]
    async fn snapshot_read_range_descriptor_default_rejects_and_budgeted_forwards() {
        let descriptor = EnvelopeRangeDescriptor::from_verified_header(
            2048,
            1024,
            [0x33u8; 32],
            Bytes::from_static(b"S3SE-header-default-check"),
        )
        .unwrap();
        let obj = ObjectRef {
            key: "checkpoints/desc/rerank/0".into(),
            bytes: 2048,
            sha256: "2".repeat(64),
        };

        // Default SnapshotRead rejects Some(descriptor) fail-closed.
        let single_range = 0..8;
        let default_err = EmptySnapshotRead
            .get_plaintext_ranges_with_descriptor(
                &obj,
                Some(&descriptor),
                std::slice::from_ref(&single_range),
            )
            .await;
        assert!(matches!(default_err, Err(Error::Corrupt(_))));

        // Descriptor-capable reader wrapped in ColdHydrationBudget::wrap_store forwards descriptor.
        let seen = Arc::new(parking_lot::Mutex::new(None));
        let inner = DescriptorRecordingRead {
            seen_descriptor: Arc::clone(&seen),
        };
        let hydration_budget = super::super::cache::ColdHydrationBudget::new(64 * 1024 * 1024, 4);
        let permit = hydration_budget.acquire_leader(64).await.unwrap();
        let (_sem, budgeted) = hydration_budget.wrap_store(permit, &inner, &obj, false);
        let slices = budgeted
            .get_plaintext_ranges_with_descriptor(
                &obj,
                Some(&descriptor),
                std::slice::from_ref(&single_range),
            )
            .await
            .unwrap();
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].len(), 8);
        assert_eq!(seen.lock().as_ref(), Some(&descriptor));
    }

    #[tokio::test]
    async fn posting_filters_stats_are_isolated_from_other_and_emit_lookup_outcomes() {
        #[derive(Default)]
        struct RecordingObserver(parking_lot::Mutex<Vec<(&'static str, &'static str)>>);
        impl SnapshotObserver for RecordingObserver {
            fn observe_checkpoint_load(&self, _: &'static str) {}
            fn observe_centroid_page_lookup(&self, _: bool) {}
            fn observe_centroid_page_read(&self, _: usize) {}
            fn observe_compact_page_read(&self, _: &'static str) {}
            fn observe_filtered_page_lookup(&self, _: bool) {}
            fn observe_posting_filter_lookup(&self, source: &'static str, outcome: &'static str) {
                self.0.lock().push((source, outcome));
            }
            fn observe_centroid_query_route(&self, _: &'static str) {}
        }

        let (pf0, ref0) = build_sample_posting_filter_index(0, 64);
        let ckpt = pf_ckpt_key("tenant-pf", "idx-pf");
        let part_none = HierarchicalL1Partition::new(0, Vec::new(), None, false);
        let part0 = HierarchicalL1Partition::new(0, Vec::new(), None, false)
            .with_posting_filters(Some(ref0));
        let observer = Arc::new(RecordingObserver::default());
        let cache = SnapshotCache::new(256 * 1024, Arc::new(PfCacheEmptyFactory), observer.clone());
        let blobs = EmptySnapshotRead;
        let loads = Arc::new(AtomicUsize::new(0));

        // 1. Missing manifest ref -> (cache, absent).
        let view_ok = PfCacheView {
            behavior: PfLoadBehavior::Index(Arc::clone(&pf0)),
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        assert!(
            cache
                .hierarchical_posting_filters(&blobs, &ckpt, &view_ok, &part_none, None)
                .await
                .unwrap()
                .is_none()
        );

        // 2. Storage returns None -> (cache, miss), (storage, absent).
        let view_none = PfCacheView {
            behavior: PfLoadBehavior::None,
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        assert!(
            cache
                .hierarchical_posting_filters(&blobs, &ckpt, &view_none, &part0, None)
                .await
                .unwrap()
                .is_none()
        );

        // 3. Storage returns Corrupt -> (cache, miss), (storage, error) + corrupt stage count.
        let view_corrupt = PfCacheView {
            behavior: PfLoadBehavior::Corrupt,
            loads: Arc::clone(&loads),
            gate: None,
            entered: None,
        };
        assert!(matches!(
            cache
                .hierarchical_posting_filters(&blobs, &ckpt, &view_corrupt, &part0, None)
                .await,
            Err(Error::Corrupt(_))
        ));

        // 4. Cold load hit -> (cache, miss), (storage, hit), then warm hit -> (cache, hit).
        let _pinned = cache
            .hierarchical_posting_filters(&blobs, &ckpt, &view_ok, &part0, None)
            .await
            .unwrap()
            .expect("posting filter index");
        let _pinned2 = cache
            .hierarchical_posting_filters(&blobs, &ckpt, &view_ok, &part0, None)
            .await
            .unwrap()
            .expect("cached posting filter index");

        let stats = cache.stats();
        assert!(
            stats.posting_filters_bytes > 0,
            "posting_filters must be tracked in posting_filters_bytes"
        );
        assert_eq!(
            stats.other_bytes, 0,
            "posting_filters bytes must not be folded into other_bytes"
        );
        assert_eq!(
            stats.hydration_failures_by_stage.get(
                HydrationStage::PostingFilter,
                HydrationFailureReason::Corrupt
            ),
            1
        );
        assert_eq!(
            *observer.0.lock(),
            vec![
                ("cache", "absent"),
                ("cache", "miss"),
                ("storage", "absent"),
                ("cache", "miss"),
                ("storage", "error"),
                ("cache", "miss"),
                ("storage", "hit"),
                ("cache", "hit"),
            ]
        );
    }
}

mod adaptive_cache_policy_and_manifest_tests {
    use super::super::*;
    use super::{CustomBackendOtherError, ElasticPoolBatch, NoopFactory};
    use crate::snapshot::cache_policy::CacheClass;
    use s3v_proto::{Metric, model::FORMAT_VERSION};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct CapabilityTrackingView {
        has_centroids: bool,
        obj: ObjectRef,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for CapabilityTrackingView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.obj),
                watermark: 1,
                first: "a",
                last: "z",
                bytes: self.obj.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        fn has_delta_overlay(&self) -> bool {
            self.has_centroids
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            Ok(BTreeMap::new())
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    struct ManifestCapabilityFactory {
        canonical_calls: AtomicUsize,
        record_calls: AtomicUsize,
        centroid_reads: AtomicUsize,
        canonical_entered: Option<Arc<Notify>>,
        canonical_release: Option<Arc<Notify>>,
        record_entered: Option<Arc<Notify>>,
        record_release: Option<Arc<Notify>>,
        obj: ObjectRef,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for ManifestCapabilityFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
        async fn open_canonical_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.canonical_calls.fetch_add(1, Ordering::SeqCst);
            self.centroid_reads.fetch_add(1, Ordering::SeqCst);
            if let (Some(entered), Some(release)) =
                (&self.canonical_entered, &self.canonical_release)
            {
                let notified = release.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                entered.notify_waiters();
                notified.await;
            }
            Ok(Arc::new(CapabilityTrackingView {
                has_centroids: true,
                obj: self.obj.clone(),
            }))
        }
        async fn open_record_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.record_calls.fetch_add(1, Ordering::SeqCst);
            if let (Some(entered), Some(release)) = (&self.record_entered, &self.record_release) {
                let notified = release.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                entered.notify_waiters();
                notified.await;
            }
            Ok(Arc::new(CapabilityTrackingView {
                has_centroids: false,
                obj: self.obj.clone(),
            }))
        }
    }

    struct DummyRead;

    #[async_trait::async_trait]
    impl SnapshotRead for DummyRead {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            unreachable!()
        }
    }

    fn make_manifest_ckpt(tenant: &str, idx: usize) -> CheckpointKey {
        CheckpointKey::new(
            IndexId {
                tenant: tenant.into(),
                index: format!("idx-{idx}"),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 8,
                metric: Metric::Cosine,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/{tenant}/{idx}/manifest"),
                    sha256: format!("{idx:064x}"),
                    bytes: 128,
                },
            },
        )
    }

    #[tokio::test]
    async fn packed_manifest_capability_aware_reuse_and_upgrade() {
        let obj = ObjectRef {
            key: "checkpoints/cap/page-0".into(),
            sha256: "a".repeat(64),
            bytes: 256,
        };

        // 1. RecordsOnly alone never triggers canonical/centroid directory reads;
        //    subsequent Canonical upgrades cleanly and warms the canonical entry.
        let factory = Arc::new(ManifestCapabilityFactory {
            canonical_calls: AtomicUsize::new(0),
            record_calls: AtomicUsize::new(0),
            centroid_reads: AtomicUsize::new(0),
            canonical_entered: None,
            canonical_release: None,
            record_entered: None,
            record_release: None,
            obj: obj.clone(),
        });
        let mut cache = SnapshotCache::new(
            1024 * 1024,
            Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        let key = make_manifest_ckpt("t-cap", 1);
        let store = DummyRead;

        let rec_view = cache
            .packed_record_manifest(&store, key.clone())
            .await
            .unwrap();
        assert!(!rec_view.as_ref().as_ref().unwrap().has_delta_overlay());
        assert_eq!(factory.record_calls.load(Ordering::SeqCst), 1);
        assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 0);
        assert_eq!(factory.centroid_reads.load(Ordering::SeqCst), 0);

        // Repeat RecordsOnly hits cache with 0 extra reads.
        let _ = cache
            .packed_record_manifest(&store, key.clone())
            .await
            .unwrap();
        assert_eq!(factory.record_calls.load(Ordering::SeqCst), 1);
        assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 0);

        // Canonical arrives after RecordsOnly -> MUST NOT reuse RecordsOnly; upgrades to Canonical.
        let can_view = cache.packed_manifest(&store, key.clone()).await.unwrap();
        assert!(can_view.as_ref().as_ref().unwrap().has_delta_overlay());
        assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 1);

        // Subsequent RecordsOnly reuses the warm Canonical entry with 0 extra GETs.
        let rec_after = cache
            .packed_record_manifest(&store, key.clone())
            .await
            .unwrap();
        assert!(rec_after.as_ref().as_ref().unwrap().has_delta_overlay());
        assert_eq!(factory.record_calls.load(Ordering::SeqCst), 1);
        assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 1);

        // canonical_view_for_planning after RecordsOnly also upgrades cleanly.
        let key_plan = make_manifest_ckpt("t-cap", 2);
        let rec_plan = cache
            .packed_record_manifest(&store, key_plan.clone())
            .await
            .unwrap();
        assert!(!rec_plan.as_ref().as_ref().unwrap().has_delta_overlay());
        let planned = cache
            .canonical_view_for_planning(&store, &key_plan)
            .await
            .unwrap();
        assert!(planned.has_delta_overlay());
        assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn packed_manifest_concurrent_records_only_and_canonical_never_downgrade() {
        let obj = ObjectRef {
            key: "checkpoints/conc/page-0".into(),
            sha256: "b".repeat(64),
            bytes: 256,
        };

        // Case A: RecordsOnly starts first and finishes first while Canonical is in-flight.
        {
            let can_entered = Arc::new(Notify::new());
            let can_release = Arc::new(Notify::new());
            let rec_entered = Arc::new(Notify::new());
            let rec_release = Arc::new(Notify::new());
            let factory = Arc::new(ManifestCapabilityFactory {
                canonical_calls: AtomicUsize::new(0),
                record_calls: AtomicUsize::new(0),
                centroid_reads: AtomicUsize::new(0),
                canonical_entered: Some(Arc::clone(&can_entered)),
                canonical_release: Some(Arc::clone(&can_release)),
                record_entered: Some(Arc::clone(&rec_entered)),
                record_release: Some(Arc::clone(&rec_release)),
                obj: obj.clone(),
            });
            let mut cache = SnapshotCache::new(
                1024 * 1024,
                Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
                Arc::new(UnitObserver),
            );
            cache.share_checkpoint_loads(true);
            let cache = Arc::new(cache);
            let store = Arc::new(DummyRead);
            let key = make_manifest_ckpt("t-conc-a", 1);

            let mut rec_fut = Box::pin(cache.packed_record_manifest(store.as_ref(), key.clone()));
            assert!(futures::poll!(&mut rec_fut).is_pending());

            let mut can_fut = Box::pin(cache.packed_manifest(store.as_ref(), key.clone()));
            assert!(futures::poll!(&mut can_fut).is_pending());

            rec_release.notify_waiters();
            let rec_res = rec_fut.await.unwrap();
            assert!(!rec_res.as_ref().as_ref().unwrap().has_delta_overlay());

            can_release.notify_waiters();
            let can_res = can_fut.await.unwrap();
            assert!(can_res.as_ref().as_ref().unwrap().has_delta_overlay());
            assert_eq!(factory.record_calls.load(Ordering::SeqCst), 1);
            assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 1);

            // Cache must now hold Canonical.
            let warm_can = cache
                .packed_manifest(store.as_ref(), key.clone())
                .await
                .unwrap();
            assert!(warm_can.as_ref().as_ref().unwrap().has_delta_overlay());
            assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 1);
        }

        // Case B: Canonical finishes FIRST while RecordsOnly is still in-flight;
        // RecordsOnly finishing second MUST NOT overwrite/downgrade Canonical!
        {
            let can_entered = Arc::new(Notify::new());
            let can_release = Arc::new(Notify::new());
            let rec_entered = Arc::new(Notify::new());
            let rec_release = Arc::new(Notify::new());
            let factory = Arc::new(ManifestCapabilityFactory {
                canonical_calls: AtomicUsize::new(0),
                record_calls: AtomicUsize::new(0),
                centroid_reads: AtomicUsize::new(0),
                canonical_entered: Some(Arc::clone(&can_entered)),
                canonical_release: Some(Arc::clone(&can_release)),
                record_entered: Some(Arc::clone(&rec_entered)),
                record_release: Some(Arc::clone(&rec_release)),
                obj,
            });
            let mut cache = SnapshotCache::new(
                1024 * 1024,
                Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
                Arc::new(UnitObserver),
            );
            cache.share_checkpoint_loads(true);
            let cache = Arc::new(cache);
            let store = Arc::new(DummyRead);
            let key = make_manifest_ckpt("t-conc-b", 2);

            let mut rec_fut = Box::pin(cache.packed_record_manifest(store.as_ref(), key.clone()));
            assert!(futures::poll!(&mut rec_fut).is_pending());

            let mut can_fut = Box::pin(cache.packed_manifest(store.as_ref(), key.clone()));
            assert!(futures::poll!(&mut can_fut).is_pending());

            can_release.notify_waiters();
            let can_res = can_fut.await.unwrap();
            assert!(can_res.as_ref().as_ref().unwrap().has_delta_overlay());

            rec_release.notify_waiters();
            let rec_res = rec_fut.await.unwrap();
            assert!(rec_res.as_ref().as_ref().unwrap().has_delta_overlay());

            // Follow-up Canonical must still hit warm Canonical with 0 extra reads.
            let warm_can = cache
                .packed_manifest(store.as_ref(), key.clone())
                .await
                .unwrap();
            assert!(warm_can.as_ref().as_ref().unwrap().has_delta_overlay());
            assert_eq!(factory.canonical_calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn cost_based_rerank_promotion_respects_sparse_work_decay_cooldown_and_headroom() {
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_page_key = |tenant: &str, idx_num: usize| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{idx_num}/manifest"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: format!("checkpoints/{idx_num}/rerank-0"),
                sha256: format!("{idx_num:064x}"),
                bytes: 64 * 1024,
            },
        };

        let cache = SnapshotCache::new_with_replay_cache(
            128 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        let key_a = make_page_key("t-cost", 1);

        // 1. Oversized decoded_resident_bytes exceeding rerank cache/pool budget is rejected.
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            256 * 1024,
            16,
            64 * 1024,
            true,
        ));

        // 2. Zero completed sparse reads + small anticipated cost is rejected.
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            32 * 1024,
            1,
            4 * 1024,
            false,
        ));

        // 3. Recording completed sparse reads accrues RTT + decrypt work and eventually promotes.
        cache.record_compact_rerank_sparse_read(key_a.clone(), 64 * 1024, 32 * 1024, 1, 4 * 1024);
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            32 * 1024,
            0,
            0,
            false,
        ));
        cache.record_compact_rerank_sparse_read(key_a.clone(), 64 * 1024, 32 * 1024, 1, 4 * 1024);
        assert!(cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            32 * 1024,
            1,
            4 * 1024,
            false,
        ));

        // 4. Cooldown blocks immediate re-promotion within the same epoch.
        cache.record_compact_rerank_sparse_read(key_a.clone(), 64 * 1024, 32 * 1024, 3, 16 * 1024);
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            32 * 1024,
            2,
            16 * 1024,
            false,
        ));

        // 5. Smooth epoch advance (half-life = 4 epochs) preserves recent signal and decays old debt.
        let key_decay = make_page_key("t-decay", 2);
        cache.record_compact_rerank_sparse_read(
            key_decay.clone(),
            64 * 1024,
            32 * 1024,
            2,
            8 * 1024,
        );
        for _ in 0..4 {
            cache.byte_pool.policy().force_recompute_epoch();
        }
        // After 4 epochs (1 half-life: 8_128 >> 1 = 4_064), accrued alone does not promote,
        // while another sparse read combines with the retained signal to promote.
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_decay.clone(),
            64 * 1024,
            32 * 1024,
            0,
            0,
            false,
        ));
        for _ in 0..12 {
            cache.byte_pool.policy().force_recompute_epoch();
        }
        // After 16 total epochs (4 half-lives: 8_128 >> 4 = 508), small anticipated read does not promote.
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_decay.clone(),
            64 * 1024,
            32 * 1024,
            1,
            4 * 1024,
            false,
        ));
        // Cooldown on key_a lifted after epoch advance, so fresh sparse reads can promote it again.
        cache.record_compact_rerank_sparse_read(key_a.clone(), 64 * 1024, 32 * 1024, 4, 32 * 1024);
        assert!(cache.admit_compact_rerank_full_load_cost(
            key_a.clone(),
            64 * 1024,
            32 * 1024,
            1,
            4 * 1024,
            false,
        ));

        // 6. Colocated rerank page skips S3 RTT cost and promotes with lower sparse work.
        let key_coloc = make_page_key("t-coloc", 3);
        assert!(cache.admit_compact_rerank_full_load_cost(
            key_coloc,
            32 * 1024,
            32 * 1024,
            1,
            8 * 1024,
            true,
        ));

        // 7. clear() resets promotion history cleanly.
        let key_clear = make_page_key("t-clear", 4);
        cache.record_compact_rerank_sparse_read(
            key_clear.clone(),
            64 * 1024,
            32 * 1024,
            3,
            32 * 1024,
        );
        cache.rerank_promotion_history.clear();
        assert_eq!(cache.rerank_promotion_history.len(), 0);
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key_clear,
            64 * 1024,
            32 * 1024,
            1,
            4 * 1024,
            false,
        ));
    }

    #[test]
    fn adaptive_policy_preserves_per_tenant_budget_and_pool_limit_invariants() {
        let budget = 256 * 1024usize;
        let mut cache = SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        let tenant_cap = 64 * 1024usize;
        cache.set_per_tenant_budget(tenant_cap);

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_page_key = |tenant: &str, idx_num: usize| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{tenant}/{idx_num}/rerank"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: format!("checkpoints/{tenant}/{idx_num}/page"),
                sha256: format!("{idx_num:064x}"),
                bytes: 4096,
            },
        };

        // Insert rerank pages for tenant-a and drive hot hits + policy epoch recomputations
        // that shift soft targets toward CompactRerank.
        let mut keys = Vec::new();
        for i in 0..8usize {
            let k = make_page_key("tenant-a", i);
            cache.compact_rerank_pages.remember(
                k.clone(),
                CachedRerankPage::from_records(Records::new()),
                4096,
            );
            keys.push(k);
        }
        let rerank_tenant_cap = cache.compact_rerank_pages.per_tenant_budget.unwrap();
        assert!(rerank_tenant_cap <= tenant_cap / 2);

        // Drive deterministic ghost re-hits on CompactRerank across enough epochs (hysteresis
        // requires >= 2 consecutive winning epochs) so its policy target strictly increases.
        let policy = cache.byte_pool.policy();
        let before_target = policy.snapshot().targets[CacheClass::CompactRerank.index()];
        let tenant_fp = crate::snapshot::cache_policy::tenant_fingerprint("tenant-a");
        for epoch_step in 0..3u64 {
            for i in 0..64usize {
                let fp = epoch_step * 1_000 + (i as u64) + 1;
                policy.record_eviction(CacheClass::CompactRerank, fp, tenant_fp, 4096);
                policy.record_miss(CacheClass::CompactRerank, i, fp, tenant_fp);
            }
            policy.force_recompute_epoch();
        }
        let after_target = policy.snapshot().targets[CacheClass::CompactRerank.index()];
        assert!(
            after_target > before_target,
            "expected CompactRerank target to increase after consecutive ghost re-hit epochs: before={before_target}, after={after_target}"
        );

        // Add more entries for tenant-a: per_tenant_budget must remain strictly bounded.
        for i in 8..32usize {
            let k = make_page_key("tenant-a", i);
            cache.compact_rerank_pages.remember(
                k,
                CachedRerankPage::from_records(Records::new()),
                4096,
            );
            assert!(
                cache.compact_rerank_pages.tenant_bytes("tenant-a") <= rerank_tenant_cap,
                "tenant-a exceeded per_tenant_budget cap after policy target shift"
            );
            assert!(cache.byte_pool.used_bytes() <= budget);
        }
    }

    #[test]
    fn admit_compact_rerank_full_load_cost_enforces_per_tenant_budget() {
        let budget = 256 * 1024usize;
        let mut cache = SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        // Sub-budget for compact_rerank_pages is budget / 2 = 128 KiB, so a 32 KiB
        // cache-wide per-tenant cap yields compact_rerank_pages.per_tenant_budget = 16 KiB,
        // strictly smaller than the 32 KiB decoded page size.
        cache.set_per_tenant_budget(32 * 1024);
        let decoded_resident_bytes = 32 * 1024usize;
        assert!(cache.compact_rerank_pages.budget > decoded_resident_bytes);
        assert!(
            cache.compact_rerank_pages.per_tenant_budget.unwrap() < decoded_resident_bytes,
            "expected per_tenant_budget < decoded_resident_bytes"
        );

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let key = CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: "t-cap".into(),
                    index: "idx".into(),
                },
                schema,
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: "checkpoints/t-cap/manifest".into(),
                        sha256: format!("{:064x}", 1),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: "checkpoints/t-cap/rerank-0".into(),
                sha256: format!("{:064x}", 1),
                bytes: 64 * 1024,
            },
        };

        for _ in 0..5 {
            cache.record_compact_rerank_sparse_read(
                key.clone(),
                64 * 1024,
                decoded_resident_bytes,
                4,
                32 * 1024,
            );
        }
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key.clone(),
            64 * 1024,
            decoded_resident_bytes,
            4,
            32 * 1024,
            false,
        ));
        assert!(!cache.admit_compact_rerank_full_load_cost(
            key,
            64 * 1024,
            decoded_resident_bytes,
            4,
            32 * 1024,
            true,
        ));
    }

    #[test]
    fn compact_rerank_class_resident_bytes_never_underflows_on_concurrent_insert_and_evict() {
        let cache = Arc::new(SnapshotCache::new_with_replay_cache(
            256 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        ));
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let key = CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: "tenant-race".into(),
                    index: "idx".into(),
                },
                schema,
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: "checkpoints/tenant-race/manifest".into(),
                        sha256: format!("{:064x}", 2),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: "checkpoints/tenant-race/rerank-0".into(),
                sha256: format!("{:064x}", 2),
                bytes: 4096,
            },
        };

        let (paused_tx, paused_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        cache
            .compact_rerank_pages
            .set_after_insert_unlock_hook(move || {
                paused_tx.send(()).expect("notify pause");
                release_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("release timeout");
            });

        let cache_t1 = Arc::clone(&cache);
        let key_t1 = key.clone();
        let t1 = std::thread::spawn(move || {
            cache_t1.compact_rerank_pages.remember(
                key_t1,
                CachedRerankPage::from_records(Records::new()),
                4096,
            );
        });

        paused_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("insert did not pause after stripe unlock");
        assert_eq!(cache.evict_tenant("tenant-race"), 1);
        cache.byte_pool.policy().force_recompute_epoch();
        assert_eq!(
            cache
                .byte_pool
                .policy()
                .class_resident_bytes(CacheClass::CompactRerank),
            0,
            "class_resident_bytes must never wrap near usize::MAX when eviction races after stripe unlock"
        );

        release_tx.send(()).expect("release thread 1");
        t1.join().expect("thread 1 join");
        assert_eq!(
            cache
                .byte_pool
                .policy()
                .class_resident_bytes(CacheClass::CompactRerank),
            0
        );
    }

    #[test]
    fn admit_compact_rerank_full_load_cost_avoids_starvation_for_512k_rerank_page_under_pressure() {
        use super::ElasticPoolBatch;

        const ENCODED_512_KIB: u64 = 512 * 1024;
        const DECODED_1024_KIB: usize = 1024 * 1024;
        const POOL_BUDGET: usize = 8 * 1024 * 1024;
        const MI_B: usize = 1024 * 1024;

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_page_key = |tenant: &str, idx_num: usize| CheckpointPageKey {
            checkpoint: Arc::new(CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{tenant}/{idx_num}/manifest"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            )),
            object: ObjectRef {
                key: format!("checkpoints/{tenant}/{idx_num}/rerank-0"),
                sha256: format!("{idx_num:064x}"),
                bytes: ENCODED_512_KIB,
            },
        };

        // Case A & B: >=85% pool pressure (7 MiB / 8 MiB = 87.5%) with starved compact_rerank
        // (rerank_resident_bytes = 0 < rerank_floor = 2 MiB).
        let starved_cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        for i in 0..5usize {
            starved_cache.compact_candidates.remember(
                make_page_key("t-fill", i),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                MI_B,
            );
        }
        for i in 5..7usize {
            starved_cache.checkpoints.remember(
                (*make_page_key("t-fill", i).checkpoint).clone(),
                Records::new(),
                MI_B,
            );
        }
        assert_eq!(starved_cache.resident_bytes(), 7 * MI_B);
        assert!(
            starved_cache
                .byte_pool
                .policy()
                .class_resident_bytes(CacheClass::CompactRerank)
                < starved_cache.byte_pool.policy().rerank_floor()
        );

        // (a) 2-get query (8_256 us): 1st hit does NOT promote; promotes on 2nd hit (`7_560 us`).
        let key_2hits = make_page_key("t-starved-2", 10);
        assert!(!starved_cache.admit_compact_rerank_full_load_cost(
            key_2hits.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
            false,
        ));
        starved_cache.record_compact_rerank_sparse_read(
            key_2hits.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
        );
        assert!(starved_cache.admit_compact_rerank_full_load_cost(
            key_2hits,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
            false,
        ));

        // Descriptor-assisted 1-get query (4_128 us): 1st hit stays false, promotes on 2nd hit.
        let key_1get = make_page_key("t-starved-1get", 11);
        assert!(!starved_cache.admit_compact_rerank_full_load_cost(
            key_1get.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            1,
            8 * 1024,
            false,
        ));
        starved_cache.record_compact_rerank_sparse_read(
            key_1get.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            1,
            8 * 1024,
        );
        assert!(starved_cache.admit_compact_rerank_full_load_cost(
            key_1get,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            1,
            8 * 1024,
            false,
        ));

        // (d1) Single-hit scans never promote on their sole hit.
        let key_scan_1get = make_page_key("t-scan-1get", 12);
        assert!(!starved_cache.admit_compact_rerank_full_load_cost(
            key_scan_1get,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            1,
            64 * 1024,
            false,
        ));
        let key_scan_2gets = make_page_key("t-scan-2gets", 13);
        assert!(!starved_cache.admit_compact_rerank_full_load_cost(
            key_scan_2gets,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
            false,
        ));

        // Case C: >=85% pool pressure (7 MiB / 8 MiB = 87.5%) with rerank_resident_bytes >= rerank_floor.
        let steady_cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        for i in 0..2usize {
            steady_cache.compact_rerank_pages.remember(
                make_page_key("t-fill-rerank", i),
                CachedRerankPage::from_records(Records::new()),
                MI_B,
            );
        }
        for i in 0..5usize {
            steady_cache.compact_candidates.remember(
                make_page_key("t-fill-cand", i),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                MI_B,
            );
        }
        assert_eq!(steady_cache.resident_bytes(), 7 * MI_B);
        assert!(
            steady_cache
                .byte_pool
                .policy()
                .class_resident_bytes(CacheClass::CompactRerank)
                >= steady_cache.byte_pool.policy().rerank_floor()
        );

        // Pressured steady pool (required = 9_072 us): 2-get query (8_256 us) promotes on Hit 2;
        // descriptor-assisted 1-get query (4_128 us) promotes on Hit 3 (never on Hit 1 or Hit 2).
        let key_steady_2gets = make_page_key("t-steady-2gets", 20);
        assert!(!steady_cache.admit_compact_rerank_full_load_cost(
            key_steady_2gets.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
            false,
        ));
        steady_cache.record_compact_rerank_sparse_read(
            key_steady_2gets.clone(),
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
        );
        assert!(steady_cache.admit_compact_rerank_full_load_cost(
            key_steady_2gets,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            2,
            16 * 1024,
            false,
        ));

        let key_steady_1get = make_page_key("t-steady-1get", 21);
        for hit in 1..=2 {
            assert!(
                !steady_cache.admit_compact_rerank_full_load_cost(
                    key_steady_1get.clone(),
                    ENCODED_512_KIB,
                    DECODED_1024_KIB,
                    1,
                    8 * 1024,
                    false,
                ),
                "steady 1-get 8 KiB page should not promote on hit {hit}"
            );
            steady_cache.record_compact_rerank_sparse_read(
                key_steady_1get.clone(),
                ENCODED_512_KIB,
                DECODED_1024_KIB,
                1,
                8 * 1024,
            );
        }
        assert!(steady_cache.admit_compact_rerank_full_load_cost(
            key_steady_1get,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            1,
            8 * 1024,
            false,
        ));

        // (d2) Parameterized pressure check across 256 KiB and 512 KiB pages:
        // low-coverage 1-GET reads stay deferred on Hits 1 & 2 and promote deterministically on Hit 3.
        for (idx, encoded_bytes) in [(22usize, 256 * 1024u64), (23usize, ENCODED_512_KIB)] {
            let key_param = make_page_key("t-steady-param", idx);
            for hit in 1..=2 {
                assert!(
                    !steady_cache.admit_compact_rerank_full_load_cost(
                        key_param.clone(),
                        encoded_bytes,
                        DECODED_1024_KIB,
                        1,
                        8 * 1024,
                        false,
                    ),
                    "encoded={encoded_bytes} 1-get page must stay deferred on hit {hit}"
                );
                steady_cache.record_compact_rerank_sparse_read(
                    key_param.clone(),
                    encoded_bytes,
                    DECODED_1024_KIB,
                    1,
                    8 * 1024,
                );
            }
            assert!(
                steady_cache.admit_compact_rerank_full_load_cost(
                    key_param,
                    encoded_bytes,
                    DECODED_1024_KIB,
                    1,
                    8 * 1024,
                    false,
                ),
                "encoded={encoded_bytes} 1-get page must promote on hit 3"
            );
        }

        // (d3) Pages exceeding compact_rerank per_tenant_budget remain rejected regardless of hits.
        let mut capped_cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        capped_cache.set_per_tenant_budget(MI_B); // compact_rerank per_tenant_budget = 512 KiB < 1024 KiB
        let key_over_cap = make_page_key("t-over-cap", 30);
        for _ in 0..5 {
            capped_cache.record_compact_rerank_sparse_read(
                key_over_cap.clone(),
                ENCODED_512_KIB,
                DECODED_1024_KIB,
                4,
                64 * 1024,
            );
        }
        assert!(!capped_cache.admit_compact_rerank_full_load_cost(
            key_over_cap,
            ENCODED_512_KIB,
            DECODED_1024_KIB,
            4,
            64 * 1024,
            false,
        ));
    }

    #[test]
    fn non_evictable_pool_usage_ignores_warm_lru_and_tracks_pinned_evictions() {
        use super::ElasticPoolBatch;

        const MI_B: usize = 1024 * 1024;
        const POOL_BUDGET: usize = 8 * MI_B;

        let uncached = SnapshotCache::new(0, Arc::new(NoopFactory), Arc::new(UnitObserver));
        assert_eq!(uncached.non_evictable_pool_usage(), (0, 0));

        let cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_ckpt = |tenant: &str, idx_num: usize| {
            CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{tenant}/{idx_num}/manifest"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            )
        };
        let make_page = |tenant: &str, idx_num: usize| CheckpointPageKey {
            checkpoint: Arc::new(make_ckpt(tenant, idx_num)),
            object: ObjectRef {
                key: format!("checkpoints/{tenant}/{idx_num}/cand-0"),
                sha256: format!("{idx_num:064x}"),
                bytes: MI_B as u64,
            },
        };

        // Fill >= 95% of evictable LRU budget (Bulk + Rerank tiers) with no pinned evicted handles.
        for i in 0..6usize {
            let _ = cache.compact_candidates.remember(
                make_page("t-warm", i),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                MI_B,
            );
        }
        for i in 6..8usize {
            let _ = cache.compact_rerank_pages.remember(
                make_page("t-warm", i),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                MI_B,
            );
        }
        let expected_limit = POOL_BUDGET / 4;
        assert!(
            cache.resident_bytes() * 100 >= POOL_BUDGET * 95,
            "expected >=95% warm LRU occupancy, got resident={} / budget={}",
            cache.resident_bytes(),
            POOL_BUDGET
        );
        assert_eq!(cache.non_evictable_pool_usage(), (0, expected_limit));

        // Evicting entries while callers still hold handles surfaces exact non-evictable pressure.
        let mut pinned_handles = Vec::new();
        for i in 0..2usize {
            pinned_handles.push(cache.checkpoints.remember(
                make_ckpt("t-pinned", i),
                Records::new(),
                MI_B,
            ));
        }
        assert_eq!(cache.non_evictable_pool_usage(), (0, expected_limit));
        assert_eq!(cache.evict_tenant("t-pinned"), 2);
        let (used_while_pinned, limit_while_pinned) = cache.non_evictable_pool_usage();
        assert_eq!(limit_while_pinned, expected_limit);
        assert_eq!(used_while_pinned, 2 * MI_B);
        assert!(used_while_pinned * 8 >= limit_while_pinned * 7);

        drop(pinned_handles);
        assert_eq!(cache.non_evictable_pool_usage(), (0, expected_limit));
    }

    #[test]
    fn rerank_promotion_pressure_rejection_feeds_adaptive_policy_ghost_demand() {
        use super::ElasticPoolBatch;

        const KI_B: usize = 1024;
        const MI_B: usize = 1024 * KI_B;
        const POOL_BUDGET: usize = 8 * MI_B;
        const ENCODED_512_KIB: u64 = 512 * KI_B as u64;
        const DECODED_1024_KIB: usize = 1024 * KI_B;

        let cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_page = |tenant: &str, idx_num: usize| {
            let ckpt = CheckpointKey::new(
                IndexId {
                    tenant: tenant.into(),
                    index: format!("idx-{idx_num}"),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{tenant}/{idx_num}/manifest"),
                        sha256: format!("{idx_num:064x}"),
                        bytes: 128,
                    },
                },
            );
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt),
                object: ObjectRef {
                    key: format!("checkpoints/{tenant}/{idx_num}/rerank-0"),
                    sha256: format!("{idx_num:064x}"),
                    bytes: ENCODED_512_KIB,
                },
            }
        };

        // Fill >= 75% of the pool (6 MiB candidates + 2 MiB rerank = rerank_floor).
        for i in 0..6usize {
            let _ = cache.compact_candidates.remember(
                make_page("t-cand", i),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                MI_B,
            );
        }
        for i in 0..2usize {
            let _ = cache.compact_rerank_pages.remember(
                make_page("t-rerank-warm", i),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                MI_B,
            );
        }
        let policy = cache.byte_pool.policy();
        let initial_floor = policy.rerank_floor();
        let initial_rerank_target =
            policy.snapshot().targets[super::cache_policy::CacheClass::CompactRerank.index()];
        assert_eq!(initial_floor, POOL_BUDGET / 4);

        // 1. One-hit cold scans across two consecutive epochs (below base_required_us) must NOT
        //    feed ghost demand or raise rerank_floor / target.
        for epoch_idx in 0..2usize {
            for page_i in 0..16usize {
                let cold_key = make_page("t-cold", 10 + epoch_idx * 16 + page_i);
                assert!(!cache.admit_compact_rerank_full_load_cost(
                    cold_key.clone(),
                    ENCODED_512_KIB,
                    DECODED_1024_KIB,
                    1,
                    8 * KI_B as u64,
                    false,
                ));
                assert!(cache.compact_rerank_pages.get_ref(&cold_key).is_none());
            }
            policy.force_recompute_epoch();
        }
        assert_eq!(policy.rerank_floor(), initial_floor);
        assert_eq!(
            policy.snapshot().targets[super::cache_policy::CacheClass::CompactRerank.index()],
            initial_rerank_target
        );

        // 2. Pages passing base_required_us (7,560 us) but rejected only by pressure displacement
        //    (required_benefit_us = 13,608 us) MUST record ghost demand and raise rerank_floor
        //    after two consecutive winning epochs.
        for epoch_idx in 0..2usize {
            for page_i in 0..16usize {
                let key = make_page("t-hot-rerank", 100 + epoch_idx * 16 + page_i);
                // Two completed 1-GET/8KiB reads = 8,256 us (>= 7,560 base, < 13,608 pressure gate).
                for _ in 0..2 {
                    cache.record_compact_rerank_sparse_read(
                        key.clone(),
                        ENCODED_512_KIB,
                        DECODED_1024_KIB,
                        1,
                        8 * KI_B as u64,
                    );
                }
                assert!(
                    !cache.admit_compact_rerank_full_load_cost(
                        key.clone(),
                        ENCODED_512_KIB,
                        DECODED_1024_KIB,
                        0,
                        0,
                        false,
                    ),
                    "expected pressure gate to reject promotion while still feeding ghost demand"
                );
                assert!(cache.compact_rerank_pages.get_ref(&key).is_none());
            }
            policy.force_recompute_epoch();
        }
        let raised_target =
            policy.snapshot().targets[super::cache_policy::CacheClass::CompactRerank.index()];
        assert!(
            raised_target > initial_rerank_target,
            "expected pressure-rejected hot rerank pages to raise rerank target above {initial_rerank_target} (got {raised_target})"
        );
        assert_eq!(
            policy.rerank_floor(),
            initial_floor,
            "rerank_floor must remain capped at limit/4 even when hot rerank demand grows target"
        );

        // 3. Structural per_tenant_budget rejections must NOT pollute ghost history or raise floor.
        let mut capped_cache = SnapshotCache::new_with_replay_cache(
            POOL_BUDGET,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
            false,
        );
        for i in 0..6usize {
            let _ = capped_cache.compact_candidates.remember(
                make_page("t-cand-cap", i),
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                MI_B,
            );
        }
        for i in 0..2usize {
            let _ = capped_cache.compact_rerank_pages.remember(
                make_page("t-rerank-cap", i),
                crate::snapshot::CachedRerankPage::from_records(Records::new()),
                MI_B,
            );
        }
        capped_cache.set_per_tenant_budget(MI_B); // compact_rerank per_tenant_budget = 512 KiB < 1 MiB
        let capped_policy = capped_cache.byte_pool.policy();
        let capped_initial_floor = capped_policy.rerank_floor();
        let capped_initial_target = capped_policy.snapshot().targets
            [super::cache_policy::CacheClass::CompactRerank.index()];
        for epoch_idx in 0..2usize {
            for page_i in 0..8usize {
                let over_key = make_page("t-over-cap", 500 + epoch_idx * 8 + page_i);
                for _ in 0..5 {
                    capped_cache.record_compact_rerank_sparse_read(
                        over_key.clone(),
                        ENCODED_512_KIB,
                        DECODED_1024_KIB,
                        4,
                        64 * KI_B as u64,
                    );
                }
                assert!(!capped_cache.admit_compact_rerank_full_load_cost(
                    over_key.clone(),
                    ENCODED_512_KIB,
                    DECODED_1024_KIB,
                    4,
                    64 * KI_B as u64,
                    false,
                ));
                assert!(
                    capped_cache
                        .compact_rerank_pages
                        .get_ref(&over_key)
                        .is_none()
                );
            }
            capped_policy.force_recompute_epoch();
        }
        assert_eq!(capped_policy.rerank_floor(), capped_initial_floor);
        assert_eq!(
            capped_policy.snapshot().targets
                [super::cache_policy::CacheClass::CompactRerank.index()],
            capped_initial_target
        );
    }

    #[test]
    fn observe_hydration_result_at_splits_all_failure_reasons_by_stage() {
        let cache = SnapshotCache::new(64 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        let cases: Vec<(HydrationStage, Error, HydrationFailureReason)> = vec![
            (
                HydrationStage::Checkpoint,
                Error::Capacity("busy".into()),
                HydrationFailureReason::Capacity,
            ),
            (
                HydrationStage::Manifest,
                Error::Dependency("remote timeout".into()),
                HydrationFailureReason::Dependency,
            ),
            (
                HydrationStage::CompactCandidate,
                Error::Dependency("compact candidate scoring failed".into()),
                HydrationFailureReason::WorkerError,
            ),
            (
                HydrationStage::CompactRerank,
                Error::backend(CustomBackendOtherError("503 SlowDown")),
                HydrationFailureReason::S3Throttle,
            ),
            (
                HydrationStage::PackedPage,
                Error::backend(CustomBackendOtherError("unexpected eof")),
                HydrationFailureReason::BackendError,
            ),
            (
                HydrationStage::HierarchicalL1,
                Error::Corrupt("bad checksum".into()),
                HydrationFailureReason::Corrupt,
            ),
        ];
        for (stage, err, _) in cases {
            let res: Result<()> = Err(err);
            assert!(cache.observe_hydration_result_at(stage, res).is_err());
        }
        let stats = cache.stats();
        assert_eq!(stats.hydration_capacity_failures, 1);
        assert_eq!(stats.hydration_dependency_failures, 1);
        assert_eq!(stats.hydration_worker_failures, 1);
        assert_eq!(stats.hydration_s3_throttle_failures, 1);
        assert_eq!(stats.hydration_backend_failures, 1);
        assert_eq!(stats.hydration_corrupt_failures, 1);
        assert_eq!(
            stats.hydration_failures_by_stage.get(
                HydrationStage::CompactCandidate,
                HydrationFailureReason::WorkerError
            ),
            1
        );
        assert_eq!(
            stats.hydration_failures_by_stage.get(
                HydrationStage::CompactRerank,
                HydrationFailureReason::S3Throttle
            ),
            1
        );
        assert_eq!(
            stats.hydration_failures_by_stage.get(
                HydrationStage::PackedPage,
                HydrationFailureReason::BackendError
            ),
            1
        );
    }

    #[test]
    fn compact_candidates_cache_enforces_adaptive_candidates_ceiling_while_rerank_active() {
        let budget = 64 * 1024usize;
        let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
        assert_eq!(cache.compact_candidates.budget, budget * 3 / 4);
        let policy = cache.byte_pool.policy();

        // Populate realistic metadata (budget / 4) -> data_budget = 3/4 budget,
        // active_min_rerank_floor = (3/4 budget) / 4 = 3/16 budget.
        let meta = budget / 4;
        let data_budget = budget - meta;
        let active_min_floor = (data_budget / 4).max(budget / 8).min(data_budget);
        policy.add_resident_bytes(CacheClass::Directory, meta);

        // Trigger active rerank + 512-shard ghost-hit candidate churn with unpopulated rerank:
        // unpopulated rerank floor must NOT strand unused data budget.
        for shard in 0..512usize {
            let fp = (shard + 1) as u64;
            policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 4 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
        }
        policy.record_hit(CacheClass::CompactRerank, 0, 4 * 1024);
        policy.force_recompute_epoch();
        assert_eq!(policy.candidates_ceiling(), data_budget);
        assert!(policy.rerank_floor() >= active_min_floor);

        // Once CompactRerank populates active_min_floor, candidates_ceiling tightens to
        // data_budget - protected_rerank.
        policy.add_resident_bytes(CacheClass::CompactRerank, active_min_floor);
        for _ in 0..8 {
            policy.record_hit(CacheClass::CompactRerank, 0, 4 * 1024);
            policy.record_eviction(CacheClass::CompactCandidates, 9_999, 1, 4 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, 0, 9_999, 1);
            policy.force_recompute_epoch();
        }
        let expected_cap = data_budget - active_min_floor;
        assert_eq!(policy.rerank_floor(), active_min_floor);
        assert_eq!(policy.candidates_ceiling(), expected_cap);

        let ckpt = Arc::new(CheckpointKey::new(
            IndexId {
                tenant: "tenant-cap".into(),
                index: "idx-cap".into(),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "checkpoints/1/manifest".into(),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
            },
        ));
        for i in 0..12u64 {
            let key = CheckpointPageKey {
                checkpoint: Arc::clone(&ckpt),
                object: ObjectRef {
                    key: format!("cand/{i}"),
                    sha256: format!("{i:064x}"),
                    bytes: 4096,
                },
            };
            let _ = cache.compact_candidates.remember(
                key,
                CachedCandidateBatch(Arc::new(ElasticPoolBatch)),
                4 * 1024,
            );
        }
        assert!(
            cache.compact_candidates.bytes() <= expected_cap,
            "compact_candidates resident bytes ({}) must stay <= expected_cap ({expected_cap})",
            cache.compact_candidates.bytes()
        );
    }

    #[test]
    fn hydration_capacity_failure_signals_adaptive_policy_relief_only_on_capacity() {
        let budget = 64 * 1024usize;
        let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
        let policy = cache.byte_pool.policy();
        policy.add_resident_bytes(CacheClass::Directory, budget / 8);
        policy.add_resident_bytes(CacheClass::CompactRerank, budget / 4);
        policy.add_resident_bytes(CacheClass::CompactCandidates, budget / 2);

        // Non-capacity hydration errors must NOT trigger candidate hydration relief.
        policy.record_hit(CacheClass::CompactRerank, 0, 4 * 1024);
        let _ = cache.observe_hydration_result_at::<()>(
            HydrationStage::CompactCandidate,
            Err(Error::Dependency("transient".into())),
        );
        policy.force_recompute_epoch();
        assert!(
            policy.rerank_floor() >= budget / 4,
            "non-capacity error must keep rerank_floor >= budget/4 (got {})",
            policy.rerank_floor()
        );
        let protected_ceiling = policy.candidates_ceiling();

        // Capacity hydration failure on CompactCandidate MUST trigger bounded relief.
        policy.record_hit(CacheClass::CompactRerank, 1, 4 * 1024);
        let _ = cache.observe_hydration_result_at::<()>(
            HydrationStage::CompactCandidate,
            Err(Error::Capacity("cold hydration saturated".into())),
        );
        policy.force_recompute_epoch();
        assert!(
            policy.rerank_floor() < budget / 4,
            "capacity error must step rerank_floor below budget/4 (got {})",
            policy.rerank_floor()
        );
        assert!(
            policy.rerank_floor() >= budget / 8,
            "capacity relief must never drop rerank_floor below budget/8 (got {})",
            policy.rerank_floor()
        );
        assert!(
            policy.candidates_ceiling() > protected_ceiling,
            "capacity relief must expand candidates_ceiling ({} vs {protected_ceiling})",
            policy.candidates_ceiling()
        );

        // Verify exact HydrationStage -> CacheClass mapping for every stage variant.
        let stage_cases: &[(HydrationStage, Option<CacheClass>)] = &[
            (HydrationStage::Checkpoint, None),
            (HydrationStage::Manifest, None),
            (HydrationStage::PackedPage, None),
            (HydrationStage::CentroidDir, None),
            (HydrationStage::CentroidPage, None),
            (HydrationStage::DeltaOverlay, None),
            (
                HydrationStage::CompactCandidate,
                Some(CacheClass::CompactCandidates),
            ),
            (
                HydrationStage::CompactRerank,
                Some(CacheClass::CompactRerank),
            ),
            (
                HydrationStage::HierarchicalL1,
                Some(CacheClass::HierarchicalL1),
            ),
            (
                HydrationStage::PostingFilter,
                Some(CacheClass::PostingFilters),
            ),
        ];
        for &(stage, expected_class) in stage_cases {
            let before_policy =
                SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));
            let p = before_policy.byte_pool.policy();
            p.add_resident_bytes(CacheClass::Directory, budget / 8);
            p.add_resident_bytes(CacheClass::CompactRerank, budget / 4);
            p.add_resident_bytes(CacheClass::CompactCandidates, budget / 2);
            p.record_hit(CacheClass::CompactRerank, 0, 4 * 1024);
            let _ = before_policy
                .observe_hydration_result_at::<()>(stage, Err(Error::Capacity("saturated".into())));
            p.force_recompute_epoch();
            match expected_class {
                Some(CacheClass::CompactCandidates) => {
                    assert!(
                        p.rerank_floor() < budget / 4,
                        "stage {stage:?} must trigger candidate relief"
                    );
                }
                _ => {
                    assert!(
                        p.rerank_floor() >= budget / 4,
                        "stage {stage:?} must keep rerank floor >= budget/4"
                    );
                }
            }
            for class in CacheClass::ALL {
                if class == CacheClass::CompactRerank {
                    continue;
                }
                let expected_nonzero = expected_class == Some(class);
                assert_eq!(
                    p.hydration_pressure_count(class) > 0,
                    expected_nonzero,
                    "stage {stage:?} pressure counter mismatch for {class:?}"
                );
            }
            assert_eq!(
                p.hydration_pressure_count(CacheClass::CompactRerank) > 0,
                expected_class == Some(CacheClass::CompactRerank),
                "stage {stage:?} pressure counter mismatch for CompactRerank"
            );
        }

        // Simultaneous candidate + rerank capacity pressure must cancel candidate relief.
        let meta = budget / 8;
        let data_budget = budget - meta;
        let expected_active_min = (data_budget / 4).max(budget / 8).min(data_budget);
        policy.record_hit(CacheClass::CompactRerank, 2, 4 * 1024);
        let _ = cache.observe_hydration_result_at::<()>(
            HydrationStage::CompactCandidate,
            Err(Error::Capacity("candidate saturated".into())),
        );
        let _ = cache.observe_hydration_result_at::<()>(
            HydrationStage::CompactRerank,
            Err(Error::Capacity("rerank saturated".into())),
        );
        policy.force_recompute_epoch();
        assert!(
            policy.rerank_floor() >= expected_active_min,
            "simultaneous rerank capacity failure must cancel candidate relief (got {}, expected >= {expected_active_min})",
            policy.rerank_floor()
        );
    }

    #[tokio::test]
    async fn shard_filter_summaries_survive_directory_eviction_and_respect_invalidations() {
        use s3v_filter::Filter;
        use s3v_format::checkpoint::{CompiledPageFilter, PageFilter};
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct SummaryView {
            packed: bool,
            has_delta: bool,
            has_packed_totals: bool,
            page_count: usize,
            agg: Option<PageFilter>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SummaryView {
            fn packed(&self) -> bool {
                self.packed
            }
            fn has_delta_overlay(&self) -> bool {
                self.has_delta
            }
            fn page_count(&self) -> usize {
                self.page_count
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                self.agg.is_none()
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                self.agg.as_ref()
            }
            fn packed_totals(&self) -> Option<(usize, u64, u64)> {
                self.has_packed_totals.then_some((self.page_count, 1, 1))
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct FixedFactory {
            view: ProtectedView,
            calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for FixedFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.view))
            }
        }

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let matching_doc = VersionedDocument {
            sequence: 1,
            document: s3v_proto::Document {
                key: "k1".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::from([("shard".into(), serde_json::json!(7))]),
                text: None,
            },
        };
        let agg_with_7 = PageFilter::from_records(std::iter::once(&matching_doc));
        let filter_miss = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(999),
        };
        let filter_hit = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(7),
        };
        let filter_never_empty_or = Filter::Or { filters: vec![] };

        let make_snap = |gen_num: u64, cursor: u64, wal_seq: Option<u64>| {
            let m = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: gen_num,
                indexed_through: 100,
                object: ObjectRef {
                    key: format!("checkpoints/{gen_num}/manifest"),
                    sha256: "b".repeat(64),
                    bytes: 128,
                },
            };
            let wal = wal_seq
                .into_iter()
                .map(|seq| {
                    super::wal_key(
                        &IndexId {
                            tenant: "t".into(),
                            index: "i".into(),
                        },
                        &schema,
                        seq,
                    )
                    .reference
                })
                .collect();
            let s = Snapshot {
                wal_floor: 100,
                schema: schema.clone(),
                cursor,
                wal,
                manifest: Some(m.clone()),
                slot_cut: None,
            };
            (s, m)
        };

        struct Case {
            name: &'static str,
            view: SummaryView,
            filter: Filter,
            cursor: u64,
            wal_seq: Option<u64>,
            expected_empty: bool,
        }

        let cases = [
            Case {
                name: "non_matching_filter_proven_empty_after_dir_eviction",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7.clone()),
                },
                filter: filter_miss.clone(),
                cursor: 100,
                wal_seq: None,
                expected_empty: true,
            },
            Case {
                name: "never_filter_proven_empty_with_packed_totals",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: None,
                },
                filter: filter_never_empty_or.clone(),
                cursor: 100,
                wal_seq: None,
                expected_empty: true,
            },
            Case {
                name: "matching_filter_not_empty",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7.clone()),
                },
                filter: filter_hit,
                cursor: 100,
                wal_seq: None,
                expected_empty: false,
            },
            Case {
                name: "wal_cursor_ahead_not_empty",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7.clone()),
                },
                filter: filter_miss.clone(),
                cursor: 101,
                wal_seq: None,
                expected_empty: false,
            },
            Case {
                name: "wal_entry_above_watermark_not_empty",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7.clone()),
                },
                filter: filter_miss.clone(),
                cursor: 100,
                wal_seq: Some(101),
                expected_empty: false,
            },
            Case {
                name: "delta_overlay_not_empty",
                view: SummaryView {
                    packed: true,
                    has_delta: true,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7.clone()),
                },
                filter: filter_miss.clone(),
                cursor: 100,
                wal_seq: None,
                expected_empty: false,
            },
            Case {
                name: "unpacked_view_not_empty",
                view: SummaryView {
                    packed: false,
                    has_delta: false,
                    has_packed_totals: true,
                    page_count: 2,
                    agg: Some(agg_with_7),
                },
                filter: filter_miss.clone(),
                cursor: 100,
                wal_seq: None,
                expected_empty: false,
            },
            Case {
                name: "missing_aggregate_summary_with_pages_not_empty",
                view: SummaryView {
                    packed: true,
                    has_delta: false,
                    has_packed_totals: false,
                    page_count: 2,
                    agg: None,
                },
                filter: filter_miss.clone(),
                cursor: 100,
                wal_seq: None,
                expected_empty: false,
            },
        ];

        for (idx, case) in cases.into_iter().enumerate() {
            let id = IndexId {
                tenant: format!("t-{idx}"),
                index: format!("idx-{idx}"),
            };
            let (snap, manifest) = make_snap(idx as u64 + 1, case.cursor, case.wal_seq);
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest);
            let factory = Arc::new(FixedFactory {
                view: Arc::new(case.view),
                calls: AtomicUsize::new(0),
            });
            let cache =
                SnapshotCache::new(4 * 1024 * 1024, factory.clone(), Arc::new(UnitObserver));
            let _ = cache
                .centroid_directory(&EmptyStore, &key)
                .await
                .expect("load directory");
            // Evict only centroid_directories to simulate RAM pressure.
            cache.centroid_directories.evict_index(&id);
            assert!(cache.centroid_directories.peek_ref(&key).is_none());

            let compiled = CompiledPageFilter::compile(&case.filter);
            assert_eq!(
                cache.cached_shard_filter_definitely_empty_compiled(
                    &id,
                    &snap,
                    &compiled,
                    &case.filter,
                ),
                case.expected_empty,
                "case '{}'",
                case.name
            );
            assert_eq!(factory.calls.load(Ordering::SeqCst), 1);
        }

        // Verify evict_index, evict_indexes, and evict_tenant all drop summary entries.
        let (snap_ev, manifest_ev) = make_snap(90, 100, None);
        let compiled_miss = CompiledPageFilter::compile(&filter_miss);
        let view_fn = || {
            Arc::new(SummaryView {
                packed: true,
                has_delta: false,
                has_packed_totals: true,
                page_count: 1,
                agg: Some(PageFilter::default()),
            }) as ProtectedView
        };
        for mode in ["evict_index", "evict_indexes", "evict_tenant"] {
            let id = IndexId {
                tenant: format!("tenant-{mode}"),
                index: format!("idx-{mode}"),
            };
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ev.clone());
            let cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(FixedFactory {
                    view: view_fn(),
                    calls: AtomicUsize::new(0),
                }),
                Arc::new(UnitObserver),
            );
            let prewarmer = cache.prewarmer().expect("prewarmer");
            assert_eq!(
                prewarmer
                    .prewarm_centroid_directory_if(&EmptyStore, &key, || true)
                    .await
                    .unwrap(),
                CentroidPrewarmOutcome::Warmed
            );
            cache.centroid_directories.evict_index(&id);
            assert!(cache.cached_shard_filter_definitely_empty_compiled(
                &id,
                &snap_ev,
                &compiled_miss,
                &filter_miss,
            ));
            match mode {
                "evict_index" => {
                    cache.evict_index(&id);
                }
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&id]);
                    cache.evict_indexes(&set);
                }
                _ => {
                    cache.evict_tenant(&id.tenant);
                }
            }
            assert!(
                !cache.cached_shard_filter_definitely_empty_compiled(
                    &id,
                    &snap_ev,
                    &compiled_miss,
                    &filter_miss,
                ),
                "{mode} must clear shard_filter_summaries"
            );
        }

        // Zero-budget cache disables shard_filter_summaries.
        let zero_cache = SnapshotCache::new(0, Arc::new(NoopFactory), Arc::new(UnitObserver));
        assert_eq!(zero_cache.shard_filter_summaries.budget, 0);
    }

    #[tokio::test]
    async fn shard_filter_summary_charge_excludes_checkpoint_key_bytes() {
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        let make_cache = |obj_key: String| {
            let id = IndexId {
                tenant: "t".into(),
                index: "idx".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: obj_key,
                    sha256: "a".repeat(64),
                    bytes: 64,
                },
            };
            let key = CheckpointKey::new(id, schema, manifest);
            let cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            let view = Arc::new(super::TestSummaryView {
                packed: true,
                has_delta: Some(false),
                pages: Vec::new(),
                obj: ObjectRef {
                    key: "p0".into(),
                    sha256: "b".repeat(64),
                    bytes: 16,
                },
            });
            let summary = cache::CachedShardFilterSummary::from_view(view.as_ref());
            let charge = summary.charge();
            assert!(
                cache
                    .shard_filter_summaries
                    .try_remember_if(key, summary, charge, || true)
            );
            cache.stats()
        };

        let short_key = "k".repeat(8);
        let long_key = "k".repeat(520);
        let short_stats = make_cache(short_key.clone());
        let long_stats = make_cache(long_key.clone());

        assert_eq!(
            short_stats.centroid_directories_bytes, long_stats.centroid_directories_bytes,
            "summary charge must not double-count checkpoint key heap bytes"
        );
        assert_eq!(short_stats.live_bytes, long_stats.live_bytes);
        assert_eq!(
            long_stats.key_bytes - short_stats.key_bytes,
            long_key.capacity() - short_key.capacity(),
            "key_bytes must capture the exact checkpoint key length delta"
        );
    }

    #[tokio::test]
    async fn foreground_directory_hydration_fenced_against_concurrent_eviction() {
        use s3v_filter::Filter;
        use s3v_format::checkpoint::{CompiledPageFilter, PageFilter};
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct EmptyAggView {
            agg: PageFilter,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for EmptyAggView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                false
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                Some(&self.agg)
            }
            fn packed_totals(&self) -> Option<(usize, u64, u64)> {
                Some((1, 1, 1))
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct GatedFactory {
            entered: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
            view: ProtectedView,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for GatedFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                self.entered.notify_one();
                self.release.notified().await;
                Ok(Arc::clone(&self.view))
            }
        }

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let filter_miss = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(999),
        };
        let compiled_miss = CompiledPageFilter::compile(&filter_miss);

        for evict_mode in ["evict_index", "evict_tenant"] {
            let id = IndexId {
                tenant: format!("fence-{evict_mode}"),
                index: "idx".into(),
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 50,
                object: ObjectRef {
                    key: "checkpoints/1/manifest".into(),
                    sha256: "c".repeat(64),
                    bytes: 128,
                },
            };
            let snap = Snapshot {
                wal_floor: 50,
                schema: schema.clone(),
                cursor: 50,
                wal: Vec::new(),
                manifest: Some(manifest.clone()),
                slot_cut: None,
            };
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest);
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let factory = Arc::new(GatedFactory {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                view: Arc::new(EmptyAggView {
                    agg: PageFilter::default(),
                }),
            });
            let cache = Arc::new(SnapshotCache::new(
                4 * 1024 * 1024,
                factory,
                Arc::new(UnitObserver),
            ));
            let cache_task = Arc::clone(&cache);
            let key_task = key.clone();
            let handle =
                tokio::spawn(
                    async move { cache_task.centroid_directory(&EmptyStore, &key_task).await },
                );

            tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .expect("hydration entered");
            match evict_mode {
                "evict_index" => {
                    cache.evict_index(&id);
                }
                _ => {
                    cache.evict_tenant(&id.tenant);
                }
            }
            release.notify_one();

            let loaded = tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .expect("hydration task finished")
                .expect("join ok")
                .expect("active caller still receives hydrated view");
            assert!(loaded.packed());
            assert!(
                cache.centroid_directories.peek_ref(&key).is_none(),
                "{evict_mode}: centroid_directories must not be repopulated after eviction"
            );
            assert!(
                cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{evict_mode}: shard_filter_summaries must not be repopulated after eviction"
            );
            assert!(
                !cache.cached_shard_filter_definitely_empty_compiled(
                    &id,
                    &snap,
                    &compiled_miss,
                    &filter_miss,
                ),
                "{evict_mode}: evicted summary must not answer pruning lookup"
            );
        }
    }

    #[tokio::test]
    async fn l0_filter_summaries_lifecycle_eviction_accounting_and_race_fence() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use tokio::sync::Notify;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct L0Factory {
            view: Arc<dyn ProtectedCheckpointView>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for L0Factory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
                _keys: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
                _after: &str,
                _limit: usize,
                _changed: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
        }

        struct L0View {
            loads: AtomicUsize,
            entered: Option<Arc<Notify>>,
            release: Option<Arc<Notify>>,
            cluster_val: i64,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for L0View {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _ordinal: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                static CENTERS: std::sync::LazyLock<Vec<Vec<f64>>> =
                    std::sync::LazyLock::new(|| vec![vec![0.0, 0.0], vec![1.0, 0.0]]);
                Some(&CENTERS)
            }
            fn hierarchical_l0_count(&self) -> usize {
                2
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.loads.fetch_add(1, SeqCst);
                if let (Some(entered), Some(release)) = (&self.entered, &self.release) {
                    entered.notify_one();
                    release.notified().await;
                }
                let val = if l0 == 0 { self.cluster_val } else { 99 };
                let mut hints = s3v_index::centroid_blocks::ClusterFilterHints::default();
                let meta = BTreeMap::from([("cluster".into(), serde_json::json!(val))]);
                hints.observe_metadata(&meta);
                let term = s3v_format::checkpoint::term("cluster", &serde_json::json!(val));
                Ok(Arc::new(HierarchicalL1Partition::new(
                    l0,
                    vec![s3v_index::centroid_blocks::Cluster {
                        center: vec![0.0, 0.0],
                        pages: Vec::new(),
                        encoding: None,
                        rerank_pages: Vec::new(),
                        filter_terms: Some(vec![term]),
                        filter_hints: Some(hints),
                        colocated_rerank: false,
                        columnar_rerank_meta: Vec::new(),
                        posting_row_offsets: Vec::new(),
                        rerank_range_descriptors: Vec::new(),
                    }],
                    None,
                    false,
                )))
            }
            async fn read_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _ordinal: usize,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _reference: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let id = IndexId {
            tenant: "t-l0".into(),
            index: "idx-l0".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 0,
            object: ObjectRef {
                key: "m-l0".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let view = Arc::new(L0View {
            loads: AtomicUsize::new(0),
            entered: None,
            release: None,
            cluster_val: 7,
        });
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(L0Factory {
                view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        let f_match = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(7),
        };
        let f_miss = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(42),
        };
        let c_match = s3v_format::checkpoint::CompiledPageFilter::compile(&f_match);
        let c_miss = s3v_format::checkpoint::CompiledPageFilter::compile(&f_miss);

        let f_99 = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(99),
        };
        let c_99 = s3v_format::checkpoint::CompiledPageFilter::compile(&f_99);

        // Extra-filter load: l0=1 misses filter -> summary stored, L1 partition NOT cached.
        let _ = cache
            .hierarchical_l1_partition_for_extra_filter(
                &EmptyStore,
                view.as_ref(),
                &key,
                1,
                &f_match,
            )
            .await
            .unwrap();
        assert!(cache.cached_hierarchical_l1_partition(&key, 1).is_none());
        assert!(cache.cached_l0_filter_definitely_empty(&key, 1, &c_match, &f_match));
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 1, &c_99, &f_99));

        // Extra-filter load: l0=0 matches filter -> BOTH summary and L1 partition cached.
        let _ = cache
            .hierarchical_l1_partition_for_extra_filter(
                &EmptyStore,
                view.as_ref(),
                &key,
                0,
                &f_match,
            )
            .await
            .unwrap();
        assert!(cache.cached_hierarchical_l1_partition(&key, 0).is_some());
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 0, &c_match, &f_match));
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_miss, &f_miss));

        // Stats and resident_inventory account for l0_filter_summaries.
        let stats = cache.stats();
        assert!(stats.total_bytes > 0 && stats.live_bytes >= stats.total_bytes);
        assert!(
            cache
                .resident_inventory()
                .iter()
                .any(|e| e.tier == "l0_filter_summaries")
        );

        // Surviving hierarchical_l1_partitions eviction.
        assert_eq!(cache.hierarchical_l1_partitions.evict_index(&id), 1);
        assert!(cache.cached_hierarchical_l1_partition(&key, 0).is_none());
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_miss, &f_miss));

        // Eviction modes clear l0_filter_summaries.
        for mode in ["evict_index", "evict_indexes", "evict_tenant"] {
            let _ = cache
                .hierarchical_l1_partition(&EmptyStore, view.as_ref(), &key, 0)
                .await
                .unwrap();
            assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_miss, &f_miss));
            match mode {
                "evict_index" => {
                    cache.evict_index(&id);
                }
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&id]);
                    cache.evict_indexes(&set);
                }
                _ => {
                    cache.evict_tenant(&id.tenant);
                }
            }
            assert!(
                !cache.cached_l0_filter_definitely_empty(&key, 0, &c_miss, &f_miss),
                "{mode} must clear l0_filter_summaries"
            );
        }

        // Zero-budget cache disables l0_filter_summaries; per-tenant budget sets cap.
        let zero = SnapshotCache::new(
            0,
            Arc::new(L0Factory {
                view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        assert_eq!(zero.l0_filter_summaries.budget, 0);
        let mut tenant_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(L0Factory {
                view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        assert_eq!(tenant_cache.l0_filter_summaries.per_tenant_budget, None);
        tenant_cache.set_per_tenant_budget(512 * 1024);
        let l0_tenant_cap = tenant_cache
            .l0_filter_summaries
            .per_tenant_budget
            .expect("per-tenant cap set");
        assert!(l0_tenant_cap > 0 && l0_tenant_cap < tenant_cache.l0_filter_summaries.budget);
        let noisy_id = IndexId {
            tenant: "noisy".into(),
            index: "idx".into(),
        };
        let quiet_id = IndexId {
            tenant: "quiet".into(),
            index: "idx".into(),
        };
        let noisy_ckpt = Arc::new(CheckpointKey::new(
            noisy_id,
            key.schema.clone(),
            key.manifest.clone(),
        ));
        let quiet_ckpt = Arc::new(CheckpointKey::new(
            quiet_id,
            key.schema.clone(),
            key.manifest.clone(),
        ));
        let part_match = cache
            .hierarchical_l1_partition(&EmptyStore, view.as_ref(), &key, 0)
            .await
            .unwrap();
        let summary_sample = super::cache::CachedL0FilterSummary::from_partition(&part_match);
        let entry_charge = (l0_tenant_cap / 2).max(summary_sample.charge());
        let quiet_key = HierarchicalPartitionKey {
            checkpoint: quiet_ckpt,
            l0: 0,
        };
        tenant_cache.l0_filter_summaries.remember(
            quiet_key.clone(),
            summary_sample.clone(),
            entry_charge,
        );
        let noisy_keys: Vec<_> = (0..4usize)
            .map(|l0| {
                let pk = HierarchicalPartitionKey {
                    checkpoint: Arc::clone(&noisy_ckpt),
                    l0,
                };
                tenant_cache.l0_filter_summaries.remember(
                    pk.clone(),
                    summary_sample.clone(),
                    entry_charge,
                );
                pk
            })
            .collect();
        assert!(tenant_cache.l0_filter_summaries.tenant_bytes("noisy") <= l0_tenant_cap);
        assert!(
            tenant_cache
                .l0_filter_summaries
                .peek_ref(&noisy_keys[0])
                .is_none(),
            "oldest noisy L0 summary must be evicted under per-tenant budget"
        );
        assert!(
            tenant_cache
                .l0_filter_summaries
                .peek_ref(&quiet_key)
                .is_some(),
            "quiet tenant L0 summary must survive noisy tenant eviction"
        );

        // In-flight eviction race fence prevents repopulating l0_filter_summaries.
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let gated_view = Arc::new(L0View {
            loads: AtomicUsize::new(0),
            entered: Some(Arc::clone(&entered)),
            release: Some(Arc::clone(&release)),
            cluster_val: 7,
        });
        let race_cache = Arc::new(SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(L0Factory {
                view: Arc::clone(&gated_view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        ));
        let rc = Arc::clone(&race_cache);
        let gv = Arc::clone(&gated_view);
        let rk = key.clone();
        let handle = tokio::spawn(async move {
            rc.hierarchical_l1_partition(&EmptyStore, gv.as_ref(), &rk, 0)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("l1 load entered");
        race_cache.evict_index(&id);
        release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("join finished")
            .expect("join ok")
            .expect("load ok");
        assert!(
            race_cache
                .cached_hierarchical_l1_partition(&key, 0)
                .is_none()
        );
        assert!(!race_cache.cached_l0_filter_definitely_empty(&key, 0, &c_miss, &f_miss));

        // Explicit eviction clears source caches before derived summaries and bumps generation
        // after source eviction across all three entry points and both derived summary caches.
        let part_key = HierarchicalPartitionKey {
            checkpoint: Arc::new(key.clone()),
            l0: 0,
        };
        let l0_part = part_match.as_ref().clone();
        for mode in ["evict_index", "evict_indexes", "evict_tenant"] {
            let (paused_tx, paused_rx) = std::sync::mpsc::channel();
            let (resume_tx, resume_rx) = std::sync::mpsc::channel();
            let resume_rx = std::sync::Mutex::new(resume_rx);
            let mut order_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(L0Factory {
                    view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            order_cache.after_source_evict_hook = Some(Arc::new(move || {
                let _ = paused_tx.send(());
                let _ = resume_rx
                    .lock()
                    .expect("resume lock")
                    .recv_timeout(Duration::from_secs(5));
            }));
            let order_cache = Arc::new(order_cache);
            order_cache.hierarchical_l1_partitions.remember(
                part_key.clone(),
                l0_part.clone(),
                1024,
            );
            order_cache.centroid_directories.remember(
                key.clone(),
                Arc::clone(&view) as ProtectedView,
                1024,
            );
            order_cache
                .l0_filter_summaries
                .invalidate_key_if(&part_key, || true);
            order_cache
                .shard_filter_summaries
                .invalidate_key_if(&key, || true);
            let oc = Arc::clone(&order_cache);
            let evict_id = id.clone();
            let evict_thread = std::thread::spawn(move || match mode {
                "evict_index" => oc.evict_index(&evict_id),
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&evict_id]);
                    oc.evict_indexes(&set)
                }
                _ => oc.evict_tenant(&evict_id.tenant),
            });
            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("{mode} paused after source eviction"));
            assert!(
                order_cache
                    .hierarchical_l1_partitions
                    .peek_ref(&part_key)
                    .is_none(),
                "{mode}: source L1 partition must be evicted before derived summaries"
            );
            assert!(
                order_cache.centroid_directories.peek_ref(&key).is_none(),
                "{mode}: source centroid directory must be evicted before derived summaries"
            );
            let gen_mid = order_cache.eviction_generation();
            let mid_valid = || order_cache.eviction_generation() == gen_mid;
            order_cache.remember_l0_filter_summary_if(part_key.clone(), &l0_part, gen_mid);
            super::cache::remember_shard_filter_summary_if(
                &order_cache.shard_filter_summaries,
                &order_cache.shard_hint_upgrades,
                &key,
                view.as_ref(),
                &mid_valid,
            );
            order_cache.maybe_upgrade_shard_filter_summary_from_l0(&key, view.as_ref(), gen_mid);
            assert!(
                order_cache
                    .l0_filter_summaries
                    .peek_ref(&part_key)
                    .is_some(),
                "{mode}: L0 summary must be admitted during pause before eviction resumes"
            );
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_some(),
                "{mode}: shard summary must be admitted during pause before eviction resumes"
            );
            resume_tx.send(()).expect("resume eviction");
            let _ = evict_thread.join().expect("eviction joined");
            assert!(
                order_cache
                    .l0_filter_summaries
                    .peek_ref(&part_key)
                    .is_none(),
                "{mode}: L0 summary published during eviction pause must be cleared"
            );
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: shard summary published during eviction pause must be cleared"
            );
            order_cache.remember_l0_filter_summary_if(part_key.clone(), &l0_part, gen_mid);
            super::cache::remember_shard_filter_summary_if(
                &order_cache.shard_filter_summaries,
                &order_cache.shard_hint_upgrades,
                &key,
                view.as_ref(),
                &mid_valid,
            );
            order_cache.maybe_upgrade_shard_filter_summary_from_l0(&key, view.as_ref(), gen_mid);
            assert!(
                order_cache
                    .l0_filter_summaries
                    .peek_ref(&part_key)
                    .is_none(),
                "{mode}: intermediate generation must fence L0 summary after second bump"
            );
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: intermediate generation must fence shard summary after second bump"
            );
        }

        // Also verify the interval strictly between L0 summary eviction and shard summary
        // eviction AND a viable L0->shard upgrade paused after collecting L0 summaries:
        // first confirm an unfenced upgrade succeeds, then verify eviction fences it across
        // all three entry points.
        let mut l0_hints_part = l0_part.clone();
        let mut h = s3v_index::centroid_blocks::ClusterFilterHints::default();
        h.observe_metadata(&BTreeMap::from([("cluster".into(), serde_json::json!(1))]));
        for c in &mut l0_hints_part.clusters {
            c.filter_hints = Some(h.clone());
        }
        let viable_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(L0Factory {
                view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        let gen_ok = viable_cache.eviction_generation();
        for l0 in 0..view.hierarchical_l0_count() {
            viable_cache.remember_l0_filter_summary_if(
                HierarchicalPartitionKey {
                    checkpoint: Arc::new(key.clone()),
                    l0,
                },
                &l0_hints_part,
                gen_ok,
            );
        }
        viable_cache.maybe_upgrade_shard_filter_summary_from_l0(&key, view.as_ref(), gen_ok);
        let impossible_cluster = s3v_filter::Filter::Gt {
            field: "cluster".into(),
            value: serde_json::Number::from(99),
        };
        assert!(
            viable_cache.cached_shard_filter_base_hints_definitely_empty(&key, &impossible_cluster),
            "unfenced viable L0->shard upgrade must publish merged_hints"
        );

        for mode in ["evict_index", "evict_indexes", "evict_tenant"] {
            // Pause upgrade AFTER collecting L0 summaries and BEFORE publication, run eviction
            // to completion, then resume upgrade and assert eviction fenced publication.
            let (paused_tx, paused_rx) = std::sync::mpsc::channel();
            let (resume_tx, resume_rx) = std::sync::mpsc::channel();
            let resume_rx = std::sync::Mutex::new(resume_rx);
            let mut fence_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(L0Factory {
                    view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            fence_cache.on_shard_upgrade_before_publish_hook = Some(Arc::new(move || {
                let _ = paused_tx.send(());
                let _ = resume_rx
                    .lock()
                    .expect("resume lock")
                    .recv_timeout(Duration::from_secs(5));
            }));
            let fence_cache = Arc::new(fence_cache);
            let gen_init = fence_cache.eviction_generation();
            for l0 in 0..view.hierarchical_l0_count() {
                fence_cache.remember_l0_filter_summary_if(
                    HierarchicalPartitionKey {
                        checkpoint: Arc::new(key.clone()),
                        l0,
                    },
                    &l0_hints_part,
                    gen_init,
                );
            }
            let fc_up = Arc::clone(&fence_cache);
            let key_up = key.clone();
            let view_up = Arc::clone(&view);
            let upgrade_thread = std::thread::spawn(move || {
                fc_up.maybe_upgrade_shard_filter_summary_from_l0(
                    &key_up,
                    view_up.as_ref(),
                    gen_init,
                );
            });
            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("{mode} paused before shard upgrade publish"));
            match mode {
                "evict_index" => fence_cache.evict_index(&id),
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&id]);
                    fence_cache.evict_indexes(&set)
                }
                _ => fence_cache.evict_tenant(&id.tenant),
            };
            resume_tx.send(()).expect("resume upgrade");
            upgrade_thread.join().expect("upgrade joined");
            assert!(
                fence_cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: in-flight upgrade must be fenced by eviction"
            );

            // Also pause eviction strictly between L0 summary clear and shard summary clear.
            let (paused_tx, paused_rx) = std::sync::mpsc::channel();
            let (resume_tx, resume_rx) = std::sync::mpsc::channel();
            let resume_rx = std::sync::Mutex::new(resume_rx);
            let mut order_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(L0Factory {
                    view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            order_cache.after_l0_summary_evict_hook = Some(Arc::new(move || {
                let _ = paused_tx.send(());
                let _ = resume_rx
                    .lock()
                    .expect("resume lock")
                    .recv_timeout(Duration::from_secs(5));
            }));
            let order_cache = Arc::new(order_cache);
            let gen_init = order_cache.eviction_generation();
            for l0 in 0..view.hierarchical_l0_count() {
                order_cache.remember_l0_filter_summary_if(
                    HierarchicalPartitionKey {
                        checkpoint: Arc::new(key.clone()),
                        l0,
                    },
                    &l0_hints_part,
                    gen_init,
                );
            }
            let init_valid = || order_cache.eviction_generation() == gen_init;
            super::cache::remember_shard_filter_summary_if(
                &order_cache.shard_filter_summaries,
                &order_cache.shard_hint_upgrades,
                &key,
                view.as_ref(),
                &init_valid,
            );
            let oc = Arc::clone(&order_cache);
            let evict_id = id.clone();
            let evict_thread = std::thread::spawn(move || match mode {
                "evict_index" => oc.evict_index(&evict_id),
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&evict_id]);
                    oc.evict_indexes(&set)
                }
                _ => oc.evict_tenant(&evict_id.tenant),
            });
            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("{mode} paused after L0 summary eviction"));
            assert!(
                order_cache
                    .l0_filter_summaries
                    .peek_ref(&part_key)
                    .is_none(),
                "{mode}: L0 summaries must be evicted before final generation bump"
            );
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_some(),
                "{mode}: shard summary is cleared after final generation bump"
            );
            let gen_mid = order_cache.eviction_generation();
            order_cache.maybe_upgrade_shard_filter_summary_from_l0(&key, view.as_ref(), gen_mid);
            resume_tx.send(()).expect("resume eviction");
            let _ = evict_thread.join().expect("eviction joined");
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: shard summary must not survive after eviction returns"
            );
            order_cache.maybe_upgrade_shard_filter_summary_from_l0(&key, view.as_ref(), gen_mid);
            assert!(
                order_cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: intermediate generation must fence shard upgrade after final bump"
            );
        }
    }

    #[tokio::test]
    async fn open_canonical_view_for_filtered_probe_coalesces_and_avoids_dir_bloat() {
        use super::cache::FilteredProbeView;
        use s3v_format::checkpoint::PageFilter;
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use tokio::sync::Notify;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct ProbeView {
            agg: PageFilter,
            coord_calls: AtomicUsize,
            l0_count: usize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ProbeView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _ordinal: usize, filter: &s3v_filter::Filter) -> bool {
                self.agg.may_match(filter)
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                Some(&self.agg)
            }
            fn page_filter_bits(&self, _ordinal: usize) -> Option<&PageFilter> {
                Some(&self.agg)
            }
            fn page_identity(&self, _ordinal: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_count
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn with_centroid_coordinates(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Arc<dyn ProtectedCheckpointView>>> {
                self.coord_calls.fetch_add(1, SeqCst);
                Ok(None)
            }
            async fn read_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _ordinal: usize,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _reference: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct ProbeFactory {
            view: Arc<ProbeView>,
            open_calls: AtomicUsize,
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for ProbeFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
                _keys: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
                _after: &str,
                _limit: usize,
                _changed: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.open_calls.fetch_add(1, SeqCst);
                self.entered.notify_one();
                self.release.notified().await;
                Ok(Arc::clone(&self.view) as Arc<dyn ProtectedCheckpointView>)
            }
            async fn open_canonical_view(
                &self,
                _store: SnapshotReadRef<'_>,
                _id: &IndexId,
                _schema: &IndexSchema,
                _manifest: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.open_calls.fetch_add(1, SeqCst);
                self.entered.notify_one();
                self.release.notified().await;
                Ok(Arc::clone(&self.view) as Arc<dyn ProtectedCheckpointView>)
            }
        }

        let id = IndexId {
            tenant: "t-probe".into(),
            index: "idx-probe".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 0,
            object: ObjectRef {
                key: "m-probe".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snap = Snapshot {
            schema,
            manifest: Some(manifest),
            wal_floor: 0,
            cursor: 0,
            slot_cut: None,
            wal: Vec::new(),
        };
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let view = Arc::new(ProbeView {
            agg: PageFilter::default(),
            coord_calls: AtomicUsize::new(0),
            l0_count: 4,
        });
        let factory = Arc::new(ProbeFactory {
            view: Arc::clone(&view),
            open_calls: AtomicUsize::new(0),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads = true;
        let cache = Arc::new(cache);

        let c1 = Arc::clone(&cache);
        let k1 = key.clone();
        let h1 = tokio::spawn(async move {
            c1.open_canonical_view_for_filtered_probe(&EmptyStore, &k1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("first open entered");
        let c2 = Arc::clone(&cache);
        let k2 = key.clone();
        let h2 = tokio::spawn(async move {
            c2.open_canonical_view_for_filtered_probe(&EmptyStore, &k2)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            cache.canonical_manifest_loads.wait_for_overlaps(1),
        )
        .await
        .expect("timed out waiting for filtered probe flight overlap");
        release.notify_one();
        let r1 = tokio::time::timeout(Duration::from_secs(5), h1)
            .await
            .expect("h1 finished")
            .expect("h1 join ok")
            .expect("h1 ok");
        let r2 = tokio::time::timeout(Duration::from_secs(5), h2)
            .await
            .expect("h2 finished")
            .expect("h2 join ok")
            .expect("h2 ok");
        assert!(matches!(r1, FilteredProbeView::ManifestOnly(_, _, _)));
        assert!(matches!(r2, FilteredProbeView::ManifestOnly(_, _, _)));
        drop(r2);
        assert_eq!(
            factory.open_calls.load(SeqCst),
            1,
            "must coalesce concurrent probes"
        );
        assert_eq!(
            view.coord_calls.load(SeqCst),
            0,
            "probe must never hydrate coords"
        );
        assert_eq!(cache.centroid_directories.bytes(), 0);
        assert_eq!(cache.packed_manifests.bytes(), 0);
        assert!(cache.shard_filter_summaries.peek_ref(&key).is_some());

        let f_miss = s3v_filter::Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(1),
        };
        let c_miss = s3v_format::checkpoint::CompiledPageFilter::compile(&f_miss);
        assert!(cache.cached_shard_filter_definitely_empty_compiled(&id, &snap, &c_miss, &f_miss));

        // Upgrading a matching probe view preserves its generation and does not re-open manifest.
        let FilteredProbeView::ManifestOnly(manifest_view, gen_before, manifest_lease) = r1 else {
            unreachable!()
        };
        let _ = cache
            .upgrade_filtered_probe_to_directory(
                &EmptyStore,
                &key,
                manifest_view,
                gen_before,
                manifest_lease,
            )
            .await
            .unwrap();
        assert_eq!(
            factory.open_calls.load(SeqCst),
            1,
            "upgrade must reuse manifest view"
        );
        assert_eq!(view.coord_calls.load(SeqCst), 1);
        assert!(cache.cached_centroid_directory(&key).is_some());

        // Mixed concurrent filtered + ordinary cold loads share one open_canonical_view call.
        cache.evict_index(&id);
        factory.open_calls.store(0, SeqCst);
        view.coord_calls.store(0, SeqCst);
        let overlaps_before = cache.canonical_manifest_loads.telemetry().overlaps;
        let cm1 = Arc::clone(&cache);
        let km1 = key.clone();
        let hm1 = tokio::spawn(async move {
            cm1.open_canonical_view_for_filtered_probe(&EmptyStore, &km1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("mixed filtered open entered");
        let cm2 = Arc::clone(&cache);
        let km2 = key.clone();
        let hm2 =
            tokio::spawn(async move { cm2.centroid_directory_tracked(&EmptyStore, &km2).await });
        tokio::time::timeout(
            Duration::from_secs(5),
            cache
                .canonical_manifest_loads
                .wait_for_overlaps(overlaps_before + 1),
        )
        .await
        .expect("timed out waiting for mixed manifest flight overlap");
        release.notify_one();
        let rm1 = tokio::time::timeout(Duration::from_secs(5), hm1)
            .await
            .expect("hm1 finished")
            .expect("hm1 join ok")
            .expect("hm1 ok");
        let _rm2 = tokio::time::timeout(Duration::from_secs(5), hm2)
            .await
            .expect("hm2 finished")
            .expect("hm2 join ok")
            .expect("hm2 ok");
        assert!(matches!(rm1, FilteredProbeView::ManifestOnly(_, _, _)));
        drop(rm1);
        assert_eq!(
            factory.open_calls.load(SeqCst),
            1,
            "mixed callers share manifest load"
        );
        assert_eq!(view.coord_calls.load(SeqCst), 1);

        // Eviction during filtered probe blocks both summary and subsequent upgrade admission.
        cache.evict_index(&id);
        factory.open_calls.store(0, SeqCst);
        view.coord_calls.store(0, SeqCst);
        let ce = Arc::clone(&cache);
        let ke = key.clone();
        let he = tokio::spawn(async move {
            ce.open_canonical_view_for_filtered_probe(&EmptyStore, &ke)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("eviction probe open entered");
        cache.evict_index(&id);
        release.notify_one();
        let re = tokio::time::timeout(Duration::from_secs(5), he)
            .await
            .expect("he finished")
            .expect("he join ok")
            .expect("he ok");
        let FilteredProbeView::ManifestOnly(stale_view, stale_gen, stale_lease) = re else {
            unreachable!()
        };
        assert!(cache.shard_filter_summaries.peek_ref(&key).is_none());
        let _ = cache
            .upgrade_filtered_probe_to_directory(
                &EmptyStore,
                &key,
                stale_view,
                stale_gen,
                stale_lease,
            )
            .await
            .unwrap();
        assert!(
            cache.centroid_directories.peek_ref(&key).is_none(),
            "stale upgraded view must not repopulate centroid_directories after eviction"
        );
        assert!(
            cache.shard_filter_summaries.peek_ref(&key).is_none(),
            "stale upgraded view must not repopulate shard_filter_summaries after eviction"
        );

        // Eviction during packed_manifest_tracked and canonical_view_for_planning fences both caches.
        for mode in ["packed_manifest_tracked", "canonical_view_for_planning"] {
            cache.evict_index(&id);
            let cp = Arc::clone(&cache);
            let kp = key.clone();
            let hp = tokio::spawn(async move {
                match mode {
                    "packed_manifest_tracked" => cp
                        .packed_manifest_tracked(&EmptyStore, kp)
                        .await
                        .map(|_| ()),
                    _ => cp
                        .canonical_view_for_planning(&EmptyStore, &kp)
                        .await
                        .map(|_| ()),
                }
            });
            tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .expect("manifest load entered");
            cache.evict_index(&id);
            release.notify_one();
            tokio::time::timeout(Duration::from_secs(5), hp)
                .await
                .expect("hp finished")
                .expect("hp join ok")
                .expect("hp ok");
            assert!(
                cache.packed_manifests.peek_ref(&key).is_none(),
                "{mode}: evicted packed_manifests must not be repopulated"
            );
            assert!(
                cache.shard_filter_summaries.peek_ref(&key).is_none(),
                "{mode}: evicted shard_filter_summaries must not be repopulated"
            );
        }

        // Direct probe path when share_checkpoint_loads == false populates summary without
        // directory bloat and enforces eviction fencing.
        let mut unshared_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::new(UnitObserver),
        );
        unshared_cache.share_checkpoint_loads = false;
        let unshared = Arc::new(unshared_cache);
        let u1 = Arc::clone(&unshared);
        let ku1 = key.clone();
        factory.open_calls.store(0, SeqCst);
        let hu1 = tokio::spawn(async move {
            u1.open_canonical_view_for_filtered_probe(&EmptyStore, &ku1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("unshared probe entered");
        release.notify_one();
        let ru1 = tokio::time::timeout(Duration::from_secs(5), hu1)
            .await
            .expect("hu1 finished")
            .expect("hu1 join ok")
            .expect("hu1 ok");
        assert!(matches!(ru1, FilteredProbeView::ManifestOnly(_, _, _)));
        assert_eq!(unshared.centroid_directories.bytes(), 0);
        assert_eq!(unshared.packed_manifests.bytes(), 0);
        assert!(unshared.shard_filter_summaries.peek_ref(&key).is_some());

        unshared.evict_index(&id);
        let u2 = Arc::clone(&unshared);
        let ku2 = key.clone();
        let hu2 = tokio::spawn(async move {
            u2.open_canonical_view_for_filtered_probe(&EmptyStore, &ku2)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("unshared evicted probe entered");
        unshared.evict_index(&id);
        release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), hu2)
            .await
            .expect("hu2 finished")
            .expect("hu2 join ok")
            .expect("hu2 ok");
        assert!(unshared.shard_filter_summaries.peek_ref(&key).is_none());

        // Concurrent planning + filtered probe share one open_canonical_view call.
        cache.evict_index(&id);
        factory.open_calls.store(0, SeqCst);
        let plan_overlaps_before = cache.canonical_manifest_loads.telemetry().overlaps;
        let cp1 = Arc::clone(&cache);
        let kp1 = key.clone();
        let hp1 = tokio::spawn(async move {
            cp1.open_canonical_view_for_filtered_probe(&EmptyStore, &kp1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("planning+probe open entered");
        let cp2 = Arc::clone(&cache);
        let kp2 = key.clone();
        let hp2 = tokio::spawn(async move {
            cp2.canonical_view_for_planning_at_gen(&EmptyStore, &kp2)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            cache
                .canonical_manifest_loads
                .wait_for_overlaps(plan_overlaps_before + 1),
        )
        .await
        .expect("timed out waiting for planning+probe manifest flight overlap");
        release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), hp1)
            .await
            .expect("hp1 finished")
            .expect("hp1 join ok")
            .expect("hp1 ok");
        let _ = tokio::time::timeout(Duration::from_secs(5), hp2)
            .await
            .expect("hp2 finished")
            .expect("hp2 join ok")
            .expect("hp2 ok");
        assert_eq!(
            factory.open_calls.load(SeqCst),
            1,
            "planning + filtered probe must share one canonical manifest load"
        );

        // Post-eviction planning waiter inherits leader's originating generation and cannot
        // republish directory or summary after upgrading.
        cache.evict_index(&id);
        let gen_a = cache.eviction_generation();
        let waiter_overlaps_before = cache.canonical_manifest_loads.telemetry().overlaps;
        let wa = Arc::clone(&cache);
        let ka = key.clone();
        let ha = tokio::spawn(async move {
            wa.canonical_view_for_planning_at_gen(&EmptyStore, &ka)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("leader planning open entered");
        cache.evict_index(&id);
        assert!(cache.eviction_generation() > gen_a);
        let wb = Arc::clone(&cache);
        let kb = key.clone();
        let hb = tokio::spawn(async move {
            wb.canonical_view_for_planning_at_gen(&EmptyStore, &kb)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            cache
                .canonical_manifest_loads
                .wait_for_overlaps(waiter_overlaps_before + 1),
        )
        .await
        .expect("timed out waiting for post-eviction planning waiter overlap");
        release.notify_one();
        let (_, leader_gen) = tokio::time::timeout(Duration::from_secs(5), ha)
            .await
            .expect("ha finished")
            .expect("ha join ok")
            .expect("ha ok");
        let (waiter_view, waiter_gen) = tokio::time::timeout(Duration::from_secs(5), hb)
            .await
            .expect("hb finished")
            .expect("hb join ok")
            .expect("hb ok");
        assert_eq!(leader_gen, gen_a);
        assert_eq!(waiter_gen, gen_a);
        let _ = cache
            .centroid_directory_from_view_at_gen(
                &EmptyStore,
                &key,
                Some((waiter_view.as_ref().clone(), waiter_gen)),
            )
            .await
            .unwrap();
        assert!(cache.packed_manifests.peek_ref(&key).is_none());
        assert!(cache.centroid_directories.peek_ref(&key).is_none());
        assert!(cache.shard_filter_summaries.peek_ref(&key).is_none());

        // invalidate_key_if checks predicate under the stripe lock before removal.
        cache
            .packed_record_manifests
            .remember(key.clone(), None, 1024);
        assert!(
            !cache
                .packed_record_manifests
                .invalidate_key_if(&key, || false)
        );
        assert!(cache.packed_record_manifests.peek_ref(&key).is_some());
        assert!(
            cache
                .packed_record_manifests
                .invalidate_key_if(&key, || true)
        );
        assert!(cache.packed_record_manifests.peek_ref(&key).is_none());

        // Manifest failure during centroid_directory_tracked records only HydrationStage::Manifest.
        struct FailManifestFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for FailManifestFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Err(crate::QueryError::Dependency("manifest down".into()))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Err(crate::QueryError::Dependency("manifest down".into()))
            }
        }
        let fail_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(FailManifestFactory),
            Arc::new(UnitObserver),
        );
        let err = fail_cache
            .centroid_directory_tracked(&EmptyStore, &key)
            .await;
        assert!(matches!(err, Err(crate::QueryError::Dependency(_))));
        let fail_stats = fail_cache.stats().hydration_failures_by_stage;
        assert_eq!(
            fail_stats.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Dependency as usize],
            1
        );
        assert_eq!(
            fail_stats.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Dependency as usize],
            0
        );

        // Non-packed directory waiter after eviction inherits originating generation.
        struct GatedCoordView {
            entered: Arc<Notify>,
            release: Arc<Notify>,
            gate_once: std::sync::atomic::AtomicBool,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for GatedCoordView {
            fn packed(&self) -> bool {
                false
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn with_centroid_coordinates(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<Arc<dyn ProtectedCheckpointView>>> {
                if self.gate_once.swap(false, SeqCst) {
                    self.entered.notify_one();
                    self.release.notified().await;
                }
                Ok(None)
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct SimpleFactory {
            view: ProtectedView,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for SimpleFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
        }
        let c_entered = Arc::new(Notify::new());
        let c_release = Arc::new(Notify::new());
        let coord_view = Arc::new(GatedCoordView {
            entered: Arc::clone(&c_entered),
            release: Arc::clone(&c_release),
            gate_once: std::sync::atomic::AtomicBool::new(true),
        });
        let mut dir_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: coord_view as ProtectedView,
            }),
            Arc::new(UnitObserver),
        );
        dir_cache.share_checkpoint_loads = true;
        dir_cache.packed_manifests.remember(key.clone(), None, 1024);
        let dir_cache = Arc::new(dir_cache);
        let dir_gen_a = dir_cache.eviction_generation();
        let d_overlaps_before = dir_cache.centroid_directory_loads.telemetry().overlaps;
        let da = Arc::clone(&dir_cache);
        let dka = key.clone();
        let dha = tokio::spawn(async move {
            da.canonical_view_for_planning_at_gen(&EmptyStore, &dka)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), c_entered.notified())
            .await
            .expect("coord hydration entered");
        dir_cache.evict_index(&id);
        assert!(dir_cache.eviction_generation() > dir_gen_a);
        // Re-insert None marker so waiter takes the directory-flight path.
        dir_cache.packed_manifests.remember(key.clone(), None, 1024);
        let db = Arc::clone(&dir_cache);
        let dkb = key.clone();
        let dhb = tokio::spawn(async move {
            db.canonical_view_for_planning_at_gen(&EmptyStore, &dkb)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            dir_cache
                .centroid_directory_loads
                .wait_for_overlaps(d_overlaps_before + 1),
        )
        .await
        .expect("timed out waiting for directory flight overlap");
        c_release.notify_one();
        let (_, d_leader_gen) = tokio::time::timeout(Duration::from_secs(5), dha)
            .await
            .expect("dha finished")
            .expect("dha join ok")
            .expect("dha ok");
        let (d_waiter_view, d_waiter_gen) = tokio::time::timeout(Duration::from_secs(5), dhb)
            .await
            .expect("dhb finished")
            .expect("dhb join ok")
            .expect("dhb ok");
        assert_eq!(d_leader_gen, dir_gen_a);
        assert_eq!(d_waiter_gen, dir_gen_a);
        let _ = tokio::time::timeout(
            Duration::from_secs(5),
            dir_cache.centroid_directory_from_view_at_gen(
                &EmptyStore,
                &key,
                Some((d_waiter_view.as_ref().clone(), d_waiter_gen)),
            ),
        )
        .await
        .expect("post-eviction directory upgrade finished")
        .unwrap();
        assert!(dir_cache.centroid_directories.peek_ref(&key).is_none());
        assert!(dir_cache.shard_filter_summaries.peek_ref(&key).is_none());

        // Counting observer checks fetch/overlap symmetry across caller orderings,
        // warm hits, and unshared planning (and cross-path coalescing with packed reads).
        #[derive(Default)]
        struct ManifestObserver {
            fetches: std::sync::atomic::AtomicUsize,
            overlaps: std::sync::atomic::AtomicUsize,
        }
        impl ManifestObserver {
            fn reset(&self) {
                self.fetches.store(0, SeqCst);
                self.overlaps.store(0, SeqCst);
            }
            fn counts(&self) -> (usize, usize) {
                (self.fetches.load(SeqCst), self.overlaps.load(SeqCst))
            }
        }
        impl SnapshotObserver for ManifestObserver {
            fn observe_checkpoint_load(&self, event: &'static str) {
                match event {
                    "packed_manifest_fetch" => {
                        self.fetches.fetch_add(1, SeqCst);
                    }
                    "packed_manifest_overlap" => {
                        self.overlaps.fetch_add(1, SeqCst);
                    }
                    _ => {}
                }
            }
            fn observe_centroid_page_lookup(&self, _: bool) {}
            fn observe_centroid_page_read(&self, _: usize) {}
            fn observe_compact_page_read(&self, _: &'static str) {}
            fn observe_filtered_page_lookup(&self, _: bool) {}
            fn observe_centroid_query_route(&self, _: &'static str) {}
        }

        let obs = Arc::new(ManifestObserver::default());
        let mut sym_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::clone(&obs) as Arc<dyn SnapshotObserver>,
        );
        sym_cache.share_checkpoint_loads = true;
        let sym_cache = Arc::new(sym_cache);

        // Case table: (name, leader, waiter, expect_packed_cached)
        for (case, leader, waiter, expect_packed) in [
            ("probe-leads-planning-waits", "probe", "plan", true),
            ("planning-leads-probe-waits", "plan", "probe", true),
            ("planning-leads-packed-waits", "plan", "packed", true),
            ("packed-leads-planning-waits", "packed", "plan", true),
        ] {
            sym_cache.evict_index(&id);
            factory.open_calls.store(0, SeqCst);
            obs.reset();
            let before = sym_cache.canonical_manifest_loads.telemetry().overlaps;
            let c1 = Arc::clone(&sym_cache);
            let k1 = key.clone();
            let h1 = tokio::spawn(async move {
                match leader {
                    "probe" => c1
                        .open_canonical_view_for_filtered_probe(&EmptyStore, &k1)
                        .await
                        .map(|_| ()),
                    "plan" => c1
                        .canonical_view_for_planning_at_gen(&EmptyStore, &k1)
                        .await
                        .map(|_| ()),
                    _ => c1
                        .packed_manifest_tracked(&EmptyStore, k1)
                        .await
                        .map(|_| ()),
                }
            });
            tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .unwrap_or_else(|_| panic!("{case}: leader entered"));
            let c2 = Arc::clone(&sym_cache);
            let k2 = key.clone();
            let h2 = tokio::spawn(async move {
                match waiter {
                    "probe" => c2
                        .open_canonical_view_for_filtered_probe(&EmptyStore, &k2)
                        .await
                        .map(|_| ()),
                    "plan" => c2
                        .canonical_view_for_planning_at_gen(&EmptyStore, &k2)
                        .await
                        .map(|_| ()),
                    _ => c2
                        .packed_manifest_tracked(&EmptyStore, k2)
                        .await
                        .map(|_| ()),
                }
            });
            tokio::time::timeout(
                Duration::from_secs(5),
                sym_cache
                    .canonical_manifest_loads
                    .wait_for_overlaps(before + 1),
            )
            .await
            .unwrap_or_else(|_| panic!("{case}: waiter overlapped"));
            release.notify_one();
            tokio::time::timeout(Duration::from_secs(5), h1)
                .await
                .unwrap_or_else(|_| panic!("{case}: leader finished"))
                .unwrap()
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), h2)
                .await
                .unwrap_or_else(|_| panic!("{case}: waiter finished"))
                .unwrap()
                .unwrap();
            assert_eq!(factory.open_calls.load(SeqCst), 1, "{case}: single open");
            assert_eq!(obs.counts(), (1, 1), "{case}: fetch/overlap telemetry");
            assert_eq!(
                sym_cache.packed_manifests.peek_ref(&key).is_some(),
                expect_packed,
                "{case}: packed_manifests presence"
            );
        }

        // Warm hits across all three callers emit zero fetches and zero overlaps.
        obs.reset();
        factory.open_calls.store(0, SeqCst);
        let _ = sym_cache
            .canonical_view_for_planning_at_gen(&EmptyStore, &key)
            .await
            .unwrap();
        let _ = sym_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &key)
            .await
            .unwrap();
        let _ = sym_cache
            .packed_manifest_tracked(&EmptyStore, key.clone())
            .await
            .unwrap();
        assert_eq!(factory.open_calls.load(SeqCst), 0);
        assert_eq!(obs.counts(), (0, 0));

        // Planning with share_checkpoint_loads == false does not publish packed_manifests
        // and records packed_manifest_fetch telemetry with zero overlaps.
        let unshared_obs = Arc::new(ManifestObserver::default());
        let mut unshared_plan = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: Arc::clone(&view) as ProtectedView,
            }),
            Arc::clone(&unshared_obs) as Arc<dyn SnapshotObserver>,
        );
        unshared_plan.share_checkpoint_loads = false;
        let _ = unshared_plan
            .canonical_view_for_planning_at_gen(&EmptyStore, &key)
            .await
            .unwrap();
        let _ = unshared_plan
            .canonical_view_for_planning_at_gen(&EmptyStore, &key)
            .await
            .unwrap();
        assert!(unshared_plan.packed_manifests.peek_ref(&key).is_none());
        assert_eq!(unshared_obs.counts(), (2, 0));

        // Coalesced planning waiters on a nearly-full shared pool do not evict an unrelated
        // resident entry via duplicate packed_manifests publication.
        #[derive(Clone, Eq, Hash, PartialEq)]
        struct PoolKey {
            id: IndexId,
            tag: u8,
        }
        impl CacheScope for PoolKey {
            fn tenant(&self) -> &str {
                &self.id.tenant
            }
            fn index_id(&self) -> &IndexId {
                &self.id
            }
        }
        impl super::read_cache::CacheKeyCharge for PoolKey {
            fn heap_bytes(&self) -> usize {
                self.id.tenant.capacity() + self.id.index.capacity()
            }
        }

        let tight_manifest_charge = 1024 + 4 * key.manifest.object.bytes as usize;
        let summary_charge =
            super::cache::CachedShardFilterSummary::from_view(view.as_ref()).charge();
        let tight_budget = 64 * 1024;
        let mut tight_cache = SnapshotCache::new(
            tight_budget,
            Arc::clone(&factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::new(UnitObserver),
        );
        tight_cache.share_checkpoint_loads = true;
        let tight_cache = Arc::new(tight_cache);
        let unrelated_id = IndexId {
            tenant: "t".into(),
            index: "unrelated".into(),
        };
        let unrelated_key = CheckpointKey::new(
            unrelated_id.clone(),
            key.schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "unrelated/manifest".into(),
                    sha256: "b".into(),
                    bytes: 128,
                },
            },
        );
        let page_key = CheckpointPageKey {
            checkpoint: Arc::new(unrelated_key),
            object: ObjectRef {
                key: "unrelated/page".into(),
                sha256: "c".into(),
                bytes: 128,
            },
        };
        let page_charge = 1024usize;
        tight_cache
            .packed_pages
            .remember(page_key.clone(), Records::new(), page_charge);
        assert!(tight_cache.packed_pages.peek_ref(&page_key).is_some());
        // Leave room in the pool for exactly one manifest + summary insertion.
        let pool_limit = tight_cache.byte_pool.limit();
        let filler_charge = pool_limit
            .saturating_sub(tight_manifest_charge)
            .saturating_sub(summary_charge)
            .saturating_sub(page_charge);
        let mut filler_cache = ReadCache::<PoolKey, u64>::with_capacity(pool_limit, 8);
        filler_cache.attach_byte_pool(
            Arc::clone(&tight_cache.byte_pool),
            super::read_cache::PoolEvictionTier::Bulk,
        );
        let filler_key = PoolKey {
            id: unrelated_id,
            tag: 99,
        };
        filler_cache.remember(filler_key.clone(), 1, filler_charge);
        assert!(filler_cache.peek_ref(&filler_key).is_some());
        factory.open_calls.store(0, SeqCst);
        let tight_before = tight_cache.canonical_manifest_loads.telemetry().overlaps;
        let mut waiters = Vec::new();
        let tl = Arc::clone(&tight_cache);
        let tk = key.clone();
        waiters.push(tokio::spawn(async move {
            tl.canonical_view_for_planning_at_gen(&EmptyStore, &tk)
                .await
        }));
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("tight leader entered");
        for _ in 0..3 {
            let tc = Arc::clone(&tight_cache);
            let tk = key.clone();
            waiters.push(tokio::spawn(async move {
                tc.canonical_view_for_planning_at_gen(&EmptyStore, &tk)
                    .await
            }));
        }
        tokio::time::timeout(
            Duration::from_secs(5),
            tight_cache
                .canonical_manifest_loads
                .wait_for_overlaps(tight_before + 3),
        )
        .await
        .expect("three coalesced planning waiters joined");
        release.notify_one();
        for h in waiters {
            tokio::time::timeout(Duration::from_secs(5), h)
                .await
                .expect("tight waiter finished")
                .expect("tight join ok")
                .expect("tight ok");
        }
        assert_eq!(factory.open_calls.load(SeqCst), 1);
        assert!(tight_cache.packed_manifests.peek_ref(&key).is_some());
        assert!(
            tight_cache.packed_pages.peek_ref(&page_key).is_some(),
            "unrelated resident must survive coalesced duplicate publication"
        );
        assert!(
            filler_cache.peek_ref(&filler_key).is_some(),
            "pool filler must survive coalesced duplicate publication"
        );

        // Direct ReadCache::remember_if on a full shared byte pool checks existing key
        // before triggering cross-cache pool eviction.
        let pool = super::read_cache::SharedSnapshotBytePool::new(2048);
        let mut c_meta = ReadCache::<PoolKey, u64>::with_capacity(2048, 8);
        c_meta.attach_byte_pool(
            Arc::clone(&pool),
            super::read_cache::PoolEvictionTier::Directory,
        );
        let mut c_data = ReadCache::<PoolKey, u64>::with_capacity(2048, 8);
        c_data.attach_byte_pool(Arc::clone(&pool), super::read_cache::PoolEvictionTier::Bulk);
        let pk1 = PoolKey {
            id: id.clone(),
            tag: 1,
        };
        let pk2 = PoolKey {
            id: id.clone(),
            tag: 2,
        };
        c_meta.remember(pk1.clone(), 10, 1024);
        c_data.remember(pk2.clone(), 20, 1024);
        assert_eq!(pool.used_bytes(), 2048);
        let dup = c_meta.remember_if(pk1.clone(), 99, 1024, || true);
        assert_eq!(*dup, 10);
        assert!(
            c_data.peek_ref(&pk2).is_some(),
            "duplicate remember_if must not evict unrelated resident from full pool"
        );

        // Non-packed planning publishes packed_manifests before coordinate hydration and retains
        // the canonical flight lease until hydration finishes, so concurrent packed reads and
        // filtered probes observe exactly one open_canonical_view call.
        struct CountingCoordFactory {
            view: ProtectedView,
            open_calls: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for CountingCoordFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.open_calls.fetch_add(1, SeqCst);
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.open_calls.fetch_add(1, SeqCst);
                Ok(Arc::clone(&self.view))
            }
        }

        let lease_entered = Arc::new(Notify::new());
        let lease_release = Arc::new(Notify::new());
        let lease_view = Arc::new(GatedCoordView {
            entered: Arc::clone(&lease_entered),
            release: Arc::clone(&lease_release),
            gate_once: std::sync::atomic::AtomicBool::new(true),
        });
        let lease_factory = Arc::new(CountingCoordFactory {
            view: lease_view as ProtectedView,
            open_calls: AtomicUsize::new(0),
        });
        let mut lease_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::clone(&lease_factory) as Arc<dyn ProtectedCheckpointFactory>,
            Arc::new(UnitObserver),
        );
        lease_cache.share_checkpoint_loads = true;
        let lease_cache = Arc::new(lease_cache);
        let lc = Arc::clone(&lease_cache);
        let lk = key.clone();
        let lh = tokio::spawn(async move {
            lc.canonical_view_for_planning_at_gen(&EmptyStore, &lk)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), lease_entered.notified())
            .await
            .expect("planning coord hydration entered");
        let packed_during = lease_cache
            .packed_manifest_tracked(&EmptyStore, key.clone())
            .await
            .unwrap();
        assert!(packed_during.as_ref().is_none());
        assert_eq!(lease_factory.open_calls.load(SeqCst), 1);
        let probe_during = lease_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &key)
            .await
            .unwrap();
        assert!(matches!(
            probe_during,
            FilteredProbeView::ManifestOnly(_, _, _)
        ));
        assert_eq!(lease_factory.open_calls.load(SeqCst), 1);
        lease_release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), lh)
            .await
            .expect("planning leader finished")
            .expect("planning leader join ok")
            .expect("planning leader ok");
        assert_eq!(lease_factory.open_calls.load(SeqCst), 1);
        assert!(lease_cache.centroid_directories.peek_ref(&key).is_some());

        // Directory-flight participant exhaustion records CentroidDir Capacity without blaming Manifest.
        let exhaust_entered = Arc::new(Notify::new());
        let exhaust_release = Arc::new(Notify::new());
        let exhaust_view = Arc::new(GatedCoordView {
            entered: Arc::clone(&exhaust_entered),
            release: Arc::clone(&exhaust_release),
            gate_once: std::sync::atomic::AtomicBool::new(true),
        });
        let mut exhaust_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: exhaust_view as ProtectedView,
            }),
            Arc::new(UnitObserver),
        );
        exhaust_cache.share_checkpoint_loads = true;
        exhaust_cache.centroid_directory_loads = CoalescedLoads::new(1, Duration::from_secs(5));
        let exhaust_cache = Arc::new(exhaust_cache);
        let ec = Arc::clone(&exhaust_cache);
        let ek = key.clone();
        let eh = tokio::spawn(async move { ec.centroid_directory_tracked(&EmptyStore, &ek).await });
        tokio::time::timeout(Duration::from_secs(5), exhaust_entered.notified())
            .await
            .expect("exhaust leader entered");
        let exhaust_err = exhaust_cache
            .centroid_directory_tracked(&EmptyStore, &key)
            .await;
        assert!(matches!(exhaust_err, Err(crate::QueryError::Capacity(_))));
        let exhaust_stats = exhaust_cache.stats().hydration_failures_by_stage;
        assert_eq!(
            exhaust_stats.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Capacity as usize],
            1
        );
        assert_eq!(
            exhaust_stats.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Capacity as usize],
            0
        );
        exhaust_release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), eh)
            .await
            .expect("exhaust leader finished")
            .expect("exhaust leader join ok")
            .expect("exhaust leader ok");

        // Directory-flight waiter timeout records CentroidDir Capacity and timeout telemetry
        // without blaming Manifest.
        let timeout_entered = Arc::new(Notify::new());
        let timeout_release = Arc::new(Notify::new());
        let timeout_view = Arc::new(GatedCoordView {
            entered: Arc::clone(&timeout_entered),
            release: Arc::clone(&timeout_release),
            gate_once: std::sync::atomic::AtomicBool::new(true),
        });
        let mut timeout_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: timeout_view as ProtectedView,
            }),
            Arc::new(UnitObserver),
        );
        timeout_cache.share_checkpoint_loads = true;
        timeout_cache.centroid_directory_loads = CoalescedLoads::new(2, Duration::from_millis(20));
        let timeout_cache = Arc::new(timeout_cache);
        let tc = Arc::clone(&timeout_cache);
        let tk = key.clone();
        let th = tokio::spawn(async move { tc.centroid_directory_tracked(&EmptyStore, &tk).await });
        tokio::time::timeout(Duration::from_secs(5), timeout_entered.notified())
            .await
            .expect("timeout leader entered");
        let timeout_err = timeout_cache
            .centroid_directory_tracked(&EmptyStore, &key)
            .await;
        assert!(matches!(timeout_err, Err(crate::QueryError::Capacity(_))));
        let timeout_stats = timeout_cache.stats();
        assert_eq!(timeout_stats.hydration_flight_timeouts, 1);
        assert_eq!(
            timeout_stats.hydration_failures_by_stage.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Capacity as usize],
            1
        );
        assert_eq!(
            timeout_stats.hydration_failures_by_stage.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Capacity as usize],
            0
        );
        timeout_release.notify_one();
        let _ = tokio::time::timeout(Duration::from_secs(5), th)
            .await
            .expect("timeout leader finished")
            .expect("timeout leader join ok")
            .expect("timeout leader ok");

        // Filtered-probe leader retains canonical flight lease through coordinate hydration
        // for both packed == false and packed == true.
        struct GatedPackedCoordView {
            packed_flag: bool,
            entered: Arc<Notify>,
            release: Arc<Notify>,
            gate_once: std::sync::atomic::AtomicBool,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for GatedPackedCoordView {
            fn packed(&self) -> bool {
                self.packed_flag
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn with_centroid_coordinates(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<Arc<dyn ProtectedCheckpointView>>> {
                if self.gate_once.swap(false, SeqCst) {
                    self.entered.notify_one();
                    self.release.notified().await;
                }
                Ok(None)
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        for packed_flag in [false, true] {
            let fp_entered = Arc::new(Notify::new());
            let fp_release = Arc::new(Notify::new());
            let fp_view = Arc::new(GatedPackedCoordView {
                packed_flag,
                entered: Arc::clone(&fp_entered),
                release: Arc::clone(&fp_release),
                gate_once: std::sync::atomic::AtomicBool::new(true),
            });
            let fp_factory = Arc::new(CountingCoordFactory {
                view: fp_view as ProtectedView,
                open_calls: AtomicUsize::new(0),
            });
            let mut fp_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::clone(&fp_factory) as Arc<dyn ProtectedCheckpointFactory>,
                Arc::new(UnitObserver),
            );
            fp_cache.share_checkpoint_loads = true;
            let fp_cache = Arc::new(fp_cache);
            let fpc = Arc::clone(&fp_cache);
            let fpk = key.clone();
            let fph = tokio::spawn(async move {
                let probe = fpc
                    .open_canonical_view_for_filtered_probe(&EmptyStore, &fpk)
                    .await?;
                match probe {
                    FilteredProbeView::Full(dir) => Ok(dir),
                    FilteredProbeView::ManifestOnly(view, gen_before, lease) => {
                        fpc.upgrade_filtered_probe_to_directory(
                            &EmptyStore,
                            &fpk,
                            view,
                            gen_before,
                            lease,
                        )
                        .await
                    }
                }
            });
            tokio::time::timeout(Duration::from_secs(5), fp_entered.notified())
                .await
                .expect("filtered probe upgrade coord hydration entered");
            let packed_res = fp_cache
                .packed_manifest_tracked(&EmptyStore, key.clone())
                .await
                .unwrap();
            assert_eq!(packed_res.as_ref().is_some(), packed_flag);
            assert_eq!(fp_factory.open_calls.load(SeqCst), 1);
            let probe_res = fp_cache
                .open_canonical_view_for_filtered_probe(&EmptyStore, &key)
                .await
                .unwrap();
            assert!(matches!(
                probe_res,
                FilteredProbeView::ManifestOnly(_, _, _)
            ));
            assert_eq!(fp_factory.open_calls.load(SeqCst), 1);
            fp_release.notify_one();
            let _ = tokio::time::timeout(Duration::from_secs(5), fph)
                .await
                .expect("filtered probe leader finished")
                .expect("filtered probe leader join ok")
                .expect("filtered probe leader ok");
            assert_eq!(fp_factory.open_calls.load(SeqCst), 1);
            assert!(fp_cache.centroid_directories.peek_ref(&key).is_some());
        }

        // Concurrent callers sharing one failed physical hydration record exactly one failure
        // per failed attempt for both Manifest and CentroidDir stages.
        struct GatedFailManifestFactory {
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for GatedFailManifestFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.entered.notify_one();
                self.release.notified().await;
                Err(crate::QueryError::Dependency("manifest down".into()))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.entered.notify_one();
                self.release.notified().await;
                Err(crate::QueryError::Dependency("manifest down".into()))
            }
        }
        let mf_entered = Arc::new(Notify::new());
        let mf_release = Arc::new(Notify::new());
        let mut mf_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(GatedFailManifestFactory {
                entered: Arc::clone(&mf_entered),
                release: Arc::clone(&mf_release),
            }),
            Arc::new(UnitObserver),
        );
        mf_cache.share_checkpoint_loads = true;
        let mf_cache = Arc::new(mf_cache);
        let mc1 = Arc::clone(&mf_cache);
        let mk1 = key.clone();
        let mh1 = tokio::spawn(async move {
            mc1.open_canonical_view_for_filtered_probe(&EmptyStore, &mk1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), mf_entered.notified())
            .await
            .expect("manifest fail leader entered");
        let mc2 = Arc::clone(&mf_cache);
        let mk2 = key.clone();
        let mh2 = tokio::spawn(async move {
            mc2.open_canonical_view_for_filtered_probe(&EmptyStore, &mk2)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            mf_cache.canonical_manifest_loads.wait_for_overlaps(1),
        )
        .await
        .expect("manifest fail waiter joined");
        mf_release.notify_one();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), mh1)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), mh2)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        let mf_stats = mf_cache.stats().hydration_failures_by_stage;
        assert_eq!(
            mf_stats.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Dependency as usize],
            1
        );
        assert_eq!(
            mf_stats.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Dependency as usize],
            0
        );

        struct GatedFailCoordView {
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for GatedFailCoordView {
            fn packed(&self) -> bool {
                false
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn with_centroid_coordinates(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<Arc<dyn ProtectedCheckpointView>>> {
                self.entered.notify_one();
                self.release.notified().await;
                Err(crate::QueryError::Dependency("coords down".into()))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        let cf_entered = Arc::new(Notify::new());
        let cf_release = Arc::new(Notify::new());
        let cf_view = Arc::new(GatedFailCoordView {
            entered: Arc::clone(&cf_entered),
            release: Arc::clone(&cf_release),
        });
        let mut cf_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: cf_view as ProtectedView,
            }),
            Arc::new(UnitObserver),
        );
        cf_cache.share_checkpoint_loads = true;
        let cf_cache = Arc::new(cf_cache);
        let cc1 = Arc::clone(&cf_cache);
        let ck1 = key.clone();
        let ch1 =
            tokio::spawn(async move { cc1.centroid_directory_tracked(&EmptyStore, &ck1).await });
        tokio::time::timeout(Duration::from_secs(5), cf_entered.notified())
            .await
            .expect("coord fail leader entered");
        let cc2 = Arc::clone(&cf_cache);
        let ck2 = key.clone();
        let ch2 =
            tokio::spawn(async move { cc2.centroid_directory_tracked(&EmptyStore, &ck2).await });
        tokio::time::timeout(
            Duration::from_secs(5),
            cf_cache.centroid_directory_loads.wait_for_overlaps(1),
        )
        .await
        .expect("coord fail waiter joined");
        cf_release.notify_one();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), ch1)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), ch2)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        let cf_stats = cf_cache.stats().hydration_failures_by_stage;
        assert_eq!(
            cf_stats.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Dependency as usize],
            1
        );
        assert_eq!(
            cf_stats.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Dependency as usize],
            0
        );

        // Concurrent record-only manifest failures record exactly one Manifest failure.
        struct GatedFailRecordFactory {
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for GatedFailRecordFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_record_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                self.entered.notify_one();
                self.release.notified().await;
                Err(crate::QueryError::Dependency("record manifest down".into()))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
        }
        let rf_entered = Arc::new(Notify::new());
        let rf_release = Arc::new(Notify::new());
        let mut rf_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(GatedFailRecordFactory {
                entered: Arc::clone(&rf_entered),
                release: Arc::clone(&rf_release),
            }),
            Arc::new(UnitObserver),
        );
        rf_cache.share_checkpoint_loads = true;
        let rf_cache = Arc::new(rf_cache);
        let rc1 = Arc::clone(&rf_cache);
        let rk1 = key.clone();
        let rh1 =
            tokio::spawn(async move { rc1.packed_record_manifest_tracked(&EmptyStore, rk1).await });
        tokio::time::timeout(Duration::from_secs(5), rf_entered.notified())
            .await
            .expect("record fail leader entered");
        let rc2 = Arc::clone(&rf_cache);
        let rk2 = key.clone();
        let rh2 =
            tokio::spawn(async move { rc2.packed_record_manifest_tracked(&EmptyStore, rk2).await });
        tokio::time::timeout(
            Duration::from_secs(5),
            rf_cache.packed_manifest_loads.wait_for_overlaps(1),
        )
        .await
        .expect("record fail waiter joined");
        rf_release.notify_one();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), rh1)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), rh2)
                .await
                .unwrap()
                .unwrap(),
            Err(crate::QueryError::Dependency(_))
        ));
        let rf_stats = rf_cache.stats().hydration_failures_by_stage;
        assert_eq!(
            rf_stats.counts[HydrationStage::Manifest as usize]
                [HydrationFailureReason::Dependency as usize],
            1
        );
        assert_eq!(
            rf_stats.counts[HydrationStage::CentroidDir as usize]
                [HydrationFailureReason::Dependency as usize],
            0
        );

        // Cached packed_manifests filtered probe retains TrackedArc live/pinned bytes across
        // eviction until the probe is dropped.
        let mut live_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: Arc::clone(&view) as ProtectedView,
            }),
            Arc::new(UnitObserver),
        );
        live_cache.share_checkpoint_loads = true;
        let _ = live_cache
            .packed_manifest_tracked(&EmptyStore, key.clone())
            .await
            .unwrap();
        let manifest_charge = live_cache.packed_manifests.bytes();
        assert!(manifest_charge > 0);
        let probe_held = live_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &key)
            .await
            .unwrap();
        assert!(matches!(
            probe_held,
            FilteredProbeView::ManifestOnly(_, _, Some(_))
        ));
        live_cache.evict_index(&id);
        assert_eq!(live_cache.packed_manifests.bytes(), 0);
        let evicted_stats = live_cache.stats();
        assert!(evicted_stats.live_bytes >= manifest_charge);
        assert!(evicted_stats.pinned_bytes >= manifest_charge);
        drop(probe_held);
        let dropped_stats = live_cache.stats();
        assert_eq!(dropped_stats.live_bytes, 0);
        assert_eq!(dropped_stats.pinned_bytes, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_canonical_and_record_only_publication_never_retains_duplicates() {
        use std::sync::mpsc;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct MinimalView(usize);
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for MinimalView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct DualFactory {
            record_view: ProtectedView,
            canonical_view: ProtectedView,
            can_opened_tx: std::sync::Mutex<Option<mpsc::Sender<()>>>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for DualFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_record_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.record_view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                if let Some(tx) = self.can_opened_tx.lock().expect("tx lock").take() {
                    let _ = tx.send(());
                }
                Ok(Arc::clone(&self.canonical_view))
            }
        }

        let id = IndexId {
            tenant: "t".into(),
            index: "pub-race".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let key = CheckpointKey::new(
            id,
            schema,
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "pub-race/manifest".into(),
                    sha256: "a".into(),
                    bytes: 128,
                },
            },
        );
        let (hook_entered_tx, hook_entered_rx) = mpsc::channel();
        let (hook_release_tx, hook_release_rx) = mpsc::channel();
        let hook_release_rx = std::sync::Mutex::new(hook_release_rx);
        let (can_opened_tx, can_opened_rx) = mpsc::channel();
        let (can_done_tx, can_done_rx) = mpsc::channel();
        let cache_weak = Arc::new(std::sync::OnceLock::<std::sync::Weak<SnapshotCache>>::new());
        let rec_saw_locked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let can_saw_locked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let can_saw_released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(DualFactory {
                record_view: Arc::new(MinimalView(1)),
                canonical_view: Arc::new(MinimalView(2)),
                can_opened_tx: std::sync::Mutex::new(Some(can_opened_tx)),
            }),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads = true;
        {
            let weak = Arc::clone(&cache_weak);
            let rec_saw_locked = Arc::clone(&rec_saw_locked);
            cache.after_record_canonical_check_hook = Some(Arc::new(move || {
                let locked = weak
                    .get()
                    .and_then(std::sync::Weak::upgrade)
                    .is_some_and(|c| c.packed_manifest_publish_lock.is_locked());
                rec_saw_locked.store(locked, std::sync::atomic::Ordering::SeqCst);
                let _ = hook_entered_tx.send(());
                let _ = hook_release_rx
                    .lock()
                    .expect("hook release lock")
                    .recv_timeout(Duration::from_secs(5));
            }));
        }
        {
            let weak = Arc::clone(&cache_weak);
            let can_saw_locked = Arc::clone(&can_saw_locked);
            let can_saw_released = Arc::clone(&can_saw_released);
            let released = Arc::clone(&released);
            cache.on_canonical_publish_locked_hook = Some(Arc::new(move || {
                let locked = weak
                    .get()
                    .and_then(std::sync::Weak::upgrade)
                    .is_some_and(|c| c.packed_manifest_publish_lock.is_locked());
                can_saw_locked.store(locked, std::sync::atomic::Ordering::SeqCst);
                can_saw_released.store(
                    released.load(std::sync::atomic::Ordering::SeqCst),
                    std::sync::atomic::Ordering::SeqCst,
                );
            }));
        }
        let cache = Arc::new(cache);
        let _ = cache_weak.set(Arc::downgrade(&cache));

        let rec_cache = Arc::clone(&cache);
        let rec_key = key.clone();
        let rec_task = tokio::spawn(async move {
            rec_cache
                .packed_record_manifest_tracked(&EmptyStore, rec_key)
                .await
        });
        hook_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("record-only paused inside publish lock");

        let can_cache = Arc::clone(&cache);
        let can_key = key.clone();
        let can_task = tokio::spawn(async move {
            let res = can_cache
                .packed_manifest_tracked(&EmptyStore, can_key)
                .await;
            let _ = can_done_tx.send(());
            res
        });
        can_opened_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("canonical open completed");

        released.store(true, std::sync::atomic::Ordering::SeqCst);
        hook_release_tx.send(()).expect("release record-only hook");
        let _ = tokio::time::timeout(Duration::from_secs(5), rec_task)
            .await
            .expect("rec_task finished")
            .expect("rec_task join ok")
            .expect("rec_task ok");
        let _ = tokio::time::timeout(Duration::from_secs(5), can_task)
            .await
            .expect("can_task finished")
            .expect("can_task join ok")
            .expect("can_task ok");
        assert!(can_done_rx.recv_timeout(Duration::from_secs(5)).is_ok());
        assert!(
            rec_saw_locked.load(std::sync::atomic::Ordering::SeqCst),
            "record-only check must hold packed_manifest_publish_lock"
        );
        assert!(
            can_saw_locked.load(std::sync::atomic::Ordering::SeqCst),
            "canonical publication must hold packed_manifest_publish_lock"
        );
        assert!(
            can_saw_released.load(std::sync::atomic::Ordering::SeqCst),
            "canonical publication must enter only after record-only releases publish lock"
        );
        assert!(cache.packed_manifests.peek_ref(&key).is_some());
        assert!(
            cache.packed_record_manifests.peek_ref(&key).is_none(),
            "canonical publication must clear record-only entry without duplicate residency"
        );

        // Unrelated eviction between canonical insertion and record-only invalidation must
        // still clear the superseded record-only entry.
        let id_a = IndexId {
            tenant: "t".into(),
            index: "idx-a".into(),
        };
        let id_b = IndexId {
            tenant: "t".into(),
            index: "idx-b".into(),
        };
        let key_a = CheckpointKey::new(
            id_a,
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "idx-a/manifest".into(),
                    sha256: "a".into(),
                    bytes: 128,
                },
            },
        );
        let key_b = CheckpointKey::new(
            id_b.clone(),
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "idx-b/manifest".into(),
                    sha256: "b".into(),
                    bytes: 128,
                },
            },
        );
        let ev_cache = Arc::new({
            let mut c = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(DualFactory {
                    record_view: Arc::new(MinimalView(1)),
                    canonical_view: Arc::new(MinimalView(2)),
                    can_opened_tx: std::sync::Mutex::new(None),
                }),
                Arc::new(UnitObserver),
            );
            c.share_checkpoint_loads = true;
            c
        });
        ev_cache.packed_record_manifests.remember(
            key_a.clone(),
            Some(Arc::new(MinimalView(1))),
            1024,
        );
        ev_cache
            .packed_manifests
            .remember(key_b.clone(), Some(Arc::new(MinimalView(3))), 1024);
        let gen_before_ev = ev_cache.eviction_generation();
        let ev_hook_cache = Arc::clone(&ev_cache);
        let ev_id_b = id_b.clone();
        ev_cache
            .packed_manifests
            .set_after_insert_unlock_hook(move || {
                ev_hook_cache.evict_index(&ev_id_b);
            });
        let _ = ev_cache
            .packed_manifest_tracked(&EmptyStore, key_a.clone())
            .await
            .unwrap();
        assert!(
            ev_cache.eviction_generation() > gen_before_ev,
            "unrelated eviction hook must have fired"
        );
        assert!(ev_cache.packed_manifests.peek_ref(&key_a).is_some());
        assert!(
            ev_cache.packed_record_manifests.peek_ref(&key_a).is_none(),
            "superseded record-only entry must be removed despite unrelated eviction"
        );

        // Retained canonical FlightLeases consume participant permits and recover on drop.
        let mut bound_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(DualFactory {
                record_view: Arc::new(MinimalView(1)),
                canonical_view: Arc::new(MinimalView(2)),
                can_opened_tx: std::sync::Mutex::new(None),
            }),
            Arc::new(UnitObserver),
        );
        bound_cache.share_checkpoint_loads = true;
        bound_cache.canonical_manifest_loads = CoalescedLoads::new(2, Duration::from_secs(5));
        let make_key = |name: &str| {
            CheckpointKey::new(
                IndexId {
                    tenant: "t".into(),
                    index: name.into(),
                },
                IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("{name}/manifest"),
                        sha256: "c".into(),
                        bytes: 128,
                    },
                },
            )
        };
        let k1 = make_key("lease-1");
        let k2 = make_key("lease-2");
        let k3 = make_key("lease-3");
        let p1 = bound_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &k1)
            .await
            .unwrap();
        let p2 = bound_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &k2)
            .await
            .unwrap();
        assert!(matches!(
            p1,
            super::cache::FilteredProbeView::ManifestOnly(_, _, Some(_))
        ));
        assert!(matches!(
            p2,
            super::cache::FilteredProbeView::ManifestOnly(_, _, Some(_))
        ));
        let overflow = bound_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &k3)
            .await;
        assert!(matches!(overflow, Err(crate::QueryError::Capacity(_))));
        assert_eq!(
            bound_cache.canonical_manifest_loads.telemetry().overflows,
            1
        );
        assert_eq!(
            bound_cache.stats().hydration_failures_by_stage.counts
                [HydrationStage::Manifest as usize][HydrationFailureReason::Capacity as usize],
            1
        );
        drop(p1);
        let p3 = bound_cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &k3)
            .await
            .unwrap();
        assert!(matches!(
            p3,
            super::cache::FilteredProbeView::ManifestOnly(_, _, Some(_))
        ));
        drop(p2);
        drop(p3);
        assert_eq!(
            bound_cache
                .canonical_manifest_loads
                .participants
                .available_permits(),
            2
        );
    }

    #[tokio::test]
    async fn upgrading_cached_packed_manifest_preserves_single_charge_and_evicts_cleanly() {
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct NoCoordPackedView {
            estimate: usize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for NoCoordPackedView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn resident_bytes_estimate(&self) -> usize {
                self.estimate
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct SingleViewFactory(ProtectedView);
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for SingleViewFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.0))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.0))
            }
        }

        struct PromoteCase {
            name: &'static str,
            estimate: usize,
            object_bytes: u64,
            expected_manifest_charge: usize,
            expected_dir_charge: usize,
        }
        let cases = [
            PromoteCase {
                name: "equal-charge",
                estimate: 4096,
                object_bytes: 256,
                expected_manifest_charge: 4096,
                expected_dir_charge: 4096,
            },
            PromoteCase {
                name: "differing-charge",
                estimate: 0,
                object_bytes: 512,
                expected_manifest_charge: 1024 + 4 * 512,
                expected_dir_charge: 1024 + 2 * 512,
            },
        ];

        for case in cases {
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 8,
                metric: Metric::Cosine,
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/promote-{}/manifest", case.name),
                    sha256: "f".repeat(64),
                    bytes: case.object_bytes,
                },
            };
            let id = IndexId {
                tenant: "t".into(),
                index: format!("promote-{}", case.name),
            };
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
            let view: ProtectedView = Arc::new(NoCoordPackedView {
                estimate: case.estimate,
            });
            let mut cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(SingleViewFactory(Arc::clone(&view))),
                Arc::new(UnitObserver),
            );
            cache.share_checkpoint_loads(true);

            // Retain the original packed manifest handle across promotion, eviction, and dir drop.
            let seeded = cache
                .packed_manifest_tracked(&EmptyStore, key.clone())
                .await
                .unwrap();
            assert!(seeded.is_some(), "case '{}'", case.name);
            let manifest_charge = cache.packed_manifests.bytes();
            assert_eq!(
                manifest_charge, case.expected_manifest_charge,
                "case '{}'",
                case.name
            );
            let summary_charge = cache.shard_filter_summaries.bytes();
            assert!(summary_charge > 0, "case '{}'", case.name);
            assert_eq!(
                cache.centroid_directories.bytes(),
                0,
                "case '{}'",
                case.name
            );

            // Filtered probe hits the cached packed manifest; upgrading invokes default
            // with_centroid_coordinates() -> Ok(None), preserving the same Arc.
            let probe = cache
                .open_canonical_view_for_filtered_probe(&EmptyStore, &key)
                .await
                .unwrap();
            let (probe_view, probe_gen, probe_guard) = match probe {
                super::cache::FilteredProbeView::ManifestOnly(v, g, guard) => {
                    assert!(guard.is_some(), "case '{}'", case.name);
                    (v, g, guard)
                }
                super::cache::FilteredProbeView::Full(_) => {
                    panic!(
                        "expected ManifestOnly before directory promotion in case '{}'",
                        case.name
                    )
                }
            };
            assert!(Arc::ptr_eq(&probe_view, &view), "case '{}'", case.name);
            let dir = cache
                .upgrade_filtered_probe_to_directory(
                    &EmptyStore,
                    &key,
                    probe_view,
                    probe_gen,
                    probe_guard,
                )
                .await
                .unwrap();
            assert!(Arc::ptr_eq(dir.as_ref(), &view), "case '{}'", case.name);

            // While BOTH `seeded` and `dir` are alive, only one allocation charge must remain.
            assert_eq!(cache.packed_manifests.bytes(), 0, "case '{}'", case.name);
            assert_eq!(
                cache.packed_manifests.live_bytes(),
                0,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.packed_manifests.pinned_bytes(),
                0,
                "case '{}'",
                case.name
            );
            assert!(
                cache.packed_manifests.peek_ref(&key).is_none(),
                "case '{}'",
                case.name
            );
            assert!(
                cache.packed_record_manifests.peek_ref(&key).is_none(),
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.centroid_directories.bytes(),
                case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            let stats = cache.stats();
            assert_eq!(
                stats.total_bytes,
                case.expected_dir_charge + summary_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                stats.live_bytes,
                case.expected_dir_charge + summary_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(stats.pinned_bytes, 0, "case '{}'", case.name);

            let snap = Snapshot {
                schema,
                manifest: Some(manifest),
                wal: Vec::new(),
                cursor: 10,
                wal_floor: 0,
                slot_cut: None,
            };
            assert!(cache.packed_residency(&id, &snap).0, "case '{}'", case.name);

            // Evict while BOTH `seeded` and `dir` remain alive.
            cache.evict_index(&id);
            assert_eq!(
                cache.centroid_directories.bytes(),
                0,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.shard_filter_summaries.bytes(),
                0,
                "case '{}'",
                case.name
            );
            let evicted = cache.stats();
            assert_eq!(evicted.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(
                evicted.live_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                evicted.pinned_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );

            // Dropping `dir` while `seeded` is still held keeps the shared allocation live.
            drop(dir);
            let dir_dropped = cache.stats();
            assert_eq!(dir_dropped.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(
                dir_dropped.live_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                dir_dropped.pinned_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );

            drop(seeded);
            let dropped = cache.stats();
            assert_eq!(dropped.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(dropped.live_bytes, 0, "case '{}'", case.name);
            assert_eq!(dropped.pinned_bytes, 0, "case '{}'", case.name);
        }
    }

    #[tokio::test]
    async fn cold_directory_hydration_does_not_fabricate_adaptive_policy_hits() {
        use super::cache_policy::CacheClass;
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct ColdPackedView;
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ColdPackedView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn resident_bytes_estimate(&self) -> usize {
                2048
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct SingleFactory(ProtectedView);
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for SingleFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.0))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.0))
            }
        }

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/cold/manifest".into(),
                sha256: "d".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(
            IndexId {
                tenant: "t".into(),
                index: "cold".into(),
            },
            schema,
            manifest,
        );
        let view: ProtectedView = Arc::new(ColdPackedView);
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SingleFactory(Arc::clone(&view))),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        let policy = Arc::clone(cache.byte_pool.policy());
        assert_eq!(policy.class_hit_stats(CacheClass::Directory), (0, 0, 0));

        // Cold directory hydration opens canonical manifest (publishes summary),
        // hydrates directory, and attempts summary publish again.
        let dir = cache
            .centroid_directory_tracked(&EmptyStore, &key)
            .await
            .unwrap();
        assert_eq!(policy.class_hit_stats(CacheClass::Directory), (0, 0, 0));

        // Duplicate admissions (helper and direct try_remember_if) must not record hits.
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key,
            view.as_ref(),
            &|| true,
        );
        let dup_summary = super::cache::CachedShardFilterSummary::from_view(view.as_ref());
        let dup_charge = dup_summary.charge();
        assert!(cache.shard_filter_summaries.try_remember_if(
            key.clone(),
            dup_summary,
            dup_charge,
            || true
        ));
        assert_eq!(policy.class_hit_stats(CacheClass::Directory), (0, 0, 0));

        // A genuine lookup must still record exactly one hit with positive work and bytes.
        assert!(cache.shard_filter_summaries.get(&key).is_some());
        let (hits, hit_work_us, hit_bytes) = policy.class_hit_stats(CacheClass::Directory);
        assert_eq!(hits, 1);
        assert!(hit_work_us > 0);
        assert!(hit_bytes > 0);
        drop(dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_duplicate_try_remember_if_does_not_promote_frequency_or_policy() {
        use super::cache_policy::CacheClass;
        use crate::snapshot::cache_tests::TestSummaryView;
        use s3v_proto::{Metric, model::FORMAT_VERSION};
        use std::sync::mpsc;

        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        let summaries = cache.shard_filter_summaries.clone();
        let policy = Arc::clone(cache.byte_pool.policy());
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let make_key = |name: &str| {
            CheckpointKey::new(
                IndexId {
                    tenant: "t".into(),
                    index: name.into(),
                },
                schema.clone(),
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("checkpoints/{name}/manifest"),
                        sha256: "a".repeat(64),
                        bytes: 128,
                    },
                },
            )
        };
        let target_key = make_key("dup-target");
        let target_hash = super::read_cache::cache_key_hash(&target_key);
        let target_stripe = (target_hash as usize) & (super::read_cache::READ_CACHE_STRIPES - 1);

        // Seed an unrelated key in the same stripe so the read-lock fast path executes and misses.
        let mut seed_key = None;
        for i in 0..4096 {
            let candidate = make_key(&format!("stripe-seed-{i}"));
            let h = super::read_cache::cache_key_hash(&candidate);
            if ((h as usize) & (super::read_cache::READ_CACHE_STRIPES - 1)) == target_stripe {
                seed_key = Some(candidate);
                break;
            }
        }
        let seed_key = seed_key.expect("found key in same stripe");
        let seed_view = TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "checkpoints/seed/manifest".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
        };
        let seed_summary = super::cache::CachedShardFilterSummary::from_view(&seed_view);
        let seed_charge = seed_summary.charge();
        assert!(summaries.try_remember_if(seed_key, seed_summary, seed_charge, || true));

        let view_first = TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "checkpoints/first/manifest".into(),
                sha256: "c".repeat(64),
                bytes: 64,
            },
        };
        let first_summary = super::cache::CachedShardFilterSummary::from_view(&view_first);
        let first_charge = first_summary.charge();
        let view_second = TestSummaryView {
            packed: true,
            has_delta: Some(true),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "checkpoints/second/manifest".into(),
                sha256: "d".repeat(64),
                bytes: 64,
            },
        };
        let second_summary = super::cache::CachedShardFilterSummary::from_view(&view_second);
        let second_charge = second_summary.charge();
        assert_ne!(first_summary, second_summary);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        summaries.set_before_evict_lock_hook(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });

        let s_thread = summaries.clone();
        let k_thread = target_key.clone();
        let thread_b = std::thread::spawn(move || {
            s_thread.try_remember_if(k_thread, second_summary, second_charge, || true)
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("thread B missed fast path and paused before evict_lock");

        assert!(summaries.try_remember_if(
            target_key.clone(),
            first_summary.clone(),
            first_charge,
            || true
        ));
        let initial = summaries
            .entry_freq_and_seq(&target_key)
            .expect("target inserted by thread A");
        assert_eq!(initial.0, 0, "fresh insertion must start cold");

        release_tx.send(()).expect("release thread B");
        assert!(thread_b.join().expect("thread B joined"));

        // Thread B took the write-lock duplicate recheck without promoting frequency, recency, or hits.
        assert_eq!(
            summaries.entry_freq_and_seq(&target_key),
            Some(initial),
            "concurrent duplicate admission must not promote freq or access_seq"
        );
        assert_eq!(
            summaries.peek_ref(&target_key).as_deref(),
            Some(&first_summary),
            "first writer's value must be retained"
        );
        assert_eq!(policy.class_hit_stats(CacheClass::Directory), (0, 0, 0));

        // A genuine lookup promotes frequency and records a policy hit.
        assert!(summaries.get(&target_key).is_some());
        assert_eq!(
            summaries.entry_freq_and_seq(&target_key).map(|(f, _)| f),
            Some(1)
        );
        let (hits, hit_work_us, hit_bytes) = policy.class_hit_stats(CacheClass::Directory);
        assert_eq!(hits, 1);
        assert!(hit_work_us > 0);
        assert!(hit_bytes > 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shared_flight_probe_promotion_after_capacity_eviction_preserves_single_charge() {
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct NoCoordPackedView {
            estimate: usize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for NoCoordPackedView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn resident_bytes_estimate(&self) -> usize {
                self.estimate
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct GatedCanonicalFactory {
            view: ProtectedView,
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for GatedCanonicalFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                self.entered.notify_one();
                self.release.notified().await;
                Ok(Arc::clone(&self.view))
            }
        }

        struct Case {
            name: &'static str,
            estimate: usize,
            object_bytes: u64,
            expected_manifest_charge: usize,
            expected_dir_charge: usize,
        }
        let cases = [
            Case {
                name: "equal-charge",
                estimate: 4096,
                object_bytes: 256,
                expected_manifest_charge: 4096,
                expected_dir_charge: 4096,
            },
            Case {
                name: "differing-charge",
                estimate: 0,
                object_bytes: 512,
                expected_manifest_charge: 1024 + 4 * 512,
                expected_dir_charge: 1024 + 2 * 512,
            },
        ];

        for case in cases {
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 8,
                metric: Metric::Cosine,
            };
            let id = IndexId {
                tenant: "t".into(),
                index: format!("shared-flight-{}", case.name),
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/shared-flight-{}/manifest", case.name),
                    sha256: "e".repeat(64),
                    bytes: case.object_bytes,
                },
            };
            let key = CheckpointKey::new(id.clone(), schema, manifest);
            let view: ProtectedView = Arc::new(NoCoordPackedView {
                estimate: case.estimate,
            });
            let entered = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let cache = Arc::new({
                let mut c = SnapshotCache::new(
                    4 * 1024 * 1024,
                    Arc::new(GatedCanonicalFactory {
                        view: Arc::clone(&view),
                        entered: Arc::clone(&entered),
                        release: Arc::clone(&release),
                    }),
                    Arc::new(UnitObserver),
                );
                c.share_checkpoint_loads(true);
                c
            });
            let gen_before = cache.eviction_generation();

            let c_probe = Arc::clone(&cache);
            let k_probe = key.clone();
            let probe_task = tokio::spawn(async move {
                c_probe
                    .open_canonical_view_for_filtered_probe(&EmptyStore, &k_probe)
                    .await
            });
            tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .expect("filtered probe entered canonical flight");

            let c_manifest = Arc::clone(&cache);
            let k_manifest = key.clone();
            let manifest_task = tokio::spawn(async move {
                c_manifest
                    .packed_manifest_tracked(&EmptyStore, k_manifest)
                    .await
            });
            tokio::time::timeout(
                Duration::from_secs(5),
                cache.canonical_manifest_loads.wait_for_overlaps(1),
            )
            .await
            .expect("packed_manifest caller joined filtered probe's flight");

            release.notify_one();
            let probe = tokio::time::timeout(Duration::from_secs(5), probe_task)
                .await
                .expect("probe finished")
                .expect("probe join")
                .expect("probe ok");
            let manifest_handle = tokio::time::timeout(Duration::from_secs(5), manifest_task)
                .await
                .expect("manifest finished")
                .expect("manifest join")
                .expect("manifest ok");
            assert!(manifest_handle.is_some(), "case '{}'", case.name);
            let (probe_view, probe_gen, probe_guard) = match probe {
                super::cache::FilteredProbeView::ManifestOnly(v, g, Some(guard)) => {
                    assert!(
                        matches!(guard, super::cache::FilteredProbeGuard::Flight(_)),
                        "expected Flight guard in case '{}'",
                        case.name
                    );
                    (v, g, guard)
                }
                _ => panic!(
                    "expected ManifestOnly with Flight guard in case '{}'",
                    case.name
                ),
            };
            assert!(Arc::ptr_eq(&probe_view, &view), "case '{}'", case.name);
            assert_eq!(
                cache.packed_manifests.bytes(),
                case.expected_manifest_charge,
                "case '{}'",
                case.name
            );
            let summary_charge = cache.shard_filter_summaries.bytes();
            assert!(summary_charge > 0, "case '{}'", case.name);

            // Simulate capacity eviction without bumping eviction_generation.
            assert!(
                cache.packed_manifests.invalidate_key(&key),
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.eviction_generation(),
                gen_before,
                "case '{}'",
                case.name
            );
            assert_eq!(cache.packed_manifests.bytes(), 0, "case '{}'", case.name);
            assert_eq!(
                cache.packed_manifests.live_bytes(),
                case.expected_manifest_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.packed_manifests.pinned_bytes(),
                case.expected_manifest_charge,
                "case '{}'",
                case.name
            );

            // Upgrade while `manifest_handle` is still retained.
            let dir = cache
                .upgrade_filtered_probe_to_directory(
                    &EmptyStore,
                    &key,
                    probe_view,
                    probe_gen,
                    Some(probe_guard),
                )
                .await
                .unwrap();
            assert!(Arc::ptr_eq(dir.as_ref(), &view), "case '{}'", case.name);

            assert_eq!(cache.packed_manifests.bytes(), 0, "case '{}'", case.name);
            assert_eq!(
                cache.packed_manifests.live_bytes(),
                0,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.packed_manifests.pinned_bytes(),
                0,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.centroid_directories.bytes(),
                case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            let stats = cache.stats();
            assert_eq!(
                stats.total_bytes,
                case.expected_dir_charge + summary_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                stats.live_bytes,
                case.expected_dir_charge + summary_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(stats.pinned_bytes, 0, "case '{}'", case.name);

            cache.evict_index(&id);
            let evicted = cache.stats();
            assert_eq!(evicted.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(
                evicted.live_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                evicted.pinned_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );

            drop(dir);
            let dir_dropped = cache.stats();
            assert_eq!(dir_dropped.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(
                dir_dropped.live_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );
            assert_eq!(
                dir_dropped.pinned_bytes, case.expected_dir_charge,
                "case '{}'",
                case.name
            );

            drop(manifest_handle);
            let final_stats = cache.stats();
            assert_eq!(final_stats.total_bytes, 0, "case '{}'", case.name);
            assert_eq!(final_stats.live_bytes, 0, "case '{}'", case.name);
            assert_eq!(final_stats.pinned_bytes, 0, "case '{}'", case.name);
        }
    }

    #[test]
    fn cached_shard_filter_summary_dedup_page_filters_table() {
        use s3v_filter::Filter;
        use s3v_format::checkpoint::PageFilter;
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct DedupPagesView {
            packed: bool,
            has_delta: bool,
            agg: Option<PageFilter>,
            bits: Vec<Option<PageFilter>>,
            obj: ObjectRef,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for DedupPagesView {
            fn packed(&self) -> bool {
                self.packed
            }
            fn page_count(&self) -> usize {
                self.bits.len()
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                self.agg.as_ref()
            }
            fn page_filter_bits(&self, ordinal: usize) -> Option<&PageFilter> {
                self.bits[ordinal].as_ref()
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.obj),
                    watermark: 1,
                    first: "",
                    last: "",
                    bytes: 0,
                    summary: Some([0; 4]),
                }
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn has_delta_overlay(&self) -> bool {
                self.has_delta
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let mut p0 = PageFilter::default();
        p0.insert_term(s3v_format::checkpoint::term("a", &serde_json::json!(1)));
        p0.insert_term(s3v_format::checkpoint::term("b", &serde_json::json!(2)));
        let mut p1 = PageFilter::default();
        p1.insert_term(s3v_format::checkpoint::term("a", &serde_json::json!(3)));
        p1.insert_term(s3v_format::checkpoint::term("b", &serde_json::json!(4)));
        let mut agg = p0.clone();
        agg.union_assign(&p1);

        let cross_page_fp = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "a".into(),
                    value: serde_json::json!(1),
                },
                Filter::Eq {
                    field: "b".into(),
                    value: serde_json::json!(4),
                },
            ],
        };
        let same_page_match = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "a".into(),
                    value: serde_json::json!(1),
                },
                Filter::Eq {
                    field: "b".into(),
                    value: serde_json::json!(2),
                },
            ],
        };

        // Construct > 512 distinct page filters (each containing terms "a"=1 and "b"=4? No, distinct pairs).
        let mut many_bits = Vec::new();
        let mut many_agg = PageFilter::default();
        let mut unique_words = std::collections::BTreeSet::new();
        many_agg.union_assign(&p0);
        many_agg.union_assign(&p1);
        for i in 0..513u64 {
            let mut f = PageFilter::default();
            let a = i % 128;
            let b = 128 + (i / 128);
            f.insert_term(a | (b << 8) | (b << 16));
            unique_words.insert(f.summary_words());
            many_agg.union_assign(&f);
            many_bits.push(Some(f));
        }
        assert_eq!(unique_words.len(), 513);

        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let obj = ObjectRef {
            key: "dedup".into(),
            sha256: "a".repeat(64),
            bytes: 64,
        };

        let cases = [
            (
                "cross_page_fp_pruned",
                false,
                vec![Some(p0.clone()), Some(p1.clone())],
                Some(agg.clone()),
                &cross_page_fp,
                true,
            ),
            (
                "same_page_match_kept",
                false,
                vec![Some(p0.clone()), Some(p1.clone())],
                Some(agg.clone()),
                &same_page_match,
                false,
            ),
            (
                "missing_page_bits_fails_closed",
                false,
                vec![Some(p0.clone()), None],
                Some(agg.clone()),
                &cross_page_fp,
                false,
            ),
            (
                "delta_overlay_fails_closed",
                true,
                vec![Some(p0.clone()), Some(p1.clone())],
                Some(agg.clone()),
                &cross_page_fp,
                false,
            ),
            (
                "over_512_unique_omits_dedup",
                false,
                many_bits,
                Some(many_agg),
                &cross_page_fp,
                false,
            ),
        ];

        for (i, (name, has_delta, bits, agg_opt, filter, expected)) in cases.into_iter().enumerate()
        {
            let id = IndexId {
                tenant: "t".into(),
                index: format!("idx-dedup-{name}"),
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: i as u64 + 1,
                indexed_through: 10,
                object: obj.clone(),
            };
            let snap = Snapshot {
                schema: schema.clone(),
                manifest: Some(manifest.clone()),
                wal: Vec::new(),
                wal_floor: 10,
                cursor: 10,
                slot_cut: None,
            };
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest);
            let cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            let view = DedupPagesView {
                packed: true,
                has_delta,
                agg: agg_opt,
                bits,
                obj: obj.clone(),
            };
            super::cache::remember_shard_filter_summary_if(
                &cache.shard_filter_summaries,
                &cache.shard_hint_upgrades,
                &key,
                &view,
                &|| true,
            );
            if name == "over_512_unique_omits_dedup" {
                let stored = cache.shard_filter_summaries.peek_ref(&key).unwrap();
                assert!(
                    stored.charge() <= size_of::<super::cache::CachedShardFilterSummary>().max(64),
                    "over-limit summary must omit dedup slice; charge={}",
                    stored.charge()
                );
            }
            assert_eq!(
                cache.cached_shard_filter_definitely_empty(&id, &snap, filter),
                expected,
                "case {name}"
            );
        }
    }

    #[test]
    fn cached_shard_filter_summary_merged_hints_compact_and_hierarchical() {
        use s3v_filter::Filter;
        use s3v_format::checkpoint::PageFilter;
        use s3v_index::centroid_blocks::{Cluster, ClusterFilterHints};
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        struct HintsTestView {
            has_delta: bool,
            l0_centers: Vec<Vec<f64>>,
            clusters: Option<Vec<Cluster>>,
            agg: Option<PageFilter>,
            obj: ObjectRef,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for HintsTestView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                self.agg.as_ref()
            }
            fn page_filter_bits(&self, _: usize) -> Option<&PageFilter> {
                self.agg.as_ref()
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.obj),
                    watermark: 1,
                    first: "",
                    last: "",
                    bytes: 0,
                    summary: Some([1; 4]),
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                self.clusters.as_deref()
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                (!self.l0_centers.is_empty()).then_some(self.l0_centers.as_slice())
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn has_delta_overlay(&self) -> bool {
                self.has_delta
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let mk_hints = |shard_val: i64| {
            let mut h = ClusterFilterHints::default();
            h.observe_metadata(&BTreeMap::from([(
                "shard".into(),
                serde_json::json!(shard_val),
            )]));
            h
        };
        let mk_cluster = |hints: Option<ClusterFilterHints>| Cluster {
            center: vec![0.0, 0.0],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: hints,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };

        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let obj = ObjectRef {
            key: "hints".into(),
            sha256: "b".repeat(64),
            bytes: 64,
        };
        // Aggregate filter includes shard=0..100? Make it permissive so Bloom cannot prune.
        let mut agg = PageFilter::default();
        for v in 0..512i64 {
            agg.insert_term(s3v_format::checkpoint::term("shard", &serde_json::json!(v)));
        }
        let fp_eq = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(0),
        };
        let fp_gt = Filter::Gt {
            field: "shard".into(),
            value: serde_json::Number::from(60),
        };
        let match_eq = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(49),
        };

        // 1. Compact shard: prunes Bloom FP and numeric range while directory is resident AND after eviction.
        let id_c = IndexId {
            tenant: "t".into(),
            index: "idx-compact-hints".into(),
        };
        let m_c = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: obj.clone(),
        };
        let snap_c = Snapshot {
            schema: schema.clone(),
            manifest: Some(m_c.clone()),
            wal: Vec::new(),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
        };
        let key_c = CheckpointKey::new(id_c.clone(), schema.clone(), m_c);
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        let compact_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: false,
            l0_centers: Vec::new(),
            clusters: Some(vec![mk_cluster(Some(mk_hints(49)))]),
            agg: Some(agg.clone()),
            obj: obj.clone(),
        });
        cache
            .centroid_directories
            .remember(key_c.clone(), Arc::clone(&compact_view), 1024);
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_c,
            compact_view.as_ref(),
            &|| true,
        );
        assert!(cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &fp_eq));
        assert!(cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &fp_gt));
        assert!(!cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &match_eq));

        // Evict full directory -> still pruned by summary.
        cache.centroid_directories.invalidate_key(&key_c);
        assert!(cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &fp_eq));
        assert!(cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &fp_gt));

        // Attempting to re-remember from a view without clusters must NOT downgrade merged_hints.
        let bare_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: false,
            l0_centers: Vec::new(),
            clusters: None,
            agg: Some(agg.clone()),
            obj: obj.clone(),
        });
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_c,
            bare_view.as_ref(),
            &|| true,
        );
        assert!(cache.cached_shard_filter_definitely_empty(&id_c, &snap_c, &fp_eq));

        // 1b. Concurrent-admission race: Bloom-only lands first, then hint-bearing writer
        // that originally observed absent upgrades in place and records a scoped upgrade token
        // only when hints commit (never on duplicate, denied commit, or unrelated shard/tenant).
        let id_race = IndexId {
            tenant: "t-race".into(),
            index: "idx-race".into(),
        };
        let id_other_same_tenant = IndexId {
            tenant: "t-race".into(),
            index: "idx-other".into(),
        };
        let id_other_tenant = IndexId {
            tenant: "t-other".into(),
            index: "idx-race".into(),
        };
        let m_race = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: obj.clone(),
        };
        let snap_race = Snapshot {
            schema: schema.clone(),
            manifest: Some(m_race.clone()),
            wal: Vec::new(),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
        };
        let key_race = CheckpointKey::new(id_race.clone(), schema.clone(), m_race);
        let tok_race_0 = cache.shard_hint_upgrade_token("t-race", std::slice::from_ref(&id_race));
        let tok_same_t_0 =
            cache.shard_hint_upgrade_token("t-race", std::slice::from_ref(&id_other_same_tenant));
        let tok_other_t_0 =
            cache.shard_hint_upgrade_token("t-other", std::slice::from_ref(&id_other_tenant));

        let race_bloom_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: false,
            l0_centers: Vec::new(),
            clusters: None,
            agg: Some(agg.clone()),
            obj: obj.clone(),
        });
        let race_hint_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: false,
            l0_centers: Vec::new(),
            clusters: Some(vec![mk_cluster(Some(mk_hints(49)))]),
            agg: Some(agg.clone()),
            obj: obj.clone(),
        });
        // True concurrent absent-entry race: key_race is absent when the hint-bearing
        // writer enters remember_shard_filter_summary_if, so it enters the absent-entry
        // upsert_if branch. Fire a hook right before evict_lock so the Bloom-only writer
        // lands first, then verify the hint-bearing writer upgrades in place and advances
        // only id_race's token.
        assert!(cache.shard_filter_summaries.peek_ref(&key_race).is_none());
        let hook_summaries = cache.shard_filter_summaries.clone();
        let hook_upgrades = Arc::clone(&cache.shard_hint_upgrades);
        let hook_key = key_race.clone();
        let hook_bloom = Arc::clone(&race_bloom_view);
        let hook_fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hook_fired_ref = Arc::clone(&hook_fired);
        let commit_allowed = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let commit_allowed_hook = Arc::clone(&commit_allowed);
        cache
            .shard_filter_summaries
            .set_before_evict_lock_hook(move || {
                hook_fired_ref.store(true, std::sync::atomic::Ordering::Release);
                super::cache::remember_shard_filter_summary_if(
                    &hook_summaries,
                    &hook_upgrades,
                    &hook_key,
                    hook_bloom.as_ref(),
                    &|| true,
                );
                commit_allowed_hook.store(false, std::sync::atomic::Ordering::Release);
            });
        // Denied hint commit must neither overwrite nor bump token even after Bloom-only raced in.
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_race,
            race_hint_view.as_ref(),
            &|| commit_allowed.load(std::sync::atomic::Ordering::Acquire),
        );
        assert!(
            hook_fired.load(std::sync::atomic::Ordering::Acquire),
            "denied commit race test must fire before_evict_lock_hook on absent-entry upsert_if"
        );
        assert!(
            cache
                .peek_resident_shard_filter_summary(&id_race, &snap_race)
                .unwrap()
                .1
                .is_none()
        );
        assert!(!cache.shard_hint_upgraded_since(
            "t-race",
            std::slice::from_ref(&id_race),
            tok_race_0
        ));

        // Now test an allowed hint-bearing writer observing absence while a Bloom-only
        // writer inserts inside before_evict_lock_hook.
        cache.shard_filter_summaries.invalidate_key(&key_race);
        assert!(cache.shard_filter_summaries.peek_ref(&key_race).is_none());
        let hook_summaries = cache.shard_filter_summaries.clone();
        let hook_upgrades = Arc::clone(&cache.shard_hint_upgrades);
        let hook_key = key_race.clone();
        let hook_bloom = Arc::clone(&race_bloom_view);
        let hook_fired_allowed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hook_fired_allowed_ref = Arc::clone(&hook_fired_allowed);
        cache
            .shard_filter_summaries
            .set_before_evict_lock_hook(move || {
                hook_fired_allowed_ref.store(true, std::sync::atomic::Ordering::Release);
                super::cache::remember_shard_filter_summary_if(
                    &hook_summaries,
                    &hook_upgrades,
                    &hook_key,
                    hook_bloom.as_ref(),
                    &|| true,
                );
            });
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_race,
            race_hint_view.as_ref(),
            &|| true,
        );
        assert!(
            hook_fired_allowed.load(std::sync::atomic::Ordering::Acquire),
            "allowed commit race test must fire before_evict_lock_hook on absent-entry upsert_if"
        );
        assert!(
            cache
                .peek_resident_shard_filter_summary(&id_race, &snap_race)
                .unwrap()
                .1
                .is_some(),
            "hint-bearing writer racing after Bloom-only insert must upgrade in place"
        );
        assert!(cache.shard_hint_upgraded_since(
            "t-race",
            std::slice::from_ref(&id_race),
            tok_race_0
        ));
        assert!(
            !cache.shard_hint_upgraded_since(
                "t-race",
                std::slice::from_ref(&id_other_same_tenant),
                tok_same_t_0
            ),
            "unrelated index in same tenant must not see a hint upgrade"
        );
        assert!(
            !cache.shard_hint_upgraded_since(
                "t-other",
                std::slice::from_ref(&id_other_tenant),
                tok_other_t_0
            ),
            "unrelated tenant must not see a hint upgrade"
        );
        // Duplicate hint-bearing call must NOT bump token again.
        let tok_race_1 = cache.shard_hint_upgrade_token("t-race", std::slice::from_ref(&id_race));
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_race,
            race_hint_view.as_ref(),
            &|| true,
        );
        assert!(
            !cache.shard_hint_upgraded_since("t-race", std::slice::from_ref(&id_race), tok_race_1),
            "duplicate hint-bearing admission must not advance upgrade token"
        );

        // 1c. Overflow capacity-boundary regression: evicting A (rev=2) while inserting
        // B (rev=1) advances overflow_rev (0 -> 1); independent overflow_rev tracking
        // prevents numerical cancellation (2 == 1 + 1).
        let tracker = super::cache::ShardHintUpgradeTracker::with_capacity(2);
        let id_a = IndexId {
            tenant: "t-ovf".into(),
            index: "a".into(),
        };
        let id_b = IndexId {
            tenant: "t-ovf".into(),
            index: "b".into(),
        };
        let id_c = IndexId {
            tenant: "t-ovf".into(),
            index: "c".into(),
        };
        let id_other_ovf = IndexId {
            tenant: "t-ovf-other".into(),
            index: "x".into(),
        };
        tracker.record_upgrade(&id_a);
        tracker.record_upgrade(&id_a);
        tracker.record_upgrade(&id_c);
        let members_ab = [id_a.clone(), id_b.clone()];
        let tok_before_evict = tracker.token_for_shards("t-ovf", &members_ab);
        assert_eq!(tok_before_evict.shard_rev, 2);
        assert_eq!(tok_before_evict.overflow_rev, 0);
        // Upgrading B evicts A (oldest), setting overflow_rev=1 and B=1.
        tracker.record_upgrade(&id_b);
        assert!(
            tracker.has_upgrade_since("t-ovf", &members_ab, tok_before_evict),
            "overflow_rev increment must not numerically cancel evicted member revision"
        );
        // Cross-tenant eviction also advances overflow_rev and triggers fail-safe true.
        let tok_before_cross = tracker.token_for_shards("t-ovf", &members_ab);
        tracker.record_upgrade(&id_other_ovf);
        assert!(
            tracker.has_upgrade_since("t-ovf", &members_ab, tok_before_cross),
            "cross-tenant LRU eviction must trigger fail-safe upgrade detection"
        );

        // 2. Hierarchical shard: fail-closed until ALL l0 summaries present; evicted gen fence; overlay safety.
        let id_h = IndexId {
            tenant: "t-hier".into(),
            index: "idx-hier-hints".into(),
        };
        let m_h = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: 10,
            object: obj.clone(),
        };
        let snap_h = Snapshot {
            schema: schema.clone(),
            manifest: Some(m_h.clone()),
            wal: Vec::new(),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
        };
        let key_h = CheckpointKey::new(id_h.clone(), schema, m_h);
        let hier_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: false,
            l0_centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            clusters: None,
            agg: Some(agg),
            obj: obj.clone(),
        });
        cache
            .centroid_directories
            .remember(key_h.clone(), Arc::clone(&hier_view), 1024);
        let gen0 = cache.eviction_generation_snapshot();
        let p0 = HierarchicalL1Partition::new(0, vec![mk_cluster(Some(mk_hints(49)))], None, false);
        let p1 = HierarchicalL1Partition::new(1, vec![mk_cluster(Some(mk_hints(50)))], None, false);
        let interned = cache.intern_checkpoint_key(&key_h);
        cache.remember_l0_filter_summary_if(
            super::HierarchicalPartitionKey {
                checkpoint: Arc::clone(&interned),
                l0: 0,
            },
            &p0,
            gen0,
        );
        // Only 1 of 2 L0 summaries -> fail-closed.
        cache.maybe_upgrade_shard_filter_summary_from_l0(&key_h, hier_view.as_ref(), gen0);
        assert!(!cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &fp_eq));

        // Add 2nd L0 summary, try stale gen -> fenced.
        cache.remember_l0_filter_summary_if(
            super::HierarchicalPartitionKey {
                checkpoint: interned,
                l0: 1,
            },
            &p1,
            gen0,
        );
        cache.maybe_upgrade_shard_filter_summary_from_l0(
            &key_h,
            hier_view.as_ref(),
            gen0.saturating_add(99),
        );
        assert!(!cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &fp_eq));

        // Current gen -> upgrades and prunes both while directory is resident and after eviction!
        cache.maybe_upgrade_shard_filter_summary_from_l0(&key_h, hier_view.as_ref(), gen0);
        assert!(cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &fp_eq));
        assert!(cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &fp_gt));
        assert!(!cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &match_eq));
        assert!(super::hierarchical_search::is_manifest_only_zero_match(
            &cache, &key_h, &hier_view, &fp_eq
        ));
        cache.centroid_directories.invalidate_key(&key_h);
        assert!(cache.cached_shard_filter_definitely_empty(&id_h, &snap_h, &fp_eq));

        // Separate delta-bearing checkpoint: build and upgrade its own summary from a
        // `has_delta_overlay == true` view. Whole-shard pruning must return false both while
        // resident and after eviction, while overlay-aware `is_manifest_only_zero_match` succeeds.
        let id_hd = IndexId {
            tenant: "t-hier-delta".into(),
            index: "idx-hier-delta".into(),
        };
        let m_hd = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 3,
            indexed_through: 10,
            object: obj.clone(),
        };
        let snap_hd = Snapshot {
            schema: snap_h.schema.clone(),
            manifest: Some(m_hd.clone()),
            wal: Vec::new(),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
        };
        let key_hd = CheckpointKey::new(id_hd.clone(), snap_h.schema.clone(), m_hd);
        let hier_delta_view: ProtectedView = Arc::new(HintsTestView {
            has_delta: true,
            l0_centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            clusters: None,
            agg: None,
            obj,
        });
        cache
            .centroid_directories
            .remember(key_hd.clone(), Arc::clone(&hier_delta_view), 1024);
        super::cache::remember_shard_filter_summary_if(
            &cache.shard_filter_summaries,
            &cache.shard_hint_upgrades,
            &key_hd,
            hier_delta_view.as_ref(),
            &|| true,
        );
        let gen_hd = cache.eviction_generation_snapshot();
        let interned_hd = cache.intern_checkpoint_key(&key_hd);
        cache.remember_l0_filter_summary_if(
            super::HierarchicalPartitionKey {
                checkpoint: Arc::clone(&interned_hd),
                l0: 0,
            },
            &p0,
            gen_hd,
        );
        cache.remember_l0_filter_summary_if(
            super::HierarchicalPartitionKey {
                checkpoint: interned_hd,
                l0: 1,
            },
            &p1,
            gen_hd,
        );
        cache.maybe_upgrade_shard_filter_summary_from_l0(&key_hd, hier_delta_view.as_ref(), gen_hd);
        assert!(
            !cache.cached_shard_filter_definitely_empty(&id_hd, &snap_hd, &fp_eq),
            "delta-bearing summary must never skip whole shard while resident"
        );
        assert!(super::hierarchical_search::is_manifest_only_zero_match(
            &cache,
            &key_hd,
            &hier_delta_view,
            &fp_eq
        ));
        cache.centroid_directories.invalidate_key(&key_hd);
        assert!(
            !cache.cached_shard_filter_definitely_empty(&id_hd, &snap_hd, &fp_eq),
            "delta-bearing summary must never skip whole shard after eviction"
        );
    }

    #[tokio::test]
    async fn admit_l1_flight_retains_tracked_handle_across_post_insert_eviction() {
        let id = IndexId {
            tenant: "t-l1-toctou".into(),
            index: "idx-1".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 5,
            object: ObjectRef {
                key: "checkpoints/l1-toctou/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let cache = Arc::new(SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        ));
        let partition = HierarchicalL1Partition::new(0, Vec::new(), None, false);
        let expected_charge = super::cache::hierarchical_partition_charge(&partition);
        assert!(expected_charge > 0);
        let gen_before = cache.eviction_generation();
        let flight = super::cache::L1LoadFlightResult {
            partition: TrackedArc::untracked(partition),
            gen_before,
            admission: Arc::new(parking_lot::Mutex::new(None)),
        };

        let cache_for_hook = Arc::clone(&cache);
        let evicted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let evicted_hook = Arc::clone(&evicted);
        cache
            .hierarchical_l1_partitions
            .set_after_insert_unlock_hook(move || {
                cache_for_hook
                    .hierarchical_l1_partitions
                    .evict_tenant("t-l1-toctou");
                evicted_hook.store(true, std::sync::atomic::Ordering::SeqCst);
            });

        let admitted = cache.admit_l1_flight(&key, &flight);
        assert!(evicted.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(cache.hierarchical_l1_partitions.bytes(), 0);
        assert_eq!(
            cache.hierarchical_l1_partitions.live_bytes(),
            expected_charge
        );
        assert_eq!(
            cache.hierarchical_l1_partitions.pinned_bytes(),
            expected_charge
        );
        assert!(
            admitted.guard().is_some(),
            "admitted handle must retain LiveAllocationGuard across post-insert eviction"
        );
        {
            let slot = flight.admission.lock();
            match slot.as_ref() {
                Some(Some(cached)) => assert!(TrackedArc::ptr_eq(cached, &admitted)),
                Some(None) => panic!("must not cache bogus miss after successful admission"),
                None => panic!("admission slot must be populated"),
            }
        }

        let second = cache.admit_l1_flight(&key, &flight);
        assert!(TrackedArc::ptr_eq(&admitted, &second));

        drop(second);
        drop(admitted);
        assert_eq!(
            cache.hierarchical_l1_partitions.live_bytes(),
            expected_charge
        );
        drop(flight);
        assert_eq!(cache.hierarchical_l1_partitions.live_bytes(), 0);
        assert_eq!(cache.hierarchical_l1_partitions.pinned_bytes(), 0);
    }

    #[tokio::test]
    async fn packed_manifest_from_directory_retains_live_bytes_across_eviction() {
        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct TogglePackedView {
            packed: bool,
            estimate: usize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for TogglePackedView {
            fn packed(&self) -> bool {
                self.packed
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn resident_bytes_estimate(&self) -> usize {
                self.estimate
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct Case {
            name: &'static str,
            packed: bool,
            path: &'static str,
        }
        let cases = [
            Case {
                name: "packed_publish_from_flight",
                packed: true,
                path: "publish",
            },
            Case {
                name: "packed_fast_path",
                packed: true,
                path: "fast_path",
            },
            Case {
                name: "packed_prepublished_flight",
                packed: true,
                path: "prepublished",
            },
            Case {
                name: "unpacked_publish_from_flight",
                packed: false,
                path: "publish",
            },
            Case {
                name: "unpacked_fast_path",
                packed: false,
                path: "fast_path",
            },
        ];

        for case in cases {
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Cosine,
            };
            let id = IndexId {
                tenant: "t-dir-guard".into(),
                index: format!("idx-{}", case.name),
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: format!("checkpoints/dir-guard-{}/manifest", case.name),
                    sha256: "b".repeat(64),
                    bytes: 128,
                },
            };
            let key = CheckpointKey::new(id.clone(), schema, manifest);
            let view: ProtectedView = Arc::new(TogglePackedView {
                packed: case.packed,
                estimate: 4096,
            });
            let mut cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(NoopFactory),
                Arc::new(UnitObserver),
            );
            cache.share_checkpoint_loads(true);
            let dir_charge = 4096usize;
            cache
                .centroid_directories
                .remember(key.clone(), Arc::clone(&view), dir_charge);

            let (handle, flight_lease) = match case.path {
                "publish" => {
                    let flight = super::cache::CanonicalManifestFlightResult::fresh(
                        Arc::clone(&view),
                        cache.eviction_generation(),
                    );
                    (
                        cache.publish_packed_manifest_from_flight(&key, &flight),
                        None,
                    )
                }
                "fast_path" => (
                    cache
                        .packed_manifest_tracked(&EmptyStore, key.clone())
                        .await
                        .expect("fast path ok"),
                    None,
                ),
                "prepublished" => {
                    let (flight, lease) = cache
                        .open_canonical_manifest_shared(&EmptyStore, &key)
                        .await
                        .expect("shared flight ok");
                    let h = cache.publish_packed_manifest_from_flight(&key, &flight);
                    (h, Some((flight, lease)))
                }
                _ => unreachable!(),
            };
            assert_eq!(handle.is_some(), case.packed, "case '{}'", case.name);

            assert!(
                cache.centroid_directories.invalidate_key(&key),
                "case '{}'",
                case.name
            );
            assert_eq!(
                cache.centroid_directories.bytes(),
                0,
                "case '{}'",
                case.name
            );

            // Drop any flight lease first so only `handle` keeps the guard alive.
            drop(flight_lease);

            if case.packed {
                assert_eq!(
                    cache.centroid_directories.live_bytes(),
                    dir_charge,
                    "case '{}' must retain live_bytes until caller drops handle",
                    case.name
                );
                assert_eq!(
                    cache.centroid_directories.pinned_bytes(),
                    dir_charge,
                    "case '{}'",
                    case.name
                );
            } else {
                assert_eq!(
                    cache.centroid_directories.live_bytes(),
                    0,
                    "case '{}' must not pin directory live_bytes for None",
                    case.name
                );
                assert_eq!(
                    cache.centroid_directories.pinned_bytes(),
                    0,
                    "case '{}'",
                    case.name
                );
            }

            drop(handle);
            assert_eq!(
                cache.centroid_directories.live_bytes(),
                0,
                "case '{}' must release live_bytes after handle drop",
                case.name
            );
            assert_eq!(
                cache.centroid_directories.pinned_bytes(),
                0,
                "case '{}'",
                case.name
            );
        }
    }

    #[tokio::test]
    async fn filtered_probe_guard_and_tracked_directory_release_cleanly_on_cancel_and_eviction() {
        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }
        struct SimplePackedView {
            estimate: usize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SimplePackedView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                0
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn resident_bytes_estimate(&self) -> usize {
                self.estimate
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);

        // 1. FilteredProbeGuard::Manifest retains packed_manifests live_bytes through eviction
        //    and releases cleanly when dropped (e.g. request cancellation before upgrade).
        let key_m = CheckpointKey::new(
            IndexId {
                tenant: "t-probe-guard".into(),
                index: "idx-manifest".into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "checkpoints/probe-guard/manifest".into(),
                    sha256: "c".repeat(64),
                    bytes: 64,
                },
            },
        );
        let manifest_charge = 2048usize;
        let view_m: ProtectedView = Arc::new(SimplePackedView {
            estimate: manifest_charge,
        });
        cache
            .packed_manifests
            .remember(key_m.clone(), Some(view_m), manifest_charge);
        let probe = cache
            .open_canonical_view_for_filtered_probe(&EmptyStore, &key_m)
            .await
            .expect("probe ok");
        let guard_m = match probe {
            super::cache::FilteredProbeView::ManifestOnly(_, _, Some(g)) => {
                assert!(matches!(g, super::cache::FilteredProbeGuard::Manifest(_)));
                g
            }
            _ => panic!("expected ManifestOnly with Manifest guard"),
        };
        assert!(cache.packed_manifests.invalidate_key(&key_m));
        assert_eq!(cache.packed_manifests.bytes(), 0);
        assert_eq!(cache.packed_manifests.live_bytes(), manifest_charge);
        assert_eq!(cache.packed_manifests.pinned_bytes(), manifest_charge);
        drop(guard_m);
        assert_eq!(cache.packed_manifests.live_bytes(), 0);
        assert_eq!(cache.packed_manifests.pinned_bytes(), 0);

        // 2. CanonicalManifestFlightResult.tracked_directory retains centroid_directories
        //    live_bytes while flight/lease are alive after eviction, and releases cleanly on drop.
        let key_d = CheckpointKey::new(
            IndexId {
                tenant: "t-probe-guard".into(),
                index: "idx-dir".into(),
            },
            schema,
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "checkpoints/tracked-dir/manifest".into(),
                    sha256: "d".repeat(64),
                    bytes: 64,
                },
            },
        );
        let dir_charge = 4096usize;
        let view_d: ProtectedView = Arc::new(SimplePackedView {
            estimate: dir_charge,
        });
        cache
            .centroid_directories
            .remember(key_d.clone(), view_d, dir_charge);
        let (flight, lease) = cache
            .open_canonical_manifest_shared(&EmptyStore, &key_d)
            .await
            .expect("shared flight ok");
        assert!(lease.is_some());
        assert!(cache.centroid_directories.invalidate_key(&key_d));
        assert_eq!(cache.centroid_directories.bytes(), 0);
        assert_eq!(cache.centroid_directories.live_bytes(), dir_charge);
        assert_eq!(cache.centroid_directories.pinned_bytes(), dir_charge);
        drop(flight);
        // Lease still retains the flight result's `tracked_directory` guard.
        assert_eq!(cache.centroid_directories.live_bytes(), dir_charge);
        assert_eq!(cache.centroid_directories.pinned_bytes(), dir_charge);
        drop(lease);
        assert_eq!(cache.centroid_directories.live_bytes(), 0);
        assert_eq!(cache.centroid_directories.pinned_bytes(), 0);
    }

    #[tokio::test]
    async fn canonical_view_for_planning_at_gen_and_route_plan_retain_live_bytes_across_eviction() {
        struct SimplePackedView {
            estimate: usize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SimplePackedView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn resident_bytes_estimate(&self) -> usize {
                self.estimate
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct SimpleFactory {
            view: ProtectedView,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for SimpleFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.view))
            }
        }

        struct LocalEmptyStore;

        #[async_trait::async_trait]
        impl SnapshotRead for LocalEmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
        }

        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let id = IndexId {
            tenant: "t-plan-guard".into(),
            index: "idx-plan-guard".into(),
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/plan-guard/manifest".into(),
                sha256: "e".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            cursor: 10,
            schema: schema.clone(),
            wal_floor: 10,
            slot_cut: None,
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let view_charge = 4096usize;
        let view: ProtectedView = Arc::new(SimplePackedView {
            estimate: view_charge,
        });
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SimpleFactory {
                view: Arc::clone(&view),
            }),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);

        // 1. Direct canonical_view_for_planning_at_gen retains packed_manifests live_bytes after eviction.
        let (tracked, _) = cache
            .canonical_view_for_planning_at_gen(&LocalEmptyStore, &key)
            .await
            .expect("planning view ok");
        let charged = cache.packed_manifests.bytes();
        assert!(charged >= view_charge);
        cache.evict_index(&id);
        assert_eq!(cache.packed_manifests.bytes(), 0);
        assert_eq!(cache.packed_manifests.live_bytes(), charged);
        assert_eq!(cache.packed_manifests.pinned_bytes(), charged);
        drop(tracked);
        assert_eq!(cache.packed_manifests.live_bytes(), 0);
        assert_eq!(cache.packed_manifests.pinned_bytes(), 0);

        // 2. FilteredQueryPlan returned by plan_filtered_query retains live_bytes across eviction.
        let filter = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(0),
        };
        let qvec = [0.0_f32, 0.0];
        let plan = super::super::route_plan::plan_filtered_query(
            &LocalEmptyStore,
            &id,
            &snapshot,
            &cache,
            crate::CentroidQuery {
                vector: &qvec,
                top_k: 10,
                probes: 2,
                filter: Some(&filter),
            },
        )
        .await
        .expect("plan ok");
        let charged_plan = cache.packed_manifests.bytes();
        assert!(charged_plan >= view_charge);
        cache.evict_index(&id);
        assert_eq!(cache.packed_manifests.bytes(), 0);
        assert_eq!(cache.packed_manifests.live_bytes(), charged_plan);
        assert_eq!(cache.packed_manifests.pinned_bytes(), charged_plan);
        drop(plan);
        assert_eq!(cache.packed_manifests.live_bytes(), 0);
        assert_eq!(cache.packed_manifests.pinned_bytes(), 0);
    }

    #[tokio::test]
    async fn l0_sidecar_partial_caching_coalescing_and_eviction_reload() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use tokio::sync::Notify;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct SidecarView {
            centers: Vec<Vec<f64>>,
            payload: parking_lot::Mutex<Option<Vec<Option<ClusterFilterHints>>>>,
            loads: AtomicUsize,
            entered: parking_lot::Mutex<Option<Arc<Notify>>>,
            release: parking_lot::Mutex<Option<Arc<Notify>>>,
        }

        struct DummyFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for DummyFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SidecarView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _ordinal: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.centers.len()
            }
            fn has_l0_filter_hints(&self) -> bool {
                true
            }
            async fn load_l0_filter_hints(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                self.loads.fetch_add(1, SeqCst);
                let entered = self.entered.lock().clone();
                let release = self.release.lock().clone();
                if let (Some(entered), Some(release)) = (entered, release) {
                    entered.notify_waiters();
                    release.notified().await;
                }
                Ok(self.payload.lock().clone())
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                unreachable!()
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let make_hint = |val: i64| ClusterFilterHints {
            row_count: 5,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 5,
                    numeric_count: 5,
                    min_number: Some(serde_json::Number::from(val)),
                    max_number: Some(serde_json::Number::from(val)),
                },
            )]),
            fields_truncated: false,
        };
        let id = IndexId {
            tenant: "t-sidecar".into(),
            index: "idx-sidecar".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 100,
            object: ObjectRef {
                key: "checkpoints/sidecar/manifest".into(),
                sha256: "d".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let filter_c99 = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(99),
        };
        let compiled_c99 = s3v_format::checkpoint::CompiledPageFilter::compile(&filter_c99);

        // (a) Partial sidecar containing a None entry is fetched at most once across repeated calls.
        let view = Arc::new(SidecarView {
            centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            payload: parking_lot::Mutex::new(Some(vec![None, Some(make_hint(1))])),
            loads: AtomicUsize::new(0),
            entered: parking_lot::Mutex::new(None),
            release: parking_lot::Mutex::new(None),
        });
        let cache = Arc::new(SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        ));
        for _ in 0..4 {
            cache
                .seed_l0_filter_summaries_from_sidecar(
                    &EmptyStore,
                    &key,
                    view.as_ref(),
                    cache.eviction_generation_snapshot(),
                )
                .await
                .unwrap();
        }
        assert_eq!(
            view.loads.load(SeqCst),
            1,
            "partial sidecar with None entry must be fetched only once"
        );
        assert!(
            cache.cached_l0_filter_definitely_empty(&key, 1, &compiled_c99, &filter_c99),
            "present L0=1 hint must still be seeded and prune non-matching filters"
        );
        assert!(
            !cache.cached_l0_filter_definitely_empty(&key, 0, &compiled_c99, &filter_c99),
            "unavailable L0=0 slot must stay unpruned"
        );
        assert!(
            !cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_c99),
            "partial sidecar must not upgrade shard-level merged_hints"
        );

        // (c) After each eviction entry point, a fresh sidecar load runs cleanly.
        let mut expected_loads = 1usize;
        for mode in ["evict_index", "evict_indexes", "evict_tenant"] {
            match mode {
                "evict_index" => {
                    cache.evict_index(&id);
                }
                "evict_indexes" => {
                    let set = std::collections::HashSet::from([&id]);
                    cache.evict_indexes(&set);
                }
                _ => {
                    cache.evict_tenant(&id.tenant);
                }
            }
            assert_eq!(cache.resident_bytes(), 0, "{mode} must release all bytes");
            assert_eq!(
                cache.stats().live_bytes,
                0,
                "{mode} must return live_bytes to 0"
            );
            cache
                .seed_l0_filter_summaries_from_sidecar(
                    &EmptyStore,
                    &key,
                    view.as_ref(),
                    cache.eviction_generation_snapshot(),
                )
                .await
                .unwrap();
            expected_loads += 1;
            assert_eq!(
                view.loads.load(SeqCst),
                expected_loads,
                "{mode} must clear sidecar seeded state so reload runs"
            );
        }

        // Missing sidecar (Ok(None)) is also marked seeded and reloaded after eviction.
        *view.payload.lock() = None;
        cache.evict_index(&id);
        let loads_before_none = view.loads.load(SeqCst);
        for _ in 0..3 {
            cache
                .seed_l0_filter_summaries_from_sidecar(
                    &EmptyStore,
                    &key,
                    view.as_ref(),
                    cache.eviction_generation_snapshot(),
                )
                .await
                .unwrap();
        }
        assert_eq!(
            view.loads.load(SeqCst),
            loads_before_none + 1,
            "Ok(None) sidecar must not be re-probed indefinitely"
        );

        // (b) Concurrent cold callers coalesce into a single sidecar load flight.
        *view.payload.lock() = Some(vec![None, Some(make_hint(1))]);
        cache.evict_index(&id);
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        *view.entered.lock() = Some(Arc::clone(&entered));
        *view.release.lock() = Some(Arc::clone(&release));
        let loads_before_race = view.loads.load(SeqCst);
        let gen_race = cache.eviction_generation_snapshot();
        let (c1, c2) = (Arc::clone(&cache), Arc::clone(&cache));
        let (v1, v2) = (Arc::clone(&view), Arc::clone(&view));
        let (k1, k2) = (key.clone(), key.clone());
        let t1 = tokio::spawn(async move {
            c1.seed_l0_filter_summaries_from_sidecar(&EmptyStore, &k1, v1.as_ref(), gen_race)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("leader entered sidecar load");
        let t2 = tokio::spawn(async move {
            c2.seed_l0_filter_summaries_from_sidecar(&EmptyStore, &k2, v2.as_ref(), gen_race)
                .await
        });
        tokio::time::timeout(
            Duration::from_secs(5),
            cache.l0_filter_hint_loads.wait_for_overlaps(1),
        )
        .await
        .expect("follower coalesced onto leader flight");
        release.notify_waiters();
        t1.await.expect("t1 join").expect("t1 ok");
        t2.await.expect("t2 join").expect("t2 ok");
        assert_eq!(
            view.loads.load(SeqCst),
            loads_before_race + 1,
            "concurrent cold callers must share a single sidecar GET/decode flight"
        );
        assert!(cache.cached_l0_filter_definitely_empty(&key, 1, &compiled_c99, &filter_c99));

        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[tokio::test]
    async fn l0_sidecar_summary_upgrades_atomically_with_l1_terms_filter_and_balances_bytes() {
        use s3v_index::centroid_blocks::{Cluster, ClusterFieldHint, ClusterFilterHints};

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct UpgradeFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for UpgradeFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
        }

        struct UpgradeView {
            centers: Vec<Vec<f64>>,
            sidecar: Vec<Option<ClusterFilterHints>>,
            partition: Arc<HierarchicalL1Partition>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for UpgradeView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.centers.len()
            }
            fn has_l0_filter_hints(&self) -> bool {
                true
            }
            async fn load_l0_filter_hints(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                Ok(Some(self.sidecar.clone()))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                Ok(Arc::clone(&self.partition))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let hint = ClusterFilterHints {
            row_count: 10,
            fields: BTreeMap::from([
                (
                    "cluster".to_owned(),
                    ClusterFieldHint {
                        present_count: 10,
                        numeric_count: 10,
                        min_number: Some(serde_json::Number::from(7)),
                        max_number: Some(serde_json::Number::from(7)),
                    },
                ),
                (
                    "tag".to_owned(),
                    ClusterFieldHint {
                        present_count: 10,
                        numeric_count: 0,
                        min_number: None,
                        max_number: None,
                    },
                ),
            ]),
            fields_truncated: false,
        };
        let present_term = s3v_format::checkpoint::term("tag", &serde_json::json!("present"));
        let partition_with_terms = Arc::new(HierarchicalL1Partition::new(
            0,
            vec![Cluster {
                center: vec![0.0, 0.0],
                pages: Vec::new(),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: Some(vec![present_term]),
                filter_hints: Some(hint.clone()),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }],
            None,
            false,
        ));
        let partition_without_terms = HierarchicalL1Partition::new(
            0,
            vec![Cluster {
                center: vec![0.0, 0.0],
                pages: Vec::new(),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }],
            None,
            false,
        );
        let partition_terms_only = HierarchicalL1Partition::new(
            0,
            vec![Cluster {
                center: vec![0.0, 0.0],
                pages: Vec::new(),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: Some(vec![present_term]),
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }],
            None,
            false,
        );

        let id = IndexId {
            tenant: "t-upgrade".into(),
            index: "idx-upgrade".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 100,
            object: ObjectRef {
                key: "checkpoints/upgrade/manifest".into(),
                sha256: "e".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let ref_key = HierarchicalPartitionKeyRef {
            checkpoint: &key,
            l0: 0,
        };
        let view = Arc::new(UpgradeView {
            centers: vec![vec![0.0, 0.0]],
            sidecar: vec![Some(hint.clone())],
            partition: Arc::clone(&partition_with_terms),
        });
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(UpgradeFactory),
            Arc::new(UnitObserver),
        );

        let tag_absent = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("absent"),
        };
        let tag_present = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("present"),
        };
        let cluster_miss = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(999),
        };
        let c_absent = s3v_format::checkpoint::CompiledPageFilter::compile(&tag_absent);
        let c_present = s3v_format::checkpoint::CompiledPageFilter::compile(&tag_present);
        let c_cluster_miss = s3v_format::checkpoint::CompiledPageFilter::compile(&cluster_miss);

        // 1. Seed from sidecar -> hints present, terms_filter absent.
        let gen0 = cache.eviction_generation_snapshot();
        cache
            .seed_l0_filter_summaries_from_sidecar(&EmptyStore, &key, view.as_ref(), gen0)
            .await
            .unwrap();
        let seeded_before = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("sidecar summary cached");
        assert!(seeded_before.has_merged_hints());
        assert!(!seeded_before.has_terms_filter());
        drop(seeded_before);
        assert!(
            !cache.cached_l0_filter_definitely_empty(&key, 0, &c_absent, &tag_absent),
            "string equality filter cannot prune before L1 terms_filter upgrade"
        );
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_miss, &cluster_miss));

        // 2. Stale generation must not upgrade the sidecar-seeded summary.
        let _ = cache
            .eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        cache.ensure_l0_filter_summary(&key, 0, partition_with_terms.as_ref(), gen0);
        assert!(
            !cache
                .l0_filter_summaries
                .peek_ref(&ref_key)
                .expect("summary still present")
                .has_terms_filter(),
            "stale generation must not upgrade cached L0 summary"
        );

        // 3. Load L1 partition with current generation -> atomic upgrade adds terms_filter.
        let gen_cur = cache.eviction_generation_snapshot();
        let _ = cache
            .hierarchical_l1_partition(&EmptyStore, view.as_ref(), &key, 0)
            .await
            .unwrap();
        let upgraded = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("upgraded summary cached");
        assert!(upgraded.has_terms_filter());
        assert!(upgraded.has_merged_hints());
        drop(upgraded);
        assert!(
            cache.cached_l0_filter_definitely_empty(&key, 0, &c_absent, &tag_absent),
            "string equality filter must prune after terms_filter upgrade"
        );
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 0, &c_present, &tag_present));
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_miss, &cluster_miss));

        // 4. Subsequent poorer partition must not clobber terms_filter or merged_hints.
        cache.ensure_l0_filter_summary(&key, 0, &partition_without_terms, gen_cur);
        let retained = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("summary retained");
        assert!(retained.has_terms_filter());
        assert!(retained.has_merged_hints());
        drop(retained);

        // 5. Eviction balances resident_bytes and live_bytes back to 0.
        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);

        // 6. Reverse order: terms_filter-only L1 summary followed by sidecar preserves both.
        let gen_rev = cache.eviction_generation_snapshot();
        cache.ensure_l0_filter_summary(&key, 0, &partition_terms_only, gen_rev);
        cache
            .seed_l0_filter_summaries_from_sidecar(&EmptyStore, &key, view.as_ref(), gen_rev)
            .await
            .unwrap();
        let merged = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("merged summary cached");
        assert!(merged.has_terms_filter());
        assert!(merged.has_merged_hints());
        drop(merged);
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_absent, &tag_absent));
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_miss, &cluster_miss));
        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[tokio::test]
    async fn l0_sidecar_flight_fences_eviction_before_init_and_in_flight() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::collections::BTreeMap;
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering::SeqCst;
        use tokio::sync::Notify;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct FenceFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for FenceFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
        }

        struct GatedSidecarView {
            centers: Vec<Vec<f64>>,
            payload: Option<Vec<Option<ClusterFilterHints>>>,
            loads: AtomicUsize,
            entered: Option<Arc<Notify>>,
            release: Option<Arc<Notify>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for GatedSidecarView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.centers.len()
            }
            fn has_l0_filter_hints(&self) -> bool {
                true
            }
            async fn load_l0_filter_hints(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                self.loads.fetch_add(1, SeqCst);
                if let (Some(entered), Some(release)) = (&self.entered, &self.release) {
                    entered.notify_waiters();
                    release.notified().await;
                }
                Ok(self.payload.clone())
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                unreachable!()
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let make_hint = |val: i64| ClusterFilterHints {
            row_count: 4,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 4,
                    numeric_count: 4,
                    min_number: Some(serde_json::Number::from(val)),
                    max_number: Some(serde_json::Number::from(val)),
                },
            )]),
            fields_truncated: false,
        };
        let id = IndexId {
            tenant: "t-sidecar-fence".into(),
            index: "idx-sidecar-fence".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "checkpoints/sidecar-fence/manifest".into(),
                sha256: "e".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let ref_key_0 = HierarchicalPartitionKeyRef {
            checkpoint: &key,
            l0: 0,
        };
        let f_cluster_1 = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(1),
        };
        let f_cluster_2 = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(2),
        };
        let c_cluster_1 = s3v_format::checkpoint::CompiledPageFilter::compile(&f_cluster_1);
        let c_cluster_2 = s3v_format::checkpoint::CompiledPageFilter::compile(&f_cluster_2);

        let cache = Arc::new(SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(FenceFactory),
            Arc::new(UnitObserver),
        ));
        let gen_before_evict = cache.eviction_generation_snapshot();
        cache.evict_index(&id);
        let view_stale = Arc::new(GatedSidecarView {
            centers: vec![vec![0.0, 0.0]],
            payload: Some(vec![Some(make_hint(1))]),
            loads: AtomicUsize::new(0),
            entered: None,
            release: None,
        });
        cache
            .seed_l0_filter_summaries_from_sidecar(
                &EmptyStore,
                &key,
                view_stale.as_ref(),
                gen_before_evict,
            )
            .await
            .unwrap();
        assert_eq!(
            view_stale.loads.load(SeqCst),
            0,
            "stale generation before flight initialization must not issue a sidecar GET"
        );
        assert!(cache.l0_filter_summaries.peek_ref(&ref_key_0).is_none());
        assert!(cache.shard_filter_summaries.peek_ref(&key).is_none());
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);

        // (b1) Eviction while leader is blocked in GET prevents publication under the newer gen.
        let entered_1 = Arc::new(Notify::new());
        let release_1 = Arc::new(Notify::new());
        let view_old_1 = Arc::new(GatedSidecarView {
            centers: vec![vec![0.0, 0.0]],
            payload: Some(vec![Some(make_hint(1))]),
            loads: AtomicUsize::new(0),
            entered: Some(Arc::clone(&entered_1)),
            release: Some(Arc::clone(&release_1)),
        });
        let gen_old_1 = cache.eviction_generation_snapshot();
        let leader_1 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let view = Arc::clone(&view_old_1);
            async move {
                cache
                    .seed_l0_filter_summaries_from_sidecar(
                        &EmptyStore,
                        &key,
                        view.as_ref(),
                        gen_old_1,
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered_1.notified())
            .await
            .expect("leader_1 entered sidecar GET");
        cache.evict_index(&id);
        release_1.notify_waiters();
        leader_1.await.expect("leader_1 join").expect("leader_1 ok");
        assert_eq!(view_old_1.loads.load(SeqCst), 1);
        assert!(
            cache.l0_filter_summaries.peek_ref(&ref_key_0).is_none(),
            "pre-eviction leader must not publish summaries after eviction"
        );
        assert!(
            cache.shard_filter_summaries.peek_ref(&key).is_none(),
            "pre-eviction leader must not mark sidecar seeded after eviction"
        );
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);

        // (b2) Post-eviction caller must not join a pre-eviction flight and its data must survive.
        let entered_2 = Arc::new(Notify::new());
        let release_2 = Arc::new(Notify::new());
        let view_old_2 = Arc::new(GatedSidecarView {
            centers: vec![vec![0.0, 0.0]],
            payload: Some(vec![Some(make_hint(1))]),
            loads: AtomicUsize::new(0),
            entered: Some(Arc::clone(&entered_2)),
            release: Some(Arc::clone(&release_2)),
        });
        let gen_old_2 = cache.eviction_generation_snapshot();
        let leader_2 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let view = Arc::clone(&view_old_2);
            async move {
                cache
                    .seed_l0_filter_summaries_from_sidecar(
                        &EmptyStore,
                        &key,
                        view.as_ref(),
                        gen_old_2,
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered_2.notified())
            .await
            .expect("leader_2 entered sidecar GET");
        cache.evict_index(&id);
        let gen_new = cache.eviction_generation_snapshot();
        assert_ne!(gen_old_2, gen_new);
        let view_new = Arc::new(GatedSidecarView {
            centers: vec![vec![0.0, 0.0]],
            payload: Some(vec![Some(make_hint(2))]),
            loads: AtomicUsize::new(0),
            entered: None,
            release: None,
        });
        // Must complete without waiting for leader_2 (distinct generation-scoped flight key).
        tokio::time::timeout(
            Duration::from_secs(5),
            cache.seed_l0_filter_summaries_from_sidecar(
                &EmptyStore,
                &key,
                view_new.as_ref(),
                gen_new,
            ),
        )
        .await
        .expect("post-eviction caller must not block on pre-eviction flight")
        .expect("post-eviction load ok");
        assert_eq!(view_new.loads.load(SeqCst), 1);
        assert_eq!(
            cache.l0_filter_hint_loads.telemetry().overlaps,
            0,
            "post-eviction caller must not coalesce onto pre-eviction flight"
        );
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_1, &f_cluster_1));
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_2, &f_cluster_2));

        // Release stale leader and confirm it does not clobber post-eviction state.
        release_2.notify_waiters();
        leader_2.await.expect("leader_2 join").expect("leader_2 ok");
        assert!(cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_1, &f_cluster_1));
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_2, &f_cluster_2));

        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[tokio::test]
    async fn l0_filter_summary_warm_hits_do_not_rebuild_when_terms_or_hints_unavailable() {
        use s3v_index::centroid_blocks::{
            Cluster, ClusterFieldHint, ClusterFilterHints, MAX_FILTER_HINT_FIELDS, MAX_FILTER_TERMS,
        };
        use std::collections::BTreeMap;
        use std::sync::atomic::Ordering::SeqCst;

        struct EmptyStore;
        #[async_trait::async_trait]
        impl SnapshotRead for EmptyStore {
            async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<bytes::Bytes>> {
                unreachable!()
            }
        }

        struct WarmFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for WarmFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                unreachable!()
            }
        }

        struct PartitionView {
            centers: Vec<Vec<f64>>,
            sidecar: Option<Vec<Option<ClusterFilterHints>>>,
            partition: Arc<HierarchicalL1Partition>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for PartitionView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.centers.len()
            }
            fn has_l0_filter_hints(&self) -> bool {
                self.sidecar.is_some()
            }
            async fn load_l0_filter_hints(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                Ok(self.sidecar.clone())
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                Ok(Arc::clone(&self.partition))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let make_hints = |prefix: &str, count: usize| ClusterFilterHints {
            row_count: 2,
            fields: (0..count)
                .map(|i| {
                    (
                        format!("{prefix}_{i}"),
                        ClusterFieldHint {
                            present_count: 2,
                            numeric_count: 2,
                            min_number: Some(serde_json::Number::from(0)),
                            max_number: Some(serde_json::Number::from(1)),
                        },
                    )
                })
                .collect(),
            fields_truncated: false,
        };
        let overflow_docs: Vec<VersionedDocument> = (0..=MAX_FILTER_TERMS)
            .map(|i| VersionedDocument {
                document: s3v_proto::Document {
                    key: format!("doc-{i}"),
                    vector: vec![0.0, 0.0],
                    metadata: BTreeMap::from([(
                        "tag".to_owned(),
                        serde_json::json!(format!("v-{i}")),
                    )]),
                    text: None,
                },
                sequence: 1,
            })
            .collect();
        let overflow_terms = s3v_index::centroid_blocks::summarize(&overflow_docs);
        assert!(
            overflow_terms.is_none(),
            "fixture must exceed MAX_FILTER_TERMS so filter_terms is permanently unavailable"
        );

        let per_cluster_fields = (MAX_FILTER_HINT_FIELDS / 2) + 1;
        let cluster_a = Cluster {
            center: vec![0.0, 0.0],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: overflow_terms,
            filter_hints: Some(make_hints("a", per_cluster_fields)),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let cluster_b = Cluster {
            center: vec![1.0, 0.0],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: Some(make_hints("b", per_cluster_fields)),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        assert!(
            ClusterFilterHints::merge_from_clusters([&cluster_a, &cluster_b]).is_none(),
            "fixture must exceed MAX_FILTER_HINT_FIELDS across clusters so merged_hints is None"
        );

        let partition = Arc::new(HierarchicalL1Partition::new(
            0,
            vec![cluster_a, cluster_b],
            None,
            false,
        ));
        let sidecar_hint = ClusterFilterHints {
            row_count: 4,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 4,
                    numeric_count: 4,
                    min_number: Some(serde_json::Number::from(7)),
                    max_number: Some(serde_json::Number::from(7)),
                },
            )]),
            fields_truncated: false,
        };

        let id = IndexId {
            tenant: "t-warm-summary".into(),
            index: "idx-warm-summary".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 20,
            object: ObjectRef {
                key: "checkpoints/warm-summary/manifest".into(),
                sha256: "f".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let ref_key = HierarchicalPartitionKeyRef {
            checkpoint: &key,
            l0: 0,
        };
        let f_cluster_99 = s3v_filter::Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(99),
        };
        let c_cluster_99 = s3v_format::checkpoint::CompiledPageFilter::compile(&f_cluster_99);

        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(WarmFactory),
            Arc::new(UnitObserver),
        );

        // 1. Cold L1 load with permanently unavailable terms_filter and merged_hints builds once.
        let cold_view = PartitionView {
            centers: vec![vec![0.0, 0.0]],
            sidecar: None,
            partition: Arc::clone(&partition),
        };
        let _ = cache
            .hierarchical_l1_partition(&EmptyStore, &cold_view, &key, 0)
            .await
            .unwrap();
        assert_eq!(cache.l0_summary_rebuilds.load(SeqCst), 1);
        let initial = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("attempted L0 summary cached");
        assert!(initial.l1_attempted());
        assert!(!initial.has_terms_filter());
        assert!(!initial.has_merged_hints());
        drop(initial);
        assert!(!cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_99, &f_cluster_99));

        // Subsequent warm hits must not rebuild the summary again.
        let gen_cur = cache.eviction_generation_snapshot();
        for _ in 0..5 {
            cache.ensure_l0_filter_summary(&key, 0, partition.as_ref(), gen_cur);
            let _ = cache
                .hierarchical_l1_partition(&EmptyStore, &cold_view, &key, 0)
                .await
                .unwrap();
        }
        assert_eq!(
            cache.l0_summary_rebuilds.load(SeqCst),
            1,
            "warm hits must not rebuild an already-attempted incomplete L0 summary"
        );

        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);

        // 2. Sidecar-seeded summary upgrades once on L1 load, preserves hints, and stops rebuilding.
        let seeded_view = PartitionView {
            centers: vec![vec![0.0, 0.0]],
            sidecar: Some(vec![Some(sidecar_hint)]),
            partition: Arc::clone(&partition),
        };
        let gen_seeded = cache.eviction_generation_snapshot();
        cache
            .seed_l0_filter_summaries_from_sidecar(&EmptyStore, &key, &seeded_view, gen_seeded)
            .await
            .unwrap();
        let before_l1 = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("sidecar summary cached");
        assert!(!before_l1.l1_attempted());
        assert!(before_l1.has_merged_hints());
        assert!(!before_l1.has_terms_filter());
        drop(before_l1);

        let rebuilds_before_l1 = cache.l0_summary_rebuilds.load(SeqCst);
        let _ = cache
            .hierarchical_l1_partition(&EmptyStore, &seeded_view, &key, 0)
            .await
            .unwrap();
        assert_eq!(
            cache.l0_summary_rebuilds.load(SeqCst),
            rebuilds_before_l1 + 1
        );
        let after_l1 = cache
            .l0_filter_summaries
            .peek_ref(&ref_key)
            .expect("upgraded summary cached");
        assert!(after_l1.l1_attempted());
        assert!(after_l1.has_merged_hints());
        assert!(!after_l1.has_terms_filter());
        drop(after_l1);
        assert!(
            cache.cached_l0_filter_definitely_empty(&key, 0, &c_cluster_99, &f_cluster_99),
            "sidecar merged_hints must be preserved when L1 summary cannot enrich"
        );

        let gen_after = cache.eviction_generation_snapshot();
        for _ in 0..5 {
            cache.ensure_l0_filter_summary(&key, 0, partition.as_ref(), gen_after);
            let _ = cache
                .hierarchical_l1_partition(&EmptyStore, &seeded_view, &key, 0)
                .await
                .unwrap();
        }
        assert_eq!(
            cache.l0_summary_rebuilds.load(SeqCst),
            rebuilds_before_l1 + 1,
            "warm hits after sidecar-to-L1 attempt must not rebuild again"
        );

        cache.evict_index(&id);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[test]
    fn peek_resident_shard_filter_hints_is_zero_io_and_non_promoting() {
        use s3v_format::checkpoint::PageFilter;
        use s3v_index::centroid_blocks::ClusterFilterHints;
        use s3v_proto::{Metric, model::FORMAT_VERSION};

        let make_key = |idx_name: &str, generation: u64| {
            let id = IndexId {
                tenant: "peek-tenant".into(),
                index: idx_name.into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation,
                indexed_through: 10 * generation,
                object: ObjectRef {
                    key: format!("m-{idx_name}-{generation}"),
                    sha256: format!("{generation:064x}"),
                    bytes: 64,
                },
            };
            let snap = Snapshot {
                wal_floor: 0,
                cursor: 10 * generation,
                manifest: Some(manifest.clone()),
                slot_cut: None,
                wal: Vec::new(),
                schema: schema.clone(),
            };
            let key = CheckpointKey::new(id.clone(), schema, manifest);
            (id, snap, key)
        };

        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(UnitObserver),
        );

        let (id_a, snap_a, key_a) = make_key("shard-a", 1);
        let (id_a_v2, snap_a_v2, _key_a_v2) = make_key("shard-a", 2);
        let no_manifest_snap = Snapshot {
            manifest: None,
            ..snap_a.clone()
        };

        // Missing manifest or missing cache entry returns None.
        assert!(
            cache
                .peek_resident_shard_filter_hints(&id_a, &no_manifest_snap)
                .is_none()
        );
        assert!(
            cache
                .peek_resident_shard_filter_summary(&id_a, &no_manifest_snap)
                .is_none()
        );
        assert!(
            cache
                .peek_resident_shard_filter_hints(&id_a, &snap_a)
                .is_none()
        );
        assert!(
            cache
                .peek_resident_shard_filter_summary(&id_a, &snap_a)
                .is_none()
        );

        let mut hints_a = ClusterFilterHints::default();
        let mut meta_a = std::collections::BTreeMap::new();
        meta_a.insert("tag".to_owned(), serde_json::json!("alpha"));
        hints_a.observe_metadata(&meta_a);
        let view_a = super::TestSummaryView {
            packed: true,
            has_delta: Some(false),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "pa".into(),
                sha256: "1".repeat(64),
                bytes: 16,
            },
        };
        let summary_a =
            cache::CachedShardFilterSummary::from_view(&view_a).with_merged_hints(hints_a.clone());
        let charge_a = summary_a.charge();
        assert!(cache.shard_filter_summaries.try_remember_if(
            key_a.clone(),
            summary_a,
            charge_a,
            || true
        ));

        // Matching entry returns exact hints and overlay flag; mismatched generation misses.
        assert_eq!(
            cache.peek_resident_shard_filter_hints(&id_a, &snap_a),
            Some((Some(hints_a.clone()), false))
        );
        assert_eq!(
            cache.peek_resident_shard_filter_summary(&id_a, &snap_a),
            Some((None, Some(hints_a.clone()), false))
        );
        assert!(
            cache
                .peek_resident_shard_filter_hints(&id_a_v2, &snap_a_v2)
                .is_none()
        );

        // Non-packed summary is visible to hints peek, hidden from packed summary peek.
        let (id_np, snap_np, key_np) = make_key("shard-np", 1);
        let view_np = super::TestSummaryView {
            packed: false,
            has_delta: Some(true),
            pages: Vec::new(),
            obj: ObjectRef {
                key: "pnp".into(),
                sha256: "2".repeat(64),
                bytes: 16,
            },
        };
        let summary_np =
            cache::CachedShardFilterSummary::from_view(&view_np).with_merged_hints(hints_a.clone());
        let charge_np = summary_np.charge();
        assert!(cache.shard_filter_summaries.try_remember_if(
            key_np,
            summary_np,
            charge_np,
            || true
        ));
        assert_eq!(
            cache.peek_resident_shard_filter_hints(&id_np, &snap_np),
            Some((Some(hints_a.clone()), true))
        );
        assert!(
            cache
                .peek_resident_shard_filter_summary(&id_np, &snap_np)
                .is_none()
        );

        // Non-promoting check: peeking key_a must not increment CLOCK frequency.
        let freq_of = |key: &CheckpointKey| {
            let hash = super::read_cache::cache_key_hash(key);
            let idx = (hash as usize) & (super::read_cache::READ_CACHE_STRIPES - 1);
            let stripe = cache.shard_filter_summaries.stripes[idx].read();
            stripe
                .entries
                .peek_hashed_with_freq(hash, key)
                .expect("entry resident")
                .0
        };
        let freq_before = freq_of(&key_a);
        for _ in 0..5 {
            let _ = cache.peek_resident_shard_filter_hints(&id_a, &snap_a);
            let _ = cache.peek_resident_shard_filter_summary(&id_a, &snap_a);
        }
        assert_eq!(freq_of(&key_a), freq_before);

        // Confirm PageFilter::default() passes through summary peek cleanly.
        let (id_pf, snap_pf, key_pf) = make_key("shard-pf", 1);
        struct PfView(PageFilter);
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for PfView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn aggregate_page_filter(&self) -> Option<&PageFilter> {
                Some(&self.0)
            }
            fn packed_totals(&self) -> Option<(usize, u64, u64)> {
                Some((1, 1, 1))
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        let pf = PageFilter::default();
        let pf_view = PfView(pf.clone());
        let summary_pf =
            cache::CachedShardFilterSummary::from_view(&pf_view).with_merged_hints(hints_a.clone());
        let charge_pf = summary_pf.charge();
        assert!(cache.shard_filter_summaries.try_remember_if(
            key_pf,
            summary_pf,
            charge_pf,
            || true
        ));
        assert_eq!(
            cache.peek_resident_shard_filter_summary(&id_pf, &snap_pf),
            Some((Some(pf), Some(hints_a), false))
        );
    }

    #[tokio::test]
    async fn empty_delta_overlay_skips_hydration_admission_and_preserves_wal_overlay() {
        use s3v_proto::{Document, Metric, model::FORMAT_VERSION};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct DeltaToggleView {
            obj: ObjectRef,
            has_delta: bool,
            load_calls: AtomicUsize,
            key_load_calls: AtomicUsize,
            delta_deleted: BTreeSet<String>,
            delta_records: Records,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for DeltaToggleView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.obj),
                    watermark: 1,
                    first: "",
                    last: "",
                    bytes: 0,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn has_delta_overlay(&self) -> bool {
                self.has_delta
            }
            fn delta_overlay_encoded_bytes(&self) -> usize {
                if self.has_delta { 256 } else { 0 }
            }
            async fn load_delta_overlay(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<(BTreeSet<String>, Records)> {
                self.load_calls.fetch_add(1, Ordering::SeqCst);
                Ok((self.delta_deleted.clone(), self.delta_records.clone()))
            }
            async fn load_delta_overlay_for_keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &BTreeSet<&str>,
            ) -> Result<(BTreeSet<String>, Records)> {
                self.key_load_calls.fetch_add(1, Ordering::SeqCst);
                Ok((self.delta_deleted.clone(), self.delta_records.clone()))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_page_keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let make_doc = |key: &str, sequence: u64, x: f32| VersionedDocument {
            sequence,
            document: Document {
                key: key.into(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let ckpt = CheckpointKey::new(
            IndexId {
                tenant: "t-no-delta".into(),
                index: "idx-no-delta".into(),
            },
            schema,
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "checkpoints/1/manifest".into(),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
            },
        );
        let obj = ObjectRef {
            key: "checkpoints/1/page".into(),
            sha256: "b".repeat(64),
            bytes: 64,
        };
        let mut cache =
            SnapshotCache::new(128 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        cache.cold_hydration = crate::snapshot::cache::ColdHydrationBudget::with_test_limits(
            1,
            1,
            1024,
            Duration::from_millis(20),
        );
        let blobs = crate::snapshot::cache_tests::EmptySnapshotRead;
        let held_leader = cache
            .cold_hydration
            .leaders
            .clone()
            .acquire_owned()
            .await
            .unwrap();

        // 1. Confirmed delta-free checkpoint bypasses leader permits, loader, and cache insert.
        let empty_view = DeltaToggleView {
            obj: obj.clone(),
            has_delta: false,
            load_calls: AtomicUsize::new(0),
            key_load_calls: AtomicUsize::new(0),
            delta_deleted: BTreeSet::new(),
            delta_records: BTreeMap::new(),
        };
        let keys = BTreeSet::from(["k-wal"]);
        let direct = cache
            .delta_overlay(&blobs, &empty_view, &ckpt)
            .await
            .unwrap();
        assert!(direct.changed.is_empty() && direct.records.is_empty());
        let direct_keys = cache
            .delta_overlay_for_keys(&blobs, &empty_view, &ckpt, &keys)
            .await
            .unwrap();
        assert!(direct_keys.changed.is_empty() && direct_keys.records.is_empty());

        let wal_only = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::from(["k-wal".into(), "k-del".into()]),
            records: BTreeMap::from([("k-wal".into(), make_doc("k-wal", 5, 1.0))]),
        });
        let merged_empty = super::compact_search::merge_delta_and_wal_overlay(
            &blobs,
            &cache,
            &ckpt,
            &empty_view,
            wal_only,
        )
        .await
        .unwrap();
        assert_eq!(
            merged_empty.changed,
            BTreeSet::from(["k-wal".into(), "k-del".into()])
        );
        assert_eq!(merged_empty.records["k-wal"].sequence, 5);
        assert_eq!(empty_view.load_calls.load(Ordering::SeqCst), 0);
        assert_eq!(empty_view.key_load_calls.load(Ordering::SeqCst), 0);
        assert!(cache.delta_overlays.get(&ckpt).is_none());

        // 2. Positive control: genuine delta still enforces leader permits and preserves WAL precedence.
        let delta_view = DeltaToggleView {
            obj,
            has_delta: true,
            load_calls: AtomicUsize::new(0),
            key_load_calls: AtomicUsize::new(0),
            delta_deleted: BTreeSet::from(["d-del".into()]),
            delta_records: BTreeMap::from([
                ("d-only".into(), make_doc("d-only", 2, 0.25)),
                ("k-wal".into(), make_doc("k-wal", 2, 0.5)),
                ("k-del".into(), make_doc("k-del", 2, 0.75)),
            ]),
        };
        let err = match cache.delta_overlay(&blobs, &delta_view, &ckpt).await {
            Ok(_) => panic!("genuine delta must be blocked when leader permits are exhausted"),
            Err(err) => err,
        };
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Capacity error for genuine delta under exhausted leader permit, got: {err:?}"
        );
        assert_eq!(delta_view.load_calls.load(Ordering::SeqCst), 0);

        drop(held_leader);
        let wal_override = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::from(["k-wal".into(), "k-del".into()]),
            records: BTreeMap::from([("k-wal".into(), make_doc("k-wal", 9, 1.0))]),
        });
        let merged = super::compact_search::merge_delta_and_wal_overlay(
            &blobs,
            &cache,
            &ckpt,
            &delta_view,
            wal_override,
        )
        .await
        .unwrap();
        assert_eq!(delta_view.load_calls.load(Ordering::SeqCst), 1);
        assert_eq!(merged.records["d-only"].sequence, 2);
        assert_eq!(merged.records["k-wal"].sequence, 9);
        assert!(!merged.records.contains_key("k-del"));
        assert!(merged.changed.contains("d-del"));
        assert!(merged.changed.contains("k-del"));
    }
}
