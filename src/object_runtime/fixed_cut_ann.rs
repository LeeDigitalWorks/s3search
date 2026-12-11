//! Signed protected ANN reads on the very same encrypted checkpoint and WAL suffix.
use super::*;

const INDEXED: usize = 16_384;
const BATCHES: usize = 255;
const ROWS: usize = 128;
const SECONDS: usize = 20;
#[derive(Copy, Clone)]
enum Comparison {
    Group,
    Loader,
    Lag,
}

impl Comparison {
    fn label(self) -> &'static str {
        match self {
            Self::Group => "group",
            Self::Loader => "loader",
            Self::Lag => "lag",
        }
    }

    fn cuts(self) -> &'static [(usize, &'static [(u64, usize)])] {
        // Each pair fixes one immutable cut; alternate the order as the tail grows.
        match self {
            Self::Group => &[(BATCHES, &[(16, 1), (4, 1), (4, 1), (16, 1)])],
            Self::Loader => &[(BATCHES, &[(16, 1), (16, 2), (16, 2), (16, 1)])],
            Self::Lag => &[
                (16, &[(16, 1), (16, 2)]),
                (32, &[(16, 2), (16, 1)]),
                (64, &[(16, 1), (16, 2)]),
                (128, &[(16, 2), (16, 1)]),
            ],
        }
    }
}

async fn metered<F: std::future::Future>(f: F) -> F::Output {
    crate::object_coordinator::BACKING_READS
        .scope(Default::default(), f)
        .await
}

async fn append_range(hot: &Tenant, start: usize, end: usize) {
    for first in (start..end).step_by(ROWS) {
        let token = hot
            .writer
            .apply(
                &hot.principal,
                &hot.id,
                &hot.token,
                &format!("fixed-ann-{first}"),
                batch(first, ROWS),
            )
            .await
            .unwrap();
        assert_eq!(
            (token.first_sequence, token.last_sequence),
            ((first + 1) as u64, (first + ROWS) as u64)
        );
    }
}

async fn snapshot_bytes(tenant: &Tenant) -> Vec<u8> {
    serde_json::to_vec(&tenant.metadata.snapshot(&tenant.id).await.unwrap()).unwrap()
}

async fn hot_ann(reader: &Router, row: usize, ordinal: usize, batches: usize) -> Result<()> {
    let run = call(
        reader,
        "TESTHOT",
        "/QueryVectors",
        json!({"topK":1, "queryVector":{"float32":doc(row).vector}}),
    );
    let ((id, status, body), groups) = s3v_query::snapshot::with_ann_wal_group_trace(
        crate::read_trace::REQUIRE_ANN_SUCCESS.scope((), run),
    )
    .await;
    eprintln!(
        "{}",
        json!({"event":"fixed_ann_hot","request_id":id,"ordinal":ordinal,"status":status,
        "group_trace":groups})
    );
    success(status, &body)?;
    assert_eq!(body["vectors"], json!([{"key":doc(row).key}]));
    assert_eq!(groups.dropped, 0);
    assert_eq!(
        groups.groups.iter().map(|g| g.batches).sum::<usize>(),
        batches
    );
    assert!(groups.groups.iter().all(|g| g.verified_at_us.is_some()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed 16/4/4/16 native WAL group comparison on one protected fixed ANN cut"]
async fn signed_fixed_cut_ann_wal_groups() {
    assert!(
        crate::read_trace::request_enabled("QueryVectors"),
        "run with mixed-timing"
    );
    OBSERVE_WAL
        .scope((), fixed_cut_arms(Comparison::Group))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed protected 16-slot loader fetch widths 1/2/2/1 on one immutable full tail"]
async fn signed_fixed_cut_ann_loader_width() {
    assert!(
        crate::read_trace::request_enabled("QueryVectors"),
        "run with mixed-timing"
    );
    OBSERVE_WAL
        .scope((), fixed_cut_arms(Comparison::Loader))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed loader widths at bounded checkpoint lags on a fixed centroid checkpoint"]
async fn signed_fixed_cut_ann_loader_lag() {
    assert!(
        crate::read_trace::request_enabled("QueryVectors"),
        "run with mixed-timing"
    );
    OBSERVE_WAL.scope((), fixed_cut_arms(Comparison::Lag)).await;
}

async fn fixed_cut_arms(comparison: Comparison) {
    let waits = combined_candidate_settings();
    let cpu = Arc::new(Semaphore::new(4));
    let io = ImmutableIoBudget::with_bounded_checkpoint_admission(
        ImmutableIoBudget::DEFAULT_CONCURRENCY,
    )
    .unwrap();
    let make =
        |name| Tenant::with_admission(name, 1, &io, &cpu, waits, Duration::from_millis(5), 4);
    let mut hot = make("hot").await;
    let mut quiet = make("quiet").await;
    // The 128-row seed alone is below the threshold for posting construction.
    append_range(&hot, BASE, INDEXED).await;
    let generation = hot
        .metadata
        .snapshot(&hot.id)
        .await
        .unwrap()
        .manifest
        .unwrap()
        .generation;
    hot.writer
        .checkpoint(&hot.principal, &hot.id, &hot.token, generation)
        .await
        .unwrap();
    hot.writer
        .compact(&hot.principal, &hot.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let mut previous = INDEXED;
    let mut arm = 0;
    let mut prior_refs = Vec::new();
    let checkpoint = hot
        .metadata
        .snapshot(&hot.id)
        .await
        .unwrap()
        .manifest
        .unwrap();
    for &(batches, policies) in comparison.cuts() {
        let cursor = INDEXED + batches * ROWS;
        append_range(&hot, previous, cursor).await;
        previous = cursor;
        let cut = hot.metadata.snapshot(&hot.id).await.unwrap();
        assert_eq!(cut.cursor, cursor as u64);
        assert_eq!(cut.manifest.as_ref(), Some(&checkpoint));
        assert!(cut.wal.starts_with(&prior_refs));
        prior_refs.clone_from(&cut.wal);
        assert_eq!(cut.wal_floor, INDEXED as u64);
        assert_eq!(
            cut.manifest.as_ref().unwrap().indexed_through,
            INDEXED as u64
        );
        assert_eq!(cut.wal.len(), batches);
        assert!(cut.wal.iter().all(|r| r.slot.is_some()));
        let original = serde_json::to_vec(&cut).unwrap();
        let quiet_cut = snapshot_bytes(&quiet).await;
        let digest = s3v_format::layout::checksum(&original);

        for &(slots, loader) in policies {
            let settings = ReadWaits {
                ann_wal_group_slots: Some(slots),
                ann_wal_loader_width: Some(loader),
                ..waits
            };
            let reset = |tenant| {
                fresh_decode_reader(
                    tenant,
                    true,
                    false,
                    true,
                    settings,
                    Some(Duration::from_millis(50)),
                )
            };
            hot = reset(hot);
            quiet = reset(quiet);
            assert_eq!(snapshot_bytes(&hot).await, original);
            assert_eq!(snapshot_bytes(&quiet).await, quiet_cut);
            let reader = router(&[&hot, &quiet], ServingRole::Reader);
            // A single cold probe must pass the asserted ANN route and exact top-1 check before traffic.
            hot_ann(&reader, cursor - 1, usize::MAX, batches)
                .await
                .unwrap();
            decode_fixture_query(&reader, "quiet", BASE - 1)
                .await
                .unwrap();
            assert_eq!(hot.reader.decoded_wal_batch_budget().reserved_bytes(), 0);

            eprintln!(
                "{}",
                json!({"event":"fixed_ann_start","arm":arm,"slots":slots,"cut_sha256":digest,
            "comparison":comparison.label(),"loader_width":loader,
            "indexed":INDEXED,"cursor":cursor,"batches":batches,"seconds":SECONDS,
            "hot_hz":4,"quiet_hz":2,"point_hz":1,"quiet_offset_ms":125,"point_offset_ms":375,
            "io_capacity":io.capacity(),"cpu_permits":cpu.available_permits(),
            "cache_bytes":PACKAGED_CHECKPOINT_CACHE_BYTES,"wal_width":1,"probes":13})
            );
            let hot_before = hot.store.stats();
            let quiet_before = quiet.store.stats();
            let start = Instant::now() + Duration::from_millis(50);
            let ((h, hl), (q, ql), (p, pl)) = tokio::join!(
                signed_arrivals(start, SECONDS, 4, |i| metered(hot_ann(
                    &reader,
                    INDEXED + ROWS * (i * 37 % batches) + i % ROWS,
                    i,
                    batches
                ))),
                signed_arrivals(start + Duration::from_millis(125), SECONDS, 2, |i| {
                    metered(decode_fixture_query(&reader, "quiet", i % BASE))
                }),
                signed_arrivals(start + Duration::from_millis(375), SECONDS, 1, |i| {
                    metered(fixed_key_points(
                        &reader,
                        "TESTHOT",
                        [cursor - 1, INDEXED + ((i % batches) * ROWS), 4, cursor - 2],
                        [true; 4],
                        Some("fixed_ann_point"),
                    ))
                }),
            );
            let drain_ms = start
                .elapsed()
                .saturating_sub(Duration::from_secs(SECONDS as u64))
                .as_millis();
            let store_delta =
                |before: crate::object_coordinator::StoreStats,
                 after: crate::object_coordinator::StoreStats| {
                    json!({"get_and_head_calls": after.get_calls - before.get_calls,
                "bytes": after.get_response_bytes - before.get_response_bytes})
                };
            let hot_backing = store_delta(hot_before, hot.store.stats());
            let quiet_backing = store_delta(quiet_before, quiet.store.stats());
            assert_eq!(
                (
                    io.active_owner().available_permits(),
                    io.available_pending()
                ),
                io.capacity()
            );
            assert_eq!(hot.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
            assert_eq!(quiet.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
            assert_eq!(cpu.available_permits(), 4);
            assert_eq!(snapshot_bytes(&hot).await, original);
            assert_eq!(snapshot_bytes(&quiet).await, quiet_cut);
            assert!(
                h.iter().any(|(_, error)| error.is_none()),
                "no successful timed ANN requests"
            );
            eprintln!(
                "{}",
                json!({"event":"fixed_ann_end","arm":arm,"slots":slots,"cut_sha256":digest,
            "loader_width":loader,"drain_ms":drain_ms,"backing":{"hot":hot_backing,"quiet":quiet_backing},
            "hot":summary(&h),"quiet":summary(&q),"point":summary(&p),
            "arrival_lag":{"hot":hl,"quiet":ql,"point":pl}})
            );
            arm += 1;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare protected point reads on one signed immutable 32-slot tail"]
async fn signed_fixed_cut_protected_point_replay() {
    assert!(
        crate::read_trace::request_enabled("GetVectors"),
        "run with checkpoint-cpu"
    );
    const TAIL: usize = 32;
    let waits = combined_candidate_settings();
    let cpu = Arc::new(Semaphore::new(4));
    let io = ImmutableIoBudget::with_bounded_checkpoint_admission(
        ImmutableIoBudget::DEFAULT_CONCURRENCY,
    )
    .unwrap();
    let mut hot =
        Tenant::with_admission("hot", 1, &io, &cpu, waits, Duration::from_millis(5), 4).await;
    let cursor = BASE + TAIL * ROWS;
    append_range(&hot, BASE, cursor - ROWS).await;
    let mut last = batch(cursor - ROWS, ROWS);
    // Two writes to one checkpoint key within the final slot and a delete of another.
    let mut changed = doc(1);
    changed.vector = doc(cursor - 2).vector;
    last[0] = Mutation::Delete { key: doc(0).key };
    last[1] = Mutation::Delete {
        key: changed.key.clone(),
    };
    last[2] = Mutation::Upsert {
        document: changed.clone(),
    };
    hot.writer
        .apply(&hot.principal, &hot.id, &hot.token, "point-final", last)
        .await
        .unwrap();
    let cut = hot.metadata.snapshot(&hot.id).await.unwrap();
    assert_eq!(cut.cursor, cursor as u64);
    assert_eq!(cut.manifest.as_ref().unwrap().indexed_through, BASE as u64);
    assert_eq!(
        cut.wal
            .iter()
            .filter(|r| r.token.last_sequence > BASE as u64)
            .count(),
        TAIL
    );
    let original = serde_json::to_vec(&cut).unwrap();
    let digest = s3v_format::layout::checksum(&original);
    for (arm, newest) in [false, true, true, false].into_iter().enumerate() {
        let settings = ReadWaits {
            protected_same_cut: true,
            newest_first_keys: newest,
            ann_wal_group_slots: Some(16),
            ann_wal_loader_width: Some(1),
            ..waits
        };
        hot = fresh_decode_reader(
            hot,
            true,
            false,
            true,
            settings,
            Some(Duration::from_millis(50)),
        );
        assert_eq!(snapshot_bytes(&hot).await, original);
        let reader = router(&[&hot], ServingRole::Reader);
        eprintln!(
            "{}",
            json!({"event":"fixed_point_start","arm":arm,"newest":newest,
            "cut_sha256":digest,"cursor":cursor,"indexed":BASE,"tail":TAIL,"wal_width":1,
            "cache_bytes":PACKAGED_CHECKPOINT_CACHE_BYTES,"cpu_permits":cpu.available_permits(),
            "io_capacity":io.capacity(),"samples_per_class":4})
        );
        // Fixed rotation balances each case's position. No inter-request plaintext survives.
        for round in 0..4 {
            for offset in 0..7 {
                let class = (round + offset) % 7;
                let cases = [
                    ("recent", vec![cursor - 1], vec![doc(cursor - 1)]),
                    ("old", vec![BASE], vec![doc(BASE)]),
                    ("checkpoint", vec![4], vec![doc(4)]),
                    ("missing", vec![cursor], vec![]),
                    ("overwrite", vec![1], vec![changed.clone()]),
                    ("delete", vec![0], vec![]),
                    (
                        "mixed",
                        vec![cursor - 1, BASE, 0, 1, cursor],
                        vec![doc(cursor - 1), doc(BASE), changed.clone()],
                    ),
                ];
                let (label, keys, expected) = &cases[class];
                let keys: Vec<_> = keys.iter().map(|i| doc(*i).key).collect();
                let before = hot.store.stats();
                let (id, status, body) = call(
                    &reader,
                    "TESTHOT",
                    "/GetVectors",
                    json!({"keys":keys,"returnData":true}),
                )
                .await;
                let after = hot.store.stats();
                success(status, &body).unwrap();
                let rows = body["vectors"].as_array().unwrap();
                assert_eq!(rows.len(), expected.len());
                for d in expected {
                    assert!(rows.contains(&json!({"key":d.key,"data":{"float32":d.vector}})));
                }
                assert_eq!(hot.reader.wal_key_summary_usage(), (0, 0));
                assert_eq!(hot.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
                eprintln!(
                    "{}",
                    json!({"event":"fixed_point_sample","request_id":id,"arm":arm,
                    "class":label,"round":round,"wal_store_gets":after.slot_get_calls-before.slot_get_calls,
                    "all_store_gets":after.get_calls-before.get_calls,"all_store_bytes":after.get_response_bytes-before.get_response_bytes})
                );
            }
        }
        drop(reader);
        assert_eq!(snapshot_bytes(&hot).await, original);
        eprintln!("{}", json!({"event":"fixed_point_end","arm":arm}));
    }
}
