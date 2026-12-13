use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "two signed three-phase directory scheduling windows"]
async fn signed_directory_recovery() {
    for items in [1, 4] {
        signed_arm(items, MAINTENANCE_INTERVAL, ServingRole::Direct).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare signed overload and recovery with shorter indexing intervals"]
async fn signed_directory_interval() {
    for seconds in [5, 2, 1] {
        signed_arm(4, Duration::from_secs(seconds), ServingRole::Direct).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched signed direct and backlog publishers with concurrent maintenance"]
async fn signed_directory_publishers() {
    for role in [ServingRole::Direct, ServingRole::Backlog] {
        signed_arm(4, MAINTENANCE_INTERVAL, role).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched signed snapshot and encryption admission under concurrent maintenance"]
async fn signed_directory_admission() {
    for (snapshot_ms, encryption_ms) in [(0, 0), (20, 5), (20, 5), (0, 0)] {
        signed_admission_arm(
            4,
            MAINTENANCE_INTERVAL,
            ServingRole::Backlog,
            ReadWaits {
                snapshot: Duration::from_millis(snapshot_ms),
                ..Default::default()
            },
            Duration::from_millis(encryption_ms),
            4,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched posting page concurrency under signed overload and recovery"]
async fn signed_directory_posting_window() {
    for window in [4, 2, 2, 4] {
        signed_admission_arm(
            4,
            MAINTENANCE_INTERVAL,
            ServingRole::Backlog,
            ReadWaits {
                snapshot: Duration::from_millis(20),
                ..Default::default()
            },
            Duration::from_millis(5),
            window,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed overload and recovery with bounded read CPU admission"]
async fn signed_materialized_read_cpu_wait() {
    for cpu_ms in [0, 5, 5, 0] {
        signed_admission_arm(
            4,
            MAINTENANCE_INTERVAL,
            ServingRole::Backlog,
            ReadWaits {
                snapshot: Duration::from_millis(20),
                cpu: Duration::from_millis(cpu_ms),
                ..Default::default()
            },
            Duration::from_millis(5),
            4,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed comparison of one reserved checkpoint WAL pending slot"]
async fn signed_checkpoint_wal_reserve() {
    for reserve_wal in [false, true, true, false] {
        signed_admission_arm(
            4,
            MAINTENANCE_INTERVAL,
            ServingRole::Backlog,
            ReadWaits {
                snapshot: Duration::from_millis(20),
                reserve_wal,
                ..Default::default()
            },
            Duration::from_millis(5),
            4,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed overload and recovery with publication-scoped writer schema"]
async fn signed_publication_writer_schema() {
    for reuse_writer_schema in [false, true, true, false] {
        signed_admission_arm(
            4,
            MAINTENANCE_INTERVAL,
            ServingRole::Backlog,
            ReadWaits {
                snapshot: Duration::from_millis(20),
                reuse_writer_schema,
                ..Default::default()
            },
            Duration::from_millis(5),
            4,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "single signed writer-schema reuse fixture for checkpoint stage attribution"]
async fn signed_checkpoint_publication_diagnosis() {
    checkpoint_load_arm(0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "request-correlated physical WAL overlap during signed overload"]
async fn signed_hot_wal_overlap() {
    OBSERVE_WAL.scope((), checkpoint_load_arm(0)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched signed checkpoint publication load admission under overload"]
async fn signed_checkpoint_load_admission() {
    for wait_ms in [0, 20, 20, 0] {
        checkpoint_load_arm(wait_ms).await;
    }
}

async fn checkpoint_load_arm(wait_ms: u64) {
    wal_admission_arm(wait_ms, false, 0, 0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched physical WAL GETs with and without in-flight sharing"]
async fn signed_wal_read_sharing() {
    for share in [false, true, true, false] {
        OBSERVE_WAL
            .scope((), wal_admission_arm(0, share, 0, 0))
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bounded CPU admission after shared WAL fetch under signed load"]
async fn signed_shared_wal_cpu_wait() {
    for cpu_ms in [0, 5, 5, 0] {
        OBSERVE_WAL
            .scope((), wal_admission_arm(0, true, cpu_ms, 0))
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "posting and overlay CPU admission with WAL sharing and bounded replay admission"]
async fn signed_centroid_scoring_cpu_wait() {
    for scoring_ms in [0, 5, 5, 0] {
        OBSERVE_WAL
            .scope((), wal_admission_arm(0, true, 5, scoring_ms))
            .await;
    }
}

async fn wal_admission_arm(wait_ms: u64, share_wal: bool, cpu_ms: u64, scoring_ms: u64) {
    publication_admission_arm(ReadWaits {
        share_wal,
        scoring_cpu: Duration::from_millis(scoring_ms),
        cpu: Duration::from_millis(cpu_ms),
        checkpoint_load_wait: Duration::from_millis(wait_ms),
        ..Default::default()
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "stable writer base revalidation under signed concurrent publication"]
async fn signed_verified_publication_base() {
    for reuse_publication_base in [false, true, true, false] {
        let waits = ReadWaits {
            share_wal: true,
            cpu: Duration::from_millis(5),
            scoring_cpu: Duration::from_millis(5),
            reuse_publication_base,
            ..Default::default()
        };
        OBSERVE_WAL
            .scope((), publication_admission_arm(waits))
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "conditional-create-first signed publication comparison"]
async fn signed_create_first_publication() {
    for create_first in [false, true, true, false] {
        publication_comparison(
            ReadWaits {
                create_first,
                ..Default::default()
            },
            MAINTENANCE_INTERVAL,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "checkpoint cadence with create-first publication under signed mixed load"]
async fn signed_create_first_checkpoint_cadence() {
    for seconds in [5, 2, 2, 5] {
        publication_comparison(
            ReadWaits {
                create_first: true,
                ..Default::default()
            },
            Duration::from_secs(seconds),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "open-index reader reap precheck at a two-second maintenance interval"]
async fn signed_reader_reap_precheck() {
    for precheck in [false, true, true, false] {
        publication_comparison(
            ReadWaits {
                create_first: true,
                precheck_reader_reap: precheck,
                ..Default::default()
            },
            Duration::from_secs(2),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "reuse an authenticated slot after maintenance changes the selected cut"]
async fn signed_verified_retry_slot() {
    for enabled in [false, true, true, false] {
        publication_comparison(
            ReadWaits {
                create_first: true,
                precheck_reader_reap: true,
                verified_retry_slot: enabled,
                ..Default::default()
            },
            Duration::from_secs(2),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "conditional-create version reuse for new planned requests"]
async fn signed_planned_request_version() {
    for enabled in [false, true, true, false] {
        publication_comparison(
            ReadWaits {
                create_first: true,
                precheck_reader_reap: true,
                verified_retry_slot: true,
                planned_request_version: enabled,
                ..Default::default()
            },
            Duration::from_secs(2),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "version reuse after a confirmed committing update"]
async fn signed_committing_request_version() {
    for enabled in [false, true, true, false] {
        publication_comparison(
            ReadWaits {
                create_first: true,
                precheck_reader_reap: true,
                verified_retry_slot: true,
                planned_request_version: true,
                committing_request_version: enabled,
                ..Default::default()
            },
            Duration::from_secs(2),
        )
        .await;
    }
}

async fn publication_comparison(waits: ReadWaits, interval: Duration) {
    let waits = ReadWaits {
        share_wal: true,
        cpu: Duration::from_millis(5),
        scoring_cpu: Duration::from_millis(5),
        reuse_publication_base: true,
        ..waits
    };
    OBSERVE_WAL
        .scope((), publication_admission_at_interval(waits, interval))
        .await;
}

async fn publication_admission_arm(waits: ReadWaits) {
    publication_admission_at_interval(waits, MAINTENANCE_INTERVAL).await;
}

async fn publication_admission_at_interval(waits: ReadWaits, interval: Duration) {
    signed_admission_arm(
        4,
        interval,
        ServingRole::Backlog,
        ReadWaits {
            snapshot: Duration::from_millis(20),
            reuse_writer_schema: true,
            ..waits
        },
        Duration::from_millis(5),
        4,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "paired signed workload with one missed hot checkpoint during overload"]
async fn signed_directory_missed_checkpoint() {
    for retry in [false, true, true, false] {
        signed_checkpoint_miss_arm(retry, None).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed comparison with pending storage saturated through the failure record"]
async fn signed_checkpoint_failure_recovery() {
    for repair in [false, true, true, false] {
        signed_checkpoint_miss_arm(true, Some(repair)).await;
    }
}

async fn signed_checkpoint_miss_arm(retry: bool, repair: Option<bool>) {
    CHECKPOINT_MISS
        .scope(
            CheckpointMiss {
                retry,
                repair,
                held: Mutex::new(None),
                start: OnceLock::new(),
                observed_ms: OnceLock::new(),
            },
            signed_admission_arm(
                4,
                MAINTENANCE_INTERVAL,
                ServingRole::Backlog,
                ReadWaits {
                    snapshot: Duration::from_millis(20),
                    ..Default::default()
                },
                Duration::from_millis(5),
                4,
            ),
        )
        .await;
}

pub(super) async fn fixed_tail_points(app: &Router, tenant: &str, first: usize) -> Result<()> {
    fixed_key_points(
        app,
        tenant,
        [first, first + 1, first + 2, first + 3],
        [true; 4],
        None,
    )
    .await
}

pub(super) async fn fixed_key_points(
    app: &Router,
    tenant: &str,
    ids: [usize; 4],
    present: [bool; 4],
    class: Option<&str>,
) -> Result<()> {
    let docs = ids.map(doc);
    let keys = docs.each_ref().map(|d| &d.key);
    let (id, status, body) = call(
        app,
        tenant,
        "/GetVectors",
        json!({"keys":keys,"returnData":true}),
    )
    .await;
    if let Some(class) = class {
        eprintln!(
            "{}",
            json!({"event":"fixed_key_class","request_id":id,"class":class})
        );
    }
    success(status, &body)?;
    let rows = body["vectors"].as_array().unwrap();
    assert_eq!(
        rows.len(),
        present.iter().filter(|&&expected| expected).count()
    );
    for (d, expected) in docs.into_iter().zip(present) {
        if expected {
            assert!(rows.contains(&json!({"key":d.key,"data":{"float32":d.vector}})));
        }
    }
    Ok(())
}

const POINT_CLASSES: [&str; 6] = ["recent", "old", "checkpoint", "deleted", "missing", "mixed"];
async fn fixed_tail_request(app: &Router, cursor: usize, i: usize, mixed: bool) -> Result<()> {
    if !mixed {
        return fixed_tail_points(app, "TESTHOT", cursor - 4 * (1 + i % 4)).await;
    }
    let class = i % POINT_CLASSES.len();
    let (ids, present) = match class {
        0 => ([cursor - 4, cursor - 3, cursor - 2, cursor - 1], [true; 4]),
        1 => ([BASE, BASE + 1, BASE + 2, BASE + 3], [true; 4]),
        2 => ([4, 5, 6, 7], [true; 4]),
        3 => ([0, 1, 2, 3], [false; 4]),
        4 => ([cursor, cursor + 1, cursor + 2, cursor + 3], [false; 4]),
        _ => ([cursor - 1, BASE, 4, cursor], [true, true, true, false]),
    };
    fixed_key_points(app, "TESTHOT", ids, present, Some(POINT_CLASSES[class])).await
}

// Reset only reader-local state. All four arms read the same encrypted objects,
// control revision, checkpoint and WAL references, with no intervening writes.
pub(super) const PACKAGED_CHECKPOINT_CACHE_BYTES: usize = 128 * 1024 * 1024;

pub(super) fn fresh_decode_reader(
    mut tenant: Tenant,
    reuse: bool,
    coalesced: bool,
    same_cut: bool,
    waits: ReadWaits,
    protected_wait: Option<Duration>,
) -> Tenant {
    let engine = Arc::try_unwrap(tenant.reader)
        .ok()
        .expect("all signed routers must have drained");
    if let Some(cpu_wait) = protected_wait {
        let mut reader = configure_serving_reader_cache(
            engine,
            true,
            13,
            false,
            reuse,
            PACKAGED_CHECKPOINT_CACHE_BYTES,
        )
        .unwrap()
        .with_snapshot_pending_wait(Duration::ZERO)
        .with_materialized_read_cpu_wait(cpu_wait)
        .with_wal_fetch_width(1)
        .unwrap();
        if let Some(wait) = waits.protected_posting_cpu_wait {
            reader = reader.with_protected_posting_cpu_wait(wait).unwrap();
        }
        if waits.protected_same_cut && waits.newest_first_keys {
            reader.enable_newest_first_keys();
            assert_eq!(reader.wal_key_summary_usage(), (0, 0));
        }
        if same_cut {
            reader.enable_protected_same_cut_replay().unwrap();
        }
        if let Some(slots) = waits.ann_wal_group_slots {
            reader = reader.with_protected_ann_wal_group_slots(slots).unwrap();
        } else if waits.retirement_ann_candidate == Some(true) {
            reader = reader.with_protected_ann_wal_sharing().unwrap();
        }
        if let Some(width) = waits.ann_wal_loader_width {
            reader = reader.with_ann_wal_loader_width(width).unwrap();
        }
        tenant.reader = Arc::new(reader);
        return tenant;
    }
    let mut reader = engine
        .with_checkpoint_cache_policy(waits.reader_cache_bytes, false)
        .with_centroid_scoring_cpu_wait(waits.scoring_cpu)
        .unwrap()
        .with_wal_read_sharing()
        .unwrap();
    reader.enable_newest_first_keys();
    reader.enable_wal_key_summaries();
    if reuse {
        reader = reader.with_verified_wal_decode_reuse().unwrap();
    }
    if coalesced {
        reader.enable_verified_wal_decode_flights().unwrap();
    }
    tenant.reader = Arc::new(reader);
    tenant
}

pub(super) async fn decode_fixture_query(reader: &Router, lane: &str, row: usize) -> Result<()> {
    let key = if lane == "hot" {
        "TESTHOT"
    } else {
        "TESTQUIET"
    };
    let (id, status, body) = call(
        reader,
        key,
        "/QueryVectors",
        json!({"topK":1, "queryVector":{"float32":doc(row).vector}}),
    )
    .await;
    eprintln!(
        "{}",
        json!({"event":"fixed_decode_query", "lane":lane, "request_id":id,"status":status})
    );
    success(status, &body)?;
    assert_eq!(body["vectors"], json!([{"key":doc(row).key}]));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched fixed-cut verified WAL decode reuse with overlapping signed readers"]
async fn signed_fixed_tail_verified_wal_decode() {
    fixed_tail_decode_arms(None, false, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "packaged protected reader cache on an encrypted fixed cut, with no persistent cache"]
async fn signed_fixed_tail_protected_wal_decode() {
    fixed_tail_decode_arms(Some(Duration::ZERO), false, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "protected WAL reuse with a bounded CPU wait at replay and exact scoring"]
async fn signed_fixed_tail_protected_cpu_wait() {
    fixed_tail_decode_arms(Some(Duration::from_millis(50)), false, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "join verified WAL decodes before GET admission with matched cached signed reads"]
async fn signed_fixed_tail_coalesced_wal_decode() {
    fixed_tail_decode_arms(None, true, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "same-cut protected full replay with weak verified decode in both signed arms"]
async fn signed_fixed_tail_same_cut_replay() {
    fixed_tail_decode_arms(Some(Duration::from_millis(50)), false, true).await;
}

async fn fixed_tail_decode_arms(
    protected_wait: Option<Duration>,
    compare_flights: bool,
    compare_replay: bool,
) {
    let protected = protected_wait.is_some();
    const BATCHES: usize = 162;
    const ROWS: usize = 128;
    const SECONDS: usize = 20;
    let waits = combined_candidate_settings();
    assert_eq!(waits.reader_cache_bytes, 2 << 20);
    let io = ImmutableIoBudget::default();
    let cpu = Arc::new(Semaphore::new(4));
    let tenant =
        |name| Tenant::with_admission(name, 1, &io, &cpu, waits, Duration::from_millis(5), 4);
    let mut hot = tenant("hot").await;
    let mut quiet = tenant("quiet").await;
    for n in 0..BATCHES {
        let first = BASE + n * ROWS;
        let ack = hot
            .writer
            .apply(
                &hot.principal,
                &hot.id,
                &hot.token,
                &format!("fixed-{n}"),
                batch(first, ROWS),
            )
            .await
            .unwrap();
        assert_eq!(
            (ack.first_sequence, ack.last_sequence),
            ((first + 1) as u64, (first + ROWS) as u64)
        );
    }
    let cursor = BASE + ROWS * BATCHES;
    let cut = hot.metadata.snapshot(&hot.id).await.unwrap();
    assert_eq!(cut.cursor, cursor as u64);
    assert_eq!(cut.manifest.as_ref().unwrap().indexed_through, BASE as u64);
    assert_eq!(
        cut.wal
            .iter()
            .filter(|r| r.token.last_sequence > BASE as u64)
            .count(),
        BATCHES
    );
    if protected {
        use object_store::{ObjectStoreExt, path::Path};
        for object in [
            &cut.manifest.as_ref().unwrap().object,
            &cut.wal.last().unwrap().object,
        ] {
            let encoded = hot
                .store
                .get(&Path::from(object.key.as_str()))
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            crate::crypto::inspect_envelope(&encoded).unwrap();
        }
    }
    let cut = serde_json::to_value(&cut).unwrap();
    for (arm, candidate) in [false, true, true, false].into_iter().enumerate() {
        let reuse = compare_flights || compare_replay || candidate;
        let same_cut = compare_replay && candidate;
        let coalesced = compare_flights && candidate;
        hot = fresh_decode_reader(hot, reuse, coalesced, same_cut, waits, protected_wait);
        quiet = fresh_decode_reader(quiet, reuse, coalesced, same_cut, waits, protected_wait);
        let reader = router(&[&hot, &quiet], ServingRole::Reader);
        eprintln!(
            "{}",
            json!({"event":"fixed_decode_arm","arm":arm,"reuse":reuse,"coalesced":coalesced,"same_cut_replay":same_cut,"protected":protected})
        );
        let cold_start = Instant::now();
        decode_fixture_query(&reader, "hot", cursor - 1)
            .await
            .unwrap();
        let cold_hot_ms = cold_start.elapsed().as_millis();
        decode_fixture_query(&reader, "quiet", BASE - 1)
            .await
            .unwrap();
        eprintln!("{}", json!({"event":"fixed_decode_arrivals","arm":arm}));
        let before = hot.store.stats();
        #[cfg(target_os = "linux")]
        let cpu_start = linux_clock::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
        let start = Instant::now() + Duration::from_millis(20);
        let traffic = async {
            tokio::join!(
                signed_arrivals(start, SECONDS, 4, |n| decode_fixture_query(
                    &reader,
                    "hot",
                    BASE + ROWS * (n * 37 % BATCHES) + n % ROWS
                )),
                signed_arrivals(start, SECONDS, 2, |n| decode_fixture_query(
                    &reader,
                    "quiet",
                    n % BASE
                ))
            )
        };
        tokio::pin!(traffic);
        let budget = hot.reader.decoded_wal_batch_budget();
        let mut peak = budget.reserved_bytes();
        let mut sample = tokio::time::interval(Duration::from_millis(20));
        sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let ((hot_rows, hot_lag), (quiet_rows, quiet_lag)) = loop {
            tokio::select! {
                result = &mut traffic => break result,
                _ = sample.tick() => peak = peak.max(budget.reserved_bytes()),
            }
        };
        let after = hot.store.stats();
        #[cfg(target_os = "linux")]
        let cpu_ms =
            Some((linux_clock::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID) - cpu_start) / 1_000_000);
        #[cfg(not(target_os = "linux"))]
        let cpu_ms = None::<u64>;
        assert_eq!(
            serde_json::to_value(hot.metadata.snapshot(&hot.id).await.unwrap()).unwrap(),
            cut
        );
        let (entries, charged, reserved) = hot.reader.verified_wal_decode_directory_usage();
        assert!(charged <= reserved && reserved <= waits.reader_cache_bytes / 8);
        if protected {
            assert_eq!(
                budget.reserved_bytes(),
                0,
                "fully drained readers retained WAL plaintext"
            );
            assert_eq!(reserved, if reuse { 128 * 1024 } else { 0 });
        }
        let (participants, live_results, peak_key_bytes, key_limit) =
            hot.reader.protected_same_cut_replay_usage();
        assert_eq!(
            (participants, live_results),
            (0, 0),
            "fully drained readers retained a shared replay"
        );
        assert_eq!(key_limit, if same_cut { 128 << 10 } else { 0 });
        assert!(peak_key_bytes <= key_limit && (!same_cut || peak_key_bytes != 0));
        eprintln!(
            "fixed_decode_summary {}",
            json!({"arm":arm,"reuse":reuse,"coalesced":coalesced,"same_cut_replay":same_cut,
            "seconds":SECONDS,"protected":protected,"materialized_cpu_wait_ms":protected_wait.unwrap_or(waits.cpu).as_millis(),
            "reader_cache_bytes":if protected {0} else {waits.reader_cache_bytes},
            "configured_checkpoint_cache_bytes":if protected {PACKAGED_CHECKPOINT_CACHE_BYTES} else {waits.reader_cache_bytes},
            "wal_fetch_width":if protected {1} else {2},"centroid_probes":if protected {13} else {8},"cursor":cursor,
            "watermark":BASE,"tail_batches":BATCHES,"vectors_per_batch":ROWS,"dimension":128,
            "cpu_permits":cpu.available_permits(),"immutable_io_capacity":io.capacity(),
            "hot_wal_reservation_limit":budget.capacity_bytes(),"hot_wal_reserved_peak_sample":peak,
            "hot_wal_reserved_after":budget.reserved_bytes(),
            "replay_directory":{"participants_after":participants,"live_results_after":live_results,
                "peak_key_bytes":peak_key_bytes,"key_limit":key_limit},
            "decode_directory":{"entries":entries,"charged_bytes":charged,"reserved_bytes":reserved},
            "cold_hot_ms":cold_hot_ms,"hot":summary(&hot_rows),"quiet":summary(&quiet_rows),
            "arrival_lateness":{"hot":hot_lag,"quiet":quiet_lag},"process_cpu_ms":cpu_ms,
            "hot_store_gets":after.get_calls-before.get_calls,
            "hot_store_get_bytes":after.get_response_bytes-before.get_response_bytes,
            "hot_store_wal_gets":after.slot_get_calls-before.slot_get_calls})
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "fixed-tail admission with signed readers and peer publication/checkpoint"]
async fn signed_fixed_tail_wal_admission() {
    fixed_tail_arms(
        &[
            (64usize, None, 4),
            (64, Some(4), 4),
            (69, Some(4), 4),
            (69, None, 4),
            (64, None, 20),
            (64, Some(4), 20),
            (69, Some(4), 20),
            (69, None, 20),
        ],
        false,
        false,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched fixed-tail newest-first key reads"]
async fn signed_fixed_tail_newest_first() {
    fixed_tail_arms(&[(64, None, 20), (69, None, 20)], false, false).await;
    fixed_tail_arms(&[(69, None, 20), (64, None, 20)], true, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "mixed key ages on matched sparse and deep snapshots"]
async fn signed_fixed_tail_mixed_keys() {
    fixed_tail_arms(&[(4, None, 20), (69, None, 20)], false, true).await;
    fixed_tail_arms(&[(69, None, 20), (4, None, 20)], true, true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched retained cache and mixed key ages on sparse and deep WAL tails"]
async fn signed_fixed_tail_key_summaries() {
    for (enabled, tails) in [(false, [4, 69]), (true, [69, 4])] {
        fixed_tail_cache_arms(
            &tails.map(|tail| (tail, None, 20)),
            true,
            true,
            2 << 20,
            enabled,
        )
        .await;
    }
}

async fn fixed_tail_arms(
    arms: &[(usize, Option<usize>, usize)],
    newest_first_keys: bool,
    mixed: bool,
) {
    fixed_tail_cache_arms(arms, newest_first_keys, mixed, 0, false).await;
}

async fn fixed_tail_cache_arms(
    arms: &[(usize, Option<usize>, usize)],
    newest_first_keys: bool,
    mixed: bool,
    reader_cache_bytes: usize,
    wal_key_summaries: bool,
) {
    for &(tail, slots, point_hz) in arms {
        let io = ImmutableIoBudget::default();
        let cpu = Arc::new(Semaphore::new(4));
        let waits = ReadWaits {
            share_wal: true,
            newest_first_keys,
            reader_cache_bytes,
            wal_key_summaries,
            wal_fetch_slots: slots.and_then(std::num::NonZeroUsize::new),
            create_first: true,
            precheck_reader_reap: true,
            verified_retry_slot: true,
            planned_request_version: true,
            committing_request_version: true,
            reuse_publication_base: true,
            reuse_writer_schema: true,
            cpu: Duration::from_millis(5),
            scoring_cpu: Duration::from_millis(5),
            snapshot: Duration::from_millis(20),
            ..Default::default()
        };
        let tenant =
            |name| Tenant::with_admission(name, 1, &io, &cpu, waits, Duration::from_millis(5), 4);
        let hot = tenant("hot").await;
        let quiet = tenant("quiet").await;
        let peer = tenant("peer").await;
        let reader = router(&[&hot, &quiet, &peer], ServingRole::Reader);
        let writer = router(&[&peer], ServingRole::Backlog);
        for n in 0..tail {
            let first = BASE + 16 * n;
            let receipt = hot
                .writer
                .apply(
                    &hot.principal,
                    &hot.id,
                    &hot.token,
                    &format!("seed-{n}"),
                    (first..first + 16)
                        .map(|i| {
                            if mixed && n + 1 == tail && i - first < 4 {
                                Mutation::Delete {
                                    key: doc(i - first).key,
                                }
                            } else {
                                Mutation::Upsert { document: doc(i) }
                            }
                        })
                        .collect(),
                )
                .await
                .unwrap();
            assert_eq!(
                (receipt.first_sequence, receipt.last_sequence),
                ((first + 1) as u64, (first + 16) as u64)
            );
        }
        let cursor = BASE + 16 * tail;
        *hot.acknowledged.lock().unwrap() = (cursor - 1, cursor as u64);
        let cut = hot.metadata.snapshot(&hot.id).await.unwrap();
        assert_eq!(cut.cursor, cursor as u64);
        assert_eq!(cut.manifest.as_ref().unwrap().indexed_through, BASE as u64);
        assert_eq!(
            cut.wal
                .iter()
                .filter(|r| r.token.last_sequence > BASE as u64)
                .count(),
            tail
        );
        peer.writer
            .apply(
                &peer.principal,
                &peer.id,
                &peer.token,
                "before-visit",
                batch(BASE, 4),
            )
            .await
            .unwrap();
        let before = peer
            .metadata
            .snapshot(&peer.id)
            .await
            .unwrap()
            .manifest
            .unwrap();
        let hot_store = hot.store.stats();
        let start = Instant::now() + Duration::from_millis(20);
        let maintenance = async {
            sleep_until(start + Duration::from_millis(400)).await;
            peer.writer
                .checkpoint(&peer.principal, &peer.id, &peer.token, before.generation)
                .await
        };
        let fresh = async {
            sleep_until(start + Duration::from_millis(350)).await;
            let first = BASE + 4;
            let vectors: Vec<_> = (first..first + 4)
                .map(|i| json!({"key":doc(i).key,"data":{"float32":doc(i).vector}}))
                .collect();
            let (id, status, body) = call(
                &writer,
                "TESTPEER",
                "/PutVectors",
                json!({"vectors":vectors}),
            )
            .await;
            let point = if status == 200 {
                Some(
                    fixed_tail_points(&reader, "TESTPEER", first)
                        .await
                        .err()
                        .map(|e| e.to_string()),
                )
            } else {
                None
            };
            (id, status, body, point)
        };
        let seconds = if mixed { 6 } else { 3 };
        let (hot_rows, quiet_rows, points, visit, (id, status, body, point)) = tokio::join!(
            arrivals(start, seconds, 4, |_| query(&reader, &hot, "TESTHOT")),
            arrivals(start, seconds, 2, |_| query(&reader, &quiet, "TESTQUIET")),
            arrivals(start, seconds, point_hz, |i| fixed_tail_request(
                &reader, cursor, i, mixed
            )),
            maintenance,
            fresh
        );
        let by_class: std::collections::BTreeMap<_, _> = POINT_CLASSES
            .iter()
            .enumerate()
            .filter(|_| mixed)
            .map(|(offset, class)| {
                let samples = points
                    .iter()
                    .skip(offset)
                    .step_by(POINT_CLASSES.len())
                    .cloned()
                    .collect::<Vec<_>>();
                (*class, summary(&samples))
            })
            .collect();
        let hot_store_end = hot.store.stats();
        let after = hot.metadata.snapshot(&hot.id).await.unwrap();
        assert_eq!(
            serde_json::to_value(&cut).unwrap(),
            serde_json::to_value(&after).unwrap()
        );
        let peer_cut = peer.metadata.snapshot(&peer.id).await.unwrap();
        let (_, _, digest) =
            s3v_ingest::prepare_batch(&peer.id, &peer_cut.schema, &id, batch(BASE + 4, 4))
                .unwrap()
                .into_parts();
        let receipt = peer
            .metadata
            .lookup_request(&peer.id, &id, &digest)
            .await
            .unwrap();
        if status == 200 {
            assert!(receipt.is_some());
        }
        if let Some(token) = &receipt {
            assert_eq!(
                (token.first_sequence, token.last_sequence),
                ((BASE + 5) as u64, (BASE + 8) as u64)
            );
            peer.points(BASE + 4, token).await.unwrap();
        } else {
            let peer_state = peer.reader.read(&peer.principal, &peer.id).await.unwrap();
            assert_eq!(peer_state.cursor, (BASE + 4) as u64);
            for i in BASE + 4..BASE + 8 {
                assert!(!peer_state.records.contains_key(&doc(i).key));
            }
        }
        println!(
            "fixed_tail_admission {}",
            json!({"wal_key_summaries":wal_key_summaries,"summary_budget_bytes":if wal_key_summaries {reader_cache_bytes / 32} else {0},"reader_cache_bytes":reader_cache_bytes,"summary_entries_and_bytes":hot.reader.wal_key_summary_usage(),"point_classes":by_class,"newest_first_keys":newest_first_keys,"tail":tail,"point_hz":point_hz,"hot_gets":hot_store_end.get_calls-hot_store.get_calls,"hot_get_bytes":hot_store_end.get_response_bytes-hot_store.get_response_bytes,"hot_slot_gets":hot_store_end.slot_get_calls-hot_store.slot_get_calls,"cursor":cursor,"wal_slots":slots,"hot":summary(&hot_rows),"quiet":summary(&quiet_rows),"point":summary(&points),"checkpoint":visit.map(|m|m.indexed_through).map_err(|e|e.to_string()),"peer_put":status,"peer_put_error":body.get("message"),"peer_receipt":receipt,"peer_immediate_error":point.flatten()})
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched changing-cut signed point reads"]
async fn signed_changing_cut_newest_first() {
    for newest_first_keys in [false, true] {
        publication_comparison(
            ReadWaits {
                newest_first_keys,
                create_first: true,
                precheck_reader_reap: true,
                verified_retry_slot: true,
                planned_request_version: true,
                committing_request_version: true,
                ..Default::default()
            },
            Duration::from_secs(2),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched writer discovery with concurrent immutable reads"]
async fn signed_overlapping_writer_reads() {
    for overlap_writer_reads in [false, true] {
        projection_comparison(ReadWaits {
            overlap_writer_reads,
            ..Default::default()
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched fresh projection encryption and verified readback"]
async fn signed_fresh_projections() {
    for fresh in [false, true] {
        projection_comparison(ReadWaits {
            overlap_writer_reads: true,
            fresh_projections: fresh,
            ..Default::default()
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched writer discovery with concurrent metadata reads"]
async fn signed_overlapping_control_reads() {
    for overlap in [false, true] {
        projection_comparison(ReadWaits {
            overlap_writer_reads: true,
            fresh_projections: true,
            overlap_control_reads: overlap,
            ..Default::default()
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched control revalidation under the append guard"]
async fn signed_overlapping_append_reads() {
    for overlap_append_reads in [false, true] {
        projection_comparison(ReadWaits {
            overlap_writer_reads: true,
            fresh_projections: true,
            overlap_control_reads: true,
            overlap_append_reads,
            ..Default::default()
        })
        .await;
    }
}

async fn projection_comparison(waits: ReadWaits) {
    publication_comparison(
        ReadWaits {
            newest_first_keys: true,
            create_first: true,
            precheck_reader_reap: true,
            verified_retry_slot: true,
            planned_request_version: true,
            committing_request_version: true,
            ..waits
        },
        Duration::from_secs(2),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bracket and confirm a combined signed operating rate"]
async fn signed_combined_rate_sweep() {
    combined_rate_sweep(combined_candidate_settings(), &[2, 8, 16, 24, 28, 32]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "refine the zero-error operating rate below 32 vectors/s"]
async fn signed_combined_rate_refinement() {
    combined_rate_sweep(combined_candidate_settings(), &[3, 4, 5, 6, 7]).await;
}

pub(super) fn cleanup_progress(
    samples: &[(u128, Option<u64>)],
    window: std::ops::Range<u128>,
) -> Value {
    let mut first = None;
    let mut last = None;
    let mut errors = 0;
    for &(_, floor) in samples.iter().filter(|(when, _)| window.contains(when)) {
        if let Some(floor) = floor {
            assert!(
                last.is_none_or(|prior| floor >= prior),
                "cleanup floor regressed"
            );
            first.get_or_insert(floor);
            last = Some(floor);
        } else {
            errors += 1;
        }
    }
    json!({"first":first,"last":last,"errors":errors,"passed":errors==0 && last>first})
}

#[test]
fn rate_gate_requires_observed_cleanup_during_arrivals() {
    let samples = [
        (0, Some(0)),
        (10, Some(8)),
        (20, Some(8)),
        (30, None),
        (40, Some(16)),
    ];
    assert_eq!(cleanup_progress(&samples, 0..20)["passed"], true);
    for window in [1..10, 9..11, 10..30, 10..41] {
        assert_eq!(cleanup_progress(&samples, window)["passed"], false);
    }
}

fn passes_signed_rate(p: &Value) -> bool {
    p["cleanup_progress"]["passed"] == true
        && ["put_and_point", "point", "hot", "quiet"]
            .iter()
            .all(|lane| {
                let stats = &p[*lane];
                stats["errors"].as_object().unwrap().is_empty() && stats["ok"] == stats["attempts"]
            })
        && ["hot", "quiet"]
            .iter()
            .all(|lane| p[*lane]["p95_ms"].as_u64().unwrap() < 750)
}

async fn combined_rate_sweep(waits: ReadWaits, put_rates: &[usize]) {
    let run = |phases| {
        OBSERVE_WAL.scope(
            (),
            signed_admission_schedule(
                4,
                Duration::from_secs(2),
                ServingRole::Backlog,
                waits,
                Duration::from_millis(5),
                4,
                phases,
            ),
        )
    };
    let rates: Vec<_> = put_rates.iter().map(|&hz| (30, hz)).collect();
    let trials = run(&rates).await;
    // Receipt, sequence and immediate-value checks finish before each schedule returns.
    if let Some(qualified) = trials.iter().rev().find(|p| passes_signed_rate(p)) {
        let hz = qualified["vectors_s"].as_u64().unwrap() as usize / 4;
        let confirmation = [(120, hz)];
        let repeated = run(&confirmation).await;
        println!(
            "combined_confirmation {}",
            json!({"vectors_s":4*hz,"seconds":120,"passed":passes_signed_rate(&repeated[0])})
        );
    } else {
        println!(
            "combined_confirmation {}",
            json!({"passed":false,"reason":"no passing screening window"})
        );
    }
}

pub(super) fn combined_candidate_settings() -> ReadWaits {
    ReadWaits {
        snapshot: Duration::from_millis(20),
        cpu: Duration::from_millis(5),
        scoring_cpu: Duration::from_millis(5),
        share_wal: true,
        newest_first_keys: true,
        reader_cache_bytes: 2 << 20,
        wal_key_summaries: true,
        reuse_publication_base: true,
        reuse_writer_schema: true,
        create_first: true,
        precheck_reader_reap: true,
        verified_retry_slot: true,
        planned_request_version: true,
        committing_request_version: true,
        overlap_control_reads: true,
        overlap_writer_reads: true,
        overlap_append_reads: true,
        fresh_projections: true,
        ..Default::default()
    }
}

async fn compaction_schedule(
    optimistic_compaction_attempts: usize,
    compaction_receipt_reads: Option<std::num::NonZeroUsize>,
    phases: &[(usize, usize)],
) {
    let waits = ReadWaits {
        compaction_receipt_reads,
        optimistic_compaction_attempts,
        ..combined_candidate_settings()
    };
    OBSERVE_WAL
        .scope(
            (),
            signed_admission_schedule(
                4,
                Duration::from_secs(2),
                ServingRole::Backlog,
                waits,
                Duration::from_millis(5),
                4,
                phases,
            ),
        )
        .await;
}

const COMPACTION_RATE_WINDOWS: &[(usize, usize)] = &[(30, 6), (30, 7), (30, 8)];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched signed compaction preparation at the observed write cliff"]
async fn signed_compaction_lock_scope() {
    for optimistic_attempts in [0, 1, 8] {
        compaction_schedule(optimistic_attempts, None, COMPACTION_RATE_WINDOWS).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "sustained signed gate at 28 vectors/s followed by full-cut pressure"]
async fn signed_compaction_capacity_followup() {
    compaction_schedule(1, None, &[(120, 7)]).await;
    compaction_schedule(8, None, COMPACTION_RATE_WINDOWS).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched compaction verification widths at sustained write pressure"]
async fn signed_compaction_receipt_width() {
    for width in [4, 8] {
        compaction_schedule(1, std::num::NonZeroUsize::new(width), &[(120, 7)]).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "screen higher write rates after the eight-read compaction gate"]
async fn signed_compaction_receipt_rate_sweep() {
    let waits = ReadWaits {
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    combined_rate_sweep(waits, &[8, 9, 10]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "paired signed precheck at the first failed sustained rate"]
async fn signed_receipt_precheck_overlap() {
    for overlap_receipt_precheck in [false, true] {
        let waits = ReadWaits {
            overlap_receipt_precheck,
            compaction_receipt_reads: std::num::NonZeroUsize::new(8),
            optimistic_compaction_attempts: 1,
            ..combined_candidate_settings()
        };
        OBSERVE_WAL
            .scope(
                (),
                signed_admission_schedule(
                    4,
                    Duration::from_secs(2),
                    ServingRole::Backlog,
                    waits,
                    Duration::from_millis(5),
                    4,
                    &[(120, 8)],
                ),
            )
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare vectors per put at matched request and vector arrival rates"]
async fn signed_batch_size_comparison() {
    let waits = ReadWaits {
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    // Every arm gets a fresh store. Compare the first pair by offered vectors/s
    // and the first and third arms by puts/s. Confirm the larger load if it passes.
    for (count, hz, seconds) in [(4, 8, 30), (32, 1, 30), (32, 8, 30), (32, 8, 120)] {
        let phases = [(seconds, hz)];
        let reports = OBSERVE_WAL
            .scope(
                (),
                signed_write_schedule(
                    4,
                    Duration::from_secs(2),
                    ServingRole::Backlog,
                    waits,
                    Duration::from_millis(5),
                    4,
                    SignedWrites {
                        phases: &phases,
                        vectors_per_put: count,
                        audit_phase_boundaries: false,
                    },
                ),
            )
            .await;
        if count == 32 && hz == 8 && !passes_signed_rate(&reports[0]) {
            break;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare larger client batches at matched vector arrival rates"]
async fn signed_bulk_rate_comparison() {
    let mut matched_pass = true;
    for (count, hz, seconds) in [(32, 4, 120), (128, 1, 120), (128, 4, 30), (128, 4, 120)] {
        if hz * count == 512 && !matched_pass {
            break;
        }
        matched_pass &= bulk_window(count, hz, seconds, ServingRole::Backlog).await;
    }
}

async fn bulk_window(count: usize, hz: usize, seconds: usize, role: ServingRole) -> bool {
    let waits = ReadWaits {
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    bulk_window_with_settings(count, hz, seconds, role, waits).await
}

async fn bulk_window_with_settings(
    count: usize,
    hz: usize,
    seconds: usize,
    role: ServingRole,
    waits: ReadWaits,
) -> bool {
    let reports = OBSERVE_WAL
        .scope(
            (),
            signed_write_schedule(
                4,
                Duration::from_secs(2),
                role,
                waits,
                Duration::from_millis(5),
                4,
                SignedWrites {
                    phases: &[(seconds, hz)],
                    vectors_per_put: count,
                    audit_phase_boundaries: false,
                },
            ),
        )
        .await;
    passes_signed_rate(&reports[0])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "screen eight 128-vector puts per second during compaction"]
async fn signed_bulk_rate_step() {
    // Re-establish the control on the same executable before increasing load.
    for (hz, seconds) in [(4, 30), (8, 30), (8, 120)] {
        if !bulk_window(128, hz, seconds, ServingRole::Backlog).await {
            break;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare physical publication byte limits at eight bulk puts per second"]
async fn signed_bulk_group_bytes() {
    bulk_window(128, 8, 30, ServingRole::Backlog).await;
    let wider = ServingRole::BacklogWithGroupBytes(512 * 1024);
    if bulk_window(128, 8, 30, wider).await {
        bulk_window(128, 8, 120, wider).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "attribute compaction verification retries at small and bulk put limits"]
async fn signed_compaction_retry_reads() {
    bulk_window(4, 8, 120, ServingRole::Backlog).await;
    bulk_window(128, 8, 30, ServingRole::BacklogWithGroupBytes(512 * 1024)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare compaction retry membership proof reuse at both write limits"]
async fn signed_compaction_membership_reuse() {
    for (count, seconds, role) in [
        (4, 120, ServingRole::Backlog),
        (128, 30, ServingRole::BacklogWithGroupBytes(512 * 1024)),
    ] {
        for reuse_compaction_membership in [false, true] {
            let waits = ReadWaits {
                reuse_compaction_membership,
                compaction_receipt_reads: std::num::NonZeroUsize::new(8),
                optimistic_compaction_attempts: 1,
                ..combined_candidate_settings()
            };
            let passed = bulk_window_with_settings(count, 8, seconds, role, waits).await;
            if reuse_compaction_membership && count == 128 && passed {
                bulk_window_with_settings(count, 8, 120, role, waits).await;
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "isolate checkpoint build admission at the first sustained bulk stall"]
async fn signed_checkpoint_build_admission() {
    for ms in [0, 20] {
        let waits = ReadWaits {
            checkpoint_build_wait: Duration::from_millis(ms),
            reuse_compaction_membership: true,
            compaction_receipt_reads: std::num::NonZeroUsize::new(8),
            optimistic_compaction_attempts: 1,
            ..combined_candidate_settings()
        };
        let role = ServingRole::BacklogWithGroupBytes(512 * 1024);
        if bulk_window_with_settings(128, 8, 75, role, waits).await && ms > 0 {
            bulk_window_with_settings(128, 8, 120, role, waits).await;
            bulk_window_with_settings(4, 8, 120, ServingRole::Backlog, waits).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "trace compaction verification admission at the bulk cut limit"]
async fn signed_bulk_compaction_verification() {
    for width in [8, 4] {
        let waits = ReadWaits {
            reuse_compaction_membership: true,
            compaction_receipt_reads: std::num::NonZeroUsize::new(width),
            optimistic_compaction_attempts: 1,
            ..combined_candidate_settings()
        };
        let role = ServingRole::BacklogWithGroupBytes(512 * 1024);
        if bulk_window_with_settings(128, 8, 75, role, waits).await && width == 4 {
            bulk_window_with_settings(128, 8, 120, role, waits).await;
            bulk_window_with_settings(4, 8, 120, ServingRole::Backlog, waits).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare bounded historical membership GET admission during bulk writes"]
async fn signed_bulk_membership_wait() {
    for ms in [0, 20] {
        let waits = ReadWaits {
            compaction_membership_wait: Duration::from_millis(ms),
            reuse_compaction_membership: true,
            compaction_receipt_reads: std::num::NonZeroUsize::new(8),
            optimistic_compaction_attempts: 1,
            ..combined_candidate_settings()
        };
        let role = ServingRole::BacklogWithGroupBytes(512 * 1024);
        if bulk_window_with_settings(128, 8, 75, role, waits).await && ms > 0 {
            bulk_window_with_settings(128, 8, 120, role, waits).await;
            bulk_window_with_settings(4, 8, 120, ServingRole::Backlog, waits).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "exercise the selected cut decoder at the sustained and overload rates"]
async fn signed_single_pass_cut() {
    let waits = ReadWaits {
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    let role = ServingRole::BacklogWithGroupBytes(512 * 1024);
    if bulk_window_with_settings(128, 4, 120, role, waits).await {
        bulk_window_with_settings(128, 8, 75, role, waits).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "attribute compaction work at normal load and independently at overload"]
async fn signed_compaction_visit_diagnosis() {
    let waits = ReadWaits {
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    let role = ServingRole::BacklogWithGroupBytes(512 * 1024);
    bulk_window_with_settings(128, 4, 120, role, waits).await;
    bulk_window_with_settings(128, 8, 75, role, waits).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measure scoped writer and Root I/O on an advancing index"]
async fn signed_owner_accounting_probe() {
    let waits = ReadWaits {
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    bulk_window_with_settings(
        128,
        8,
        15,
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "sample permit owners when shared immutable admission refuses work"]
async fn signed_admission_holders() {
    let waits = ReadWaits {
        trace_io_owners: true,
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    bulk_window_with_settings(
        128,
        8,
        75,
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "two paired 75-second append-replay overload comparisons"]
async fn signed_append_replay() {
    for append_replay in [false, true, true, false] {
        let waits = ReadWaits {
            replay_cache: true,
            append_replay,
            reuse_compaction_membership: true,
            compaction_receipt_reads: std::num::NonZeroUsize::new(8),
            optimistic_compaction_attempts: 1,
            ..combined_candidate_settings()
        };
        bulk_window_with_settings(
            128,
            8,
            75,
            ServingRole::BacklogWithGroupBytes(512 * 1024),
            waits,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "two paired 75-second checkpoint upload comparisons"]
async fn signed_posting_upload_window() {
    posting_upload_windows(&[false, true, true, false], 75).await;
}

async fn posting_upload_windows(order: &[bool], seconds: usize) {
    let waits = ReadWaits {
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    for &shared in order {
        crate::checkpoint::SHARED_POSTING_UPLOAD_WINDOW
            .scope(
                shared,
                bulk_window_with_settings(
                    128,
                    8,
                    seconds,
                    ServingRole::BacklogWithGroupBytes(512 * 1024),
                    waits,
                ),
            )
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "force one hot manifest publication refusal and measure scheduler recovery"]
async fn signed_manifest_refusal_revisit() {
    let waits = ReadWaits {
        refuse_manifest_once: true,
        trace_io_owners: true,
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(8),
        optimistic_compaction_attempts: 1,
        ..combined_candidate_settings()
    };
    bulk_window_with_settings(
        128,
        8,
        75,
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare posting reservation timings at the same 1024-vector/s load"]
async fn signed_posting_reservation_timing() {
    posting_upload_windows(&[false, true], 30).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare directory visit timing at fixed cut capacity and admission budgets"]
async fn signed_cut_headroom() {
    cut_headroom_windows(&[(false, 1), (true, 1), (true, 1), (false, 1)]).await;
}

async fn cut_headroom_windows(order: &[(bool, usize)]) {
    for &(early, optimistic_compaction_attempts) in order {
        cut_headroom_window(early, optimistic_compaction_attempts, 8, Duration::ZERO).await;
    }
}

fn checkpoint_revisit_settings(
    optimistic_compaction_attempts: usize,
    receipt_reads: usize,
    posting_wait: Duration,
) -> ReadWaits {
    ReadWaits {
        posting_wait,
        trace_io_owners: true,
        reuse_compaction_membership: true,
        compaction_receipt_reads: std::num::NonZeroUsize::new(receipt_reads),
        optimistic_compaction_attempts,
        ..combined_candidate_settings()
    }
}

async fn cut_headroom_window(
    early: bool,
    optimistic_compaction_attempts: usize,
    receipt_reads: usize,
    posting_wait: Duration,
) {
    let waits =
        checkpoint_revisit_settings(optimistic_compaction_attempts, receipt_reads, posting_wait);
    START_BASED_DIRECTORY_INTERVAL
        .scope(
            early,
            bulk_window_with_settings(
                128,
                8,
                75,
                ServingRole::BacklogWithGroupBytes(512 * 1024),
                waits,
            ),
        )
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "attribute publication lock waits in two earlier-visit overload windows"]
async fn signed_early_visit_publication_locks() {
    cut_headroom_windows(&[(true, 1), (true, 1)]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare one and two optimistic compaction attempts during earlier visits"]
async fn signed_early_visit_compaction_retry() {
    cut_headroom_windows(&[(true, 1), (true, 2), (true, 2), (true, 1)]).await;
}

#[tokio::test]
async fn signed_conflicted_put_reports_only_durable_progress() {
    for rejections in [1, 8] {
        let hot = Tenant::with_admission(
            "hot",
            1,
            &ImmutableIoBudget::default(),
            &Arc::new(Semaphore::new(4)),
            combined_candidate_settings(),
            Duration::ZERO,
            4,
        )
        .await;
        let writer = router(&[&hot], ServingRole::BacklogWithGroupBytes(512 * 1024));
        let reader = router(&[&hot], ServingRole::Reader);
        let vector = |n| json!({"key":doc(n).key,"data":{"float32":doc(n).vector}});
        hot.store
            .reject_conditional_puts_at("/hot/requests/", rejections);
        let (id, status, body) = call(
            &writer,
            "TESTHOT",
            "/PutVectors",
            json!({"vectors":[vector(BASE)]}),
        )
        .await;
        assert_eq!(status, if rejections == 1 { 200 } else { 408 }, "{body}");
        assert!(hot.store.all_counted_rejections_consumed());
        let (_, read_status, current) = call(
            &reader,
            "TESTHOT",
            "/GetVectors",
            json!({"keys":[doc(BASE).key],"returnData":true}),
        )
        .await;
        assert_eq!(read_status, 200, "{current}");
        assert_eq!(
            current["vectors"],
            if status == 200 {
                json!([vector(BASE)])
            } else {
                json!([])
            }
        );
        let (_, next_status, body) = call(
            &writer,
            "TESTHOT",
            "/PutVectors",
            json!({"vectors":[vector(BASE+1)]}),
        )
        .await;
        assert_eq!(next_status, 200, "{body}");
        let (_, read_status, current) = call(
            &reader,
            "TESTHOT",
            "/GetVectors",
            json!({"keys":[doc(BASE).key,doc(BASE+1).key],"returnData":true}),
        )
        .await;
        assert_eq!(read_status, 200, "{current}");
        let records = current["vectors"].as_array().unwrap();
        assert_eq!(records.len(), 2);
        assert!(records.contains(&vector(BASE)) && records.contains(&vector(BASE + 1)));
        let schema = hot.metadata.schema(&hot.id).await.unwrap();
        let (_, _, digest) = s3v_ingest::prepare_batch(&hot.id, &schema, &id, batch(BASE, 1))
            .unwrap()
            .into_parts();
        let token = hot
            .metadata
            .lookup_request(&hot.id, &id, &digest)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (token.first_sequence, token.last_sequence),
            ((BASE + 1) as u64, (BASE + 1) as u64)
        );
        assert_eq!(
            hot.metadata.snapshot(&hot.id).await.unwrap().cursor,
            (BASE + 2) as u64
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "attribute receipt time under lock and test posting admission at equal total capacity"]
async fn signed_early_visit_receipt_width() {
    for width in [8, 4, 4, 8] {
        cut_headroom_window(true, 1, width, Duration::ZERO).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare foreground posting waits on the shared bounded pending budget"]
async fn signed_early_visit_posting_wait() {
    for ms in [0, 20, 20, 0] {
        cut_headroom_window(true, 1, 8, Duration::from_millis(ms)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measure one targeted revisit within the existing directory slice"]
async fn signed_targeted_checkpoint_revisit() {
    for enabled in [false, true, true, false] {
        TARGETED_REVISIT
            .scope(
                enabled,
                cut_headroom_window(false, 1, 8, Duration::from_millis(20)),
            )
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn signed_group_refresh_refusal_reconciles_each_member() {
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context,
    };
    for transient in [true, false] {
        let io = ImmutableIoBudget::default().with_admission_trace();
        let hot = Tenant::with_admission(
            "hot",
            1,
            &io,
            &Arc::new(Semaphore::new(4)),
            combined_candidate_settings(),
            Duration::ZERO,
            4,
        )
        .await;
        let writer = router(&[&hot], ServingRole::Pair);
        let reader = router(&[&hot], ServingRole::Reader);
        let row = |i| json!({"key":doc(i).key,"data":{"float32":doc(i).vector}});
        let input = |i| json!({"vectors":[row(i)]});
        let dir = request_coordination_context("timed", &hot.id, "probe")
            .unwrap()
            .object_key;
        let hold = hot
            .store
            .hold_applied_update_in(dir.rsplit_once('/').unwrap().0.into());
        let result = async {
            let writing = futures::future::join(
                call(&writer, "TESTHOT", "/PutVectors", input(BASE)),
                call(&writer, "TESTHOT", "/PutVectors", input(BASE + 1)),
            );
            // Make group formation independent of which runtime worker wakes first.
            let writing = crate::api::group_commit::ENQUEUED_PAIR
                .scope(Arc::new(tokio::sync::Barrier::new(2)), writing);
            tokio::pin!(writing);
            tokio::select! {
                _ = hold.entered.notified() => (),
                result = &mut writing => panic!("missing group Committing update: {result:?}"),
            }
            hot.metadata
                .enqueue_job(&hot.id, "refresh-pressure")
                .await
                .unwrap();
            assert_eq!(
                hot.metadata.snapshot(&hot.id).await.unwrap().cursor,
                BASE as u64
            );
            let held = io
                .pending_owner()
                .acquire_many_owned(io.capacity().1 as u32)
                .await
                .unwrap();
            let control =
                coordination_context("timed", &hot.id, CoordinationKind::SlotControl).unwrap();
            let retry = hot.store.hold_get_at(control.object_key.into(), 1);
            hold.release();
            tokio::select! {
                _ = retry.entered.notified()=>(),
                result = &mut writing => panic!("missing refresh retry: {result:?}"),
            }
            let (refused, dropped) = io.admission_refusals().unwrap();
            assert_eq!((refused.len(), dropped), (1, 0));
            let responses = if transient {
                drop(held);
                retry.release();
                writing.await
            } else {
                retry.release();
                let responses = writing.await;
                drop(held);
                responses
            };
            let status = if transient { 200 } else { 408 };
            assert_eq!(
                (responses.0.1, responses.1.1),
                (status, status),
                "{responses:?}"
            );
            let read = || {
                call(
                    &reader,
                    "TESTHOT",
                    "/GetVectors",
                    json!({"keys":[doc(BASE).key,doc(BASE+1).key],"returnData":true}),
                )
            };
            if !transient {
                let (_, status, body) = read().await;
                assert_eq!((status, &body["vectors"]), (200, &json!([])));
                let (_, status, body) =
                    call(&writer, "TESTHOT", "/PutVectors", input(BASE + 2)).await;
                assert_eq!(status, 200, "{body}");
            }
            let (_, status, body) = read().await;
            assert_eq!(status, 200, "{body}");
            let rows = body["vectors"].as_array().unwrap();
            assert_eq!(rows.len(), 2);
            let schema = hot.metadata.schema(&hot.id).await.unwrap();
            let mut ranges = Vec::new();
            for (i, id) in [(BASE, responses.0.0), (BASE + 1, responses.1.0)] {
                assert!(rows.contains(&row(i)));
                let (_, _, digest) = s3v_ingest::prepare_batch(&hot.id, &schema, &id, batch(i, 1))
                    .unwrap()
                    .into_parts();
                let receipt = hot
                    .metadata
                    .lookup_request(&hot.id, &id, &digest)
                    .await
                    .unwrap()
                    .unwrap();
                ranges.push((receipt.first_sequence, receipt.last_sequence));
            }
            ranges.sort_unstable();
            assert_eq!(
                ranges,
                [
                    (BASE as u64 + 1, BASE as u64 + 1),
                    (BASE as u64 + 2, BASE as u64 + 2)
                ]
            );
            let snapshot = hot.metadata.snapshot(&hot.id).await.unwrap();
            assert!(
                snapshot
                    .wal
                    .iter()
                    .any(|w| w.token.first_sequence == BASE as u64 + 1
                        && w.token.last_sequence == BASE as u64 + 2)
            );
        };
        tokio::time::timeout(Duration::from_secs(10), result)
            .await
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "pace outstanding checkpoint work independently of the ordinary catalog rotation"]
async fn signed_paced_checkpoint_revisit() {
    for enabled in [false, true, true, false] {
        PACED_REVISIT
            .scope(
                enabled,
                cut_headroom_window(false, 1, 8, Duration::from_millis(20)),
            )
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare signed overload and recovery with ordinary and paced checkpoint scheduling"]
async fn signed_paced_checkpoint_recovery() {
    for enabled in [true, false] {
        let serving = signed_write_schedule(
            4,
            Duration::from_secs(2),
            ServingRole::BacklogWithGroupBytes(512 * 1024),
            checkpoint_revisit_settings(1, 8, Duration::from_millis(20)),
            Duration::from_millis(5),
            4,
            SignedWrites {
                phases: &[(30, 4), (75, 8), (30, 4)],
                vectors_per_put: 128,
                audit_phase_boundaries: false,
            },
        );
        PACED_REVISIT
            .scope(enabled, OBSERVE_WAL.scope((), Box::pin(serving)))
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measure stale optimistic work under independently paced checkpoints"]
async fn signed_stale_compaction_hint() {
    for enabled in [false, true] {
        let waits = ReadWaits {
            stale_compaction_hint: enabled,
            ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
        };
        let window = bulk_window_with_settings(
            128,
            8,
            75,
            ServingRole::BacklogWithGroupBytes(512 * 1024),
            waits,
        );
        PACED_REVISIT.scope(true, Box::pin(window)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn signed_sealed_cut_refusal_recovers_the_original_bulk_put() {
    use s3v_format::layout::{CoordinationKind, coordination_context, slot_key};
    for transient in [true, false] {
        let io = ImmutableIoBudget::default().with_admission_trace();
        let hot = Tenant::with_admission(
            "hot",
            1,
            &io,
            &Arc::new(Semaphore::new(4)),
            combined_candidate_settings(),
            Duration::ZERO,
            4,
        )
        .await;
        let writer = router(&[&hot], ServingRole::BacklogWithGroupBytes(512 * 1024));
        let reader = router(&[&hot], ServingRole::Reader);
        let vectors: Vec<_> = (BASE..BASE + 128)
            .map(|i| {
                json!({"key":doc(i).key,
            "data":{"float32":doc(i).vector}})
            })
            .collect();
        let control =
            coordination_context("timed", &hot.id, CoordinationKind::SlotControl).unwrap();
        let base = hot.metadata.snapshot(&hot.id).await.unwrap();
        let next_slot = slot_key(&hot.id, base.slot_cut.unwrap().terminal_slot + 1).unwrap();
        let held_get = hot.store.hold_applied_create_response(next_slot.into());
        let race = async {
            let writing = call(
                &writer,
                "TESTHOT",
                "/PutVectors",
                json!({"vectors":vectors}),
            );
            tokio::pin!(writing);
            tokio::select! {
                _ = held_get.entered.notified() => (),
                response = &mut writing => panic!("missing following-slot discovery: {response:?}"),
            }
            let mut reserve = Box::pin(
                io.pending_owner()
                    .acquire_many_owned(io.capacity().1 as u32),
            );
            assert!(futures::poll!(&mut reserve).is_pending());
            let reload = hot.store.hold_get_at(control.object_key.into(), 0);
            held_get.release();
            tokio::select! {
                _ = reload.entered.notified() => (),
                response = &mut writing => panic!("missing post-refusal reload: {response:?}"),
            }
            let held = reserve.await.unwrap();
            let (samples, dropped) = io.admission_refusals().unwrap();
            assert_eq!((samples.len(), dropped), (1, 0));
            assert_eq!(samples[0].pending_used, io.capacity().1);
            let (id, status, response) = if transient {
                drop(held);
                reload.release();
                writing.await
            } else {
                reload.release();
                let response = writing.await;
                drop(held);
                response
            };
            assert_eq!(status, if transient { 200 } else { 408 }, "{response:?}");
            if !transient {
                let (_, status, body) = call(
                    &reader,
                    "TESTHOT",
                    "/GetVectors",
                    json!({"keys":[doc(BASE).key],"returnData":true}),
                )
                .await;
                assert_eq!((status, &body["vectors"]), (200, &json!([])));
                let next = doc(BASE + 128);
                let (_, status, body) = call(
                    &writer,
                    "TESTHOT",
                    "/PutVectors",
                    json!({"vectors":[{"key":next.key,"data":{"float32":next.vector}}]}),
                )
                .await;
                assert_eq!(status, 200, "{body:?}");
            }
            for chunk in vectors.chunks(100) {
                let keys: Vec<_> = chunk.iter().map(|row| &row["key"]).collect();
                let (_, status, body) = call(
                    &reader,
                    "TESTHOT",
                    "/GetVectors",
                    json!({"keys":keys,"returnData":true}),
                )
                .await;
                assert_eq!(status, 200, "{body:?}");
                let rows = body["vectors"].as_array().unwrap();
                assert_eq!(rows.len(), chunk.len());
                assert!(chunk.iter().all(|row| rows.contains(row)));
            }
            let schema = hot.metadata.schema(&hot.id).await.unwrap();
            let (_, _, digest) = s3v_ingest::prepare_batch(&hot.id, &schema, &id, batch(BASE, 128))
                .unwrap()
                .into_parts();
            let receipt = hot
                .metadata
                .lookup_request(&hot.id, &id, &digest)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                (receipt.first_sequence, receipt.last_sequence),
                (BASE as u64 + 1, BASE as u64 + 128)
            );
            assert_eq!(
                hot.metadata.snapshot(&hot.id).await.unwrap().cursor,
                receipt.last_sequence + u64::from(!transient)
            );
        };
        tokio::time::timeout(Duration::from_secs(10), race)
            .await
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare ordinary catalog deadlines while one hot checkpoint lane shares the workers"]
async fn signed_paced_catalog_deadline() {
    for start_based in [false, true, true, false] {
        let run = cut_headroom_window(start_based, 1, 8, Duration::from_millis(20));
        PACED_REVISIT.scope(true, Box::pin(run)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measure authenticated load inside compaction fallback under signed overload"]
async fn signed_compaction_load_timing() {
    let run = cut_headroom_window(false, 1, 8, Duration::from_millis(20));
    PACED_REVISIT.scope(true, Box::pin(run)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare preloading the fallback compaction base on the same paced schedule"]
async fn signed_compaction_preload() {
    for enabled in [false, true, true, false] {
        let waits = ReadWaits {
            preload_compaction: enabled,
            ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
        };
        let run = bulk_window_with_settings(
            128,
            8,
            75,
            ServingRole::BacklogWithGroupBytes(512 * 1024),
            waits,
        );
        PACED_REVISIT.scope(true, Box::pin(run)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare colocated and independent claimed maintenance on shared budgets"]
async fn signed_claimed_maintenance_placement() {
    for independent in [false, true, true, false] {
        let waits = ReadWaits {
            independent_claimed_maintenance: Some(independent),
            ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
        };
        let run = bulk_window_with_settings(
            128,
            8,
            75,
            ServingRole::BacklogWithGroupBytes(512 * 1024),
            waits,
        );
        PACED_REVISIT.scope(true, Box::pin(run)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "one paced hot-index retry under independent claimed maintenance"]
async fn signed_failed_revisit_retry() {
    for retain in [false, true, true, false] {
        independent_revisit_window(retain, Duration::ZERO, false).await;
    }
}

async fn independent_revisit_window(
    retain: bool,
    compaction_writer_turn: Duration,
    owner_compaction: bool,
) {
    independent_verification_window(
        retain,
        compaction_writer_turn,
        owner_compaction,
        false,
        1,
        false,
    )
    .await;
}

async fn independent_verification_window(
    retain: bool,
    compaction_writer_turn: Duration,
    owner_compaction: bool,
    preverify_owner_receipts: bool,
    append_links: u8,
    compaction_retry_turn: bool,
) {
    let waits = ReadWaits {
        compaction_writer_turn,
        owner_compaction,
        preverify_owner_receipts,
        compaction_append_links: Some(append_links),
        compaction_retry_turn,
        independent_claimed_maintenance: Some(true),
        ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
    };
    let run = bulk_window_with_settings(
        128,
        8,
        75,
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
    );
    RETAIN_FAILED_REVISIT
        .scope(retain, PACED_REVISIT.scope(true, Box::pin(run)))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "one independent signed window to identify rejected compaction predecessors"]
async fn signed_compaction_predecessor_owners() {
    independent_revisit_window(true, Duration::ZERO, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "yield once to a waiting append during colocated compaction"]
async fn signed_compaction_append_yield() {
    for enabled in [false, true, true, false] {
        colocated_append_turn_window(enabled, false).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bounded writer turn under independent claimed compaction"]
async fn signed_compaction_writer_turn() {
    for millis in [0, 200, 200, 0] {
        independent_revisit_window(true, Duration::from_millis(millis), false).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare final compaction selection on an independent worker or the fenced writer"]
async fn signed_prepared_owner_compaction() {
    for owner in [false, true, true, false] {
        independent_revisit_window(true, Duration::ZERO, owner).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare independent selection with worker-verified prefixes and a fenced final turn"]
async fn signed_worker_verified_compaction() {
    for candidate in [false, true, true, false] {
        independent_verification_window(true, Duration::ZERO, candidate, candidate, 1, false).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "compare one and five authenticated append links at matched signed load"]
async fn signed_compaction_append_chain() {
    for links in [1, 5, 5, 1] {
        independent_verification_window(true, Duration::ZERO, true, true, links, false).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "protect only the five-link compaction retry with a bounded writer turn"]
async fn signed_compaction_retry_turn() {
    for protected in [false, true, true, false] {
        independent_verification_window(true, Duration::ZERO, true, true, 5, protected).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "sustained signed operating, overload and recovery phases on the same protected index"]
async fn signed_sustained_protected_retry() {
    for optimized in [false, true] {
        sustained_protected_window(&[(120, 4), (180, 8), (60, 4)], optimized, None).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "sample oversized lifecycle Root fields in the growing control fixture"]
async fn signed_sustained_root_size_diagnostic() {
    sustained_protected_window(&[(120, 4), (60, 8)], false, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched signed full-cut recovery spanning retirement grace"]
async fn signed_sustained_retirement_recovery() {
    for bounded_maintenance in [true, false] {
        sustained_protected_window(
            &[(120, 4), (180, 8), (120, 4)],
            true,
            Some(bounded_maintenance),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "trace which selected retirement tickets use the slots freed after grace"]
async fn signed_retirement_ticket_turnover_trace() {
    sustained_protected_window(&[(120, 4), (180, 8), (120, 4)], true, Some(true)).await;
}

async fn sustained_protected_window(
    phases: &[(usize, usize)],
    optimized: bool,
    bounded_maintenance: Option<bool>,
) {
    sustained_ticket_window(
        phases,
        optimized,
        bounded_maintenance,
        false,
        false,
        None,
        RecoveryReader::Cached,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed WAL ticket priority and batched checkpoint retirement through deletion grace"]
async fn signed_wal_ticket_priority_recovery() {
    for priority in [false, true] {
        sustained_ticket_window(
            &[(120, 4), (180, 8), (120, 4)],
            true,
            Some(true),
            priority,
            false,
            None,
            RecoveryReader::Cached,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed deferred checkpoint-failure recovery under mixed sustained load"]
async fn signed_deferred_checkpoint_recovery() {
    for repair in [false, true] {
        sustained_ticket_window(
            &[(120, 4), (180, 8), (120, 4)],
            true,
            Some(true),
            true,
            repair,
            None,
            RecoveryReader::Cached,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed bounded checkpoint I/O admission with traced slot holders"]
async fn signed_checkpoint_io_admission_recovery() {
    for enabled in [false, true] {
        sustained_ticket_window(
            &[(120, 4), (180, 8), (120, 4)],
            true,
            Some(true),
            true,
            true,
            Some(enabled),
            RecoveryReader::Cached,
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "combined bounded checkpoint admission and protected same-cut replay through recovery"]
async fn signed_checkpoint_and_same_cut_recovery() {
    sustained_ticket_window(
        &[(120, 4), (180, 8), (120, 4)],
        true,
        Some(true),
        true,
        true,
        Some(true),
        RecoveryReader::Protected,
    )
    .await;
}

enum RecoveryReader {
    Cached,
    RamCached,
    Protected,
    RetirementAnn(bool),
    CheckpointRepair {
        repair: bool,
        group_slots: u64,
        loader_width: Option<usize>,
    },
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched protected recovery with retirement and ANN diagnostics"]
async fn signed_retirement_ann_control() {
    retirement_ann_window(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched recovery with retirement and ANN fixes"]
async fn signed_retirement_ann_candidate() {
    retirement_ann_window(true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched recovery with retirement and ANN fixes plus serial posting uploads"]
async fn signed_retirement_ann_candidate_serial() {
    crate::checkpoint::SERIAL_POSTING_UPLOADS
        .scope(true, Box::pin(retirement_ann_window(true)))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "matched recovery with fenced failed retirement claim release"]
async fn signed_retirement_ann_candidate_claim_release() {
    s3v_objstore::with_fenced_retirement_release(Box::pin(retirement_ann_window(true))).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with fenced retirement release and 16-slot ANN groups"]
async fn signed_checkpoint_repair_control() {
    checkpoint_repair_window(false, 16).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with fenced retirement and unconfirmed checkpoint repair"]
async fn signed_checkpoint_repair() {
    checkpoint_repair_window(true, 16).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed checkpoint repair with four-slot ANN groups"]
async fn signed_checkpoint_repair_ann4() {
    checkpoint_repair_window(true, 4).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed checkpoint repair with serial posting page uploads"]
async fn signed_checkpoint_repair_serial() {
    crate::checkpoint::SERIAL_POSTING_UPLOADS
        .scope(true, Box::pin(checkpoint_repair_window(true, 16)))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed regular-width checkpoint encryption CPU diagnostics"]
async fn signed_checkpoint_encrypt_control() {
    checkpoint_encrypt_window(5, 1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed bounded checkpoint-only encryption CPU admission"]
async fn signed_checkpoint_encrypt_wait() {
    checkpoint_encrypt_window(20, 1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with two active ANN WAL group loaders"]
async fn signed_checkpoint_encrypt_loader2() {
    checkpoint_encrypt_window(5, 2).await;
}

tokio::task_local! { static PROTECTED_NEWEST_FIRST: (); }
tokio::task_local! { static CROSS_VISIT_COMPACTION_PROOFS: bool; }
tokio::task_local! { pub(super) static RAM_CACHED_READER: (); }

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with newest-first reads and same-visit compaction proofs"]
async fn signed_compaction_window_control() {
    compaction_window(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with bounded protected RAM cache"]
async fn signed_ram_cached_recovery() {
    assert_eq!(
        std::env::var("S3SEARCH_CHECKPOINT_CPU_OWNER_TRACE").as_deref(),
        Ok("1"),
        "run with the checkpoint-cpu profile"
    );
    CHECKPOINT_ENCRYPTION_WAIT
        .scope(
            Duration::from_millis(5),
            s3v_objstore::with_fenced_retirement_release(RAM_CACHED_READER.scope(
                (),
                Box::pin(sustained_ticket_window(
                    &[(120, 4), (180, 8), (120, 4)],
                    true,
                    Some(true),
                    true,
                    true,
                    Some(true),
                    RecoveryReader::RamCached,
                )),
            )),
        )
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed recovery with newest-first reads and cross-visit compaction proofs"]
async fn signed_compaction_window_candidate() {
    compaction_window(true).await;
}

tokio::task_local! { static MULTI_GRACE: (bool, u64); }

async fn multi_grace_window(prompt_grace: bool, scoring_ms: u64) {
    MULTI_GRACE
        .scope((prompt_grace, scoring_ms), compaction_window(false))
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed sustained recovery across three durable grace intervals"]
async fn signed_multi_grace_control() {
    multi_grace_window(false, 0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed sustained recovery across three durable grace intervals"]
async fn signed_multi_grace_grace() {
    multi_grace_window(true, 0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed sustained recovery across three durable grace intervals"]
async fn signed_multi_grace_scoring() {
    multi_grace_window(false, 20).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed sustained recovery across three durable grace intervals"]
async fn signed_multi_grace_combined() {
    multi_grace_window(true, 20).await;
}

async fn compaction_window(reuse: bool) {
    CROSS_VISIT_COMPACTION_PROOFS
        .scope(
            reuse,
            PROTECTED_NEWEST_FIRST.scope((), checkpoint_encrypt_window(5, 1)),
        )
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed protected newest-first point reads with regular checkpoint encryption admission"]
async fn signed_checkpoint_encrypt_newest() {
    PROTECTED_NEWEST_FIRST
        .scope((), checkpoint_encrypt_window(5, 1))
        .await;
}

async fn checkpoint_encrypt_window(wait_ms: u64, loader_width: usize) {
    assert_eq!(
        std::env::var("S3SEARCH_CHECKPOINT_CPU_OWNER_TRACE").as_deref(),
        Ok("1"),
        "run with the checkpoint-cpu profile"
    );
    CHECKPOINT_ENCRYPTION_WAIT
        .scope(
            Duration::from_millis(wait_ms),
            Box::pin(checkpoint_repair_with_loader(true, 16, Some(loader_width))),
        )
        .await;
}

async fn checkpoint_repair_window(repair: bool, group_slots: u64) {
    checkpoint_repair_with_loader(repair, group_slots, None).await;
}

async fn checkpoint_repair_with_loader(
    repair: bool,
    group_slots: u64,
    loader_width: Option<usize>,
) {
    s3v_objstore::with_fenced_retirement_release(Box::pin(protected_recovery_window(
        RecoveryReader::CheckpointRepair {
            repair,
            group_slots,
            loader_width,
        },
    )))
    .await;
}

async fn retirement_ann_window(candidate: bool) {
    protected_recovery_window(RecoveryReader::RetirementAnn(candidate)).await;
}

async fn protected_recovery_window(reader: RecoveryReader) {
    let recovery_seconds = if MULTI_GRACE.try_with(|_| ()).is_ok() {
        900
    } else {
        120
    };
    sustained_ticket_window(
        &[(120, 4), (180, 8), (recovery_seconds, 4)],
        true,
        Some(true),
        true,
        true,
        Some(true),
        reader,
    )
    .await;
}

async fn sustained_ticket_window(
    phases: &[(usize, usize)],
    optimized: bool,
    bounded_maintenance: Option<bool>,
    wal_ticket_priority: bool,
    recover_checkpoint_failure: bool,
    checkpoint_admission: Option<bool>,
    reader: RecoveryReader,
) {
    let mut waits = ReadWaits {
        protected_same_cut: !matches!(reader, RecoveryReader::Cached | RecoveryReader::RamCached),
        retirement_ann_candidate: match reader {
            RecoveryReader::RetirementAnn(candidate) => Some(candidate),
            RecoveryReader::CheckpointRepair { .. } | RecoveryReader::RamCached => Some(true),
            _ => None,
        },
        repair_unconfirmed_checkpoint: matches!(
            reader,
            RecoveryReader::CheckpointRepair { repair: true, .. } | RecoveryReader::RamCached
        ),
        ann_wal_loader_width: match reader {
            RecoveryReader::CheckpointRepair { loader_width, .. } => loader_width,
            _ => None,
        },
        ann_wal_group_slots: match reader {
            RecoveryReader::CheckpointRepair { group_slots, .. } => Some(group_slots),
            _ => None,
        },
        checkpoint_admission,
        recover_checkpoint_failure,
        wal_ticket_priority,
        owner_compaction: true,
        preverify_owner_receipts: true,
        compaction_append_links: Some(5),
        compaction_retry_turn: true,
        cross_visit_compaction_proofs: if matches!(reader, RecoveryReader::RamCached) {
            Some(true)
        } else {
            CROSS_VISIT_COMPACTION_PROOFS.try_with(|v| *v).ok()
        },
        prompt_retirement_grace: if matches!(reader, RecoveryReader::RamCached) {
            Some(true)
        } else {
            MULTI_GRACE.try_with(|v| v.0).ok()
        },
        protected_posting_cpu_wait: MULTI_GRACE.try_with(|v| Duration::from_millis(v.1)).ok(),
        retirement_pages: bounded_maintenance.unwrap_or(false),
        sample_retirement_turnover: bounded_maintenance.is_some(),
        historical_membership_reads: bounded_maintenance
            .unwrap_or(false)
            .then(|| std::num::NonZeroUsize::new(2).unwrap()),
        retry_predecessor_cas: optimized,
        append_refresh_identity_precheck: optimized,
        independent_claimed_maintenance: Some(true),
        ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
    };
    if matches!(reader, RecoveryReader::RamCached) {
        waits.snapshot = Duration::from_millis(25);
        waits.reader_cache_bytes = 128 * 1024 * 1024;
        waits.replay_cache = true;
        waits.append_replay = true;
        waits.scoring_cpu = Duration::from_millis(20);
        waits.share_wal = true;
        waits.newest_first_keys = true;
    }
    if waits.protected_same_cut {
        waits.reader_cache_bytes = 0;
        waits.share_wal = false;
        waits.newest_first_keys = PROTECTED_NEWEST_FIRST.try_with(|_| ()).is_ok();
        waits.wal_key_summaries = false;
        waits.cpu = Duration::from_millis(50);
        waits.snapshot = Duration::ZERO;
        waits.scoring_cpu = Duration::ZERO;
        waits.posting_wait = Duration::ZERO;
    }
    let run = signed_write_schedule(
        4,
        Duration::from_secs(2),
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
        Duration::from_millis(5),
        4,
        SignedWrites {
            phases,
            vectors_per_put: 128,
            audit_phase_boundaries: true,
        },
    );
    RETAIN_FAILED_REVISIT
        .scope(
            true,
            PACED_REVISIT.scope(true, OBSERVE_WAL.scope((), Box::pin(run))),
        )
        .await;
}

async fn colocated_append_turn_window(enabled: bool, overlap_compaction_resume_reads: bool) {
    let waits = ReadWaits {
        compaction_append_yield: enabled,
        overlap_compaction_resume_reads,
        independent_claimed_maintenance: Some(false),
        ..checkpoint_revisit_settings(1, 8, Duration::from_millis(20))
    };
    let run = bulk_window_with_settings(
        128,
        8,
        75,
        ServingRole::BacklogWithGroupBytes(512 * 1024),
        waits,
    );
    PACED_REVISIT.scope(true, Box::pin(run)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "overlap exact-Root reload after a colocated compaction yield"]
async fn signed_compaction_resume_reads() {
    for overlap in [false, true, true, false] {
        colocated_append_turn_window(true, overlap).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn signed_put_reconciles_committing_cpu_refusal() {
    use s3v_format::layout::request_coordination_context;
    for (retry, refusals, expected_status) in [(false, 1, 408), (true, 1, 200), (true, 2, 408)] {
        let cpu = Arc::new(Semaphore::new(4));
        let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let keys = Arc::new(Mutex::new(Vec::new()));
        let observer: crate::crypto::EncryptionCpuContention = {
            let armed = armed.clone();
            let cpu = cpu.clone();
            let keys = keys.clone();
            Arc::new(move |ctx| {
                let mut keys = keys.lock().unwrap();
                if armed.load(std::sync::atomic::Ordering::SeqCst)
                    && ctx.object_key.contains("/requests/")
                    && keys.len() < refusals
                {
                    keys.push(ctx.object_key.clone());
                    Some(cpu.clone().try_acquire_many_owned(4).unwrap())
                } else {
                    None
                }
            })
        };
        let hot = ENCRYPTION_REFUSAL
            .scope(
                observer,
                Tenant::with_admission(
                    "hot",
                    1,
                    &ImmutableIoBudget::default(),
                    &cpu,
                    ReadWaits {
                        retry_committing_cpu: retry,
                        ..combined_candidate_settings()
                    },
                    Duration::from_millis(5),
                    4,
                ),
            )
            .await;
        let writer = router(&[&hot], ServingRole::BacklogWithGroupBytes(512 * 1024));
        let reader = router(&[&hot], ServingRole::Reader);
        let cut = hot
            .metadata
            .snapshot(&hot.id)
            .await
            .unwrap()
            .slot_cut
            .unwrap();
        let barrier = hot.store.hold_applied_create_in(
            format!(
                "v1/tenants/{}/indexes/{}/slot-cuts/{:020}",
                hot.id.tenant,
                hot.id.index,
                cut.terminal_slot + 1
            )
            .into(),
        );
        let rows: Vec<_> = (BASE..BASE + 4)
            .map(|i| json!({"key":doc(i).key,"data":{"float32":doc(i).vector}}))
            .collect();
        let work = async {
            let writing = call(&writer, "TESTHOT", "/PutVectors", json!({"vectors":rows}));
            tokio::pin!(writing);
            tokio::select! {
                _ = barrier.entered.notified() => (),
                r = &mut writing => panic!("sealed cut barrier missed: {r:?}"),
            }
            armed.store(true, std::sync::atomic::Ordering::SeqCst);
            barrier.release();
            let (id, status, body) = writing.await;
            assert_eq!(status, expected_status, "{body:?}");
            let key = request_coordination_context("timed", &hot.id, &id)
                .unwrap()
                .object_key;
            assert_eq!(*keys.lock().unwrap(), vec![key; refusals]);
            assert_eq!(cpu.available_permits(), 4);
            let lookup = || {
                call(
                    &reader,
                    "TESTHOT",
                    "/GetVectors",
                    json!({"keys": rows.iter().map(|r| &r["key"]).collect::<Vec<_>>(),"returnData":true}),
                )
            };
            if status == 408 {
                let (_, status, body) = lookup().await;
                assert_eq!((status, &body["vectors"]), (200, &json!([])));
                let next = doc(BASE + 4);
                let (_, status, body) = call(
                    &writer,
                    "TESTHOT",
                    "/PutVectors",
                    json!({"vectors":[{"key":next.key,"data":{"float32":next.vector}}]}),
                )
                .await;
                assert_eq!(status, 200, "{body:?}");
            }
            let (_, status, body) = lookup().await;
            assert_eq!(status, 200);
            let actual = body["vectors"].as_array().unwrap();
            assert_eq!(actual.len(), rows.len());
            assert!(rows.iter().all(|r| actual.contains(r)));
            let schema = hot.metadata.schema(&hot.id).await.unwrap();
            let (_, _, digest) = s3v_ingest::prepare_batch(&hot.id, &schema, &id, batch(BASE, 4))
                .unwrap()
                .into_parts();
            let receipt = hot
                .metadata
                .lookup_request(&hot.id, &id, &digest)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                (receipt.first_sequence, receipt.last_sequence),
                (BASE as u64 + 1, BASE as u64 + 4)
            );
            assert_eq!(
                hot.metadata.snapshot(&hot.id).await.unwrap().cursor,
                receipt.last_sequence + u64::from(expected_status == 408)
            );
        };
        tokio::time::timeout(Duration::from_secs(10), work)
            .await
            .unwrap();
    }
}
