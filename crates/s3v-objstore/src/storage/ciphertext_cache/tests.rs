use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
struct Observations {
    events: Mutex<BTreeMap<(&'static str, &'static str), usize>>,
    gauges: Mutex<BTreeMap<&'static str, u64>>,
}

impl StorageObserver for Observations {
    fn observe_checkpoint_upload(&self, _bytes: u64) {}
    fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}

    fn observe_checkpoint_disk_cache(&self, operation: &'static str, outcome: &'static str) {
        *self
            .events
            .lock()
            .unwrap()
            .entry((operation, outcome))
            .or_default() += 1;
    }

    fn set_checkpoint_disk_cache_gauge(&self, kind: &'static str, value: u64) {
        self.gauges.lock().unwrap().insert(kind, value);
    }
}

fn fixture(bytes: &'static [u8]) -> (ObjectRef, Bytes) {
    let bytes = Bytes::from_static(bytes);
    let reference = ObjectRef {
        key: String::new(),
        bytes: bytes.len() as u64,
        sha256: checksum(&bytes),
    };
    (reference, bytes)
}

fn cache(
    root: &Path,
    capacity_entries: u64,
    reserve: u64,
) -> (Arc<CiphertextCache>, Arc<Observations>) {
    let observations = Arc::new(Observations::default());
    let cache = CiphertextCache::new(
        root,
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * capacity_entries,
            minimum_available_bytes: reserve,
        },
        Some(observations.clone()),
    )
    .unwrap();
    (cache, observations)
}

#[tokio::test]
async fn disk_budget_evicts_oldest_and_excludes_plaintext() {
    let root = tempfile::tempdir().unwrap();
    let (cache, observations) = cache(root.path(), 2, 0);
    let (plaintext_ref, plaintext) = fixture(b"S3SW0");
    assert_eq!(
        cache.insert(&plaintext_ref, plaintext).await,
        CacheWriteOutcome::Rejected
    );
    assert_eq!(cache.get(&plaintext_ref).await, CacheReadOutcome::Miss);
    let (first, bytes) = fixture(b"S3SE1");
    assert_eq!(cache.insert(&first, bytes).await, CacheWriteOutcome::Stored);
    let (second, bytes) = fixture(b"S3SE2");
    assert_eq!(
        cache.insert(&second, bytes).await,
        CacheWriteOutcome::Stored
    );
    // Two hits promote `first` from S3-FIFO's small queue to main on eviction,
    // so `second` (0 hits) is evicted when `third` arrives.
    assert!(
        matches!(cache.get(&first).await, CacheReadOutcome::Hit(bytes) if bytes == Bytes::from_static(b"S3SE1"))
    );
    assert!(
        matches!(cache.get(&first).await, CacheReadOutcome::Hit(bytes) if bytes == Bytes::from_static(b"S3SE1"))
    );
    let (third, bytes) = fixture(b"S3SE3");
    assert_eq!(cache.insert(&third, bytes).await, CacheWriteOutcome::Stored);
    assert!(matches!(cache.get(&first).await, CacheReadOutcome::Hit(_)));
    assert_eq!(cache.get(&second).await, CacheReadOutcome::Miss);
    assert!(matches!(cache.get(&third).await, CacheReadOutcome::Hit(_)));
    assert_eq!(
        std::fs::read_dir(cache.directory.path()).unwrap().count(),
        2
    );
    let gauges = observations.gauges.lock().unwrap();
    assert_eq!(gauges["entries"], 2);
    assert_eq!(gauges["charged_bytes"], MIN_ENTRY_CHARGE * 2);
    assert_eq!(gauges["capacity_bytes"], MIN_ENTRY_CHARGE * 2);
    drop(gauges);
    let events = observations.events.lock().unwrap();
    assert_eq!(events[&("eviction", "capacity")], 1);
    assert_eq!(events[&("write", "rejected")], 1);
    drop(events);
    drop(cache);
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[tokio::test]
async fn byte_weighted_s3_fifo_matches_the_reference_replay() {
    let root = tempfile::tempdir().unwrap();
    let capacity_bytes = 40 * MIN_ENTRY_CHARGE;
    let observations = Arc::new(Observations::default());
    let cache = CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes,
            ..Default::default()
        },
        Some(observations.clone()),
    )
    .unwrap();
    let sizes = [
        80, 4096, 4097, 8193, 16000, 17300, 25001, 37100, 78901, 800, 2100, 6050, 7100, 8700,
        11200, 19400, 20600, 128921, 163901, 164000,
    ];
    let fixture: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(index, &size)| {
            let mut data = vec![index as u8; size];
            data[..4].copy_from_slice(b"S3SE");
            let reference = ObjectRef {
                key: String::new(),
                bytes: size as u64,
                sha256: checksum(&data),
            };
            (reference, Bytes::from(data))
        })
        .collect();
    let mut sequence = 17_u32;
    let mut missed_bytes = 0;
    for _ in 0..320 {
        sequence = sequence.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let (reference, encoded) = &fixture[(sequence >> 16) as usize % sizes.len()];
        // Checking the planner's hint must not mutate the replacement policy.
        let present = cache.contains(reference);
        match cache.get(reference).await {
            CacheReadOutcome::Hit(bytes) => {
                assert!(present);
                assert_eq!(bytes, *encoded);
            }
            CacheReadOutcome::Miss => {
                assert!(!present);
                missed_bytes += reference.bytes;
                let expected = if reference.bytes > capacity_bytes {
                    CacheWriteOutcome::OverCapacity
                } else {
                    CacheWriteOutcome::Stored
                };
                assert_eq!(cache.insert(reference, encoded.clone()).await, expected);
            }
            other => panic!("unexpected cache read outcome: {other:?}"),
        }
        assert!(observations.gauges.lock().unwrap()["charged_bytes"] <= capacity_bytes);
    }
    // Independently generated by scripts/replay_ciphertext_cache.py S3FIFO.access.
    let events = observations.events.lock().unwrap();
    assert_eq!(events[&("read", "miss")], 207);
    assert_eq!(missed_bytes, 10_916_692);
    assert_eq!(events[&("eviction", "capacity")], 159);
    let gauges = observations.gauges.lock().unwrap();
    assert_eq!(gauges["charged_bytes"], 69_632);
    assert_eq!(
        std::fs::read_dir(cache.directory.path()).unwrap().count() as u64,
        gauges["entries"],
    );
}

#[tokio::test]
async fn s3_fifo_repair_keeps_resident_file_count_and_charge() {
    let root = tempfile::tempdir().unwrap();
    let observations = Arc::new(Observations::default());
    let cache = CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: 3 * MIN_ENTRY_CHARGE,
            ..Default::default()
        },
        Some(observations.clone()),
    )
    .unwrap();
    let (first, bytes) = fixture(b"S3SE1");
    assert_eq!(
        cache.insert(&first, bytes.clone()).await,
        CacheWriteOutcome::Stored
    );
    for frame in [&b"S3SE2"[..], &b"S3SE3"[..], &b"S3SE4"[..]] {
        let (reference, other) = fixture(frame);
        assert_eq!(
            cache.insert(&reference, other).await,
            CacheWriteOutcome::Stored
        );
    }
    // The first entry came back through the ghost queue and now lives in main.
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Miss);
    assert_eq!(
        cache.insert(&first, bytes.clone()).await,
        CacheWriteOutcome::Stored
    );

    let prior = cache.cached_file(&first).unwrap();
    std::fs::write(&prior, b"S3SE-corrupt").unwrap();
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Corrupt);
    assert_eq!(
        cache.insert(&first, bytes.clone()).await,
        CacheWriteOutcome::Stored
    );
    assert!(!prior.exists());
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Hit(bytes));
    assert_eq!(
        std::fs::read_dir(cache.directory.path()).unwrap().count(),
        3
    );
    assert_eq!(
        observations.gauges.lock().unwrap()["charged_bytes"],
        3 * MIN_ENTRY_CHARGE
    );
    let events = observations.events.lock().unwrap();
    assert_eq!(events[&("eviction", "replacement")], 1);
    assert_eq!(events[&("eviction", "capacity")], 2);
}

#[test]
fn filesystem_reserve_arithmetic_checks_boundaries_and_overflow() {
    let cases = [
        ("exact_required_admits", 4097, MIN_ENTRY_CHARGE, 1, true),
        (
            "one_byte_shortfall_rejects",
            4096,
            MIN_ENTRY_CHARGE,
            1,
            false,
        ),
        ("one_byte_surplus_admits", 4098, MIN_ENTRY_CHARGE, 1, true),
        ("empty_filesystem_rejects", 0, MIN_ENTRY_CHARGE, 1, false),
        ("zero_charge_retains_minimum", 0, 0, 1, false),
        (
            "minimum_overflow_rejects",
            u64::MAX,
            MIN_ENTRY_CHARGE,
            u64::MAX,
            false,
        ),
        ("charge_overflow_rejects", u64::MAX, u64::MAX, 1, false),
    ];
    for (condition, available, charge, minimum, expected) in cases {
        assert_eq!(
            available_space_admits(available, charge, minimum),
            expected,
            "{condition}"
        );
    }
}

#[tokio::test]
async fn real_filesystem_reserve_rejects_before_eviction() {
    let root = tempfile::tempdir().unwrap();
    let (mut cache, observations) = cache(root.path(), 1, 0);
    let (first, bytes) = fixture(b"S3SE-first");
    assert_eq!(cache.insert(&first, bytes).await, CacheWriteOutcome::Stored);
    // Separate filesystem observations are not atomic: unrelated activity
    // can free enough space for a limit derived from an earlier observation
    // to admit this fixture. Overflow is deterministic and still exercises
    // the real filesystem probe; the exact boundary table is above.
    Arc::get_mut(&mut cache)
        .unwrap()
        .limits
        .minimum_available_bytes = u64::MAX;
    let (second, bytes) = fixture(b"S3SE-second");
    assert_eq!(
        cache.insert(&second, bytes.clone()).await,
        CacheWriteOutcome::Reserve
    );
    assert!(matches!(cache.get(&first).await, CacheReadOutcome::Hit(_)));
    assert_eq!(cache.get(&second).await, CacheReadOutcome::Miss);
    assert!(
        !observations
            .events
            .lock()
            .unwrap()
            .contains_key(&("eviction", "capacity"))
    );

    Arc::get_mut(&mut cache)
        .unwrap()
        .limits
        .minimum_available_bytes = 0;
    assert_eq!(
        cache.insert(&second, bytes).await,
        CacheWriteOutcome::Stored
    );
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Miss);
    assert!(matches!(cache.get(&second).await, CacheReadOutcome::Hit(_)));
    assert_eq!(observations.gauges.lock().unwrap()["reserve_bytes"], 0);
}

#[tokio::test]
async fn delayed_read_falls_back_without_releasing_the_worker_permit() {
    let root = tempfile::tempdir().unwrap();
    let (mut cache, observations) = cache(root.path(), 1, 0);
    let (reference, encoded) = fixture(b"S3SE-delayed-read");
    assert_eq!(
        cache.insert(&reference, encoded).await,
        CacheWriteOutcome::Stored
    );
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
    Arc::get_mut(&mut cache)
        .unwrap()
        .gate_reads_for_test(entered_tx, release_rx);
    let outcome = tokio::time::timeout(Duration::from_secs(2), cache.get(&reference))
        .await
        .expect("optional cache lookup must time out while disk is blocked");
    assert_eq!(outcome, CacheReadOutcome::Timeout);
    entered_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("read worker must reach the controlled gate");
    assert_eq!(cache.operations.available_permits(), 7);
    assert_eq!(observations.events.lock().unwrap()[&("read", "timeout")], 1);
    drop(release_tx);
    tokio::time::timeout(Duration::from_secs(2), cache.idle())
        .await
        .unwrap();
    assert!(matches!(
        cache.get(&reference).await,
        CacheReadOutcome::Hit(bytes) if bytes == Bytes::from_static(b"S3SE-delayed-read")
    ));
    assert_eq!(cache.operations.available_permits(), 8);
}

#[tokio::test]
async fn capacity_busy_corrupt_and_missing_outcomes_are_bounded() {
    let root = tempfile::tempdir().unwrap();
    let (mut cache, _observations) = cache(root.path(), 1, 0);
    Arc::get_mut(&mut cache).unwrap().limits.capacity_bytes = MIN_ENTRY_CHARGE - 1;
    let (first, bytes) = fixture(b"S3SE-first");
    assert_eq!(
        cache.insert(&first, bytes).await,
        CacheWriteOutcome::OverCapacity
    );
    assert!(
        std::fs::read_dir(cache.directory.path())
            .unwrap()
            .next()
            .is_none()
    );
    Arc::get_mut(&mut cache).unwrap().limits.capacity_bytes = MIN_ENTRY_CHARGE;

    let occupied = cache.operations.clone().try_acquire_many_owned(8).unwrap();
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Busy);
    assert_eq!(
        cache
            .insert(&first, Bytes::from_static(b"S3SE-first"))
            .await,
        CacheWriteOutcome::Busy
    );
    drop(occupied);
    assert_eq!(
        cache
            .insert(&first, Bytes::from_static(b"S3SE-first"))
            .await,
        CacheWriteOutcome::Stored
    );
    let path = cache
        .state
        .lock()
        .unwrap()
        .entries
        .peek(&first.sha256)
        .unwrap()
        .file
        .to_path_buf();
    std::fs::write(&path, b"S3SE-tampered").unwrap();
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Corrupt);
    std::fs::remove_file(path).unwrap();
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Missing);

    Arc::get_mut(&mut cache)
        .unwrap()
        .limits
        .minimum_available_bytes = u64::MAX;
    assert_eq!(
        cache
            .insert(&first, Bytes::from_static(b"S3SE-first"))
            .await,
        CacheWriteOutcome::Reserve
    );
}

#[tokio::test]
async fn slow_insert_io_does_not_block_concurrent_cache_reads_or_parameterized_permits() {
    let root = tempfile::tempdir().unwrap();
    let observations = Arc::new(Observations::default());
    let mut cache = CiphertextCache::new_with_options(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 4,
            minimum_available_bytes: 0,
        },
        Some(observations),
        3,
        false,
    )
    .unwrap();
    assert_eq!(cache.concurrency, 3);
    assert_eq!(cache.operations.available_permits(), 3);

    let (seeded_ref, seeded_bytes) = fixture(b"S3SE-seeded-read");
    assert_eq!(
        cache.insert(&seeded_ref, seeded_bytes.clone()).await,
        CacheWriteOutcome::Stored
    );

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
    Arc::get_mut(&mut cache)
        .unwrap()
        .gate_writes_for_test(entered_tx, release_rx);

    let (slow_ref, slow_bytes) = fixture(b"S3SE-slow-writer");
    let slow_task = cache.start_insert(&slow_ref, slow_bytes.clone()).unwrap();
    entered_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("slow insert must reach post-write gate with lock released");
    assert_eq!(cache.operations.available_permits(), 2);

    // Concurrent read succeeds immediately without waiting on the blocked writer.
    let hit = tokio::time::timeout(Duration::from_secs(1), cache.get(&seeded_ref))
        .await
        .expect("concurrent get must not wait for blocked writer");
    assert_eq!(hit, CacheReadOutcome::Hit(seeded_bytes));

    drop(release_tx);
    assert_eq!(slow_task.await.unwrap(), CacheWriteOutcome::Stored);
    cache.idle().await;
    assert_eq!(cache.operations.available_permits(), 3);
    assert_eq!(
        cache.get(&slow_ref).await,
        CacheReadOutcome::Hit(slow_bytes)
    );
}

#[tokio::test]
async fn persistent_disk_cache_survives_restart_cleans_orphans_and_rejects_corrupt_manifest() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 3,
        minimum_available_bytes: 0,
    };
    let (first_ref, first_bytes) = fixture(b"S3SE-persist-one");
    let (second_ref, second_bytes) = fixture(b"S3SE-persist-two");

    {
        let observations = Arc::new(Observations::default());
        let cache =
            CiphertextCache::new_with_options(root.path(), limits, Some(observations), 4, true)
                .unwrap();
        assert_eq!(
            cache.insert(&first_ref, first_bytes.clone()).await,
            CacheWriteOutcome::Stored
        );
        assert_eq!(
            cache.insert(&second_ref, second_bytes.clone()).await,
            CacheWriteOutcome::Stored
        );
        cache.idle().await;
    }

    let cache_dir = root.path().join(PERSISTENT_SUBDIR);
    let entries_dir = cache_dir.join(ENTRIES_SUBDIR);
    let manifest_path = cache_dir.join(MANIFEST_FILE);
    assert!(manifest_path.is_file());

    // Plant orphan blobs and stale temp manifest files before restart.
    let orphan_blob = entries_dir.join("deadbeef.blob");
    let crashed_entry_tmp = entries_dir.join(".tmp-crashed-write");
    let stale_manifest_tmp = cache_dir.join("manifest.v1.tmp-stale");
    std::fs::write(&orphan_blob, b"S3SE-orphan").unwrap();
    std::fs::write(&crashed_entry_tmp, b"S3SE-partial").unwrap();
    std::fs::write(&stale_manifest_tmp, b"stale").unwrap();

    // Restart reloads both valid entries and cleans all orphans/temp files.
    let obs_after = Arc::new(Observations::default());
    {
        let restarted = CiphertextCache::new_with_options(
            root.path(),
            limits,
            Some(obs_after.clone()),
            4,
            true,
        )
        .unwrap();
        assert!(!orphan_blob.exists());
        assert!(!crashed_entry_tmp.exists());
        assert!(!stale_manifest_tmp.exists());
        assert_eq!(
            restarted.get(&first_ref).await,
            CacheReadOutcome::Hit(first_bytes.clone())
        );
        assert_eq!(
            restarted.get(&second_ref).await,
            CacheReadOutcome::Hit(second_bytes.clone())
        );
        assert_eq!(obs_after.gauges.lock().unwrap().get("entries"), Some(&2));
    }

    // Shrinking capacity across restart retains the newer entry and drops the excess file.
    {
        let shrunk = CiphertextCache::new_with_options(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: MIN_ENTRY_CHARGE,
                minimum_available_bytes: 0,
            },
            None,
            4,
            true,
        )
        .unwrap();
        assert_eq!(shrunk.get(&first_ref).await, CacheReadOutcome::Miss);
        assert_eq!(
            shrunk.get(&second_ref).await,
            CacheReadOutcome::Hit(second_bytes)
        );
        assert!(!entry_blob_path(&entries_dir, &first_ref.sha256, 1).exists());
        assert!(entry_blob_path(&entries_dir, &second_ref.sha256, 2).exists());
    }

    // Tampering with manifest.v1 invalidates the manifest cleanly and cleans old blobs.
    let mut manifest_bytes = std::fs::read(&manifest_path).unwrap();
    let last_hex = manifest_bytes.len().saturating_sub(2);
    manifest_bytes[last_hex] = if manifest_bytes[last_hex] == b'0' {
        b'1'
    } else {
        b'0'
    };
    std::fs::write(&manifest_path, manifest_bytes).unwrap();

    let corrupted_restart =
        CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
    assert_eq!(
        corrupted_restart.get(&second_ref).await,
        CacheReadOutcome::Miss
    );
    assert!(std::fs::read_dir(&entries_dir).unwrap().next().is_none());
}

#[tokio::test]
async fn persistent_wal_replays_compacts_at_threshold_and_isolates_concurrent_generations() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 512,
        minimum_available_bytes: 0,
    };
    let cache = CiphertextCache::new_with_limits_and_entries(
        root.path(),
        limits,
        None,
        4,
        true,
        MAX_PERSISTENT_ENTRIES,
    )
    .unwrap();

    // Populate 4 entries (< 256 WAL ops): writes append to manifest.wal without rewriting manifest.v1.
    let mut fixtures = Vec::new();
    for i in 0..4usize {
        let bytes = Bytes::from(format!("S3SE-wal-item-{i:04}").into_bytes());
        let reference = ObjectRef {
            key: String::new(),
            bytes: bytes.len() as u64,
            sha256: checksum(&bytes),
        };
        assert_eq!(
            cache.insert(&reference, bytes.clone()).await,
            CacheWriteOutcome::Stored
        );
        fixtures.push((reference, bytes));
    }

    // Concurrent/repeated replacement of the same digest creates monotonic generation files,
    // and unlinking gen N cannot remove gen N+1's live blob.
    let (dup_ref, dup_bytes) = fixtures[0].clone();
    let path_before = cache.cached_file(&dup_ref).unwrap();
    assert_eq!(
        cache.insert(&dup_ref, dup_bytes.clone()).await,
        CacheWriteOutcome::Stored
    );
    let path_after = cache.cached_file(&dup_ref).unwrap();
    assert_ne!(path_before, path_after);
    assert!(!path_before.exists());
    assert!(path_after.is_file());
    assert_eq!(cache.get(&dup_ref).await, CacheReadOutcome::Hit(dup_bytes));

    let cache_dir = root.path().join(PERSISTENT_SUBDIR);
    let wal_path = cache_dir.join(MANIFEST_WAL_FILE);
    assert!(wal_path.is_file());
    drop(cache);

    // Restart replays manifest.wal and preserves all entries, compacting WAL cleanly.
    let replayed = CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
    assert!(!wal_path.exists());
    for (reference, bytes) in &fixtures {
        assert_eq!(
            replayed.get(reference).await,
            CacheReadOutcome::Hit(bytes.clone())
        );
    }

    // Reaching WAL_COMPACT_OPS triggers automatic online compaction and truncates manifest.wal.
    for i in 0..WAL_COMPACT_OPS {
        let bytes = Bytes::from(format!("S3SE-wal-compact-{i:04}").into_bytes());
        let reference = ObjectRef {
            key: String::new(),
            bytes: bytes.len() as u64,
            sha256: checksum(&bytes),
        };
        assert_eq!(
            replayed.insert(&reference, bytes).await,
            CacheWriteOutcome::Stored
        );
    }
    assert!(!wal_path.exists());
    drop(replayed);

    // Enforce entry-count cap cleanly even when byte capacity has headroom.
    let cap_root = tempfile::tempdir().unwrap();
    let capped = CiphertextCache::new_with_limits_and_entries(
        cap_root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 16,
            minimum_available_bytes: 0,
        },
        None,
        2,
        true,
        2,
    )
    .unwrap();
    for (reference, bytes) in &fixtures[..3] {
        assert_eq!(
            capped.insert(reference, bytes.clone()).await,
            CacheWriteOutcome::Stored
        );
    }
    assert_eq!(capped.get(&fixtures[0].0).await, CacheReadOutcome::Miss);
    assert_eq!(
        capped.get(&fixtures[1].0).await,
        CacheReadOutcome::Hit(fixtures[1].1.clone())
    );
    assert_eq!(
        capped.get(&fixtures[2].0).await,
        CacheReadOutcome::Hit(fixtures[2].1.clone())
    );
}

#[tokio::test]
async fn persistent_torn_wal_first_line_compacts_restores_pending_on_error_and_locks_dir() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 16,
        minimum_available_bytes: 0,
    };
    let cache = CiphertextCache::new_with_options(root.path(), limits, None, 2, true).unwrap();

    // A second process/handle cannot open the same persistent directory concurrently.
    let lock_err = match CiphertextCache::new_with_options(root.path(), limits, None, 2, true) {
        Ok(_) => panic!("second open must fail while directory lock is held"),
        Err(err) => err,
    };
    assert_eq!(lock_err.kind(), std::io::ErrorKind::WouldBlock);

    let bytes = Bytes::from_static(b"S3SE-torn-wal-recover-payload");
    let reference = ObjectRef {
        key: String::new(),
        bytes: bytes.len() as u64,
        sha256: checksum(&bytes),
    };
    assert_eq!(
        cache.insert(&reference, bytes.clone()).await,
        CacheWriteOutcome::Stored
    );

    let cache_dir = root.path().join(PERSISTENT_SUBDIR);
    let wal_path = cache_dir.join(MANIFEST_WAL_FILE);

    // If WAL persistence fails (e.g. wal_path blocked), pending_wal retains the unpersisted op
    // and recovers once the path is cleared again.
    drop(cache);
    let restored = CiphertextCache::new_with_options(root.path(), limits, None, 2, true).unwrap();
    assert!(!wal_path.exists());

    std::fs::create_dir(&wal_path).unwrap();
    let blocked_bytes = Bytes::from_static(b"S3SE-pending-wal-retry-payload");
    let blocked_ref = ObjectRef {
        key: String::new(),
        bytes: blocked_bytes.len() as u64,
        sha256: checksum(&blocked_bytes),
    };
    assert_eq!(
        restored.insert(&blocked_ref, blocked_bytes.clone()).await,
        CacheWriteOutcome::Error
    );
    assert!(!restored.state.lock().unwrap().pending_wal.is_empty());
    std::fs::remove_dir(&wal_path).unwrap();
    restored.persist_manifest_or_wal().unwrap();
    assert!(restored.state.lock().unwrap().pending_wal.is_empty());
    drop(restored);

    // Corrupt/torn first line in manifest.wal triggers compaction and cleanup on startup.
    std::fs::write(&wal_path, b"+\t999\tCORRUPT_FIRST_LINE").unwrap();
    let reopened = CiphertextCache::new_with_options(root.path(), limits, None, 2, true).unwrap();
    assert!(!wal_path.exists());
    assert_eq!(reopened.get(&reference).await, CacheReadOutcome::Hit(bytes));
    assert_eq!(
        reopened.get(&blocked_ref).await,
        CacheReadOutcome::Hit(blocked_bytes)
    );
}

fn sized_ciphertext_fixture(size: usize, fill: u8) -> (ObjectRef, Bytes) {
    let mut data = vec![fill; size];
    data[..4].copy_from_slice(b"S3SE");
    for (idx, byte) in data[4..].iter_mut().enumerate() {
        *byte = fill.wrapping_add((idx % 251) as u8);
    }
    let bytes = Bytes::from(data);
    let reference = ObjectRef {
        key: String::new(),
        bytes: bytes.len() as u64,
        sha256: checksum(&bytes),
    };
    (reference, bytes)
}

#[tokio::test]
async fn pread_exact_size_hit_returns_exact_bytes() {
    let root = tempfile::tempdir().unwrap();
    let (cache, observations) = cache(root.path(), 16, 0);
    for (size, fill) in [(5, 0x11), (4096, 0x22), (16 * 1024 + 7, 0x33)] {
        let (reference, expected) = sized_ciphertext_fixture(size, fill);
        assert_eq!(
            cache.insert(&reference, expected.clone()).await,
            CacheWriteOutcome::Stored
        );
        assert_eq!(cache.get(&reference).await, CacheReadOutcome::Hit(expected));
    }
    assert_eq!(observations.events.lock().unwrap()[&("read", "hit")], 3);
}

#[tokio::test]
async fn pread_truncated_file_returns_corrupt_and_repairs_on_next_fetch() {
    let root = tempfile::tempdir().unwrap();
    let (cache, _observations) = cache(root.path(), 8, 0);
    let (reference, expected) = sized_ciphertext_fixture(8192 + 19, 0x41);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );

    let path = cache.cached_file(&reference).unwrap();
    for truncated_len in [expected.len() as u64 - 1, 0] {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(truncated_len)
            .unwrap();
        assert_eq!(cache.get(&reference).await, CacheReadOutcome::Corrupt);
    }

    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );
    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Hit(expected));
}

#[tokio::test]
async fn pread_oversized_file_returns_corrupt_before_buffer_read() {
    let root = tempfile::tempdir().unwrap();
    let (cache, _observations) = cache(root.path(), 2, 0);
    let (reference, expected) = sized_ciphertext_fixture(4096 + 13, 0x57);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );

    // Mismatched huge reference length must return Corrupt from metadata before
    // allocating the read buffer.
    let huge_ref = ObjectRef {
        key: String::new(),
        bytes: (usize::MAX / 2) as u64,
        sha256: reference.sha256.clone(),
    };
    assert_eq!(cache.get(&huge_ref).await, CacheReadOutcome::Corrupt);

    // Appending a single trailing byte while leaving the valid prefix intact must
    // still fail the pre-read file length check and return Corrupt.
    let path = cache.cached_file(&reference).unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&[0xAA])
        .unwrap();
    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Corrupt);

    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );
    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Hit(expected));
}

#[tokio::test]
async fn pread_bit_flipped_byte_returns_corrupt() {
    let root = tempfile::tempdir().unwrap();
    let (cache, _observations) = cache(root.path(), 2, 0);
    let (reference, expected) = sized_ciphertext_fixture(4096 + 5, 0x6b);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );

    let path = cache.cached_file(&reference).unwrap();
    let mut on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk.len(), expected.len());
    let mid = on_disk.len() / 2;
    on_disk[mid] ^= 0x01;
    std::fs::write(&path, &on_disk).unwrap();

    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Corrupt);
}

#[tokio::test]
async fn pread_concurrent_parallel_reads_succeed_with_identical_bytes() {
    let root = tempfile::tempdir().unwrap();
    let tasks = 16usize;
    let cache = CiphertextCache::new_with_options(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 32,
            minimum_available_bytes: 0,
        },
        None,
        tasks,
        false,
    )
    .unwrap();
    let (reference, expected) = sized_ciphertext_fixture(64 * 1024 + 13, 0x7c);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );

    let barrier = Arc::new(tokio::sync::Barrier::new(tasks));
    let mut join_set = tokio::task::JoinSet::new();
    for _ in 0..tasks {
        let cache = cache.clone();
        let reference = reference.clone();
        let barrier = barrier.clone();
        join_set.spawn(async move {
            barrier.wait().await;
            cache.get(&reference).await
        });
    }

    while let Some(result) = join_set.join_next().await {
        let outcome = result.unwrap();
        assert_eq!(outcome, CacheReadOutcome::Hit(expected.clone()));
    }
}

#[test]
fn sequential_fadvise_threshold_checks_boundaries() {
    let cases = [
        ("zero_bytes", 0, false),
        ("one_byte", 1, false),
        (
            "just_below_threshold",
            FADVISE_SEQUENTIAL_MIN_BYTES - 1,
            false,
        ),
        ("at_threshold", FADVISE_SEQUENTIAL_MIN_BYTES, true),
        (
            "just_above_threshold",
            FADVISE_SEQUENTIAL_MIN_BYTES + 1,
            true,
        ),
        ("u64_max", u64::MAX, true),
    ];
    for (case_name, len, expected) in cases {
        assert_eq!(should_advise_sequential(len), expected, "{case_name}");
    }
}

#[tokio::test]
async fn pread_large_object_above_fadvise_threshold_returns_exact_bytes() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: 1024 * 1024,
        minimum_available_bytes: 0,
    };
    let cache = CiphertextCache::new(root.path(), limits, None).unwrap();
    let (reference, expected) =
        sized_ciphertext_fixture(FADVISE_SEQUENTIAL_MIN_BYTES as usize + 17, 0x91);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );
    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Hit(expected));
}

#[test]
fn parse_manifest_zero_copy_checksum_accepts_valid_and_rejects_corrupt() {
    let entries = vec![
        ManifestEntry {
            queue: policy::ManifestQueue::S3Main,
            hits: 2,
            digest: "a".repeat(64),
            charge: MIN_ENTRY_CHARGE,
            generation: 7,
        },
        ManifestEntry {
            queue: policy::ManifestQueue::S3Small,
            hits: 0,
            digest: "b".repeat(64),
            charge: MIN_ENTRY_CHARGE * 2,
            generation: 8,
        },
    ];
    let encoded_valid = persistence::encode_manifest(42, &entries);
    let (seq, parsed) = persistence::parse_manifest(&encoded_valid).expect("valid manifest");
    assert_eq!(seq, 42);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].digest, entries[0].digest);
    assert_eq!(parsed[0].queue, policy::ManifestQueue::S3Main);
    assert_eq!(parsed[1].digest, entries[1].digest);
    assert_eq!(parsed[1].queue, policy::ManifestQueue::S3Small);

    let encoded_empty = persistence::encode_manifest(0, &[]);
    let (empty_seq, empty_parsed) =
        persistence::parse_manifest(&encoded_empty).expect("valid empty manifest");
    assert_eq!(empty_seq, 0);
    assert!(empty_parsed.is_empty());

    let mut flipped_body = encoded_valid.clone();
    flipped_body[0] ^= 0x01;
    let mut flipped_checksum = encoded_valid.clone();
    let last_hex = flipped_checksum.len() - 2;
    flipped_checksum[last_hex] = if flipped_checksum[last_hex] == b'0' {
        b'1'
    } else {
        b'0'
    };
    let mut missing_trailing_nl = encoded_valid.clone();
    missing_trailing_nl.pop();

    let invalid_cases: [(&str, &[u8]); 5] = [
        ("empty_slice", b""),
        ("non_utf8", b"\xff\xfe\xfd\n"),
        ("flipped_body", &flipped_body),
        ("flipped_checksum", &flipped_checksum),
        ("missing_trailing_newline", &missing_trailing_nl),
    ];
    for (case_name, raw) in invalid_cases {
        assert!(
            persistence::parse_manifest(raw).is_none(),
            "expected None for {case_name}"
        );
    }
}

#[test]
fn s3_fifo_remember_duplicate_non_lru_digest_does_not_evict_unrelated_ghost_entry() {
    let mut fifo = policy::S3Fifo::new(10 * 4096);
    assert_eq!(fifo.main_target(), 16_384 + 20_480);

    let digest_a = "a".repeat(64);
    let digest_b = "b".repeat(64);

    fifo.remember(digest_a.clone(), 16_384);
    fifo.remember(digest_b.clone(), 20_480);
    assert_eq!(fifo.ghost_bytes(), 36_864);
    assert_eq!(fifo.ghost_len(), 2);

    // Re-remembering non-LRU digest B at a full ghost budget must remove B's
    // prior charge before capacity trimming so A is not evicted.
    fifo.remember(digest_b.clone(), 20_480);
    assert_eq!(fifo.ghost_charge(&digest_a), Some(16_384));
    assert_eq!(fifo.ghost_charge(&digest_b), Some(20_480));
    assert_eq!(fifo.ghost_len(), 2);
    assert_eq!(fifo.ghost_bytes(), 36_864);
}
