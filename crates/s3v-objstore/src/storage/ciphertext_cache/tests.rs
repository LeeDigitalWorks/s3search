use super::*;
use std::collections::BTreeMap;

#[derive(Default)]
struct Observations {
    events: Mutex<BTreeMap<(&'static str, &'static str), usize>>,
    gauges: Mutex<BTreeMap<&'static str, u64>>,
    writes: Mutex<Vec<(&'static str, u64, Duration)>>,
    dirty_bytes: Mutex<Vec<u64>>,
    fadvise: Mutex<Vec<(&'static str, u64, bool)>>,
    bypasses: Mutex<Vec<&'static str>>,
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

    fn observe_disk_cache_write(
        &self,
        mode: &'static str,
        bytes: u64,
        writeback: std::time::Duration,
    ) {
        self.writes.lock().unwrap().push((mode, bytes, writeback));
    }

    fn set_disk_cache_dirty_bytes(&self, bytes: u64) {
        self.dirty_bytes.lock().unwrap().push(bytes);
    }

    fn observe_disk_cache_fadvise(&self, operation: &'static str, bytes: u64, ok: bool) {
        self.fadvise.lock().unwrap().push((operation, bytes, ok));
    }

    fn observe_disk_cache_insert_bypass(&self, reason: &'static str) {
        self.bypasses.lock().unwrap().push(reason);
    }
}

fn digest_key(sha256: &str) -> DigestKey {
    policy::parse_digest_hex(sha256).unwrap()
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
    let cache_mut = Arc::get_mut(&mut cache).unwrap();
    cache_mut.set_read_wait_for_test(Duration::from_millis(100));
    cache_mut.gate_reads_for_test(entered_tx, release_rx);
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
    let occupied_writes = cache
        .write_operations
        .clone()
        .try_acquire_many_owned(4)
        .unwrap();
    assert_eq!(cache.get(&first).await, CacheReadOutcome::Busy);
    assert_eq!(
        cache
            .insert(&first, Bytes::from_static(b"S3SE-first"))
            .await,
        CacheWriteOutcome::Busy
    );
    drop(occupied);
    drop(occupied_writes);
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
        .peek(&digest_key(&first.sha256))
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
    let slow_task = cache
        .start_insert(&slow_ref, slow_bytes.clone(), None)
        .unwrap();
    entered_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("slow insert must reach post-write gate with lock released");
    assert_eq!(cache.operations.available_permits(), 3);
    assert_eq!(cache.write_operations.available_permits(), 0);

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
        assert!(!entry_blob_path(&entries_dir, &digest_key(&first_ref.sha256), 1).exists());
        assert!(entry_blob_path(&entries_dir, &digest_key(&second_ref.sha256), 2).exists());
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

#[tokio::test]
async fn pread_large_object_above_fadvise_threshold_returns_exact_bytes() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: 1024 * 1024,
        minimum_available_bytes: 0,
    };
    let cache = CiphertextCache::new(root.path(), limits, None).unwrap();
    let (reference, expected) = sized_ciphertext_fixture(128 * 1024 + 17, 0x91);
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
            digest: [0xaa; 32],
            charge: MIN_ENTRY_CHARGE,
            generation: 7,
            stored_bytes: Some(MIN_ENTRY_CHARGE - 17),
            header_sha256: Some([0x11; 32]),
        },
        ManifestEntry {
            queue: policy::ManifestQueue::S3Small,
            hits: 0,
            digest: [0xbb; 32],
            charge: MIN_ENTRY_CHARGE * 2,
            generation: 8,
            stored_bytes: Some(MIN_ENTRY_CHARGE + 123),
            header_sha256: None,
        },
    ];
    let encoded_valid = persistence::encode_manifest(42, &entries);
    let (seq, parsed) = persistence::parse_manifest(&encoded_valid).expect("valid manifest");
    assert_eq!(seq, 42);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].digest, entries[0].digest);
    assert_eq!(parsed[0].queue, policy::ManifestQueue::S3Main);
    assert_eq!(parsed[0].stored_bytes, Some(MIN_ENTRY_CHARGE - 17));
    assert_eq!(parsed[0].header_sha256, Some([0x11; 32]));
    assert_eq!(parsed[1].digest, entries[1].digest);
    assert_eq!(parsed[1].queue, policy::ManifestQueue::S3Small);
    assert_eq!(parsed[1].stored_bytes, Some(MIN_ENTRY_CHARGE + 123));
    assert_eq!(parsed[1].header_sha256, None);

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

    let digest_a = [0xaa; 32];
    let digest_b = [0xbb; 32];

    fifo.remember(digest_a, 16_384);
    fifo.remember(digest_b, 20_480);
    assert_eq!(fifo.ghost_bytes(), 36_864);
    assert_eq!(fifo.ghost_len(), 2);

    // Re-remembering non-LRU digest B at a full ghost budget must remove B's
    // prior charge before capacity trimming so A is not evicted.
    fifo.remember(digest_b, 20_480);
    assert_eq!(fifo.ghost_charge(&digest_a), Some(16_384));
    assert_eq!(fifo.ghost_charge(&digest_b), Some(20_480));
    assert_eq!(fifo.ghost_len(), 2);
    assert_eq!(fifo.ghost_bytes(), 36_864);
}

#[tokio::test]
async fn persistent_reload_rejects_offline_truncated_or_extended_blobs_and_supports_legacy_entries()
{
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 32,
        minimum_available_bytes: 0,
    };
    let (seed_ref, seed_bytes) = sized_ciphertext_fixture(4999, 0x10);
    let (trunc_ref, trunc_bytes) = sized_ciphertext_fixture(5000, 0x21);
    let (ext_ref, ext_bytes) = sized_ciphertext_fixture(5001, 0x32);
    let (healthy_ref, healthy_bytes) = sized_ciphertext_fixture(5002, 0x43);
    let header_sha = Some([0xAB; 32]);

    // 1. WAL-only reload: seed manifest.v1 with an independent healthy object first so that
    //    both damage fixtures (truncated and extended) actually live in manifest.wal before reload.
    {
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(PERSISTENT_SUBDIR);
        let manifest_path = cache_dir.join(MANIFEST_FILE);
        let wal_path = cache_dir.join(MANIFEST_WAL_FILE);

        {
            let seed_cache =
                CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
            let task = seed_cache
                .start_insert(&seed_ref, seed_bytes.clone(), header_sha)
                .unwrap();
            assert_eq!(task.await.unwrap(), CacheWriteOutcome::Stored);
        }
        assert!(manifest_path.is_file());

        let cache = CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
        assert!(!wal_path.exists());
        for (reference, bytes) in [
            (&trunc_ref, &trunc_bytes),
            (&ext_ref, &ext_bytes),
            (&healthy_ref, &healthy_bytes),
        ] {
            let task = cache
                .start_insert(reference, bytes.clone(), header_sha)
                .unwrap();
            assert_eq!(task.await.unwrap(), CacheWriteOutcome::Stored);
        }
        let wal_text = std::fs::read_to_string(&wal_path).unwrap();
        assert!(wal_text.contains(&trunc_ref.sha256));
        assert!(wal_text.contains(&ext_ref.sha256));
        assert!(wal_text.contains(&healthy_ref.sha256));

        let trunc_path = cache.cached_file(&trunc_ref).unwrap();
        let ext_path = cache.cached_file(&ext_ref).unwrap();
        drop(cache);

        std::fs::OpenOptions::new()
            .write(true)
            .open(&trunc_path)
            .unwrap()
            .set_len(trunc_ref.bytes - 17)
            .unwrap();
        {
            use std::io::Write;
            let mut ext_file = std::fs::OpenOptions::new()
                .append(true)
                .open(&ext_path)
                .unwrap();
            ext_file.write_all(b"EXTRA-BYTES").unwrap();
        }

        let obs = Arc::new(Observations::default());
        let reopened =
            CiphertextCache::new_with_options(root.path(), limits, Some(obs.clone()), 4, true)
                .unwrap();
        assert!(!reopened.contains(&trunc_ref));
        assert!(!reopened.contains(&ext_ref));
        assert!(reopened.contains(&seed_ref));
        assert!(reopened.contains(&healthy_ref));
        assert!(!trunc_path.exists());
        assert!(!ext_path.exists());
        assert_eq!(obs.gauges.lock().unwrap().get("entries"), Some(&2));
        assert_eq!(
            obs.gauges.lock().unwrap().get("charged_bytes"),
            Some(&(MIN_ENTRY_CHARGE * 4))
        );
        assert!(matches!(
            reopened.open_for_range_reads(&trunc_ref, true).await,
            super::OpenRangeReadOutcome::Miss(None)
        ));
        assert!(matches!(
            reopened.open_for_range_reads(&ext_ref, true).await,
            super::OpenRangeReadOutcome::Miss(None)
        ));
        let healthy_id = reopened.resident_id(&healthy_ref).unwrap();
        assert!(matches!(
            reopened.open_for_range_reads(&healthy_ref, true).await,
            super::OpenRangeReadOutcome::LegacyFallback(Some(id)) if id == healthy_id
        ));
        assert_eq!(
            reopened.get(&healthy_ref).await,
            CacheReadOutcome::Hit(healthy_bytes.clone())
        );
        reopened.mark_digest_verified(
            &healthy_ref.sha256,
            healthy_id,
            healthy_ref.bytes,
            header_sha,
        );
        assert!(matches!(
            reopened.open_for_range_reads(&healthy_ref, true).await,
            super::OpenRangeReadOutcome::Hit(_)
        ));
    }

    // 2. Compacted manifest.v1 reload: offline truncation & extension also reject damaged blobs
    //    (cannot adopt truncated/extended `meta.len()` as authoritative).
    {
        let root = tempfile::tempdir().unwrap();
        {
            let cache =
                CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
            for (reference, bytes) in [
                (&trunc_ref, &trunc_bytes),
                (&ext_ref, &ext_bytes),
                (&healthy_ref, &healthy_bytes),
            ] {
                let task = cache
                    .start_insert(reference, bytes.clone(), header_sha)
                    .unwrap();
                assert_eq!(task.await.unwrap(), CacheWriteOutcome::Stored);
            }
        }
        // First restart compacts manifest.wal -> manifest.v1.
        let (trunc_path, ext_path) = {
            let compacted =
                CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
            (
                compacted.cached_file(&trunc_ref).unwrap(),
                compacted.cached_file(&ext_ref).unwrap(),
            )
        };
        assert!(
            root.path()
                .join(PERSISTENT_SUBDIR)
                .join(MANIFEST_FILE)
                .is_file()
        );

        std::fs::OpenOptions::new()
            .write(true)
            .open(&trunc_path)
            .unwrap()
            .set_len(trunc_ref.bytes - 17)
            .unwrap();
        {
            use std::io::Write;
            let mut ext_file = std::fs::OpenOptions::new()
                .append(true)
                .open(&ext_path)
                .unwrap();
            ext_file.write_all(b"EXTRA-BYTES").unwrap();
        }

        let obs = Arc::new(Observations::default());
        let reopened =
            CiphertextCache::new_with_options(root.path(), limits, Some(obs.clone()), 4, true)
                .unwrap();
        assert!(!reopened.contains(&trunc_ref));
        assert!(!reopened.contains(&ext_ref));
        assert!(reopened.contains(&healthy_ref));
        assert!(!trunc_path.exists());
        assert!(!ext_path.exists());
        assert_eq!(obs.gauges.lock().unwrap().get("entries"), Some(&1));
        assert_eq!(
            obs.gauges.lock().unwrap().get("charged_bytes"),
            Some(&(MIN_ENTRY_CHARGE * 2))
        );
    }

    // 3. Legacy 5-column manifest.v1 and 6-field WAL `Insert` entries:
    //    - Intact legacy entries pass bounded reload digest check, serve authenticated `get()`,
    //      and fail closed with `Miss` on `open_for_range_reads` without evicting.
    //    - Offline-damaged legacy entries (0-byte truncated, length-truncated, over-charge extended,
    //      and same-length bit-flipped) in BOTH manifest & WAL are rejected at reload, unlinked,
    //      and never consume cache accounting.
    {
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(PERSISTENT_SUBDIR);
        let entries_dir = cache_dir.join(ENTRIES_SUBDIR);
        std::fs::create_dir_all(&entries_dir).unwrap();

        let (legacy_m_ref, legacy_m_bytes) = sized_ciphertext_fixture(4500, 0x55);
        let (legacy_m_zero_ref, _) = sized_ciphertext_fixture(4510, 0x56);
        let (legacy_m_ext_ref, legacy_m_ext_bytes) = sized_ciphertext_fixture(4520, 0x57);
        let (legacy_w_ref, legacy_w_bytes) = sized_ciphertext_fixture(4600, 0x66);
        let (legacy_w_trunc_ref, legacy_w_trunc_bytes) = sized_ciphertext_fixture(4610, 0x67);
        let (legacy_w_ext_ref, legacy_w_ext_bytes) = sized_ciphertext_fixture(4620, 0x68);
        let (legacy_w_flip_ref, legacy_w_flip_bytes) = sized_ciphertext_fixture(4630, 0x69);

        let m_path = entry_blob_path(&entries_dir, &digest_key(&legacy_m_ref.sha256), 1);
        let m_zero_path = entry_blob_path(&entries_dir, &digest_key(&legacy_m_zero_ref.sha256), 2);
        let m_ext_path = entry_blob_path(&entries_dir, &digest_key(&legacy_m_ext_ref.sha256), 3);
        let w_path = entry_blob_path(&entries_dir, &digest_key(&legacy_w_ref.sha256), 4);
        let w_trunc_path =
            entry_blob_path(&entries_dir, &digest_key(&legacy_w_trunc_ref.sha256), 5);
        let w_ext_path = entry_blob_path(&entries_dir, &digest_key(&legacy_w_ext_ref.sha256), 6);
        let w_flip_path = entry_blob_path(&entries_dir, &digest_key(&legacy_w_flip_ref.sha256), 7);

        std::fs::write(&m_path, &legacy_m_bytes).unwrap();
        std::fs::write(&m_zero_path, b"").unwrap();
        let mut m_ext_payload = legacy_m_ext_bytes.to_vec();
        m_ext_payload.resize((MIN_ENTRY_CHARGE * 2) as usize + 5, 0xEE);
        std::fs::write(&m_ext_path, m_ext_payload).unwrap();

        std::fs::write(&w_path, &legacy_w_bytes).unwrap();
        std::fs::write(&w_trunc_path, &legacy_w_trunc_bytes[..4100]).unwrap();
        let mut w_ext_payload = legacy_w_ext_bytes.to_vec();
        w_ext_payload.resize((MIN_ENTRY_CHARGE * 2) as usize + 9, 0xDD);
        std::fs::write(&w_ext_path, w_ext_payload).unwrap();
        let mut w_flip_payload = legacy_w_flip_bytes.to_vec();
        w_flip_payload[128] ^= 0xff;
        std::fs::write(&w_flip_path, w_flip_payload).unwrap();

        let legacy_charge = MIN_ENTRY_CHARGE * 2;
        let mut legacy_manifest = format!(
            "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t3\n\
             S\t1\t{}\t{}\t1\n\
             S\t0\t{}\t{}\t2\n\
             S\t0\t{}\t{}\t3\n",
            legacy_m_ref.sha256,
            legacy_charge,
            legacy_m_zero_ref.sha256,
            legacy_charge,
            legacy_m_ext_ref.sha256,
            legacy_charge,
        );
        let manifest_digest = checksum(legacy_manifest.as_bytes());
        legacy_manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
        std::fs::write(cache_dir.join(MANIFEST_FILE), legacy_manifest).unwrap();

        let mut wal_payload = String::new();
        for (op_seq, sha, generation) in [
            (4u64, &legacy_w_ref.sha256, 4u64),
            (5u64, &legacy_w_trunc_ref.sha256, 5u64),
            (6u64, &legacy_w_ext_ref.sha256, 6u64),
            (7u64, &legacy_w_flip_ref.sha256, 7u64),
        ] {
            let wal_body = format!("+\t{op_seq}\tS\t0\t{sha}\t{legacy_charge}\t{generation}");
            let wal_tag = &checksum(wal_body.as_bytes())[..16];
            wal_payload.push_str(&format!("{wal_body}\t{wal_tag}\n"));
        }
        std::fs::write(cache_dir.join(MANIFEST_WAL_FILE), wal_payload).unwrap();

        let obs = Arc::new(Observations::default());
        let reloaded =
            CiphertextCache::new_with_options(root.path(), limits, Some(obs.clone()), 4, true)
                .unwrap();

        assert_eq!(obs.gauges.lock().unwrap().get("entries"), Some(&2));
        assert_eq!(
            obs.gauges.lock().unwrap().get("charged_bytes"),
            Some(&(legacy_charge * 2))
        );
        for broken_path in [
            &m_zero_path,
            &m_ext_path,
            &w_trunc_path,
            &w_ext_path,
            &w_flip_path,
        ] {
            assert!(
                !broken_path.exists(),
                "damaged legacy blob {} must be unlinked during reload",
                broken_path.display()
            );
        }
        for broken_ref in [
            &legacy_m_zero_ref,
            &legacy_m_ext_ref,
            &legacy_w_trunc_ref,
            &legacy_w_ext_ref,
            &legacy_w_flip_ref,
        ] {
            assert!(!reloaded.contains(broken_ref));
        }

        for (reference, bytes) in [
            (&legacy_m_ref, &legacy_m_bytes),
            (&legacy_w_ref, &legacy_w_bytes),
        ] {
            assert!(reloaded.contains(reference));
            assert!(matches!(
                reloaded.open_for_range_reads(reference, false).await,
                super::OpenRangeReadOutcome::Hit(_)
            ));
            assert!(matches!(
                reloaded.open_for_range_reads(reference, true).await,
                super::OpenRangeReadOutcome::LegacyFallback(_)
            ));
            let mismatched = ObjectRef {
                key: reference.key.clone(),
                bytes: reference.bytes - 1,
                sha256: reference.sha256.clone(),
            };
            assert!(matches!(
                reloaded.open_for_range_reads(&mismatched, false).await,
                super::OpenRangeReadOutcome::LengthMismatch
            ));
            assert!(matches!(
                reloaded.open_for_range_reads(&mismatched, true).await,
                super::OpenRangeReadOutcome::LengthMismatch
            ));
            assert!(reloaded.contains(reference));
            assert_eq!(
                reloaded.get(reference).await,
                CacheReadOutcome::Hit(bytes.clone())
            );
        }
    }

    // 4. Overflow/bound guards on stored_bytes in BOTH manifest and WAL parsing:
    //    `MAX_OBJECT_BYTES` with exact rounded charge succeeds as a boundary control, while
    //    `MAX_OBJECT_BYTES + 1` with its properly rounded charge, `u64::MAX`, and `0` fail cleanly
    //    without panic/wrap.
    {
        let max_object = super::MAX_OBJECT_BYTES as u64;
        let max_object_charge = max_object.next_multiple_of(MIN_ENTRY_CHARGE);
        let overflow_max_object = max_object + 1;
        let overflow_max_object_charge = overflow_max_object.next_multiple_of(MIN_ENTRY_CHARGE);

        let mut manifest_body = String::from("S3SEARCH_DISK_CACHE_MANIFEST\tv1\t10\n");
        let valid_digest = "c".repeat(64);
        manifest_body.push_str(&format!(
            "S\t0\t{valid_digest}\t{max_object_charge}\t1\t{max_object}\t-\n"
        ));
        for (bad_stored, bad_charge) in [
            (overflow_max_object, overflow_max_object_charge),
            (u64::MAX, MIN_ENTRY_CHARGE),
            (0, MIN_ENTRY_CHARGE),
        ] {
            let bad_digest = "d".repeat(64);
            manifest_body.push_str(&format!(
                "S\t0\t{bad_digest}\t{bad_charge}\t2\t{bad_stored}\t-\n"
            ));
        }
        // Mixed legacy `stored_bytes = -` with a populated `header_sha256` must be rejected.
        let mixed_digest = "a".repeat(64);
        let mixed_hdr = "11".repeat(32);
        manifest_body.push_str(&format!(
            "S\t0\t{mixed_digest}\t{max_object_charge}\t2\t-\t{mixed_hdr}\n"
        ));
        let manifest_sha = checksum(manifest_body.as_bytes());
        manifest_body.push_str(&format!("SHA256\t{manifest_sha}\n"));
        let (_, parsed_manifest) = persistence::parse_manifest(manifest_body.as_bytes())
            .expect("manifest checksum valid; malformed rows skipped");
        assert_eq!(parsed_manifest.len(), 1);
        assert_eq!(parsed_manifest[0].digest, digest_key(&valid_digest));
        assert_eq!(parsed_manifest[0].stored_bytes, Some(max_object));

        let ok_wal_digest = "f".repeat(64);
        let ok_wal_body =
            format!("+\t1\tS\t0\t{ok_wal_digest}\t{max_object_charge}\t1\t{max_object}\t-");
        let ok_wal_tag = &checksum(ok_wal_body.as_bytes())[..16];
        let (ok_ops, ok_truncated) =
            persistence::parse_wal_lines(format!("{ok_wal_body}\t{ok_wal_tag}\n").as_bytes());
        assert!(!ok_truncated);
        assert_eq!(ok_ops.len(), 1);

        for (bad_stored, bad_charge) in [
            (overflow_max_object, overflow_max_object_charge),
            (u64::MAX, MIN_ENTRY_CHARGE),
            (0, MIN_ENTRY_CHARGE),
        ] {
            let digest = "e".repeat(64);
            let wal_body = format!("+\t1\tS\t0\t{digest}\t{bad_charge}\t1\t{bad_stored}\t-");
            let wal_tag = &checksum(wal_body.as_bytes())[..16];
            let wal_line = format!("{wal_body}\t{wal_tag}\n");
            let (ops, truncated) = persistence::parse_wal_lines(wal_line.as_bytes());
            assert!(ops.is_empty());
            assert!(truncated);
        }
        let mixed_wal_digest = "b".repeat(64);
        let mixed_wal_hdr = "22".repeat(32);
        let mixed_wal_body =
            format!("+\t1\tS\t0\t{mixed_wal_digest}\t{max_object_charge}\t1\t-\t{mixed_wal_hdr}");
        let mixed_wal_tag = &checksum(mixed_wal_body.as_bytes())[..16];
        let (ops, truncated) =
            persistence::parse_wal_lines(format!("{mixed_wal_body}\t{mixed_wal_tag}\n").as_bytes());
        assert!(ops.is_empty());
        assert!(truncated);
    }
}

#[tokio::test]
async fn retained_digest_bindings_survive_eviction_and_clear_on_modern_reinsert() {
    let min_bytes = 5120usize;
    let payload_for = |tag: u8| -> Bytes {
        let mut raw = Vec::with_capacity(min_bytes);
        raw.extend_from_slice(b"S3SE");
        raw.resize(min_bytes, tag);
        Bytes::from(raw)
    };
    let ref_for = |key: &str, bytes: &Bytes| -> ObjectRef {
        ObjectRef {
            key: key.to_string(),
            bytes: bytes.len() as u64,
            sha256: checksum(bytes),
        }
    };

    // 1. Modern residents evicted via corruption invalidation and capacity eviction retain
    //    their `(stored_bytes, Some(header_sha256))` bindings.
    {
        let root = tempfile::tempdir().unwrap();
        let limits = CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 2,
            minimum_available_bytes: 0,
        };
        let cache = CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();

        let bytes_corrupt = payload_for(0x11);
        let ref_corrupt = ref_for("k/corrupt", &bytes_corrupt);
        let hdr_corrupt = [0xAAu8; 32];
        assert_eq!(
            cache
                .start_insert(&ref_corrupt, bytes_corrupt, Some(hdr_corrupt))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        let resident_id = cache.resident_id(&ref_corrupt).unwrap();
        cache
            .invalidate_corrupt_resident(&ref_corrupt.sha256, resident_id)
            .await;
        assert!(!cache.contains(&ref_corrupt));

        assert!(matches!(
            cache.open_for_range_reads(&ref_corrupt, true).await,
            super::OpenRangeReadOutcome::Miss(Some(sha)) if sha == hdr_corrupt
        ));
        let bad_len_corrupt = ObjectRef {
            bytes: ref_corrupt.bytes - 1,
            ..ref_corrupt.clone()
        };
        assert!(matches!(
            cache.open_for_range_reads(&bad_len_corrupt, true).await,
            super::OpenRangeReadOutcome::LengthMismatch
        ));

        let bytes_cap = payload_for(0x22);
        let ref_cap = ref_for("k/cap", &bytes_cap);
        let hdr_cap = [0xBBu8; 32];
        assert_eq!(
            cache
                .start_insert(&ref_cap, bytes_cap, Some(hdr_cap))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        let bytes_filler = payload_for(0x33);
        let ref_filler = ref_for("k/filler", &bytes_filler);
        assert_eq!(
            cache
                .start_insert(&ref_filler, bytes_filler, Some([0xCCu8; 32]))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        assert!(!cache.contains(&ref_cap));
        assert!(matches!(
            cache.open_for_range_reads(&ref_cap, true).await,
            super::OpenRangeReadOutcome::Miss(Some(sha)) if sha == hdr_cap
        ));
        let bad_len_cap = ObjectRef {
            bytes: ref_cap.bytes + 1,
            ..ref_cap.clone()
        };
        assert!(matches!(
            cache.open_for_range_reads(&bad_len_cap, true).await,
            super::OpenRangeReadOutcome::LengthMismatch
        ));
    }

    // 2. Evicted legacy resident (stored_bytes: Some, header_sha256: None) fails closed with
    //    `RequireVerifiedWholeRead` when `require_header_sha256 = true`, returns `Miss(None)` for
    //    `false`, returns `LengthMismatch` for wrong length, and modern reinsert clears the
    //    legacy binding so subsequent eviction retains the modern header digest.
    {
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(persistence::PERSISTENT_SUBDIR);
        let entries_dir = cache_dir.join(persistence::ENTRIES_SUBDIR);
        std::fs::create_dir_all(&entries_dir).unwrap();

        let legacy_bytes = payload_for(0x44);
        let legacy_ref = ref_for("k/legacy", &legacy_bytes);
        let legacy_blob =
            persistence::entry_blob_path(&entries_dir, &digest_key(&legacy_ref.sha256), 1);
        std::fs::write(&legacy_blob, &legacy_bytes).unwrap();
        let charge = legacy_ref.bytes.next_multiple_of(MIN_ENTRY_CHARGE);
        let mut legacy_manifest = format!(
            "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\nS\t1\t{}\t{charge}\t1\n",
            legacy_ref.sha256
        );
        let digest = checksum(legacy_manifest.as_bytes());
        legacy_manifest.push_str(&format!("SHA256\t{digest}\n"));
        std::fs::write(cache_dir.join(MANIFEST_FILE), legacy_manifest).unwrap();

        let limits = CheckpointDiskCacheLimits {
            capacity_bytes: charge,
            minimum_available_bytes: 0,
        };
        let cache = CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
        assert!(cache.contains(&legacy_ref));

        // Capacity eviction moves legacy entry into retained_bindings with header_sha256: None.
        let other_bytes = payload_for(0x55);
        let other_ref = ref_for("k/other", &other_bytes);
        assert_eq!(
            cache
                .start_insert(&other_ref, other_bytes, Some([0xDDu8; 32]))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        assert!(!cache.contains(&legacy_ref));
        assert!(matches!(
            cache.open_for_range_reads(&legacy_ref, true).await,
            super::OpenRangeReadOutcome::RequireVerifiedWholeRead
        ));
        assert!(matches!(
            cache.open_for_range_reads(&legacy_ref, false).await,
            super::OpenRangeReadOutcome::Miss(None)
        ));
        let bad_legacy_len = ObjectRef {
            bytes: legacy_ref.bytes - 1,
            ..legacy_ref.clone()
        };
        assert!(matches!(
            cache.open_for_range_reads(&bad_legacy_len, true).await,
            super::OpenRangeReadOutcome::LengthMismatch
        ));

        // Re-inserting with a modern header digest clears the stale legacy binding.
        let modern_hdr = [0xEEu8; 32];
        assert_eq!(
            cache
                .start_insert(&legacy_ref, legacy_bytes, Some(modern_hdr))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        assert!(!cache.contains(&other_ref));
        assert_eq!(
            cache
                .start_insert(&other_ref, payload_for(0x66), Some([0xFFu8; 32]))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
        assert!(!cache.contains(&legacy_ref));
        assert!(matches!(
            cache.open_for_range_reads(&legacy_ref, true).await,
            super::OpenRangeReadOutcome::Miss(Some(sha)) if sha == modern_hdr
        ));
    }
}

#[test]
fn restore_manifest_unconditionally_clears_persisted_header_digest() {
    let mut entries = policy::Entries::new(MIN_ENTRY_CHARGE * 8);
    let root = tempfile::tempdir().unwrap();
    let digest = [0xaa; 32];
    entries.restore_manifest(
        policy::ManifestEntry {
            queue: policy::ManifestQueue::S3Small,
            hits: 1,
            digest,
            charge: MIN_ENTRY_CHARGE * 2,
            generation: 1,
            stored_bytes: Some(5120),
            header_sha256: Some([0x77; 32]),
        },
        policy::CachedFile::Persistent(root.path().join("blob")),
        true,
    );
    assert!(entries.peek(&digest).unwrap().header_sha256.is_none());
}

#[tokio::test]
async fn whole_object_promotion_fences_against_concurrent_resident_replacement() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 8,
        minimum_available_bytes: 0,
    };
    let mut raw = Vec::with_capacity(5120);
    raw.extend_from_slice(b"S3SE");
    raw.resize(5120, 0x4C);
    let blob_bytes = Bytes::from(raw);
    let reference = ObjectRef {
        key: "k/fence-l131".into(),
        bytes: blob_bytes.len() as u64,
        sha256: checksum(&blob_bytes),
    };

    {
        let initial =
            CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
        assert_eq!(
            initial
                .start_insert(&reference, blob_bytes.clone(), Some([0x11; 32]))
                .unwrap()
                .await
                .unwrap(),
            CacheWriteOutcome::Stored
        );
    }

    let reopened = CiphertextCache::new_with_options(root.path(), limits, None, 4, true).unwrap();
    let r1 = reopened.resident_id(&reference).unwrap();
    assert!(matches!(
        reopened.open_for_range_reads(&reference, true).await,
        super::OpenRangeReadOutcome::LegacyFallback(Some(id)) if id == r1
    ));

    // Whole-object read completes and returns resident_id == r1.
    let verified = reopened.get_verified(&reference).await;
    assert!(matches!(
        verified,
        super::VerifiedCacheRead::Hit { ref bytes, resident_id }
            if resident_id == r1 && bytes == &blob_bytes
    ));

    // Concurrent replacement installs r2 with distinct verified header digest before stale r1
    // promotion runs.
    let modern_hdr_2 = [0x22; 32];
    assert_eq!(
        reopened
            .start_insert(&reference, blob_bytes, Some(modern_hdr_2))
            .unwrap()
            .await
            .unwrap(),
        CacheWriteOutcome::Stored
    );
    let r2 = reopened.resident_id(&reference).unwrap();
    assert_ne!(r2, r1);

    // Stale r1 promotion must be ignored and never overwrite r2's verified metadata.
    reopened.mark_digest_verified(&reference.sha256, r1, reference.bytes, Some([0x11; 32]));
    let super::OpenRangeReadOutcome::Hit(backend) =
        reopened.open_for_range_reads(&reference, true).await
    else {
        panic!("expected sparse hit on healthy r2");
    };
    assert_eq!(backend.resident_id(), r2);
    assert_eq!(backend.header_sha256(), Some(modern_hdr_2));
}

#[test]
fn legacy_reload_deduplicates_and_bounds_physical_verification_across_manifest_wal_and_capacity() {
    let fixture = |tag: u8| -> (ObjectRef, Bytes) {
        let mut raw = Vec::with_capacity(5120);
        raw.extend_from_slice(b"S3SE");
        raw.resize(5120, tag);
        let bytes = Bytes::from(raw);
        let reference = ObjectRef {
            key: format!("k/m141-{tag}"),
            bytes: bytes.len() as u64,
            sha256: checksum(&bytes),
        };
        (reference, bytes)
    };

    // 1. Repeated manifest rows, repeated WAL inserts, WAL-removed legacy entry, and bit-flipped
    //    WAL legacy entry: physical verification runs at most once per surviving digest.
    {
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(persistence::PERSISTENT_SUBDIR);
        let entries_dir = cache_dir.join(persistence::ENTRIES_SUBDIR);
        std::fs::create_dir_all(&entries_dir).unwrap();

        let (valid_ref, valid_bytes) = fixture(0x11);
        let (removed_ref, removed_bytes) = fixture(0x22);
        let (flipped_ref, flipped_bytes) = fixture(0x33);

        let valid_path =
            persistence::entry_blob_path(&entries_dir, &digest_key(&valid_ref.sha256), 1);
        let removed_path =
            persistence::entry_blob_path(&entries_dir, &digest_key(&removed_ref.sha256), 2);
        let flipped_path =
            persistence::entry_blob_path(&entries_dir, &digest_key(&flipped_ref.sha256), 3);
        std::fs::write(&valid_path, &valid_bytes).unwrap();
        std::fs::write(&removed_path, &removed_bytes).unwrap();
        let mut bad_bytes = flipped_bytes.to_vec();
        bad_bytes[128] ^= 0xFF;
        std::fs::write(&flipped_path, bad_bytes).unwrap();

        let charge = valid_ref.bytes.next_multiple_of(MIN_ENTRY_CHARGE);
        let mut manifest = String::from("S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\n");
        for _ in 0..500 {
            manifest.push_str(&format!("S\t0\t{}\t{charge}\t1\n", valid_ref.sha256));
        }
        for _ in 0..200 {
            manifest.push_str(&format!("S\t0\t{}\t{charge}\t2\n", removed_ref.sha256));
        }
        let manifest_digest = checksum(manifest.as_bytes());
        manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
        let manifest_path = cache_dir.join(MANIFEST_FILE);
        std::fs::write(&manifest_path, manifest).unwrap();

        let mut wal = String::new();
        let mut op_seq = 2u64;
        for _ in 0..200 {
            let body = format!("+\t{op_seq}\tS\t0\t{}\t{charge}\t1", valid_ref.sha256);
            let tag = &checksum(body.as_bytes())[..16];
            wal.push_str(&format!("{body}\t{tag}\n"));
            op_seq += 1;
        }
        let rm_body = format!("-\t{op_seq}\t{}\t2", removed_ref.sha256);
        let rm_tag = &checksum(rm_body.as_bytes())[..16];
        wal.push_str(&format!("{rm_body}\t{rm_tag}\n"));
        op_seq += 1;
        for _ in 0..200 {
            let body = format!("+\t{op_seq}\tS\t0\t{}\t{charge}\t3", flipped_ref.sha256);
            let tag = &checksum(body.as_bytes())[..16];
            wal.push_str(&format!("{body}\t{tag}\n"));
            op_seq += 1;
        }
        let wal_path = cache_dir.join(MANIFEST_WAL_FILE);
        std::fs::write(&wal_path, wal).unwrap();

        let (state, _, verify_calls) = persistence::load_persistent_state_counting(
            &cache_dir,
            &entries_dir,
            &manifest_path,
            &wal_path,
            MIN_ENTRY_CHARGE * 64,
            1024,
            None,
        )
        .unwrap();

        assert_eq!(verify_calls, 2);
        let surviving = state.entries.peek(&digest_key(&valid_ref.sha256)).unwrap();
        assert!(surviving.digest_verified);
        assert_eq!(surviving.stored_bytes, Some(valid_ref.bytes));
        assert!(
            state
                .entries
                .peek(&digest_key(&removed_ref.sha256))
                .is_none()
        );
        assert!(
            state
                .entries
                .peek(&digest_key(&flipped_ref.sha256))
                .is_none()
        );
        assert!(valid_path.exists());
        assert!(!removed_path.exists());
        assert!(!flipped_path.exists());
    }

    // 2. Capacity eviction during reload happens before legacy full-blob verification so evicted
    //    legacy entries are never opened or hashed.
    {
        let root = tempfile::tempdir().unwrap();
        let cache_dir = root.path().join(persistence::PERSISTENT_SUBDIR);
        let entries_dir = cache_dir.join(persistence::ENTRIES_SUBDIR);
        std::fs::create_dir_all(&entries_dir).unwrap();

        let (evicted_ref, evicted_bytes) = fixture(0x44);
        let (survivor_ref, survivor_bytes) = fixture(0x55);
        let evicted_path =
            persistence::entry_blob_path(&entries_dir, &digest_key(&evicted_ref.sha256), 1);
        let survivor_path =
            persistence::entry_blob_path(&entries_dir, &digest_key(&survivor_ref.sha256), 2);
        std::fs::write(&evicted_path, &evicted_bytes).unwrap();
        std::fs::write(&survivor_path, &survivor_bytes).unwrap();

        let charge = evicted_ref.bytes.next_multiple_of(MIN_ENTRY_CHARGE);
        let mut manifest = format!(
            "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t2\n\
             S\t0\t{}\t{charge}\t1\n\
             S\t0\t{}\t{charge}\t2\n",
            evicted_ref.sha256, survivor_ref.sha256
        );
        let manifest_digest = checksum(manifest.as_bytes());
        manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
        let manifest_path = cache_dir.join(MANIFEST_FILE);
        let wal_path = cache_dir.join(MANIFEST_WAL_FILE);
        std::fs::write(&manifest_path, manifest).unwrap();

        let (state, _, verify_calls) = persistence::load_persistent_state_counting(
            &cache_dir,
            &entries_dir,
            &manifest_path,
            &wal_path,
            charge,
            1024,
            None,
        )
        .unwrap();

        assert_eq!(verify_calls, 1);
        assert!(
            state
                .entries
                .peek(&digest_key(&evicted_ref.sha256))
                .is_none()
        );
        let survivor = state
            .entries
            .peek(&digest_key(&survivor_ref.sha256))
            .unwrap();
        assert!(survivor.digest_verified);
        assert!(!evicted_path.exists());
        assert!(survivor_path.exists());
    }
}

#[tokio::test]
async fn disk_range_buffer_reservation_stays_held_across_cancellation_until_worker_exits() {
    let root = tempfile::tempdir().unwrap();
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 16,
        minimum_available_bytes: 0,
    };
    let mut cache = CiphertextCache::new_with_options(root.path(), limits, None, 2, false).unwrap();

    let payload = |tag: u8, len: usize| -> (ObjectRef, Bytes) {
        let mut raw = vec![tag; len];
        raw[..4].copy_from_slice(b"S3SE");
        let bytes = Bytes::from(raw);
        let reference = ObjectRef {
            key: format!("k/disk-range-cancel-{tag}"),
            bytes: bytes.len() as u64,
            sha256: checksum(&bytes),
        };
        (reference, bytes)
    };
    let (ref_a, bytes_a) = payload(0x61, 8192);
    let (ref_b, bytes_b) = payload(0x62, 8192);

    assert_eq!(
        cache
            .start_insert(&ref_a, bytes_a.clone(), Some([0x11; 32]))
            .unwrap()
            .await
            .unwrap(),
        CacheWriteOutcome::Stored
    );
    assert_eq!(
        cache
            .start_insert(&ref_b, bytes_b.clone(), Some([0x22; 32]))
            .unwrap()
            .await
            .unwrap(),
        CacheWriteOutcome::Stored
    );
    cache.idle().await;

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
    {
        let cache_mut = Arc::get_mut(&mut cache).expect("sole owner before opening backends");
        cache_mut.set_range_buffer_unit_limit_for_test(2);
        cache_mut.gate_reads_for_test(entered_tx, release_rx);
    }

    let super::OpenRangeReadOutcome::Hit(backend_a) =
        cache.open_for_range_reads(&ref_a, true).await
    else {
        panic!("expected sparse hit for ref_a");
    };
    let super::OpenRangeReadOutcome::Hit(backend_b) =
        cache.open_for_range_reads(&ref_b, true).await
    else {
        panic!("expected sparse hit for ref_b");
    };

    let loc_a = ObjectPath::from("k/disk-range-cancel-a");
    let loc_b = ObjectPath::from("k/disk-range-cancel-b");
    let task_a = tokio::spawn({
        let backend_a = backend_a;
        let loc_a = loc_a.clone();
        async move {
            backend_a
                .get_ranges(&loc_a, std::slice::from_ref(&(0..8192)))
                .await
        }
    });
    tokio::task::spawn_blocking(move || {
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("blocking disk range read entered read_gate");
    })
    .await
    .unwrap();

    // Cancel task_a while the blocking worker is mid-read; buffer reservation remains held.
    task_a.abort();
    let _ = task_a.await;
    assert_eq!(cache.available_range_buffer_units(), 0);

    let err = backend_b
        .get_ranges(&loc_b, std::slice::from_ref(&(0..4096)))
        .await
        .unwrap_err();
    assert_eq!(backend_b.failure_kind(), LocalDiskFailure::Busy, "{err:?}");

    drop(release_tx);
    tokio::time::timeout(Duration::from_secs(2), cache.idle())
        .await
        .expect("detached disk worker must exit and release disk permits");
    assert_eq!(cache.available_range_buffer_units(), 2);

    let slices_b = backend_b
        .get_ranges(&loc_b, std::slice::from_ref(&(0..4096)))
        .await
        .unwrap();
    assert_eq!(slices_b[0].as_ref(), &bytes_b[..4096]);
    assert_eq!(cache.available_range_buffer_units(), 2);
}

#[tokio::test]
async fn disk_range_backend_partial_error_and_invalid_later_range() {
    struct Case {
        name: &'static str,
        file_len: usize,
        specs: &'static [(u64, usize)],
        expected_bytes_read: u64,
    }

    let cases = [
        Case {
            name: "valid_first_then_eof_second",
            file_len: 4096,
            specs: &[(0, 4096), (4096, 4096)],
            expected_bytes_read: 4096,
        },
        Case {
            name: "valid_first_then_partially_present_second",
            file_len: 6144,
            specs: &[(0, 4096), (4096, 4096)],
            expected_bytes_read: 4096,
        },
        Case {
            name: "zero_len_first_then_eof_second",
            file_len: 4096,
            specs: &[(0, 0), (4096, 4096)],
            expected_bytes_read: 0,
        },
    ];

    let dir = tempfile::tempdir().unwrap();
    for case in cases {
        let path = dir.path().join(format!("{}.bin", case.name));
        std::fs::write(&path, vec![0x5a; case.file_len]).unwrap();
        let file = File::open(&path).unwrap();
        let bytes_read = AtomicU64::new(0);
        #[cfg(not(unix))]
        let seek_lock = Mutex::new(());

        let err = super::read_range_specs(
            &file,
            #[cfg(not(unix))]
            &seek_lock,
            case.specs,
            &bytes_read,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, super::DiskRangeError::Truncated),
            "case {} expected Truncated, got {err:?}",
            case.name
        );
        assert_eq!(
            bytes_read.load(Ordering::Relaxed),
            case.expected_bytes_read,
            "case {} bytes_read mismatch",
            case.name
        );
    }

    // End-to-end DiskRangeBackend check: invalid later range fails cleanly and
    // post-open truncation fails with Corrupt without returning partial slices.
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: MIN_ENTRY_CHARGE * 16,
        minimum_available_bytes: 0,
    };
    let cache = CiphertextCache::new_with_options(dir.path(), limits, None, 2, false).unwrap();
    let mut raw = vec![0x3c; 8192];
    raw[..4].copy_from_slice(b"S3SE");
    let bytes = Bytes::from(raw);
    let reference = ObjectRef {
        key: "k/disk-range-partial-err".to_owned(),
        bytes: bytes.len() as u64,
        sha256: checksum(&bytes),
    };
    assert_eq!(
        cache
            .start_insert(&reference, bytes, Some([0x77; 32]))
            .unwrap()
            .await
            .unwrap(),
        CacheWriteOutcome::Stored
    );
    cache.idle().await;

    let super::OpenRangeReadOutcome::Hit(backend) =
        cache.open_for_range_reads(&reference, true).await
    else {
        panic!("expected sparse hit");
    };
    let loc = ObjectPath::from("k/disk-range-partial-err");

    let invalid_err = backend
        .get_ranges(&loc, &[0..4096, 4096..16384])
        .await
        .unwrap_err();
    assert_eq!(
        backend.failure_kind(),
        LocalDiskFailure::InvalidRequest,
        "{invalid_err:?}"
    );
    assert_eq!(backend.bytes_read(), 0);

    let blob_path = cache.cached_file(&reference).unwrap();
    let file = OpenOptions::new().write(true).open(&blob_path).unwrap();
    file.set_len(4096).unwrap();
    drop(file);

    let trunc_err = backend
        .get_ranges(&loc, &[0..4096, 4096..8192])
        .await
        .unwrap_err();
    assert_eq!(
        backend.failure_kind(),
        LocalDiskFailure::Corrupt,
        "{trunc_err:?}"
    );
}

#[test]
fn write_manifest_atomic_and_load_persistent_state_round_trip() {
    let root = tempfile::tempdir().unwrap();
    let cache_dir = root.path().join(persistence::PERSISTENT_SUBDIR);
    let entries_dir = cache_dir.join(persistence::ENTRIES_SUBDIR);
    std::fs::create_dir_all(&entries_dir).unwrap();

    let make_blob = |tag: u8, len: usize| -> (ObjectRef, Bytes) {
        let mut raw = vec![tag; len];
        raw[..4].copy_from_slice(b"S3SE");
        let bytes = Bytes::from(raw);
        let reference = ObjectRef {
            key: format!("k/roundtrip-{tag}"),
            bytes: bytes.len() as u64,
            sha256: checksum(&bytes),
        };
        (reference, bytes)
    };

    let (ref_a, bytes_a) = make_blob(0x11, 4096);
    let (ref_b, bytes_b) = make_blob(0x22, 8192);
    let (ref_wal, bytes_wal) = make_blob(0x33, 4096);

    std::fs::write(
        persistence::entry_blob_path(&entries_dir, &digest_key(&ref_a.sha256), 1),
        &bytes_a,
    )
    .unwrap();
    std::fs::write(
        persistence::entry_blob_path(&entries_dir, &digest_key(&ref_b.sha256), 2),
        &bytes_b,
    )
    .unwrap();
    std::fs::write(
        persistence::entry_blob_path(&entries_dir, &digest_key(&ref_wal.sha256), 5),
        &bytes_wal,
    )
    .unwrap();

    let header_a = Some([0xaa; 32]);
    let header_wal = Some([0xbb; 32]);
    let snapshot = vec![
        policy::ManifestEntry {
            queue: policy::ManifestQueue::S3Small,
            hits: 1,
            digest: digest_key(&ref_a.sha256),
            charge: MIN_ENTRY_CHARGE,
            generation: 1,
            stored_bytes: Some(ref_a.bytes),
            header_sha256: header_a,
        },
        policy::ManifestEntry {
            queue: policy::ManifestQueue::S3Main,
            hits: 2,
            digest: digest_key(&ref_b.sha256),
            charge: MIN_ENTRY_CHARGE * 2,
            generation: 2,
            stored_bytes: Some(ref_b.bytes),
            header_sha256: None,
        },
    ];

    let manifest_path = cache_dir.join(MANIFEST_FILE);
    let wal_path = cache_dir.join(MANIFEST_WAL_FILE);
    persistence::write_manifest_atomic(&cache_dir, &manifest_path, 10, &snapshot, None).unwrap();

    let wal_op = WalOp::Insert {
        op_seq: 11,
        entry: policy::ManifestEntry {
            queue: policy::ManifestQueue::S3Small,
            hits: 0,
            digest: digest_key(&ref_wal.sha256),
            charge: MIN_ENTRY_CHARGE,
            generation: 5,
            stored_bytes: Some(ref_wal.bytes),
            header_sha256: header_wal,
        },
    };
    std::fs::write(&wal_path, encode_wal_op(&wal_op)).unwrap();

    let (state, next_gen) = persistence::load_persistent_state(
        &cache_dir,
        &entries_dir,
        &manifest_path,
        &wal_path,
        MIN_ENTRY_CHARGE * 16,
        1024,
        None,
    )
    .unwrap();

    assert_eq!(state.entries.len(), 3);
    state.entries.assert_metadata_accounting_parity();
    assert_eq!(state.charged, MIN_ENTRY_CHARGE * 4);
    assert_eq!(state.next_op_seq, 12);
    assert_eq!(next_gen, 6);

    let res_a = state.entries.peek(&digest_key(&ref_a.sha256)).unwrap();
    assert!(!res_a.digest_verified);
    assert_eq!(res_a.stored_bytes, Some(ref_a.bytes));
    assert_eq!(res_a.header_sha256, None);
    assert_eq!(res_a.charge, MIN_ENTRY_CHARGE);
    assert_eq!(res_a.generation, 1);

    let res_b = state.entries.peek(&digest_key(&ref_b.sha256)).unwrap();
    assert!(!res_b.digest_verified);
    assert_eq!(res_b.stored_bytes, Some(ref_b.bytes));
    assert_eq!(res_b.header_sha256, None);
    assert_eq!(res_b.charge, MIN_ENTRY_CHARGE * 2);
    assert_eq!(res_b.generation, 2);

    let res_wal = state.entries.peek(&digest_key(&ref_wal.sha256)).unwrap();
    assert!(!res_wal.digest_verified);
    assert_eq!(res_wal.stored_bytes, Some(ref_wal.bytes));
    assert_eq!(res_wal.header_sha256, None);
    assert_eq!(res_wal.charge, MIN_ENTRY_CHARGE);
    assert_eq!(res_wal.generation, 5);
}

#[tokio::test]
async fn ephemeral_and_persistent_start_insert_run_writeback_fadvise_and_dirty_budget_bypass() {
    for (mode_name, persistent) in [("ephemeral", false), ("persistent", true)] {
        let root = tempfile::tempdir().unwrap();
        let obs = Arc::new(Observations::default());
        let mut cache = CiphertextCache::new_with_options(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: MIN_ENTRY_CHARGE * 16,
                minimum_available_bytes: 0,
            },
            Some(obs.clone()),
            4,
            persistent,
        )
        .unwrap();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
        Arc::get_mut(&mut cache)
            .unwrap()
            .gate_writes_for_test(entered_tx, release_rx);

        let (reference, bytes) = sized_ciphertext_fixture(5000, 0x41);
        let handle = cache.start_insert(&reference, bytes.clone(), None).unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("insert must reach write_gate after finish_blob_write");

        // While the write is in flight, dirty bytes are tracked and exceed-budget inserts bypass cleanly.
        assert_eq!(
            cache.pending_write_bytes.load(Ordering::Acquire),
            bytes.len() as u64,
            "{mode_name}"
        );
        assert!(
            obs.dirty_bytes
                .lock()
                .unwrap()
                .contains(&(bytes.len() as u64)),
            "{mode_name}"
        );
        cache
            .pending_write_bytes
            .store(MAX_PENDING_DISK_WRITE_BYTES - 10, Ordering::Release);
        let (bypass_ref, bypass_bytes) = sized_ciphertext_fixture(64, 0x42);
        let bypass = cache.start_insert(&bypass_ref, bypass_bytes, None);
        assert!(
            matches!(bypass, Err(CacheWriteOutcome::Busy)),
            "{mode_name}"
        );
        assert_eq!(
            obs.bypasses.lock().unwrap().as_slice(),
            &["dirty_budget"],
            "{mode_name}"
        );
        cache
            .pending_write_bytes
            .store(bytes.len() as u64, Ordering::Release);

        drop(release_tx);
        assert_eq!(handle.await.unwrap(), CacheWriteOutcome::Stored);
        cache.idle().await;
        assert_eq!(
            cache.pending_write_bytes.load(Ordering::Acquire),
            0,
            "{mode_name}"
        );
        assert_eq!(
            obs.dirty_bytes.lock().unwrap().last().copied(),
            Some(0),
            "{mode_name}"
        );
        assert!(
            obs.writes
                .lock()
                .unwrap()
                .iter()
                .any(|&(mode, n, _)| mode == mode_name && n == bytes.len() as u64),
            "{mode_name}"
        );
        #[cfg(target_os = "linux")]
        {
            let expected_aligned = (bytes.len() as u64).next_multiple_of(super::kernel_page_size());
            assert!(
                obs.fadvise
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|&(op, n, ok)| op == "write" && n == expected_aligned && ok),
                "{mode_name}"
            );
        }
        #[cfg(not(target_os = "linux"))]
        assert!(obs.fadvise.lock().unwrap().is_empty(), "{mode_name}");
    }

    // Verify oversized, over_capacity, busy, and reserve bypass reasons.
    let root = tempfile::tempdir().unwrap();
    let obs = Arc::new(Observations::default());
    let mut cache = CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE - 1,
            minimum_available_bytes: 0,
        },
        Some(obs.clone()),
    )
    .unwrap();
    let (small_ref, small_bytes) = sized_ciphertext_fixture(128, 0x43);
    assert_eq!(
        cache.insert(&small_ref, small_bytes.clone()).await,
        CacheWriteOutcome::OverCapacity
    );

    Arc::get_mut(&mut cache).unwrap().limits.capacity_bytes = MIN_ENTRY_CHARGE * 8;
    Arc::get_mut(&mut cache)
        .unwrap()
        .limits
        .minimum_available_bytes = u64::MAX;
    assert_eq!(
        cache.insert(&small_ref, small_bytes.clone()).await,
        CacheWriteOutcome::Reserve
    );

    Arc::get_mut(&mut cache)
        .unwrap()
        .limits
        .minimum_available_bytes = 0;
    let occupied = cache
        .write_operations
        .clone()
        .try_acquire_many_owned(4)
        .unwrap();
    assert_eq!(
        cache.insert(&small_ref, small_bytes).await,
        CacheWriteOutcome::Busy
    );
    drop(occupied);

    let mut oversized_raw = vec![0x55; MAX_OBJECT_BYTES + 1];
    oversized_raw[..4].copy_from_slice(b"S3SE");
    let oversized_bytes = Bytes::from(oversized_raw);
    let oversized_ref = ObjectRef {
        key: "k/oversized".to_owned(),
        bytes: oversized_bytes.len() as u64,
        sha256: checksum(&oversized_bytes),
    };
    assert_eq!(
        cache.insert(&oversized_ref, oversized_bytes).await,
        CacheWriteOutcome::Oversized
    );

    let bypasses = obs.bypasses.lock().unwrap().clone();
    assert_eq!(
        bypasses,
        vec!["over_capacity", "reserve", "busy", "oversized"]
    );
}

#[tokio::test]
async fn get_verified_and_verify_legacy_blob_content_run_fadvise_on_success_and_error() {
    let root = tempfile::tempdir().unwrap();
    let obs = Arc::new(Observations::default());
    let cache = CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 8,
            minimum_available_bytes: 0,
        },
        Some(obs.clone()),
    )
    .unwrap();

    let (reference, expected) = sized_ciphertext_fixture(5000, 0x61);
    assert_eq!(
        cache.insert(&reference, expected.clone()).await,
        CacheWriteOutcome::Stored
    );

    // Tamper payload so checksum verification fails after read; fadvise("read", ...) still runs.
    let cached_path = cache.cached_file(&reference).unwrap();
    let mut tampered = expected.to_vec();
    tampered[64] ^= 0xff;
    std::fs::write(&cached_path, tampered).unwrap();
    obs.fadvise.lock().unwrap().clear();
    assert_eq!(cache.get(&reference).await, CacheReadOutcome::Corrupt);
    #[cfg(target_os = "linux")]
    let expected_aligned = (expected.len() as u64).next_multiple_of(super::kernel_page_size());
    #[cfg(target_os = "linux")]
    assert!(
        obs.fadvise
            .lock()
            .unwrap()
            .iter()
            .any(|&(op, n, ok)| op == "read" && n == expected_aligned && ok)
    );
    #[cfg(not(target_os = "linux"))]
    assert!(obs.fadvise.lock().unwrap().is_empty());

    // Direct legacy verification also runs fadvise on both valid and corrupt/mismatched blobs.
    let legacy_path = root.path().join("legacy.blob");
    let (legacy_ref, legacy_bytes) = sized_ciphertext_fixture(4500, 0x62);
    std::fs::write(&legacy_path, &legacy_bytes).unwrap();
    let legacy_digest = digest_key(&legacy_ref.sha256);
    let charge = legacy_ref.bytes.next_multiple_of(MIN_ENTRY_CHARGE);
    obs.fadvise.lock().unwrap().clear();
    assert!(persistence::verify_legacy_blob_content(
        &legacy_path,
        legacy_ref.bytes,
        &legacy_digest,
        charge,
        Some(obs.as_ref()),
    ));
    #[cfg(target_os = "linux")]
    let legacy_aligned = legacy_ref.bytes.next_multiple_of(super::kernel_page_size());
    #[cfg(target_os = "linux")]
    assert!(
        obs.fadvise
            .lock()
            .unwrap()
            .iter()
            .any(|&(op, n, ok)| op == "legacy_verify" && n == legacy_aligned && ok)
    );
    #[cfg(not(target_os = "linux"))]
    assert!(obs.fadvise.lock().unwrap().is_empty());

    let mut corrupt_legacy = legacy_bytes.to_vec();
    corrupt_legacy[10] ^= 0xaa;
    std::fs::write(&legacy_path, corrupt_legacy).unwrap();
    obs.fadvise.lock().unwrap().clear();
    assert!(!persistence::verify_legacy_blob_content(
        &legacy_path,
        legacy_ref.bytes,
        &legacy_digest,
        charge,
        Some(obs.as_ref()),
    ));
    #[cfg(target_os = "linux")]
    assert!(
        obs.fadvise
            .lock()
            .unwrap()
            .iter()
            .any(|&(op, n, ok)| op == "legacy_verify" && n == legacy_aligned && ok)
    );
    #[cfg(not(target_os = "linux"))]
    assert!(obs.fadvise.lock().unwrap().is_empty());
}

#[tokio::test]
async fn s3_fifo_digest_keys_ghost_cap_metadata_gauges_and_persistent_recovery() {
    let valid_hex = "0123456789abcdef".repeat(4);
    let parsed = policy::parse_digest_hex(&valid_hex).expect("valid lowercase 64-hex");
    assert_eq!(policy::format_digest_hex(&parsed), valid_hex);
    assert!(policy::parse_digest_hex(&valid_hex.to_ascii_uppercase()).is_none());
    assert!(policy::parse_digest_hex(&"a".repeat(63)).is_none());
    assert!(policy::parse_digest_hex(&"g".repeat(64)).is_none());

    // Entries ghost metadata cap evicts oldest ghost entries and accounts for metadata bytes.
    let mut entries = policy::Entries::new(MIN_ENTRY_CHARGE * 16);
    entries.set_max_ghost_metadata_bytes(policy::GHOST_SLOT_METADATA_BYTES * 2);
    let root = tempfile::tempdir().unwrap();
    let d1 = [0x11; 32];
    let d2 = [0x22; 32];
    let d3 = [0x33; 32];
    let d4 = [0x44; 32];
    for (idx, d) in [d1, d2, d3, d4].into_iter().enumerate() {
        entries.insert(
            d,
            policy::Resident::new(
                policy::CachedFile::Persistent(root.path().join(format!("blob-{idx}"))),
                4096,
                None,
                MIN_ENTRY_CHARGE,
                idx as u64 + 1,
            ),
        );
    }
    let meta_with_residents = entries.estimated_metadata_bytes();
    assert!(meta_with_residents > 0);
    for _ in 0..4 {
        let _ = entries.evict();
    }
    assert_eq!(entries.ghost_len(), 2);
    assert_eq!(
        entries.estimated_metadata_bytes(),
        policy::GHOST_SLOT_METADATA_BYTES * 2
    );
    // Oldest two ghost entries (d1, d2) were evicted; d3 & d4 remain and reinsert into Main.
    let q1 = entries.insert(
        d1,
        policy::Resident::new(
            policy::CachedFile::Persistent(root.path().join("re-1")),
            4096,
            None,
            MIN_ENTRY_CHARGE,
            10,
        ),
    );
    assert_eq!(q1, policy::ManifestQueue::S3Small);
    let q3 = entries.insert(
        d3,
        policy::Resident::new(
            policy::CachedFile::Persistent(root.path().join("re-3")),
            4096,
            None,
            MIN_ENTRY_CHARGE,
            11,
        ),
    );
    assert_eq!(q3, policy::ManifestQueue::S3Main);

    // Invalid/non-canonical hex ObjectRef fails closed without hitting or inserting.
    let cache_root = tempfile::tempdir().unwrap();
    let obs = Arc::new(Observations::default());
    let cache = CiphertextCache::new_with_options(
        cache_root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 3,
            minimum_available_bytes: 0,
        },
        Some(obs.clone()),
        2,
        true,
    )
    .unwrap();
    let bad_ref = ObjectRef {
        key: "k/bad".to_owned(),
        bytes: 64,
        sha256: "A".repeat(64),
    };
    assert!(!cache.contains(&bad_ref));
    assert!(!cache.contains_digest(&bad_ref));
    assert_eq!(cache.get(&bad_ref).await, CacheReadOutcome::Miss);
    assert!(matches!(
        cache.start_insert(&bad_ref, Bytes::from_static(b"S3SE-bad"), None),
        Err(CacheWriteOutcome::Rejected)
    ));

    // Inserting past small-queue capacity populates ghost_entries and metadata_bytes gauges,
    // and persistent restart recovers residents and gauges identically.
    let mut stored_refs = Vec::new();
    for tag in 1u8..=5 {
        let (reference, bytes) = sized_ciphertext_fixture(MIN_ENTRY_CHARGE as usize, tag);
        assert_eq!(
            cache.insert(&reference, bytes.clone()).await,
            CacheWriteOutcome::Stored
        );
        stored_refs.push((reference, bytes));
    }
    let gauges = obs.gauges.lock().unwrap().clone();
    assert!(gauges["metadata_bytes"] > 0);
    assert!(gauges["ghost_entries"] > 0);
    assert!(cache.contains_digest(&stored_refs[4].0));
    drop(cache);

    let obs_restarted = Arc::new(Observations::default());
    let restarted = CiphertextCache::new_with_options(
        cache_root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 3,
            minimum_available_bytes: 0,
        },
        Some(obs_restarted.clone()),
        2,
        true,
    )
    .unwrap();
    let restarted_gauges = obs_restarted.gauges.lock().unwrap().clone();
    assert_eq!(restarted_gauges["entries"], 3);
    assert!(restarted_gauges["metadata_bytes"] > 0);
    assert_eq!(restarted_gauges["ghost_entries"], 0);
    for (reference, bytes) in &stored_refs[2..] {
        assert_eq!(
            restarted.get(reference).await,
            CacheReadOutcome::Hit(bytes.clone())
        );
    }
}

#[test]
fn pending_write_guard_restores_dirty_bytes_when_observer_panics() {
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    struct PanickingDirtyObserver {
        panic_on_nonzero: AtomicBool,
        panic_on_zero: AtomicBool,
    }

    impl StorageObserver for PanickingDirtyObserver {
        fn observe_checkpoint_upload(&self, _bytes: u64) {}
        fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}
        fn observe_checkpoint_disk_cache(&self, _operation: &'static str, _outcome: &'static str) {}
        fn set_checkpoint_disk_cache_gauge(&self, _kind: &'static str, _value: u64) {}
        fn set_disk_cache_dirty_bytes(&self, bytes: u64) {
            if bytes > 0 && self.panic_on_nonzero.load(AtomicOrdering::SeqCst) {
                panic!("simulated observer panic during acquire");
            }
            if bytes == 0 && self.panic_on_zero.load(AtomicOrdering::SeqCst) {
                panic!("simulated observer panic during drop");
            }
        }
    }

    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(PanickingDirtyObserver {
        panic_on_nonzero: AtomicBool::new(true),
        panic_on_zero: AtomicBool::new(true),
    });
    let cache = CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 4,
            minimum_available_bytes: 0,
        },
        Some(observer.clone()),
    )
    .unwrap();

    // Panic inside `observe_dirty_bytes()` during `try_acquire` unwinds through the already
    // constructed `PendingWriteGuard`, cleanly restoring `pending_write_bytes` to 0 without
    // aborting even if `Drop` also hits a panicking observer.
    let acquire_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        PendingWriteGuard::try_acquire(&cache, 4096)
    }));
    assert!(acquire_res.is_err());
    assert_eq!(cache.pending_write_bytes.load(Ordering::Acquire), 0);

    // Succeed on acquire, panic on drop: `pending_write_bytes` still returns cleanly to 0.
    observer
        .panic_on_nonzero
        .store(false, AtomicOrdering::SeqCst);
    let guard = PendingWriteGuard::try_acquire(&cache, 8192).expect("acquire must succeed");
    assert_eq!(cache.pending_write_bytes.load(Ordering::Acquire), 8192);
    drop(guard);
    assert_eq!(cache.pending_write_bytes.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn acquire_busy_slot_passes_permit_directly_into_disk_reads() {
    let root = tempfile::tempdir().unwrap();
    let cache = CiphertextCache::new_with_options(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: MIN_ENTRY_CHARGE * 4,
            minimum_available_bytes: 0,
        },
        None,
        1,
        false,
    )
    .unwrap();
    let (reference, encoded) = sized_ciphertext_fixture(4096, 0x7a);
    let header_sha = Some([0x55; 32]);
    assert_eq!(
        cache
            .start_insert(&reference, encoded.clone(), header_sha)
            .unwrap()
            .await
            .unwrap(),
        CacheWriteOutcome::Stored
    );
    cache.idle().await;

    // Expired deadline returns None immediately.
    let held = cache.operations.clone().try_acquire_owned().unwrap();
    let expired_deadline = tokio::time::Instant::now() - Duration::from_millis(1);
    assert!(cache.acquire_busy_slot(expired_deadline).await.is_none());

    // Poll `acquire_busy_slot` until parked, release `held`, and pass the resulting single
    // permit directly into `get_verified_with_permit` and `open_for_range_reads_with_permit`
    // with zero spare permits available.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut slot_fut = std::pin::pin!(cache.acquire_busy_slot(deadline));
    assert!(futures::poll!(&mut slot_fut).is_pending());
    drop(held);
    let permit = slot_fut
        .await
        .expect("acquire_busy_slot must yield the released permit");
    assert_eq!(cache.operations.available_permits(), 0);
    assert!(matches!(
        cache.get_verified_with_permit(&reference, permit).await,
        VerifiedCacheRead::Hit { ref bytes, .. } if bytes == &encoded
    ));
    assert_eq!(cache.operations.available_permits(), 1);

    let held = cache.operations.clone().try_acquire_owned().unwrap();
    let mut slot_fut = std::pin::pin!(cache.acquire_busy_slot(deadline));
    assert!(futures::poll!(&mut slot_fut).is_pending());
    drop(held);
    let permit = slot_fut
        .await
        .expect("acquire_busy_slot must yield the released permit for range open");
    assert_eq!(cache.operations.available_permits(), 0);
    assert!(matches!(
        cache
            .open_for_range_reads_with_permit(&reference, true, permit)
            .await,
        super::OpenRangeReadOutcome::Hit(_)
    ));
    assert_eq!(cache.operations.available_permits(), 1);
}
