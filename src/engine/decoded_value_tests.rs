use super::*;
use crate::storage::ObjectStoreBlob;
use s3v_format::checkpoint::PackedRecordsStats;
use s3v_query::snapshot::{CompactPageKind, CompactWorkspaceReservation};

fn memory_engine(metrics: Arc<Metrics>) -> Engine {
    Engine::with_metrics(
        Arc::new(crate::metadata::memory::MemoryMetadata::default()),
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
        metrics,
    )
}

fn compact_page_reservation(
    owner: &query::snapshot::SharedCompactWorkspaceBudget,
) -> CompactWorkspaceReservation {
    owner
        .retain_page_records(
            PackedRecordsStats {
                record_count: 1,
                header_bytes: 16,
            },
            2,
            CompactPageKind::Canonical,
        )
        .unwrap()
}

fn compact_reservation_count(metrics: &Metrics, outcome: &str) -> u64 {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    text.lines()
        .find_map(|line| {
            line.strip_prefix(&format!(
                "s3search_compact_workspace_reservations_total{{outcome=\"{outcome}\"}} "
            ))
        })
        .unwrap_or("0")
        .parse()
        .unwrap()
}

fn decoded_value_gauge(metrics: &Metrics, kind: &str) -> i64 {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    text.lines()
        .find_map(|line| {
            line.strip_prefix(&format!("s3search_decoded_value_bytes{{kind=\"{kind}\"}} "))
        })
        .unwrap()
        .parse()
        .unwrap()
}

fn encoded_gauge(metrics: &Metrics, name: &str, kind: &str) -> i64 {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}{{kind=\"{kind}\"}} ")))
        .unwrap()
        .parse()
        .unwrap()
}

fn wal_reservation_count(metrics: &Metrics, outcome: &str) -> u64 {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    text.lines()
        .find_map(|line| {
            line.strip_prefix(&format!(
                "s3search_decoded_wal_batch_reservations_total{{outcome=\"{outcome}\"}} "
            ))
        })
        .unwrap_or("0")
        .parse()
        .unwrap()
}

fn encoded_metrics(metrics: &Metrics) -> String {
    String::from_utf8(metrics.encode_for_test().unwrap()).unwrap()
}

fn replace_gauge_sample(metrics: &str, family: &str, kind: &str, from: i64, to: i64) -> String {
    let previous = format!("{family}{{kind=\"{kind}\"}} {from}\n");
    assert_eq!(
        metrics.matches(&previous).count(),
        1,
        "expected one {previous:?} sample"
    );
    let replacement = format!("{family}{{kind=\"{kind}\"}} {to}\n");
    metrics.replacen(&previous, &replacement, 1)
}

fn zero_gauge_family(metrics: &str, family_prefix: &str) -> String {
    metrics
        .split_inclusive('\n')
        .map(|line| {
            if let Some(rest) = line.strip_prefix(family_prefix)
                && let Some((labels, _)) = rest.split_once("} ")
            {
                format!("{family_prefix}{labels}}} 0\n")
            } else {
                line.to_owned()
            }
        })
        .collect()
}

type TestRecords = s3v_query::snapshot::TrackedArc<BTreeMap<String, VersionedDocument>>;

fn assert_cached_wal_records(records: &TestRecords) {
    assert_eq!(records.len(), 1);
    let record = &records["value"];
    assert_eq!(record.sequence, 1);
    assert_eq!(record.document.key, "value");
    assert_eq!(record.document.vector.as_slice(), &[1.0, 0.0]);
    assert!(record.document.text.is_none());
    assert!(record.document.metadata.is_empty());
}

async fn load_cached_wal(engine: &Engine) -> (TestRecords, usize) {
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "shared-fence".into(),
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
        request_id: "live-wal".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "value".into(),
                vector: vec![1.0, 0.0],
                text: None,
                metadata: BTreeMap::new(),
            },
        }],
    };
    let payload = bytes::Bytes::from(serde_json::to_vec(&batch).unwrap());
    let digest = crate::storage::checksum(&payload);
    let reference = engine
        .blobs
        .put(
            "v1/tenants/synthetic/indexes/shared-fence/wal/live",
            payload,
        )
        .await
        .unwrap();
    let wal_bytes = reference.bytes as usize;
    assert!(wal_bytes > 0 && wal_bytes < 64 * 1024);
    let snapshot = Snapshot {
        schema,
        cursor: 1,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![WalRef {
            object: reference,
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
            request_id: "live-wal".into(),
            digest,
            slot: None,
        }],
    };
    let (_, records) = query::snapshot::materialize_vector_snapshot(
        engine.blobs.as_ref(),
        &id,
        snapshot,
        engine.cpu.clone(),
        engine.checkpoint_cache.as_ref(),
        &engine.decoded_wal_batch_budget,
        None,
    )
    .await
    .unwrap();
    (records, wal_bytes)
}

#[test]
fn shared_partial_replacement_requires_coordination_without_a_cache() {
    for replace_page in [false, true] {
        let engine = memory_engine(Arc::new(Metrics::default()))
            .with_shared_decoded_value_budget(4096)
            .unwrap();
        assert!(engine.shared_decoded_value_budget().is_some());
        assert!(engine.decoded_centroid_page_budget().is_none());
        let result = if replace_page {
            engine.with_decoded_centroid_page_budget(8192)
        } else {
            engine.with_decoded_wal_batch_budget(8192)
        };
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("a cache-less shared owner must reject a partial replacement"),
        };
        assert!(
            matches!(error, Error::Invalid(message) if message == "shared decoded budgets must replace WAL and centroid-page owners together")
        );
    }
}

#[tokio::test]
async fn replacement_fences_live_wal_and_page_values_and_drains_exactly() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone())
        .with_checkpoint_cache(1024 * 1024)
        .with_shared_decoded_value_budget(64 * 1024)
        .unwrap();
    let owner = engine.shared_decoded_value_budget().unwrap().clone();
    assert_eq!(decoded_value_gauge(&metrics, "capacity_bytes"), 64 * 1024);

    // Hold an actual decoded WAL value through the production Root loader/cache
    // interface, rather than acquiring a synthetic outer operation permit.
    let (records, wal_bytes) = load_cached_wal(&engine).await;
    assert_cached_wal_records(&records);
    assert_eq!(owner.reserved_bytes(), wal_bytes);
    assert_eq!(
        decoded_value_gauge(&metrics, "reserved_bytes"),
        wal_bytes as i64
    );

    let page = engine
        .decoded_centroid_page_budget()
        .unwrap()
        .retain_records(
            PackedRecordsStats {
                record_count: 1,
                header_bytes: 16,
            },
            2,
        )
        .unwrap();
    let page_bytes = owner.reserved_bytes() - wal_bytes;
    assert!(page_bytes > 0);
    assert_eq!(
        decoded_value_gauge(&metrics, "reserved_bytes"),
        (wal_bytes + page_bytes) as i64
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_decoded_wal_batch_bytes",
            "reserved_bytes"
        ),
        wal_bytes as i64
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_decoded_centroid_page_bytes",
            "reserved_bytes"
        ),
        page_bytes as i64
    );

    let error = match engine.with_shared_decoded_value_budget(128 * 1024) {
        Err(error) => error,
        Ok(_) => panic!("a live cached WAL value must fence the replacement"),
    };
    assert!(
        matches!(error, Error::Invalid(message) if message == "decoded value budget replacement has live values")
    );
    // Consumed-Engine composition drops its cache, but the outstanding page
    // still owns the old aggregate. No operator-shared Arc duplicates its charge.
    assert_eq!(owner.reserved_bytes(), page_bytes);
    assert_eq!(decoded_value_gauge(&metrics, "capacity_bytes"), 64 * 1024);
    assert_eq!(
        decoded_value_gauge(&metrics, "reserved_bytes"),
        page_bytes as i64
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_decoded_wal_batch_bytes",
            "reserved_bytes"
        ),
        0
    );
    drop(page);
    assert_eq!(owner.reserved_bytes(), 0);
    for kind in ["capacity_bytes", "reserved_bytes"] {
        let expected = if kind == "capacity_bytes" {
            (64 * 1024) as i64
        } else {
            0
        };
        assert_eq!(decoded_value_gauge(&metrics, kind), expected);
    }
    for family in [
        "s3search_decoded_wal_batch_bytes",
        "s3search_decoded_centroid_page_bytes",
    ] {
        assert_eq!(encoded_gauge(&metrics, family, "capacity_bytes"), 0);
        assert_eq!(encoded_gauge(&metrics, family, "reserved_bytes"), 0);
    }
}

#[tokio::test]
async fn independent_wal_replacement_fences_cached_values() {
    for candidate in [64 * 1024, 0] {
        let metrics = Arc::new(Metrics::default());
        let engine = memory_engine(metrics.clone()).with_checkpoint_cache(1024 * 1024);
        let old_owner = engine.decoded_wal_batch_budget().clone();
        let (records, wal_bytes) = load_cached_wal(&engine).await;
        assert_cached_wal_records(&records);
        assert_eq!(old_owner.reserved_bytes(), wal_bytes);
        assert!(!old_owner.has_shared_budget());
        assert!(
            engine
                .decoded_wal_batch_budget()
                .shares_budget_with(&old_owner)
        );
        assert_eq!(
            engine.decoded_wal_batch_budget().reserved_bytes(),
            wal_bytes
        );
        assert!(engine.shared_decoded_value_budget().is_none());
        assert_eq!(
            old_owner.capacity_bytes(),
            query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES
        );
        assert_eq!(
            encoded_gauge(
                &metrics,
                "s3search_decoded_wal_batch_bytes",
                "capacity_bytes"
            ),
            query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES as i64
        );
        assert_eq!(
            encoded_gauge(
                &metrics,
                "s3search_decoded_wal_batch_bytes",
                "reserved_bytes"
            ),
            wal_bytes as i64
        );
        assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
        assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
        let before = encoded_metrics(&metrics);

        let error = match engine.with_decoded_wal_batch_budget(candidate) {
            Err(error) => error,
            Ok(_) => panic!("a real cached WAL charge must fence independent replacement"),
        };
        assert!(
            matches!(&error, Error::Invalid(message) if message == "decoded WAL batch budget replacement has live values"),
            "candidate {candidate} returned unexpected error {error:?}"
        );
        // This fixture retains no detached batch Arc. Consuming the Engine drops
        // that cache's last batch guard, not an arbitrary replacement gauge.
        assert_eq!(old_owner.reserved_bytes(), 0);
        assert_cached_wal_records(&records);
        assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
        assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
        assert_eq!(
            old_owner.capacity_bytes(),
            query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES
        );
        assert_eq!(
            encoded_gauge(
                &metrics,
                "s3search_decoded_wal_batch_bytes",
                "capacity_bytes"
            ),
            query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES as i64
        );
        let expected = replace_gauge_sample(
            &before,
            "s3search_decoded_wal_batch_bytes",
            "reserved_bytes",
            wal_bytes as i64,
            0,
        );
        let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_overhead_bytes{");
        assert_eq!(encoded_metrics(&metrics), expected);
    }
}

#[tokio::test]
async fn independent_wal_replacement_recovers_without_fencing_page_values() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone()).with_checkpoint_cache(1024 * 1024);
    let old_owner = engine.decoded_wal_batch_budget().clone();
    assert_eq!(old_owner.reserved_bytes(), 0);
    let page_owner = engine.decoded_centroid_page_budget().unwrap().clone();
    let page = page_owner
        .retain_records(
            PackedRecordsStats {
                record_count: 1,
                header_bytes: 16,
            },
            2,
        )
        .unwrap();
    let page_bytes = page_owner.reserved_bytes();
    assert!(page_bytes > 0);
    let before = encoded_metrics(&metrics);

    // A live value in the independent page owner must not become a WAL fence.
    let engine = engine.with_decoded_wal_batch_budget(64 * 1024).unwrap();
    let selected = engine.decoded_wal_batch_budget().clone();
    assert!(!selected.shares_budget_with(&old_owner));
    assert!(!selected.has_shared_budget());
    assert_eq!(selected.capacity_bytes(), 64 * 1024);
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(old_owner.reserved_bytes(), 0);
    assert_eq!(page_owner.reserved_bytes(), page_bytes);
    assert_eq!(wal_reservation_count(&metrics, "admitted"), 0);
    assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
    let expected = replace_gauge_sample(
        &before,
        "s3search_decoded_wal_batch_bytes",
        "capacity_bytes",
        query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES as i64,
        64 * 1024,
    );
    assert_eq!(encoded_metrics(&metrics), expected);

    let (records, wal_bytes) = load_cached_wal(&engine).await;
    assert_cached_wal_records(&records);
    assert_eq!(selected.reserved_bytes(), wal_bytes);
    assert_eq!(old_owner.reserved_bytes(), 0);
    assert_eq!(page_owner.reserved_bytes(), page_bytes);
    assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
    let before_disable = encoded_metrics(&metrics);

    // Deliberately discard the new Engine through the existing cache-disable
    // path. The old page guard must outlive that cache, while returned replay
    // records continue to be ordinary values rather than budget ownership.
    drop(engine.with_checkpoint_cache(0));
    assert_cached_wal_records(&records);
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(page_owner.reserved_bytes(), page_bytes);
    assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
    let expected = replace_gauge_sample(
        &before_disable,
        "s3search_decoded_wal_batch_bytes",
        "reserved_bytes",
        wal_bytes as i64,
        0,
    );
    let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_bytes{");
    let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_overhead_bytes{");
    let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_policy_bytes{");
    let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_policy_state{");
    assert_eq!(encoded_metrics(&metrics), expected);
    drop(page);
    assert_eq!(page_owner.reserved_bytes(), 0);
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_decoded_centroid_page_bytes",
            "reserved_bytes"
        ),
        0
    );

    for candidate in [0, query::snapshot::MAX_WAL_BATCH_BUDGET_BYTES as u64 + 1] {
        let metrics = Arc::new(Metrics::default());
        let engine = memory_engine(metrics.clone()).with_checkpoint_cache(1024 * 1024);
        let before = encoded_metrics(&metrics);
        let error = match engine.with_decoded_wal_batch_budget(candidate) {
            Err(error) => error,
            Ok(_) => panic!("idle replacement must retain capacity validation"),
        };
        assert!(
            matches!(error, Error::Invalid(message) if message == "decoded WAL batch budget must be 1 byte..4 GiB")
        );
        assert_eq!(encoded_metrics(&metrics), before);
    }
}

#[tokio::test]
async fn shared_wal_replacement_preserves_partial_selection_precedence() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone())
        .with_checkpoint_cache(1024 * 1024)
        .with_shared_decoded_value_budget(64 * 1024)
        .unwrap();
    let owner = engine.shared_decoded_value_budget().unwrap().clone();
    let wal_owner = engine.decoded_wal_batch_budget().clone();
    assert!(wal_owner.has_shared_budget());
    let (records, wal_bytes) = load_cached_wal(&engine).await;
    assert_cached_wal_records(&records);
    assert_eq!(owner.reserved_bytes(), wal_bytes);
    assert_eq!(wal_owner.reserved_bytes(), wal_bytes);
    assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
    let before = encoded_metrics(&metrics);

    let error = match engine.with_decoded_wal_batch_budget(0) {
        Err(error) => error,
        Ok(_) => panic!("shared WAL replacement must require coordinated selection"),
    };
    assert!(
        matches!(error, Error::Invalid(message) if message == "shared decoded budgets must replace WAL and centroid-page owners together")
    );
    assert_cached_wal_records(&records);
    assert_eq!(owner.reserved_bytes(), 0);
    assert_eq!(wal_owner.reserved_bytes(), 0);
    assert!(wal_owner.has_shared_budget());
    assert_eq!(decoded_value_gauge(&metrics, "capacity_bytes"), 64 * 1024);
    assert_eq!(decoded_value_gauge(&metrics, "reserved_bytes"), 0);
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_decoded_wal_batch_bytes",
            "capacity_bytes"
        ),
        0
    );
    assert_eq!(wal_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(wal_reservation_count(&metrics, "rejected"), 0);
    let expected = replace_gauge_sample(
        &before,
        "s3search_decoded_value_bytes",
        "reserved_bytes",
        wal_bytes as i64,
        0,
    );
    let expected = replace_gauge_sample(
        &expected,
        "s3search_decoded_wal_batch_bytes",
        "reserved_bytes",
        wal_bytes as i64,
        0,
    );
    let expected = zero_gauge_family(&expected, "s3search_snapshot_cache_overhead_bytes{");
    assert_eq!(encoded_metrics(&metrics), expected);
}

#[test]
fn compact_workspace_replacement_fences_live_reservations() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone());
    let owner = engine.compact_workspace_budget().clone();
    let held = compact_page_reservation(&owner);
    let charge = owner.reserved_bytes();
    assert!(charge > 0);
    let before = metrics.encode_for_test().unwrap();

    // A rejection consumes Engine; the retained owner and guard are the relevant
    // post-error state. A fresh drained fixture is tested separately below.
    let error = match engine.with_compact_workspace_budget(4096) {
        Err(error) => error,
        Ok(_) => panic!("a live compact reservation must fence replacement"),
    };
    assert!(
        matches!(error, Error::Invalid(message) if message == "compact ANN workspace budget replacement has live reservations")
    );
    assert_eq!(owner.reserved_bytes(), charge);
    assert_eq!(metrics.encode_for_test().unwrap(), before);

    drop(held);
    assert_eq!(owner.reserved_bytes(), 0);
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_compact_workspace_bytes",
            "reserved_bytes"
        ),
        0
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_compact_workspace_bytes",
            "capacity_bytes"
        ),
        query::snapshot::DEFAULT_COMPACT_WORKSPACE_BYTES as i64
    );
}

#[test]
fn compact_workspace_replacement_recovers_after_drain() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone());
    let old_owner = engine.compact_workspace_budget().clone();
    let held = compact_page_reservation(&old_owner);
    let charge = old_owner.reserved_bytes();
    assert!(charge > 0);
    drop(held);
    assert_eq!(old_owner.reserved_bytes(), 0);
    assert_eq!(compact_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(compact_reservation_count(&metrics, "rejected"), 0);

    let engine = engine.with_compact_workspace_budget(4096).unwrap();
    let selected = engine.compact_workspace_budget();
    assert_eq!(selected.capacity_bytes(), 4096);
    assert!(!selected.shares_budget_with(&old_owner));
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(compact_reservation_count(&metrics, "admitted"), 1);
    assert_eq!(compact_reservation_count(&metrics, "rejected"), 0);

    let held = compact_page_reservation(selected);
    assert_eq!(selected.reserved_bytes(), charge);
    assert_eq!(compact_reservation_count(&metrics, "admitted"), 2);
    drop(held);
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_compact_workspace_bytes",
            "reserved_bytes"
        ),
        0
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_compact_workspace_bytes",
            "capacity_bytes"
        ),
        4096
    );
}

#[test]
fn selected_scratch_owner_survives_cache_reconstruction() {
    let metrics = Arc::new(Metrics::default());
    let engine = memory_engine(metrics.clone())
        .with_centroid_page_scratch_budget(4096)
        .unwrap()
        .with_checkpoint_cache(1024 * 1024);
    let default_owner = engine.centroid_page_scratch_budget().unwrap().clone();
    assert_eq!(
        default_owner.capacity_bytes(),
        query::snapshot::DEFAULT_CENTROID_PAGE_SCRATCH_BYTES
    );

    let engine = engine.with_centroid_page_scratch_budget(4096).unwrap();
    let selected = engine.centroid_page_scratch_budget().unwrap().clone();
    assert_eq!(selected.capacity_bytes(), 4096);
    assert_eq!(selected.reserved_bytes(), 0);
    assert!(!selected.shares_budget_with(&default_owner));
    let engine = engine.with_uncached_centroid_reads(1, 4);
    assert!(selected.shares_budget_with(engine.centroid_page_scratch_budget().unwrap()));
    assert_eq!(
        engine
            .centroid_page_scratch_budget()
            .unwrap()
            .capacity_bytes(),
        4096
    );
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_centroid_page_scratch_bytes",
            "capacity_bytes"
        ),
        4096
    );

    let engine = engine.with_checkpoint_cache(0);
    assert!(engine.centroid_page_scratch_budget().is_none());
    // A cacheless call is still a no-op: it neither constructs the requested
    // capacity nor clears the previously selected owner.
    let engine = engine.with_centroid_page_scratch_budget(8192).unwrap();
    assert!(engine.centroid_page_scratch_budget().is_none());
    assert_eq!(
        encoded_gauge(
            &metrics,
            "s3search_centroid_page_scratch_bytes",
            "capacity_bytes"
        ),
        4096
    );

    let engine = engine.with_checkpoint_cache(1024 * 1024);
    let rebuilt = engine.centroid_page_scratch_budget().unwrap();
    assert!(selected.shares_budget_with(rebuilt));
    assert_eq!(rebuilt.capacity_bytes(), 4096);
    assert_eq!(rebuilt.reserved_bytes(), 0);
    for (kind, expected) in [("capacity_bytes", 4096), ("reserved_bytes", 0)] {
        assert_eq!(
            encoded_gauge(&metrics, "s3search_centroid_page_scratch_bytes", kind),
            expected
        );
    }
}
