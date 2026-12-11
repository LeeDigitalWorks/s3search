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

fn compact_reservation(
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

fn encoded(metrics: &Metrics) -> String {
    String::from_utf8(metrics.encode_for_test().unwrap()).unwrap()
}

fn gauge(metrics: &Metrics, family: &str, kind: &str) -> i64 {
    encoded(metrics)
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{family}{{kind=\"{kind}\"}} ")))
        .unwrap()
        .parse()
        .unwrap()
}

fn replace_gauge(metrics: &str, family: &str, kind: &str, from: i64, to: i64) -> String {
    let old = format!("{family}{{kind=\"{kind}\"}} {from}\n");
    assert_eq!(metrics.matches(&old).count(), 1, "expected {old:?}");
    metrics.replacen(&old, &format!("{family}{{kind=\"{kind}\"}} {to}\n"), 1)
}

fn compact_events(metrics: &Metrics, outcome: &str) -> u64 {
    encoded(metrics)
        .lines()
        .find_map(|line| {
            line.strip_prefix(&format!(
                "s3search_compact_workspace_reservations_total{{outcome=\"{outcome}\"}} "
            ))
        })
        .unwrap_or("0")
        .parse()
        .unwrap()
}

fn assert_shared_cache(
    engine: &Engine,
    metrics: &Metrics,
    owner: &query::snapshot::SharedAnnQueryWorkspaceBudget,
) {
    assert!(
        engine
            .ann_query_workspace_budget()
            .unwrap()
            .shares_with(owner)
    );
    let compact = engine.compact_workspace_budget();
    assert!(compact.has_shared_budget());
    assert!(compact.shares_ann_query_workspace_budget(owner));
    let scratch = engine.centroid_page_scratch_budget().unwrap();
    assert!(scratch.has_shared_budget());
    assert!(scratch.shares_ann_query_workspace_budget(owner));
    for family in [
        "s3search_compact_workspace_bytes",
        "s3search_centroid_page_scratch_bytes",
    ] {
        assert_eq!(gauge(metrics, family, "capacity_bytes"), 0);
    }
    assert_eq!(
        gauge(
            metrics,
            "s3search_ann_query_workspace_bytes",
            "capacity_bytes"
        ),
        owner.capacity_bytes() as i64
    );
}

#[test]
fn live_compact_fences_shared_replacement_and_preserves_old_attribution() {
    for initial_shared in [false, true] {
        let metrics = Arc::new(Metrics::default());
        let mut engine = memory_engine(metrics.clone()).with_checkpoint_cache(1024 * 1024);
        if initial_shared {
            engine = engine
                .with_shared_ann_query_workspace_budget(64 * 1024)
                .unwrap();
        }
        let old_compact = engine.compact_workspace_budget().clone();
        let held = compact_reservation(&old_compact);
        let charge = old_compact.reserved_bytes();
        assert!(charge > 0);
        let old_owner = engine.ann_query_workspace_budget().cloned();
        if let Some(owner) = &old_owner {
            assert_eq!(owner.reserved_bytes(), charge);
            assert!(old_compact.shares_ann_query_workspace_budget(owner));
        } else {
            assert!(!old_compact.has_shared_budget());
        }
        let before = encoded(&metrics);
        let error = match engine.with_shared_ann_query_workspace_budget(128 * 1024) {
            Err(error) => error,
            Ok(_) => panic!("a live compact reservation must fence replacement"),
        };
        assert!(matches!(
            error,
            Error::Invalid(message) if message == "ANN query workspace budget replacement has live reservations"
        ));
        // The error consumes Engine and its cache, not this external guard.
        assert_eq!(old_compact.reserved_bytes(), charge);
        assert_eq!(compact_events(&metrics, "admitted"), 1);
        assert_eq!(compact_events(&metrics, "rejected"), 0);
        assert_eq!(encoded(&metrics), before);
        drop(held);
        assert_eq!(old_compact.reserved_bytes(), 0);
        let expected = replace_gauge(
            &before,
            "s3search_compact_workspace_bytes",
            "reserved_bytes",
            charge as i64,
            0,
        );
        let expected = if let Some(owner) = &old_owner {
            assert_eq!(owner.reserved_bytes(), 0);
            assert_eq!(owner.capacity_bytes(), 64 * 1024);
            replace_gauge(
                &expected,
                "s3search_ann_query_workspace_bytes",
                "reserved_bytes",
                charge as i64,
                0,
            )
        } else {
            expected
        };
        assert_eq!(encoded(&metrics), expected);
        assert_eq!(
            gauge(
                &metrics,
                "s3search_centroid_page_scratch_bytes",
                "reserved_bytes"
            ),
            0
        );
    }
}

#[test]
fn shared_partial_replacement_precedes_legacy_and_cacheless_behavior() {
    for with_cache in [false, true] {
        for replace_compact in [false, true] {
            let metrics = Arc::new(Metrics::default());
            let mut engine = memory_engine(metrics.clone())
                .with_shared_ann_query_workspace_budget(4096)
                .unwrap();
            if with_cache {
                engine = engine.with_checkpoint_cache(1024 * 1024);
            } else {
                assert!(engine.centroid_page_scratch_budget().is_none());
            }
            let compact = engine.compact_workspace_budget().clone();
            let held = compact_reservation(&compact);
            let charge = compact.reserved_bytes();
            assert!(charge > 0);
            let before = encoded(&metrics);
            let result = if replace_compact {
                engine.with_compact_workspace_budget(u64::MAX)
            } else {
                engine.with_centroid_page_scratch_budget(usize::MAX)
            };
            let error = match result {
                Err(error) => error,
                Ok(_) => panic!("shared partial replacement must require coordination"),
            };
            assert!(matches!(
                error,
                Error::Invalid(message) if message == "shared ANN query workspace budgets must replace compact workspace and centroid-page scratch owners together"
            ));
            // Mode rejection precedes both legacy occupancy and invalid capacity.
            // It also precedes the independent cacheless scratch no-op.
            assert_eq!(compact.reserved_bytes(), charge);
            assert_eq!(encoded(&metrics), before);
            drop(held);
            assert_eq!(compact.reserved_bytes(), 0);
        }
    }
}

#[test]
fn shared_owner_survives_cache_reconstruction_and_drained_replacement() {
    let metrics = Arc::new(Metrics::default());
    let mut engine = memory_engine(metrics.clone())
        .with_shared_ann_query_workspace_budget(64 * 1024)
        .unwrap();
    assert!(engine.centroid_page_scratch_budget().is_none());
    let owner = engine.ann_query_workspace_budget().unwrap().clone();
    let compact = engine.compact_workspace_budget().clone();
    let held = compact_reservation(&compact);
    let charge = owner.reserved_bytes();
    assert!(charge > 0);
    for cache in [1024 * 1024, 0, 1024 * 1024] {
        engine = engine.with_checkpoint_cache(cache);
        if cache == 0 {
            assert!(engine.centroid_page_scratch_budget().is_none());
        } else {
            assert_shared_cache(&engine, &metrics, &owner);
        }
        assert_eq!(owner.reserved_bytes(), charge);
    }
    let engine = engine.with_uncached_centroid_reads(1, 4);
    assert_shared_cache(&engine, &metrics, &owner);
    assert_eq!(owner.reserved_bytes(), charge);
    let engine = engine.with_checkpoint_cache(0);
    assert_eq!(owner.reserved_bytes(), charge);
    let mut engine = engine.with_checkpoint_cache(1024 * 1024);
    assert_shared_cache(&engine, &metrics, &owner);
    assert_eq!(
        gauge(
            &metrics,
            "s3search_compact_workspace_bytes",
            "reserved_bytes"
        ),
        charge as i64
    );
    assert_eq!(
        gauge(
            &metrics,
            "s3search_centroid_page_scratch_bytes",
            "reserved_bytes"
        ),
        0
    );

    drop(held);
    assert_eq!(owner.reserved_bytes(), 0);
    engine = engine.with_checkpoint_cache(0);
    let before = encoded(&metrics);
    let engine = engine
        .with_shared_ann_query_workspace_budget(128 * 1024)
        .unwrap();
    assert!(engine.centroid_page_scratch_budget().is_none());
    let replacement = engine.ann_query_workspace_budget().unwrap().clone();
    assert!(!owner.shares_with(&replacement));
    assert_eq!(owner.capacity_bytes(), 64 * 1024);
    assert_eq!(replacement.reserved_bytes(), 0);
    let expected = replace_gauge(
        &before,
        "s3search_ann_query_workspace_bytes",
        "capacity_bytes",
        64 * 1024,
        128 * 1024,
    );
    assert_eq!(encoded(&metrics), expected);
    assert_eq!(compact_events(&metrics, "admitted"), 1);
    assert_eq!(compact_events(&metrics, "rejected"), 0);

    // Selecting without a cache retains the scratch side for a later cache.
    let engine = engine.with_checkpoint_cache(1024 * 1024);
    assert_shared_cache(&engine, &metrics, &replacement);
}

#[test]
fn invalid_shared_capacity_preserves_idle_metrics() {
    for candidate in [
        0,
        query::snapshot::MAX_ANN_QUERY_WORKSPACE_BYTES + 1,
        usize::MAX,
    ] {
        let metrics = Arc::new(Metrics::default());
        let engine = memory_engine(metrics.clone()).with_checkpoint_cache(1024 * 1024);
        let before = encoded(&metrics);
        let error = match engine.with_shared_ann_query_workspace_budget(candidate) {
            Err(error) => error,
            Ok(_) => panic!("invalid shared capacity must fail"),
        };
        assert!(matches!(
            error,
            Error::Invalid(message) if message == "ANN query workspace budget must be 1 byte..4 GiB"
        ));
        assert_eq!(encoded(&metrics), before);
        assert_eq!(
            gauge(
                &metrics,
                "s3search_ann_query_workspace_bytes",
                "capacity_bytes"
            ),
            0
        );
    }
}
