use super::*;
use crate::{
    api::group_commit::DEFAULT_QUEUE_GROUP_BYTES,
    config::server::flag_or_default,
    metadata::Metadata,
    model::{FORMAT_VERSION, IndexId, IndexSchema, Metric},
};
use object_store::memory::InMemory;

#[test]
fn backlog_policy_preserves_the_queue_budget_and_selects_zero_fill() {
    let backlog = Duration::ZERO;
    let opportunistic = Duration::from_millis(350);
    assert_eq!(queue_collection_fill(None, 0, 0).unwrap(), backlog);
    assert_eq!(queue_collection_fill(None, 1400, 0).unwrap(), backlog);
    assert_eq!(
        queue_collection_fill(None, 1400, 350).unwrap(),
        opportunistic
    );
    for (name, fill_ms, expected) in [
        ("backlog", 0, backlog),
        ("opportunistic", 350, opportunistic),
    ] {
        assert_eq!(
            queue_collection_fill(Some(name), 1400, fill_ms).unwrap(),
            expected
        );
    }
    for (name, wait_ms, fill_ms) in [
        ("backlog", 0, 0),
        ("fixed", 1400, 0),
        ("backlog", 1400, 25),
        ("opportunistic", 1400, 0),
        ("other", 1400, 0),
    ] {
        assert!(queue_collection_fill(Some(name), wait_ms, fill_ms).is_err());
    }
}

#[tokio::test]
async fn directory_maintenance_serves_quiet_tenant_while_hot_tenant_is_blocked() {
    let permits = Arc::new(Semaphore::new(0));
    let (started, mut starts) = tokio::sync::mpsc::unbounded_channel();
    let work = tokio::spawn(directory_work_window(vec!["hot", "quiet", "next"], {
        let permits = permits.clone();
        move |tenant| {
            let started = started.clone();
            let permits = permits.clone();
            async move {
                started.send(tenant).unwrap();
                permits.acquire_owned().await.unwrap().forget();
            }
        }
    }));
    let mut first_two = tokio::time::timeout(Duration::from_secs(1), async {
        [starts.recv().await.unwrap(), starts.recv().await.unwrap()]
    })
    .await
    .unwrap();
    first_two.sort_unstable();
    assert_eq!(first_two, ["hot", "quiet"]);
    assert!(starts.try_recv().is_err());
    permits.add_permits(3);
    work.await.unwrap();
    assert_eq!(starts.recv().await, Some("next"));
}

#[test]
fn production_raw_read_policy_is_explicit_shared_and_reported() {
    let original = s3v_objstore::ImmutableIoBudget::default();
    let shared = original.clone().with_raw_read_sharing(true);
    assert!(!original.includes_raw_reads());
    assert!(shared.includes_raw_reads());
    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let standalone = ObjectStoreBlob::new(backend.clone());
    assert!(!standalone.io_budget().includes_raw_reads());
    assert!(!standalone.for_inventory().io_budget().includes_raw_reads());
    let store = ObjectStoreBlob::new(backend).with_shared_io_budget(&shared);
    assert!(store.io_budget().includes_raw_reads());
    let inventory = store.for_inventory();
    assert!(inventory.io_budget().includes_raw_reads());
    assert!(inventory.shares_io_budget(&shared));

    for (budget, expected) in [(&original, 0), (&shared, 1)] {
        let metrics = Metrics::default();
        metrics.register_immutable_io_budget(budget).unwrap();
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(&format!(
            "s3search_immutable_io_raw_read_sharing {expected}\n"
        )));
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("s3search_immutable_io_permits{"))
                .count(),
            4
        );
    }
}

#[test]
fn serving_policy_accepts_only_qualification_overrides() {
    for (value, expected) in [
        (None, FilteredQueryRoute::AnnFirst),
        (Some("ann_first"), FilteredQueryRoute::AnnFirst),
        (Some("planner"), FilteredQueryRoute::Planner),
    ] {
        assert_eq!(filtered_query_route_from(value).unwrap(), expected);
    }
    for value in ["exact", "ann", "unknown"] {
        assert!(matches!(
            filtered_query_route_from(Some(value)),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn production_protocol_parser_rejects_legacy_and_invalid_values() {
    let setting = "S3SEARCH_COMMIT_PROTOCOL";
    for value in [None, Some("slot-serial")] {
        slot_protocol_from(setting, value).unwrap();
    }
    for value in [
        Some("head"),
        Some(""),
        Some("auto"),
        Some("slots"),
        Some("HEAD"),
    ] {
        assert!(matches!(
            slot_protocol_from(setting, value),
            Err(Error::Invalid(_))
        ));
    }
}

async fn development_profile(cpu: Option<Arc<Semaphore>>) -> KeyProfile {
    let profile = KeyProfile::from_json_with_cpu(
        &serde_json::to_vec(&serde_json::json!({
            "format_version": 1,
            "provider": "development",
            "allow_development_keys": true,
            "tenants": [{
                "tenant": "tenant",
                "current_key_id": "key1",
                "keys": [{"key_id": "key1", "key_hex": "01".repeat(32)}]
            }]
        }))
        .unwrap(),
        cpu,
        Duration::ZERO,
        crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
    )
    .await
    .unwrap();
    profile.validate_tenants(["tenant".into()]).unwrap();
    profile
}

#[tokio::test]
async fn production_cpu_owner_is_shared_with_profile_and_engine() {
    let cpu = Arc::new(Semaphore::new(2));
    let profile = development_profile(Some(cpu.clone())).await;
    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        native_metadata(
            backend.clone(),
            "cpu_budget",
            Some(profile.codec.clone()),
            &ConditionalOperationBudget::default(),
        )
        .unwrap(),
    );
    let store = Arc::new(ObjectStoreBlob::new(backend).with_encryption(profile.codec.clone()));
    let engine = configured_engine(
        metadata,
        store,
        Arc::new(Metrics::default()),
        true,
        cpu.clone(),
        2,
    )
    .unwrap();
    assert!(Arc::ptr_eq(profile.codec.cpu_owner(), &cpu));
    assert!(Arc::ptr_eq(engine.cpu_owner(), &cpu));
    assert_eq!(engine.cpu_owner().available_permits(), 2);
    assert_eq!(
        engine.checkpoint_page_budget().capacity_bytes(),
        crate::checkpoint::DEFAULT_PAGE_BUDGET_BYTES
    );
    assert_eq!(
        engine.centroid_training_budget().capacity_bytes(),
        crate::checkpoint::DEFAULT_TRAINING_BUDGET_BYTES
    );
    assert_eq!(
        engine.decoded_wal_batch_budget().capacity_bytes(),
        crate::query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES
    );
    assert!(engine.shared_decoded_value_budget().is_none());
    assert_eq!(
        engine.compact_workspace_budget().capacity_bytes(),
        crate::query::snapshot::DEFAULT_COMPACT_WORKSPACE_BYTES
    );
    let scratch = engine
        .centroid_page_scratch_budget()
        .expect("protected ANN has one query-scratch owner");
    assert_eq!(
        scratch.capacity_bytes(),
        crate::query::snapshot::DEFAULT_CENTROID_PAGE_SCRATCH_BYTES
    );
    assert_eq!(scratch.reserved_bytes(), 0);
    let decoded = engine
        .decoded_centroid_page_budget()
        .expect("protected ANN has one decoded-page owner");
    assert_eq!(
        decoded.capacity_bytes(),
        crate::query::snapshot::DEFAULT_DECODED_CENTROID_PAGE_BYTES
    );
    assert_eq!(decoded.reserved_bytes(), 0);
    assert!(
        decoded.shares_budget_with(
            engine
                .decoded_centroid_page_budget()
                .expect("the configured owner remains on the cache")
        )
    );
}

#[tokio::test]
async fn production_disk_cache_limits_attach_storage_metrics_and_owned_files() {
    let profile = development_profile(None).await;
    let metrics = Arc::new(Metrics::default());
    let root = tempfile::tempdir().unwrap();
    let limits = checkpoint_disk_cache_limits(2, 16);
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new()))
        .with_encryption(profile.codec)
        .with_metrics(metrics.clone())
        .with_checkpoint_disk_cache_limits(root.path(), limits)
        .unwrap();
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    assert!(text.contains(&format!(
        "s3search_checkpoint_disk_cache{{kind=\"capacity_bytes\"}} {}\n",
        2 * 1024 * 1024
    )));
    assert!(text.contains(&format!(
        "s3search_checkpoint_disk_cache{{kind=\"reserve_bytes\"}} {}\n",
        16 * 1024 * 1024
    )));
    assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"entries\"} 0\n"));
    assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"charged_bytes\"} 0\n"));
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    drop(store);
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);

    assert!(matches!(
        ObjectStoreBlob::new(Arc::new(InMemory::new()))
            .with_encryption(development_profile(None).await.codec)
            .with_checkpoint_disk_cache_limits(root.path(), checkpoint_disk_cache_limits(0, 0)),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn production_immutable_io_owner_is_shared_with_slot_root_and_claims() {
    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let immutable_io = s3v_objstore::ImmutableIoBudget::default();
    assert_eq!(immutable_io.capacity(), (8, 16));
    assert!(!immutable_io.includes_raw_reads());
    let metrics = crate::metrics::Metrics::default();
    metrics.register_immutable_io_budget(&immutable_io).unwrap();
    let startup = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for (kind, value) in [
        ("active_capacity", 8),
        ("active_in_use", 0),
        ("pending_capacity", 16),
        ("pending_in_use", 0),
    ] {
        assert!(startup.contains(&format!(
            "s3search_immutable_io_permits{{kind=\"{kind}\"}} {value}\n"
        )));
    }
    for outcome in ["acquired", "deadline", "cancelled", "closed"] {
        assert!(startup.contains(&format!(
            "s3search_immutable_io_active_wait_duration_seconds_count{{outcome=\"{outcome}\"}} 0\n"
        )));
    }
    assert_eq!(
        startup
            .lines()
            .filter(|line| line
                .starts_with("s3search_immutable_io_active_wait_duration_seconds_count{"))
            .count(),
        4
    );
    let store = ObjectStoreBlob::new(backend.clone()).with_shared_io_budget(&immutable_io);
    let metadata = native_metadata(
        backend.clone(),
        "shared_immutable_io",
        None,
        &ConditionalOperationBudget::default(),
    )
    .unwrap()
    .with_shared_immutable_io_budget(&immutable_io);
    assert!(metadata.shares_slot_io_budget_with_store(&store));
    assert!(metadata.shares_cleanup_io_budget(&immutable_io));
    assert!(store.shares_io_budget(&immutable_io));
    let inventory_store =
        s3v_objstore::ObjectStoreBlob::new(backend.clone()).with_shared_io_budget(&immutable_io);
    assert!(
        inventory_store
            .for_inventory()
            .shares_io_budget(&immutable_io)
    );
    assert!(store.shares_io_budget(&store.io_budget()));

    let independent = ObjectStoreBlob::new(backend.clone());
    assert!(!independent.shares_io_budget(&immutable_io));
    let standalone = native_metadata(
        backend,
        "standalone_immutable_io",
        None,
        &ConditionalOperationBudget::default(),
    )
    .unwrap();
    assert!(!standalone.shares_slot_io_budget_with_store(&independent));
    assert!(!standalone.shares_cleanup_io_budget(&immutable_io));
}

#[tokio::test]
async fn native_serving_queries_leave_pin_metrics_to_explicit_reader_pins() {
    use crate::model::PinKind;

    let backend = Arc::new(InMemory::new());
    let metrics = Arc::new(Metrics::default());
    let metadata = Arc::new(
        native_metadata(
            backend.clone(),
            "pin_metrics",
            None,
            &ConditionalOperationBudget::default(),
        )
        .unwrap()
        .with_reader_pin_observer(metrics.clone()),
    );
    let engine = Engine::with_metrics(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(backend)),
        metrics.clone(),
    );
    let id = IndexId {
        tenant: "metric-tenant".into(),
        index: "metric-index".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(
            &principal,
            &id,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let result = engine
        .search(&principal, &id, &[0.0, 0.0], 1, None)
        .await
        .unwrap();
    assert!(result.hits.is_empty());

    let ttl = Duration::from_secs(120);
    let reader = metadata
        .acquire_pin(&id, &uuid::Uuid::new_v4().to_string(), PinKind::Reader, ttl)
        .await
        .unwrap();
    let renewed = metadata.renew_pin(&reader.token, ttl).await.unwrap();
    metadata.release_pin(&renewed).await.unwrap();
    let checkpoint = metadata
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            ttl,
        )
        .await
        .unwrap();
    metadata.release_pin(&checkpoint.token).await.unwrap();

    let scrape = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    let counts: Vec<_> = scrape
        .lines()
        .filter(|line| line.starts_with("s3search_reader_pin_phase_duration_seconds_count{"))
        .collect();
    assert_eq!(counts.len(), 6);
    for (operation, count) in [("acquire", 1), ("release", 1), ("renew", 1)] {
        for phase in ["publication_lock_wait", "root_update"] {
            let expected = format!(
                "s3search_reader_pin_phase_duration_seconds_count{{operation=\"{operation}\",phase=\"{phase}\"}} {count}"
            );
            assert!(counts.contains(&expected.as_str()), "{expected}");
        }
    }
}

#[test]
fn production_coordination_owner_is_shared_across_catalog_and_metadata() {
    let operations = Arc::new(Semaphore::new(CONDITIONAL_OPERATION_PERMITS));
    let budget = ConditionalOperationBudget::from_shared_operations(operations.clone());
    let metrics = Arc::new(Metrics::default());
    metrics
        .register_observed_conditional_operation_budget(&budget, CONDITIONAL_OPERATION_PERMITS)
        .unwrap();
    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata =
        Arc::new(native_metadata(backend.clone(), "shared_coordination", None, &budget).unwrap());
    assert!(Arc::ptr_eq(
        &metadata.coordination_operation_budget(),
        &operations
    ));
    assert!(metadata.conditional_budget().shares_with(&budget));
    let catalog = ObjectCatalog::new(backend, "shared_coordination", None, metadata)
        .unwrap()
        .with_shared_conditional_budget(&budget);
    assert!(Arc::ptr_eq(
        &catalog.coordination_operation_budget(),
        &operations
    ));
    assert!(catalog.conditional_budget().shares_with(&budget));
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for kind in ["capacity", "in_use"] {
        let expected = if kind == "capacity" { 64 } else { 0 };
        assert!(text.contains(&format!(
            "s3search_conditional_operation_permits{{kind=\"{kind}\"}} {expected}\n"
        )));
    }
    assert_eq!(
        text.lines()
            .filter(|line| line.starts_with("s3search_conditional_operation_permits{"))
            .count(),
        2
    );
    for operation in ["read", "write"] {
        for reason in ["capacity", "closed"] {
            assert!(text.contains(&format!(
                "s3search_conditional_operation_admission_rejections_total{{operation=\"{operation}\",reason=\"{reason}\"}} 0\n"
            )));
        }
    }
    assert_eq!(
        text.lines()
            .filter(|line| line
                .starts_with("s3search_conditional_operation_admission_rejections_total{"))
            .count(),
        4
    );
}

#[test]
fn decoded_value_configuration_is_optional_and_bounded() {
    use std::collections::BTreeMap;

    let configure = |value: Option<&str>| -> Result<Option<usize>> {
        let mut env = BTreeMap::new();
        if let Some(raw) = value {
            env.insert(
                "S3SEARCH_DECODED_VALUE_MEMORY_MIB".to_owned(),
                raw.to_owned(),
            );
        }
        let cfg = crate::config::server::ServerConfig::default();
        ConfigResolver::new(Some(&cfg), &env).optional_usize_in(
            "S3SEARCH_DECODED_VALUE_MEMORY_MIB",
            1..=(crate::query::snapshot::MAX_DECODED_VALUE_BYTES / 1024 / 1024),
            cfg.memory.decoded_value_mib,
        )
    };
    assert_eq!(configure(None).unwrap(), None);
    assert_eq!(configure(Some("1")).unwrap(), Some(1));
    assert_eq!(configure(Some("4096")).unwrap(), Some(4096));
    for value in ["", "0", "4097", "invalid", "18446744073709551616"] {
        assert!(matches!(
            configure(Some(value)),
            Err(Error::Invalid(message)) if message == "S3SEARCH_DECODED_VALUE_MEMORY_MIB must be 1..=4096"
        ));
    }
}

async fn decoded_value_test_engine(
    shared_mib: Option<usize>,
    protected: bool,
) -> (Engine, Arc<Metrics>) {
    query_workspace_test_engine_with_values(shared_mib, None, protected).await
}

async fn query_workspace_test_engine_with_values(
    shared_mib: Option<usize>,
    shared_ann_mib: Option<usize>,
    protected: bool,
) -> (Engine, Arc<Metrics>) {
    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        native_metadata(
            backend.clone(),
            "shared_decoded_values",
            None,
            &ConditionalOperationBudget::default(),
        )
        .unwrap(),
    );
    let store = Arc::new(ObjectStoreBlob::new(backend));
    let metrics = Arc::new(Metrics::default());
    let engine = configured_engine_with_decoded_values(
        metadata,
        store,
        metrics.clone(),
        protected,
        Arc::new(Semaphore::new(2)),
        2,
        shared_mib,
        shared_ann_mib,
    )
    .unwrap();
    (engine, metrics)
}

fn assert_shared_value_owner(
    engine: &Engine,
    metrics: &Metrics,
    expected: usize,
) -> Arc<crate::query::snapshot::SharedDecodedValueBudget> {
    let owner = engine.shared_decoded_value_budget().unwrap().clone();
    assert_eq!(owner.capacity_bytes(), expected);
    assert_eq!(owner.reserved_bytes(), 0);
    let wal = engine.decoded_wal_batch_budget();
    assert!(wal.has_shared_budget());
    assert!(wal.shares_decoded_value_budget(&owner));
    let page = engine.decoded_centroid_page_budget().unwrap();
    assert!(page.has_shared_budget());
    assert!(page.shares_decoded_value_budget(&owner));
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for (kind, value) in [("capacity_bytes", expected), ("reserved_bytes", 0)] {
        assert!(text.contains(&format!(
            "s3search_decoded_value_bytes{{kind=\"{kind}\"}} {value}\n"
        )));
    }
    for family in [
        "s3search_decoded_wal_batch_bytes",
        "s3search_decoded_centroid_page_bytes",
    ] {
        assert!(text.contains(&format!("{family}{{kind=\"capacity_bytes\"}} 0\n")));
    }
    owner
}

#[test]
fn ann_query_workspace_configuration_is_optional_and_bounded() {
    use std::collections::BTreeMap;

    let configure = |value: Option<&str>| -> Result<Option<usize>> {
        let mut env = BTreeMap::new();
        if let Some(raw) = value {
            env.insert(
                "S3SEARCH_ANN_QUERY_WORKSPACE_MEMORY_MIB".to_owned(),
                raw.to_owned(),
            );
        }
        let cfg = crate::config::server::ServerConfig::default();
        ConfigResolver::new(Some(&cfg), &env).optional_usize_in(
            "S3SEARCH_ANN_QUERY_WORKSPACE_MEMORY_MIB",
            1..=(crate::query::snapshot::MAX_ANN_QUERY_WORKSPACE_BYTES / 1024 / 1024),
            cfg.memory.ann_query_workspace_mib,
        )
    };
    assert_eq!(configure(None).unwrap(), None);
    assert_eq!(configure(Some("1")).unwrap(), Some(1));
    assert_eq!(configure(Some("4096")).unwrap(), Some(4096));
    for value in ["", "0", "-1", "4097", "invalid", "18446744073709551616"] {
        assert!(matches!(
            configure(Some(value)),
            Err(Error::Invalid(message)) if message == "S3SEARCH_ANN_QUERY_WORKSPACE_MEMORY_MIB must be 1..=4096"
        ));
    }
}

fn ann_query_workspace_gauge(metrics: &Metrics, kind: &str) -> usize {
    String::from_utf8(metrics.encode_for_test().unwrap())
        .unwrap()
        .lines()
        .find_map(|line| {
            line.strip_prefix(&format!(
                "s3search_ann_query_workspace_bytes{{kind=\"{kind}\"}} "
            ))
        })
        .unwrap()
        .parse()
        .unwrap()
}

fn assert_ann_query_workspace_owner(
    engine: &Engine,
    metrics: &Metrics,
    expected: usize,
) -> Arc<crate::query::snapshot::SharedAnnQueryWorkspaceBudget> {
    let owner = engine.ann_query_workspace_budget().unwrap().clone();
    assert_eq!(owner.capacity_bytes(), expected);
    assert_eq!(owner.reserved_bytes(), 0);
    let compact = engine.compact_workspace_budget();
    assert!(compact.has_shared_budget());
    assert!(compact.shares_ann_query_workspace_budget(&owner));
    let scratch = engine.centroid_page_scratch_budget().unwrap();
    assert!(scratch.has_shared_budget());
    assert!(scratch.shares_ann_query_workspace_budget(&owner));
    for family in [
        "s3search_compact_workspace_bytes",
        "s3search_centroid_page_scratch_bytes",
    ] {
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(&format!("{family}{{kind=\"capacity_bytes\"}} 0\n")));
    }
    assert_eq!(
        ann_query_workspace_gauge(metrics, "capacity_bytes"),
        expected
    );
    assert_eq!(ann_query_workspace_gauge(metrics, "reserved_bytes"), 0);
    owner
}

#[tokio::test]
async fn ann_query_workspace_selection_is_explicit_and_coordinated() {
    let (defaults, default_metrics) =
        query_workspace_test_engine_with_values(None, None, false).await;
    assert!(defaults.ann_query_workspace_budget().is_none());
    assert!(!defaults.compact_workspace_budget().has_shared_budget());
    assert!(
        !defaults
            .centroid_page_scratch_budget()
            .unwrap()
            .has_shared_budget()
    );
    assert_eq!(
        defaults.compact_workspace_budget().capacity_bytes(),
        crate::query::snapshot::DEFAULT_COMPACT_WORKSPACE_BYTES
    );
    assert_eq!(
        defaults
            .centroid_page_scratch_budget()
            .unwrap()
            .capacity_bytes(),
        crate::query::snapshot::DEFAULT_CENTROID_PAGE_SCRATCH_BYTES
    );
    assert_eq!(
        ann_query_workspace_gauge(&default_metrics, "capacity_bytes"),
        0
    );
    assert_eq!(
        ann_query_workspace_gauge(&default_metrics, "reserved_bytes"),
        0
    );

    for protected in [false, true] {
        let (engine, metrics) =
            query_workspace_test_engine_with_values(None, Some(1), protected).await;
        assert_ann_query_workspace_owner(&engine, &metrics, 1024 * 1024);
        assert!(engine.shared_decoded_value_budget().is_none());
    }

    let (engine, metrics) = query_workspace_test_engine_with_values(Some(1), Some(2), true).await;
    let decoded = assert_shared_value_owner(&engine, &metrics, 1024 * 1024);
    let workspace = assert_ann_query_workspace_owner(&engine, &metrics, 2 * 1024 * 1024);
    assert_eq!(decoded.reserved_bytes(), 0);
    assert_eq!(workspace.reserved_bytes(), 0);
}

#[tokio::test]
async fn packaged_verified_wal_reuse_respects_cache_mode_and_opt_out() {
    for protected in [false, true] {
        assert!(verified_wal_reuse_enabled(Some("2"), protected).is_err());
        assert!(verified_wal_reuse_enabled(Some("true"), protected).is_err());
    }
    for (protected, probes, bytes, mode, reserved) in [
        (true, 13, 128 << 20, Some("cached"), 0),
        (true, 13, 128 << 20, Some("1"), 128 << 10),
        (true, 0, 128 << 20, Some("1"), 128 << 10),
        (true, 13, 128 << 20, Some("0"), 0),
        (true, 13, 128 << 20, None, 0),
        (true, 13, 0, Some("1"), 0),
        (false, 13, 2 << 20, Some("cached"), 128 << 10),
        (false, 13, 2 << 20, Some("1"), 128 << 10),
        (false, 13, 2 << 20, Some("0"), 0),
        (false, 13, 2 << 20, None, 0),
        (false, 13, 0, Some("cached"), 0),
    ] {
        let enabled = verified_wal_reuse_enabled(mode, !protected).unwrap();
        let (engine, _) = decoded_value_test_engine(Some(2), protected).await;
        let engine =
            configure_serving_reader_cache(engine, protected, probes, false, enabled, bytes)
                .unwrap();
        assert_eq!(
            engine.verified_wal_decode_directory_usage(),
            (0, 0, reserved)
        );
        assert_eq!(engine.decoded_wal_batch_budget().capacity_bytes(), 2 << 20);
        assert_eq!(engine.decoded_wal_batch_budget().reserved_bytes(), 0);
    }
}

#[tokio::test]
async fn protected_ram_cache_defaults_on_and_supports_strict_uncached_opt_out() {
    use crate::model::{Document, Mutation};

    let make_engine = |namespace: &str, tenant: &str| {
        let namespace = namespace.to_owned();
        let tenant = tenant.to_owned();
        async move {
            let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let metadata = Arc::new(
                native_metadata(
                    backend.clone(),
                    &namespace,
                    None,
                    &ConditionalOperationBudget::default(),
                )
                .unwrap(),
            );
            metadata.verify_slot_namespace(&tenant).await.unwrap();
            let store = Arc::new(ObjectStoreBlob::new(backend));
            let metrics = Arc::new(Metrics::default());
            configured_engine_with_decoded_values(
                metadata,
                store,
                metrics,
                true,
                Arc::new(Semaphore::new(2)),
                2,
                Some(2),
                None,
            )
            .unwrap()
        }
    };

    // Option B default (protected = true, protected_ram_cache = true) enables bounded
    // RAM caching, incremental ANN replay caching, S3SEARCH_VERIFIED_WAL_DECODE_REUSE=cached,
    // and S3SEARCH_SHARE_CHECKPOINT_LOADS.
    let reuse_replay = flag_or_default("S3SEARCH_ANN_REPLAY_CACHE", None, true).unwrap();
    assert!(reuse_replay);
    assert!(!flag_or_default("S3SEARCH_ANN_REPLAY_CACHE", Some("0"), true).unwrap());
    let engine = make_engine("opt_b_cached", "tenant-opt-b").await;
    let verified_reuse = verified_wal_reuse_enabled(Some("cached"), true).unwrap();
    assert!(verified_reuse);
    let engine = configure_serving_reader_cache_with_options(
        engine,
        &ReaderCacheOptions {
            protected: true,
            protected_ram_cache: true,
            probes: 13,
            reuse_replay,
            verified_reuse,
            cache_bytes: 128 << 20,
            per_tenant_cache_mib: 0,
            protected_ann_reads: None,
            share_checkpoint_loads: Some("1"),
        },
    )
    .unwrap();
    assert_eq!(
        engine.verified_wal_decode_directory_usage(),
        (0, 0, 256 << 10)
    );

    let id = IndexId {
        tenant: "tenant-opt-b".into(),
        index: "idx".into(),
    };
    let principal = crate::engine::Principal::local("tenant-opt-b".to_owned()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "req-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let mut stage = crate::engine::VectorReadStage::default();
    let (result, records) = engine
        .query_vector_documents(&principal, &id, &[1.0, 0.0], 1, None, &mut stage)
        .await
        .unwrap();
    assert_eq!(result.hits.len(), 1);
    assert!(records.contains_key("k1"));
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "req-2",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k2".into(),
                    vector: vec![0.0, 1.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    for _ in 0..2 {
        let (result, records) = engine
            .query_vector_documents(&principal, &id, &[0.0, 1.0], 1, None, &mut stage)
            .await
            .unwrap();
        assert_eq!(result.hits.len(), 1);
        assert!(records.contains_key("k2"));
    }
    assert!(
        engine.evict_tenant_cache("tenant-opt-b") > 0,
        "Option B must populate resident checkpoint/page cache entries evictable by tenant"
    );
    assert_eq!(engine.evict_tenant_cache("tenant-opt-b"), 0);
    let (result, records) = engine
        .query_vector_documents(&principal, &id, &[0.0, 1.0], 1, None, &mut stage)
        .await
        .unwrap();
    assert_eq!(result.hits.len(), 1);
    assert!(records.contains_key("k2"));

    // Zero checkpoint cache disables the resident cache without calling enable_append_replay.
    let zero_cache_engine = make_engine("opt_b_zero_cache", "tenant-opt-b").await;
    configure_serving_reader_cache_with_options(
        zero_cache_engine,
        &ReaderCacheOptions {
            protected: true,
            protected_ram_cache: true,
            probes: 13,
            reuse_replay: true,
            verified_reuse: false,
            cache_bytes: 0,
            per_tenant_cache_mib: 0,
            protected_ann_reads: None,
            share_checkpoint_loads: Some("1"),
        },
    )
    .unwrap();

    // Strict escape hatch (S3SEARCH_PROTECTED_RAM_CACHE=0) keeps zero resident RAM cache,
    // defaults S3SEARCH_ANN_REPLAY_CACHE=0, and rejects explicit S3SEARCH_ANN_REPLAY_CACHE=1.
    let strict_default_reuse = flag_or_default("S3SEARCH_ANN_REPLAY_CACHE", None, false).unwrap();
    assert!(!strict_default_reuse);
    assert!(flag_or_default("S3SEARCH_ANN_REPLAY_CACHE", Some("1"), false).unwrap());
    assert!(!verified_wal_reuse_enabled(Some("cached"), false).unwrap());
    let (uncached_engine, _) = decoded_value_test_engine(Some(2), true).await;
    assert!(matches!(
        configure_serving_reader_cache_with_options(
            uncached_engine,
            &ReaderCacheOptions {
                protected: true,
                protected_ram_cache: false,
                probes: 13,
                reuse_replay: true,
                verified_reuse: false,
                cache_bytes: 0,
                per_tenant_cache_mib: 0,
                protected_ann_reads: None,
                share_checkpoint_loads: Some("1"),
            },
        ),
        Err(Error::Invalid(message)) if message == "persistent ANN replay caching requires plaintext storage"
    ));

    let uncached_engine = make_engine("opt_b_uncached", "tenant-opt-b").await;
    let uncached_engine = configure_serving_reader_cache_with_options(
        uncached_engine,
        &ReaderCacheOptions {
            protected: true,
            protected_ram_cache: false,
            probes: 13,
            reuse_replay: false,
            verified_reuse: false,
            cache_bytes: 0,
            per_tenant_cache_mib: 0,
            protected_ann_reads: Some("8"),
            share_checkpoint_loads: Some("1"),
        },
    )
    .unwrap();
    assert_eq!(
        uncached_engine.verified_wal_decode_directory_usage(),
        (0, 0, 0)
    );
    uncached_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = uncached_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    uncached_engine
        .apply(
            &principal,
            &id,
            &writer,
            "req-2",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    uncached_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let mut stage = crate::engine::VectorReadStage::default();
    let (result, records) = uncached_engine
        .query_vector_documents(&principal, &id, &[1.0, 0.0], 1, None, &mut stage)
        .await
        .unwrap();
    assert_eq!(result.hits.len(), 1);
    assert!(records.contains_key("k1"));
    assert_eq!(
        uncached_engine.evict_tenant_cache("tenant-opt-b"),
        0,
        "S3SEARCH_PROTECTED_RAM_CACHE=0 must retain zero checkpoint/page cache entries"
    );
}

#[tokio::test]
async fn shared_decoded_owner_is_explicit_and_coordinated() {
    let (engine, metrics) = decoded_value_test_engine(None, false).await;
    assert!(engine.shared_decoded_value_budget().is_none());
    assert_eq!(
        engine.decoded_wal_batch_budget().capacity_bytes(),
        crate::query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES
    );
    assert_eq!(
        engine
            .decoded_centroid_page_budget()
            .unwrap()
            .capacity_bytes(),
        crate::query::snapshot::DEFAULT_DECODED_CENTROID_PAGE_BYTES
    );
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    assert!(text.contains("s3search_decoded_value_bytes{kind=\"capacity_bytes\"} 0\n"));
    assert!(text.contains("s3search_decoded_value_bytes{kind=\"reserved_bytes\"} 0\n"));

    let (engine, metrics) = decoded_value_test_engine(Some(2), true).await;
    let owner = assert_shared_value_owner(&engine, &metrics, 2 * 1024 * 1024);

    let error = match engine.with_decoded_wal_batch_budget(8192) {
        Err(error) => error,
        Ok(_) => panic!("a shared owner must not permit partial WAL replacement"),
    };
    assert!(
        matches!(error, Error::Invalid(message) if message == "shared decoded budgets must replace WAL and centroid-page owners together")
    );
    assert_eq!(owner.reserved_bytes(), 0);

    let (engine, metrics) = decoded_value_test_engine(Some(2), true).await;

    let error = match engine.with_decoded_centroid_page_budget(8192) {
        Err(error) => error,
        Ok(_) => panic!("a shared owner must not permit partial page replacement"),
    };
    assert!(
        matches!(error, Error::Invalid(message) if message == "shared decoded budgets must replace WAL and centroid-page owners together")
    );
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    assert!(text.contains("s3search_decoded_value_bytes{kind=\"capacity_bytes\"} 2097152\n"));
    for family in [
        "s3search_decoded_wal_batch_bytes",
        "s3search_decoded_centroid_page_bytes",
    ] {
        assert!(text.contains(&format!("{family}{{kind=\"capacity_bytes\"}} 0\n")));
    }

    // Replacing a drained configuration is coordinated, including cache
    // construction after selection and the protected no-plaintext-cache path.
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let metrics = Arc::new(Metrics::default());
    let engine = Engine::with_metrics(metadata, blobs, metrics.clone())
        .with_shared_decoded_value_budget(4096)
        .unwrap()
        .with_checkpoint_cache(1024 * 1024);
    let previous = assert_shared_value_owner(&engine, &metrics, 4096);
    let engine = engine.with_uncached_centroid_reads(1, 4);
    assert_shared_value_owner(&engine, &metrics, 4096);
    let engine = engine.with_shared_decoded_value_budget(8192).unwrap();
    let owner = assert_shared_value_owner(&engine, &metrics, 8192);
    assert!(!previous.shares_with(&owner));
}

#[tokio::test]
async fn production_rejects_heads_before_opening_other_indexes_in_the_namespace() {
    use bytes::Bytes;
    use object_store::ObjectStoreExt;
    use s3v_format::layout::{CoordinationKind, coordination_context};

    let backend = Arc::new(InMemory::new());
    let budget = ConditionalOperationBudget::default();
    let namespace = "former_head_namespace";
    let metadata = native_metadata(backend.clone(), namespace, None, &budget).unwrap();
    let tenant = "tenant";
    metadata.verify_slot_namespace(tenant).await.unwrap();

    let original = IndexId {
        tenant: tenant.into(),
        index: "existing".into(),
    };
    let head = coordination_context(namespace, &original, CoordinationKind::Head).unwrap();
    let head = object_store::path::Path::from(head.object_key);
    let payload = Bytes::from_static(b"unsupported head");
    backend.put(&head, payload.clone().into()).await.unwrap();
    assert!(matches!(
        metadata.verify_slot_namespace(tenant).await,
        Err(Error::Invalid(message)) if message.contains("unsupported conditional heads")
    ));
    assert_eq!(
        backend.get(&head).await.unwrap().bytes().await.unwrap(),
        payload
    );

    let fresh = native_metadata(backend.clone(), "fresh_slot_namespace", None, &budget).unwrap();
    fresh.verify_slot_namespace(tenant).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    fresh.create_index(&original, &schema).await.unwrap();
    let writer = fresh.claim_writer(&original, "writer").await.unwrap();

    let reopened = native_metadata(backend, "fresh_slot_namespace", None, &budget).unwrap();
    reopened.verify_slot_namespace(tenant).await.unwrap();
    let next = reopened.claim_writer(&original, "writer").await.unwrap();
    assert!(next.epoch > writer.epoch);
    assert!(
        reopened
            .snapshot(&original)
            .await
            .unwrap()
            .slot_cut
            .is_some()
    );

    assert!(flag_or_default("S3SEARCH_COLLAPSED_DIRECT_WAL", None, true).unwrap());
    assert!(!flag_or_default("S3SEARCH_COLLAPSED_DIRECT_WAL", Some("0"), true).unwrap());
    assert_eq!(
        integer_or_default("S3SEARCH_COLLAPSED_ROLLUP_INTERVAL", None, 1..=64, 16).unwrap(),
        16
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_COLLAPSED_ROLLUP_INTERVAL",
            Some("64".into()),
            1..=64,
            16
        )
        .unwrap(),
        64
    );
    assert!(
        integer_or_default(
            "S3SEARCH_COLLAPSED_ROLLUP_INTERVAL",
            Some("0".into()),
            1..=64,
            16
        )
        .is_err()
    );
    assert!(
        integer_or_default(
            "S3SEARCH_COLLAPSED_ROLLUP_INTERVAL",
            Some("65".into()),
            1..=64,
            16
        )
        .is_err()
    );
    assert_eq!(
        integer_or_default("S3SEARCH_MEMBER_LOCATOR_CONCURRENCY", None, 1..=128, 64).unwrap(),
        64
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_MEMBER_LOCATOR_CONCURRENCY",
            Some("128".into()),
            1..=128,
            64
        )
        .unwrap(),
        128
    );
    assert!(
        integer_or_default(
            "S3SEARCH_MEMBER_LOCATOR_CONCURRENCY",
            Some("0".into()),
            1..=128,
            64
        )
        .is_err()
    );
    assert!(
        integer_or_default(
            "S3SEARCH_MEMBER_LOCATOR_CONCURRENCY",
            Some("129".into()),
            1..=128,
            64
        )
        .is_err()
    );
    assert_eq!(
        integer_or_default("S3SEARCH_RETIREMENT_DELETE_BATCH", None, 1..=64, 16).unwrap(),
        16
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_RETIREMENT_DELETE_BATCH",
            Some("64".into()),
            1..=64,
            16
        )
        .unwrap(),
        64
    );
    assert!(
        integer_or_default(
            "S3SEARCH_RETIREMENT_DELETE_BATCH",
            Some("0".into()),
            1..=64,
            16
        )
        .is_err()
    );
    assert!(
        integer_or_default(
            "S3SEARCH_RETIREMENT_DELETE_BATCH",
            Some("65".into()),
            1..=64,
            16
        )
        .is_err()
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_QUEUE_BYTES",
            Some("1048576".into()),
            1..=MAX_QUEUE_GROUP_BYTES,
            DEFAULT_QUEUE_GROUP_BYTES
        )
        .unwrap(),
        1024 * 1024
    );
    assert!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_QUEUE_BYTES",
            Some("1048577".into()),
            1..=MAX_QUEUE_GROUP_BYTES,
            DEFAULT_QUEUE_GROUP_BYTES
        )
        .is_err()
    );
    for (cpu_tasks, expected) in [
        (1, 128),
        (4, 128),
        (8, 128),
        (16, 128),
        (32, 256),
        (64, 512),
    ] {
        assert_eq!(
            super::default_crypto_operations(cpu_tasks),
            expected,
            "default_crypto_operations({cpu_tasks})"
        );
    }
    assert_eq!(
        integer_or_default(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            None,
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            super::default_crypto_operations(16),
        )
        .unwrap(),
        128
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            Some("512".into()),
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            64,
        )
        .unwrap(),
        512
    );
    assert!(
        integer_or_default(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            Some("0".into()),
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            64,
        )
        .is_err()
    );
    assert!(
        integer_or_default(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            Some("513".into()),
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            64,
        )
        .is_err()
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_MAX_INDEX_WAITERS",
            None,
            1..=Api::MAX_GROUP_COMMIT_INDEX_WAITERS,
            Api::DEFAULT_GROUP_COMMIT_INDEX_WAITERS,
        )
        .unwrap(),
        256
    );
    assert!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_MAX_INDEX_WAITERS",
            Some("1025".into()),
            1..=Api::MAX_GROUP_COMMIT_INDEX_WAITERS,
            Api::DEFAULT_GROUP_COMMIT_INDEX_WAITERS,
        )
        .is_err()
    );
    assert_eq!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_MAX_POD_WRITES",
            None,
            1..=Api::MAX_GROUP_COMMIT_POD_WRITES,
            Api::DEFAULT_GROUP_COMMIT_POD_WRITES,
        )
        .unwrap(),
        256
    );
    assert!(
        integer_or_default(
            "S3SEARCH_GROUP_COMMIT_MAX_POD_WRITES",
            Some("4097".into()),
            1..=Api::MAX_GROUP_COMMIT_POD_WRITES,
            Api::DEFAULT_GROUP_COMMIT_POD_WRITES,
        )
        .is_err()
    );
}

#[test]
fn writer_mtls_and_lease_routing_validate_conflicts_and_defaults() {
    assert!(configured_writer_mtls_from(None, None).unwrap().is_none());
    assert!(configured_writer_mtls_from(Some("/tmp/client.pem".into()), None).is_err());
    assert!(configured_writer_mtls_from(None, Some("/tmp/ca.pem".into())).is_err());

    assert!(lease_routing_enabled(true, 9_000, Some(true)).is_err());
    assert!(lease_routing_enabled(false, 0, Some(true)).is_err());
    assert!(!lease_routing_enabled(true, 9_000, None).unwrap());
    assert!(!lease_routing_enabled(true, 9_000, Some(false)).unwrap());
    assert!(!lease_routing_enabled(false, 0, None).unwrap());
    assert!(!lease_routing_enabled(false, 9_000, Some(false)).unwrap());
    assert!(lease_routing_enabled(false, 9_000, None).unwrap());
    assert!(lease_routing_enabled(false, 9_000, Some(true)).unwrap());
}

#[test]
fn resolve_role_settings_enforces_api_ingest_and_query_invariants() {
    assert_eq!(
        resolve_role_settings(RuntimeRole::Api, None, None, false, 0, false).unwrap(),
        (false, true)
    );
    assert_eq!(
        resolve_role_settings(RuntimeRole::Api, Some(true), None, false, 0, false).unwrap(),
        (true, false)
    );
    assert_eq!(
        resolve_role_settings(RuntimeRole::Ingest, None, None, false, 5_000, true).unwrap(),
        (false, true)
    );
    assert_eq!(
        resolve_role_settings(
            RuntimeRole::Ingest,
            Some(false),
            Some(false),
            false,
            0,
            false
        )
        .unwrap(),
        (false, false)
    );
    assert!(resolve_role_settings(RuntimeRole::Ingest, Some(true), None, false, 0, false).is_err());

    assert_eq!(
        resolve_role_settings(RuntimeRole::Query, None, None, false, 0, false).unwrap(),
        (true, false)
    );
    assert_eq!(
        resolve_role_settings(RuntimeRole::Query, Some(true), Some(false), false, 0, false)
            .unwrap(),
        (true, false)
    );
    assert!(resolve_role_settings(RuntimeRole::Query, Some(false), None, false, 0, false).is_err());
    assert!(resolve_role_settings(RuntimeRole::Query, None, Some(true), false, 0, false).is_err());
    assert!(resolve_role_settings(RuntimeRole::Query, None, None, true, 0, false).is_err());
    assert!(resolve_role_settings(RuntimeRole::Query, None, None, false, 1_000, false).is_err());
    assert!(resolve_role_settings(RuntimeRole::Query, None, None, false, 0, true).is_err());
}

#[test]
fn parse_cli_args_supports_config_validate_config_and_existing_subcommands() {
    use std::{collections::BTreeMap, ffi::OsString, path::PathBuf};

    let os = |items: &[&str]| -> Vec<OsString> { items.iter().map(OsString::from).collect() };
    let empty_env: BTreeMap<String, String> = BTreeMap::new();
    let env_cfg = BTreeMap::from([(
        "S3SEARCH_CONFIG_FILE".to_string(),
        "/etc/s3search/env.json".to_string(),
    )]);

    assert_eq!(
        parse_cli_args(
            &os(&["validate-config", "--config", "config/local.json"]),
            RuntimeRole::Api,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .unwrap(),
        CliAction::ValidateConfig(vec![PathBuf::from("config/local.json")])
    );
    assert_eq!(
        parse_cli_args(
            &os(&["validate-config", "--config=config/production.json"]),
            RuntimeRole::Api,
            RuntimeProtocol::NativeHttp,
            &empty_env,
        )
        .unwrap(),
        CliAction::ValidateConfig(vec![PathBuf::from("config/production.json")])
    );
    assert!(
        parse_cli_args(
            &os(&["validate-config", "--config", "config/local.json"]),
            RuntimeRole::Ingest,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .is_err()
    );
    assert!(
        parse_cli_args(
            &os(&["validate-config", "--config", "config/local.json"]),
            RuntimeRole::Query,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .is_err()
    );
    assert!(
        parse_cli_args(
            &os(&["validate-config"]),
            RuntimeRole::Api,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .is_err()
    );

    assert_eq!(
        parse_cli_args(
            &os(&["--config", "/cli/cfg.json"]),
            RuntimeRole::Query,
            RuntimeProtocol::S3Vectors,
            &env_cfg,
        )
        .unwrap(),
        CliAction::Run {
            config_paths: vec![PathBuf::from("/cli/cfg.json")],
            command: CliCommand::Serve {
                maintain_assigned: false,
            },
        }
    );
    assert_eq!(
        parse_cli_args(
            &os(&["maintain-assigned"]),
            RuntimeRole::Ingest,
            RuntimeProtocol::S3Vectors,
            &env_cfg,
        )
        .unwrap(),
        CliAction::Run {
            config_paths: vec![PathBuf::from("/etc/s3search/env.json")],
            command: CliCommand::Serve {
                maintain_assigned: true,
            },
        }
    );
    assert!(matches!(
        parse_cli_args(
            &os(&["--help"]),
            RuntimeRole::Api,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .unwrap(),
        CliAction::Help(_)
    ));
    assert_eq!(
        parse_cli_args(
            &os(&[
                "--config",
                "/base.json",
                "--config",
                "/values_prod.json",
                "--config=/values_sfo3.json"
            ]),
            RuntimeRole::Api,
            RuntimeProtocol::NativeHttp,
            &empty_env,
        )
        .unwrap(),
        CliAction::Run {
            config_paths: vec![
                PathBuf::from("/base.json"),
                PathBuf::from("/values_prod.json"),
                PathBuf::from("/values_sfo3.json"),
            ],
            command: CliCommand::Serve {
                maintain_assigned: false,
            },
        }
    );
    let multi_env = BTreeMap::from([(
        "S3SEARCH_CONFIG_FILE".to_string(),
        "/base.json, /values_prod.json, /values_sfo3.json".to_string(),
    )]);
    assert_eq!(
        parse_cli_args(
            &os(&[]),
            RuntimeRole::Api,
            RuntimeProtocol::NativeHttp,
            &multi_env,
        )
        .unwrap(),
        CliAction::Run {
            config_paths: vec![
                PathBuf::from("/base.json"),
                PathBuf::from("/values_prod.json"),
                PathBuf::from("/values_sfo3.json"),
            ],
            command: CliCommand::Serve {
                maintain_assigned: false,
            },
        }
    );
    let bad_env = BTreeMap::from([(
        "S3SEARCH_CONFIG_FILE".to_string(),
        "/base.json,,/values_prod.json".to_string(),
    )]);
    assert!(
        parse_cli_args(
            &os(&[]),
            RuntimeRole::Api,
            RuntimeProtocol::NativeHttp,
            &bad_env
        )
        .is_err()
    );
    assert!(
        parse_cli_args(
            &os(&["--config"]),
            RuntimeRole::Api,
            RuntimeProtocol::S3Vectors,
            &empty_env,
        )
        .is_err()
    );
}

#[test]
fn try_validate_config_args_returns_sanitized_json_summary() {
    use std::ffi::OsString;

    let base = tempfile::NamedTempFile::new().expect("base temp file");
    let prod = tempfile::NamedTempFile::new().expect("prod temp file");
    let region = tempfile::NamedTempFile::new().expect("region temp file");
    std::fs::write(base.path(), include_str!("../../config/local.json")).expect("write base");
    std::fs::write(
        prod.path(),
        r#"{"storage":{"bucket":"prod-bucket"},"native_api":{"max_query_batch":32}}"#,
    )
    .expect("write prod overlay");
    std::fs::write(
        region.path(),
        r#"{"server":{"region":"sfo3"},"storage":{"region":"sfo3"}}"#,
    )
    .expect("write region overlay");
    let args = vec![
        OsString::from("validate-config"),
        OsString::from("--config"),
        base.path().as_os_str().to_os_string(),
        OsString::from("--config"),
        prod.path().as_os_str().to_os_string(),
        OsString::from("--config"),
        region.path().as_os_str().to_os_string(),
    ];
    let summary = try_validate_config_args(&args)
        .expect("validate-config handled")
        .expect("valid summary");
    let value: serde_json::Value = serde_json::from_str(&summary).expect("valid json");
    assert_eq!(value["valid"], serde_json::json!(true));
    assert_eq!(value["format_version"], serde_json::json!(1));
    assert_eq!(value["warnings"], serde_json::json!([]));
    assert_eq!(
        value["config"]["storage"]["bucket"],
        serde_json::json!("prod-bucket")
    );
    assert_eq!(
        value["config"]["server"]["region"],
        serde_json::json!("sfo3")
    );
    assert_eq!(
        value["config"]["native_api"]["max_query_batch"],
        serde_json::json!(32)
    );
    assert_eq!(
        value["config"]["storage"]["local_http"],
        serde_json::json!(true)
    );
}

#[test]
fn admitted_wait_bounds_accept_default_zero_and_cap_and_reject_excess() {
    assert_eq!(super::DEFAULT_ADMITTED_WAIT_MS, 5_000);
    assert_eq!(super::MAX_ADMITTED_WAIT_MS, 30_000);
    for raw in ["0", "5000", "30000"] {
        let parsed = parse_usize_in(
            "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
            raw,
            0..=super::MAX_ADMITTED_WAIT_MS,
        )
        .expect("valid admitted wait");
        assert_eq!(parsed.to_string(), raw);
    }
    assert!(
        parse_usize_in(
            "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
            "30001",
            0..=super::MAX_ADMITTED_WAIT_MS,
        )
        .is_err()
    );
}

#[test]
fn runtime_wal_and_provider_store_settings_enforce_configured_bounds() {
    use std::collections::BTreeMap;

    let cfg = crate::config::server::ServerConfig::from_json_str(
        r#"{
            "storage": {
                "endpoint": "https://sfo3.digitaloceanspaces.com",
                "region": "sfo3",
                "virtual_hosted": true,
                "pool_max_idle_per_host": 48,
                "pool_idle_timeout_ms": 45000,
                "immutable_get_hedge_ms": 75
            },
            "wal": {
                "rollup_interval": 32,
                "member_locator_concurrency": 24
            }
        }"#,
    )
    .expect("valid config");
    let env = BTreeMap::<String, String>::new();
    let wal = super::resolve_wal_metadata_settings(&ConfigResolver::new(Some(&cfg), &env))
        .expect("wal settings resolve");
    assert_eq!(wal.rollup_interval, 32);
    assert_eq!(wal.member_locator_concurrency, 24);

    let mut bad_wal_env = BTreeMap::new();
    bad_wal_env.insert("S3SEARCH_COLLAPSED_ROLLUP_INTERVAL".into(), "33".into());
    assert!(
        super::resolve_wal_metadata_settings(&ConfigResolver::new(Some(&cfg), &bad_wal_env))
            .is_err()
    );

    let (pool_idle, pool_timeout, hedge_ms) =
        super::resolve_provider_pool_and_hedge(&ConfigResolver::new(Some(&cfg), &env))
            .expect("pool and hedge resolve");
    assert_eq!(pool_idle, Some(48));
    assert_eq!(pool_timeout, Some(std::time::Duration::from_millis(45_000)));
    assert_eq!(hedge_ms, Some(75));

    let mut hedge_env = BTreeMap::new();
    for valid_hedge in ["0", "20", "5000"] {
        hedge_env.insert("S3SEARCH_IMMUTABLE_GET_HEDGE_MS".into(), valid_hedge.into());
        let (_, _, resolved_hedge) =
            super::resolve_provider_pool_and_hedge(&ConfigResolver::new(Some(&cfg), &hedge_env))
                .expect("valid hedge delay");
        assert_eq!(resolved_hedge, Some(valid_hedge.parse::<u64>().unwrap()));
    }
    for invalid_hedge in ["1", "19", "5001"] {
        hedge_env.insert(
            "S3SEARCH_IMMUTABLE_GET_HEDGE_MS".into(),
            invalid_hedge.into(),
        );
        let err =
            super::resolve_provider_pool_and_hedge(&ConfigResolver::new(Some(&cfg), &hedge_env))
                .expect_err("expected invalid hedge delay");
        assert!(matches!(err, crate::Error::Invalid(_)), "got {err:?}");
    }
}

#[test]
fn disk_cache_concurrency_config_and_env_bounds_resolve() {
    use std::collections::BTreeMap;

    let mut cfg = crate::config::server::ServerConfig::from_json_str(
        r#"{
            "cache": {
                "disk_concurrency": 16
            }
        }"#,
    )
    .expect("valid config without disk_dir");
    let env = BTreeMap::<String, String>::new();
    assert!(
        super::configured_checkpoint_disk_cache_with_resolver(&ConfigResolver::new(
            Some(&cfg),
            &env,
        ))
        .expect("no disk_dir resolves cleanly")
        .is_none()
    );

    cfg.cache.disk_dir = Some("/tmp/s3search-disk-concurrency-test".into());
    let resolved = super::configured_checkpoint_disk_cache_with_resolver(&ConfigResolver::new(
        Some(&cfg),
        &env,
    ))
    .expect("configured disk cache resolves")
    .expect("disk cache present");
    assert_eq!(resolved.concurrency, 16);

    for (raw, expected) in [("1", 1usize), ("8", 8), ("64", 64), ("128", 128)] {
        let mut override_env = BTreeMap::new();
        override_env.insert("S3SEARCH_CHECKPOINT_DISK_CONCURRENCY".into(), raw.into());
        let resolved = super::configured_checkpoint_disk_cache_with_resolver(&ConfigResolver::new(
            Some(&cfg),
            &override_env,
        ))
        .expect("valid env override resolves")
        .expect("disk cache present");
        assert_eq!(resolved.concurrency, expected);
    }

    for invalid in ["0", "129", "nope"] {
        let mut invalid_env = BTreeMap::new();
        invalid_env.insert(
            "S3SEARCH_CHECKPOINT_DISK_CONCURRENCY".into(),
            invalid.into(),
        );
        let err = match super::configured_checkpoint_disk_cache_with_resolver(&ConfigResolver::new(
            Some(&cfg),
            &invalid_env,
        )) {
            Ok(_) => panic!("expected invalid error for {invalid}"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");
    }
}

#[test]
fn persistent_disk_cache_and_lexical_cache_dir_resolve_with_env_overrides() {
    use std::collections::BTreeMap;

    let default_cfg = crate::config::server::ServerConfig::default();
    let empty_env = BTreeMap::<String, String>::new();
    assert_eq!(
        super::configured_lexical_cache_dir_with_resolver(
            &ConfigResolver::new(Some(&default_cfg), &empty_env),
            false,
            true,
        )
        .unwrap(),
        None
    );

    let cfg = crate::config::server::ServerConfig::from_json_str(
        r#"{
            "cache": {
                "disk_dir": "/tmp/s3search-persist-root",
                "disk_persistent": true
            }
        }"#,
    )
    .expect("valid persistent config");
    let resolved = super::configured_checkpoint_disk_cache_with_resolver(&ConfigResolver::new(
        Some(&cfg),
        &empty_env,
    ))
    .expect("resolves cleanly")
    .expect("disk cache present");
    assert!(resolved.persistent);
    // Unencrypted plaintext mode with RAM cache derives <disk_dir>/lexical.
    assert_eq!(
        super::configured_lexical_cache_dir_with_resolver(
            &ConfigResolver::new(Some(&cfg), &empty_env),
            false,
            true,
        )
        .unwrap(),
        Some(std::path::PathBuf::from(
            "/tmp/s3search-persist-root/lexical"
        ))
    );
    // Encrypted (protected = true) or disabled protected RAM cache never auto-enables
    // plaintext lexical disk cache from disk_dir.
    for (protected, use_ram_cache) in [(true, true), (true, false), (false, false)] {
        assert_eq!(
            super::configured_lexical_cache_dir_with_resolver(
                &ConfigResolver::new(Some(&cfg), &empty_env),
                protected,
                use_ram_cache,
            )
            .unwrap(),
            None,
            "protected={protected}, use_ram_cache={use_ram_cache}"
        );
    }

    let mut env = BTreeMap::new();
    env.insert(
        "S3SEARCH_CHECKPOINT_DISK_CACHE_PERSISTENT".into(),
        "0".into(),
    );
    env.insert(
        "S3SEARCH_LEXICAL_CACHE_DIR".into(),
        "/tmp/s3search-explicit-lexical".into(),
    );
    let resolved_override = super::configured_checkpoint_disk_cache_with_resolver(
        &ConfigResolver::new(Some(&cfg), &env),
    )
    .expect("env override resolves")
    .expect("disk cache present");
    assert!(!resolved_override.persistent);
    assert_eq!(
        super::configured_lexical_cache_dir_with_resolver(
            &ConfigResolver::new(Some(&cfg), &env),
            false,
            true,
        )
        .unwrap(),
        Some(std::path::PathBuf::from("/tmp/s3search-explicit-lexical"))
    );
    // Explicit S3SEARCH_LEXICAL_CACHE_DIR or cache.lexical_dir is rejected fail-closed under
    // encryption or disabled protected RAM cache.
    for (protected, use_ram_cache) in [(true, true), (true, false), (false, false)] {
        let err = super::configured_lexical_cache_dir_with_resolver(
            &ConfigResolver::new(Some(&cfg), &env),
            protected,
            use_ram_cache,
        )
        .expect_err("explicit plaintext lexical cache must be rejected");
        assert!(
            matches!(err, Error::Invalid(_)),
            "protected={protected}, use_ram_cache={use_ram_cache}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn encrypted_engine_blocks_implicit_and_rejects_explicit_lexical_disk_cache() {
    use std::collections::BTreeMap;

    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        native_metadata(
            backend.clone(),
            "g0b_lexical_gate",
            None,
            &ConditionalOperationBudget::default(),
        )
        .unwrap(),
    );
    let store = Arc::new(ObjectStoreBlob::new(backend));
    let mut cfg = crate::config::server::ServerConfig::default();
    cfg.cache.disk_dir = Some("/tmp/s3search-g0b-disk".into());
    let empty_env = BTreeMap::<String, String>::new();

    // Encrypted engine with disk_dir configured succeeds without enabling plaintext lexical disk cache.
    configured_engine_with_resolver(
        &ConfigResolver::new(Some(&cfg), &empty_env),
        metadata.clone(),
        store.clone(),
        Arc::new(Metrics::default()),
        true,
        Arc::new(Semaphore::new(2)),
        2,
    )
    .expect("protected engine with disk_dir builds without lexical disk cache");

    // Encrypted engine with explicit lexical_dir fails closed.
    cfg.cache.lexical_dir = Some("/tmp/s3search-g0b-lex".into());
    let err = match configured_engine_with_resolver(
        &ConfigResolver::new(Some(&cfg), &empty_env),
        metadata,
        store,
        Arc::new(Metrics::default()),
        true,
        Arc::new(Semaphore::new(2)),
        2,
    ) {
        Ok(_) => panic!("protected engine must reject explicit cache.lexical_dir"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::Invalid(_)), "got {err:?}");
}

#[tokio::test]
async fn unencrypted_engine_with_disabled_protected_ram_cache_blocks_lexical_disk_cache() {
    use std::collections::BTreeMap;

    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        native_metadata(
            backend.clone(),
            "unencrypted_ram_cache_off",
            None,
            &ConditionalOperationBudget::default(),
        )
        .unwrap(),
    );
    let store = Arc::new(ObjectStoreBlob::new(backend));
    let mut cfg = crate::config::server::ServerConfig::default();
    cfg.cache.disk_dir = Some("/tmp/s3search-cache-disk".into());
    let disabled_env = BTreeMap::from([(
        String::from("S3SEARCH_PROTECTED_RAM_CACHE"),
        String::from("0"),
    )]);

    // Even when protected = false, S3SEARCH_PROTECTED_RAM_CACHE=0 disables implicit <disk_dir>/lexical.
    let engine = configured_engine_with_resolver(
        &ConfigResolver::new(Some(&cfg), &disabled_env),
        metadata.clone(),
        store.clone(),
        Arc::new(Metrics::default()),
        false,
        Arc::new(Semaphore::new(2)),
        2,
    )
    .expect("unencrypted engine with S3SEARCH_PROTECTED_RAM_CACHE=0 builds cleanly");
    assert_eq!(
        configured_lexical_cache_dir_with_resolver(
            &ConfigResolver::new(Some(&cfg), &disabled_env),
            false,
            false,
        )
        .unwrap(),
        None
    );
    drop(engine);

    // Explicit lexical_dir fails closed when S3SEARCH_PROTECTED_RAM_CACHE=0 even if protected = false.
    cfg.cache.lexical_dir = Some("/tmp/s3search-cache-lex".into());
    let err = match configured_engine_with_resolver(
        &ConfigResolver::new(Some(&cfg), &disabled_env),
        metadata,
        store,
        Arc::new(Metrics::default()),
        false,
        Arc::new(Semaphore::new(2)),
        2,
    ) {
        Ok(_) => panic!("S3SEARCH_PROTECTED_RAM_CACHE=0 must reject explicit lexical_dir"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::Invalid(_)), "got {err:?}");
}

#[tokio::test]
async fn drain_runtime_servers_marks_readyz_draining_and_never_skips_publishers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn http_probe(addr: std::net::SocketAddr, path: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            )
            .await
            .unwrap();
        let mut buf = String::new();
        stream.read_to_string(&mut buf).await.unwrap();
        buf
    }

    let ready: crate::metrics::Readiness = Arc::new(|| Box::pin(async { Ok(()) }));
    let metrics_server = crate::metrics::MetricsServer::bind_with_options(
        "127.0.0.1:0".parse().unwrap(),
        Arc::new(Metrics::default()),
        Some(ready),
        true,
    )
    .await
    .unwrap();
    let addr = metrics_server.local_addr();
    assert!(
        http_probe(addr, "/readyz")
            .await
            .starts_with("HTTP/1.1 200")
    );
    assert!(http_probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));

    let publishers_called = Arc::new(AtomicBool::new(false));
    let called = publishers_called.clone();
    let before = tokio::time::Instant::now();
    let err = super::drain_runtime_servers(
        Some(&metrics_server),
        || async { Err(Error::Dependency("simulated http drain timeout".into())) },
        |deadline| async move {
            called.store(true, Ordering::SeqCst);
            assert!(deadline >= before + super::MAINTENANCE_DRAIN_LIMIT);
            Ok(())
        },
    )
    .await
    .expect_err("http drain error must be propagated");
    assert!(matches!(err, Error::Dependency(_)));
    assert!(publishers_called.load(Ordering::SeqCst));
    assert!(
        http_probe(addr, "/readyz")
            .await
            .starts_with("HTTP/1.1 503")
    );
    assert!(http_probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));
    metrics_server.shutdown().await.unwrap();
}

#[test]
fn empty_readiness_object_env_override_disables_readiness() {
    use std::collections::BTreeMap;

    let mut cfg = crate::config::server::ServerConfig::default();
    cfg.storage.readiness_object = Some("health/ready".into());
    let mut env = BTreeMap::new();
    env.insert("S3SEARCH_READINESS_OBJECT".into(), String::new());
    let store = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    assert!(
        super::readiness_with_resolver(&ConfigResolver::new(Some(&cfg), &env), store)
            .expect("empty readiness env resolves cleanly")
            .is_none()
    );
}

#[tokio::test]
async fn watched_bearer_tokens_file_rotates_and_preserves_on_invalid_reload() {
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bearer.json");
    let v1 = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "id": "b1",
            "token": "s3s_live_b1_secret_value_0001",
            "tenant": "tenant-watch"
        }]
    })
    .to_string();
    std::fs::write(&path, v1.as_bytes()).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials_from_json(v1.as_bytes())
            .unwrap(),
    );
    let mut last_digest: [u8; 32] = sha2::Sha256::digest(v1.as_bytes()).into();
    let mut failed = false;

    let v2 = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "id": "b2",
            "token": "s3s_live_b2_secret_value_0002",
            "tenant": "tenant-watch"
        }]
    })
    .to_string();
    std::fs::write(&path, v2.as_bytes()).unwrap();
    super::poll_watched_auth_file(
        &path,
        &mut last_digest,
        &mut failed,
        "bearer_tokens",
        &|bytes| {
            verifier
                .reload_bearer_credentials_from_json(bytes)
                .map_err(|_| ())
        },
    )
    .await;
    assert!(!failed);
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_b2_secret_value_0002".into(),
            )])
            .is_ok()
    );
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_b1_secret_value_0001".into(),
            )])
            .is_err()
    );

    // Invalid JSON preserves prior valid bearer roster and flags failure without panicking.
    std::fs::write(&path, b"{broken").unwrap();
    super::poll_watched_auth_file(
        &path,
        &mut last_digest,
        &mut failed,
        "bearer_tokens",
        &|bytes| {
            verifier
                .reload_bearer_credentials_from_json(bytes)
                .map_err(|_| ())
        },
    )
    .await;
    assert!(failed);
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_b2_secret_value_0002".into(),
            )])
            .is_ok()
    );
}

#[tokio::test]
async fn share_checkpoint_loads_defaults_to_manifest_only_and_preserves_explicit_modes() {
    use crate::{
        engine::{Engine, Principal, VectorReadStage},
        metadata::object::ObjectMetadata,
        model::{Document, Mutation},
    };
    use std::collections::BTreeMap;

    fn checkpoint_load_count(metrics: &Metrics, event: &str) -> u64 {
        let prefix = format!("s3search_checkpoint_loads_total{{event=\"{event}\"}} ");
        String::from_utf8(metrics.encode_for_test().unwrap())
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .expect("registered checkpoint-load event must be present")
            .parse()
            .unwrap()
    }

    let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let namespace = "share-checkpoint-loads-default";
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), namespace, None).expect("object metadata"));
    let blobs = Arc::new(ObjectStoreBlob::new(backend));
    let writer_engine =
        Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let id = IndexId {
        tenant: "tenant-share".into(),
        index: "idx".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "anchor".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                Mutation::Upsert {
                    document: Document {
                        key: "far".into(),
                        vector: vec![8.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();
    let manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(manifest.generation, 1);

    // All canonical manifest opens share one acquisition boundary that records
    // `packed_manifest_fetch` once per cold `open_canonical_view`. When shared
    // checkpoint loads are enabled (`None`, `"manifest"`, `"1"`), the initial
    // ANN probe caches the validated view in `centroid_directories`, so packed
    // fallback and the second query reuse it with zero extra fetches (1 total).
    // `Some("0")` disables sharing (2 fetches on the first query, 3 after two).
    for (
        mode,
        expected_manifests_after_first,
        expected_manifests_after_second,
        expect_pages_cached,
    ) in [
        (None, 1u64, 1u64, false),
        (Some("manifest"), 1, 1, false),
        (Some("0"), 2, 3, false),
        (Some("1"), 1, 1, true),
    ] {
        let metrics = Arc::new(Metrics::default());
        let reader = Engine::with_metrics(metadata.clone(), blobs.clone(), metrics.clone())
            .with_vector_only_checkpoints(true);
        let reader = configure_serving_reader_cache_with_options(
            reader,
            &ReaderCacheOptions {
                protected: true,
                protected_ram_cache: true,
                probes: 4,
                reuse_replay: true,
                verified_reuse: false,
                cache_bytes: 16 << 20,
                per_tenant_cache_mib: 0,
                protected_ann_reads: None,
                share_checkpoint_loads: mode,
            },
        )
        .expect("reader cache config");

        let mut stage = VectorReadStage::default();
        let (first, _) = reader
            .query_vector_documents(&principal, &id, &[0.0, 0.0], 1, None, &mut stage)
            .await
            .unwrap();
        assert_eq!(first.hits.len(), 1);
        let manifests_after_first = checkpoint_load_count(&metrics, "packed_manifest_fetch");
        assert_eq!(
            manifests_after_first, expected_manifests_after_first,
            "mode {mode:?} packed_manifest_fetch count mismatch after first query"
        );
        let pages_after_first = checkpoint_load_count(&metrics, "packed_page_fetch");
        assert!(
            pages_after_first > 0,
            "mode {mode:?} expected packed page fetches on cold query"
        );

        let (second, _) = reader
            .query_vector_documents(&principal, &id, &[0.0, 0.0], 1, None, &mut stage)
            .await
            .unwrap();
        assert_eq!(second.hits.len(), 1);
        let manifests_after_second = checkpoint_load_count(&metrics, "packed_manifest_fetch");
        let pages_after_second = checkpoint_load_count(&metrics, "packed_page_fetch");
        assert_eq!(
            manifests_after_second, expected_manifests_after_second,
            "mode {mode:?} packed_manifest_fetch count mismatch after second query"
        );
        if expect_pages_cached {
            assert_eq!(
                pages_after_second, pages_after_first,
                "mode {mode:?} should cache packed pages"
            );
        } else {
            assert_eq!(
                pages_after_second,
                pages_after_first * 2,
                "mode {mode:?} should not cache packed pages"
            );
        }
    }
}

#[tokio::test]
async fn dual_auth_watchers_revoke_to_empty_and_preserve_external_bearer_roster() {
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let sigv4_path = dir.path().join("credentials.json");
    let bearer_path = dir.path().join("bearer.json");

    let sigv4_v1 = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHKEYDUAL1",
            "secret_key": "secret-sigv4-dual-001",
            "tenant": "tenant-dual"
        }]
    })
    .to_string();
    let bearer_v1 = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "id": "b1",
            "token": "s3s_live_b1_secret_value_0001",
            "tenant": "tenant-dual"
        }]
    })
    .to_string();
    std::fs::write(&sigv4_path, sigv4_v1.as_bytes()).unwrap();
    std::fs::write(&bearer_path, bearer_v1.as_bytes()).unwrap();
    std::fs::set_permissions(&sigv4_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    std::fs::set_permissions(&bearer_path, std::fs::Permissions::from_mode(0o600)).unwrap();

    let verifier = Arc::new(
        SigV4Verifier::from_json("us-east-1".into(), sigv4_v1.as_bytes())
            .unwrap()
            .with_bearer_credentials_from_json(bearer_v1.as_bytes())
            .unwrap(),
    );
    let mut sigv4_digest: [u8; 32] = sha2::Sha256::digest(sigv4_v1.as_bytes()).into();
    let mut bearer_digest: [u8; 32] = sha2::Sha256::digest(bearer_v1.as_bytes()).into();
    let mut sigv4_failed = false;
    let mut bearer_failed = false;

    // Rotating S3SEARCH_API_CREDENTIALS_FILE under dedicated bearer ownership must preserve bearer tokens.
    let sigv4_v2 = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHKEYDUAL2",
            "secret_key": "secret-sigv4-dual-002",
            "tenant": "tenant-dual"
        }]
    })
    .to_string();
    std::fs::write(&sigv4_path, sigv4_v2.as_bytes()).unwrap();
    super::poll_watched_auth_file(
        &sigv4_path,
        &mut sigv4_digest,
        &mut sigv4_failed,
        "credentials",
        &|bytes| verifier.reload_sigv4_only_from_json(bytes).map_err(|_| ()),
    )
    .await;
    assert!(!sigv4_failed);
    assert_eq!(
        verifier.identities(),
        vec![("tenant-dual".to_owned(), "SYNTHKEYDUAL2".to_owned())]
    );
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_b1_secret_value_0001".into(),
            )])
            .is_ok()
    );

    // Clearing S3SEARCH_NATIVE_BEARER_TOKENS_FILE to empty revokes the last bearer token immediately.
    let bearer_empty = serde_json::json!({
        "format_version": 1,
        "credentials": []
    })
    .to_string();
    std::fs::write(&bearer_path, bearer_empty.as_bytes()).unwrap();
    super::poll_watched_auth_file(
        &bearer_path,
        &mut bearer_digest,
        &mut bearer_failed,
        "bearer_tokens",
        &|bytes| {
            verifier
                .reload_bearer_credentials_from_json(bytes)
                .map_err(|_| ())
        },
    )
    .await;
    assert!(!bearer_failed);
    assert!(verifier.bearer_identities().is_empty());
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_b1_secret_value_0001".into(),
            )])
            .is_err()
    );
    assert_eq!(
        verifier.identities(),
        vec![("tenant-dual".to_owned(), "SYNTHKEYDUAL2".to_owned())]
    );
}

#[tokio::test]
async fn activate_runtime_listener_marks_active_before_readyz_and_keeps_unready_on_failure() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn http_probe(addr: std::net::SocketAddr, path: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            )
            .await
            .unwrap();
        let mut buf = String::new();
        stream.read_to_string(&mut buf).await.unwrap();
        buf
    }

    let volume = tempfile::tempdir().unwrap();
    let root = volume.path();
    let handoff = WriterHandoff::new(root.to_path_buf()).unwrap();
    let ready: Readiness = Arc::new(|| Box::pin(async { Ok(()) }));
    let metrics_server = MetricsServer::bind_with_options_and_ready(
        "127.0.0.1:0".parse().unwrap(),
        Arc::new(Metrics::default()),
        Some(ready),
        false,
        false,
    )
    .await
    .unwrap();
    let addr = metrics_server.local_addr();

    // Blocking `active` creation must fail activation while keeping /readyz unready (503).
    std::fs::write(root.join("active"), b"not-a-dir").unwrap();
    assert!(
        super::activate_runtime_listener(Some(&handoff), Some(&metrics_server))
            .await
            .is_err()
    );
    let blocked_ready = http_probe(addr, "/readyz").await;
    assert!(blocked_ready.starts_with("HTTP/1.1 503"));
    assert!(blocked_ready.ends_with("\r\n\r\nunready\n"));

    // Removing blocker allows `active` marker creation first, then `/readyz` flips 200.
    std::fs::remove_file(root.join("active")).unwrap();
    super::activate_runtime_listener(Some(&handoff), Some(&metrics_server))
        .await
        .unwrap();
    assert!(root.join("active").is_dir());
    let live_ready = http_probe(addr, "/readyz").await;
    assert!(live_ready.starts_with("HTTP/1.1 200"));
    assert!(live_ready.ends_with("\r\n\r\nready\n"));
    metrics_server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_metadata_enables_retirement_pages_and_publishes_oversized_evidence() {
    use crate::metadata::{PublishManifestRequest, RetirementRequest};
    use crate::model::{ManifestRef, ObjectRef};
    use futures::TryStreamExt;
    use object_store::ObjectStore;

    let backend = Arc::new(InMemory::new());
    let budget = ConditionalOperationBudget::default();
    let metadata = native_metadata(backend.clone(), "native_retire_pages", None, &budget).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "oversized-retirement".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();

    let mut seq = 1u128;
    let make_manifest = |generation: u64, seq_id: u128| ManifestRef {
        format_version: FORMAT_VERSION,
        generation,
        indexed_through: 0,
        object: ObjectRef {
            key: format!(
                "v1/tenants/tenant/indexes/oversized-retirement/checkpoints/{}/manifest",
                uuid::Uuid::from_u128(seq_id)
            ),
            sha256: "a".repeat(64),
            bytes: 128,
        },
    };
    let mut prev_manifest = make_manifest(1, seq);
    seq += 1;
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &prev_manifest,
        })
        .await
        .unwrap();

    // Publish 28 completed manifest retirement tickets of 256 objects each (7,168 retired
    // objects > 1 MiB inline root size, <= 256 objects/ticket so tickets stay unsplit)
    // and verify retirement pages are written from round 1.
    for round in 1..=28u64 {
        let next_manifest = make_manifest(round + 1, seq);
        seq += 1;
        metadata
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &writer,
                expected_generation: round,
                manifest: &next_manifest,
            })
            .await
            .unwrap();

        let view = metadata.lifecycle_view(&id).await.unwrap();
        let mut objects = Vec::with_capacity(256);
        objects.push(prev_manifest.object.clone());
        for _ in 1..256 {
            let key = format!(
                "v1/tenants/tenant/indexes/oversized-retirement/checkpoints/{}/manifest",
                uuid::Uuid::from_u128(seq)
            );
            seq += 1;
            objects.push(ObjectRef {
                key,
                sha256: "a".repeat(64),
                bytes: 128,
            });
        }
        let ticket_id = uuid::Uuid::from_u128(10_000 + u128::from(round)).to_string();
        metadata
            .retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &ticket_id,
                expected_revision: view.revision,
                generations: &[round],
                objects: &objects,
            })
            .await
            .unwrap();
        if round == 1 {
            let all_objects: Vec<_> = backend.list(None).try_collect().await.unwrap();
            assert!(
                all_objects
                    .iter()
                    .any(|meta| meta.location.as_ref().contains("/slot-retirements/")),
                "native_metadata must enable retirement_pages immediately"
            );
        }
        metadata
            .advance_retirement_ticket_to(&id, &ticket_id, 0, objects.len())
            .await
            .unwrap();
        metadata
            .complete_retirement_ticket(&id, &ticket_id)
            .await
            .unwrap();
        prev_manifest = next_manifest;
    }

    let final_view = metadata.lifecycle_view(&id).await.unwrap();
    assert!(final_view.pending_tickets.is_empty());
    let all_objects: Vec<_> = backend.list(None).try_collect().await.unwrap();
    let retirement_pages = all_objects
        .iter()
        .filter(|meta| meta.location.as_ref().contains("/slot-retirements/"))
        .count();
    assert!(retirement_pages >= 2);
    assert!(
        all_objects
            .iter()
            .filter(|meta| meta.location.as_ref().contains("/slot-roots/"))
            .all(|meta| meta.size < 16 * 1024)
    );
    let point_id = uuid::Uuid::new_v4().to_string();
    let capture = metadata
        .capture_recovery_hold(&id, &point_id)
        .await
        .unwrap();
    assert_eq!(capture.hold.point_id, point_id);
}

#[test]
fn scaled_flat_int8_wiring_accepts_canonical_and_local_rerank_and_rejects_invalid_combos() {
    use std::collections::BTreeMap;

    let resolve = |cfg: &crate::config::server::ServerConfig,
                   env: &BTreeMap<String, String>,
                   protected: bool| {
        let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let metadata =
            Arc::new(ObjectMetadata::new(backend.clone(), "wiring_scaled_int8", None).unwrap());
        let store = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metrics = Arc::new(Metrics::default());
        let cpu = Arc::new(Semaphore::new(4));
        super::configured_engine_with_resolver(
            &ConfigResolver::new(Some(cfg), env),
            metadata,
            store,
            metrics,
            protected,
            cpu,
            4,
        )
    };

    let default_cfg = crate::config::server::ServerConfig::default();

    // 1. scaled_flat + int8 + canonical-page rerank (local_rerank=false) -> accepted.
    let mut env = BTreeMap::from([
        ("S3SEARCH_SCALED_FLAT_CENTROIDS".into(), "1".into()),
        ("S3SEARCH_COMPACT_CANDIDATES".into(), "int8".into()),
    ]);
    assert!(resolve(&default_cfg, &env, true).is_ok());

    // 2. scaled_flat + int8 + local_rerank=true -> accepted.
    env.insert("S3SEARCH_CENTROID_LOCAL_RERANK".into(), "1".into());
    assert!(resolve(&default_cfg, &env, true).is_ok());

    // 3. scaled_flat + int8 requires encrypted storage (protected=true).
    assert!(matches!(
        resolve(&default_cfg, &env, false),
        Err(Error::Invalid(_))
    ));

    // 4. scaled_flat + one_bit -> rejected.
    let one_bit_env = BTreeMap::from([
        ("S3SEARCH_SCALED_FLAT_CENTROIDS".into(), "1".into()),
        ("S3SEARCH_COMPACT_CANDIDATES".into(), "one-bit".into()),
    ]);
    assert!(matches!(
        resolve(&default_cfg, &one_bit_env, true),
        Err(Error::Invalid(_))
    ));

    // 5. scaled_flat + scaled_posting_reuse + int8 -> rejected.
    let reuse_env = BTreeMap::from([
        ("S3SEARCH_SCALED_FLAT_CENTROIDS".into(), "1".into()),
        ("S3SEARCH_SCALED_POSTING_REUSE".into(), "1".into()),
        ("S3SEARCH_COMPACT_CANDIDATES".into(), "int8".into()),
    ]);
    assert!(matches!(
        resolve(&default_cfg, &reuse_env, true),
        Err(Error::Invalid(_))
    ));

    // 6. scaled_flat + packed / selective candidate bundles -> rejected.
    let packed_env = BTreeMap::from([
        ("S3SEARCH_SCALED_FLAT_CENTROIDS".into(), "1".into()),
        ("S3SEARCH_COMPACT_CANDIDATES".into(), "int8".into()),
        ("S3SEARCH_CENTROID_LOCAL_RERANK".into(), "1".into()),
        ("S3SEARCH_PACK_CANDIDATE_POSTINGS".into(), "1".into()),
    ]);
    assert!(matches!(
        resolve(&default_cfg, &packed_env, true),
        Err(Error::Invalid(_))
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn encryption_config_hot_reload_rotates_keys_fails_closed_and_shuts_down_cleanly() {
    use crate::crypto::{KeyContext, inspect_envelope};
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("encryption.json");
    let v1 = serde_json::json!({
        "format_version": 1,
        "provider": "self_managed",
        "tenants": [{
            "tenant": "tenant-watch",
            "current_key_id": "k1",
            "keys": [{"key_id": "k1", "key_hex": "11".repeat(32)}]
        }]
    })
    .to_string();
    std::fs::write(&path, v1.as_bytes()).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

    let initial = KeyProfile::read_file(&path).unwrap();
    let profile = KeyProfile::from_json_with_cpu(
        &initial,
        None,
        Duration::ZERO,
        crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
    )
    .await
    .unwrap();
    profile.validate_tenants(["tenant-watch".into()]).unwrap();
    let keys = profile.keys();

    let id = IndexId {
        tenant: "tenant-watch".into(),
        index: "idx".into(),
    };
    let ctx_a = KeyContext {
        index: id.clone(),
        object_key: s3v_format::layout::slot_key(&id, 1).unwrap(),
    };
    let ctx_b = KeyContext {
        index: id.clone(),
        object_key: s3v_format::layout::slot_key(&id, 2).unwrap(),
    };

    let sealed_v1 = profile.codec.encrypt(&ctx_a, b"alpha").await.unwrap();
    assert_eq!(inspect_envelope(&sealed_v1).unwrap().key_id, "k1");

    let mut last_digest: [u8; 32] = sha2::Sha256::digest(&*initial).into();
    let mut failed = false;

    // 1. Valid key rotation activates k2 while keeping k1 unwrap capability.
    let v2 = serde_json::json!({
        "format_version": 1,
        "provider": "self_managed",
        "tenants": [{
            "tenant": "tenant-watch",
            "current_key_id": "k2",
            "keys": [
                {"key_id": "k1", "key_hex": "11".repeat(32)},
                {"key_id": "k2", "key_hex": "22".repeat(32)}
            ]
        }]
    })
    .to_string();
    std::fs::write(&path, v2.as_bytes()).unwrap();
    super::poll_watched_encryption_file(&path, &mut last_digest, &mut failed, &keys).await;
    assert!(!failed);

    let sealed_v2 = profile.codec.encrypt(&ctx_b, b"beta").await.unwrap();
    assert_eq!(inspect_envelope(&sealed_v2).unwrap().key_id, "k2");
    assert_eq!(
        profile
            .codec
            .decrypt(&ctx_a, &sealed_v1)
            .await
            .unwrap()
            .as_ref(),
        b"alpha"
    );
    assert_eq!(
        profile
            .codec
            .decrypt(&ctx_b, &sealed_v2)
            .await
            .unwrap()
            .as_ref(),
        b"beta"
    );

    // 2. Malformed JSON fails closed and preserves active k2 + existing unwrap.
    std::fs::write(&path, b"{not-json").unwrap();
    super::poll_watched_encryption_file(&path, &mut last_digest, &mut failed, &keys).await;
    assert!(failed);
    let after_malformed = profile.codec.encrypt(&ctx_b, b"still-k2").await.unwrap();
    assert_eq!(inspect_envelope(&after_malformed).unwrap().key_id, "k2");

    // 3. Missing required active tenant fails closed and preserves active k2.
    let missing_tenant = serde_json::json!({
        "format_version": 1,
        "provider": "self_managed",
        "tenants": [{
            "tenant": "other-tenant",
            "current_key_id": "k9",
            "keys": [{"key_id": "k9", "key_hex": "99".repeat(32)}]
        }]
    })
    .to_string();
    std::fs::write(&path, missing_tenant.as_bytes()).unwrap();
    super::poll_watched_encryption_file(&path, &mut last_digest, &mut failed, &keys).await;
    assert!(failed);
    assert_eq!(
        inspect_envelope(&profile.codec.encrypt(&ctx_b, b"still-k2").await.unwrap())
            .unwrap()
            .key_id,
        "k2"
    );

    // 4. Valid reload removing k1 clears failure and immediately revokes k1 unwrap.
    let v3 = serde_json::json!({
        "format_version": 1,
        "provider": "self_managed",
        "tenants": [
            {
                "tenant": "tenant-watch",
                "current_key_id": "k2",
                "keys": [{"key_id": "k2", "key_hex": "22".repeat(32)}]
            },
            {
                "tenant": "tenant-added",
                "current_key_id": "k3",
                "keys": [{"key_id": "k3", "key_hex": "33".repeat(32)}]
            }
        ]
    })
    .to_string();
    std::fs::write(&path, v3.as_bytes()).unwrap();
    super::poll_watched_encryption_file(&path, &mut last_digest, &mut failed, &keys).await;
    assert!(!failed);
    assert!(profile.codec.decrypt(&ctx_a, &sealed_v1).await.is_err());
    assert_eq!(
        profile
            .codec
            .decrypt(&ctx_b, &sealed_v2)
            .await
            .unwrap()
            .as_ref(),
        b"beta"
    );

    // 5. Watcher task aborts and awaits cleanly on shutdown.
    let handle = tokio::spawn(super::watch_encryption_config_file(path, initial, keys));
    tokio::task::yield_now().await;
    handle.abort();
    let joined = handle.await;
    assert!(joined.unwrap_err().is_cancelled());
}

#[test]
fn configure_serving_reader_cache_wires_protected_ann_reads_in_both_modes() {
    use super::wiring::{ReaderCacheOptions, configure_serving_reader_cache_with_options};

    let make_engine = || {
        Engine::new(
            Arc::new(crate::metadata::memory::MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
        )
    };

    for (raw, expected_permits, expected_window) in
        [("4", 4, 4), ("8", 8, 8), ("64", 64, 32), ("128", 128, 32)]
    {
        let ram_engine = configure_serving_reader_cache_with_options(
            make_engine(),
            &ReaderCacheOptions {
                protected: true,
                protected_ram_cache: true,
                probes: 16,
                reuse_replay: false,
                verified_reuse: false,
                cache_bytes: 64 * 1024 * 1024,
                per_tenant_cache_mib: 0,
                protected_ann_reads: Some(raw),
                share_checkpoint_loads: None,
            },
        )
        .unwrap();
        assert_eq!(
            ram_engine.protected_ann_read_permits(),
            Some((expected_permits, expected_window)),
            "RAM-cached mode permits for S3SEARCH_PROTECTED_ANN_READS={raw}"
        );

        let uncached_engine = configure_serving_reader_cache_with_options(
            make_engine(),
            &ReaderCacheOptions {
                protected: true,
                protected_ram_cache: false,
                probes: 16,
                reuse_replay: false,
                verified_reuse: false,
                cache_bytes: 0,
                per_tenant_cache_mib: 0,
                protected_ann_reads: Some(raw),
                share_checkpoint_loads: None,
            },
        )
        .unwrap();
        assert_eq!(
            uncached_engine.protected_ann_read_permits(),
            Some((expected_permits, expected_window)),
            "uncached mode permits for S3SEARCH_PROTECTED_ANN_READS={raw}"
        );
    }

    for invalid in ["0", "3", "129", "abc"] {
        let err = configure_serving_reader_cache_with_options(
            make_engine(),
            &ReaderCacheOptions {
                protected: true,
                protected_ram_cache: true,
                probes: 16,
                reuse_replay: false,
                verified_reuse: false,
                cache_bytes: 64 * 1024 * 1024,
                per_tenant_cache_mib: 0,
                protected_ann_reads: Some(invalid),
                share_checkpoint_loads: None,
            },
        )
        .err()
        .expect("out-of-range protected_ann_reads should fail");
        assert!(matches!(err, Error::Invalid(msg) if msg.contains("4..=128")));
    }
}

#[test]
fn validate_config_summary_with_env_table_enforces_runtime_env_parity() {
    use std::collections::BTreeMap;
    use std::os::unix::fs::PermissionsExt;

    let config_file = tempfile::NamedTempFile::new().expect("config temp file");
    std::fs::write(config_file.path(), include_str!("../../config/local.json"))
        .expect("write local config");
    let pools_file = tempfile::NamedTempFile::new().expect("pools temp file");
    std::fs::write(
        pools_file.path(),
        br#"{"format_version":1,"tenants":{"acme":["acme-bucket-01"]}}"#,
    )
    .expect("write tenant bucket pools");
    std::fs::set_permissions(pools_file.path(), std::fs::Permissions::from_mode(0o600))
        .expect("chmod pools file");

    let paths = [config_file.path().to_path_buf()];
    let clean_env = BTreeMap::<String, String>::new();
    let summary = super::lifecycle::validate_config_summary_with_env(&paths, &clean_env)
        .expect("clean env must validate cleanly");
    let parsed: serde_json::Value = serde_json::from_str(&summary).expect("valid summary json");
    assert_eq!(parsed["valid"], serde_json::json!(true));

    let valid_overrides = BTreeMap::from([
        ("S3SEARCH_DEFAULT_INDEX_SHARDS".into(), "8".into()),
        ("S3SEARCH_GLOBAL_TREE_SHARD_PROBES".into(), "16".into()),
        ("S3SEARCH_BUCKET_POOL".into(), "b-0,b-1".into()),
        ("S3SEARCH_FILTERED_QUERY_ROUTE".into(), "ann_first".into()),
        ("S3SEARCH_SLOT_PROTOCOL".into(), "slot-serial".into()),
        (
            "S3SEARCH_TENANT_BUCKET_POOLS_FILE".into(),
            pools_file.path().display().to_string(),
        ),
    ]);
    super::lifecycle::validate_config_summary_with_env(&paths, &valid_overrides)
        .expect("valid runtime env overrides must succeed");

    let cases: [(&str, Vec<(&str, &str)>); 9] = [
        (
            "zero default index shards",
            vec![("S3SEARCH_DEFAULT_INDEX_SHARDS", "0")],
        ),
        (
            "excessive default index shards",
            vec![("S3SEARCH_DEFAULT_INDEX_SHARDS", "9999")],
        ),
        (
            "duplicate bucket pool",
            vec![("S3SEARCH_BUCKET_POOL", "b-0,b-0")],
        ),
        ("empty bucket pool", vec![("S3SEARCH_BUCKET_POOL", "")]),
        (
            "invalid filtered query route",
            vec![("S3SEARCH_FILTERED_QUERY_ROUTE", "exact")],
        ),
        (
            "invalid slot protocol",
            vec![("S3SEARCH_SLOT_PROTOCOL", "head")],
        ),
        ("empty slot protocol", vec![("S3SEARCH_SLOT_PROTOCOL", "")]),
        (
            "invalid global tree shard probes",
            vec![("S3SEARCH_GLOBAL_TREE_SHARD_PROBES", "0")],
        ),
        (
            "conflicting tenant bucket pools env and file",
            vec![
                ("S3SEARCH_TENANT_BUCKET_POOLS", "acme=acme-bucket-01"),
                (
                    "S3SEARCH_TENANT_BUCKET_POOLS_FILE",
                    pools_file.path().to_str().unwrap(),
                ),
            ],
        ),
    ];

    for (case_name, vars) in cases {
        let env: BTreeMap<String, String> = vars
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        let err = super::lifecycle::validate_config_summary_with_env(&paths, &env)
            .expect_err(&format!("case '{case_name}' must fail closed"));
        assert!(
            matches!(err, Error::Invalid(_)),
            "case '{case_name}' returned unexpected error: {err:?}"
        );
    }
}

#[test]
fn columnar_rerank_wiring_table_enforces_prereqs_and_config_fallback() {
    use s3v_format::VectorStoragePrecision;
    use std::collections::BTreeMap;

    struct Case<'a> {
        name: &'a str,
        cfg_columnar: Option<&'a str>,
        cfg_hier: bool,
        cfg_compact: &'a str,
        env_vars: &'a [(&'a str, &'a str)],
        expected: std::result::Result<Option<VectorStoragePrecision>, ()>,
    }

    let cases = [
        Case {
            name: "default unset produces None without prereqs",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[],
            expected: Ok(None),
        },
        Case {
            name: "explicit none produces None without prereqs",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[("S3SEARCH_COLUMNAR_RERANK", "none")],
            expected: Ok(None),
        },
        Case {
            name: "f32 succeeds with hierarchical_ivf, local_rerank, and rabitq",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f32"),
            ],
            expected: Ok(Some(VectorStoragePrecision::F32)),
        },
        Case {
            name: "f16 succeeds with hierarchical_ivf, local_rerank, and int8",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "int8"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
            expected: Ok(Some(VectorStoragePrecision::F16)),
        },
        Case {
            name: "falls back to indexing.columnar_rerank config",
            cfg_columnar: Some("f16"),
            cfg_hier: true,
            cfg_compact: "rabitq",
            env_vars: &[("S3SEARCH_CENTROID_LOCAL_RERANK", "1")],
            expected: Ok(Some(VectorStoragePrecision::F16)),
        },
        Case {
            name: "env none overrides indexing.columnar_rerank config",
            cfg_columnar: Some("f16"),
            cfg_hier: true,
            cfg_compact: "rabitq",
            env_vars: &[
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COLUMNAR_RERANK", "none"),
            ],
            expected: Ok(None),
        },
        Case {
            name: "invalid value fails closed",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f64"),
            ],
            expected: Err(()),
        },
        Case {
            name: "missing hierarchical_ivf fails closed",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
            expected: Err(()),
        },
        Case {
            name: "missing local_rerank fails closed",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
            expected: Err(()),
        },
        Case {
            name: "missing compact_encoding fails closed",
            cfg_columnar: None,
            cfg_hier: false,
            cfg_compact: "none",
            env_vars: &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
            expected: Err(()),
        },
    ];

    for case in &cases {
        let mut cfg = crate::config::server::ServerConfig::default();
        cfg.indexing.columnar_rerank = case.cfg_columnar.map(str::to_owned);
        cfg.indexing.hierarchical_ivf = case.cfg_hier;
        cfg.indexing.compact_candidates = case.cfg_compact.to_owned();
        let env: BTreeMap<String, String> = case
            .env_vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let metadata =
            Arc::new(ObjectMetadata::new(backend.clone(), "wiring_columnar_rerank", None).unwrap());
        let store = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metrics = Arc::new(Metrics::default());
        let cpu = Arc::new(Semaphore::new(4));
        let outcome = super::configured_engine_with_resolver(
            &ConfigResolver::new(Some(&cfg), &env),
            metadata,
            store,
            metrics,
            true,
            cpu,
            4,
        );
        match (&case.expected, outcome) {
            (Ok(expected_precision), Ok(engine)) => {
                assert_eq!(
                    engine.columnar_rerank(),
                    *expected_precision,
                    "{}",
                    case.name
                );
            }
            (Err(()), Err(Error::Invalid(_))) => {}
            (expected, actual) => panic!(
                "case '{}' mismatch: expected {:?}, got {:?}",
                case.name,
                expected,
                actual.as_ref().map(|e| e.columnar_rerank())
            ),
        }
    }
}

#[test]
fn validate_config_summary_with_env_table_checks_columnar_rerank_and_worker_threads() {
    use std::collections::BTreeMap;

    let config_file = tempfile::NamedTempFile::new().expect("config temp file");
    std::fs::write(config_file.path(), include_str!("../../config/local.json"))
        .expect("write local config");
    let paths = [config_file.path().to_path_buf()];

    let valid_cases: [(&str, &[(&str, &str)]); 5] = [
        (
            "columnar_rerank none",
            &[("S3SEARCH_COLUMNAR_RERANK", "none")],
        ),
        (
            "columnar_rerank f16 with all prereqs",
            &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
        ),
        ("worker_threads min 1", &[("S3SEARCH_WORKER_THREADS", "1")]),
        ("worker_threads 8", &[("S3SEARCH_WORKER_THREADS", "8")]),
        (
            "worker_threads max 256",
            &[("S3SEARCH_WORKER_THREADS", "256")],
        ),
    ];

    for (name, vars) in valid_cases {
        let env: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        super::lifecycle::validate_config_summary_with_env(&paths, &env)
            .unwrap_or_else(|err| panic!("case '{name}' should validate: {err:?}"));
    }

    let invalid_cases: [(&str, &[(&str, &str)]); 7] = [
        (
            "columnar_rerank invalid value",
            &[("S3SEARCH_COLUMNAR_RERANK", "f64")],
        ),
        (
            "columnar_rerank f16 missing prereqs",
            &[("S3SEARCH_COLUMNAR_RERANK", "f16")],
        ),
        (
            "columnar_rerank f32 missing local_rerank",
            &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_COMPACT_CANDIDATES", "rabitq"),
                ("S3SEARCH_COLUMNAR_RERANK", "f32"),
            ],
        ),
        (
            "columnar_rerank f16 missing compact_candidates",
            &[
                ("S3SEARCH_HIERARCHICAL_IVF", "1"),
                ("S3SEARCH_CENTROID_LOCAL_RERANK", "1"),
                ("S3SEARCH_COLUMNAR_RERANK", "f16"),
            ],
        ),
        ("worker_threads 0", &[("S3SEARCH_WORKER_THREADS", "0")]),
        ("worker_threads 257", &[("S3SEARCH_WORKER_THREADS", "257")]),
        (
            "worker_threads non-numeric",
            &[("S3SEARCH_WORKER_THREADS", "eight")],
        ),
    ];

    for (name, vars) in invalid_cases {
        let env: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let err = super::lifecycle::validate_config_summary_with_env(&paths, &env)
            .expect_err(&format!("case '{name}' must fail closed"));
        assert!(
            matches!(err, Error::Invalid(_)),
            "case '{name}' returned unexpected error: {err:?}"
        );
    }
}

#[test]
fn bulk_load_columnar_rerank_parsing_and_validation_table() {
    use super::bulk_load_cli::{
        BulkLoadAction, parse_bulk_load_args, resolve_bulk_columnar_rerank,
    };
    use super::lifecycle::RuntimeRole;
    use crate::checkpoint::BulkEncoding;
    use s3v_format::VectorStoragePrecision;
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    type ParseColumnarCase<'a> = (
        &'a str,
        &'a [&'a str],
        std::result::Result<Option<Option<VectorStoragePrecision>>, ()>,
    );

    let parse_cases: [ParseColumnarCase<'_>; 7] = [
        (
            "flag omitted",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
            ],
            Ok(None),
        ),
        (
            "columnar-rerank f16",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--columnar-rerank",
                "f16",
            ],
            Ok(Some(Some(VectorStoragePrecision::F16))),
        ),
        (
            "columnar-rerank f32",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--columnar-rerank=f32",
            ],
            Ok(Some(Some(VectorStoragePrecision::F32))),
        ),
        (
            "columnar-rerank none with f32 encoding allowed",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--encoding",
                "f32",
                "--columnar-rerank",
                "none",
            ],
            Ok(Some(None)),
        ),
        (
            "invalid columnar-rerank value rejected",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--columnar-rerank",
                "bf16",
            ],
            Err(()),
        ),
        (
            "no-local-rerank with columnar-rerank f16 rejected",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--no-local-rerank",
                "--columnar-rerank",
                "f16",
            ],
            Err(()),
        ),
        (
            "f32 encoding with columnar-rerank f16 rejected",
            &[
                "bulk-load",
                "--index",
                "docs",
                "--input",
                "synthetic",
                "--count",
                "10",
                "--encoding",
                "f32",
                "--columnar-rerank",
                "f16",
            ],
            Err(()),
        ),
    ];

    for (name, raw_args, expected) in parse_cases {
        let os_args: Vec<OsString> = raw_args.iter().map(OsString::from).collect();
        let outcome = parse_bulk_load_args(&os_args, RuntimeRole::Api);
        match (expected, outcome) {
            (Ok(exp), Ok(Some(BulkLoadAction::Run(parsed)))) => {
                assert_eq!(parsed.columnar_rerank, exp, "{name}");
            }
            (Err(()), Err(Error::Invalid(_))) => {}
            (exp, actual) => panic!("case '{name}' mismatch: expected {exp:?}, got {actual:?}"),
        }
    }

    struct ResolveCase<'a> {
        name: &'a str,
        cli: Option<Option<VectorStoragePrecision>>,
        env_val: Option<&'a str>,
        cfg_val: Option<&'a str>,
        local_rerank: bool,
        encoding: BulkEncoding,
        expected: std::result::Result<Option<VectorStoragePrecision>, ()>,
    }

    let resolve_cases = [
        ResolveCase {
            name: "cli overrides env and config",
            cli: Some(Some(VectorStoragePrecision::F16)),
            env_val: Some("f32"),
            cfg_val: Some("none"),
            local_rerank: true,
            encoding: BulkEncoding::RaBitQ,
            expected: Ok(Some(VectorStoragePrecision::F16)),
        },
        ResolveCase {
            name: "cli none overrides env and config",
            cli: Some(None),
            env_val: Some("f16"),
            cfg_val: Some("f32"),
            local_rerank: false,
            encoding: BulkEncoding::F32,
            expected: Ok(None),
        },
        ResolveCase {
            name: "env fallback beats config",
            cli: None,
            env_val: Some("f16"),
            cfg_val: Some("f32"),
            local_rerank: true,
            encoding: BulkEncoding::Int8,
            expected: Ok(Some(VectorStoragePrecision::F16)),
        },
        ResolveCase {
            name: "config fallback used when cli and env unset",
            cli: None,
            env_val: None,
            cfg_val: Some("f32"),
            local_rerank: true,
            encoding: BulkEncoding::RaBitQ,
            expected: Ok(Some(VectorStoragePrecision::F32)),
        },
        ResolveCase {
            name: "env f16 fails closed when local_rerank is false",
            cli: None,
            env_val: Some("f16"),
            cfg_val: None,
            local_rerank: false,
            encoding: BulkEncoding::RaBitQ,
            expected: Err(()),
        },
        ResolveCase {
            name: "config f16 fails closed when encoding is f32",
            cli: None,
            env_val: None,
            cfg_val: Some("f16"),
            local_rerank: true,
            encoding: BulkEncoding::F32,
            expected: Err(()),
        },
    ];

    for case in &resolve_cases {
        let mut env = BTreeMap::new();
        if let Some(val) = case.env_val {
            env.insert("S3SEARCH_COLUMNAR_RERANK".to_owned(), val.to_owned());
        }
        let mut cfg = crate::config::server::ServerConfig::default();
        cfg.indexing.columnar_rerank = case.cfg_val.map(str::to_owned);
        let resolver = ConfigResolver::new(Some(&cfg), &env);
        let outcome =
            resolve_bulk_columnar_rerank(case.cli, &resolver, case.local_rerank, case.encoding);
        match (&case.expected, outcome) {
            (Ok(exp), Ok(actual)) => assert_eq!(actual, *exp, "{}", case.name),
            (Err(()), Err(Error::Invalid(_))) => {}
            (exp, actual) => panic!(
                "case '{}' mismatch: expected {exp:?}, got {actual:?}",
                case.name
            ),
        }
    }
}

#[test]
fn worker_threads_resolution_table_validates_bounds_and_config_fallback() {
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    let config_file = tempfile::NamedTempFile::new().expect("config temp file");
    std::fs::write(config_file.path(), r#"{"server":{"worker_threads":12}}"#)
        .expect("write config");
    let config_path_str = config_file.path().to_str().unwrap().to_owned();

    type WorkerThreadsCase<'a> = (
        &'a str,
        Vec<OsString>,
        &'a [(&'a str, &'a str)],
        std::result::Result<Option<usize>, ()>,
    );

    let cases: [WorkerThreadsCase<'_>; 10] = [
        ("unset returns None", vec![], &[], Ok(None)),
        (
            "0 rejected",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "0")],
            Err(()),
        ),
        (
            "1 accepted",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "1")],
            Ok(Some(1)),
        ),
        (
            "8 accepted",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "8")],
            Ok(Some(8)),
        ),
        (
            "256 accepted",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "256")],
            Ok(Some(256)),
        ),
        (
            "257 rejected",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "257")],
            Err(()),
        ),
        (
            "invalid string rejected",
            vec![],
            &[("S3SEARCH_WORKER_THREADS", "not-a-number")],
            Err(()),
        ),
        (
            "--config fallback returns server.worker_threads",
            vec![OsString::from("--config"), OsString::from(&config_path_str)],
            &[],
            Ok(Some(12)),
        ),
        (
            "S3SEARCH_CONFIG_FILE fallback returns server.worker_threads",
            vec![],
            &[("S3SEARCH_CONFIG_FILE", config_path_str.as_str())],
            Ok(Some(12)),
        ),
        (
            "env overrides config worker_threads",
            vec![OsString::from("--config"), OsString::from(&config_path_str)],
            &[("S3SEARCH_WORKER_THREADS", "4")],
            Ok(Some(4)),
        ),
    ];

    for (name, args, vars, expected) in cases {
        let env: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let outcome = super::wiring::resolve_worker_threads_from(&args, &env);
        match (expected, outcome) {
            (Ok(exp), Ok(actual)) => assert_eq!(actual, exp, "{name}"),
            (Err(()), Err(Error::Invalid(_))) => {}
            (exp, actual) => panic!("case '{name}' mismatch: expected {exp:?}, got {actual:?}"),
        }
    }
}
