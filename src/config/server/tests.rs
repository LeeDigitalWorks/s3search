use super::*;

const LOCAL_TEMPLATE: &str = include_str!("../../../config/local.json");
const PRODUCTION_TEMPLATE: &str = include_str!("../../../config/production.json");

#[test]
fn default_config_and_starter_templates_validate() {
    let default_cfg = ServerConfig::default();
    assert_eq!(default_cfg.format_version, 1);
    assert_eq!(
        default_cfg.memory.build_page_mib,
        (DEFAULT_PAGE_BUDGET_BYTES / 1024 / 1024) as usize
    );
    default_cfg.validate().expect("default config validates");

    let minimal = ServerConfig::from_json_str("{}").expect("empty object uses V1 defaults");
    assert_eq!(minimal, default_cfg);

    let local = ServerConfig::from_json_str(LOCAL_TEMPLATE).expect("local.json validates");
    assert!(local.storage.local_http);
    assert_eq!(
        local.storage.endpoint.as_deref(),
        Some("http://127.0.0.1:7070")
    );

    let prod = ServerConfig::from_json_str(PRODUCTION_TEMPLATE).expect("production.json validates");
    assert!(!prod.storage.local_http);
    assert!(prod.storage.virtual_hosted);
    assert_eq!(prod.server.read_only, None);
    assert_eq!(prod.maintenance.enabled, None);
}

#[test]
fn rejects_unknown_fields_inline_secrets_and_bad_format_version() {
    let cases: [(&str, &str); 8] = [
        ("unsupported format_version 0", r#"{"format_version": 0}"#),
        ("unsupported format_version 2", r#"{"format_version": 2}"#),
        (
            "top-level unknown field",
            r#"{"format_version": 1, "unknown_flag": true}"#,
        ),
        (
            "inline secret access_key_id in storage",
            r#"{"format_version": 1, "storage": {"access_key_id": "AKIA..."}}"#,
        ),
        (
            "inline secret_access_key in storage",
            r#"{"format_version": 1, "storage": {"secret_access_key": "secret"}}"#,
        ),
        (
            "inline api_credentials_file in server",
            r#"{"format_version": 1, "server": {"api_credentials_file": "/tmp/creds.json"}}"#,
        ),
        (
            "endpoint with userinfo credentials",
            r#"{"format_version": 1, "storage": {"endpoint": "https://user:pass@sfo3.digitaloceanspaces.com"}}"#,
        ),
        (
            "webhook with userinfo credentials",
            r#"{"format_version": 1, "metering": {"enabled": true, "sink": "webhook", "webhook_url": "https://user:secret@example.com/hook"}}"#,
        ),
    ];

    for (case_name, json) in cases {
        assert!(
            ServerConfig::from_json_str(json).is_err(),
            "{case_name} must be rejected"
        );
    }
}

#[test]
fn enforces_local_http_loopback_and_section_bounds() {
    let cases = [
        (
            "local_http true without endpoint allowed",
            r#"{"storage": {"local_http": true}}"#,
            true,
        ),
        (
            "local_http true with 127.0.0.1 allowed",
            r#"{"storage": {"local_http": true, "endpoint": "http://127.0.0.1:7070"}}"#,
            true,
        ),
        (
            "local_http true with localhost allowed",
            r#"{"storage": {"local_http": true, "endpoint": "http://localhost:7070"}}"#,
            true,
        ),
        (
            "local_http true with ::1 allowed",
            r#"{"storage": {"local_http": true, "endpoint": "http://[::1]:7070"}}"#,
            true,
        ),
        (
            "local_http true with non-loopback domain rejected",
            r#"{"storage": {"local_http": true, "endpoint": "http://sfo3.digitaloceanspaces.com"}}"#,
            false,
        ),
        (
            "local_http true with non-loopback IP rejected",
            r#"{"storage": {"local_http": true, "endpoint": "http://10.0.0.5:7070"}}"#,
            false,
        ),
        (
            "local_http false with plain http rejected",
            r#"{"storage": {"local_http": false, "endpoint": "http://127.0.0.1:7070"}}"#,
            false,
        ),
        (
            "policy_enforce true rejected",
            r#"{"server": {"policy_enforce": true}}"#,
            false,
        ),
        (
            "invalid server.listen rejected",
            r#"{"server": {"listen": "not-an-addr"}}"#,
            false,
        ),
        (
            "http max_requests > max_connections rejected",
            r#"{"http": {"max_requests": 32, "max_connections": 16}}"#,
            false,
        ),
        (
            "memory unknown legacy compact_workspace_mib rejected",
            r#"{"memory": {"compact_workspace_mib": 64}}"#,
            false,
        ),
        (
            "memory unknown legacy decoded_wal_batch_mib rejected",
            r#"{"memory": {"decoded_wal_batch_mib": 64}}"#,
            false,
        ),
        (
            "memory unified budgets accepted",
            r#"{"memory": {"ann_query_workspace_mib": 128, "decoded_value_mib": 128}}"#,
            true,
        ),
        (
            "cache unknown legacy disk_policy rejected",
            r#"{"cache": {"disk_policy": "s3-fifo"}}"#,
            false,
        ),
        (
            "cache disk_concurrency 0 out of bounds rejected",
            r#"{"cache": {"disk_concurrency": 0}}"#,
            false,
        ),
        (
            "cache disk_concurrency 1 lower bound accepted",
            r#"{"cache": {"disk_concurrency": 1}}"#,
            true,
        ),
        (
            "cache disk_concurrency 128 upper bound accepted",
            r#"{"cache": {"disk_concurrency": 128}}"#,
            true,
        ),
        (
            "cache disk_concurrency 129 out of bounds rejected",
            r#"{"cache": {"disk_concurrency": 129}}"#,
            false,
        ),
        (
            "cache empty lexical_dir rejected",
            r#"{"cache": {"lexical_dir": ""}}"#,
            false,
        ),
        (
            "cache disk_persistent and lexical_dir accepted",
            r#"{"cache": {"disk_dir": "/var/cache/s3search", "disk_persistent": true, "lexical_dir": "/var/cache/s3search-lex"}}"#,
            true,
        ),
        (
            "wal rollup_interval 32 upper bound accepted",
            r#"{"wal": {"rollup_interval": 32}}"#,
            true,
        ),
        (
            "wal rollup_interval 33 out of bounds rejected",
            r#"{"wal": {"rollup_interval": 33}}"#,
            false,
        ),
        (
            "wal rollup_interval 65 out of bounds rejected",
            r#"{"wal": {"rollup_interval": 65}}"#,
            false,
        ),
        (
            "group_commit enabled with zero wait_ms rejected",
            r#"{"group_commit": {"enabled": true, "wait_ms": 0}}"#,
            false,
        ),
        (
            "group_commit opportunistic requires positive idle_fill_ms",
            r#"{"group_commit": {"enabled": true, "policy": "opportunistic", "wait_ms": 20, "idle_fill_ms": 0}}"#,
            false,
        ),
        (
            "maintenance lease_ttl_ms 500 rejected",
            r#"{"maintenance": {"writer_lease_ttl_ms": 500}}"#,
            false,
        ),
        (
            "indexing scaled_posting_reuse without scaled_flat_centroids rejected",
            r#"{"indexing": {"scaled_posting_reuse": true}}"#,
            false,
        ),
        (
            "indexing scaled_flat_centroids with int8 accepted",
            r#"{"indexing": {"scaled_flat_centroids": true, "compact_candidates": "int8"}}"#,
            true,
        ),
        (
            "indexing scaled_flat_centroids with one_bit rejected",
            r#"{"indexing": {"scaled_flat_centroids": true, "compact_candidates": "one_bit"}}"#,
            false,
        ),
        (
            "indexing scaled_posting_reuse with int8 rejected",
            r#"{"indexing": {"scaled_flat_centroids": true, "scaled_posting_reuse": true, "compact_candidates": "int8"}}"#,
            false,
        ),
        (
            "indexing compact_candidates one_bit accepted",
            r#"{"indexing": {"compact_candidates": "one_bit"}}"#,
            true,
        ),
        (
            "indexing compact_candidates one-bit accepted",
            r#"{"indexing": {"compact_candidates": "one-bit"}}"#,
            true,
        ),
        (
            "cache prewarm_on_publish false accepted",
            r#"{"cache": {"prewarm_on_publish": false}}"#,
            true,
        ),
        (
            "metering enabled with sink none rejected",
            r#"{"metering": {"enabled": true, "sink": "none"}}"#,
            false,
        ),
    ];

    for (case_name, json, expect_ok) in cases {
        let parsed = ServerConfig::from_json_str(json);
        assert_eq!(
            parsed.is_ok(),
            expect_ok,
            "case `{case_name}` unexpected result: {parsed:?}"
        );
    }
}

#[test]
fn precedence_is_default_lt_config_lt_synthetic_env() {
    let config = ServerConfig::from_json_str(
        r#"{
            "format_version": 1,
            "server": {
                "listen": "127.0.0.1:4000",
                "region": "nyc3",
                "read_only": true
            },
            "storage": {
                "endpoint": "https://nyc3.digitaloceanspaces.com",
                "bucket": "cfg-bucket",
                "virtual_hosted": true
            },
            "http": {
                "max_connections": 128,
                "max_requests": 32,
                "max_cold_requests": 12,
                "max_waiting_queries": 16,
                "reserved_vector_reads": 4
            },
            "engine": {
                "max_operations": 40,
                "max_cpu_tasks": 24,
                "max_background_operations": 4
            }
        }"#,
    )
    .expect("config validates");

    // 1. Without env overrides, Config values beat compiled V1 defaults.
    let empty_env: BTreeMap<String, String> = BTreeMap::new();
    let cfg_only = ConfigResolver::new(Some(&config), &empty_env);
    assert_eq!(
        cfg_only
            .required(
                "S3SEARCH_API_LISTEN",
                cfg_only.config().server.listen.as_deref()
            )
            .unwrap(),
        "127.0.0.1:4000"
    );
    assert_eq!(
        cfg_only
            .optional_flag("S3SEARCH_API_READ_ONLY", cfg_only.config().server.read_only)
            .unwrap(),
        Some(true)
    );
    assert!(
        cfg_only
            .flag(
                "S3SEARCH_VIRTUAL_HOSTED",
                cfg_only.config().storage.virtual_hosted
            )
            .unwrap()
    );
    let http = cfg_only.resolve_http_limits().unwrap();
    assert_eq!(http.connections, 128);
    assert_eq!(http.requests, 32);
    let engine = cfg_only.resolve_engine_limits(24).unwrap();
    assert_eq!(engine.operations, 40);

    // 2. Explicit synthetic env overrides beat both Config and V1 defaults.
    let env = BTreeMap::from([
        (
            "S3SEARCH_API_LISTEN".to_string(),
            "0.0.0.0:9091".to_string(),
        ),
        ("S3SEARCH_API_READ_ONLY".to_string(), "0".to_string()),
        ("S3SEARCH_VIRTUAL_HOSTED".to_string(), "0".to_string()),
        ("S3SEARCH_HTTP_MAX_REQUESTS".to_string(), "64".to_string()),
        ("S3SEARCH_MAX_OPERATIONS".to_string(), "96".to_string()),
    ]);
    let overridden = ConfigResolver::new(Some(&config), &env);
    assert_eq!(
        overridden
            .required(
                "S3SEARCH_API_LISTEN",
                overridden.config().server.listen.as_deref()
            )
            .unwrap(),
        "0.0.0.0:9091"
    );
    assert_eq!(
        overridden
            .optional_flag(
                "S3SEARCH_API_READ_ONLY",
                overridden.config().server.read_only
            )
            .unwrap(),
        Some(false)
    );
    assert!(
        !overridden
            .flag(
                "S3SEARCH_VIRTUAL_HOSTED",
                overridden.config().storage.virtual_hosted
            )
            .unwrap()
    );
    let http_overridden = overridden.resolve_http_limits().unwrap();
    assert_eq!(http_overridden.requests, 64);
    assert_eq!(http_overridden.connections, 128);
    let engine_overridden = overridden.resolve_engine_limits(24).unwrap();
    assert_eq!(engine_overridden.operations, 96);
}

#[test]
fn load_from_path_enforces_size_limit_and_returns_sanitized_summary() {
    let temp = tempfile::NamedTempFile::new().expect("temp file");
    std::fs::write(temp.path(), LOCAL_TEMPLATE).expect("write local template");
    let loaded = ServerConfig::load_from_path(temp.path()).expect("load valid config");
    let summary_json = serde_json::to_value(loaded.sanitized_summary()).expect("serialize");
    assert_eq!(summary_json["valid"], serde_json::json!(true));
    assert_eq!(summary_json["format_version"], serde_json::json!(1));
    assert_eq!(
        summary_json["config"]["storage"]["bucket"],
        serde_json::json!("s3search-local")
    );

    let oversized = tempfile::NamedTempFile::new().expect("oversized temp file");
    let huge = vec![b' '; MAX_PRIVATE_PROFILE_BYTES + 1];
    std::fs::write(oversized.path(), huge).expect("write oversized file");
    assert!(ServerConfig::load_from_path(oversized.path()).is_err());
}

#[test]
fn high_concurrency_http_engine_and_pool_bounds_and_rejections() {
    let valid_high = r#"{
        "storage": {"pool_max_idle_per_host": 512},
        "http": {
            "max_connections": 4096,
            "max_requests": 512,
            "max_cold_requests": 64,
            "max_waiting_queries": 512,
            "reserved_vector_reads": 32
        },
        "engine": {"max_operations": 512}
    }"#;
    let parsed = ServerConfig::from_json_str(valid_high).expect("high-concurrency limits valid");
    let empty = BTreeMap::new();
    let resolver = ConfigResolver::new(Some(&parsed), &empty);
    let http = resolver.resolve_http_limits().unwrap();
    assert_eq!(http.connections, 4096);
    assert_eq!(http.requests, 512);
    let engine = resolver.resolve_engine_limits(32).unwrap();
    assert_eq!(engine.operations, 512);

    for (case_name, json) in [
        (
            "http max_connections > 16384 rejected",
            r#"{"http": {"max_connections": 16385, "max_requests": 512}}"#,
        ),
        (
            "http max_requests > 1024 rejected",
            r#"{"http": {"max_connections": 2048, "max_requests": 1025}}"#,
        ),
        (
            "engine max_operations > 1024 rejected",
            r#"{"engine": {"max_operations": 1025}}"#,
        ),
        (
            "storage pool_max_idle_per_host > 1024 rejected",
            r#"{"storage": {"pool_max_idle_per_host": 1025}}"#,
        ),
    ] {
        assert!(
            matches!(ServerConfig::from_json_str(json), Err(Error::Invalid(_))),
            "{case_name}"
        );
    }
}

#[test]
fn bundled_server_config_profiles_load_and_validate() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "config/local.json",
        "config/production.json",
        "config/profiles/small-2vcpu.json",
        "config/profiles/medium-8vcpu.json",
        "config/profiles/large-32vcpu.json",
    ] {
        let path = manifest_dir.join(rel);
        let cfg = ServerConfig::load_from_path(&path)
            .unwrap_or_else(|err| panic!("failed to validate {rel}: {err}"));
        assert_eq!(cfg.format_version, SERVER_CONFIG_FORMAT_VERSION);
    }
}

#[test]
fn observability_section_validation_and_env_precedence() {
    let cfg = ServerConfig::from_json_str(
        r#"{
            "observability": {
                "prometheus_enabled": false,
                "log_sink": "stdout_json",
                "opensearch_index_prefix": "enterprise-audit",
                "service_name": "s3search-prod"
            }
        }"#,
    )
    .expect("valid stdout observability config");
    let empty: BTreeMap<String, String> = BTreeMap::new();
    let resolved = ConfigResolver::new(Some(&cfg), &empty)
        .resolve_observability()
        .expect("resolve config values");
    assert!(!resolved.prometheus_enabled);
    assert_eq!(resolved.log_sink, "stdout_json");
    assert_eq!(resolved.opensearch_index_prefix, "enterprise-audit");
    assert_eq!(resolved.service_name, "s3search-prod");

    let env: BTreeMap<String, String> = BTreeMap::from([
        (
            String::from("S3SEARCH_OBSERVABILITY_PROMETHEUS_ENABLED"),
            String::from("1"),
        ),
        (
            String::from("S3SEARCH_OBSERVABILITY_LOG_SINK"),
            String::from("opensearch_bulk"),
        ),
        (
            String::from("S3SEARCH_OBSERVABILITY_OPENSEARCH_URL"),
            String::from("https://opensearch.internal:9200"),
        ),
        (
            String::from("S3SEARCH_OBSERVABILITY_OTLP_ENDPOINT"),
            String::from("http://127.0.0.1:4318/v1/traces"),
        ),
        (
            String::from("S3SEARCH_OBSERVABILITY_SERVICE_NAME"),
            String::from("s3search-eu-west"),
        ),
    ]);
    let overridden = ConfigResolver::new(Some(&cfg), &env)
        .resolve_observability()
        .expect("resolve env overrides");
    assert!(overridden.prometheus_enabled);
    assert_eq!(overridden.log_sink, "opensearch_bulk");
    assert_eq!(
        overridden.opensearch_url.as_deref(),
        Some("https://opensearch.internal:9200")
    );
    assert_eq!(
        overridden.otlp_endpoint.as_deref(),
        Some("http://127.0.0.1:4318/v1/traces")
    );
    assert_eq!(overridden.service_name, "s3search-eu-west");

    for (case_name, json) in [
        (
            "unknown sink rejected",
            r#"{"observability": {"log_sink": "syslog"}}"#,
        ),
        (
            "opensearch_bulk without url rejected",
            r#"{"observability": {"log_sink": "opensearch_bulk"}}"#,
        ),
        (
            "non-loopback plaintext opensearch url rejected",
            r#"{"observability": {"log_sink": "opensearch_bulk", "opensearch_url": "http://opensearch.internal:9200"}}"#,
        ),
        (
            "non-loopback plaintext otlp endpoint rejected",
            r#"{"observability": {"otlp_endpoint": "http://otel.internal:4318/v1/traces"}}"#,
        ),
        (
            "inline credentials in opensearch url rejected",
            r#"{"observability": {"log_sink": "opensearch_bulk", "opensearch_url": "https://user:pass@opensearch.internal:9200"}}"#,
        ),
        (
            "queue_capacity below batch_size rejected",
            r#"{"observability": {"batch_size": 128, "queue_capacity": 64}}"#,
        ),
    ] {
        assert!(
            matches!(ServerConfig::from_json_str(json), Err(Error::Invalid(_))),
            "{case_name}"
        );
    }
}

#[test]
fn startup_prewarm_and_hedged_get_bounds_validate() {
    for valid in [
        r#"{"storage":{"immutable_get_hedge_ms":0},"cache":{"startup_prewarm_indexes":0}}"#,
        r#"{"storage":{"immutable_get_hedge_ms":20},"cache":{"startup_prewarm_indexes":1}}"#,
        r#"{"storage":{"immutable_get_hedge_ms":150},"cache":{"startup_prewarm_indexes":16}}"#,
        r#"{"storage":{"immutable_get_hedge_ms":5000},"cache":{"startup_prewarm_indexes":256}}"#,
    ] {
        assert!(ServerConfig::from_json_str(valid).is_ok(), "{valid}");
    }
    for invalid in [
        r#"{"storage":{"immutable_get_hedge_ms":1}}"#,
        r#"{"storage":{"immutable_get_hedge_ms":19}}"#,
        r#"{"storage":{"immutable_get_hedge_ms":5001}}"#,
        r#"{"cache":{"startup_prewarm_indexes":257}}"#,
    ] {
        assert!(
            matches!(ServerConfig::from_json_str(invalid), Err(Error::Invalid(_))),
            "{invalid}"
        );
    }
}

#[test]
fn cross_section_invariants_and_risky_ratio_warnings_validate() {
    for (case_name, json, expected_ok) in [
        (
            "per_tenant_mib equal to checkpoint_mib allowed",
            r#"{"cache":{"checkpoint_mib":256,"per_tenant_mib":256}}"#,
            true,
        ),
        (
            "per_tenant_mib greater than checkpoint_mib rejected",
            r#"{"cache":{"checkpoint_mib":128,"per_tenant_mib":256}}"#,
            false,
        ),
        (
            "disk_min_free_mib equal to disk_mib rejected",
            r#"{"cache":{"disk_mib":256,"disk_min_free_mib":256}}"#,
            false,
        ),
        (
            "disk_min_free_mib above disk_mib rejected",
            r#"{"cache":{"disk_mib":256,"disk_min_free_mib":512}}"#,
            false,
        ),
        (
            "disk_min_free_mib below disk_mib accepted",
            r#"{"cache":{"disk_mib":256,"disk_min_free_mib":128}}"#,
            true,
        ),
        (
            "non-loopback metrics_listen with readiness_object rejected",
            r#"{"server":{"metrics_listen":"0.0.0.0:9108"},"storage":{"readiness_object":"health/ready"}}"#,
            false,
        ),
        (
            "loopback metrics_listen with readiness_object accepted",
            r#"{"server":{"metrics_listen":"127.0.0.1:9108"},"storage":{"readiness_object":"health/ready"}}"#,
            true,
        ),
        (
            "non-loopback metrics_listen without readiness_object accepted",
            r#"{"server":{"metrics_listen":"0.0.0.0:9108"}}"#,
            true,
        ),
    ] {
        assert_eq!(
            ServerConfig::from_json_str(json).is_ok(),
            expected_ok,
            "{case_name}"
        );
    }

    let clean = ServerConfig::default();
    assert!(clean.sanitized_summary().warnings.is_empty());

    let risky = ServerConfig::from_json_str(
        r#"{"http":{"max_requests":512,"max_connections":1024},"engine":{"max_operations":64},"storage":{"pool_max_idle_per_host":0}}"#,
    )
    .expect("risky ratios emit warnings without failing validation");
    let summary = risky.sanitized_summary();
    assert_eq!(summary.warnings.len(), 2);
    assert!(
        summary
            .warnings
            .iter()
            .any(|w| w.contains("http.max_requests"))
    );
    assert!(
        summary
            .warnings
            .iter()
            .any(|w| w.contains("pool_max_idle_per_host"))
    );
}

#[test]
fn layered_json_config_merges_left_to_right_and_validates_native_api_limits() {
    let merged = ServerConfig::from_json_layers(&[
        r#"{
            "format_version": 1,
            "server": {"listen": "0.0.0.0:8081", "region": "us-east-1"},
            "storage": {"bucket": "base-bucket", "virtual_hosted": true, "pool_max_idle_per_host": 64},
            "native_api": {"max_query_batch": 16, "default_list_namespaces_limit": 25, "max_list_namespaces_limit": 100}
        }"#,
        r#"{
            "storage": {"bucket": "prod-bucket"},
            "native_api": {"max_query_batch": 32, "default_eventual_max_staleness_ms": 3500}
        }"#,
        r#"{
            "server": {"region": "sfo3"},
            "storage": {"endpoint": "https://sfo3.digitaloceanspaces.com", "region": "sfo3"}
        }"#,
    ])
    .expect("layered merge succeeds");

    assert_eq!(merged.server.listen.as_deref(), Some("0.0.0.0:8081"));
    assert_eq!(merged.server.region.as_deref(), Some("sfo3"));
    assert_eq!(merged.storage.bucket.as_deref(), Some("prod-bucket"));
    assert_eq!(
        merged.storage.endpoint.as_deref(),
        Some("https://sfo3.digitaloceanspaces.com")
    );
    assert_eq!(merged.storage.pool_max_idle_per_host, Some(64));
    assert_eq!(merged.native_api.max_query_batch, 32);
    assert_eq!(merged.native_api.default_list_namespaces_limit, 25);
    assert_eq!(merged.native_api.default_eventual_max_staleness_ms, 3500);

    // Unknown fields and mismatched format_version in overlays must fail closed.
    for bad in [
        vec![r#"{"format_version":1}"#, r#"{"native_api":{"bogus":1}}"#],
        vec![r#"{"format_version":1}"#, r#"{"format_version":2}"#],
        vec![
            r#"{"native_api":{"default_list_namespaces_limit":150,"max_list_namespaces_limit":100}}"#,
        ],
        vec![r#"{"native_api":{"default_pinned_limit":65,"max_pinned_limit":64}}"#],
    ] {
        assert!(
            matches!(ServerConfig::from_json_layers(&bad), Err(Error::Invalid(_))),
            "expected rejection for {bad:?}"
        );
    }
}

#[test]
fn straggler_hedge_section_defaults_disabled_validates_bounds_and_resolves_env() {
    let defaults = ServerConfig::default();
    assert!(!defaults.indexing.straggler_hedge.enabled);
    assert_eq!(defaults.indexing.straggler_hedge.min_hedge_delay_ms, 5);
    assert_eq!(defaults.indexing.straggler_hedge.max_hedge_delay_ms, 250);
    assert_eq!(
        defaults.indexing.straggler_hedge.ewma_multiplier_bps,
        20_000
    );
    assert_eq!(defaults.indexing.straggler_hedge.ewma_half_life_ms, 2_000);
    assert_eq!(defaults.indexing.straggler_hedge.max_hedges_per_request, 2);
    assert_eq!(
        defaults.indexing.straggler_hedge.max_global_inflight_hedges,
        8
    );
    assert_eq!(defaults.indexing.straggler_hedge.max_queue_delay_ms, 2);
    assert_eq!(defaults.indexing.straggler_hedge.min_headroom_pct, 50);

    let empty_env = BTreeMap::<String, String>::new();
    let default_resolved = ConfigResolver::new(Some(&defaults), &empty_env)
        .resolve_straggler_hedge_config()
        .expect("default straggler hedge resolves");
    assert_eq!(
        default_resolved,
        crate::engine::StragglerHedgeConfig::default()
    );

    let configured = ServerConfig::from_json_str(
        r#"{
            "indexing": {
                "straggler_hedge": {
                    "enabled": true,
                    "min_hedge_delay_ms": 1,
                    "max_hedge_delay_ms": 30000,
                    "ewma_multiplier_bps": 10000,
                    "ewma_half_life_ms": 100,
                    "max_hedges_per_request": 16,
                    "max_global_inflight_hedges": 256,
                    "max_queue_delay_ms": 0,
                    "min_headroom_pct": 100
                }
            }
        }"#,
    )
    .expect("valid boundary straggler hedge config");
    let resolved_cfg = ConfigResolver::new(Some(&configured), &empty_env)
        .resolve_straggler_hedge_config()
        .expect("boundary straggler hedge resolves");
    assert!(resolved_cfg.enabled);
    assert_eq!(resolved_cfg.min_hedge_delay, Duration::from_millis(1));
    assert_eq!(resolved_cfg.max_hedge_delay, Duration::from_millis(30_000));
    assert_eq!(resolved_cfg.ewma_multiplier_bps, 10_000);
    assert_eq!(resolved_cfg.ewma_half_life_ms, 100);
    assert_eq!(resolved_cfg.max_hedges_per_request, 16);
    assert_eq!(resolved_cfg.max_global_inflight_hedges, 256);
    assert_eq!(resolved_cfg.max_queue_delay, Duration::ZERO);
    assert_eq!(resolved_cfg.min_headroom_pct, 100);

    for (case_name, json) in [
        (
            "min_hedge_delay_ms below 1",
            r#"{"indexing":{"straggler_hedge":{"min_hedge_delay_ms":0}}}"#,
        ),
        (
            "min_hedge_delay_ms above 5000",
            r#"{"indexing":{"straggler_hedge":{"min_hedge_delay_ms":5001}}}"#,
        ),
        (
            "max_hedge_delay_ms above 30000",
            r#"{"indexing":{"straggler_hedge":{"max_hedge_delay_ms":30001}}}"#,
        ),
        (
            "max_hedge_delay_ms below min_hedge_delay_ms",
            r#"{"indexing":{"straggler_hedge":{"min_hedge_delay_ms":50,"max_hedge_delay_ms":25}}}"#,
        ),
        (
            "ewma_multiplier_bps below 10000",
            r#"{"indexing":{"straggler_hedge":{"ewma_multiplier_bps":9999}}}"#,
        ),
        (
            "ewma_multiplier_bps above 200000",
            r#"{"indexing":{"straggler_hedge":{"ewma_multiplier_bps":200001}}}"#,
        ),
        (
            "ewma_half_life_ms below 100",
            r#"{"indexing":{"straggler_hedge":{"ewma_half_life_ms":99}}}"#,
        ),
        (
            "ewma_half_life_ms above 60000",
            r#"{"indexing":{"straggler_hedge":{"ewma_half_life_ms":60001}}}"#,
        ),
        (
            "max_hedges_per_request below 1",
            r#"{"indexing":{"straggler_hedge":{"max_hedges_per_request":0}}}"#,
        ),
        (
            "max_hedges_per_request above 16",
            r#"{"indexing":{"straggler_hedge":{"max_hedges_per_request":17}}}"#,
        ),
        (
            "max_global_inflight_hedges below 1",
            r#"{"indexing":{"straggler_hedge":{"max_global_inflight_hedges":0}}}"#,
        ),
        (
            "max_global_inflight_hedges above 256",
            r#"{"indexing":{"straggler_hedge":{"max_global_inflight_hedges":257}}}"#,
        ),
        (
            "max_queue_delay_ms above 1000",
            r#"{"indexing":{"straggler_hedge":{"max_queue_delay_ms":1001}}}"#,
        ),
        (
            "min_headroom_pct above 100",
            r#"{"indexing":{"straggler_hedge":{"min_headroom_pct":101}}}"#,
        ),
        (
            "unknown field rejected",
            r#"{"indexing":{"straggler_hedge":{"bogus":1}}}"#,
        ),
    ] {
        assert!(
            matches!(ServerConfig::from_json_str(json), Err(Error::Invalid(_))),
            "{case_name}: {json}"
        );
    }

    let env = BTreeMap::from([
        ("S3SEARCH_STRAGGLER_HEDGE_ENABLED".into(), "0".into()),
        ("S3SEARCH_STRAGGLER_HEDGE_MIN_DELAY_MS".into(), "12".into()),
        ("S3SEARCH_STRAGGLER_HEDGE_MAX_DELAY_MS".into(), "80".into()),
        (
            "S3SEARCH_STRAGGLER_HEDGE_EWMA_MULTIPLIER_BPS".into(),
            "25000".into(),
        ),
        (
            "S3SEARCH_STRAGGLER_HEDGE_EWMA_HALF_LIFE_MS".into(),
            "1500".into(),
        ),
        (
            "S3SEARCH_STRAGGLER_HEDGE_MAX_PER_REQUEST".into(),
            "3".into(),
        ),
        (
            "S3SEARCH_STRAGGLER_HEDGE_MAX_GLOBAL_INFLIGHT".into(),
            "12".into(),
        ),
        (
            "S3SEARCH_STRAGGLER_HEDGE_MAX_QUEUE_DELAY_MS".into(),
            "4".into(),
        ),
        (
            "S3SEARCH_STRAGGLER_HEDGE_MIN_HEADROOM_PCT".into(),
            "60".into(),
        ),
    ]);
    let overridden = ConfigResolver::new(Some(&configured), &env)
        .resolve_straggler_hedge_config()
        .expect("env override resolves");
    assert!(!overridden.enabled);
    assert_eq!(overridden.min_hedge_delay, Duration::from_millis(12));
    assert_eq!(overridden.max_hedge_delay, Duration::from_millis(80));
    assert_eq!(overridden.ewma_multiplier_bps, 25_000);
    assert_eq!(overridden.ewma_half_life_ms, 1_500);
    assert_eq!(overridden.max_hedges_per_request, 3);
    assert_eq!(overridden.max_global_inflight_hedges, 12);
    assert_eq!(overridden.max_queue_delay, Duration::from_millis(4));
    assert_eq!(overridden.min_headroom_pct, 60);

    let inverted_env = BTreeMap::from([
        ("S3SEARCH_STRAGGLER_HEDGE_MIN_DELAY_MS".into(), "90".into()),
        ("S3SEARCH_STRAGGLER_HEDGE_MAX_DELAY_MS".into(), "80".into()),
    ]);
    assert!(matches!(
        ConfigResolver::new(Some(&configured), &inverted_env).resolve_straggler_hedge_config(),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn resolve_local_admission_config_validates_wfq_and_http_headroom() {
    let empty = BTreeMap::new();
    assert!(
        ConfigResolver::new(None, &empty)
            .resolve_local_admission_config(256, 32)
            .unwrap()
            .is_none()
    );
    // Default HTTP limit (16, reserved=2 -> non_read=14) scales proportionally rather than collapsing to 1.
    let default_enabled = BTreeMap::from([("S3SEARCH_ADMISSION_ENABLED".into(), "1".into())]);
    let def_settings = ConfigResolver::new(None, &default_enabled)
        .resolve_local_admission_config(16, 2)
        .unwrap()
        .expect("default enabled admission config");
    assert_eq!(def_settings.wfq.shared_foreground_concurrency, 10);
    assert!(def_settings.wfq.shared_foreground_concurrency < 14);
    assert_eq!(def_settings.wfq.default_reserved_concurrency, 8);

    let enabled = BTreeMap::from([
        ("S3SEARCH_ADMISSION_ENABLED".into(), "1".into()),
        (
            "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY".into(),
            "160".into(),
        ),
        (
            "S3SEARCH_ADMISSION_WFQ_RESERVED_CONCURRENCY".into(),
            "16".into(),
        ),
        (
            "S3SEARCH_ADMISSION_TENANT_FOREGROUND_CONCURRENCY".into(),
            "128".into(),
        ),
        (
            "S3SEARCH_ADMISSION_PER_CREDENTIAL_CONCURRENCY".into(),
            "96".into(),
        ),
    ]);
    let settings = ConfigResolver::new(None, &enabled)
        .resolve_local_admission_config(256, 32)
        .unwrap()
        .expect("enabled admission config");
    assert_eq!(settings.wfq.shared_foreground_concurrency, 160);
    assert_eq!(settings.wfq.default_reserved_concurrency, 16);
    assert_eq!(settings.policy.tenant_foreground_concurrency, 128);
    assert_eq!(settings.per_credential_concurrency, Some(96));

    // shared_foreground_concurrency >= http_requests or >= non_read_limit must be rejected.
    let too_high = BTreeMap::from([
        ("S3SEARCH_ADMISSION_ENABLED".into(), "1".into()),
        (
            "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY".into(),
            "256".into(),
        ),
    ]);
    assert!(matches!(
        ConfigResolver::new(None, &too_high).resolve_local_admission_config(256, 32),
        Err(Error::Invalid(_))
    ));
    let exceeds_non_read = BTreeMap::from([
        ("S3SEARCH_ADMISSION_ENABLED".into(), "1".into()),
        (
            "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY".into(),
            "48".into(),
        ),
    ]);
    assert!(matches!(
        ConfigResolver::new(None, &exceeds_non_read).resolve_local_admission_config(64, 16),
        Err(Error::Invalid(_))
    ));

    // Excess rate/burst mismatch must be rejected.
    let mismatch = BTreeMap::from([
        ("S3SEARCH_ADMISSION_ENABLED".into(), "1".into()),
        (
            "S3SEARCH_ADMISSION_WFQ_EXCESS_UNITS_PER_WINDOW".into(),
            "1000".into(),
        ),
    ]);
    assert!(matches!(
        ConfigResolver::new(None, &mismatch).resolve_local_admission_config(256, 32),
        Err(Error::Invalid(_))
    ));
}
