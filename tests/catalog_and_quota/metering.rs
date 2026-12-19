use async_trait::async_trait;
use axum::{Router, body::Bytes, http::HeaderMap, routing::post};
use object_store::memory::InMemory;
use s3search::{
    Result,
    api::{
        Api, ApiConfig, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeGetRequest, NativeQueryBatchItem,
            NativeQueryMode, NativeQueryOptions, NativeQueryRequest, NativeUpsertRequest,
        },
    },
    catalog::ObjectCatalog,
    config::ServerConfig,
    engine::{Engine, Principal, ReadConsistency},
    metadata::object::ObjectMetadata,
    metering::{
        CONSISTENCY_STRONG, HttpWebhookSink, InMemoryRollupSink, JsonlFileSink, MeteringSink,
        SURFACE_NATIVE, SURFACE_S3VECTORS, UsageEvent, UsageMeter, deterministic_event_id,
    },
    metrics::Metrics,
    metrics::MetricsServer,
    model::{Document, IndexSchema, Metric},
    quota::QuotaUsage,
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{net::TcpListener, sync::Notify};

struct BlockingSink {
    started: Arc<Notify>,
    release: Arc<Notify>,
    delivered: Mutex<Vec<UsageEvent>>,
}

impl BlockingSink {
    fn new() -> (Self, Arc<Notify>, Arc<Notify>) {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        (
            Self {
                started: started.clone(),
                release: release.clone(),
                delivered: Mutex::new(Vec::new()),
            },
            started,
            release,
        )
    }

    fn delivered_ids(&self) -> Vec<String> {
        self.delivered
            .lock()
            .expect("delivered lock")
            .iter()
            .map(|e| e.event_id.clone())
            .collect()
    }
}

#[async_trait]
impl MeteringSink for BlockingSink {
    async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
        self.started.notify_one();
        self.release.notified().await;
        self.delivered
            .lock()
            .expect("delivered lock")
            .extend_from_slice(events);
        Ok(())
    }
}

fn synthetic_event(request_id: &str, op: &'static str, chunk: usize, bytes: u64) -> UsageEvent {
    UsageEvent {
        event_id: deterministic_event_id(request_id, op, chunk),
        timestamp_ms: 1_700_000_000_000,
        tenant_id: "tenant-alpha".into(),
        index_id: Some("idx-1".into()),
        api_surface: SURFACE_S3VECTORS,
        operation: op,
        status_code: 200,
        written_bytes: bytes,
        written_vectors: 1,
        queried_bytes: 0,
        scanned_vectors: 0,
        lexical_docs_scored: 0,
        consistency: CONSISTENCY_STRONG,
        storage_logical_bytes: None,
        physical_gets: None,
        storage_bytes_read: None,
        cache_hits: None,
        reranked_rows: None,
    }
}

async fn setup_metered_api(
    sink: Arc<dyn MeteringSink>,
) -> (Arc<Api>, Arc<UsageMeter>, Arc<Metrics>) {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "metering-test", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "metering-test", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs));
    let metrics = engine.metrics();
    let meter =
        Arc::new(UsageMeter::new(sink, metrics.clone(), 4, 64, Duration::from_secs(60)).unwrap());
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "metering-writer-1".into(),
            },
        )
        .unwrap()
        .with_usage_meter(meter.clone()),
    );
    (api, meter, metrics)
}

#[tokio::test]
async fn stalled_sink_drops_excess_events_without_blocking_and_updates_fixed_metrics() {
    let metrics = Arc::new(Metrics::default());
    let (sink, started, release) = BlockingSink::new();
    let sink = Arc::new(sink);
    let meter =
        UsageMeter::new(sink.clone(), metrics.clone(), 1, 2, Duration::from_secs(60)).unwrap();

    // First event is dequeued by the flusher and stalls inside emit_batch.
    meter.record(synthetic_event("req-1", "PutVectors", 0, 100));
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("flusher started");

    // Next two events saturate the bounded capacity=2 channel; fourth drops without blocking.
    let start = std::time::Instant::now();
    meter.record(synthetic_event("req-2", "PutVectors", 0, 100));
    meter.record(synthetic_event("req-3", "PutVectors", 0, 100));
    meter.record(synthetic_event("req-4", "PutVectors", 0, 100));
    assert!(
        start.elapsed() < Duration::from_millis(50),
        "record() must never block when queue is full"
    );
    assert_eq!(metrics.metering_dropped_events(), 1);

    // Release all 3 batches deterministically (one stored permit per batch).
    release.notify_one();
    for _ in 0..2 {
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .expect("next batch started");
        release.notify_one();
    }
    meter.shutdown().await.unwrap();

    assert_eq!(metrics.metering_emitted_events(), 3);
    assert_eq!(metrics.metering_dropped_events(), 1);
    assert_eq!(metrics.metering_flush_errors(), 0);
    assert_eq!(sink.delivered_ids().len(), 3);

    // Verify Prometheus HTTP /metrics exports all 3 metering counters with zero tenant/index labels.
    let metrics_server = MetricsServer::bind("127.0.0.1:0".parse().unwrap(), metrics.clone())
        .await
        .unwrap();
    let metrics_body = reqwest::get(format!("http://{}/metrics", metrics_server.local_addr()))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    metrics_server.shutdown().await.unwrap();
    assert!(
        metrics_body.contains("s3search_metering_emitted_events_total 3\n"),
        "expected label-free emitted counter in /metrics:\n{metrics_body}"
    );
    assert!(
        metrics_body.contains("s3search_metering_dropped_events_total 1\n"),
        "expected label-free dropped counter in /metrics:\n{metrics_body}"
    );
    assert!(
        metrics_body.contains("s3search_metering_flush_errors_total 0\n"),
        "expected label-free flush_errors counter in /metrics:\n{metrics_body}"
    );
}

#[tokio::test]
async fn rollup_sink_deduplicates_retries_and_tracks_storage_snapshots() {
    let metrics = Arc::new(Metrics::default());
    let sink = Arc::new(InMemoryRollupSink::new());
    let meter = UsageMeter::new(
        sink.clone(),
        metrics.clone(),
        2,
        16,
        Duration::from_secs(60),
    )
    .unwrap();

    // Same (request_id, operation, chunk) delivered twice deduplicates to one event.
    let e1 = synthetic_event("req-dup", "PutVectors", 0, 512);
    let e2 = synthetic_event("req-dup", "PutVectors", 0, 512);
    let e3 = synthetic_event("req-other", "PutVectors", 1, 256);
    assert_eq!(e1.event_id, e2.event_id);
    assert_ne!(e1.event_id, e3.event_id);

    meter.record(e1.clone());
    meter.record(e2);
    meter.record(e3.clone());
    meter.emit_storage_snapshot(
        "tenant-alpha",
        "idx-1",
        &QuotaUsage {
            indexes: 1,
            live_records: 10,
            logical_bytes: 4096,
            reserved_physical_bytes: 8192,
            maintenance_reserved_physical_bytes: 0,
        },
        SURFACE_NATIVE,
    );
    meter.shutdown().await.unwrap();

    let rollup = sink.tenant("tenant-alpha").expect("tenant rollup");
    assert_eq!(rollup.events, 3);
    assert_eq!(rollup.operations, 2);
    assert_eq!(rollup.written_bytes, 768);
    assert_eq!(rollup.written_vectors, 2);
    assert_eq!(rollup.latest_storage_logical_bytes, Some(4096));
    assert!(rollup.seen_event_ids.contains(&e1.event_id));
    assert!(rollup.seen_event_ids.contains(&e3.event_id));
}

#[tokio::test]
async fn jsonl_file_sink_and_metering_config_factory_persist_valid_ndjson() {
    let dir = tempfile::tempdir().unwrap();
    let jsonl_path = dir.path().join("nested").join("usage.jsonl");
    let cfg = ServerConfig::from_json_str(&format!(
        r#"{{
            "format_version": 1,
            "metering": {{
                "enabled": true,
                "sink": "jsonl",
                "jsonl_path": "{}",
                "flush_interval_ms": 500,
                "batch_size": 2,
                "queue_capacity": 8
            }}
        }}"#,
        jsonl_path.display()
    ))
    .unwrap();

    let metrics = Arc::new(Metrics::default());
    let meter = UsageMeter::from_metering_config(&cfg.metering, metrics.clone())
        .unwrap()
        .expect("enabled jsonl meter");
    meter.record(synthetic_event("jsonl-1", "PutVectors", 0, 128));
    meter.record(synthetic_event("jsonl-2", "PutVectors", 0, 256));
    meter.shutdown().await.unwrap();

    let text = std::fs::read_to_string(&jsonl_path).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["written_bytes"], json!(128));
    assert_eq!(lines[1]["written_bytes"], json!(256));
    assert_eq!(metrics.metering_emitted_events(), 2);

    // Direct JsonlFileSink rejects empty path.
    assert!(JsonlFileSink::new("   ").is_err());

    // Disabled config yields None.
    let disabled = ServerConfig::default();
    assert!(
        UsageMeter::from_metering_config(&disabled.metering, metrics)
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn http_webhook_sink_validates_urls_and_retries_with_idempotency_key() {
    let url_cases = [
        ("https://billing.example.com/v1/usage", true),
        ("http://127.0.0.1:8080/hook", true),
        ("http://localhost:8080/hook", true),
        ("http://[::1]:8080/hook", true),
        ("http://billing.example.com/hook", false),
        ("http://10.0.0.12:8080/hook", false),
        ("https://user:secret@billing.example.com/hook", false),
        ("ftp://127.0.0.1/hook", false),
        ("not-a-url", false),
    ];
    for (url, expect_ok) in url_cases {
        assert_eq!(
            HttpWebhookSink::new(url).is_ok(),
            expect_ok,
            "unexpected HttpWebhookSink validation for {url}"
        );
    }

    let attempts = Arc::new(AtomicUsize::new(0));
    let seen_headers: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));

    let app = Router::new().route(
        "/hook",
        post({
            let attempts = attempts.clone();
            let seen_headers = seen_headers.clone();
            let seen_bodies = seen_bodies.clone();
            move |headers: HeaderMap, body: Bytes| async move {
                let idemp = headers
                    .get("idempotency-key")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                seen_headers.lock().unwrap().push(idemp);
                seen_bodies
                    .lock()
                    .unwrap()
                    .push(serde_json::from_slice(&body).unwrap());
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    axum::http::StatusCode::SERVICE_UNAVAILABLE
                } else {
                    axum::http::StatusCode::OK
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let sink = HttpWebhookSink::new(&format!("http://{addr}/hook")).unwrap();
    let events = vec![synthetic_event("hook-1", "PutVectors", 0, 512)];
    sink.emit_batch(&events).await.unwrap();
    server.abort();

    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    let keys = seen_headers.lock().unwrap();
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].len(), 64);
    assert_eq!(
        keys[0], keys[1],
        "retries must reuse the same Idempotency-Key"
    );
    let bodies = seen_bodies.lock().unwrap();
    assert_eq!(bodies[1]["events"][0]["written_bytes"], json!(512));
}

#[tokio::test]
async fn s3vectors_and_native_api_emit_accurate_metered_events_without_double_billing_retries() {
    let sink = Arc::new(InMemoryRollupSink::new());
    let (api, meter, metrics) = setup_metered_api(sink.clone()).await;

    // --- 1. S3 Vectors surface ---
    let s3_principal = Principal::local("s3-tenant".into()).unwrap();
    assert_eq!(
        api.dispatch(
            &s3_principal,
            "CreateVectorBucket",
            br#"{"vectorBucketName":"bucket-1"}"#,
        )
        .await
        .status,
        200
    );
    assert_eq!(
        api.dispatch(
            &s3_principal,
            "CreateIndex",
            br#"{"vectorBucketName":"bucket-1","indexName":"idx-1","dataType":"float32","dimension":2,"distanceMetric":"euclidean"}"#,
        )
        .await
        .status,
        200
    );

    let put_body = br#"{
        "vectorBucketName": "bucket-1",
        "indexName": "idx-1",
        "clientToken": "tok-put-1",
        "vectors": [
            {"key": "v1", "data": {"float32": [1.0, 0.0]}},
            {"key": "v2", "data": {"float32": [0.0, 1.0]}}
        ]
    }"#;
    assert_eq!(
        api.dispatch(&s3_principal, "PutVectors", put_body)
            .await
            .status,
        200
    );
    // Replay identical clientToken: idempotent 200, must NOT double-bill written_vectors/bytes.
    assert_eq!(
        api.dispatch(&s3_principal, "PutVectors", put_body)
            .await
            .status,
        200
    );
    // Conflicting payload with same clientToken: returns 409, must NOT bill.
    let conflict_body = br#"{
        "vectorBucketName": "bucket-1",
        "indexName": "idx-1",
        "clientToken": "tok-put-1",
        "vectors": [
            {"key": "v1", "data": {"float32": [9.0, 9.0]}}
        ]
    }"#;
    assert_eq!(
        api.dispatch(&s3_principal, "PutVectors", conflict_body)
            .await
            .status,
        409
    );

    assert_eq!(
        api.dispatch(
            &s3_principal,
            "GetVectors",
            br#"{"vectorBucketName":"bucket-1","indexName":"idx-1","keys":["v1"],"returnData":true,"returnMetadata":false}"#,
        )
        .await
        .status,
        200
    );
    assert_eq!(
        api.dispatch(
            &s3_principal,
            "QueryVectors",
            br#"{"vectorBucketName":"bucket-1","indexName":"idx-1","topK":2,"queryVector":{"float32":[1.0,0.0]},"returnDistance":true,"returnMetadata":false}"#,
        )
        .await
        .status,
        200
    );
    assert_eq!(
        api.dispatch(
            &s3_principal,
            "ListVectors",
            br#"{"vectorBucketName":"bucket-1","indexName":"idx-1","returnData":false,"returnMetadata":false}"#,
        )
        .await
        .status,
        200
    );
    assert_eq!(
        api.dispatch(
            &s3_principal,
            "DeleteVectors",
            br#"{"vectorBucketName":"bucket-1","indexName":"idx-1","keys":["v2"],"clientToken":"tok-del-1"}"#,
        )
        .await
        .status,
        200
    );

    // --- 2. Native API surface ---
    let native = NativeApi::new(api.clone());
    let native_principal = Principal::local("native-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-1".into(),
        index: "default".into(),
    };
    native
        .create_namespace(
            &native_principal,
            &ns,
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();

    let upsert_req = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            Document {
                key: "d1".into(),
                vector: vec![1.0, 0.0],
                metadata: BTreeMap::new(),
                text: Some("alpha vector".into()),
            },
            Document {
                key: "d2".into(),
                vector: vec![0.0, 1.0],
                metadata: BTreeMap::new(),
                text: Some("beta vector".into()),
            },
        ],
        idempotency_key: Some("native-upsert-1".into()),
    };
    native
        .upsert(&native_principal, upsert_req.clone())
        .await
        .unwrap();
    // Idempotent retry must NOT double-bill.
    native.upsert(&native_principal, upsert_req).await.unwrap();

    let strong = native
        .query(
            &native_principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0]),
                text_query: None,
                top_k: 2,
                filter: None,
                fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(strong.consistency, ReadConsistency::Strong);

    let eventual = native
        .query_with_options(
            &native_principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0]),
                text_query: None,
                top_k: 2,
                filter: None,
                fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                facets: Vec::new(),
                explain: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        eventual.consistency,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        }
    );

    let batch = native
        .query_batch(
            &native_principal,
            &ns,
            vec![
                NativeQueryBatchItem {
                    request: NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(vec![1.0, 0.0]),
                        text_query: None,
                        top_k: 1,
                        filter: None,
                        fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    text_fields: None,
                    facets: Vec::new(),
                },
                NativeQueryBatchItem {
                    request: NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(vec![0.0, 1.0]),
                        text_query: None,
                        top_k: 1,
                        filter: None,
                        fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    text_fields: None,
                    facets: Vec::new(),
                },
            ],
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
        )
        .await
        .unwrap();
    assert_eq!(batch.results.len(), 2);

    let fetched = native
        .get(
            &native_principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["d1".into()],
                include_vector: true,
                include_metadata: false,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 1);

    native
        .delete(
            &native_principal,
            NativeDeleteRequest {
                namespace: ns,
                keys: vec!["d2".into()],
                idempotency_key: Some("native-del-1".into()),
            },
        )
        .await
        .unwrap();

    meter.emit_storage_snapshot(
        "native-tenant",
        "default",
        &QuotaUsage {
            indexes: 1,
            live_records: 1,
            logical_bytes: 2048,
            reserved_physical_bytes: 4096,
            maintenance_reserved_physical_bytes: 0,
        },
        SURFACE_NATIVE,
    );

    meter.flush().await.unwrap();

    let s3_rollup = sink.tenant("s3-tenant").expect("s3-tenant rollup");
    assert_eq!(s3_rollup.operations, 5);
    assert_eq!(s3_rollup.operation_counts.get("PutVectors"), Some(&1));
    assert_eq!(s3_rollup.operation_counts.get("GetVectors"), Some(&1));
    assert_eq!(s3_rollup.operation_counts.get("QueryVectors"), Some(&1));
    assert_eq!(s3_rollup.operation_counts.get("ListVectors"), Some(&1));
    assert_eq!(s3_rollup.operation_counts.get("DeleteVectors"), Some(&1));
    assert_eq!(s3_rollup.written_vectors, 3);
    assert!(s3_rollup.written_bytes > 0);
    assert!(s3_rollup.queried_bytes > 0);
    assert!(s3_rollup.scanned_vectors >= 3);

    let native_rollup = sink.tenant("native-tenant").expect("native-tenant rollup");
    assert_eq!(native_rollup.operations, 7);
    assert_eq!(native_rollup.events, 8);
    assert_eq!(native_rollup.operation_counts.get("upsert"), Some(&1));
    assert_eq!(native_rollup.operation_counts.get("query"), Some(&2));
    assert_eq!(native_rollup.operation_counts.get("query_batch"), Some(&2));
    assert_eq!(native_rollup.operation_counts.get("get"), Some(&1));
    assert_eq!(native_rollup.operation_counts.get("delete"), Some(&1));
    assert_eq!(native_rollup.written_vectors, 3);
    assert!(native_rollup.written_bytes > 0);
    assert!(native_rollup.queried_bytes > 0);
    assert!(native_rollup.scanned_vectors >= 4);
    assert_eq!(native_rollup.latest_storage_logical_bytes, Some(2048));
    assert_eq!(metrics.metering_flush_errors(), 0);

    meter.shutdown().await.unwrap();
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn native_lexical_and_hybrid_queries_meter_lexical_docs_scored() {
    let sink = Arc::new(InMemoryRollupSink::new());
    let (api, meter, _metrics) = setup_metered_api(sink.clone()).await;
    let native = NativeApi::new(api);
    let principal = Principal::local("hybrid-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-hybrid".into(),
        index: "default".into(),
    };
    native
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: Some("object storage vector search".into()),
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Lexical,
                vector: None,
                text_query: Some("object storage".into()),
                top_k: 1,
                filter: None,
                fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();

    native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Hybrid,
                vector: Some(vec![1.0, 0.0]),
                text_query: Some("vector search".into()),
                top_k: 1,
                filter: None,
                fusion: s3search::text::FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();

    meter.shutdown().await.unwrap();
    let rollup = sink.tenant("hybrid-tenant").expect("hybrid rollup");
    assert_eq!(rollup.operation_counts.get("query"), Some(&2));
    assert!(rollup.lexical_docs_scored >= 2);
    assert!(rollup.scanned_vectors >= 1);
}
