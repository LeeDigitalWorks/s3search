use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    Error, Result,
    api::{
        Api, ApiConfig, ApiResponse, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeGetRequest, NativeSearchRequest,
            NativeUpsertRequest,
        },
    },
    catalog::{Catalog, MemoryCatalog},
    checkpoint::{checkpoint_references, load_checkpoint},
    engine::{Engine, Principal},
    metadata::{Clock, Metadata, memory::MemoryMetadata},
    model::{Document, IndexId, IndexSchema, MAX_BATCH_BYTES, Metric, ObjectRef, PinKind},
    query::Filter,
    storage::{BlobStore, ObjectStoreBlob},
};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::Semaphore;

struct PublicationGate {
    entered: Semaphore,
    release: Semaphore,
}

impl PublicationGate {
    fn new() -> Self {
        Self {
            entered: Semaphore::new(0),
            release: Semaphore::new(0),
        }
    }
}

struct CountStore {
    inner: ObjectStoreBlob,
    puts: AtomicUsize,
    gets: AtomicUsize,
    text_gets: AtomicUsize,
    record_gets: AtomicUsize,
    fail_record_pages: AtomicBool,
    fail_centroid_pages: AtomicBool,
    fail_wal: AtomicBool,
    next_wal_publication: Mutex<Option<Arc<PublicationGate>>>,
    read_gate: crate::read_gate::ReadGate,
}
#[async_trait]
impl BlobStore for CountStore {
    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        self.inner.delete(id, reference).await
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        if key.contains("/wal/") {
            let gate = self.next_wal_publication.lock().unwrap().take();
            if let Some(gate) = gate {
                gate.entered.add_permits(1);
                gate.release.acquire().await.unwrap().forget();
            }
        }
        self.inner.put(key, bytes).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.read_gate.pause_if_armed().await;
        if reference.key.contains("/text/") {
            self.text_gets.fetch_add(1, Ordering::SeqCst);
        }
        if reference.key.contains("/records/") || reference.key.contains("/packed-records/") {
            self.record_gets.fetch_add(1, Ordering::SeqCst);
            if self.fail_record_pages.load(Ordering::SeqCst) {
                return Err(Error::Corrupt("fixture record page unavailable".into()));
            }
        }
        if (reference.key.contains("/centroids/") || reference.key.contains("/packed-centroids/"))
            && self.fail_centroid_pages.load(Ordering::SeqCst)
        {
            return Err(Error::Corrupt("fixture centroid page unavailable".into()));
        }
        if reference.key.contains("/wal/") && self.fail_wal.load(Ordering::SeqCst) {
            return Err(Error::Corrupt("fixture WAL unavailable".into()));
        }
        self.inner.get(reference).await
    }
}
// Keep absolute durable deadlines and Tokio's virtual-time sleeps in one time
// domain, including tests that pause the runtime partway through a scenario.
struct VirtualClock(tokio::time::Instant);
impl Clock for VirtualClock {
    fn now_ms(&self) -> Result<u64> {
        let elapsed = u64::try_from(
            tokio::time::Instant::now()
                .duration_since(self.0)
                .as_millis(),
        )
        .map_err(|_| Error::Capacity("test clock duration".into()))?;
        1_000u64
            .checked_add(elapsed)
            .ok_or_else(|| Error::Capacity("test clock duration".into()))
    }
}

struct Fixture {
    api: Api,
    engine: Arc<Engine>,
    catalog: Arc<MemoryCatalog>,
    metadata: Arc<MemoryMetadata>,
    store: Arc<CountStore>,
    principal: Principal,
}
fn config() -> ApiConfig {
    ApiConfig {
        region: "us-west-2".into(),
        account_id: "123456789012".into(),
        writer_owner: "sdk_gateway".into(),
    }
}
fn fixture() -> Fixture {
    let metadata = Arc::new(MemoryMetadata::with_clock(Arc::new(VirtualClock(
        tokio::time::Instant::now(),
    ))));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let store = Arc::new(CountStore {
        inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
        puts: AtomicUsize::new(0),
        gets: AtomicUsize::new(0),
        text_gets: AtomicUsize::new(0),
        record_gets: AtomicUsize::new(0),
        fail_record_pages: AtomicBool::new(false),
        fail_centroid_pages: AtomicBool::new(false),
        fail_wal: AtomicBool::new(false),
        next_wal_publication: Mutex::new(None),
        read_gate: crate::read_gate::ReadGate::new(),
    });
    let engine = Arc::new(Engine::new(metadata.clone(), store.clone()));
    let api = Api::new(engine.clone(), catalog.clone(), config()).unwrap();
    Fixture {
        api,
        engine,
        catalog,
        metadata,
        store,
        principal: Principal::local("tenant_a".into()).unwrap(),
    }
}
async fn call(api: &Api, principal: &Principal, op: &str, input: Value) -> ApiResponse {
    api.dispatch(principal, op, &serde_json::to_vec(&input).unwrap())
        .await
}
async fn success(api: &Api, principal: &Principal, op: &str, input: Value) -> Value {
    let response = call(api, principal, op, input).await;
    assert_eq!(response.status, 200, "{op}: {}", response.body);
    assert!(response.error_code.is_none());
    assert!(uuid::Uuid::parse_str(&response.request_id).is_ok());
    response.body
}
async fn initialize(f: &Fixture, metric: &str, dimension: usize) {
    success(
        &f.api,
        &f.principal,
        "/CreateVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    success(&f.api,&f.principal,"CreateIndex",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","dataType":"float32","dimension":dimension,"distanceMetric":metric})).await;
}

#[tokio::test]
async fn packed_query_merges_checkpoint_pages_and_wal_with_exact_projection() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    let engine = Arc::new(
        Engine::new(f.metadata.clone(), f.store.clone())
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache(16 * 1024 * 1024),
    );
    let api = Api::new(engine.clone(), f.catalog.clone(), config()).unwrap();
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    for start in [0, 16, 32, 48] {
        engine
            .apply(
                &f.principal,
                &record.id,
                &writer,
                &format!("batch_{start}"),
                (start..start + 16)
                    .map(|n| s3search::model::Mutation::Upsert {
                        document: s3search::model::Document {
                            key: format!("key{n:02}"),
                            vector: vec![1.0, 0.0],
                            metadata: [("group".into(), json!("target"))].into(),
                            text: Some("x".repeat(40_000)),
                        },
                    })
                    .collect(),
            )
            .await
            .unwrap();
    }
    let manifest = engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    let objects = checkpoint_references(
        f.store.as_ref(),
        &record.id,
        &record.schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await
    .unwrap();
    let non_lexical_count = objects
        .iter()
        .filter(|reference| !reference.key.contains("/lexical/"))
        .count();
    assert_eq!(non_lexical_count, 4);
    #[cfg(feature = "lexical-search")]
    assert!(
        objects
            .iter()
            .any(|reference| reference.key.contains("/lexical/members"))
    );
    #[cfg(not(feature = "lexical-search"))]
    assert_eq!(objects.len(), 4);
    let mut delete = selectors();
    delete["keys"] = json!(["key00"]);
    success(&api, &f.principal, "DeleteVectors", delete).await;
    success(
        &api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"key01","data":{"float32":[0.0,0.0]},"metadata":{"group":"excluded"}},
            {"key":"tail","data":{"float32":[0.0,0.0]},"metadata":{"group":"target"}}
        ])),
    )
    .await;

    let mut request = selectors();
    request["queryVector"] = json!({"float32":[0.0,0.0]});
    request["topK"] = json!(3);
    request["returnDistance"] = json!(true);
    request["returnMetadata"] = json!(true);
    request["filter"] = json!({"group":"target"});
    let streamed = success(&api, &f.principal, "QueryVectors", request.clone()).await;
    let exact = success(&f.api, &f.principal, "QueryVectors", request.clone()).await;
    assert_eq!(streamed, exact);
    assert_eq!(
        streamed["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["key"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["tail", "key02", "key03"]
    );
    f.store.fail_record_pages.store(true, Ordering::SeqCst);
    assert_eq!(
        success(&api, &f.principal, "QueryVectors", request.clone()).await,
        streamed
    );
    let mut different_filter = request.clone();
    different_filter["filter"] = json!({"group":"excluded"});
    let before = f.store.record_gets.load(Ordering::SeqCst);
    let wal_only = success(&api, &f.principal, "QueryVectors", different_filter).await;
    assert_eq!(
        wal_only["vectors"],
        json!([{"key":"key01","distance":0.0,"metadata":{"group":"excluded"}}])
    );
    assert_eq!(f.store.record_gets.load(Ordering::SeqCst), before);
    let mut matching_filter = request.clone();
    matching_filter["filter"] = json!({"$or":[{"group":"target"},{"group":"excluded"}]});
    assert_eq!(
        call(&api, &f.principal, "QueryVectors", matching_filter)
            .await
            .status,
        500
    );
    f.store.fail_record_pages.store(false, Ordering::SeqCst);
    let next = engine
        .checkpoint(&f.principal, &record.id, &writer, manifest.generation)
        .await
        .unwrap();
    let next_objects = checkpoint_references(
        f.store.as_ref(),
        &record.id,
        &record.schema,
        next.indexed_through,
        &next.object,
    )
    .await
    .unwrap();
    assert!(
        next_objects
            .iter()
            .any(|object| objects[1..].contains(object))
    );
    let before = f.store.record_gets.load(Ordering::SeqCst);
    assert_eq!(
        success(&api, &f.principal, "QueryVectors", request.clone()).await,
        streamed
    );
    assert_eq!(
        f.store.record_gets.load(Ordering::SeqCst) - before,
        next_objects[1..]
            .iter()
            .filter(|object| !object.key.contains("/lexical/") && !objects.contains(object))
            .count()
    );
    f.store.fail_record_pages.store(true, Ordering::SeqCst);
    let mut delete = selectors();
    delete["keys"] = json!(["key02"]);
    success(&api, &f.principal, "DeleteVectors", delete).await;
    let updated = success(&api, &f.principal, "QueryVectors", request).await;
    assert_eq!(
        updated["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["key"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["tail", "key03", "key04"]
    );
    let metrics =
        s3search::metrics::MetricsServer::bind("127.0.0.1:0".parse().unwrap(), engine.metrics())
            .await
            .unwrap();
    let body = reqwest::get(format!("http://{}/metrics", metrics.local_addr()))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    for source in ["cache", "storage"] {
        let prefix = format!("s3search_filtered_page_lookups_total{{source=\"{source}\"}} ");
        assert!(body.lines().any(|line| {
            line.strip_prefix(&prefix)
                .and_then(|value| value.parse::<u64>().ok())
                .is_some_and(|count| count > 0)
        }));
    }
    metrics.shutdown().await.unwrap();
}
fn put(vectors: Value) -> Value {
    json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","vectors":vectors})
}
fn selectors() -> Value {
    json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index"})
}
fn list(token: Option<Value>, max: usize, data: bool, meta: bool) -> Value {
    let mut input = selectors();
    input["maxResults"] = json!(max);
    input["returnData"] = json!(data);
    input["returnMetadata"] = json!(meta);
    if let Some(token) = token {
        input["nextToken"] = token;
    }
    input
}

#[tokio::test]
async fn api_replicas_share_committed_vectors_and_keep_local_list_sessions() {
    let f = fixture();
    let replica = Api::new(
        Arc::new(Engine::new(f.metadata.clone(), f.store.clone())),
        f.catalog.clone(),
        config(),
    )
    .unwrap();
    initialize(&f, "euclidean", 1).await;
    for (api, key, value) in [(&f.api, "a", 1.), (&replica, "b", 2.)] {
        success(
            api,
            &f.principal,
            "PutVectors",
            put(json!([{"key":key,"data":{"float32":[value]}}])),
        )
        .await;
    }
    let mut request = selectors();
    request["topK"] = json!(2);
    request["queryVector"] = json!({"float32":[0.]});
    for api in [&f.api, &replica] {
        let response = success(api, &f.principal, "QueryVectors", request.clone()).await;
        assert_eq!(response["vectors"], json!([{"key":"a"},{"key":"b"}]));
    }
    let first_page = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(None, 1, false, false),
    )
    .await;
    let token = first_page["nextToken"].clone();
    assert!(token.is_string());
    let continuation = list(Some(token), 1, false, false);
    let wrong_replica = call(&replica, &f.principal, "ListVectors", continuation.clone()).await;
    assert_eq!(wrong_replica.status, 400);
    let second_page = success(&f.api, &f.principal, "ListVectors", continuation).await;
    assert_eq!(second_page["vectors"], json!([{"key":"b"}]));
}

#[tokio::test]
async fn sdk_shaped_catalog_vector_and_query_workflow() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    let bucket = success(
        &f.api,
        &f.principal,
        "GetVectorBucket",
        json!({"vectorBucketArn":"arn:aws:s3vectors:us-west-2:123456789012:bucket/sdk-bucket"}),
    )
    .await;
    assert_eq!(bucket["vectorBucket"]["vectorBucketName"], "sdk-bucket");
    assert!(bucket["vectorBucket"]["creationTime"].is_number());
    assert!(
        bucket["vectorBucket"]
            .get("encryptionConfiguration")
            .is_none()
    );
    let index=success(&f.api,&f.principal,"GetIndex",json!({"indexArn":"arn:aws:s3vectors:us-west-2:123456789012:bucket/sdk-bucket/index/sdk.index"})).await;
    assert_eq!(index["index"]["dimension"], 2);
    assert_eq!(index["index"]["dataType"], "float32");
    assert_eq!(index["index"]["indexMode"], "ENHANCED");
    let inserted=success(&f.api,&f.principal,"PutVectors",put(json!([
        {"key":"alpha","data":{"float32":[3.,4.]},"metadata":{"kind":"target","enabled":true,"count":1}},
        {"key":"beta","data":{"float32":[0.,0.]},"metadata":{"kind":"other"}}
    ]))).await;
    assert_eq!(inserted, json!({}));
    let response = success(
        &f.api,
        &f.principal,
        "GetVectors",
        json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["alpha","missing"]}),
    )
    .await;
    assert_eq!(response, json!({"vectors":[{"key":"alpha"}]}));
    let get=success(&f.api,&f.principal,"GetVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["alpha"],"returnData":true,"returnMetadata":true})).await;
    assert_eq!(get["vectors"][0]["data"], json!({"float32":[3.,4.]}));
    assert_eq!(get["vectors"][0]["metadata"]["enabled"], true);
    let query=success(&f.api,&f.principal,"QueryVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":2,"queryVector":{"float32":[0.,0.]}})).await;
    assert_eq!(
        query,
        json!({"vectors":[{"key":"beta"},{"key":"alpha"}],"distanceMetric":"euclidean"})
    );
    let query=success(&f.api,&f.principal,"QueryVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":2,"queryVector":{"float32":[0.,0.]},"returnDistance":true,"returnMetadata":true,"queryMode":"ENHANCED","filter":{"$and":[{"kind":{"$eq":"target"}},{"enabled":true}]}})).await;
    assert_eq!(query["vectors"].as_array().unwrap().len(), 1);
    assert_eq!(query["vectors"][0]["distance"], 5.);
    assert_eq!(
        query["vectors"][0]["metadata"],
        get["vectors"][0]["metadata"]
    );
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"alpha","data":{"float32":[6.,8.]}}])),
    )
    .await;
    let replacement=success(&f.api,&f.principal,"GetVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["alpha"],"returnMetadata":true})).await;
    assert_eq!(
        replacement,
        json!({"vectors":[{"key":"alpha","metadata":{}}]})
    );
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let before = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    success(
        &f.api,
        &f.principal,
        "DeleteVectors",
        json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["alpha","absent"]}),
    )
    .await;
    assert_eq!(
        f.engine
            .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
            .await
            .unwrap(),
        before,
        "writes reuse coordinator-authoritative owner/epoch"
    );
    let after=success(&f.api,&f.principal,"GetVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["alpha","beta"],"returnData":true})).await;
    assert_eq!(after["vectors"][0]["key"], "beta");
    assert_eq!(after["vectors"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn vector_sdk_reads_skip_checkpoint_text_archive() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"first","data":{"float32":[1.0,0.0]}},
            {"key":"second","data":{"float32":[2.0,0.0]}}
        ])),
    )
    .await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    f.engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    f.engine
        .lexical_search(&f.principal, &record.id, "term", 1, None)
        .await
        .unwrap();
    assert!(f.store.text_gets.swap(0, Ordering::SeqCst) > 0);

    let mut query = selectors();
    query["queryVector"] = json!({"float32":[1.0,0.0]});
    query["topK"] = json!(1);
    let result = success(&f.api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(result["vectors"], json!([{"key":"first"}]));
    assert_eq!(f.store.text_gets.load(Ordering::SeqCst), 0);

    let mut delete = selectors();
    delete["keys"] = json!(["first"]);
    success(&f.api, &f.principal, "DeleteVectors", delete).await;
    let result = success(&f.api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(result["vectors"], json!([{"key":"second"}]));
    assert_eq!(f.store.text_gets.load(Ordering::SeqCst), 0);
    let mut get = selectors();
    get["keys"] = json!(["first", "second"]);
    let result = success(&f.api, &f.principal, "GetVectors", get.clone()).await;
    assert_eq!(result["vectors"], json!([{"key":"second"}]));

    let list = list(None, 1, false, false);
    let result = success(&f.api, &f.principal, "ListVectors", list.clone()).await;
    assert_eq!(result["vectors"], json!([{"key":"second"}]));
    assert_eq!(f.store.text_gets.load(Ordering::SeqCst), 0);

    f.store.fail_record_pages.store(true, Ordering::SeqCst);
    for (operation, input) in [
        ("QueryVectors", query),
        ("GetVectors", get),
        ("ListVectors", list),
    ] {
        let response = call(&f.api, &f.principal, operation, input).await;
        assert_eq!(response.status, 500, "{operation}");
    }
    assert_eq!(f.store.text_gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn snapshot_cache_reuses_verified_objects_across_deletes_and_reinsertion() {
    let f = fixture();
    let engine = Arc::new(
        Engine::new(f.metadata.clone(), f.store.clone())
            .with_checkpoint_cache(1024 * 1024)
            // Isolate exact store-GET assertions from background post-publish prewarm.
            .with_prewarm_on_publish(false),
    );
    let api = Api::new(engine.clone(), f.catalog.clone(), config()).unwrap();
    initialize(&f, "euclidean", 1).await;
    success(
        &api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"a","data":{"float32":[1.]}},
            {"key":"b","data":{"float32":[2.]}}
        ])),
    )
    .await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();

    let mut query = selectors();
    query["topK"] = json!(2);
    query["queryVector"] = json!({"float32":[0.]});
    f.store.gets.store(0, Ordering::SeqCst);
    let first = success(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(first["vectors"], json!([{"key":"a"},{"key":"b"}]));
    assert!(f.store.gets.swap(0, Ordering::SeqCst) >= 2);
    let warm = success(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(warm, first);
    assert_eq!(f.store.gets.load(Ordering::SeqCst), 0);

    let mut delete = selectors();
    delete["keys"] = json!(["a"]);
    success(&api, &f.principal, "DeleteVectors", delete).await;
    f.store.gets.store(0, Ordering::SeqCst);
    let after_delete = success(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(after_delete["vectors"], json!([{"key":"b"}]));
    assert_eq!(f.store.gets.swap(0, Ordering::SeqCst), 1);
    let warm_delete = success(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(warm_delete, after_delete);
    assert_eq!(f.store.gets.swap(0, Ordering::SeqCst), 0);

    success(
        &api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"a","data":{"float32":[0.]}}])),
    )
    .await;
    f.store.fail_wal.store(true, Ordering::SeqCst);
    let failed = call(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(failed.status, 500);
    f.store.fail_wal.store(false, Ordering::SeqCst);
    f.store.gets.store(0, Ordering::SeqCst);
    let reinserted = success(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(reinserted, first);
    assert_eq!(f.store.gets.load(Ordering::SeqCst), 1);

    engine
        .checkpoint(&f.principal, &record.id, &writer, 1)
        .await
        .unwrap();
    f.store.fail_record_pages.store(true, Ordering::SeqCst);
    let failed = call(&api, &f.principal, "QueryVectors", query.clone()).await;
    assert_eq!(failed.status, 500);
    f.store.fail_record_pages.store(false, Ordering::SeqCst);
    let refreshed = success(&api, &f.principal, "QueryVectors", query).await;
    assert_eq!(refreshed, reinserted);

    let tiny_cache =
        Arc::new(Engine::new(f.metadata.clone(), f.store.clone()).with_checkpoint_cache(1));
    let uncached = Api::new(tiny_cache, f.catalog.clone(), config()).unwrap();
    let mut request = selectors();
    request["topK"] = json!(2);
    request["queryVector"] = json!({"float32":[0.]});
    f.store.gets.store(0, Ordering::SeqCst);
    for _ in 0..2 {
        let response = success(&uncached, &f.principal, "QueryVectors", request.clone()).await;
        assert_eq!(response, refreshed);
        assert!(f.store.gets.swap(0, Ordering::SeqCst) >= 2);
    }
}

#[tokio::test]
async fn unsupported_and_malformed_requests_have_no_vector_mutations() {
    let f = fixture();
    initialize(&f, "cosine", 2).await;
    let cases = [
        (
            "tags",
            "CreateVectorBucket",
            json!({"vectorBucketName":"bad-bucket","tags":{}}),
        ),
        (
            "encryption",
            "CreateVectorBucket",
            json!({"vectorBucketName":"bad-bucket","encryptionConfiguration":{"sseType":"AES256"}}),
        ),
        (
            "nonfilterable",
            "CreateIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"bad-index","dataType":"float32","dimension":2,"distanceMetric":"cosine","metadataConfiguration":{"nonFilterableMetadataKeys":[]}}),
        ),
        (
            "nonfilterable_extra",
            "CreateIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"bad-index","dataType":"float32","dimension":2,"distanceMetric":"cosine","metadataConfiguration":{"nonFilterableMetadataKeys":["text"],"extra":true}}),
        ),
        (
            "nonfilterable_dup",
            "CreateIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"bad-index","dataType":"float32","dimension":2,"distanceMetric":"cosine","metadataConfiguration":{"nonFilterableMetadataKeys":["text","text"]}}),
        ),
        (
            "nonfilterable_limit",
            "CreateIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"bad-index","dataType":"float32","dimension":2,"distanceMetric":"cosine","metadataConfiguration":{"nonFilterableMetadataKeys":["k1","k2","k3","k4","k5","k6","k7","k8","k9","k10","k11"]}}),
        ),
        (
            "unknown",
            "GetIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","extra":true}),
        ),
        (
            "ambiguous_selector",
            "GetIndex",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","indexArn":"arn:aws:s3vectors:us-west-2:123456789012:bucket/sdk-bucket/index/sdk.index"}),
        ),
        (
            "wrong_account",
            "GetIndex",
            json!({"indexArn":"arn:aws:s3vectors:us-west-2:999999999999:bucket/sdk-bucket/index/sdk.index"}),
        ),
        (
            "wrong_region",
            "GetIndex",
            json!({"indexArn":"arn:aws:s3vectors:eu-west-1:123456789012:bucket/sdk-bucket/index/sdk.index"}),
        ),
        ("empty_put", "PutVectors", put(json!([]))),
        (
            "dimension",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1.]}}])),
        ),
        (
            "zero_cosine",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[0.,0.]}}])),
        ),
        (
            "float_overflow",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1e100,1.]}}])),
        ),
        (
            "vector_union",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1.,1.],"float64":[1.,1.]}}])),
        ),
        (
            "metadata_array",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1.,1.]},"metadata":{"tags":["x"]}}])),
        ),
        (
            "metadata_null",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1.,1.]},"metadata":{"tag":null}}])),
        ),
        (
            "text_extension",
            "PutVectors",
            put(json!([{"key":"a","data":{"float32":[1.,1.]},"text":"unsupported"}])),
        ),
        (
            "duplicate_put",
            "PutVectors",
            put(
                json!([{"key":"a","data":{"float32":[1.,1.]}},{"key":"a","data":{"float32":[2.,2.]}}]),
            ),
        ),
        (
            "classic",
            "QueryVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":1,"queryVector":{"float32":[1.,1.]},"queryMode":"CLASSIC"}),
        ),
        (
            "filter_operator",
            "QueryVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":1,"queryVector":{"float32":[1.,1.]},"filter":{"field":{"$regex":"x"}}}),
        ),
        (
            "query_pagination",
            "QueryVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":1,"queryVector":{"float32":[1.,1.]},"nextToken":"unsupported"}),
        ),
        (
            "segments",
            "ListVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","segmentCount":17,"segmentIndex":0}),
        ),
        (
            "topk_limit",
            "QueryVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":101,"queryVector":{"float32":[1.,1.]}}),
        ),
    ];
    for (name, op, input) in cases {
        let response = call(&f.api, &f.principal, op, input).await;
        assert_eq!(response.status, 400, "{name}: {}", response.body);
        assert_eq!(response.error_code, Some("ValidationException"), "{name}");
        assert_eq!(f.store.puts.load(Ordering::SeqCst), 0, "{name}");
    }
    for bytes in [
        b"{".as_slice(),
        b"[]",
        b"{\"vectorBucketName\":\"a\",\"vectorBucketName\":\"b\"}",
        b"{\"metadata\":{\"k\":1,\"k\":2}}",
    ] {
        let response = f
            .api
            .dispatch(&f.principal, "CreateVectorBucket", bytes)
            .await;
        assert_eq!(response.status, 400);
        assert_eq!(response.error_code, Some("ValidationException"));
    }
    let response = f
        .api
        .dispatch(
            &f.principal,
            "CreateVectorBucket",
            &vec![b' '; MAX_BATCH_BYTES + 1],
        )
        .await;
    assert_eq!(response.status, 400);
    assert!(matches!(
        f.catalog.get_bucket("tenant_a", "bad-bucket").await,
        Err(s3search::catalog::CatalogError::NotFound)
    ));
    assert_eq!(f.store.gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn vector_pagination_is_snapshot_scoped_authenticated_and_replayable() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"a","data":{"float32":[1.,0.]}},
            {"key":"b","data":{"float32":[2.,0.]}}
        ])),
    )
    .await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    f.engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    // The selected WAL tail supersedes a checkpoint key and adds another key.
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"b","data":{"float32":[3.,0.]}},{"key":"d","data":{"float32":[4.,0.]}}])),
    )
    .await;
    let first = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(None, 1, true, false),
    )
    .await;
    assert_eq!(first["vectors"][0]["key"], "a");
    let token = first["nextToken"].clone();
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"b","data":{"float32":[20.,0.]}},
            {"key":"c","data":{"float32":[3.,0.]}}
        ])),
    )
    .await;
    let second = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(Some(token.clone()), 1, true, false),
    )
    .await;
    assert_eq!(
        second,
        json!({"vectors":[{"key":"b","data":{"float32":[3.,0.]}}],"nextToken":second["nextToken"]})
    );
    assert_eq!(
        success(
            &f.api,
            &f.principal,
            "ListVectors",
            list(Some(token.clone()), 1, true, false)
        )
        .await,
        second
    );
    let last = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(Some(second["nextToken"].clone()), 1, true, false),
    )
    .await;
    assert_eq!(
        last,
        json!({"vectors":[{"key":"d","data":{"float32":[4.,0.]}}]})
    );
    let mut tampered = token.as_str().unwrap().as_bytes().to_vec();
    let last = tampered.len() - 1;
    tampered[last] = if tampered[last] == b'0' { b'1' } else { b'0' };
    for input in [
        list(
            Some(json!(String::from_utf8(tampered).unwrap())),
            1,
            true,
            false,
        ),
        list(Some(token.clone()), 1, false, false),
        list(Some(token.clone()), 2, true, false),
    ] {
        assert_eq!(
            call(&f.api, &f.principal, "ListVectors", input)
                .await
                .status,
            400
        );
    }
    let other = Principal::local("tenant_b".into()).unwrap();
    assert_eq!(
        call(&f.api, &other, "GetIndex", selectors()).await.status,
        404
    );
    success(
        &f.api,
        &other,
        "CreateVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    success(&f.api,&other,"CreateIndex",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"})).await;
    assert_eq!(
        call(
            &f.api,
            &other,
            "ListVectors",
            list(Some(token.clone()), 1, true, false)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        success(&f.api, &other, "ListVectors", list(None, 1, true, false)).await,
        json!({"vectors":[]})
    );
    let restarted = Api::new(f.engine.clone(), f.catalog.clone(), config()).unwrap();
    assert_eq!(
        call(
            &restarted,
            &f.principal,
            "ListVectors",
            list(Some(token), 1, true, false)
        )
        .await
        .status,
        400
    );
}

#[tokio::test(start_paused = true)]
async fn vector_pagination_sessions_and_ttl_are_bounded() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"a","data":{"float32":[1.,0.]}},{"key":"b","data":{"float32":[2.,0.]}}])),
    )
    .await;
    let mut tokens = Vec::new();
    for _ in 0..6 {
        let first = success(
            &f.api,
            &f.principal,
            "ListVectors",
            list(None, 1, false, false),
        )
        .await;
        tokens.push(first["nextToken"].clone());
    }
    for token in &tokens {
        let second = success(
            &f.api,
            &f.principal,
            "ListVectors",
            list(Some(token.clone()), 1, false, false),
        )
        .await;
        assert_eq!(second["vectors"], json!([{"key":"b"}]));
    }
    let mut tampered = tokens[0].as_str().unwrap().as_bytes().to_vec();
    let last = tampered.len() - 1;
    tampered[last] = if tampered[last] == b'0' { b'1' } else { b'0' };
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "ListVectors",
            list(
                Some(json!(String::from_utf8(tampered).unwrap())),
                1,
                false,
                false
            )
        )
        .await
        .status,
        400
    );
    tokio::time::advance(std::time::Duration::from_secs(60)).await;
    for token in tokens {
        assert_eq!(
            call(
                &f.api,
                &f.principal,
                "ListVectors",
                list(Some(token), 1, false, false)
            )
            .await
            .status,
            400
        );
    }
    success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(None, 1, false, false),
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn vector_pagination_cancels_a_checkpoint_read_at_token_expiry() {
    use std::time::Duration;

    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"a","data":{"float32":[1.,0.]}},
            {"key":"b","data":{"float32":[2.,0.]}}
        ])),
    )
    .await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    f.engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    let first = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(None, 1, false, false),
    )
    .await;

    tokio::time::advance(Duration::from_secs(59)).await;
    f.store.read_gate.arm();
    let api = Arc::new(f.api);
    let continuing = tokio::spawn({
        let api = api.clone();
        let principal = f.principal.clone();
        async move {
            call(
                &api,
                &principal,
                "ListVectors",
                list(Some(first["nextToken"].clone()), 1, false, false),
            )
            .await
        }
    });
    f.store.read_gate.entered.acquire().await.unwrap().forget();
    tokio::time::advance(Duration::from_secs(1)).await;
    let expired = continuing.await.unwrap();
    assert_eq!(expired.status, 400);
    assert_eq!(expired.error_code, Some("ValidationException"));
    success(
        &api,
        &f.principal,
        "ListVectors",
        list(None, 1, false, false),
    )
    .await;
}

#[tokio::test]
async fn catalog_pagination_is_tenant_scoped_and_detects_concurrent_change() {
    let f = fixture();
    for name in ["a-bucket", "b-bucket"] {
        success(
            &f.api,
            &f.principal,
            "CreateVectorBucket",
            json!({"vectorBucketName":name}),
        )
        .await;
    }
    let first = success(
        &f.api,
        &f.principal,
        "ListVectorBuckets",
        json!({"maxResults":1}),
    )
    .await;
    assert_eq!(first["vectorBuckets"][0]["vectorBucketName"], "a-bucket");
    let token = first["nextToken"].clone();
    let second = success(
        &f.api,
        &f.principal,
        "ListVectorBuckets",
        json!({"maxResults":1,"nextToken":token}),
    )
    .await;
    assert_eq!(second["vectorBuckets"][0]["vectorBucketName"], "b-bucket");
    success(
        &f.api,
        &f.principal,
        "CreateVectorBucket",
        json!({"vectorBucketName":"c-bucket"}),
    )
    .await;
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "ListVectorBuckets",
            json!({"maxResults":1,"nextToken":token})
        )
        .await
        .status,
        400
    );
    let other = Principal::local("tenant_b".into()).unwrap();
    assert_eq!(
        success(&f.api, &other, "ListVectorBuckets", json!({})).await,
        json!({"vectorBuckets":[]})
    );
}

#[tokio::test]
async fn write_capacity_boundaries_and_existing_owner_are_explicit() {
    let f = fixture();
    initialize(&f, "euclidean", 1).await;
    for size in [0, 501] {
        let vectors = (0..size)
            .map(|n| json!({"key":format!("v{n}"),"data":{"float32":[1.]}}))
            .collect::<Vec<_>>();
        assert_eq!(
            call(&f.api, &f.principal, "PutVectors", put(json!(vectors)))
                .await
                .status,
            400
        );
        assert_eq!(f.store.puts.load(Ordering::SeqCst), 0);
    }
    let vectors = (0..256)
        .map(|n| json!({"key":format!("v{n}"),"data":{"float32":[1.]}}))
        .collect::<Vec<_>>();
    success(&f.api, &f.principal, "PutVectors", put(json!(vectors))).await;
    assert_eq!(f.store.puts.load(Ordering::SeqCst), 1);
    let max_vectors = (0..500)
        .map(|n| json!({"key":format!("w{n}"),"data":{"float32":[1.]}}))
        .collect::<Vec<_>>();
    success(&f.api, &f.principal, "PutVectors", put(json!(max_vectors))).await;
    assert_eq!(f.store.puts.load(Ordering::SeqCst), 3);
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let old_writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    let native = f
        .engine
        .claim_writer(&f.principal, &record.id, "native_owner")
        .await
        .unwrap();
    assert!(native.epoch > old_writer.epoch);
    let response = call(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"blocked","data":{"float32":[2.]}}])),
    )
    .await;
    assert_eq!(response.status, 409);
    assert_eq!(response.error_code, Some("ConflictException"));
    assert_eq!(
        f.store.puts.load(Ordering::SeqCst),
        3,
        "API must not steal existing writer ownership"
    );
    let snapshot = f.metadata.snapshot(&record.id).await.unwrap();
    assert_eq!(snapshot.cursor, 756);
}

#[tokio::test]
async fn finite_input_distance_overflow_cannot_emit_null_distance() {
    let f = fixture();
    initialize(&f, "euclidean", 1).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"a","data":{"float32":[-3.4e38]}}])),
    )
    .await;
    let response=call(&f.api,&f.principal,"QueryVectors",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":1,"queryVector":{"float32":[3.4e38]},"returnDistance":true})).await;
    assert_eq!(response.status, 400);
    assert_eq!(response.error_code, Some("ValidationException"));
}

#[tokio::test]
async fn aws_numeric_equality_matches_integer_float_without_rounding_large_integers() {
    let f = fixture();
    initialize(&f, "euclidean", 1).await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"a","data":{"float32":[1.]},"metadata":{"number":1}},
            {"key":"b","data":{"float32":[1.]},"metadata":{"number":9007199254740992u64}},
            {"key":"c","data":{"float32":[1.]},"metadata":{"number":9007199254740993u64}}
        ])),
    )
    .await;
    for (value, expected) in [
        (json!(1.0), "a"),
        (json!(9007199254740992u64), "b"),
        (json!(9007199254740993u64), "c"),
    ] {
        let result = success(&f.api, &f.principal, "QueryVectors", json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","topK":3,"queryVector":{"float32":[0.]},"filter":{"number":{"$eq":value}}})).await;
        assert_eq!(result["vectors"], json!([{"key":expected}]));
    }
}

#[test]
fn constructor_rejects_invalid_endpoint_identity() {
    let f = fixture();
    for (region, account, owner) in [
        ("", "123456789012", "gateway"),
        ("us/west", "123456789012", "gateway"),
        ("us-west-2", "123", "gateway"),
        ("us-west-2", "123456789012", "bad/owner"),
    ] {
        assert!(matches!(
            Api::new(
                f.engine.clone(),
                f.catalog.clone(),
                ApiConfig {
                    region: region.into(),
                    account_id: account.into(),
                    writer_owner: owner.into()
                }
            ),
            Err(Error::Invalid(_))
        ));
    }
}

struct BlockedCatalog {
    inner: Arc<MemoryCatalog>,
    entered: tokio::sync::Semaphore,
    release: tokio::sync::Semaphore,
    calls: AtomicUsize,
}
#[async_trait]
impl Catalog for BlockedCatalog {
    async fn create_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.inner.create_bucket(t, n).await
    }
    async fn get_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.entered.add_permits(1);
        self.release.acquire().await.unwrap().forget();
        self.inner.get_bucket(t, n).await
    }
    async fn list_buckets(
        &self,
        t: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::BucketRecord>>
    {
        self.inner.list_buckets(t, r).await
    }
    async fn create_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
        s: &s3search::model::IndexSchema,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        self.inner.create_index(t, b, n, s).await
    }
    async fn get_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        self.inner.get_index(t, b, n).await
    }
    async fn list_indexes(
        &self,
        t: &str,
        b: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::IndexRecord>>
    {
        self.inner.list_indexes(t, b, r).await
    }
}

#[tokio::test]
async fn handler_admission_rejects_seventeenth_before_catalog_io_and_cancellation_releases() {
    let f = fixture();
    f.catalog
        .create_bucket("tenant_a", "sdk-bucket")
        .await
        .unwrap();
    let blocked = Arc::new(BlockedCatalog {
        inner: f.catalog.clone(),
        entered: tokio::sync::Semaphore::new(0),
        release: tokio::sync::Semaphore::new(0),
        calls: AtomicUsize::new(0),
    });
    let api = Arc::new(Api::new(f.engine, blocked.clone(), config()).unwrap());
    let mut tasks = Vec::new();
    for _ in 0..16 {
        let api = api.clone();
        let principal = f.principal.clone();
        tasks.push(tokio::spawn(async move {
            call(
                &api,
                &principal,
                "GetVectorBucket",
                json!({"vectorBucketName":"sdk-bucket"}),
            )
            .await
        }));
    }
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        blocked.entered.acquire_many(16),
    )
    .await
    .unwrap()
    .unwrap()
    .forget();
    let overflow = call(
        &api,
        &f.principal,
        "GetVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    assert_eq!(overflow.status, 429);
    assert_eq!(overflow.error_code, Some("TooManyRequestsException"));
    assert_eq!(blocked.calls.load(Ordering::SeqCst), 16);
    let cancelled = tasks.remove(0);
    cancelled.abort();
    assert!(matches!(cancelled.await, Err(error) if error.is_cancelled()));
    let replacement_api = api.clone();
    let replacement_principal = f.principal.clone();
    let replacement = tokio::spawn(async move {
        call(
            &replacement_api,
            &replacement_principal,
            "GetVectorBucket",
            json!({"vectorBucketName":"sdk-bucket"}),
        )
        .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), blocked.entered.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    assert_eq!(blocked.calls.load(Ordering::SeqCst), 17);
    blocked.release.add_permits(16);
    for task in tasks {
        assert_eq!(task.await.unwrap().status, 200);
    }
    assert_eq!(replacement.await.unwrap().status, 200);
    assert_eq!(f.store.gets.load(Ordering::SeqCst), 0);
    assert_eq!(f.store.puts.load(Ordering::SeqCst), 0);
}

#[test]
fn arbitrary_request_parser_never_panics() {
    use proptest::prelude::*;
    let f = fixture();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let mut runner = proptest::test_runner::TestRunner::new(proptest::test_runner::Config {
        cases: 128,
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::Direct(
                "tests/api_compatibility.proptest-regressions",
            ),
        )),
        ..Default::default()
    });
    runner
        .run(&prop::collection::vec(any::<u8>(), 0..4096), |bytes| {
            let response =
                runtime.block_on(f.api.dispatch(&f.principal, "UnsupportedOperation", &bytes));
            prop_assert_eq!(response.status, 400);
            prop_assert_eq!(response.error_code, Some("ValidationException"));
            Ok(())
        })
        .unwrap();
    for depth in [127, 128, 129, 256] {
        let bytes = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        let response = runtime.block_on(f.api.dispatch(
            &f.principal,
            "UnsupportedOperation",
            bytes.as_bytes(),
        ));
        assert_eq!(response.status, 400, "depth={depth}");
    }
    assert_eq!(f.store.puts.load(Ordering::SeqCst), 0);
    assert_eq!(f.store.gets.load(Ordering::SeqCst), 0);
}
async fn guarded_call(
    api: &Api,
    principal: &Principal,
    op: &str,
    input: Value,
    id: &str,
) -> ApiResponse {
    api.dispatch_with_resource_guard(
        principal,
        op,
        &serde_json::to_vec(&input).unwrap(),
        Some(id),
    )
    .await
}
#[tokio::test]
async fn resource_retirement_visibility_recreation_and_guarded_retry() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    let bucket_id = call(
        &f.api,
        &f.principal,
        "GetVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await
    .resource_id
    .unwrap();
    let old_id = call(&f.api, &f.principal, "GetIndex", selectors())
        .await
        .resource_id
        .unwrap();
    success(&f.api,&f.principal,"CreateIndex",json!({"vectorBucketName":"sdk-bucket","indexName":"zzz-index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"})).await;
    success(
        &f.api,
        &f.principal,
        "CreateVectorBucket",
        json!({"vectorBucketName":"zzz-bucket"}),
    )
    .await;
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"a","data":{"float32":[1.,0.]}},{"key":"b","data":{"float32":[2.,0.]}}])),
    )
    .await;
    let vector_token = success(
        &f.api,
        &f.principal,
        "ListVectors",
        list(None, 1, true, false),
    )
    .await["nextToken"]
        .clone();
    let index_token = success(
        &f.api,
        &f.principal,
        "ListIndexes",
        json!({"vectorBucketName":"sdk-bucket","maxResults":1}),
    )
    .await["nextToken"]
        .clone();
    let bucket_token = success(
        &f.api,
        &f.principal,
        "ListVectorBuckets",
        json!({"maxResults":1}),
    )
    .await["nextToken"]
        .clone();
    let nonempty = call(
        &f.api,
        &f.principal,
        "DeleteVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    assert_eq!(nonempty.status, 409);
    assert_eq!(nonempty.error_code, Some("ConflictException"));
    let other = Principal::local("tenant_b".into()).unwrap();
    assert_eq!(
        guarded_call(&f.api, &other, "DeleteIndex", selectors(), &old_id)
            .await
            .status,
        404
    );
    let deleted = guarded_call(&f.api, &f.principal, "DeleteIndex", selectors(), &old_id).await;
    assert_eq!(deleted.status, 200, "{}", deleted.body);
    assert_eq!(deleted.body, json!({}));
    assert_eq!(deleted.resource_id.as_deref(), Some(old_id.as_str()));
    for (op, input) in [
        ("GetIndex", selectors()),
        (
            "GetVectors",
            json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["a"]}),
        ),
        (
            "ListVectors",
            list(Some(vector_token.clone()), 1, true, false),
        ),
    ] {
        assert_eq!(
            call(&f.api, &f.principal, op, input).await.status,
            404,
            "{op}"
        );
    }
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "ListIndexes",
            json!({"vectorBucketName":"sdk-bucket","maxResults":1,"nextToken":index_token})
        )
        .await
        .status,
        400
    );
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "ListVectorBuckets",
            json!({"maxResults":1,"nextToken":bucket_token})
        )
        .await
        .status,
        400
    );
    let created=call(&f.api,&f.principal,"CreateIndex",json!({"vectorBucketName":"sdk-bucket","indexName":"sdk.index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"})).await;
    assert_eq!(created.status, 200);
    let fresh_id = created.resource_id.unwrap();
    assert_ne!(fresh_id, old_id);
    assert_eq!(
        guarded_call(&f.api, &f.principal, "DeleteIndex", selectors(), &old_id)
            .await
            .status,
        200
    );
    assert_eq!(
        call(&f.api, &f.principal, "GetIndex", selectors())
            .await
            .resource_id
            .as_deref(),
        Some(fresh_id.as_str())
    );
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "ListVectors",
            list(Some(vector_token), 1, true, false)
        )
        .await
        .status,
        400
    );
    assert_eq!(
        success(
            &f.api,
            &f.principal,
            "ListVectors",
            list(None, 1, true, false)
        )
        .await["vectors"],
        json!([])
    );
    // Standard AWS-shaped deletion resolves current incarnation once, then fences it.
    let deleted = call(&f.api, &f.principal, "DeleteIndex", selectors()).await;
    assert_eq!(deleted.status, 200);
    assert_eq!(deleted.resource_id, Some(fresh_id));
    assert_eq!(
        call(&f.api, &f.principal, "DeleteIndex", selectors())
            .await
            .status,
        404
    );
    success(
        &f.api,
        &f.principal,
        "DeleteIndex",
        json!({"vectorBucketName":"sdk-bucket","indexName":"zzz-index"}),
    )
    .await;
    let deleted = call(
        &f.api,
        &f.principal,
        "DeleteVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    assert_eq!(deleted.status, 200);
    assert_eq!(deleted.resource_id.as_deref(), Some(bucket_id.as_str()));
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "GetVectorBucket",
            json!({"vectorBucketName":"sdk-bucket"})
        )
        .await
        .status,
        404
    );
    let recreated = call(
        &f.api,
        &f.principal,
        "CreateVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    assert_eq!(recreated.status, 200);
    let fresh_bucket = recreated.resource_id.unwrap();
    assert_ne!(fresh_bucket, bucket_id);
    assert_eq!(
        guarded_call(
            &f.api,
            &f.principal,
            "DeleteVectorBucket",
            json!({"vectorBucketName":"sdk-bucket"}),
            &bucket_id
        )
        .await
        .status,
        200
    );
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "GetVectorBucket",
            json!({"vectorBucketName":"sdk-bucket"})
        )
        .await
        .resource_id,
        Some(fresh_bucket)
    );
}
#[tokio::test]
async fn resource_guard_validation_precedes_blob_io() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;
    for (name, op, guard) in [
        ("short", "DeleteIndex", "a"),
        (
            "uppercase",
            "DeleteIndex",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ),
        (
            "wrong operation",
            "GetIndex",
            "12345678901234567890123456789012",
        ),
    ] {
        let before = (
            f.store.puts.load(Ordering::SeqCst),
            f.store.gets.load(Ordering::SeqCst),
        );
        let response = guarded_call(&f.api, &f.principal, op, selectors(), guard).await;
        assert_eq!(response.status, 400, "{name}");
        assert_eq!(response.error_code, Some("ValidationException"));
        assert_eq!(
            before,
            (
                f.store.puts.load(Ordering::SeqCst),
                f.store.gets.load(Ordering::SeqCst)
            ),
            "{name}"
        );
    }
}
struct ResolvedCatalog {
    inner: Arc<MemoryCatalog>,
    block: std::sync::atomic::AtomicBool,
    entered: tokio::sync::Semaphore,
    release: tokio::sync::Semaphore,
}
#[async_trait]
impl Catalog for ResolvedCatalog {
    async fn create_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.inner.create_bucket(t, n).await
    }
    async fn get_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.inner.get_bucket(t, n).await
    }
    async fn list_buckets(
        &self,
        t: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::BucketRecord>>
    {
        self.inner.list_buckets(t, r).await
    }
    async fn create_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
        s: &s3search::model::IndexSchema,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        self.inner.create_index(t, b, n, s).await
    }
    async fn get_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        let record = self.inner.get_index(t, b, n).await?;
        if self.block.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
        Ok(record)
    }
    async fn list_indexes(
        &self,
        t: &str,
        b: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::IndexRecord>>
    {
        self.inner.list_indexes(t, b, r).await
    }
    async fn guarded_delete_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
        id: &s3search::model::IndexId,
    ) -> s3search::catalog::CatalogResult<()> {
        self.inner.guarded_delete_index(t, b, n, id).await
    }
    async fn guarded_delete_bucket(
        &self,
        t: &str,
        n: &str,
        id: &str,
    ) -> s3search::catalog::CatalogResult<()> {
        self.inner.guarded_delete_bucket(t, n, id).await
    }
}
#[tokio::test]
async fn cached_vector_page_revalidates_after_resolved_resource_is_deleted() {
    for recreate in [false, true] {
        let f = fixture();
        initialize(&f, "euclidean", 2).await;
        success(&f.api,&f.principal,"PutVectors",put(json!([{"key":"a","data":{"float32":[1.,0.]}},{"key":"b","data":{"float32":[2.,0.]}}]))).await;
        let record = f
            .catalog
            .get_index("tenant_a", "sdk-bucket", "sdk.index")
            .await
            .unwrap();
        let gated = Arc::new(ResolvedCatalog {
            inner: f.catalog.clone(),
            block: std::sync::atomic::AtomicBool::new(false),
            entered: tokio::sync::Semaphore::new(0),
            release: tokio::sync::Semaphore::new(0),
        });
        let api = Arc::new(Api::new(f.engine.clone(), gated.clone(), config()).unwrap());
        let token = success(
            &api,
            &f.principal,
            "ListVectors",
            list(None, 1, true, false),
        )
        .await["nextToken"]
            .clone();
        let gets = f.store.gets.load(Ordering::SeqCst);
        gated.block.store(true, Ordering::SeqCst);
        let request = tokio::spawn({
            let api = api.clone();
            let principal = f.principal.clone();
            async move {
                call(
                    &api,
                    &principal,
                    "ListVectors",
                    list(Some(token), 1, true, false),
                )
                .await
            }
        });
        gated.entered.acquire().await.unwrap().forget();
        f.catalog
            .guarded_delete_index("tenant_a", "sdk-bucket", "sdk.index", &record.id)
            .await
            .unwrap();
        if recreate {
            f.catalog
                .create_index("tenant_a", "sdk-bucket", "sdk.index", &record.schema)
                .await
                .unwrap();
        }
        gated.release.add_permits(1);
        let response = request.await.unwrap();
        assert_eq!(
            response.status, 404,
            "recreate={recreate}: {}",
            response.body
        );
        assert_eq!(response.error_code, Some("NotFoundException"));
        assert_eq!(
            f.store.gets.load(Ordering::SeqCst),
            gets,
            "cached continuation requires no blob access"
        );
    }
}

#[tokio::test]
async fn centroid_query_uses_the_selected_tail_and_exact_filters() {
    check_centroid_query(false, false).await;
}

#[tokio::test]
async fn persisted_centroid_query_uses_checkpoint_blocks_and_selected_tail() {
    check_centroid_query(true, false).await;
}

#[tokio::test]
async fn packed_centroid_query_uses_checkpoint_blocks_and_selected_tail() {
    check_centroid_query(true, true).await;
}

async fn check_centroid_query(persisted: bool, packed: bool) {
    let directory = if packed {
        "/packed-centroids/"
    } else {
        "/centroids/"
    };
    let f = fixture();
    initialize(&f, "euclidean", 1).await;
    for start in (0..1024).step_by(128) {
        let vectors: Vec<_> = (start..start + 128)
            .map(|i| {
                let spread = [0, 350, 650, 950].contains(&i);
                let mut vector = json!({"key":format!("key{i:04}"),"data":{"float32":[i as f32]},
                           "metadata":{"group": if i == 1023 {"rare"} else {"common"},
                                       "spread":spread}});
                if [1, 650].contains(&i) {
                    vector["metadata"]["pair"] = json!(true);
                }
                vector
            })
            .collect();
        success(&f.api, &f.principal, "PutVectors", put(json!(vectors))).await;
    }
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    let engine = Arc::new(
        Engine::new(f.metadata.clone(), f.store.clone())
            .with_checkpoint_cache(8 * 1024 * 1024)
            .with_centroid_probes(1)
            .with_centroid_blocks(persisted)
            .with_vector_only_checkpoints(packed)
            // Isolate the cold first-query store-GET assertion from background post-publish prewarm.
            .with_prewarm_on_publish(false),
    );
    let manifest = engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    if persisted {
        let references = checkpoint_references(
            f.store.as_ref(),
            &record.id,
            &record.schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap();
        assert!(
            references
                .iter()
                .any(|reference| reference.key.contains(directory))
        );
        let (records, _) = load_checkpoint(
            f.store.as_ref(),
            &record.id,
            &record.schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap();
        assert_eq!(records.len(), 1024);
        f.store.fail_record_pages.store(true, Ordering::SeqCst);
    }
    let api = Api::new(engine.clone(), f.catalog.clone(), config()).unwrap();
    let mut request = selectors();
    request["queryVector"] = json!({"float32":[0.]});
    request["topK"] = json!(1);
    request["returnMetadata"] = json!(true);
    let before = f.store.gets.load(Ordering::SeqCst);
    let first = success(&api, &f.principal, "QueryVectors", request.clone()).await;
    assert_eq!(
        first["vectors"],
        json!([{"key":"key0000","metadata":{"group":"common","spread":true}}])
    );
    if persisted {
        assert_eq!(f.store.gets.load(Ordering::SeqCst) - before, 2);
        f.store.fail_centroid_pages.store(true, Ordering::SeqCst);
        let before = f.store.gets.load(Ordering::SeqCst);
        let warm = success(&api, &f.principal, "QueryVectors", request.clone()).await;
        assert_eq!(warm, first);
        assert_eq!(f.store.gets.load(Ordering::SeqCst), before);
        f.store.fail_centroid_pages.store(false, Ordering::SeqCst);
        let server = s3search::metrics::MetricsServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            engine.metrics(),
        )
        .await
        .unwrap();
        let scrape = reqwest::get(format!("http://{}/metrics", server.local_addr()))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(scrape.contains("s3search_centroid_page_lookups_total{source=\"cache\"} 1\n"));
        assert!(scrape.contains("s3search_centroid_page_lookups_total{source=\"storage\"} 1\n"));
        assert!(
            scrape.contains("s3search_centroid_query_routes_total{route=\"ann_checkpoint\"} 2\n")
        );
        let bytes = scrape
            .lines()
            .find_map(|line| line.strip_prefix("s3search_centroid_page_read_bytes_total "))
            .unwrap()
            .parse::<u64>()
            .unwrap();
        assert!(bytes > 0);
        server.shutdown().await.unwrap();
    }

    let mut delete = selectors();
    delete["keys"] = json!(["key0000"]);
    success(&api, &f.principal, "DeleteVectors", delete).await;
    success(
        &api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"key1000","data":{"float32":[0.]},
                   "metadata":{"group":"updated"}}])),
    )
    .await;
    let updated = success(&api, &f.principal, "QueryVectors", request.clone()).await;
    assert_eq!(
        updated["vectors"],
        json!([{"key":"key1000","metadata":{"group":"updated"}}])
    );

    f.store.fail_record_pages.store(false, Ordering::SeqCst);
    if persisted {
        f.store.fail_centroid_pages.store(true, Ordering::SeqCst);
        let cold = Api::new(
            Arc::new(
                Engine::new(f.metadata.clone(), f.store.clone())
                    .with_checkpoint_cache(8 * 1024 * 1024)
                    .with_centroid_probes(1),
            ),
            f.catalog.clone(),
            config(),
        )
        .unwrap();
        assert_eq!(
            call(&cold, &f.principal, "QueryVectors", request.clone())
                .await
                .status,
            500
        );
        assert!(matches!(
            load_checkpoint(
                f.store.as_ref(),
                &record.id,
                &record.schema,
                manifest.indexed_through,
                &manifest.object,
            )
            .await,
            Err(Error::Corrupt(_))
        ));
    }

    request["filter"] = json!({"group":{"$eq":"rare"}});
    let exact = success(&f.api, &f.principal, "QueryVectors", request.clone()).await;
    if persisted {
        f.store.fail_centroid_pages.store(false, Ordering::SeqCst);
        f.store.fail_record_pages.store(true, Ordering::SeqCst);
    }
    let before = f.store.gets.load(Ordering::SeqCst);
    let filtered = success(&api, &f.principal, "QueryVectors", request.clone()).await;
    assert_eq!(filtered, exact);
    assert_eq!(
        filtered["vectors"],
        json!([{"key":"key1023","metadata":{"group":"rare","spread":false}}])
    );

    if persisted {
        assert_eq!(f.store.gets.load(Ordering::SeqCst) - before, 1);
        let mut broad = request.clone();
        broad["filter"] = json!({"group":{"$eq":"common"}});
        broad["returnMetadata"] = json!(false);
        assert_eq!(
            success(&api, &f.principal, "QueryVectors", broad.clone()).await["vectors"],
            json!([{"key":"key0001"}])
        );
        // Only the near list has been cached. Two eligible lists still use
        // the one-probe budget when the nearest list can satisfy topK.
        let mut pair = broad.clone();
        pair["filter"] = json!({"pair":true});
        f.store.fail_centroid_pages.store(true, Ordering::SeqCst);
        assert_eq!(
            success(&api, &f.principal, "QueryVectors", pair).await["vectors"],
            json!([{"key":"key0001"}])
        );
        f.store.fail_centroid_pages.store(false, Ordering::SeqCst);
        // The first probe's only matching record was deleted. Expand into
        // additional lists until the three live matches can fill topK.
        let mut spread = request.clone();
        spread["filter"] = json!({"spread":true});
        spread["topK"] = json!(3);
        spread["returnMetadata"] = json!(false);
        assert_eq!(
            success(&api, &f.principal, "QueryVectors", spread).await["vectors"],
            json!([{"key":"key0350"},{"key":"key0650"},{"key":"key0950"}])
        );
        if packed {
            let cold = Api::new(
                Arc::new(
                    Engine::new(f.metadata.clone(), f.store.clone())
                        .with_checkpoint_cache(8 * 1024 * 1024)
                        .with_centroid_probes(2)
                        .with_vector_only_checkpoints(true),
                ),
                f.catalog.clone(),
                config(),
            )
            .unwrap();
            // A cold query uses postings even when one canonical page
            // could answer the filter. Canonical reads are blocked above.
            assert_eq!(
                success(&cold, &f.principal, "QueryVectors", broad).await["vectors"],
                json!([{"key":"key0001"}])
            );
        }
        request["filter"] = json!({"$or":[{"group":{"$eq":"updated"}},{"group":{"$eq":"absent"}}]});
        request["topK"] = json!(2);
        let before = f.store.gets.load(Ordering::SeqCst);
        let tail_only = success(&api, &f.principal, "QueryVectors", request.clone()).await;
        assert_eq!(
            tail_only["vectors"],
            json!([{"key":"key1000","metadata":{"group":"updated"}}])
        );
        assert_eq!(f.store.gets.load(Ordering::SeqCst), before);
        request["filter"] = json!({"group":{"$eq":"rare"}});
        let mut remove = selectors();
        remove["keys"] = json!(["key1023"]);
        success(&api, &f.principal, "DeleteVectors", remove).await;
        let deleted = success(&api, &f.principal, "QueryVectors", request).await;
        assert_eq!(deleted["vectors"], json!([]));
        f.store.fail_record_pages.store(false, Ordering::SeqCst);
        success(
            &api,
            &f.principal,
            "PutVectors",
            put(json!([{"key":"key0000","data":{"float32":[1024.]},
                       "metadata":{"group":"reinserted"}},
                       {"key":"key1023","data":{"float32":[1023.]},
                       "metadata":{"group":"rare"}}])),
        )
        .await;
        let pin = engine
            .pin_snapshot(
                &f.principal,
                &record.id,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Checkpoint,
                std::time::Duration::from_secs(120),
            )
            .await
            .unwrap();
        let next = engine
            .checkpoint(&f.principal, &record.id, &writer, manifest.generation)
            .await
            .unwrap();
        let ticket_id = uuid::Uuid::new_v4().to_string();
        assert!(
            engine
                .retire_manifests(&f.principal, &record.id, &ticket_id, &[manifest.generation])
                .await
                .is_err()
        );
        engine
            .release_pin(&f.principal, &record.id, &pin.token)
            .await
            .unwrap();
        let ticket = engine
            .retire_manifests(&f.principal, &record.id, &ticket_id, &[manifest.generation])
            .await
            .unwrap();
        let blocks: Vec<_> = ticket
            .objects
            .iter()
            .filter(|object| object.key.contains(directory))
            .collect();
        assert!(!blocks.is_empty());
        tokio::time::pause();
        engine
            .delete_retired(&f.principal, &record.id, &ticket_id)
            .await
            .unwrap();
        for block in blocks {
            assert!(matches!(f.store.get(block).await, Err(Error::Corrupt(_))));
        }
        let (records, _) = load_checkpoint(
            f.store.as_ref(),
            &record.id,
            &record.schema,
            next.indexed_through,
            &next.object,
        )
        .await
        .unwrap();
        assert_eq!(records["key0000"].document.vector, [1024.]);
        let mut query = selectors();
        query["queryVector"] = json!({"float32":[1024.]});
        query["topK"] = json!(1);
        let before = f.store.gets.load(Ordering::SeqCst);
        let current = success(&api, &f.principal, "QueryVectors", query).await;
        assert_eq!(current["vectors"][0]["key"], "key0000");
        assert_eq!(f.store.gets.load(Ordering::SeqCst) - before, 2);
    }
}

#[tokio::test(start_paused = true)]
async fn grouped_puts_publish_one_wal_with_both_http_ids_and_immediate_visibility() {
    let mut f = fixture();
    initialize(&f, "euclidean", 2).await;
    f.api = f
        .api
        .with_group_commit_queue(std::time::Duration::from_secs(1), 256 * 1024);
    let put = |key: &str| {
        call(
            &f.api,
            &f.principal,
            "PutVectors",
            json!({
                "vectorBucketName":"sdk-bucket","indexName":"sdk.index",
                "vectors":[{"key":key,"data":{"float32":[1.0,0.0]}}]
            }),
        )
    };
    let mut cancelled = Box::pin(put("cancelled"));
    assert!(futures::poll!(&mut cancelled).is_pending());
    drop(cancelled);
    let (a, b) = tokio::join!(biased; put("first"), put("second"));
    assert_eq!((a.status, b.status), (200, 200));
    let id = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap()
        .id;
    let snapshot = f.metadata.snapshot(&id).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_eq!(snapshot.wal.len(), 1);
    assert_eq!(
        snapshot.wal[0].request_id,
        s3v_commit::encode_queued_group_id([
            (a.request_id.as_str(), 1),
            (b.request_id.as_str(), 1)
        ])
        .unwrap()
    );
    let found = success(
        &f.api,
        &f.principal,
        "GetVectors",
        json!({
            "vectorBucketName":"sdk-bucket",
            "indexName":"sdk.index",
            "keys":["first","second","cancelled"],
            "returnData":true
        }),
    )
    .await;
    let mut keys: Vec<_> = found["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            assert_eq!(v["data"]["float32"], json!([1.0, 0.0]));
            v["key"].as_str().unwrap()
        })
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["first", "second"]);
    let c = put("alone").await;
    assert_eq!(c.status, 200);
    let snapshot = f.metadata.snapshot(&id).await.unwrap();
    assert_eq!(snapshot.cursor, 3);
    assert_eq!(snapshot.wal[1].request_id, c.request_id);
}

#[tokio::test(start_paused = true)]
async fn queued_puts_collect_during_publication_and_publish_fifo_after_cancellation() {
    queued_puts_publish_fifo_after_cancellation(None).await;
}

#[tokio::test(start_paused = true)]
async fn opportunistic_queue_publishes_idle_puts_and_groups_arrivals_during_publication() {
    queued_puts_publish_fifo_after_cancellation(Some(std::time::Duration::from_millis(25))).await;
}

#[tokio::test(start_paused = true)]
async fn backlog_policy_preserves_group_receipts_and_post_ack_ordering() {
    queued_puts_publish_fifo_after_cancellation(Some(std::time::Duration::ZERO)).await;
}

async fn queued_puts_publish_fifo_after_cancellation(fill: Option<std::time::Duration>) {
    let mut f = fixture();
    initialize(&f, "euclidean", 2).await;
    let quiet = Principal::local("tenant_b".into()).unwrap();
    success(
        &f.api,
        &quiet,
        "CreateVectorBucket",
        json!({"vectorBucketName":"sdk-bucket"}),
    )
    .await;
    success(
        &f.api,
        &quiet,
        "CreateIndex",
        json!({
            "vectorBucketName":"sdk-bucket","indexName":"sdk.index","dataType":"float32",
            "dimension":2,"distanceMetric":"euclidean"
        }),
    )
    .await;
    let delay = std::time::Duration::from_millis(100);
    f.api = if let Some(fill) = fill {
        f.api
            .with_opportunistic_group_commit_queue(delay, 256 * 1024, fill)
    } else {
        f.api.with_group_commit_queue(delay, 256 * 1024)
    };
    let put = |principal, keys: &[&str]| {
        call(
            &f.api,
            principal,
            "PutVectors",
            json!({
                "vectorBucketName":"sdk-bucket","indexName":"sdk.index",
                "vectors":keys.iter().map(|key| json!({"key":key,"data":{"float32":[1.0,0.0]}})).collect::<Vec<_>>()
            }),
        )
    };
    let id = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap()
        .id;
    let first_gate = Arc::new(PublicationGate::new());
    *f.store.next_wal_publication.lock().unwrap() = Some(first_gate.clone());

    let started = tokio::time::Instant::now();
    let mut first = Box::pin(put(&f.principal, &["published-after-cancellation"]));
    assert!(futures::poll!(&mut first).is_pending());
    first_gate.entered.acquire().await.unwrap().forget();
    assert_eq!(started.elapsed(), std::time::Duration::ZERO);
    drop(first);

    let mut cancelled = Box::pin(put(&f.principal, &["cancelled-before-publication"]));
    assert!(futures::poll!(&mut cancelled).is_pending());
    drop(cancelled);
    let mut a = Box::pin(put(&f.principal, &["a"]));
    let mut b = Box::pin(put(&f.principal, &["b", "c"]));
    let mut c = Box::pin(put(&f.principal, &["d"]));
    assert!(futures::poll!(&mut a).is_pending());
    assert!(futures::poll!(&mut b).is_pending());
    assert!(futures::poll!(&mut c).is_pending());

    // The quiet tenant can publish while the hot index's first WAL upload is held.
    assert_eq!(put(&quiet, &["quiet"]).await.status, 200);
    assert_eq!(f.metadata.snapshot(&id).await.unwrap().cursor, 0);

    let second_gate = Arc::new(PublicationGate::new());
    *f.store.next_wal_publication.lock().unwrap() = Some(second_gate.clone());
    first_gate.release.add_permits(1);
    let handoff = tokio::time::Instant::now();
    second_gate.entered.acquire().await.unwrap().forget();
    let expected_collection = fill.filter(|fill| !fill.is_zero()).unwrap_or_default();
    assert_eq!(handoff.elapsed(), expected_collection);
    assert_eq!(f.metadata.snapshot(&id).await.unwrap().cursor, 1);
    assert!(futures::poll!(&mut a).is_pending());
    assert!(futures::poll!(&mut b).is_pending());
    assert!(futures::poll!(&mut c).is_pending());

    let mut delete = Box::pin(call(
        &f.api,
        &f.principal,
        "DeleteVectors",
        json!({
            "vectorBucketName":"sdk-bucket","indexName":"sdk.index","keys":["a"]
        }),
    ));
    assert!(futures::poll!(&mut delete).is_pending());
    second_gate.release.add_permits(1);

    let (a, b, c, delete) = tokio::join!(a, b, c, delete);
    assert_eq!([a.status, b.status, c.status, delete.status], [200; 4]);
    let snapshot = f.metadata.snapshot(&id).await.unwrap();
    assert_eq!(snapshot.cursor, 6);
    assert_eq!(snapshot.wal.len(), 3);
    assert_eq!(
        snapshot.wal[1].request_id,
        s3v_commit::encode_queued_group_id([
            (a.request_id.as_str(), 1),
            (b.request_id.as_str(), 2),
            (c.request_id.as_str(), 1),
        ])
        .unwrap()
    );
    assert_eq!(snapshot.wal[2].request_id, delete.request_id);
    let found = success(
        &f.api,
        &f.principal,
        "GetVectors",
        json!({
            "vectorBucketName":"sdk-bucket","indexName":"sdk.index",
            "keys":["published-after-cancellation","cancelled-before-publication","a","b","c","d"]
        }),
    )
    .await;
    let mut keys: Vec<_> = found["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|vector| vector["key"].as_str().unwrap())
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["b", "c", "d", "published-after-cancellation"]);
}

#[tokio::test]
async fn extended_metadata_filter_operators_work_across_wal_and_checkpoint() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;

    // Checkpoint initial records, then supersede one and add WAL tail records.
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"k0","data":{"float32":[1.,0.]},"metadata":{"tier":"free","score":10,"active":true}},
            {"key":"k1","data":{"float32":[0.99,0.1]},"metadata":{"tier":"pro","score":20,"active":true}},
            {"key":"k2","data":{"float32":[0.95,0.2]},"metadata":{"tier":"pro","score":35,"active":false,"note":"keep"}}
        ])),
    )
    .await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    f.engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([
            {"key":"k1","data":{"float32":[0.98,0.1]},"metadata":{"tier":"pro","score":25,"active":true}},
            {"key":"k3","data":{"float32":[0.9,0.3]},"metadata":{"tier":"enterprise","score":50}}
        ])),
    )
    .await;

    let query_keys = |filter: Value| {
        let api = &f.api;
        let principal = &f.principal;
        async move {
            let body = success(
                api,
                principal,
                "QueryVectors",
                json!({
                    "vectorBucketName": "sdk-bucket",
                    "indexName": "sdk.index",
                    "topK": 10,
                    "queryVector": { "float32": [1.0, 0.0] },
                    "filter": filter
                }),
            )
            .await;
            let mut keys: Vec<String> = body["vectors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v["key"].as_str().unwrap().to_owned())
                .collect();
            keys.sort_unstable();
            keys
        }
    };

    assert_eq!(
        query_keys(json!({"tier": {"$ne": "pro"}})).await,
        ["k0", "k3"]
    );
    assert_eq!(
        query_keys(json!({"note": {"$ne": "keep"}})).await,
        ["k0", "k1", "k3"]
    );
    assert_eq!(
        query_keys(json!({"score": {"$gte": 10, "$lt": 30}})).await,
        ["k0", "k1"]
    );
    assert_eq!(
        query_keys(json!({"score": {"$gt": 25, "$lte": 50}})).await,
        ["k2", "k3"]
    );
    assert_eq!(
        query_keys(json!({"tier": {"$in": ["free", "enterprise"]}})).await,
        ["k0", "k3"]
    );
    assert_eq!(
        query_keys(json!({"tier": {"$nin": ["pro", "enterprise"]}})).await,
        ["k0"]
    );
    assert_eq!(
        query_keys(json!({"active": {"$exists": true}})).await,
        ["k0", "k1", "k2"]
    );
    assert_eq!(
        query_keys(json!({"active": {"$exists": false}})).await,
        ["k3"]
    );
    assert_eq!(
        query_keys(json!({
            "$and": [
                {"$or": [{"tier": {"$eq": "pro"}}, {"score": {"$gte": 50}}]},
                {"score": {"$ne": 35}}
            ]
        }))
        .await,
        ["k1", "k3"]
    );

    let oversize_list: Vec<_> = (0..=64).map(|i| json!(format!("v{i}"))).collect();
    for bad_filter in [
        json!({"score": {"$gt": "not-a-number"}}),
        json!({"active": {"$exists": "true"}}),
        json!({"tier": {"$in": []}}),
        json!({"tier": {"$nin": oversize_list}}),
        json!({"tier": {"$regex": "pro"}}),
        json!({"tier": {}}),
    ] {
        let resp = call(
            &f.api,
            &f.principal,
            "QueryVectors",
            json!({
                "vectorBucketName": "sdk-bucket",
                "indexName": "sdk.index",
                "topK": 5,
                "queryVector": { "float32": [1.0, 0.0] },
                "filter": bad_filter
            }),
        )
        .await;
        assert_eq!(resp.status, 400);
        assert_eq!(resp.error_code, Some("ValidationException"));
    }
}

#[tokio::test]
async fn segmented_list_vectors_partitions_consistent_cut_and_validates_tokens() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;

    let first_batch: Vec<_> = (0..12)
        .map(|i| json!({"key": format!("k{i:02}"), "data": {"float32": [i as f32, 1.0]}}))
        .collect();
    success(&f.api, &f.principal, "PutVectors", put(json!(first_batch))).await;
    let record = f
        .catalog
        .get_index("tenant_a", "sdk-bucket", "sdk.index")
        .await
        .unwrap();
    let writer = f
        .engine
        .ensure_api_writer(&f.principal, &record.id, "sdk_gateway")
        .await
        .unwrap();
    f.engine
        .checkpoint(&f.principal, &record.id, &writer, 0)
        .await
        .unwrap();

    // Update one key and add WAL tail keys.
    let second_batch: Vec<_> = (11..20)
        .map(|i| json!({"key": format!("k{i:02}"), "data": {"float32": [i as f32 + 0.5, 2.0]}}))
        .collect();
    success(&f.api, &f.principal, "PutVectors", put(json!(second_batch))).await;

    let mut all_segmented = Vec::new();
    let mut replay_check = None;
    for segment_index in 0..4 {
        let mut cursor: Option<Value> = None;
        let mut segment_keys = Vec::new();
        loop {
            let mut req = json!({
                "vectorBucketName": "sdk-bucket",
                "indexName": "sdk.index",
                "maxResults": 2,
                "returnData": true,
                "segmentCount": 4,
                "segmentIndex": segment_index
            });
            if let Some(token) = cursor.take() {
                if replay_check.is_none() {
                    let mut req_with_token = req;
                    req_with_token["nextToken"] = token.clone();
                    let next_page =
                        success(&f.api, &f.principal, "ListVectors", req_with_token).await;
                    replay_check = Some((segment_index, token, next_page.clone()));
                    for item in next_page["vectors"].as_array().unwrap() {
                        segment_keys.push(item["key"].as_str().unwrap().to_owned());
                    }
                    if let Some(next) = next_page.get("nextToken") {
                        cursor = Some(next.clone());
                        continue;
                    } else {
                        break;
                    }
                }
                req["nextToken"] = token;
            }
            let page = success(&f.api, &f.principal, "ListVectors", req).await;
            for item in page["vectors"].as_array().unwrap() {
                segment_keys.push(item["key"].as_str().unwrap().to_owned());
            }
            if let Some(next) = page.get("nextToken") {
                cursor = Some(next.clone());
            } else {
                break;
            }
        }
        for key in segment_keys {
            assert!(
                !all_segmented.contains(&key),
                "duplicate key across segments: {key}"
            );
            all_segmented.push(key);
        }
    }
    all_segmented.sort();
    let expected: Vec<String> = (0..20).map(|i| format!("k{i:02}")).collect();
    assert_eq!(all_segmented, expected);

    // Concurrent write after the cut must not leak into subsequent replays of the saved token.
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        put(json!([{"key":"k99-after-cut","data":{"float32":[9.0, 9.0]}}])),
    )
    .await;

    // Token replay succeeds for identical segment, and mismatched segment rejects with 400.
    let (seg_idx, tok, expected_next_page) = replay_check.unwrap();
    let replayed = success(
        &f.api,
        &f.principal,
        "ListVectors",
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "maxResults": 2,
            "returnData": true,
            "segmentCount": 4,
            "segmentIndex": seg_idx,
            "nextToken": tok
        }),
    )
    .await;
    assert_eq!(replayed, expected_next_page);

    for bad in [
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "maxResults": 2,
            "returnData": true,
            "segmentCount": 4,
            "segmentIndex": (seg_idx + 1) % 4,
            "nextToken": tok
        }),
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "maxResults": 2,
            "returnData": true,
            "segmentCount": 2,
            "segmentIndex": 0,
            "nextToken": tok
        }),
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "segmentCount": 4
        }),
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "segmentIndex": 0
        }),
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "segmentCount": 4,
            "segmentIndex": 4
        }),
        json!({
            "vectorBucketName": "sdk-bucket",
            "indexName": "sdk.index",
            "segmentCount": 0,
            "segmentIndex": 0
        }),
    ] {
        let resp = call(&f.api, &f.principal, "ListVectors", bad).await;
        assert_eq!(resp.status, 400);
        assert_eq!(resp.error_code, Some("ValidationException"));
    }
}

#[tokio::test]
async fn native_api_provides_typed_interface_alongside_s3vectors_adapter() {
    let f = fixture();
    let native = NativeApi::new(Arc::new(f.api));
    let ns = NamespaceRef {
        namespace: "native-bucket".into(),
        index: "native.idx".into(),
    };
    native
        .create_namespace(
            &f.principal,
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
            &f.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    Document {
                        key: "doc-1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: [("kind".into(), json!("code")), ("rank".into(), json!(10))]
                            .into(),
                        text: None,
                    },
                    Document {
                        key: "doc-2".into(),
                        vector: vec![0.0, 1.0],
                        metadata: [("kind".into(), json!("docs")), ("rank".into(), json!(2))]
                            .into(),
                        text: None,
                    },
                ],
                idempotency_key: Some("native-compat-1".into()),
            },
        )
        .await
        .unwrap();
    let found = native
        .search(
            &f.principal,
            NativeSearchRequest {
                namespace: ns.clone(),
                vector: vec![1.0, 0.0],
                top_k: 5,
                filter: Some(Filter::Gte {
                    field: "rank".into(),
                    value: serde_json::Number::from(5),
                }),
                include_metadata: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(found.metric, Metric::Cosine);
    assert_eq!(found.hits.len(), 1);
    assert_eq!(found.hits[0].key, "doc-1");

    let fetched = native
        .get(
            &f.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-1".into(), "doc-2".into()],
                include_vector: true,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 2);

    native
        .delete(
            &f.principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec!["doc-2".into()],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
    let after = native
        .get(
            &f.principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec!["doc-1".into(), "doc-2".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].key, "doc-1");
}

#[tokio::test]
async fn non_filterable_metadata_keys_enforced_on_queries_and_returned_on_reads() {
    let f = fixture();
    success(
        &f.api,
        &f.principal,
        "CreateVectorBucket",
        json!({"vectorBucketName": "nf-bucket"}),
    )
    .await;
    success(
        &f.api,
        &f.principal,
        "CreateIndex",
        json!({
            "vectorBucketName": "nf-bucket",
            "indexName": "nf.idx",
            "dataType": "float32",
            "dimension": 2,
            "distanceMetric": "cosine",
            "metadataConfiguration": {
                "nonFilterableMetadataKeys": ["raw_text", "blob_url"]
            }
        }),
    )
    .await;
    let index_info = success(
        &f.api,
        &f.principal,
        "GetIndex",
        json!({"vectorBucketName": "nf-bucket", "indexName": "nf.idx"}),
    )
    .await;
    assert_eq!(
        index_info["index"]["metadataConfiguration"]["nonFilterableMetadataKeys"],
        json!(["raw_text", "blob_url"])
    );
    success(
        &f.api,
        &f.principal,
        "PutVectors",
        json!({
            "vectorBucketName": "nf-bucket",
            "indexName": "nf.idx",
            "vectors": [{
                "key": "item-1",
                "data": {"float32": [1.0, 0.0]},
                "metadata": {
                    "tier": "pro",
                    "raw_text": "full transcript body",
                    "blob_url": "https://example.invalid/doc/1"
                }
            }]
        }),
    )
    .await;

    let read = success(
        &f.api,
        &f.principal,
        "GetVectors",
        json!({
            "vectorBucketName": "nf-bucket",
            "indexName": "nf.idx",
            "keys": ["item-1"],
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(
        read["vectors"][0]["metadata"]["raw_text"],
        "full transcript body"
    );

    let ok_query = success(
        &f.api,
        &f.principal,
        "QueryVectors",
        json!({
            "vectorBucketName": "nf-bucket",
            "indexName": "nf.idx",
            "topK": 3,
            "queryVector": {"float32": [1.0, 0.0]},
            "filter": {"tier": "pro"},
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(ok_query["vectors"].as_array().unwrap().len(), 1);
    assert_eq!(
        ok_query["vectors"][0]["metadata"]["blob_url"],
        "https://example.invalid/doc/1"
    );

    for bad_filter in [
        json!({"raw_text": "full transcript body"}),
        json!({"blob_url": {"$exists": true}}),
        json!({"$and": [{"tier": "pro"}, {"$or": [{"raw_text": {"$in": ["a"]}}, {"tier": "free"}]}]}),
    ] {
        let rejected = call(
            &f.api,
            &f.principal,
            "QueryVectors",
            json!({
                "vectorBucketName": "nf-bucket",
                "indexName": "nf.idx",
                "topK": 3,
                "queryVector": {"float32": [1.0, 0.0]},
                "filter": bad_filter
            }),
        )
        .await;
        assert_eq!(rejected.status, 400);
        assert_eq!(rejected.error_code, Some("ValidationException"));
    }
}

#[tokio::test]
async fn bucket_policy_and_resource_tagging_lifecycle() {
    let f = fixture();
    initialize(&f, "euclidean", 2).await;

    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "GetVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-bucket"}),
        )
        .await
        .status,
        404
    );

    let policy =
        r#"{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"s3vectors:*"}]}"#;
    success(
        &f.api,
        &f.principal,
        "PutVectorBucketPolicy",
        json!({"vectorBucketName": "sdk-bucket", "policy": policy}),
    )
    .await;
    let fetched = success(
        &f.api,
        &f.principal,
        "GetVectorBucketPolicy",
        json!({"vectorBucketName": "sdk-bucket"}),
    )
    .await;
    assert_eq!(fetched["policy"], policy);
    success(
        &f.api,
        &f.principal,
        "DeleteVectorBucketPolicy",
        json!({"vectorBucketName": "sdk-bucket"}),
    )
    .await;
    assert_eq!(
        call(
            &f.api,
            &f.principal,
            "GetVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-bucket"}),
        )
        .await
        .status,
        404
    );

    let index_arn = "arn:aws:s3vectors:us-west-2:123456789012:bucket/sdk-bucket/index/sdk.index";
    success(
        &f.api,
        &f.principal,
        "TagResource",
        json!({"resourceArn": index_arn, "tags": {"env": "prod", "owner": "search"}}),
    )
    .await;
    let tags = success(
        &f.api,
        &f.principal,
        "ListTagsForResource",
        json!({"resourceArn": index_arn}),
    )
    .await;
    assert_eq!(tags["tags"], json!({"env": "prod", "owner": "search"}));
    success(
        &f.api,
        &f.principal,
        "UntagResource",
        json!({"resourceArn": index_arn, "tagKeys": ["owner"]}),
    )
    .await;
    let remaining = success(
        &f.api,
        &f.principal,
        "ListTagsForResource",
        json!({"resourceArn": index_arn}),
    )
    .await;
    assert_eq!(remaining["tags"], json!({"env": "prod"}));
}
