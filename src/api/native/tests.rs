use super::*;
use crate::{
    api::ApiConfig, catalog::MemoryCatalog, metadata::memory::MemoryMetadata,
    model::FORMAT_VERSION, storage::ObjectStoreBlob,
};
use serde_json::json;

fn native_fixture() -> (NativeApi, Principal) {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    ));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "native-test".into(),
            },
        )
        .unwrap(),
    );
    (
        NativeApi::new(api),
        Principal::local("native-tenant".into()).unwrap(),
    )
}

#[tokio::test]
async fn native_api_supports_typed_namespace_crud_filtered_search_and_idempotency() {
    let (native, principal) = native_fixture();
    let ns_a = NamespaceRef {
        namespace: "app-ns".into(),
        index: "docs-v1".into(),
    };
    let ns_b = NamespaceRef {
        namespace: "app-ns".into(),
        index: "docs-v2".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    native
        .create_namespace(&principal, &ns_a, &schema)
        .await
        .unwrap();
    // Sharing the same namespace container across indexes succeeds cleanly.
    native
        .create_namespace(&principal, &ns_b, &schema)
        .await
        .unwrap();

    let docs = vec![
        Document {
            key: "d1".into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::from([("tier".into(), json!("pro")), ("score".into(), json!(10))]),
            text: None,
        },
        Document {
            key: "d2".into(),
            vector: vec![0.9, 0.1],
            metadata: BTreeMap::from([("tier".into(), json!("free")), ("score".into(), json!(5))]),
            text: None,
        },
    ];
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns_a.clone(),
                documents: docs.clone(),
                idempotency_key: Some("native-idem-1".into()),
            },
        )
        .await
        .unwrap();
    // Idempotent replay succeeds; mismatched body with same key conflicts.
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns_a.clone(),
                documents: docs,
                idempotency_key: Some("native-idem-1".into()),
            },
        )
        .await
        .unwrap();
    assert!(matches!(
        native
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns_a.clone(),
                    documents: vec![Document {
                        key: "d3".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    }],
                    idempotency_key: Some("native-idem-1".into()),
                },
            )
            .await,
        Err(Error::IdempotencyConflict)
    ));

    let search = native
        .search(
            &principal,
            NativeSearchRequest {
                namespace: ns_a.clone(),
                vector: vec![1.0, 0.0],
                top_k: 5,
                filter: Some(Filter::And {
                    filters: vec![
                        Filter::In {
                            field: "tier".into(),
                            values: vec![json!("pro"), json!("enterprise")],
                        },
                        Filter::Gt {
                            field: "score".into(),
                            value: serde_json::Number::from(8),
                        },
                    ],
                }),
                include_metadata: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(search.metric, Metric::Euclidean);
    assert_eq!(search.hits.len(), 1);
    assert_eq!(search.hits[0].key, "d1");
    assert_eq!(
        search.hits[0].metadata.as_ref().unwrap()["tier"],
        json!("pro")
    );

    let fetched = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns_a.clone(),
                keys: vec!["d2".into(), "d1".into()],
                include_vector: true,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 2);
    assert_eq!(fetched[0].key, "d2");
    assert_eq!(fetched[0].vector, vec![0.9, 0.1]);
    assert!(fetched[0].metadata.is_empty());

    native
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns_a.clone(),
                keys: vec!["d2".into()],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
    let after_delete = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns_a,
                keys: vec!["d2".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert!(after_delete.is_empty());
}

#[tokio::test]
async fn native_api_supports_chunked_500_doc_batches_non_filterable_keys_and_unified_query() {
    let (native, principal) = native_fixture();
    let ns = NamespaceRef {
        namespace: "ns-unified".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let created = native
        .create_namespace_with_metadata_config(&principal, &ns, &schema, vec!["secret".into()])
        .await
        .unwrap();
    assert_eq!(created.non_filterable_metadata_keys, vec!["secret"]);
    assert_eq!(
        native.get_namespace(&principal, &ns).await.unwrap().id,
        created.id
    );
    let (listed, _) = native
        .list_namespaces(&principal, Some("ns-"), 10, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].bucket, "ns-unified");

    let docs: Vec<Document> = (0..500)
        .map(|idx| Document {
            key: format!("doc-{idx:03}"),
            vector: if idx == 0 {
                vec![1.0, 0.0]
            } else {
                vec![0.0, (idx as f32) + 1.0]
            },
            metadata: BTreeMap::from([
                (
                    "tier".into(),
                    json!(if idx % 2 == 0 { "pro" } else { "free" }),
                ),
                ("secret".into(), json!("unindexed")),
            ]),
            text: Some(if idx == 0 {
                "distributed vector search engine".into()
            } else {
                format!("filler record {idx}")
            }),
        })
        .collect();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: Some("bulk-500-upsert".into()),
            },
        )
        .await
        .unwrap();

    let fetched = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-000".into()],
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 1);
    assert_eq!(
        fetched[0].text.as_deref(),
        Some("distributed vector search engine")
    );

    let blocked = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0]),
                text_query: None,
                top_k: 5,
                filter: Some(Filter::Eq {
                    field: "secret".into(),
                    value: json!("unindexed"),
                }),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await;
    assert!(matches!(blocked, Err(Error::Invalid(_))));

    let vec_res = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0]),
                text_query: None,
                top_k: 1,
                filter: Some(Filter::Eq {
                    field: "tier".into(),
                    value: json!("pro"),
                }),
                fusion: FusionStrategy::default(),
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(vec_res.mode, NativeQueryMode::Vector);
    assert_eq!(vec_res.hits.len(), 1);
    assert_eq!(vec_res.hits[0].key, "doc-000");
    assert_eq!(vec_res.hits[0].vector_rank, Some(1));
    assert_eq!(
        vec_res.hits[0].text.as_deref(),
        Some("distributed vector search engine")
    );

    let lex_res = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Lexical,
                vector: None,
                text_query: Some("distributed search".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await;
    #[cfg(feature = "lexical-search")]
    {
        let lex_res = lex_res.unwrap();
        assert_eq!(lex_res.hits[0].key, "doc-000");
        assert_eq!(lex_res.hits[0].lexical_rank, Some(1));
        assert!(lex_res.hits[0].lexical_score.is_some());
        assert_eq!(
            lex_res.hits[0].text.as_deref(),
            Some("distributed vector search engine")
        );
    }
    #[cfg(not(feature = "lexical-search"))]
    assert!(matches!(lex_res, Err(Error::Unsupported(_))));

    let hyb_res = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(vec![1.0, 0.0]),
                text_query: Some("distributed search".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Linear { alpha: 0.5 },
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await;
    #[cfg(feature = "lexical-search")]
    {
        let hyb_res = hyb_res.unwrap();
        assert_eq!(hyb_res.hits[0].key, "doc-000");
        assert!(hyb_res.hits[0].lexical_rank.is_some());
        assert!(hyb_res.hits[0].vector_rank.is_some());
        assert_eq!(
            hyb_res.hits[0].text.as_deref(),
            Some("distributed vector search engine")
        );
    }
    #[cfg(not(feature = "lexical-search"))]
    assert!(matches!(hyb_res, Err(Error::Unsupported(_))));

    let delete_keys: Vec<String> = (0..500).map(|idx| format!("doc-{idx:03}")).collect();
    native
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: delete_keys,
                idempotency_key: Some("bulk-500-delete".into()),
            },
        )
        .await
        .unwrap();
    let gone = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-000".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert!(gone.is_empty());

    native.delete_namespace(&principal, &ns).await.unwrap();
    assert!(matches!(
        native.get_namespace(&principal, &ns).await,
        Err(Error::NotFound)
    ));
}

#[test]
fn chunk_planner_leaves_slot_framing_headroom_for_768d_500_doc_batches() {
    use s3v_proto::{
        CommitToken, IndexId, SlotData, SlotHeader, SlotKind, SlotPlan, SlotRecord, WalBatch,
    };

    let id = IndexId {
        tenant: "native-tenant".into(),
        index: "slot-headroom-test".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let mut base = vec![0.125f32; 768];
    base[0] = 1.0;
    let mutations: Vec<Mutation> = (0..500)
        .map(|idx| {
            let mut vector = base.clone();
            vector[1] = (idx as f32) * 0.001;
            Mutation::Upsert {
                document: Document {
                    key: format!("big-{idx:04}"),
                    vector,
                    metadata: BTreeMap::from([("idx".into(), json!(idx))]),
                    text: None,
                },
            }
        })
        .collect();

    let chunks = super::super::s3vectors::plan_mutation_chunks(&schema, &mutations).unwrap();
    assert!(chunks.len() > 1);
    let mut cursor = 0usize;
    while cursor < mutations.len() {
        let (end, bytes) =
            super::super::s3vectors::next_mutation_chunk(&schema, &mutations, cursor).unwrap();
        assert!(bytes <= super::super::s3vectors::MAX_CHUNK_MUTATION_BYTES);
        assert!(end > cursor && end - cursor <= MAX_MUTATIONS);
        cursor = end;
    }
    for (idx, (range, _)) in chunks.into_iter().enumerate() {
        let chunk_mutations = mutations[range].to_vec();
        let req_id = Uuid::new_v4().to_string();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: req_id.clone(),
            mutations: chunk_mutations,
        };
        let batch_digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
        let slot_record = SlotRecord::Data(SlotData {
            plan: SlotPlan {
                header: SlotHeader {
                    slot_format_version: s3v_proto::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: (idx as u64) + 1,
                    kind: SlotKind::Data,
                    epoch: 1,
                    owner: "native-test".into(),
                    attempt_id: Uuid::new_v4().to_string(),
                },
                schema_version: schema.version,
                request_id: req_id,
                batch_digest,
                token: CommitToken {
                    first_sequence: 1,
                    last_sequence: batch.mutations.len() as u64,
                },
            },
            batch,
        });
        let encoded = s3v_format::slot::encode_slot(&slot_record, &id, &schema)
            .expect("planned chunk must fit inside MAX_SLOT_PAYLOAD_BYTES");
        assert!(encoded.len() <= s3v_format::slot::MAX_SLOT_PAYLOAD_BYTES);
    }

    // Invalid single document fails upfront inside next_mutation_chunk / plan_mutation_chunks.
    let bad = [Mutation::Upsert {
        document: Document {
            key: "bad-dim".into(),
            vector: vec![1.0, 2.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    assert!(matches!(
        super::super::s3vectors::next_mutation_chunk(&schema, &bad, 0),
        Err(Error::Invalid(_))
    ));

    let base_id = Uuid::new_v4().to_string();
    assert_eq!(
        super::super::s3vectors::chunk_request_id(&base_id, 0),
        base_id
    );
    let next_id = super::super::s3vectors::chunk_request_id(&base_id, 1);
    assert_ne!(next_id, base_id);
    assert!(s3v_format::layout::validate_write_id(&next_id).is_ok());
}

#[tokio::test]
async fn native_read_cache_invalidates_on_delete_and_recreation() {
    let (native, principal) = native_fixture();
    let ns = NamespaceRef {
        namespace: "cache-ns".into(),
        index: "cache-idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    native
        .create_namespace(&principal, &ns, &schema)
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
                    metadata: BTreeMap::from([("env".into(), json!("prod"))]),
                    text: Some("hello cached index".into()),
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    // Populate index_cache via get/search/query.
    let got = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-1".into()],
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(got.len(), 1);
    let search = native
        .search(
            &principal,
            NativeSearchRequest {
                namespace: ns.clone(),
                vector: vec![1.0, 0.0],
                top_k: 1,
                filter: None,
                include_metadata: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(search.hits.len(), 1);

    #[cfg(feature = "lexical-search")]
    {
        let lex = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some("hello".into()),
                    top_k: 1,
                    filter: None,
                    include_vector: true,
                    include_metadata: true,
                    include_text: true,
                    fusion: FusionStrategy::default(),
                },
            )
            .await
            .unwrap();
        assert_eq!(lex.hits.len(), 1);
        assert_eq!(lex.hits[0].text.as_deref(), Some("hello cached index"));
        assert_eq!(lex.hits[0].vector.as_deref(), Some(&[1.0, 0.0][..]));
        let hyb = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(vec![1.0, 0.0]),
                    text_query: Some("cached".into()),
                    top_k: 1,
                    filter: None,
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                    fusion: FusionStrategy::default(),
                },
            )
            .await
            .unwrap();
        assert_eq!(hyb.hits.len(), 1);
        assert_eq!(hyb.hits[0].text.as_deref(), Some("hello cached index"));
        assert_eq!(
            hyb.hits[0]
                .metadata
                .as_ref()
                .and_then(|m| m.get("env"))
                .and_then(Value::as_str),
            Some("prod")
        );
    }

    // Delete namespace -> invalidates index_cache so subsequent get/search fails with NotFound.
    native.delete_namespace(&principal, &ns).await.unwrap();
    assert!(matches!(
        native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec!["doc-1".into()],
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
            )
            .await,
        Err(Error::NotFound)
    ));

    // Recreate namespace with new document; reads reflect the new IndexId cleanly.
    native
        .create_namespace(&principal, &ns, &schema)
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "doc-2".into(),
                    vector: vec![0.0, 1.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
    let recreated = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec!["doc-2".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(recreated.len(), 1);
    assert_eq!(recreated[0].key, "doc-2");
}

#[tokio::test]
async fn query_batch_accounts_extra_slots_against_engine_admission_and_preserves_order() {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            Arc::new(ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
            crate::engine::EngineLimits {
                operations: 2,
                cpu_tasks: 8,
                background_operations: 1,
            },
        )
        .unwrap(),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "batch-admission-test".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api).with_limits(NativeApiLimits {
        max_query_batch: 16,
        ..NativeApiLimits::default()
    });
    let principal = Principal::local("batch-cap-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "batch-cap-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    native
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: FORMAT_VERSION,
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
                documents: vec![
                    Document {
                        key: "a".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                    Document {
                        key: "b".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                ],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    // Occupy 1 of 2 engine operation permits so query_batch scales down to concurrency=1
    // instead of consuming 4 slots concurrently under cpu_tasks=8, max_query_batch=16.
    let held = engine.admit_operation().unwrap();
    let items: Vec<NativeQueryBatchItem> = (0..6)
        .map(|i| NativeQueryBatchItem {
            request: NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(if i % 2 == 0 {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                }),
                text_query: None,
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            text_fields: None,
            facets: Vec::new(),
        })
        .collect();
    let res = native
        .query_batch(&principal, &ns, items, ReadConsistency::Strong)
        .await
        .unwrap();
    drop(held);
    assert_eq!(res.results.len(), 6);
    for (i, r) in res.results.iter().enumerate() {
        assert_eq!(r.hits[0].key, if i % 2 == 0 { "a" } else { "b" });
    }

    // Holding both engine permits makes additional batch admission fail closed cleanly.
    let held1 = engine.admit_operation().unwrap();
    let held2 = engine.admit_operation().unwrap();
    let err = native
        .query_batch(
            &principal,
            &ns,
            vec![NativeQueryBatchItem {
                request: NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Vector,
                    vector: Some(vec![1.0, 0.0]),
                    text_query: None,
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                text_fields: None,
                facets: Vec::new(),
            }],
            ReadConsistency::Strong,
        )
        .await
        .unwrap_err();
    drop((held1, held2));
    assert!(matches!(err, Error::Capacity(_)));
}

#[tokio::test]
async fn query_batch_uses_unordered_concurrency_without_head_of_line_blocking_and_preserves_order()
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct HeadOfLineTestBlobStore {
        inner: ObjectStoreBlob,
        gets: AtomicUsize,
        release_first: Notify,
    }

    #[async_trait::async_trait]
    impl crate::storage::BlobStore for HeadOfLineTestBlobStore {
        async fn put(&self, prefix: &str, data: bytes::Bytes) -> Result<crate::model::ObjectRef> {
            self.inner.put(prefix, data).await
        }

        async fn get(&self, reference: &crate::model::ObjectRef) -> Result<bytes::Bytes> {
            let idx = self.gets.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                while self.gets.load(Ordering::SeqCst) < 3 {
                    let notified = self.release_first.notified();
                    if self.gets.load(Ordering::SeqCst) >= 3 {
                        break;
                    }
                    notified.await;
                }
            } else if idx >= 2 {
                self.release_first.notify_waiters();
            }
            self.inner.get(reference).await
        }
    }

    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let blobs = Arc::new(HeadOfLineTestBlobStore {
        inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        gets: AtomicUsize::new(0),
        release_first: Notify::new(),
    });
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            crate::engine::EngineLimits {
                operations: 8,
                cpu_tasks: 4,
                background_operations: 1,
            },
        )
        .unwrap(),
    );
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "batch-unordered-test".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api).with_limits(NativeApiLimits {
        max_query_batch: 16,
        ..NativeApiLimits::default()
    });
    let principal = Principal::local("unordered-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "unordered-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    native
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: FORMAT_VERSION,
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
                documents: vec![
                    Document {
                        key: "a".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                    Document {
                        key: "b".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                ],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let items: Vec<NativeQueryBatchItem> = (0..3)
        .map(|i| NativeQueryBatchItem {
            request: NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(if i % 2 == 0 {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                }),
                text_query: None,
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            text_fields: None,
            facets: Vec::new(),
        })
        .collect();
    // batch_concurrency is 2 (cpu_tasks=4 => 4/2=2). Item 0 pauses until the second slot
    // finishes item 1 and dispatches item 2, proving buffer_unordered avoids HoL blocking.
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        native.query_batch(&principal, &ns, items, ReadConsistency::Strong),
    )
    .await
    .expect("query_batch must not block behind a stalled head item")
    .unwrap();
    assert_eq!(res.results.len(), 3);
    assert_eq!(res.results[0].hits[0].key, "a");
    assert_eq!(res.results[1].hits[0].key, "b");
    assert_eq!(res.results[2].hits[0].key, "a");
}

#[tokio::test]
async fn list_namespaces_hydrates_concurrently_filters_not_found_and_preserves_order() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct ConcurrentHydrateCatalog {
        inner: MemoryCatalog,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
        block_bucket: &'static str,
        missing_bucket: &'static str,
        other_entered: AtomicBool,
        second_entered: Notify,
    }

    #[async_trait::async_trait]
    impl Catalog for ConcurrentHydrateCatalog {
        async fn create_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.create_bucket(tenant, name).await
        }

        async fn get_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.get_bucket(tenant, name).await
        }

        async fn list_buckets(
            &self,
            tenant: &str,
            request: ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
        {
            self.inner.list_buckets(tenant, request).await
        }

        async fn create_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            self.inner.create_index(tenant, bucket, name, schema).await
        }

        async fn get_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(current, Ordering::SeqCst);
            if bucket == self.block_bucket {
                while !self.other_entered.load(Ordering::SeqCst) {
                    let notified = self.second_entered.notified();
                    if self.other_entered.load(Ordering::SeqCst) {
                        break;
                    }
                    notified.await;
                }
            } else {
                self.other_entered.store(true, Ordering::SeqCst);
                self.second_entered.notify_waiters();
            }
            let result = if bucket == self.missing_bucket {
                Err(CatalogError::NotFound)
            } else {
                self.inner.get_index(tenant, bucket, name).await
            };
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }

        async fn list_indexes(
            &self,
            tenant: &str,
            bucket: &str,
            request: ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
            self.inner.list_indexes(tenant, bucket, request).await
        }
    }

    let metadata = Arc::new(MemoryMetadata::new());
    let inner = MemoryCatalog::new(metadata.clone());
    let catalog = Arc::new(ConcurrentHydrateCatalog {
        inner,
        in_flight: AtomicUsize::new(0),
        max_in_flight: AtomicUsize::new(0),
        block_bucket: "ns-00",
        missing_bucket: "ns-05",
        other_entered: AtomicBool::new(false),
        second_entered: Notify::new(),
    });
    let engine = Arc::new(Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    ));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "list-hydrate-test".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("hydrate-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    for i in 0..12 {
        native
            .create_namespace(
                &principal,
                &NamespaceRef {
                    namespace: format!("ns-{i:02}"),
                    index: DEFAULT_INDEX_NAME.into(),
                },
                &schema,
            )
            .await
            .unwrap();
    }
    let (listed, next) = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        native.list_namespaces(&principal, Some("ns-"), 20, None),
    )
    .await
    .expect("list_namespaces must hydrate concurrently without deadlocking")
    .unwrap();
    assert!(next.is_none());
    let names: Vec<&str> = listed.iter().map(|r| r.bucket.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "ns-00", "ns-01", "ns-02", "ns-03", "ns-04", "ns-06", "ns-07", "ns-08", "ns-09",
            "ns-10", "ns-11",
        ]
    );
    let max_conc = catalog.max_in_flight.load(Ordering::SeqCst);
    assert!(
        (2..=8).contains(&max_conc),
        "expected bounded concurrency in 2..=8, got {max_conc}"
    );
}

#[tokio::test]
async fn g1f_list_namespaces_honors_configured_max_list_namespaces_limit() {
    let metadata = Arc::new(MemoryMetadata::new());
    let blobs: Arc<dyn crate::storage::BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = Arc::new(Engine::new(metadata.clone(), blobs));
    let catalog = Arc::new(MemoryCatalog::new(metadata));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "list-limit-test".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api).with_limits(NativeApiLimits {
        max_list_namespaces_limit: 500,
        ..NativeApiLimits::default()
    });
    let principal = Principal::local("list-limit-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    native
        .create_namespace(
            &principal,
            &NamespaceRef {
                namespace: "ns-alpha".into(),
                index: DEFAULT_INDEX_NAME.into(),
            },
            &schema,
        )
        .await
        .unwrap();
    let (listed, next) = native
        .list_namespaces(&principal, None, 250, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert!(next.is_none());
    assert!(matches!(
        native.list_namespaces(&principal, None, 501, None).await,
        Err(Error::Invalid(_))
    ));
}

#[tokio::test]
async fn strong_query_and_batch_reuse_published_base_and_observe_closure_without_staleness() {
    use crate::metadata::Metadata;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct QueryBaseStore {
        inner: Arc<InMemory>,
        control_gets: AtomicUsize,
        cut_gets: AtomicUsize,
        root_gets: AtomicUsize,
    }

    impl std::fmt::Display for QueryBaseStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("QueryBaseStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for QueryBaseStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/slot-control") {
                self.control_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                self.cut_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.root_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(QueryBaseStore {
        inner: Arc::new(InMemory::new()),
        control_gets: AtomicUsize::new(0),
        cut_gets: AtomicUsize::new(0),
        root_gets: AtomicUsize::new(0),
    });
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "native-strong-rtt", None)
            .unwrap()
            .with_production_defaults(),
    );
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let blobs: Arc<dyn crate::storage::BlobStore> = Arc::new(ObjectStoreBlob::new(store.clone()));
    let engine = Arc::new(Engine::new(metadata.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "native-strong-rtt-owner".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("native-strong-rtt-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "strong-rtt-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    let created = native
        .create_namespace(&principal, &ns, &schema)
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "d1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let query_req = NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0]),
        text_query: None,
        top_k: 1,
        filter: None,
        fusion: FusionStrategy::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };
    let strong_opts = NativeQueryOptions {
        consistency: ReadConsistency::Strong,
        ..NativeQueryOptions::default()
    };

    // First strong query warms published_bases.
    let first = native
        .query_with_options(&principal, query_req.clone(), strong_opts.clone())
        .await
        .unwrap();
    assert_eq!(first.hits.len(), 1);
    assert_eq!(first.hits[0].key, "d1");

    // Repeated strong single query and query_batch must re-read authoritative slot-control
    // while skipping redundant immutable sealed_cut and root GETs.
    store.control_gets.store(0, Ordering::SeqCst);
    store.cut_gets.store(0, Ordering::SeqCst);
    store.root_gets.store(0, Ordering::SeqCst);
    let second = native
        .query_with_options(&principal, query_req.clone(), strong_opts.clone())
        .await
        .unwrap();
    assert_eq!(second.hits.len(), 1);
    assert_eq!(second.hits[0].key, "d1");
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 0);

    store.control_gets.store(0, Ordering::SeqCst);
    let batch = native
        .query_batch(
            &principal,
            &ns,
            vec![NativeQueryBatchItem {
                request: query_req.clone(),
                text_fields: None,
                facets: Vec::new(),
            }],
            ReadConsistency::Strong,
        )
        .await
        .unwrap();
    assert_eq!(batch.results.len(), 1);
    assert_eq!(batch.results[0].hits[0].key, "d1");
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 0);

    // Closing the resource updates slot-control and invalidates published_bases so
    // resource_retirement, check_index_open, and strong query immediately observe closure.
    metadata.retire_resource(&created.id).await.unwrap();
    assert!(
        metadata
            .resource_retirement(&created.id)
            .await
            .unwrap()
            .is_some()
    );
    assert!(matches!(
        engine.check_index_open(&created.id).await,
        Err(Error::NotFound)
    ));
    assert!(matches!(
        native
            .query_with_options(&principal, query_req, strong_opts)
            .await,
        Err(Error::NotFound)
    ));
}

#[tokio::test]
async fn stale_cached_index_record_self_heals_on_recreated_purged_namespace_and_preserves_real_corruption()
 {
    use object_store::{ObjectStore, ObjectStoreExt};

    let store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "test-ns", None).unwrap(),
    );
    let catalog = Arc::new(
        crate::catalog::ObjectCatalog::new(store.clone(), "test-ns", None, metadata.clone())
            .unwrap(),
    );

    let mk_native = |owner: &str| {
        let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: owner.into(),
                },
            )
            .unwrap(),
        );
        NativeApi::new(api)
    };

    let native_a = mk_native("pod-a");
    let native_b = mk_native("pod-b");
    let principal = Principal::local("cross-pod-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "reused-ns".into(),
        index: "default".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };

    native_a
        .create_namespace(&principal, &ns, &schema)
        .await
        .unwrap();
    native_a
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "doc-old".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    // Pod B warms its IndexRecordCache on the old namespace.
    let old_got = native_b
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-old".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(old_got.len(), 1);
    let old_record = catalog
        .get_index(principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();

    // Pod A deletes and recreates the same namespace name; old shard objects are purged from storage.
    native_a.delete_namespace(&principal, &ns).await.unwrap();
    let old_prefix = object_store::path::Path::from(format!(
        "v1/tenants/{}/indexes/{}/",
        principal.tenant(),
        old_record.id.index
    ));
    let mut old_keys = Vec::new();
    let mut list = store.list(Some(&old_prefix));
    while let Some(meta) = futures::TryStreamExt::try_next(&mut list).await.unwrap() {
        old_keys.push(meta.location);
    }
    for key in old_keys {
        store.delete(&key).await.unwrap();
    }

    native_a
        .create_namespace(&principal, &ns, &schema)
        .await
        .unwrap();
    native_a
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "doc-new".into(),
                    vector: vec![0.0, 1.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    // Pod B still holds the stale cached IndexRecord, yet fetch and query self-heal immediately.
    let new_got = native_b
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["doc-new".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(new_got.len(), 1);
    assert_eq!(new_got[0].key, "doc-new");

    let queried = native_b
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 1.0]),
                text_query: None,
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(queried.hits.len(), 1);
    assert_eq!(queried.hits[0].key, "doc-new");

    // Corrupting a newly written WAL payload on the active unchanged namespace must fail closed with Corrupt.
    let active_record = catalog
        .get_index(principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    let active_wal_prefix = object_store::path::Path::from(format!(
        "v1/tenants/{}/indexes/{}/wal/",
        principal.tenant(),
        active_record.id.index
    ));
    let mut existing_wals = std::collections::BTreeSet::new();
    let mut wal_stream = store.list(Some(&active_wal_prefix));
    while let Some(meta) = futures::TryStreamExt::try_next(&mut wal_stream)
        .await
        .unwrap()
    {
        existing_wals.insert(meta.location);
    }

    native_a
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "doc-corrupt".into(),
                    vector: vec![0.0, 1.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let mut corrupted_count = 0usize;
    let mut wal_stream2 = store.list(Some(&active_wal_prefix));
    while let Some(meta) = futures::TryStreamExt::try_next(&mut wal_stream2)
        .await
        .unwrap()
    {
        if !existing_wals.contains(&meta.location) {
            store
                .put(
                    &meta.location,
                    object_store::PutPayload::from_static(b"corrupt"),
                )
                .await
                .unwrap();
            corrupted_count += 1;
        }
    }
    assert!(
        corrupted_count >= 1,
        "expected new WAL object for doc-corrupt"
    );

    let err = native_b
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 1.0]),
                text_query: None,
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Corrupt(_)),
        "expected fail-closed Error::Corrupt on unchanged namespace, got {err:?}"
    );
}

#[tokio::test]
async fn sharded_vector_query_skip_matched_records_and_full_doc_modes_return_exact_top_k() {
    let (native, principal) = native_fixture();
    let ns = NamespaceRef {
        namespace: "sharded-skip-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    native
        .create_namespace_with_shards(&principal, &ns, &schema, Vec::new(), Some(4))
        .await
        .unwrap();

    let docs: Vec<Document> = (0..16)
        .map(|idx| Document {
            key: format!("doc-{idx:02}"),
            vector: vec![1.0, (idx as f32) * 0.25],
            metadata: BTreeMap::from([
                (
                    "tier".into(),
                    json!(if idx % 2 == 0 { "pro" } else { "free" }),
                ),
                ("idx".into(), json!(idx)),
            ]),
            text: Some(format!("payload-{idx:02}")),
        })
        .collect();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let query_vec = vec![1.0, 0.0];
    let top_k = 5;

    let minimal = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(minimal.hits.len(), top_k);
    assert!(minimal.facets.is_empty());

    let expected_keys: Vec<String> = (0..top_k).map(|idx| format!("doc-{idx:02}")).collect();
    let expected_distances: Vec<f64> = (0..top_k).map(|idx| (idx as f64) * 0.25).collect();
    for (idx, hit) in minimal.hits.iter().enumerate() {
        assert_eq!(hit.key, expected_keys[idx]);
        assert!((hit.distance.unwrap() - expected_distances[idx]).abs() < 1e-6);
        assert!(hit.vector.is_none());
        assert!(hit.metadata.is_none());
        assert!(hit.text.is_none());
    }

    let full = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(full.hits.len(), top_k);
    for (idx, hit) in full.hits.iter().enumerate() {
        assert_eq!(hit.key, expected_keys[idx]);
        assert!((hit.distance.unwrap() - expected_distances[idx]).abs() < 1e-6);
        assert_eq!(hit.vector.as_deref(), Some(&[1.0, (idx as f32) * 0.25][..]));
        assert_eq!(
            hit.metadata.as_ref().and_then(|m| m.get("idx")),
            Some(&json!(idx))
        );
        assert_eq!(
            hit.text.as_deref(),
            Some(format!("payload-{idx:02}").as_str())
        );
    }

    // Also exercise query_batch (execute_native_query_sharded) in both modes.
    let batch = native
        .query_batch(
            &principal,
            &ns,
            vec![
                NativeQueryBatchItem {
                    request: NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec.clone()),
                        text_query: None,
                        top_k: 3,
                        filter: Some(Filter::Eq {
                            field: "tier".into(),
                            value: json!("pro"),
                        }),
                        fusion: FusionStrategy::default(),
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
                        vector: Some(query_vec),
                        text_query: None,
                        top_k: 3,
                        filter: Some(Filter::Eq {
                            field: "tier".into(),
                            value: json!("pro"),
                        }),
                        fusion: FusionStrategy::default(),
                        include_vector: true,
                        include_metadata: true,
                        include_text: false,
                    },
                    text_fields: None,
                    facets: Vec::new(),
                },
            ],
            ReadConsistency::Strong,
        )
        .await
        .unwrap();
    assert_eq!(batch.results.len(), 2);
    let filtered_keys = ["doc-00", "doc-02", "doc-04"];
    for (idx, key) in filtered_keys.iter().enumerate() {
        assert_eq!(batch.results[0].hits[idx].key, *key);
        assert!(batch.results[0].hits[idx].vector.is_none());
        assert!(batch.results[0].hits[idx].metadata.is_none());
        assert_eq!(batch.results[1].hits[idx].key, *key);
        assert!(batch.results[1].hits[idx].vector.is_some());
        assert_eq!(
            batch.results[1].hits[idx]
                .metadata
                .as_ref()
                .and_then(|m| m.get("tier")),
            Some(&json!("pro"))
        );
    }
}

#[tokio::test]
async fn catalog_verification_skips_cold_miss_coalesces_s3vectors_and_invalidates_on_delete() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingVerifyCatalog {
        inner: MemoryCatalog,
        get_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Catalog for CountingVerifyCatalog {
        async fn create_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.create_bucket(tenant, name).await
        }

        async fn get_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.get_bucket(tenant, name).await
        }

        async fn list_buckets(
            &self,
            tenant: &str,
            request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
        {
            self.inner.list_buckets(tenant, request).await
        }

        async fn create_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
        ) -> crate::catalog::CatalogResult<crate::catalog::IndexRecord> {
            self.inner.create_index(tenant, bucket, name, schema).await
        }

        async fn get_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::IndexRecord> {
            self.get_calls.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            self.inner.get_index(tenant, bucket, name).await
        }

        async fn list_indexes(
            &self,
            tenant: &str,
            bucket: &str,
            request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::IndexRecord>>
        {
            self.inner.list_indexes(tenant, bucket, request).await
        }

        async fn delete_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<()> {
            self.inner.delete_index(tenant, bucket, name).await
        }
    }

    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
    let catalog = Arc::new(CountingVerifyCatalog {
        inner: MemoryCatalog::new(metadata.clone()),
        get_calls: AtomicUsize::new(0),
    });
    let blobs: Arc<dyn crate::storage::BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "verify-coalesce-owner".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api.clone());
    let principal = Principal::local("verify-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "verify-bucket".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    native
        .create_namespace(&principal, &ns, &schema)
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: "k1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                }],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    // Cold cache miss (!from_cache) must issue only 1 catalog.get_index (skipping post-query verify).
    api.invalidate_cached_index(principal.tenant(), &ns.namespace, &ns.index);
    catalog.get_calls.store(0, Ordering::SeqCst);
    let q_req = NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0]),
        text_query: None,
        top_k: 1,
        filter: None,
        fusion: FusionStrategy::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };
    let res = native
        .query_with_options(&principal, q_req.clone(), NativeQueryOptions::default())
        .await
        .unwrap();
    assert_eq!(res.hits.len(), 1);
    assert_eq!(catalog.get_calls.load(Ordering::SeqCst), 1);

    // Warm S3Vectors QueryVectors & GetVectors route through strong_index_verify_coalescer.
    let s3v_query_body = serde_json::to_vec(&json!({
        "vectorBucketName": "verify-bucket",
        "indexName": DEFAULT_INDEX_NAME,
        "topK": 1,
        "queryVector": {"float32": [1.0, 0.0]}
    }))
    .unwrap();
    let s3v_get_body = serde_json::to_vec(&json!({
        "vectorBucketName": "verify-bucket",
        "indexName": DEFAULT_INDEX_NAME,
        "keys": ["k1"]
    }))
    .unwrap();
    catalog.get_calls.store(0, Ordering::SeqCst);
    let (r1, r2, r3, r4) = tokio::join!(
        api.dispatch(&principal, "QueryVectors", &s3v_query_body),
        api.dispatch(&principal, "GetVectors", &s3v_get_body),
        api.dispatch(&principal, "QueryVectors", &s3v_query_body),
        api.dispatch(&principal, "GetVectors", &s3v_get_body),
    );
    assert_eq!(r1.status, 200);
    assert_eq!(r2.status, 200);
    assert_eq!(r3.status, 200);
    assert_eq!(r4.status, 200);
    assert!(catalog.get_calls.load(Ordering::SeqCst) <= 2);

    // Delete via catalog while API cache is still warm -> strong reads immediately fail closed
    // with NotFound and invalidate the cached entry.
    catalog
        .delete_index(principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    let deleted_s3v = api
        .dispatch(&principal, "QueryVectors", &s3v_query_body)
        .await;
    assert_eq!(deleted_s3v.status, 404);
    assert!(matches!(
        native
            .query_with_options(&principal, q_req, NativeQueryOptions::default())
            .await,
        Err(Error::NotFound)
    ));
}

#[tokio::test]
async fn native_catalog_local_capacity_maps_to_429_while_durable_capacity_stays_400() {
    use crate::catalog::CatalogError;

    struct ScriptedErrorCatalog {
        next_error: std::sync::Mutex<Option<CatalogError>>,
    }

    #[async_trait::async_trait]
    impl Catalog for ScriptedErrorCatalog {
        async fn create_bucket(
            &self,
            _tenant: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn get_bucket(
            &self,
            _tenant: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn list_buckets(
            &self,
            _tenant: &str,
            _request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
        {
            Err(CatalogError::Unsupported)
        }

        async fn create_index(
            &self,
            _tenant: &str,
            _bucket: &str,
            _name: &str,
            _schema: &IndexSchema,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn get_index(
            &self,
            _tenant: &str,
            _bucket: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            Err(self
                .next_error
                .lock()
                .unwrap()
                .take()
                .unwrap_or(CatalogError::NotFound))
        }

        async fn list_indexes(
            &self,
            _tenant: &str,
            _bucket: &str,
            _request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
            Err(CatalogError::Unsupported)
        }
    }

    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
    let catalog = Arc::new(ScriptedErrorCatalog {
        next_error: std::sync::Mutex::new(None),
    });
    let blobs: Arc<dyn crate::storage::BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = Arc::new(
        Engine::new(metadata, blobs)
            .with_checkpoint_cache(1024 * 1024)
            .with_centroid_blocks(true),
    );
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "cap-classify-test".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(Arc::clone(&api));
    let principal = Principal::local("tenant-cap-err".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-cap".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };

    // Local coordination permit exhaustion through CatalogError::Dependency maps to Error::Capacity (HTTP 429).
    *catalog.next_error.lock().unwrap() = Some(CatalogError::Dependency(Box::new(
        s3v_objstore::Error::Capacity("shared operation permits".into()),
    )));
    let obj_cap_err = native.hint_cache_warm(&principal, &ns).await.unwrap_err();
    assert!(matches!(obj_cap_err, Error::Capacity(_)), "{obj_cap_err:?}");

    *catalog.next_error.lock().unwrap() = Some(CatalogError::Dependency(Box::new(
        s3v_commit::CommitError::Object(s3v_objstore::Error::Capacity(
            "shared operation permits".into(),
        )),
    )));
    let commit_cap_err = native.hint_cache_warm(&principal, &ns).await.unwrap_err();
    assert!(
        matches!(commit_cap_err, Error::Capacity(_)),
        "{commit_cap_err:?}"
    );

    // Genuine upstream failure remains Error::Dependency (HTTP 503).
    *catalog.next_error.lock().unwrap() = Some(CatalogError::Dependency(Box::new(
        std::io::Error::other("upstream 503"),
    )));
    let dep_err = native.hint_cache_warm(&principal, &ns).await.unwrap_err();
    assert!(matches!(dep_err, Error::Dependency(_)), "{dep_err:?}");

    // Durable catalog capacity / quota errors map to Error::QuotaExceeded (HTTP 400).
    *catalog.next_error.lock().unwrap() = Some(CatalogError::Capacity);
    let durable_cap = native.hint_cache_warm(&principal, &ns).await.unwrap_err();
    assert!(
        matches!(durable_cap, Error::QuotaExceeded(_)),
        "{durable_cap:?}"
    );

    *catalog.next_error.lock().unwrap() = Some(CatalogError::QuotaExceeded("namespace_count"));
    let quota_err = native.hint_cache_warm(&principal, &ns).await.unwrap_err();
    assert!(
        matches!(quota_err, Error::QuotaExceeded(_)),
        "{quota_err:?}"
    );
}

#[tokio::test]
async fn mixed_protocol_coalesced_validation_maps_local_capacity_to_429_and_dependency_to_503() {
    use crate::catalog::CatalogError;
    use tokio::sync::oneshot;

    type Gate = (oneshot::Sender<()>, oneshot::Receiver<()>);

    struct MixedCoalesceCatalog {
        calls: std::sync::atomic::AtomicUsize,
        batch1_gate: std::sync::Mutex<Option<Gate>>,
        batch2_error: std::sync::Mutex<Option<CatalogError>>,
    }

    #[async_trait::async_trait]
    impl Catalog for MixedCoalesceCatalog {
        async fn create_bucket(
            &self,
            _tenant: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn get_bucket(
            &self,
            _tenant: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn list_buckets(
            &self,
            _tenant: &str,
            _request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
        {
            Err(CatalogError::Unsupported)
        }

        async fn create_index(
            &self,
            _tenant: &str,
            _bucket: &str,
            _name: &str,
            _schema: &IndexSchema,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            Err(CatalogError::Unsupported)
        }

        async fn get_index(
            &self,
            _tenant: &str,
            _bucket: &str,
            _name: &str,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let gate = self.batch1_gate.lock().unwrap().take();
            if let Some((entered_tx, release_rx)) = gate {
                let _ = entered_tx.send(());
                let _ = release_rx.await;
                return Err(CatalogError::NotFound);
            }
            if let Some(err) = self.batch2_error.lock().unwrap().take() {
                return Err(err);
            }
            Err(CatalogError::NotFound)
        }

        async fn list_indexes(
            &self,
            _tenant: &str,
            _bucket: &str,
            _request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
            Err(CatalogError::Unsupported)
        }
    }

    let tenant = "tenant-mixed-verify";
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
    let catalog = Arc::new(MixedCoalesceCatalog {
        calls: std::sync::atomic::AtomicUsize::new(0),
        batch1_gate: std::sync::Mutex::new(None),
        batch2_error: std::sync::Mutex::new(None),
    });
    let blobs: Arc<dyn crate::storage::BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "mixed-verify-test".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(Arc::clone(&api)));
    let record = IndexRecord {
        id: crate::model::IndexId {
            tenant: tenant.into(),
            index: "idx-mixed".into(),
        },
        bucket: "ns-mixed".into(),
        name: DEFAULT_INDEX_NAME.into(),
        schema: IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        },
        non_filterable_metadata_keys: Vec::new(),
        shard_ids: Vec::new(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        tags: Default::default(),
        created_at_ms: 0,
    };
    let key = (
        tenant.to_owned(),
        record.bucket.clone(),
        record.name.clone(),
    );

    for s3v_first in [true, false] {
        catalog.calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *catalog.batch1_gate.lock().unwrap() = Some((entered_tx, release_rx));
        *catalog.batch2_error.lock().unwrap() = Some(CatalogError::Dependency(Box::new(
            s3v_objstore::Error::Capacity("shared operation permits".into()),
        )));

        // Batch 1 leader blocks inside catalog.get_index.
        let leader = tokio::spawn({
            let api = Arc::clone(&api);
            let record = record.clone();
            async move { api.verify_index_unchanged_strong(tenant, &record).await }
        });
        entered_rx.await.unwrap();

        // Enqueue both protocols onto Batch 2 in the chosen order while Batch 1 is active.
        let (s3v_task, native_task) = if s3v_first {
            let s3v_task = tokio::spawn({
                let api = Arc::clone(&api);
                let record = record.clone();
                async move { api.validate_resource(tenant, &record).await }
            });
            while api.pending_strong_verify_waiters(&key) < 1 {
                tokio::task::yield_now().await;
            }
            let native_task = tokio::spawn({
                let native = Arc::clone(&native);
                let record = record.clone();
                async move { native.verify_index_unchanged(tenant, &record).await }
            });
            while api.pending_strong_verify_waiters(&key) < 2 {
                tokio::task::yield_now().await;
            }
            (s3v_task, native_task)
        } else {
            let native_task = tokio::spawn({
                let native = Arc::clone(&native);
                let record = record.clone();
                async move { native.verify_index_unchanged(tenant, &record).await }
            });
            while api.pending_strong_verify_waiters(&key) < 1 {
                tokio::task::yield_now().await;
            }
            let s3v_task = tokio::spawn({
                let api = Arc::clone(&api);
                let record = record.clone();
                async move { api.validate_resource(tenant, &record).await }
            });
            while api.pending_strong_verify_waiters(&key) < 2 {
                tokio::task::yield_now().await;
            }
            (s3v_task, native_task)
        };

        let _ = release_tx.send(());
        let _ = leader.await.unwrap();
        let s3v_res = s3v_task.await.unwrap();
        let native_res = native_task.await.unwrap();

        assert_eq!(
            catalog.calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "s3v_first={s3v_first}: mixed waiters must share single second-batch catalog call"
        );
        assert!(
            matches!(native_res, Err(Error::Capacity(_))),
            "s3v_first={s3v_first}: Native must classify shared local capacity as Error::Capacity (429), got {native_res:?}"
        );
        assert!(
            matches!(
                s3v_res,
                Err(crate::api::Failure {
                    status: 429,
                    code: "TooManyRequestsException",
                    ..
                })
            ),
            "s3v_first={s3v_first}: S3 Vectors must map shared local capacity to 429 TooManyRequestsException, got {s3v_res:?}"
        );
    }

    // Genuine storage dependency failures continue mapping to 503 ServiceUnavailableException.
    *catalog.batch2_error.lock().unwrap() = Some(CatalogError::Dependency(Box::new(
        s3v_objstore::Error::Dependency("storage outage".into()),
    )));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    *catalog.batch1_gate.lock().unwrap() = Some((entered_tx, release_rx));
    let leader = tokio::spawn({
        let api = Arc::clone(&api);
        let record = record.clone();
        async move { api.verify_index_unchanged_strong(tenant, &record).await }
    });
    entered_rx.await.unwrap();
    let s3v_dep_task = tokio::spawn({
        let api = Arc::clone(&api);
        let record = record.clone();
        async move { api.validate_resource(tenant, &record).await }
    });
    while api.pending_strong_verify_waiters(&key) < 1 {
        tokio::task::yield_now().await;
    }
    let native_dep_task = tokio::spawn({
        let native = Arc::clone(&native);
        let record = record.clone();
        async move { native.verify_index_unchanged(tenant, &record).await }
    });
    while api.pending_strong_verify_waiters(&key) < 2 {
        tokio::task::yield_now().await;
    }
    let _ = release_tx.send(());
    let _ = leader.await.unwrap();
    let s3v_dep = s3v_dep_task.await.unwrap();
    let native_dep = native_dep_task.await.unwrap();
    assert!(
        matches!(native_dep, Err(Error::Dependency(_))),
        "{native_dep:?}"
    );
    assert!(
        matches!(
            s3v_dep,
            Err(crate::api::Failure {
                status: 503,
                code: "ServiceUnavailableException",
                ..
            })
        ),
        "{s3v_dep:?}"
    );
}
