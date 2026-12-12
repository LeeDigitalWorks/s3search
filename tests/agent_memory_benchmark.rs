//! Deterministic evaluation and opt-in release latency benchmark for the Native Agent Memory Engine.

use object_store::memory::InMemory;
use s3search::{
    api::{
        Api, ApiConfig,
        memory::{
            MAX_MEMORY_UPSERT, MemoryApi, MemoryFetchRequest, MemoryInput, MemoryKind,
            MemoryRecallRequest, MemorySupersedeRequest, MemoryUpsertRequest,
        },
        native::{DEFAULT_INDEX_NAME, NamespaceRef, NativeQueryMode},
    },
    catalog::ObjectCatalog,
    engine::{Engine, Principal, ReadConsistency},
    metadata::object::ObjectMetadata,
    model::{FORMAT_VERSION, IndexSchema, Metric},
    storage::ObjectStoreBlob,
    text::FusionStrategy,
};
use std::{collections::BTreeMap, sync::Arc, time::Instant};

fn build_memory_harness() -> (MemoryApi, Principal, NamespaceRef) {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "mem-bench", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "mem-bench", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(32 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "mem-bench-writer".into(),
            },
        )
        .unwrap(),
    );
    let mem = MemoryApi::new(api);
    let principal = Principal::local("tenant-mem-bench".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "agent-memory-eval".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    (mem, principal, ns)
}

fn topic_vector(dim: usize, angle: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[0] = angle.cos();
    v[1] = angle.sin();
    if dim > 2 {
        v[2] = 0.05;
    }
    v
}

#[tokio::test]
async fn agent_memory_temporal_contradiction_and_prefix_stability_harness() {
    let (mem, principal, ns) = build_memory_harness();
    mem.native()
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 8,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();

    // Seed 3 pinned facts (ordered deterministically by created_at_ms ASC) + 4 expired memories.
    let mut initial = vec![
        MemoryInput {
            id: "pin-sys-1".into(),
            kind: MemoryKind::Pinned,
            text: "Respond concisely with cited file paths".into(),
            vector: topic_vector(8, 0.1),
            agent_id: "coder".into(),
            user_id: Some("u-1".into()),
            session_id: None,
            created_at_ms: Some(1_000),
            valid_at_ms: Some(1_000),
            expires_at_ms: None,
            importance: 1.0,
            metadata: BTreeMap::new(),
        },
        MemoryInput {
            id: "pin-sys-2".into(),
            kind: MemoryKind::Pinned,
            text: "Primary cloud provider is DigitalOcean Spaces".into(),
            vector: topic_vector(8, 0.2),
            agent_id: "coder".into(),
            user_id: Some("u-1".into()),
            session_id: None,
            created_at_ms: Some(2_000),
            valid_at_ms: Some(1_000),
            expires_at_ms: None,
            importance: 1.0,
            metadata: BTreeMap::new(),
        },
        MemoryInput {
            id: "pin-sys-3".into(),
            kind: MemoryKind::Pinned,
            text: "Avoid blocking I/O on request threads".into(),
            vector: topic_vector(8, 0.3),
            agent_id: "coder".into(),
            user_id: Some("u-1".into()),
            session_id: None,
            created_at_ms: Some(3_000),
            valid_at_ms: Some(1_000),
            expires_at_ms: None,
            importance: 1.0,
            metadata: BTreeMap::new(),
        },
    ];
    for e in 0..4usize {
        initial.push(MemoryInput {
            id: format!("expired-{e}"),
            kind: MemoryKind::Episodic,
            text: format!("Temporary OTP session secret #{e}"),
            vector: topic_vector(8, 0.0),
            agent_id: "coder".into(),
            user_id: Some("u-1".into()),
            session_id: Some("sess-0".into()),
            created_at_ms: Some(5_000 + e as i64),
            valid_at_ms: Some(1_000),
            expires_at_ms: Some(10_000),
            importance: 5.0,
            metadata: BTreeMap::new(),
        });
    }
    mem.upsert_memories(
        &principal,
        MemoryUpsertRequest {
            namespace: ns.clone(),
            memories: initial,
            idempotency_key: None,
        },
    )
    .await
    .unwrap();

    // Seed 120 episodic turns in bounded batches.
    let mut episodic = Vec::with_capacity(120);
    for i in 0..120usize {
        let is_target_pair = i < 10;
        let angle = if is_target_pair {
            0.01 * (i as f32 + 1.0)
        } else {
            1.2 + (i as f32) * 0.015
        };
        episodic.push(MemoryInput {
            id: format!("ep-{i:03}"),
            kind: MemoryKind::Episodic,
            text: format!("Deployment fact revision {i}: initial target node pool old-{i}"),
            vector: topic_vector(8, angle),
            agent_id: "coder".into(),
            user_id: Some("u-1".into()),
            session_id: Some(format!("sess-{}", i / 10)),
            created_at_ms: Some(20_000 + (i as i64) * 100),
            valid_at_ms: Some(1_000),
            expires_at_ms: None,
            importance: 1.0,
            metadata: BTreeMap::new(),
        });
    }
    for chunk in episodic.chunks(MAX_MEMORY_UPSERT) {
        mem.upsert_memories(
            &principal,
            MemoryUpsertRequest {
                namespace: ns.clone(),
                memories: chunk.to_vec(),
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
    }

    // Atomically supersede ep-000..ep-009 with newer contradictory updates (timestamp 200_000).
    for i in 0..10usize {
        mem.supersede_memory(
            &principal,
            MemorySupersedeRequest {
                namespace: ns.clone(),
                target_id: format!("ep-{i:03}"),
                replacement: MemoryInput {
                    id: format!("ep-sup-{i:03}"),
                    kind: MemoryKind::Episodic,
                    text: format!("Updated architecture decision {i}: migrated to pool new-{i}"),
                    vector: topic_vector(8, 0.01 * (i as f32 + 1.0)),
                    agent_id: "coder".into(),
                    user_id: Some("u-1".into()),
                    session_id: Some("sess-latest".into()),
                    created_at_ms: Some(200_000 + i as i64),
                    valid_at_ms: Some(150_000),
                    expires_at_ms: None,
                    importance: 1.5,
                    metadata: BTreeMap::new(),
                },
                invalidated_at_ms: Some(200_000),
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
    }

    // Add a much fresher turn on the exact same vector angle as ep-050 to verify half_life_ms decay.
    mem.upsert_memories(
        &principal,
        MemoryUpsertRequest {
            namespace: ns.clone(),
            memories: vec![MemoryInput {
                id: "ep-decay-fresh".into(),
                kind: MemoryKind::Episodic,
                text: "Latest active runbook step after decay cutover".into(),
                vector: topic_vector(8, 1.2 + 50.0 * 0.015),
                agent_id: "coder".into(),
                user_id: Some("u-1".into()),
                session_id: Some("sess-latest".into()),
                created_at_ms: Some(290_000),
                valid_at_ms: Some(290_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            }],
            idempotency_key: None,
        },
    )
    .await
    .unwrap();

    let mut baseline_digest: Option<String> = None;
    let mut baseline_prefix_ids: Option<Vec<String>> = None;

    // Run 30 consecutive recalls while inserting extra episodic turns in between:
    // pinned KV prefix + prefix_digest MUST stay 100% invariant, and 0 superseded/expired records may surface.
    for round in 0..30usize {
        if round % 5 == 0 {
            mem.upsert_memories(
                &principal,
                MemoryUpsertRequest {
                    namespace: ns.clone(),
                    memories: vec![MemoryInput {
                        id: format!("ep-live-{round:02}"),
                        kind: MemoryKind::Episodic,
                        text: format!("Live episodic turn {round}"),
                        vector: topic_vector(8, 0.5 + (round as f32) * 0.02),
                        agent_id: "coder".into(),
                        user_id: Some("u-1".into()),
                        session_id: Some("sess-live".into()),
                        created_at_ms: Some(300_000 + round as i64 * 1_000),
                        valid_at_ms: Some(1_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    }],
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();
        }

        let resp = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("coder".into()),
                    user_id: Some("u-1".into()),
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(topic_vector(8, 0.02)),
                    text_query: None,
                    text_fields: None,
                    top_k: 12,
                    pinned_limit: 8,
                    as_of_ms: Some(350_000),
                    half_life_ms: Some(25_000.0),
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();

        let prefix_ids: Vec<String> = resp
            .stable_prefix_memories
            .iter()
            .map(|h| h.record.id.clone())
            .collect();
        assert_eq!(prefix_ids, vec!["pin-sys-1", "pin-sys-2", "pin-sys-3"]);

        if let Some(prev) = &baseline_digest {
            assert_eq!(
                &resp.prefix_digest, prev,
                "prefix_digest drifted on round {round}"
            );
            assert_eq!(&prefix_ids, baseline_prefix_ids.as_ref().unwrap());
        } else {
            baseline_digest = Some(resp.prefix_digest.clone());
            baseline_prefix_ids = Some(prefix_ids);
        }

        for hit in &resp.dynamic_suffix_memories {
            assert!(
                hit.record.active,
                "superseded record leaked: {}",
                hit.record.id
            );
            assert!(
                !hit.record.id.starts_with("expired-"),
                "expired record leaked: {}",
                hit.record.id
            );
            assert!(
                !hit.record.id.starts_with("ep-00"),
                "superseded ep-00x leaked: {}",
                hit.record.id
            );
        }
        assert!(
            resp.dynamic_suffix_memories
                .iter()
                .any(|h| h.record.id.starts_with("ep-sup-")),
            "expected replacement memory in top recall results"
        );
    }

    // Verify half_life_ms prioritizes ep-decay-fresh ahead of identical-vector older ep-050.
    let decay_check = mem
        .recall_memories(
            &principal,
            MemoryRecallRequest {
                namespace: ns.clone(),
                agent_id: Some("coder".into()),
                user_id: Some("u-1".into()),
                session_id: None,
                mode: Some(NativeQueryMode::Vector),
                query_vector: Some(topic_vector(8, 1.2 + 50.0 * 0.015)),
                text_query: None,
                text_fields: None,
                top_k: 5,
                pinned_limit: 8,
                as_of_ms: Some(300_000),
                half_life_ms: Some(30_000.0),
                filter: None,
                fusion: FusionStrategy::default(),
                consistency: ReadConsistency::Strong,
                include_vector: false,
                include_metadata: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        decay_check.dynamic_suffix_memories[0].record.id,
        "ep-decay-fresh"
    );

    // Verify historical fetch preserves superseded audit metadata.
    let audit = mem
        .fetch_memories(
            &principal,
            MemoryFetchRequest {
                namespace: ns.clone(),
                ids: vec!["ep-000".into()],
                include_vector: false,
                include_metadata: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(audit.len(), 1);
    assert!(!audit[0].active);
    assert_eq!(audit[0].superseded_by.as_deref(), Some("ep-sup-000"));

    #[cfg(feature = "lexical-search")]
    {
        let hybrid = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns,
                    agent_id: Some("coder".into()),
                    user_id: Some("u-1".into()),
                    session_id: None,
                    mode: Some(NativeQueryMode::Hybrid),
                    query_vector: Some(topic_vector(8, 0.02)),
                    text_query: Some("migrated pool".into()),
                    text_fields: None,
                    top_k: 5,
                    pinned_limit: 8,
                    as_of_ms: Some(350_000),
                    half_life_ms: None,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        assert_eq!(hybrid.mode, NativeQueryMode::Hybrid);
        assert!(!hybrid.dynamic_suffix_memories.is_empty());
    }
}

fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx]
}

#[tokio::test]
#[ignore = "opt-in release benchmark"]
async fn bench_agent_memory_scale_and_prefix_stability() {
    let (mem, principal, ns) = build_memory_harness();
    mem.native()
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();

    mem.upsert_memories(
        &principal,
        MemoryUpsertRequest {
            namespace: ns.clone(),
            memories: vec![MemoryInput {
                id: "pin-bench".into(),
                kind: MemoryKind::Pinned,
                text: "Global system persona".into(),
                vector: topic_vector(64, 0.1),
                agent_id: "bench-agent".into(),
                user_id: None,
                session_id: None,
                created_at_ms: Some(1_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            }],
            idempotency_key: None,
        },
    )
    .await
    .unwrap();

    let mut upsert_ms = Vec::new();
    for batch in 0..10usize {
        let items: Vec<MemoryInput> = (0..50usize)
            .map(|j| {
                let idx = batch * 50 + j;
                MemoryInput {
                    id: format!("b-{idx:04}"),
                    kind: MemoryKind::Episodic,
                    text: format!("Turn {idx} telemetry note"),
                    vector: topic_vector(64, (idx as f32) * 0.01),
                    agent_id: "bench-agent".into(),
                    user_id: None,
                    session_id: Some("s-bench".into()),
                    created_at_ms: Some(2_000 + idx as i64),
                    valid_at_ms: Some(1_000),
                    expires_at_ms: None,
                    importance: 1.0,
                    metadata: BTreeMap::new(),
                }
            })
            .collect();
        let t0 = Instant::now();
        mem.upsert_memories(
            &principal,
            MemoryUpsertRequest {
                namespace: ns.clone(),
                memories: items,
                idempotency_key: None,
            },
        )
        .await
        .unwrap();
        upsert_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let mut recall_strong_ms = Vec::new();
    let mut recall_eventual_ms = Vec::new();
    for i in 0..32usize {
        let t0 = Instant::now();
        let _ = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("bench-agent".into()),
                    user_id: None,
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(topic_vector(64, (i as f32) * 0.03)),
                    text_query: None,
                    text_fields: None,
                    top_k: 10,
                    pinned_limit: 8,
                    as_of_ms: Some(10_000),
                    half_life_ms: Some(60_000.0),
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        recall_strong_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let _ = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("bench-agent".into()),
                    user_id: None,
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(topic_vector(64, (i as f32) * 0.03)),
                    text_query: None,
                    text_fields: None,
                    top_k: 10,
                    pinned_limit: 8,
                    as_of_ms: Some(10_000),
                    half_life_ms: Some(60_000.0),
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        recall_eventual_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    println!(
        "agent_memory_bench_summary: upsert_50_p50={:.3}ms recall_strong_p50={:.3}ms p95={:.3}ms recall_eventual_p50={:.3}ms p95={:.3}ms",
        percentile_ms(&upsert_ms, 0.50),
        percentile_ms(&recall_strong_ms, 0.50),
        percentile_ms(&recall_strong_ms, 0.95),
        percentile_ms(&recall_eventual_ms, 0.50),
        percentile_ms(&recall_eventual_ms, 0.95),
    );
}
