use super::*;
use proptest::prelude::*;
use s3v_query::snapshot::ProtectedCheckpointFactory as _;

#[tokio::test]
async fn retired_checkpoint_versions_fail_before_reading_pages() {
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let prefix = new_prefix(&id);
    let mut checkpoint = Checkpoint {
        format_version: FILTERED_PACKED_MANIFEST_VERSION,
        index: id.clone(),
        schema: schema.clone(),
        indexed_through: 1,
        records_pages: vec![],
        record_page_ranges: Some(vec![]),
        text_files: vec![],
        centroids: None,
        scaled_flat: None,
        page_watermarks: Some(vec![]),
        lexical_pack: None,
        record_directory: None,
        centroid_directory: None,
        lexical_packs: None,
        hierarchical_ivf: None,
        delta_segments: None,
        l0_centers_cache: None,
    };
    validate_checkpoint(&checkpoint, &id, &schema, 1, &prefix).unwrap();
    for version in [12, 13] {
        checkpoint.format_version = version;
        let reference = store
            .put(
                &format!("{}/manifest", new_prefix(&id)),
                serde_json::to_vec(&checkpoint).unwrap().into(),
            )
            .await
            .unwrap();
        assert!(matches!(
            checkpoint_references(&store, &id, &schema, 1, &reference).await,
            Err(Error::Corrupt(_))
        ));
    }
}

#[tokio::test]
async fn packed_page_summary_is_conservative_and_auditable() {
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let record = VersionedDocument {
        sequence: 1,
        document: crate::model::Document {
            key: "key".into(),
            vector: vec![1.0],
            text: None,
            metadata: BTreeMap::from([("n".into(), serde_json::json!(42))]),
        },
    };
    let (payload, mut range) = packed_vectors::encode_pages(&id, &schema, 1, [&record])
        .unwrap()
        .remove(0);
    let prefix = new_prefix(&id);
    let page = store
        .put(&format!("{prefix}/packed-records/0"), payload)
        .await
        .unwrap();
    let numeric = query::Filter::NumericEq {
        field: "n".into(),
        value: serde_json::Number::from_f64(42.0).unwrap(),
    };
    assert!(range.filter_bits().unwrap().may_match(&numeric));
    let mut checkpoint = Checkpoint {
        format_version: FILTERED_PACKED_MANIFEST_VERSION,
        index: id.clone(),
        schema: schema.clone(),
        indexed_through: 1,
        records_pages: vec![page],
        record_page_ranges: None,
        text_files: vec![],
        centroids: None,
        scaled_flat: None,
        page_watermarks: Some(vec![1]),
        lexical_pack: None,
        record_directory: None,
        centroid_directory: None,
        lexical_packs: None,
        hierarchical_ivf: None,
        delta_segments: None,
        l0_centers_cache: None,
    };
    range.set_filter_bits(Some(PageFilter::default()));
    checkpoint.record_page_ranges = Some(vec![range]);
    assert!(matches!(
        read_record_pages(&store, &id, &schema, 1, &checkpoint, RecordSelection::All).await,
        Err(Error::Corrupt(message)) if message.contains("filter disagrees")
    ));
    checkpoint.format_version = PACKED_MANIFEST_VERSION;
    checkpoint.record_page_ranges.as_mut().unwrap()[0].set_filter_bits(None);
    validate_checkpoint(&checkpoint, &id, &schema, 1, &prefix).unwrap();
    let object = store
        .put(
            &format!("{prefix}/manifest"),
            serde_json::to_vec(&checkpoint).unwrap().into(),
        )
        .await
        .unwrap();
    let manifest = crate::model::ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1,
        object,
    };
    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let checkpoint = protected_view::RootCheckpointFactory::default()
        .open_view(&query_store, &id, &schema, &manifest)
        .await
        .unwrap();
    assert!(checkpoint.page_may_match(0, &numeric));
    assert_eq!(
        checkpoint.read_page(&query_store, 0).await.unwrap()["key"],
        record
    );
}

#[tokio::test]
async fn early_insert_and_delete_leave_later_pages_reusable() {
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let record = |key: String, sequence| VersionedDocument {
        sequence,
        document: crate::model::Document {
            key,
            vector: vec![1.0],
            text: Some("x".repeat(50_000)),
            metadata: BTreeMap::new(),
        },
    };
    let mut records: BTreeMap<_, _> = (0..59)
        .map(|n| {
            let key = format!("key_{n:02}");
            (key.clone(), record(key, n + 1))
        })
        .collect();
    let archive = TextArchive {
        format_version: FORMAT_VERSION,
        files: vec![],
    };
    let first = save_indexed_checkpoint(&store, &id, &schema, 62, &records, &archive)
        .await
        .unwrap();
    let original = read_manifest(&store, &id, &schema, 62, &first)
        .await
        .unwrap();
    assert_eq!(original.records_pages.len(), 3);
    let base = crate::model::ManifestRef {
        generation: 1,
        format_version: FORMAT_VERSION,
        indexed_through: 62,
        object: first,
    };

    records.insert("early".into(), record("early".into(), 63));
    let greedy = encode_pages(&id, &schema, 63, &records, &[]).unwrap();
    let old_ranges = original.record_page_ranges.as_ref().unwrap();
    assert!(greedy.iter().all(|(_, range)| {
        old_ranges
            .iter()
            .all(|old| old.first() != range.first() || old.last() != range.last())
    }));
    let next = save_reusable_checkpoint(
        &store,
        &id,
        &schema,
        63,
        &records,
        &archive,
        Some(ReusableBase {
            manifest: &base,
            changed: None,
        }),
    )
    .await
    .unwrap();
    let manifest = read_manifest(&store, &id, &schema, 63, &next)
        .await
        .unwrap();
    assert_eq!(manifest.records_pages.len(), 4);
    assert_eq!(&manifest.records_pages[2..], &original.records_pages[1..]);
    assert_eq!(
        load_checkpoint(&store, &id, &schema, 63, &next)
            .await
            .unwrap()
            .0,
        records
    );

    let base = crate::model::ManifestRef {
        generation: 2,
        format_version: FORMAT_VERSION,
        indexed_through: 63,
        object: next,
    };
    records.remove("early");
    records.remove("key_00");
    let next = save_reusable_checkpoint(
        &store,
        &id,
        &schema,
        65,
        &records,
        &archive,
        Some(ReusableBase {
            manifest: &base,
            changed: None,
        }),
    )
    .await
    .unwrap();
    let manifest = read_manifest(&store, &id, &schema, 65, &next)
        .await
        .unwrap();
    assert_eq!(
        &manifest.records_pages[manifest.records_pages.len() - 2..],
        &original.records_pages[1..]
    );
    assert_eq!(
        load_checkpoint(&store, &id, &schema, 65, &next)
            .await
            .unwrap()
            .0,
        records
    );

    let base = crate::model::ManifestRef {
        generation: 3,
        format_version: FORMAT_VERSION,
        indexed_through: 65,
        object: next,
    };
    records.insert("last".into(), record("last".into(), 66));
    let appended = save_reusable_checkpoint(
        &store,
        &id,
        &schema,
        66,
        &records,
        &archive,
        Some(ReusableBase {
            manifest: &base,
            changed: None,
        }),
    )
    .await
    .unwrap();
    let appended = read_manifest(&store, &id, &schema, 66, &appended)
        .await
        .unwrap();
    let last = manifest.records_pages.len() - 1;
    assert_eq!(appended.records_pages.len(), manifest.records_pages.len());
    assert_eq!(
        &appended.records_pages[..last],
        &manifest.records_pages[..last]
    );
    assert_eq!(appended.record_page_ranges.unwrap()[last].last(), "last");
}

#[tokio::test]
async fn reuse_repacks_when_preserved_boundaries_exhaust_page_budget() {
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let archive = TextArchive {
        format_version: FORMAT_VERSION,
        files: vec![],
    };
    let prefix = new_prefix(&id);
    let mut boundaries = Vec::new();
    let mut records = BTreeMap::new();
    for n in 0..MAX_RECORD_PAGES {
        let key = format!("key_{n:02}");
        let record = VersionedDocument {
            sequence: n as u64 + 1,
            document: crate::model::Document {
                key: key.clone(),
                vector: vec![1.0],
                text: None,
                metadata: BTreeMap::new(),
            },
        };
        records.insert(key.clone(), record);
        boundaries.push(RecordPageRange::new(key.clone(), key, 1));
    }
    let cursor = MAX_RECORD_PAGES as u64;
    let plan = plan_checkpoint_with_boundaries(
        &id,
        &schema,
        cursor,
        &records,
        &archive,
        &prefix,
        &boundaries,
    )
    .unwrap();
    assert_eq!(plan.children().len(), MAX_RECORD_PAGES);
    let object = upload_checkpoint(&store, plan, true, None, None)
        .await
        .unwrap();
    let base = crate::model::ManifestRef {
        generation: 1,
        format_version: FORMAT_VERSION,
        indexed_through: cursor,
        object,
    };
    // Fill the first inherited range until it requires two pages.
    for n in 0..22 {
        let key = format!("early_{n:02}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: cursor + n + 1,
                document: crate::model::Document {
                    key,
                    vector: vec![1.0],
                    text: Some("x".repeat(50_000)),
                    metadata: BTreeMap::new(),
                },
            },
        );
    }
    let cursor = cursor + 22;
    assert!(matches!(
        encode_pages(&id, &schema, cursor, &records, &boundaries),
        Err(Error::Capacity(_))
    ));
    let next = save_reusable_checkpoint(
        &store,
        &id,
        &schema,
        cursor,
        &records,
        &archive,
        Some(ReusableBase {
            manifest: &base,
            changed: None,
        }),
    )
    .await
    .unwrap();
    let manifest = read_manifest(&store, &id, &schema, cursor, &next)
        .await
        .unwrap();
    assert_eq!(manifest.records_pages.len(), 2);
    assert_eq!(
        load_checkpoint(&store, &id, &schema, cursor, &next)
            .await
            .unwrap()
            .0,
        records
    );
}

#[tokio::test]
async fn indexed_point_read_fetches_only_intersecting_pages() {
    let backend = std::sync::Arc::new(object_store::memory::InMemory::new());
    let store = crate::storage::ObjectStoreBlob::new(backend.clone());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let records = (0..22)
        .map(|i| {
            let key = format!("key_{i:02}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: i + 1,
                    document: crate::model::Document {
                        key,
                        vector: vec![1.],
                        metadata: BTreeMap::new(),
                        text: Some("x".repeat(50_000)),
                    },
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let archive = TextArchive {
        format_version: FORMAT_VERSION,
        files: vec![],
    };
    let reference = save_indexed_checkpoint(&store, &id, &schema, 22, &records, &archive)
        .await
        .unwrap();
    let manifest = read_manifest(&store, &id, &schema, 22, &reference)
        .await
        .unwrap();
    assert_eq!(manifest.records_pages.len(), 2);
    let (recovered, _) = load_checkpoint(&store, &id, &schema, 22, &reference)
        .await
        .unwrap();
    assert_eq!(recovered, records);
    let selected = load_checkpoint_keys(
        &store,
        &id,
        &schema,
        22,
        &reference,
        &BTreeSet::from(["key_00", "key_21"]),
    )
    .await
    .unwrap();
    assert_eq!(selected.len(), 2);
    assert_eq!(selected["key_21"], records["key_21"]);
    let page = load_checkpoint_page(
        &store,
        &id,
        &schema,
        &crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 22,
            object: reference.clone(),
        },
        PageSelection {
            after: "key_00",
            limit: 2,
            changed: &BTreeSet::from(["key_01"]),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        page.keys().map(String::as_str).collect::<Vec<_>>(),
        ["key_02", "key_03"]
    );

    use object_store::ObjectStoreExt as _;
    backend
        .delete(&object_store::path::Path::from(
            manifest.records_pages[1].key.clone(),
        ))
        .await
        .unwrap();
    let selected = load_checkpoint_keys(
        &store,
        &id,
        &schema,
        22,
        &reference,
        &BTreeSet::from(["key_00", "absent"]),
    )
    .await
    .unwrap();
    assert_eq!(
        selected,
        BTreeMap::from([("key_00".into(), records["key_00"].clone())])
    );
    assert!(matches!(
        load_checkpoint_keys(
            &store,
            &id,
            &schema,
            22,
            &reference,
            &BTreeSet::from(["key_21"])
        )
        .await,
        Err(Error::Corrupt(_))
    ));
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn chunked_lexical_members_validate_reassemble_and_reject_corruption() {
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let prefix = new_prefix(&id);
    let filler = serde_json::Value::String("x".repeat(8192));
    let members: Vec<crate::text::LexicalMember> = (0..160usize)
        .map(|i| crate::text::LexicalMember {
            key: format!("doc-{i:04}"),
            sequence: (i + 1) as u64,
            metadata: BTreeMap::from([("pad".into(), filler.clone())]),
        })
        .collect();
    let encoded = serde_json::to_vec(&members).unwrap();
    assert!(encoded.len() > MAX_BATCH_BYTES);

    let total_bytes = encoded.len() as u64;
    let total_sha = checksum(&encoded);
    let c0_ref = store
        .put(
            &format!("{prefix}/lexical/members"),
            Bytes::copy_from_slice(&encoded[..MAX_BATCH_BYTES]),
        )
        .await
        .unwrap();
    let c1_ref = store
        .put(
            &format!("{prefix}/lexical/members/1"),
            Bytes::copy_from_slice(&encoded[MAX_BATCH_BYTES..]),
        )
        .await
        .unwrap();

    let reassembled = read_lexical_members(
        &store,
        &c0_ref,
        std::slice::from_ref(&c1_ref),
        Some(total_bytes),
        Some(&total_sha),
    )
    .await
    .unwrap();
    assert_eq!(reassembled, members);

    // Missing metadata, checksum mismatch, and truncated chunk all fail closed as Corrupt.
    assert!(matches!(
        read_lexical_members(
            &store,
            &c0_ref,
            std::slice::from_ref(&c1_ref),
            None,
            Some(&total_sha)
        )
        .await,
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        read_lexical_members(
            &store,
            &c0_ref,
            std::slice::from_ref(&c1_ref),
            Some(total_bytes),
            Some(&"0".repeat(64)),
        )
        .await,
        Err(Error::Corrupt(_))
    ));
    let truncated_c1 = store
        .put(
            &format!("{prefix}/lexical/members/2"),
            Bytes::copy_from_slice(&encoded[MAX_BATCH_BYTES..MAX_BATCH_BYTES + 8]),
        )
        .await
        .unwrap();
    assert!(matches!(
        read_lexical_members(
            &store,
            &c0_ref,
            std::slice::from_ref(&truncated_c1),
            Some(total_bytes),
            Some(&total_sha),
        )
        .await,
        Err(Error::Corrupt(_))
    ));

    // validate_checkpoint checks chunked members bounds & extra chunk paths.
    let file_bytes = b"{}".to_vec();
    let file_ref = store
        .put(
            &format!("{prefix}/lexical/files/0/0"),
            Bytes::copy_from_slice(&file_bytes),
        )
        .await
        .unwrap();
    let mut checkpoint = Checkpoint {
        format_version: PACKED_MANIFEST_VERSION,
        index: id.clone(),
        schema: schema.clone(),
        indexed_through: 160,
        records_pages: vec![],
        record_page_ranges: Some(vec![]),
        text_files: vec![],
        centroids: None,
        scaled_flat: None,
        page_watermarks: Some(vec![]),
        lexical_pack: Some(LexicalCheckpointPack {
            files: vec![FileRef {
                name: "meta.json".into(),
                chunks: vec![file_ref],
                bytes: file_bytes.len() as u64,
                sha256: checksum(&file_bytes),
            }],
            members: c0_ref.clone(),
            members_extra_chunks: vec![c1_ref.clone()],
            members_bytes: Some(total_bytes),
            members_sha256: Some(total_sha.clone()),
            doc_count: members.len() as u64,
            total_tokens: 160,
        }),
        record_directory: None,
        centroid_directory: None,
        lexical_packs: None,
        hierarchical_ivf: None,
        delta_segments: None,
        l0_centers_cache: None,
    };
    assert!(validate_checkpoint(&checkpoint, &id, &schema, 160, &prefix).is_ok());

    checkpoint.lexical_pack.as_mut().unwrap().members_bytes = None;
    assert!(matches!(
        validate_checkpoint(&checkpoint, &id, &schema, 160, &prefix),
        Err(Error::Corrupt(_))
    ));

    checkpoint.lexical_pack.as_mut().unwrap().members_bytes = Some(total_bytes);
    checkpoint
        .lexical_pack
        .as_mut()
        .unwrap()
        .members_extra_chunks[0]
        .key = format!("{prefix}/lexical/members/0");
    assert!(matches!(
        validate_checkpoint(&checkpoint, &id, &schema, 160, &prefix),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn v1_manifest_rejects_unknown_future_format_version_and_preserves_v1_defaults() {
    let id = IndexId {
        tenant: "compat-tenant".into(),
        index: "compat-idx".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: crate::model::Metric::Euclidean,
    };
    let prefix = format!("v1/tenants/{}/indexes/{}/checkpoints", id.tenant, id.index);

    let older_v1_json = serde_json::json!({
        "format_version": PACKED_MANIFEST_VERSION,
        "index": id,
        "schema": schema,
        "indexed_through": 0,
        "records_pages": [],
        "record_page_ranges": [],
        "text_files": [],
        "page_watermarks": []
    });
    let raw = serde_json::to_vec(&older_v1_json).unwrap();
    let decoded: Checkpoint = decode(&raw).unwrap();
    assert!(decoded.lexical_pack.is_none());
    assert!(validate_checkpoint(&decoded, &id, &schema, 0, &prefix).is_ok());

    let mut future_v1_json = older_v1_json;
    future_v1_json["format_version"] = serde_json::json!(999);
    let future_raw = serde_json::to_vec(&future_v1_json).unwrap();
    let future_decoded: Checkpoint = decode(&future_raw).unwrap();
    assert!(matches!(
        validate_checkpoint(&future_decoded, &id, &schema, 0, &prefix),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn manifest_with_ranges_strips_optional_hints_when_manifest_exceeds_1_mib() {
    let id = IndexId {
        tenant: "plan-tenant".into(),
        index: "plan-idx".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: crate::model::Metric::Euclidean,
    };
    let prefix = new_prefix(&id);
    let records = BTreeMap::from([(
        "doc-1".to_string(),
        VersionedDocument {
            sequence: 1,
            document: crate::model::Document {
                key: "doc-1".into(),
                vector: vec![1.0],
                metadata: BTreeMap::from([(
                    "tag".into(),
                    serde_json::Value::String("alpha".into()),
                )]),
                text: None,
            },
        },
    )]);
    let archive = TextArchive {
        format_version: FORMAT_VERSION,
        files: vec![],
    };
    let plan = plan_checkpoint(&id, &schema, 1, &records, &archive, &prefix).unwrap();
    assert_eq!(plan.children().len(), 1);
    assert!(plan.record_page_ranges[0].filter_bits().is_none());
    let refs = vec![ObjectRef {
        key: plan.children()[0].key().to_string(),
        sha256: "a".repeat(64),
        bytes: 128,
    }];

    let large_hints = s3v_index::centroid_blocks::ClusterFilterHints {
        row_count: 1,
        fields: (0..32)
            .map(|field_idx| {
                (
                    format!("f{field_idx:02}_{}", "x".repeat(4000)),
                    s3v_index::centroid_blocks::ClusterFieldHint {
                        present_count: 1,
                        numeric_count: 0,
                        min_number: None,
                        max_number: None,
                    },
                )
            })
            .collect(),
        fields_truncated: false,
    };
    let clusters: Vec<centroid_blocks::Cluster> = (0..12)
        .map(|cluster_idx| centroid_blocks::Cluster {
            center: vec![cluster_idx as f64],
            pages: vec![ObjectRef {
                key: format!("{prefix}/centroids/{cluster_idx}/0"),
                sha256: "b".repeat(64),
                bytes: 64,
            }],
            rerank_pages: vec![],
            encoding: None,
            filter_terms: None,
            filter_hints: Some(large_hints.clone()),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        })
        .collect();
    let manifest_child = plan
        .manifest_with_ranges(&refs, true, Some(clusters), None)
        .unwrap();
    assert!(manifest_child.plaintext().len() <= MAX_BATCH_BYTES);
    let decoded: Checkpoint = decode(manifest_child.plaintext()).unwrap();
    assert!(
        decoded
            .record_page_ranges
            .as_ref()
            .unwrap()
            .iter()
            .all(|range| range.filter_bits().is_none())
    );
    assert!(
        decoded
            .centroids
            .as_ref()
            .unwrap()
            .iter()
            .all(|cluster| cluster.filter_hints.is_none())
    );

    // If a checkpoint still exceeds 1 MiB after stripping optional hints, fail with Capacity.
    let mut unstrippable = decode::<Checkpoint>(manifest_child.plaintext()).unwrap();
    let oversized_clusters: Vec<centroid_blocks::Cluster> = (0..64)
        .map(|cluster_idx| centroid_blocks::Cluster {
            center: (0..256)
                .map(|d| (cluster_idx + d) as f64 + 0.123_456_789_012_345_6)
                .collect(),
            pages: (0..4)
                .map(|page_idx| ObjectRef {
                    key: format!("{prefix}/centroids/{cluster_idx}/{page_idx}"),
                    sha256: "c".repeat(64),
                    bytes: 64,
                })
                .collect(),
            rerank_pages: vec![],
            encoding: None,
            filter_terms: Some(
                (0..512)
                    .map(|t| 10_000_000_000_000_000_000_u64 + (cluster_idx as u64) * 1000 + t)
                    .collect(),
            ),
            filter_hints: Some(large_hints.clone()),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        })
        .collect();
    unstrippable.centroids = Some(oversized_clusters);
    assert!(matches!(
        encode_manifest_within_limit(&mut unstrippable),
        Err(Error::Capacity(msg)) if msg == "checkpoint manifest exceeds 1 MiB"
    ));
}

proptest! {
    #[test]
    fn arbitrary_checkpoint_json_never_panics(payload in prop::collection::vec(any::<u8>(), 0..4096)) {
        let _ = decode::<Checkpoint>(&payload);
        let _ = decode::<RecordPage>(&payload);
        let _ = decode::<tree_manifest::RecordDirChunk>(&payload);
        let _ = decode::<tree_manifest::CentroidDirChunk>(&payload);
    }
}

#[tokio::test]
async fn format_16_tree_manifest_roundtrips_record_and_centroid_dirs_and_fails_closed() {
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct TrackingStore {
        inner: Option<ObjectStoreBlob>,
        dropped_keys: Mutex<BTreeSet<String>>,
    }

    #[async_trait::async_trait]
    impl BlobStore for TrackingStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.as_ref().unwrap().put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            if self.dropped_keys.lock().unwrap().contains(&reference.key) {
                return Err(Error::NotFound);
            }
            self.inner.as_ref().unwrap().get(reference).await
        }
    }

    let backend = Arc::new(object_store::memory::InMemory::new());
    let store = TrackingStore {
        inner: Some(ObjectStoreBlob::new(backend.clone())),
        dropped_keys: Mutex::new(BTreeSet::new()),
    };
    let id = IndexId {
        tenant: "tenant".into(),
        index: "tree-idx".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    let mut records = BTreeMap::new();
    for i in 0..1024usize {
        let key = format!("doc-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![(i % 8) as f32, 1.0, 0.5, 0.25],
                    text: Some(format!("tree manifest doc {i}")),
                    metadata: BTreeMap::from([("group".into(), serde_json::json!(i % 8))]),
                },
            },
        );
    }
    let snapshot = Snapshot {
        cursor: 1024,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::Int8),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: None,
    };

    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("format 16 manifest");

    let raw_bytes = store.get(&manifest_ref).await.unwrap();
    let raw: Checkpoint = decode(&raw_bytes).unwrap();
    assert_eq!(raw.format_version, TREE_MANIFEST_VERSION);
    assert!(raw.records_pages.is_empty());
    assert!(raw.record_page_ranges.is_none());
    assert!(raw.page_watermarks.is_none());
    assert!(raw.centroids.is_none());
    assert!(raw.lexical_pack.is_none());
    let record_dir = raw.record_directory.as_ref().unwrap();
    assert_eq!(record_dir.len(), 1);
    let centroid_dir = raw.centroid_directory.as_ref().unwrap();
    assert!(!centroid_dir.is_empty());

    let hydrated = read_manifest(&store, &id, &schema, 1024, &manifest_ref)
        .await
        .unwrap();
    assert_eq!(hydrated.records_pages.len(), 1);
    assert!(hydrated.centroids.as_ref().is_some_and(|c| !c.is_empty()));
    let (loaded_records, _) = load_checkpoint_records(&store, &id, &schema, 1024, &manifest_ref)
        .await
        .unwrap();
    assert_eq!(loaded_records, records);

    let refs = checkpoint_references(&store, &id, &schema, 1024, &manifest_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key == manifest_ref.key));
    assert!(refs.iter().any(|r| r.key.contains("/record-dir/0")));
    assert!(refs.iter().any(|r| r.key.contains("/centroid-dir/0")));
    assert!(refs.iter().any(|r| r.key.contains("/packed-records/0")));
    assert!(refs.iter().any(|r| r.key.contains("/compact-centroids/")));

    #[cfg(feature = "lexical-search")]
    {
        assert!(
            refs.iter()
                .any(|r| r.key.contains("/lexical/packs/0/members"))
        );
        let packs = load_lexical_checkpoint_packs(&store, &id, &schema, 1024, &manifest_ref)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(packs.len(), 1);
        assert_eq!(packs[0].0.len(), 1024);
    }

    // Missing or corrupt record-dir chunk must fail closed in both read_manifest & checkpoint_references.
    store
        .dropped_keys
        .lock()
        .unwrap()
        .insert(record_dir[0].object.key.clone());
    assert!(
        read_manifest(&store, &id, &schema, 1024, &manifest_ref)
            .await
            .is_err()
    );
    assert!(
        checkpoint_references(&store, &id, &schema, 1024, &manifest_ref)
            .await
            .is_err()
    );
    store.dropped_keys.lock().unwrap().clear();

    // Missing centroid-dir chunk must also fail closed.
    store
        .dropped_keys
        .lock()
        .unwrap()
        .insert(centroid_dir[0].key.clone());
    assert!(
        checkpoint_references(&store, &id, &schema, 1024, &manifest_ref)
            .await
            .is_err()
    );
    store.dropped_keys.lock().unwrap().clear();

    // Incremental rebuild on top of a Format 16 manifest updates cleanly.
    let base_snap = Snapshot {
        cursor: 1025,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: Some(ManifestRef {
            format_version: TREE_MANIFEST_VERSION,
            generation: 1,
            indexed_through: 1024,
            object: manifest_ref.clone(),
        }),
        wal: vec![],
    };
    let mut updated = BTreeMap::new();
    let updated_doc = VersionedDocument {
        sequence: 1025,
        document: Document {
            key: "doc-0000".into(),
            vector: vec![9.0, 1.0, 0.5, 0.25],
            text: Some("updated tree manifest doc".into()),
            metadata: BTreeMap::from([("group".into(), serde_json::json!(0))]),
        },
    };
    updated.insert("doc-0000".into(), updated_doc.clone());
    let next_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &base_snap,
        &BTreeSet::from(["doc-0000".to_owned()]),
        updated,
        &budget,
        None,
        true,
    )
    .await
    .unwrap()
    .unwrap();
    let (next_records, _) = load_checkpoint_records(&store, &id, &schema, 1025, &next_ref)
        .await
        .unwrap();
    assert_eq!(next_records["doc-0000"], updated_doc);
    assert_eq!(next_records.len(), 1024);
}

#[tokio::test]
async fn format_16_auto_promotes_above_packed_page_limit_without_flag() {
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use std::sync::Arc;

    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "auto-promote".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: Metric::Euclidean,
    };
    let total_pages = MAX_PACKED_RECORD_PAGES + 1;
    let prefix = new_prefix(&id);
    let mut chunk_pages = Vec::with_capacity(total_pages);
    let mut chunk_ranges = Vec::with_capacity(total_pages);
    let mut chunk_watermarks = Vec::with_capacity(total_pages);
    for ordinal in 0..total_pages {
        let key = format!("k_{ordinal:04}");
        let doc = VersionedDocument {
            sequence: 1,
            document: Document {
                key,
                vector: vec![ordinal as f32],
                text: None,
                metadata: BTreeMap::new(),
            },
        };
        let (payload, range) = packed_vectors::encode_pages(&id, &schema, 1, [&doc])
            .unwrap()
            .remove(0);
        let reference = store
            .put(&format!("{prefix}/packed-records/{ordinal}"), payload)
            .await
            .unwrap();
        chunk_pages.push(reference);
        chunk_ranges.push(range);
        chunk_watermarks.push(1);
    }

    let mut base_checkpoint = Checkpoint {
        format_version: TREE_MANIFEST_VERSION,
        index: id.clone(),
        schema: schema.clone(),
        indexed_through: 1,
        records_pages: chunk_pages,
        record_page_ranges: Some(chunk_ranges),
        text_files: vec![],
        centroids: None,
        scaled_flat: None,
        page_watermarks: Some(chunk_watermarks),
        lexical_pack: None,
        record_directory: None,
        centroid_directory: None,
        lexical_packs: None,
        hierarchical_ivf: None,
        delta_segments: None,
        l0_centers_cache: None,
    };
    tree_manifest::emit_tree_directory_chunks(&store, &prefix, &mut base_checkpoint)
        .await
        .unwrap();
    let base_manifest_bytes = encode_manifest_within_limit(&mut base_checkpoint).unwrap();
    let base_manifest_ref = store
        .put(
            &format!("{prefix}/manifest"),
            Bytes::from(base_manifest_bytes),
        )
        .await
        .unwrap();

    // Update only the last page while reusing all 1,024 earlier pages; tree_manifest=false
    // must still promote to Format 16 because total page count > MAX_PACKED_RECORD_PAGES.
    let new_doc = VersionedDocument {
        sequence: 2,
        document: Document {
            key: format!("k_{:04}", total_pages - 1),
            vector: vec![999.0],
            text: None,
            metadata: BTreeMap::new(),
        },
    };
    let snapshot = Snapshot {
        cursor: 2,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: Some(ManifestRef {
            format_version: TREE_MANIFEST_VERSION,
            generation: 1,
            indexed_through: 1,
            object: base_manifest_ref,
        }),
        wal: vec![],
    };
    let budget = BuildPageBudget::new(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let promoted_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::from([new_doc.document.key.clone()]),
        BTreeMap::from([(new_doc.document.key.clone(), new_doc.clone())]),
        &budget,
        None,
        false,
    )
    .await
    .unwrap()
    .expect("auto-promoted Format 16 manifest");

    let raw: Checkpoint = decode(&store.get(&promoted_ref).await.unwrap()).unwrap();
    assert_eq!(raw.format_version, TREE_MANIFEST_VERSION);
    let refs = checkpoint_references(&store, &id, &schema, 2, &promoted_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key.ends_with("/packed-records/1024")));
    assert_eq!(
        refs.iter()
            .filter(|r| r.key.contains("/packed-records/"))
            .count(),
        total_pages
    );
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn format_16_multi_pack_lexical_shards_above_corpus_bytes_and_roundtrips() {
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use std::sync::Arc;

    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "lex-shards".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 1,
        metric: Metric::Euclidean,
    };
    let big_text = "alpha ".repeat(4 * 1024); // ~24 KiB per doc -> 1,500 docs ≈ 36 MiB > 32 MiB
    let mut records = BTreeMap::new();
    for i in 0..1500usize {
        let key = format!("lex-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![i as f32],
                    text: Some(format!("{big_text} token_{i}")),
                    metadata: BTreeMap::new(),
                },
            },
        );
    }
    let snapshot = Snapshot {
        cursor: 1500,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records,
        &budget,
        None,
        false,
    )
    .await
    .unwrap()
    .expect("multi-pack lexical checkpoint");

    let raw: Checkpoint = decode(&store.get(&manifest_ref).await.unwrap()).unwrap();
    assert_eq!(raw.format_version, TREE_MANIFEST_VERSION);
    let pack_meta = raw.lexical_packs.as_ref().unwrap();
    assert!(
        pack_meta.len() >= 2,
        "expected >= 2 shards, got {}",
        pack_meta.len()
    );
    assert!(raw.lexical_pack.is_none());

    let loaded = load_lexical_checkpoint_packs(&store, &id, &schema, 1500, &manifest_ref)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(loaded.len(), pack_meta.len());
    let total_members: usize = loaded.iter().map(|(members, _, _)| members.len()).sum();
    assert_eq!(total_members, 1500);

    let refs = checkpoint_references(&store, &id, &schema, 1500, &manifest_ref)
        .await
        .unwrap();
    assert!(
        refs.iter()
            .any(|r| r.key.contains("/lexical/packs/0/members"))
    );
    assert!(
        refs.iter()
            .any(|r| r.key.contains("/lexical/packs/1/members"))
    );

    // Incremental update reuses pages while loading & updating multi-pack lexical shards.
    let next_snap = Snapshot {
        cursor: 1501,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: Some(ManifestRef {
            format_version: TREE_MANIFEST_VERSION,
            generation: 1,
            indexed_through: 1500,
            object: manifest_ref,
        }),
        wal: vec![],
    };
    let extra = VersionedDocument {
        sequence: 1501,
        document: Document {
            key: "lex-0000".into(),
            vector: vec![0.0],
            text: Some("updated multi shard token".into()),
            metadata: BTreeMap::new(),
        },
    };
    let next_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &next_snap,
        &BTreeSet::from(["lex-0000".to_owned()]),
        BTreeMap::from([("lex-0000".into(), extra)]),
        &budget,
        None,
        true,
    )
    .await
    .unwrap()
    .unwrap();
    let next_loaded = load_lexical_checkpoint_packs(&store, &id, &schema, 1501, &next_ref)
        .await
        .unwrap()
        .unwrap();
    let next_total: usize = next_loaded.iter().map(|(m, _, _)| m.len()).sum();
    assert_eq!(next_total, 1500);
}

#[tokio::test]
async fn format_16_hierarchical_ivf_int8_local_rerank_roundtrips_and_references_fail_closed() {
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::{Arc, Mutex};

    struct ToggleStore {
        inner: ObjectStoreBlob,
        dropped_keys: Mutex<BTreeSet<String>>,
    }

    #[async_trait::async_trait]
    impl BlobStore for ToggleStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            if self.dropped_keys.lock().unwrap().contains(&reference.key) {
                return Err(Error::NotFound);
            }
            self.inner.get(reference).await
        }
    }

    let backend = Arc::new(object_store::memory::InMemory::new());
    let store = ToggleStore {
        inner: ObjectStoreBlob::new(backend),
        dropped_keys: Mutex::new(BTreeSet::new()),
    };
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-int8".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let mut records = BTreeMap::new();
    for i in 0..256usize {
        let mut vec = vec![0.05_f32; schema.dimension];
        vec[i % schema.dimension] = 1.0 + (i % 3) as f32 * 0.1;
        let key = format!("h-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec,
                    text: None,
                    metadata: BTreeMap::from([("bucket".into(), serde_json::json!(i % 4))]),
                },
            },
        );
    }

    let spill_base = std::env::temp_dir().join(format!("s3v-hier-test-{}", uuid::Uuid::new_v4()));
    let snapshot = Snapshot {
        cursor: 256,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let budget = BuildPageBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::Int8),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: Some(spill_base.clone()),
            max_l1_delta_segments: 0,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        false,
    )
    .await
    .unwrap()
    .expect("hierarchical Format 16 manifest");

    let leftover_spills: Vec<_> = std::fs::read_dir(&spill_base)
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        leftover_spills.is_empty(),
        "SpillDirGuard must remove all temp spill directories after build"
    );
    let _ = std::fs::remove_dir_all(&spill_base);

    let raw: Checkpoint = decode(&store.get(&manifest_ref).await.unwrap()).unwrap();
    assert_eq!(raw.format_version, TREE_MANIFEST_VERSION);
    let dir = raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(dir.recipe, hierarchical_ivf::RECIPE_COMPACT_INT8);
    assert!(dir.local_rerank);
    assert!(raw.scaled_flat.is_none());
    assert!(raw.centroids.is_none());
    assert!(raw.centroid_directory.is_none());
    assert!(raw.record_directory.is_some());

    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 256,
                object: manifest_ref.clone(),
            },
        )
        .await
        .unwrap();
    let l0_centers = view.hierarchical_l0_centers_f32().unwrap();
    assert_eq!(l0_centers.len(), view.hierarchical_l0_count());
    assert!(!l0_centers.is_empty());

    let part0 = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    assert_eq!(part0.l0, 0);
    assert_eq!(part0.compact_encoding, Some(s3v_index::Encoding::Int8));
    assert!(part0.local_rerank);
    assert!(!part0.clusters.is_empty());
    let first_cluster = &part0.clusters[0];
    assert!(first_cluster.pages[0].key.contains("/l1-postings/0/0/"));
    assert!(
        first_cluster.rerank_pages[0]
            .key
            .contains("/l1-rerank/0/0/")
    );

    let batch = view
        .read_candidate_batch(
            &query_store,
            &first_cluster.pages[0],
            s3v_index::Encoding::Int8,
        )
        .await
        .unwrap();
    assert!(!batch.frames(0).unwrap().is_empty());
    let workspace = crate::query::snapshot::compact_workspace_budget(
        16 * 1024 * 1024,
        Arc::new(Metrics::default()),
    )
    .unwrap();
    let rerank = view
        .read_rerank_page_with_workspace(&query_store, &first_cluster.rerank_pages[0], &workspace)
        .await
        .unwrap();
    assert!(rerank.record_count() > 0);

    let mut bad_ref = first_cluster.pages[0].clone();
    bad_ref.key = bad_ref.key.replace("/l1-postings/", "/scaled-postings/");
    assert!(
        view.read_candidate_batch(&query_store, &bad_ref, s3v_index::Encoding::Int8)
            .await
            .is_err()
    );

    let refs = checkpoint_references(&store, &id, &schema, 256, &manifest_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key.contains("/l0-centers/")));
    assert!(refs.iter().any(|r| r.key.contains("/l1-dir/0")));
    assert!(refs.iter().any(|r| r.key.contains("/l1-centers/0/")));
    assert!(refs.iter().any(|r| r.key.contains("/l1-postings/0/")));
    assert!(refs.iter().any(|r| r.key.contains("/l1-rerank/0/")));

    store
        .dropped_keys
        .lock()
        .unwrap()
        .insert(dir.l1_partitions[0].key.clone());
    assert!(
        checkpoint_references(&store, &id, &schema, 256, &manifest_ref)
            .await
            .is_err(),
        "missing l1-dir chunk must fail checkpoint_references closed"
    );
}

#[tokio::test]
async fn format_16_hierarchical_ivf_f32_full_precision_roundtrips_and_cleans_spill() {
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::Arc;

    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-f32".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: Metric::Euclidean,
    };
    let mut records = BTreeMap::new();
    for i in 0..128usize {
        let mut vec = vec![0.0_f32; schema.dimension];
        vec[i % schema.dimension] = 2.0 + (i as f32) * 0.01;
        let key = format!("hf-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec,
                    text: None,
                    metadata: BTreeMap::new(),
                },
            },
        );
    }

    let snapshot = Snapshot {
        cursor: 128,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: None,
        local_rerank: false,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records,
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("hierarchical f32 manifest");

    let raw: Checkpoint = decode(&store.get(&manifest_ref).await.unwrap()).unwrap();
    let dir = raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(dir.recipe, hierarchical_ivf::RECIPE_F32);
    assert!(!dir.local_rerank);

    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 128,
                object: manifest_ref.clone(),
            },
        )
        .await
        .unwrap();
    let part = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    assert_eq!(part.compact_encoding, None);
    assert!(!part.local_rerank);
    let page = view
        .read_centroid_page(&query_store, &part.clusters[0].pages[0])
        .await
        .unwrap();
    assert!(!page.records.is_empty());

    let refs = checkpoint_references(&store, &id, &schema, 128, &manifest_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key.contains("/l1-postings/")));
    assert!(!refs.iter().any(|r| r.key.contains("/l1-rerank/")));
}

#[tokio::test]
async fn format_16_hierarchical_ivf_rabitq_local_rerank_roundtrip_and_protected_view() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::Arc;

    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-rabitq".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 16,
        metric: crate::model::Metric::Cosine,
    };
    let mut records = BTreeMap::new();
    for i in 1..=128u64 {
        let key = format!("rk-{i:04}");
        let mut vector = vec![0.05f32; 16];
        vector[(i as usize) % 16] = 1.0 + (i as f32) * 0.01;
        vector[(i as usize + 3) % 16] = 0.4;
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: i,
                document: crate::model::Document {
                    key,
                    vector,
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        );
    }
    let snapshot = crate::model::Snapshot {
        cursor: 128,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::RaBitQ),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records,
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("hierarchical rabitq manifest");

    let raw: Checkpoint = decode(&store.get(&manifest_ref).await.unwrap()).unwrap();
    let dir = raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(dir.recipe, hierarchical_ivf::RECIPE_COMPACT_RABITQ);
    assert_eq!(dir.compact_encoding, Some(CompactEncoding::RaBitQ));
    assert!(dir.local_rerank);

    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 128,
                object: manifest_ref.clone(),
            },
        )
        .await
        .unwrap();
    let part = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    assert_eq!(part.compact_encoding, Some(CompactEncoding::RaBitQ));
    assert!(part.local_rerank);
    let batch = view
        .read_candidate_batch(
            &query_store,
            &part.clusters[0].pages[0],
            CompactEncoding::RaBitQ,
        )
        .await
        .unwrap();
    assert!(!batch.frames(0).unwrap().is_empty());
    let workspace = crate::query::snapshot::compact_workspace_budget(
        16 * 1024 * 1024,
        Arc::new(Metrics::default()),
    )
    .unwrap();
    let rerank_page = view
        .read_rerank_page_with_workspace(
            &query_store,
            &part.clusters[0].rerank_pages[0],
            &workspace,
        )
        .await
        .unwrap();
    assert!(rerank_page.record_count() > 0);

    let refs = checkpoint_references(&store, &id, &schema, 128, &manifest_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key.contains("/l1-postings/")));
    assert!(refs.iter().any(|r| r.key.contains("/l1-rerank/")));
}

#[tokio::test]
async fn format_16_l1_delta_append_preserves_l2_overlay_reads_and_compacts_at_threshold() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::Arc;

    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-l1-deltas".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: crate::model::Metric::Euclidean,
    };
    let make_doc = |key: &str, seq: u64, scale: f32| VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: key.to_string(),
            vector: vec![scale, (seq % 7) as f32, 0.25, 0.5, 0.0, 0.0, 0.0, 1.0],
            metadata: BTreeMap::from([("v".into(), serde_json::json!(seq))]),
            text: None,
        },
    };
    let mut base_records = BTreeMap::new();
    for i in 1..=120u64 {
        let key = format!("k-{i:04}");
        base_records.insert(key.clone(), make_doc(&key, i, i as f32));
    }

    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::RaBitQ),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 2,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    // Base L2 checkpoint (cursor = 120)
    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 120,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        base_records.clone(),
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("base format 16 checkpoint");

    let cp1_raw: Checkpoint = decode(&store.get(&cp1_ref).await.unwrap()).unwrap();
    let cp1_dir = cp1_raw.hierarchical_ivf.as_ref().unwrap().clone();
    assert!(cp1_raw.delta_segments.is_none());

    // L1 Delta 0 (cursor = 130): update k-0001, tombstone k-0002, insert k-0200.
    let d0_changed = BTreeSet::from(["k-0001".into(), "k-0002".into(), "k-0200".into()]);
    let d0_upserts = BTreeMap::from([
        ("k-0001".into(), make_doc("k-0001", 121, 999.0)),
        ("k-0200".into(), make_doc("k-0200", 122, 200.0)),
    ]);
    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 130,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 120,
                object: cp1_ref.clone(),
            }),
            wal: vec![],
        },
        &d0_changed,
        d0_upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("l1 delta 0 checkpoint");

    let cp2_raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    let cp2_dir = cp2_raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(cp2_dir.l0_centers, cp1_dir.l0_centers, "L2 must be reused");
    assert_eq!(cp2_dir.l1_partitions, cp1_dir.l1_partitions);
    assert_eq!(
        cp2_raw.record_directory.as_ref().unwrap().len(),
        cp1_raw.record_directory.as_ref().unwrap().len()
    );
    assert_eq!(cp2_raw.delta_segments.as_ref().unwrap().len(), 1);

    let cp2_refs = checkpoint_references(&store, &id, &schema, 130, &cp2_ref)
        .await
        .unwrap();
    assert!(
        cp2_refs
            .iter()
            .any(|r| r.key.contains("/l1-deltas/0/records/0"))
    );
    assert!(
        cp2_refs
            .iter()
            .any(|r| r.key.contains("/l1-deltas/0/tombstones"))
    );
    assert!(cp2_refs.iter().any(|r| r.key == cp1_dir.l0_centers[0].key));

    // Verify all read paths reflect L2 + Delta 0.
    let (all_cp2, _) = load_checkpoint_with_optional_text(&store, &id, &schema, 130, &cp2_ref)
        .await
        .unwrap();
    assert_eq!(all_cp2.len(), 120);
    assert_eq!(all_cp2.get("k-0001").unwrap().sequence, 121);
    assert!(!all_cp2.contains_key("k-0002"));
    assert_eq!(all_cp2.get("k-0200").unwrap().sequence, 122);

    let wanted = BTreeSet::from(["k-0001", "k-0002", "k-0003", "k-0200"]);
    let got_keys = load_checkpoint_keys(&store, &id, &schema, 130, &cp2_ref, &wanted)
        .await
        .unwrap();
    assert_eq!(
        got_keys.keys().map(String::as_str).collect::<Vec<_>>(),
        vec!["k-0001", "k-0003", "k-0200"]
    );

    let page = load_checkpoint_page(
        &store,
        &id,
        &schema,
        &ManifestRef {
            format_version: TREE_MANIFEST_VERSION,
            generation: 2,
            indexed_through: 130,
            object: cp2_ref.clone(),
        },
        PageSelection {
            after: "k-0000",
            limit: 3,
            changed: &BTreeSet::new(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        page.keys().map(String::as_str).collect::<Vec<_>>(),
        vec!["k-0001", "k-0003", "k-0004"],
        "tombstoned k-0002 must not take a page slot"
    );

    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 2,
                indexed_through: 130,
                object: cp2_ref.clone(),
            },
        )
        .await
        .unwrap();
    let (overlay_tombs, overlay_ups) = view.load_delta_overlay(&query_store).await.unwrap();
    assert_eq!(overlay_tombs, BTreeSet::from(["k-0002".into()]));
    assert_eq!(overlay_ups.get("k-0001").unwrap().sequence, 121);
    assert_eq!(overlay_ups.get("k-0200").unwrap().sequence, 122);
    let l1_part = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    let rerank_ref = &l1_part.clusters[0].rerank_pages[0];
    let rerank_docs = view
        .read_rerank_page(&query_store, rerank_ref)
        .await
        .unwrap();
    assert!(!rerank_docs.is_empty());
    let workspace = crate::query::snapshot::compact_workspace_budget(
        16 * 1024 * 1024,
        Arc::new(Metrics::default()),
    )
    .unwrap();
    let ws_rerank = view
        .read_rerank_page_with_workspace(&query_store, rerank_ref, &workspace)
        .await
        .unwrap();
    assert_eq!(ws_rerank.record_count(), rerank_docs.len());
    let index_cache = s3v_query::snapshot::ColumnarRerankIndexCache::new();
    let selected_candidates = [s3v_query::snapshot::SelectedRerankCandidate {
        key: rerank_docs[0].document.key.as_str(),
        sequence: rerank_docs[0].sequence,
        cluster_row: Some(0),
    }];
    let selected_rerank = view
        .read_selected_rerank_page_with_workspace(
            &query_store,
            rerank_ref,
            s3v_query::snapshot::SelectedRerankRequest {
                selected: &selected_candidates,
                include_metadata: true,
                per_row_metadata: None,
                colocated_rerank: None,
                columnar_meta: l1_part.clusters[0].columnar_rerank_meta.first(),
                range_descriptor: l1_part.clusters[0]
                    .rerank_range_descriptors
                    .first()
                    .and_then(Option::as_ref),
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
    assert_eq!(selected_rerank.record_count(), 1);

    // L1 Delta 1 (cursor = 140): reinsert k-0002, tombstone k-0003, supersede k-0200.
    let d1_changed = BTreeSet::from(["k-0002".into(), "k-0003".into(), "k-0200".into()]);
    let d1_upserts = BTreeMap::from([
        ("k-0002".into(), make_doc("k-0002", 131, 777.0)),
        ("k-0200".into(), make_doc("k-0200", 132, 888.0)),
    ]);
    let cp3_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 140,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 2,
                indexed_through: 130,
                object: cp2_ref.clone(),
            }),
            wal: vec![],
        },
        &d1_changed,
        d1_upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("l1 delta 1 checkpoint");

    let cp3_raw: Checkpoint = decode(&store.get(&cp3_ref).await.unwrap()).unwrap();
    assert_eq!(
        cp3_raw.hierarchical_ivf.as_ref().unwrap().l0_centers,
        cp1_dir.l0_centers
    );
    assert_eq!(cp3_raw.delta_segments.as_ref().unwrap().len(), 2);

    let (all_cp3, _) = load_checkpoint_records(&store, &id, &schema, 140, &cp3_ref)
        .await
        .unwrap();
    assert_eq!(all_cp3.len(), 120);
    assert_eq!(all_cp3.get("k-0002").unwrap().sequence, 131);
    assert!(!all_cp3.contains_key("k-0003"));
    assert_eq!(all_cp3.get("k-0200").unwrap().sequence, 132);

    // At threshold (existing_deltas.len() == 2 == max_l1_delta_segments): fold into fresh L2!
    let d2_changed = BTreeSet::from(["k-0201".into()]);
    let d2_upserts = BTreeMap::from([("k-0201".into(), make_doc("k-0201", 141, 201.0))]);
    let cp4_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 150,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 3,
                indexed_through: 140,
                object: cp3_ref.clone(),
            }),
            wal: vec![],
        },
        &d2_changed,
        d2_upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("compacted L2 checkpoint");

    let cp4_raw: Checkpoint = decode(&store.get(&cp4_ref).await.unwrap()).unwrap();
    assert!(
        cp4_raw.delta_segments.is_none(),
        "L2 compaction must clear delta_segments"
    );
    assert_ne!(
        cp4_raw.hierarchical_ivf.as_ref().unwrap().l0_centers,
        cp1_dir.l0_centers,
        "L2 compaction must rebuild fresh hierarchical_ivf"
    );
    let (all_cp4, _) = load_checkpoint_records(&store, &id, &schema, 150, &cp4_ref)
        .await
        .unwrap();
    assert_eq!(all_cp4.len(), 121);
    assert_eq!(all_cp4.get("k-0001").unwrap().sequence, 121);
    assert_eq!(all_cp4.get("k-0002").unwrap().sequence, 131);
    assert!(!all_cp4.contains_key("k-0003"));
    assert_eq!(all_cp4.get("k-0200").unwrap().sequence, 132);
    assert_eq!(all_cp4.get("k-0201").unwrap().sequence, 141);
}

#[tokio::test]
async fn delta_segment_tombstone_tamper_rejected() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use std::sync::Arc;
    let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
        object_store::memory::InMemory::new(),
    ));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-tamper".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: crate::model::Metric::Cosine,
    };
    let mut records = BTreeMap::new();
    for i in 1..=64u64 {
        let key = format!("tk-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: i,
                document: crate::model::Document {
                    key,
                    vector: vec![1.0, i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        );
    }
    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 2,
        l1_per_l0: 2,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::RaBitQ),
        local_rerank: false,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 4,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };
    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 64,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .unwrap();

    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 70,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 64,
                object: cp1_ref,
            }),
            wal: vec![],
        },
        &BTreeSet::from(["tk-0001".into()]),
        BTreeMap::new(),
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .unwrap();

    let mut raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    raw.delta_segments.as_mut().unwrap()[0].tombstone_count += 1;
    let bad_prefix = new_prefix(&id);
    let bad_ref = store
        .put(
            &format!("{bad_prefix}/manifest"),
            Bytes::from(serde_json::to_vec(&raw).unwrap()),
        )
        .await
        .unwrap();
    assert!(matches!(
        load_checkpoint_records(&store, &id, &schema, 70, &bad_ref).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn hierarchical_ivf_dynamic_sizing_scales_down_tiny_corpora_and_preserves_l1_delta_reuse() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use std::sync::Arc;

    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-dynamic-sizing".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: crate::model::Metric::Cosine,
    };
    let make_doc = |key: &str, seq: u64, phase: usize| VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: key.to_string(),
            vector: {
                let mut v = vec![0.1_f32; 8];
                v[phase % 8] = 1.0 + (seq as f32) * 0.01;
                v
            },
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let mut records = BTreeMap::new();
    for i in 1..=128u64 {
        let key = format!("ds-{i:04}");
        records.insert(key.clone(), make_doc(&key, i, i as usize));
    }

    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();

    // 1. Default 256 x 128 @ 512 KiB target_posting_bytes scales down cleanly on small data
    //    and preserves L1 delta reuse when the configured options stay unchanged.
    let default_opts = s3v_index::HierarchicalTrainingOptions::default();
    let make_default_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::RaBitQ),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options: default_opts,
            spill_dir: None,
            max_l1_delta_segments: 4,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };
    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 128,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(make_default_centroids()),
        true,
    )
    .await
    .unwrap()
    .unwrap();
    let cp1_raw: Checkpoint = decode(&store.get(&cp1_ref).await.unwrap()).unwrap();
    let cp1_dir = cp1_raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(cp1_dir.training.l0_clusters, 1);
    assert_eq!(cp1_dir.training.l1_per_l0, 1);
    assert_eq!(cp1_dir.l0_count, 1);

    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 130,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 128,
                object: cp1_ref,
            }),
            wal: vec![],
        },
        &BTreeSet::from(["ds-0200".into()]),
        BTreeMap::from([("ds-0200".into(), make_doc("ds-0200", 129, 3))]),
        &budget,
        Some(make_default_centroids()),
        true,
    )
    .await
    .unwrap()
    .unwrap();
    let cp2_raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    assert!(
        cp2_raw.delta_segments.is_some(),
        "L1 delta fast path must recognize sized-down L2 dir.training matches unchanged default options"
    );
    assert_eq!(
        cp2_raw.hierarchical_ivf.as_ref().unwrap().l0_centers,
        cp1_dir.l0_centers
    );

    // 2. Small target_posting_bytes expands effective (l0_clusters, l1_per_l0) across multiple partitions.
    let multi_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..default_opts
    };
    let cp_multi_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 128,
            schema,
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records,
        &budget,
        Some(CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget,
            encoding: Some(CompactEncoding::RaBitQ),
            local_rerank: false,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: multi_opts,
                spill_dir: None,
                max_l1_delta_segments: 0,
                columnar_rerank: None,
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }),
        }),
        true,
    )
    .await
    .unwrap()
    .unwrap();
    let cp_multi: Checkpoint = decode(&store.get(&cp_multi_ref).await.unwrap()).unwrap();
    let dir_multi = cp_multi.hierarchical_ivf.as_ref().unwrap();
    assert!(dir_multi.training.l0_clusters > 1);
    assert!(dir_multi.training.l1_per_l0 > 1);
    assert!(dir_multi.l0_count > 1);
}

#[tokio::test]
async fn hierarchical_ivf_colocated_s3cb_roundtrip_warm_evicted_read_and_validation() {
    use crate::metrics::Metrics;
    use s3v_query::snapshot::{
        ColumnarRerankIndexCache, ProtectedCheckpointFactory, SelectedRerankCandidate,
        SelectedRerankRequest,
    };
    use std::sync::Arc;

    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-colocated-s3cb".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 32,
        metric: crate::model::Metric::Cosine,
    };
    let mut records = BTreeMap::new();
    for i in 1..=64u64 {
        let key = format!("cb-{i:04}");
        let mut vector = vec![0.0_f32; schema.dimension];
        vector[(i as usize) % schema.dimension] = 1.0;
        vector[((i as usize) * 3 + 1) % schema.dimension] = 0.25;
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: i,
                document: crate::model::Document {
                    key,
                    vector,
                    metadata: BTreeMap::from([("bucket".into(), serde_json::json!(i % 4))]),
                    text: Some(format!("text-{i}")),
                },
            },
        );
    }

    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };
    let manifest_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 64,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("colocated hierarchical manifest");

    let refs = checkpoint_references(&store, &id, &schema, 64, &manifest_ref)
        .await
        .unwrap();
    assert!(refs.iter().any(|r| r.key.contains("/l1-postings/")));
    assert!(
        !refs.iter().any(|r| r.key.contains("/l1-rerank/")),
        "colocated clusters must not emit duplicate l1-rerank objects"
    );

    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &crate::model::ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 64,
                object: manifest_ref,
            },
        )
        .await
        .unwrap();
    let part = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    assert_eq!(part.clusters.len(), 1);
    let cluster = &part.clusters[0];
    assert!(cluster.colocated_rerank);
    assert_eq!(cluster.pages.len(), 1);
    assert_eq!(cluster.rerank_pages, cluster.pages);
    assert_eq!(cluster.columnar_rerank_meta.len(), 1);
    assert_eq!(cluster.posting_row_offsets, vec![0]);
    assert!(view.rerank_page_prefers_selective(&cluster.rerank_pages[0]));

    // Cold 1-GET read via ProtectedCandidateBatch unwraps S3CB\x01 cleanly.
    let batch = view
        .read_candidate_batch(&query_store, &cluster.pages[0], CompactEncoding::ExRaBitQ4)
        .await
        .unwrap();
    let colocated_slice = batch
        .colocated_rerank_slice()
        .expect("colocated candidate batch must expose rerank slice");
    assert!(!batch.frames(0).unwrap().is_empty());

    let workspace = crate::query::snapshot::compact_workspace_budget(
        16 * 1024 * 1024,
        Arc::new(Metrics::default()),
    )
    .unwrap();
    let index_cache = ColumnarRerankIndexCache::new();
    let selected = [SelectedRerankCandidate {
        key: "cb-0001",
        sequence: 1,
        cluster_row: Some(0),
    }];
    let mut cold_rerank = view
        .read_selected_rerank_page_with_workspace(
            &query_store,
            &cluster.rerank_pages[0],
            SelectedRerankRequest {
                selected: &selected,
                include_metadata: false,
                per_row_metadata: None,
                colocated_rerank: Some(&colocated_slice),
                columnar_meta: cluster.columnar_rerank_meta.first(),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
    assert!(cold_rerank.select_record("cb-0001", 1).is_some());

    // Warm-evicted fallback (colocated_rerank = None) also succeeds on l1-postings reference.
    let mut warm_evicted = view
        .read_selected_rerank_page_with_workspace(
            &query_store,
            &cluster.rerank_pages[0],
            SelectedRerankRequest {
                selected: &selected,
                include_metadata: true,
                per_row_metadata: None,
                colocated_rerank: None,
                columnar_meta: cluster.columnar_rerank_meta.first(),
                range_descriptor: None,
                index_cache: &index_cache,
            },
            &workspace,
        )
        .await
        .unwrap();
    let got_evicted = warm_evicted.select_record("cb-0001", 1).unwrap();
    assert_eq!(got_evicted.document.text.as_deref(), Some("text-1"));
}

struct RecordingGetStore {
    inner: crate::storage::ObjectStoreBlob,
    gets: std::sync::Mutex<Vec<String>>,
}

impl RecordingGetStore {
    fn new(inner: crate::storage::ObjectStoreBlob) -> Self {
        Self {
            inner,
            gets: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn clear_gets(&self) {
        self.gets.lock().unwrap().clear();
    }

    fn take_gets(&self) -> Vec<String> {
        std::mem::take(&mut *self.gets.lock().unwrap())
    }
}

#[async_trait::async_trait]
impl crate::storage::BlobStore for RecordingGetStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn put_with_range_descriptor(
        &self,
        key: &str,
        bytes: Bytes,
    ) -> Result<crate::storage::UploadedObject> {
        self.inner.put_with_range_descriptor(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.gets.lock().unwrap().push(reference.key.clone());
        self.inner.get(reference).await
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.gets.lock().unwrap().push(reference.key.clone());
        self.inner.get_plaintext_ranges(reference, ranges).await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: crate::storage::PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.gets.lock().unwrap().push(target.reference.key.clone());
        self.inner
            .get_plaintext_ranges_with_descriptor(target, ranges)
            .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_hierarchical_query(
    store: &dyn crate::storage::BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    manifest_obj: ObjectRef,
    query_vec: &[f32],
    l0_probes: usize,
    top_k: usize,
) -> Vec<(String, f64)> {
    use crate::metrics::Metrics;
    use std::sync::Arc;

    let metrics = Arc::new(Metrics::default());
    let cache = crate::query::snapshot::SnapshotCache::new(64 * 1024 * 1024, metrics.clone());
    let wal_budget =
        crate::query::snapshot::decoded_wal_batch_budget(16 * 1024 * 1024, metrics.clone())
            .unwrap();
    let workspace =
        crate::query::snapshot::compact_workspace_budget(16 * 1024 * 1024, metrics).unwrap();
    let snapshot = crate::model::Snapshot {
        cursor,
        schema: schema.clone(),
        wal_floor: cursor,
        slot_cut: None,
        manifest: Some(crate::model::ManifestRef {
            format_version: crate::model::FORMAT_VERSION,
            generation: 1,
            indexed_through: cursor,
            object: manifest_obj,
        }),
        wal: vec![],
    };
    let (hits, _) = s3v_query::snapshot::with_hierarchical_l0_probes(l0_probes, async {
        crate::query::snapshot::search_centroid_snapshot(
            store,
            id,
            snapshot,
            &cache,
            &wal_budget,
            Arc::new(tokio::sync::Semaphore::new(4)),
            &workspace,
            Some(512),
            crate::query::CentroidQuery {
                vector: query_vec,
                top_k,
                probes: 32,
                filter: None,
            },
        )
        .await
    })
    .await
    .unwrap()
    .expect("hierarchical search route");
    hits.into_iter().map(|h| (h.key, h.distance)).collect()
}

fn make_orthogonal_group_vector(
    dimension: usize,
    group: usize,
    variant: usize,
    sub_bias: f32,
) -> Vec<f32> {
    let mut vec = vec![0.0_f32; dimension];
    let base = (group * 8) % dimension;
    vec[base] = 10.0;
    vec[(base + 1) % dimension] = sub_bias;
    vec[(base + 2 + (variant % 5)) % dimension] = 0.25 + (variant as f32) * 0.02;
    vec
}

#[tokio::test]
async fn incremental_l1_compaction_reuses_untouched_l0_partitions_preserves_watermarks_and_query_parity()
 {
    use crate::{metrics::Metrics, model::ManifestRef};
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::Arc;

    let inner_store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let store = RecordingGetStore::new(inner_store);
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-incremental-l1".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 32,
        metric: crate::model::Metric::Cosine,
    };

    let mut records = BTreeMap::new();
    let mut seq = 0u64;
    for group in 0..4usize {
        for idx in 0..32usize {
            seq += 1;
            let key = format!("doc-g{group}-{idx:03}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector: make_orthogonal_group_vector(
                            schema.dimension,
                            group,
                            idx,
                            (idx % 2) as f32 * 0.2,
                        ),
                        metadata: BTreeMap::from([("group".into(), serde_json::json!(group))]),
                        text: None,
                    },
                },
            );
        }
    }

    let budget = BuildPageBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 32,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = |max_deltas: usize| CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: max_deltas,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 128,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(make_centroids(1)),
        true,
    )
    .await
    .unwrap()
    .expect("base hierarchical checkpoint");

    let cp1_raw: Checkpoint = decode(&store.get(&cp1_ref).await.unwrap()).unwrap();
    let cp1_dir = cp1_raw.hierarchical_ivf.as_ref().unwrap().clone();
    assert_eq!(cp1_dir.l0_count, 4);
    assert!(cp1_dir.l1_partition_watermarks.is_empty());

    let l0_centers = cp1_dir
        .hydrate_l0_centers(&store, schema.dimension)
        .await
        .unwrap();
    let l0_of =
        |vec: &[f32]| -> usize { s3v_index::rank_centers(schema.metric, &l0_centers, vec, 1)[0] };

    // Identify one L0 for group 0 (l0_a) and a distinct L0 for group 1 (l0_b).
    let key_del = "doc-g0-000".to_string();
    let key_move = "doc-g0-001".to_string();
    let l0_a = l0_of(&records[&key_del].document.vector);
    assert_eq!(l0_of(&records[&key_move].document.vector), l0_a);
    let key_update = records
        .iter()
        .find(|(_, doc)| l0_of(&doc.document.vector) != l0_a)
        .map(|(k, _)| k.clone())
        .expect("distinct L0 key");
    let l0_b = l0_of(&records[&key_update].document.vector);
    assert_ne!(l0_a, l0_b);
    let untouched_l0s: Vec<usize> = (0..4).filter(|&l0| l0 != l0_a && l0 != l0_b).collect();
    assert_eq!(untouched_l0s.len(), 2);

    // Delta 0 (cursor = 140): delete key_del (in l0_a) and move key_move from l0_a to l0_b.
    let moved_vector = records[&key_update].document.vector.clone();
    assert_eq!(l0_of(&moved_vector), l0_b);
    let moved_doc = VersionedDocument {
        sequence: 131,
        document: crate::model::Document {
            key: key_move.clone(),
            vector: moved_vector.clone(),
            metadata: BTreeMap::from([("moved".into(), serde_json::json!(true))]),
            text: None,
        },
    };
    let d0_changed = BTreeSet::from([key_del.clone(), key_move.clone()]);
    let d0_upserts = BTreeMap::from([(key_move.clone(), moved_doc.clone())]);
    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 140,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 128,
                object: cp1_ref.clone(),
            }),
            wal: vec![],
        },
        &d0_changed,
        d0_upserts,
        &budget,
        Some(make_centroids(1)),
        true,
    )
    .await
    .unwrap()
    .expect("delta 0 checkpoint");
    let cp2_raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    assert_eq!(cp2_raw.delta_segments.as_ref().unwrap().len(), 1);

    // Compaction past max_l1_delta_segments (cursor = 150): insert in l0_a + update metadata in l0_b.
    let inserted_vec = make_orthogonal_group_vector(schema.dimension, 0, 95, 0.25);
    assert_eq!(l0_of(&inserted_vec), l0_a);
    let inserted_doc = VersionedDocument {
        sequence: 145,
        document: crate::model::Document {
            key: "doc-g0-inserted".into(),
            vector: inserted_vec.clone(),
            metadata: BTreeMap::from([("inserted".into(), serde_json::json!(true))]),
            text: None,
        },
    };
    let mut updated_doc = records[&key_update].clone();
    updated_doc.sequence = 146;
    updated_doc
        .document
        .metadata
        .insert("updated".into(), serde_json::json!(true));
    let d1_changed = BTreeSet::from(["doc-g0-inserted".into(), key_update.clone()]);
    let d1_upserts = BTreeMap::from([
        ("doc-g0-inserted".into(), inserted_doc.clone()),
        (key_update.clone(), updated_doc.clone()),
    ]);

    store.clear_gets();
    let cp3_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 150,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 2,
                indexed_through: 140,
                object: cp2_ref.clone(),
            }),
            wal: vec![],
        },
        &d1_changed,
        d1_upserts,
        &budget,
        Some(make_centroids(1)),
        true,
    )
    .await
    .unwrap()
    .expect("incrementally compacted checkpoint");
    let gets_during_build = store.take_gets();

    let cp3_raw: Checkpoint = decode(&store.get(&cp3_ref).await.unwrap()).unwrap();
    assert!(cp3_raw.delta_segments.is_none());
    let cp3_dir = cp3_raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(cp3_dir.l0_centers, cp1_dir.l0_centers);
    assert_eq!(cp3_dir.l1_partition_watermarks.len(), 4);

    for &untouched in &untouched_l0s {
        assert_eq!(
            cp3_dir.l1_partitions[untouched], cp1_dir.l1_partitions[untouched],
            "untouched L0 {untouched} must reuse exact ObjectRef"
        );
        assert_eq!(cp3_dir.l1_partition_watermarks[untouched], 128);
        let untouched_markers = [
            format!("/l1-dir/{untouched}"),
            format!("/l1-centers/{untouched}/"),
            format!("/l1-postings/{untouched}/"),
            format!("/l1-rerank/{untouched}/"),
        ];
        assert!(
            gets_during_build
                .iter()
                .all(|key| untouched_markers.iter().all(|m| !key.contains(m))),
            "untouched L0 {untouched} must incur 0 GETs during incremental build"
        );
    }
    for touched in [l0_a, l0_b] {
        assert_ne!(
            cp3_dir.l1_partitions[touched],
            cp1_dir.l1_partitions[touched]
        );
        assert_eq!(cp3_dir.l1_partition_watermarks[touched], 150);
    }

    // Verify watermark resolution, prefix validation, and live reference collection across prefixes.
    for l0 in 0..4 {
        let loaded = hierarchical_ivf::load_l1_partition(&store, &schema, cp3_dir, l0)
            .await
            .unwrap();
        assert!(!loaded.clusters.is_empty());
    }
    let live_refs = checkpoint_references(&store, &id, &schema, 150, &cp3_ref)
        .await
        .unwrap();
    assert!(
        untouched_l0s
            .iter()
            .all(|&u| live_refs.contains(&cp1_dir.l1_partitions[u]))
    );

    // Backward compatibility: older HierarchicalIvfDirectory JSON without l1_partition_watermarks decodes cleanly.
    let mut legacy_dir_val = serde_json::to_value(cp3_dir).unwrap();
    legacy_dir_val
        .as_object_mut()
        .unwrap()
        .remove("l1_partition_watermarks");
    let legacy_dir: hierarchical_ivf::HierarchicalIvfDirectory =
        serde_json::from_value(legacy_dir_val).unwrap();
    assert!(legacy_dir.l1_partition_watermarks.is_empty());

    // Tampered per-partition prefix and invalid watermarks fail closed.
    let mut bad_dir = cp3_dir.clone();
    bad_dir.l1_partition_watermarks[0] = 151;
    let cp3_prefix = cp3_ref.key.rsplit_once('/').unwrap().0;
    assert!(
        bad_dir
            .validate(&id, &schema, 150, cp3_prefix, true)
            .is_err()
    );
    bad_dir.l1_partition_watermarks[0] = 0;
    assert!(
        bad_dir
            .validate(&id, &schema, 150, cp3_prefix, true)
            .is_err()
    );
    bad_dir.l1_partition_watermarks.pop();
    assert!(
        bad_dir
            .validate(&id, &schema, 150, cp3_prefix, true)
            .is_err()
    );
    assert!(
        cp3_dir
            .validate(&id, &schema, 150, cp3_prefix, false)
            .is_err()
    );

    let mut bad_part_dir = cp3_dir.clone();
    bad_part_dir.l1_partitions[l0_a] = cp1_dir.l1_partitions[l0_b].clone();
    assert!(
        bad_part_dir
            .validate(&id, &schema, 150, cp3_prefix, true)
            .is_err()
    );
    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(
            &query_store,
            &id,
            &schema,
            &ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 3,
                indexed_through: 150,
                object: cp3_ref.clone(),
            },
        )
        .await
        .unwrap();
    let touched_part = view
        .load_hierarchical_l1_partition(&query_store, l0_a)
        .await
        .unwrap();
    let untouched_part = view
        .load_hierarchical_l1_partition(&query_store, untouched_l0s[0])
        .await
        .unwrap();
    // Cross-L0 prefix mismatch must be rejected by require_centroid_reference.
    let wrong_prefix_ref = touched_part.clusters[0].pages[0].clone();
    let tampered_ref = ObjectRef {
        key: format!(
            "{}/l1-postings/{}/0/0",
            hierarchical_ivf::partition_prefix(&cp1_dir.l1_partitions[l0_a]).unwrap(),
            untouched_l0s[0]
        ),
        ..wrong_prefix_ref
    };
    assert!(
        view.read_candidate_batch(&query_store, &tampered_ref, CompactEncoding::ExRaBitQ4)
            .await
            .is_err()
    );
    assert!(!untouched_part.clusters.is_empty());

    // Build fresh full reference checkpoint over the exact final live records for search parity.
    records.remove(&key_del);
    records.insert(key_move.clone(), moved_doc);
    records.insert("doc-g0-inserted".into(), inserted_doc);
    records.insert(key_update.clone(), updated_doc);
    let ref_cp = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 150,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(make_centroids(0)),
        true,
    )
    .await
    .unwrap()
    .expect("reference full checkpoint");

    let queries = [
        make_orthogonal_group_vector(schema.dimension, 0, 0, 0.0),
        inserted_vec,
        moved_vector,
        make_orthogonal_group_vector(schema.dimension, 2, 5, 1.5),
        make_orthogonal_group_vector(schema.dimension, 3, 12, 0.0),
    ];
    for query_vec in &queries {
        let got =
            run_hierarchical_query(&store, &id, &schema, 150, cp3_ref.clone(), query_vec, 4, 8)
                .await;
        let expected =
            run_hierarchical_query(&store, &id, &schema, 150, ref_cp.clone(), query_vec, 4, 8)
                .await;
        assert_eq!(
            got, expected,
            "search parity mismatch for incremental L1 compaction"
        );
        assert!(got.iter().all(|(k, _)| k != &key_del));
    }
    let moved_hits = run_hierarchical_query(
        &store,
        &id,
        &schema,
        150,
        cp3_ref.clone(),
        &queries[2],
        4,
        5,
    )
    .await;
    assert!(moved_hits.iter().any(|(k, _)| k == &key_move));
    let inserted_hits =
        run_hierarchical_query(&store, &id, &schema, 150, cp3_ref, &queries[1], 4, 5).await;
    assert!(inserted_hits.iter().any(|(k, _)| k == "doc-g0-inserted"));
}

#[tokio::test]
async fn incremental_l1_overflow_triggers_localized_two_means_split_without_rebuilding_other_l0s() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use std::sync::Arc;

    let inner_store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let store = RecordingGetStore::new(inner_store);
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hier-overflow-split".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 32,
        metric: crate::model::Metric::Cosine,
    };

    let mut records = BTreeMap::new();
    let mut seq = 0u64;
    for group in 0..4usize {
        for idx in 0..16usize {
            seq += 1;
            let key = format!("ov-g{group}-{idx:03}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector: make_orthogonal_group_vector(
                            schema.dimension,
                            group,
                            idx,
                            (idx % 2) as f32 * 2.0,
                        ),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }
    }

    let budget = BuildPageBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 4,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: 64,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("base 1-L1-per-L0 checkpoint");

    let cp1_raw: Checkpoint = decode(&store.get(&cp1_ref).await.unwrap()).unwrap();
    let cp1_dir = cp1_raw.hierarchical_ivf.as_ref().unwrap().clone();
    assert_eq!(cp1_dir.l0_count, 4);

    let l0_centers = cp1_dir
        .hydrate_l0_centers(&store, schema.dimension)
        .await
        .unwrap();
    let target_l0 = s3v_index::rank_centers(
        schema.metric,
        &l0_centers,
        &records["ov-g0-000"].document.vector,
        1,
    )[0];
    let untouched_l0s: Vec<usize> = (0..4).filter(|&l0| l0 != target_l0).collect();

    // Insert 80 new vectors (> split_limit = 64) into target_l0 across two distinct sub-clusters.
    let mut changed = BTreeSet::new();
    let mut upserts = BTreeMap::new();
    for i in 0..80usize {
        seq += 1;
        let key = format!("ov-bulk-{i:03}");
        let sub_bias = if i % 2 == 0 { 0.0 } else { 4.0 };
        let vec = make_orthogonal_group_vector(schema.dimension, 0, i, sub_bias);
        assert_eq!(
            s3v_index::rank_centers(schema.metric, &l0_centers, &vec, 1)[0],
            target_l0
        );
        let doc = VersionedDocument {
            sequence: seq,
            document: crate::model::Document {
                key: key.clone(),
                vector: vec,
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        changed.insert(key.clone());
        upserts.insert(key.clone(), doc.clone());
        records.insert(key, doc);
    }

    let before_clusters: Vec<usize> = futures::future::try_join_all((0..4).map(|l0| {
        let store_ref = &store;
        let schema_ref = &schema;
        let dir_ref = &cp1_dir;
        async move {
            let part =
                hierarchical_ivf::load_l1_partition(store_ref, schema_ref, dir_ref, l0).await?;
            Ok::<_, Error>(part.clusters.len())
        }
    }))
    .await
    .unwrap();
    assert_eq!(before_clusters[target_l0], 1);

    store.clear_gets();
    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: seq,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: 64,
                object: cp1_ref.clone(),
            }),
            wal: vec![],
        },
        &changed,
        upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("overflow-split incremental checkpoint");
    let gets_during_split = store.take_gets();

    let cp2_raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    let cp2_dir = cp2_raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(cp2_dir.l0_centers, cp1_dir.l0_centers);
    assert_ne!(
        cp2_dir.l1_partitions[target_l0],
        cp1_dir.l1_partitions[target_l0]
    );
    assert_eq!(cp2_dir.l1_partition_watermarks[target_l0], seq);

    let split_part = hierarchical_ivf::load_l1_partition(&store, &schema, cp2_dir, target_l0)
        .await
        .unwrap();
    assert!(
        split_part.clusters.len() >= 2,
        "overflowing L0 cluster count must grow via 2-means split (got {})",
        split_part.clusters.len()
    );

    for &untouched in &untouched_l0s {
        assert_eq!(
            cp2_dir.l1_partitions[untouched], cp1_dir.l1_partitions[untouched],
            "untouched L0 {untouched} must keep identical ObjectRef"
        );
        assert_eq!(cp2_dir.l1_partition_watermarks[untouched], 64);
        let untouched_part =
            hierarchical_ivf::load_l1_partition(&store, &schema, cp2_dir, untouched)
                .await
                .unwrap();
        assert_eq!(untouched_part.clusters.len(), before_clusters[untouched]);
        let untouched_markers = [
            format!("/l1-dir/{untouched}"),
            format!("/l1-centers/{untouched}/"),
            format!("/l1-postings/{untouched}/"),
            format!("/l1-rerank/{untouched}/"),
        ];
        assert!(
            gets_during_split
                .iter()
                .all(|k| untouched_markers.iter().all(|m| !k.contains(m))),
            "untouched L0 {untouched} must incur 0 GETs during split"
        );
    }

    // Build full reference checkpoint for search parity across both split sub-clusters and untouched L0s.
    let ref_cp = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: seq,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("reference full checkpoint");

    let queries = [
        make_orthogonal_group_vector(schema.dimension, 0, 10, 0.0),
        make_orthogonal_group_vector(schema.dimension, 0, 11, 4.0),
        make_orthogonal_group_vector(schema.dimension, 2, 3, 0.0),
        make_orthogonal_group_vector(schema.dimension, 3, 7, 2.0),
    ];
    for query_vec in &queries {
        let got =
            run_hierarchical_query(&store, &id, &schema, seq, cp2_ref.clone(), query_vec, 4, 8)
                .await;
        let expected =
            run_hierarchical_query(&store, &id, &schema, seq, ref_cp.clone(), query_vec, 4, 8)
                .await;
        assert_eq!(
            got, expected,
            "exact search parity mismatch after 2-means split"
        );
    }
}

#[derive(Debug)]
struct EncryptedRangeTraceStore {
    inner: std::sync::Arc<object_store::memory::InMemory>,
    get_opts_calls: std::sync::Mutex<Vec<(String, Option<std::ops::Range<u64>>)>>,
    get_ranges_calls: std::sync::Mutex<Vec<(String, Vec<std::ops::Range<u64>>)>>,
}

impl EncryptedRangeTraceStore {
    fn new(inner: std::sync::Arc<object_store::memory::InMemory>) -> Self {
        Self {
            inner,
            get_opts_calls: std::sync::Mutex::new(Vec::new()),
            get_ranges_calls: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn reset(&self) {
        self.get_opts_calls.lock().unwrap().clear();
        self.get_ranges_calls.lock().unwrap().clear();
    }

    fn take_get_opts(&self) -> Vec<(String, Option<std::ops::Range<u64>>)> {
        std::mem::take(&mut *self.get_opts_calls.lock().unwrap())
    }

    fn take_get_ranges(&self) -> Vec<(String, Vec<std::ops::Range<u64>>)> {
        std::mem::take(&mut *self.get_ranges_calls.lock().unwrap())
    }
}

impl std::fmt::Display for EncryptedRangeTraceStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EncryptedRangeTraceStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for EncryptedRangeTraceStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let recorded_range = match &options.range {
            Some(object_store::GetRange::Bounded(r)) => Some(r.clone()),
            _ => None,
        };
        self.get_opts_calls
            .lock()
            .unwrap()
            .push((location.to_string(), recorded_range));
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.get_ranges_calls
            .lock()
            .unwrap()
            .push((location.to_string(), ranges.to_vec()));
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_hierarchical_filtered_query(
    store: &dyn crate::storage::BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    manifest_obj: ObjectRef,
    query_vec: &[f32],
    filter: Option<&s3v_filter::Filter>,
    l0_probes: usize,
    top_k: usize,
) -> Vec<(String, f64)> {
    use crate::metrics::Metrics;
    use std::sync::Arc;

    let metrics = Arc::new(Metrics::default());
    let cache = crate::query::snapshot::SnapshotCache::new(64 * 1024 * 1024, metrics.clone());
    let wal_budget =
        crate::query::snapshot::decoded_wal_batch_budget(16 * 1024 * 1024, metrics.clone())
            .unwrap();
    let workspace =
        crate::query::snapshot::compact_workspace_budget(16 * 1024 * 1024, metrics).unwrap();
    let snapshot = crate::model::Snapshot {
        cursor,
        schema: schema.clone(),
        wal_floor: cursor,
        slot_cut: None,
        manifest: Some(crate::model::ManifestRef {
            format_version: crate::model::FORMAT_VERSION,
            generation: 1,
            indexed_through: cursor,
            object: manifest_obj,
        }),
        wal: vec![],
    };
    let (hits, _) = s3v_query::snapshot::with_hierarchical_l0_probes(l0_probes, async {
        crate::query::snapshot::search_centroid_snapshot(
            store,
            id,
            snapshot,
            &cache,
            &wal_budget,
            Arc::new(tokio::sync::Semaphore::new(4)),
            &workspace,
            Some(512),
            crate::query::CentroidQuery {
                vector: query_vec,
                top_k,
                probes: 32,
                filter,
            },
        )
        .await
    })
    .await
    .unwrap()
    .expect("hierarchical search route");
    hits.into_iter().map(|h| (h.key, h.distance)).collect()
}

fn exact_filtered_keys(
    records: &BTreeMap<String, VersionedDocument>,
    filter: &s3v_filter::Filter,
) -> BTreeSet<String> {
    records
        .iter()
        .filter(|(_, doc)| s3v_filter::matches(filter, &doc.document.metadata))
        .map(|(key, _)| key.clone())
        .collect()
}

#[tokio::test]
async fn encrypted_hierarchical_ivf_cold_selective_query_uses_range_descriptors_and_posting_filters()
 {
    use crate::{
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        metadata::{Metadata, object::ObjectMetadata},
        metrics::Metrics,
        quota::{ReservedBlobStore, UploadClass},
    };
    use s3v_filter::Filter;
    use std::sync::Arc;

    let mem = Arc::new(object_store::memory::InMemory::new());
    let trace_store = Arc::new(EncryptedRangeTraceStore::new(Arc::clone(&mem)));
    let id = IndexId {
        tenant: "tenant-enc-pf".into(),
        index: "idx-enc-pf".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: crate::model::Metric::Cosine,
    };
    let keys = Arc::new(
        LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([41; 32])).unwrap(),
    );
    let codec = Arc::new(EnvelopeCodec::new(keys));
    let base_store: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(trace_store.clone()).with_encryption(codec));
    let metadata = Arc::new(ObjectMetadata::new(mem.clone(), "enc-pf-meta", None).unwrap());
    metadata.create_index(&id, &schema).await.unwrap();
    let reserved_store = ReservedBlobStore::new(
        Arc::clone(&base_store),
        metadata,
        id.clone(),
        UploadClass::Maintenance,
    );

    // 600 rows with 120-byte keys ensure keys_blob > 64 KiB so sequences_offset and all
    // vectors live strictly past S3SE chunk 0 (> 64 KiB). Each row also has a 256-byte
    // metadata payload so metadata sits well after the vector table.
    let row_count = 600usize;
    let mut records = BTreeMap::new();
    let mut prng = s3v_proto::SplitMix64::from_seed(0x454e_4350_4631);
    for idx in 0..row_count {
        let mut key_tail = String::with_capacity(112);
        for _ in 0..7 {
            key_tail.push_str(&format!("{:016x}", prng.next_u64()));
        }
        let key = format!("doc-{idx:04}-{key_tail}");
        let mut vector = Vec::with_capacity(schema.dimension);
        for d in 0..schema.dimension {
            let v = (((prng.next_u64() & 0xFFFF) as f32) / 32_768.0) - 1.0;
            let boost = if d == (idx % 16) { 1.5 } else { 0.0 };
            vector.push(v * 0.2 + boost);
        }
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut vector {
            *v /= norm;
        }
        let tier = if matches!(idx, 520 | 535 | 550 | 565 | 580 | 595) {
            "gold"
        } else if idx % 5 == 0 {
            "silver"
        } else {
            "bronze"
        };
        let mut payload_tail = String::with_capacity(256);
        for _ in 0..16 {
            payload_tail.push_str(&format!("{:016x}", prng.next_u64()));
        }
        let mut metadata_map = BTreeMap::new();
        metadata_map.insert("tier".into(), serde_json::json!(tier));
        metadata_map.insert("bucket".into(), serde_json::json!(idx % 10));
        metadata_map.insert("score".into(), serde_json::json!(idx as i64));
        metadata_map.insert(
            "payload".into(),
            serde_json::json!(format!("p-{idx:04}-{payload_tail}")),
        );
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key,
                    vector,
                    metadata: metadata_map,
                    text: None,
                },
            },
        );
    }

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 64,
        colocated_max_bytes: None,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let cp_obj = save_vector_checkpoint_with_options(
        &reserved_store,
        &id,
        &crate::model::Snapshot {
            cursor: row_count as u64,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("encrypted hierarchical checkpoint");

    // Verify L1PartitionDir carries posting_filters and rerank_range_descriptors.
    let cp_raw: Checkpoint = decode(&base_store.get(&cp_obj).await.unwrap()).unwrap();
    let dir = cp_raw.hierarchical_ivf.as_ref().unwrap();
    assert_eq!(dir.l0_count, 1);
    let l1_part_bytes = base_store.get(&dir.l1_partitions[0]).await.unwrap();
    let l1_part: hierarchical_ivf::L1PartitionDir = decode(&l1_part_bytes).unwrap();
    let pf_ref = l1_part
        .posting_filters
        .as_ref()
        .expect("L1PartitionDir must persist posting_filters");
    assert!(pf_ref.object.key.ends_with("/l1-filters/0"));
    assert_eq!(pf_ref.row_count, row_count as u32);
    assert_eq!(l1_part.clusters.len(), 1);
    let cluster = &l1_part.clusters[0];
    assert!(!cluster.colocated_rerank);
    assert_eq!(
        cluster.rerank_range_descriptors.len(),
        cluster.rerank_pages.len()
    );
    let desc = cluster.rerank_range_descriptors[0]
        .as_ref()
        .expect("large encrypted rerank page (> 64 KiB) must persist EnvelopeRangeDescriptor");
    let meta = &cluster.columnar_rerank_meta[0];
    assert!(meta.total_plaintext_bytes > centroid_blocks::DIRECT_ORDINAL_FULL_GET_THRESHOLD);
    assert!(meta.sequences_offset > 65_536);
    assert_eq!(desc.plaintext_bytes(), meta.total_plaintext_bytes);
    assert_eq!(desc.encoded_bytes(), cluster.rerank_pages[0].bytes);

    // Verify checkpoint_references includes l1-filters/0.
    let refs = checkpoint_references(base_store.as_ref(), &id, &schema, row_count as u64, &cp_obj)
        .await
        .unwrap();
    assert!(
        refs.iter().any(|r| r.key == pf_ref.object.key),
        "checkpoint_references must include l1-filters/0"
    );

    let query_vec = records
        .values()
        .nth(550)
        .expect("target vector")
        .document
        .vector
        .clone();

    // Cold selective query (return_metadata=false -> skip_matched_records=true) targeting 6 rows
    // strictly past chunk 0:
    // - 0 get_opts calls on l1-rerank (no 0..72 KiB header/prefix probe!)
    // - 0 chunk-0 fetches on l1-rerank (every ciphertext range starts past chunk 0!)
    // - 0 metadata range reads (posting filter proves all 6 rows exact!)
    let gold_filter = Filter::Eq {
        field: "tier".into(),
        value: serde_json::json!("gold"),
    };
    trace_store.reset();
    let gold_hits = s3v_query::snapshot::with_skip_matched_records(
        true,
        run_hierarchical_filtered_query(
            base_store.as_ref(),
            &id,
            &schema,
            row_count as u64,
            cp_obj.clone(),
            &query_vec,
            Some(&gold_filter),
            1,
            10,
        ),
    )
    .await;
    let expected_gold = exact_filtered_keys(&records, &gold_filter);
    let got_gold: BTreeSet<String> = gold_hits.iter().map(|(k, _)| k.clone()).collect();
    assert_eq!(got_gold, expected_gold);

    let get_opts = trace_store.take_get_opts();
    let get_ranges = trace_store.take_get_ranges();
    let rerank_get_opts: Vec<_> = get_opts
        .iter()
        .filter(|(path, _)| path.contains("/l1-rerank/"))
        .collect();
    assert!(
        rerank_get_opts.is_empty(),
        "expected 0 get_opts/prefix probes on encrypted l1-rerank with descriptor, got {rerank_get_opts:?}"
    );
    let rerank_range_calls: Vec<_> = get_ranges
        .iter()
        .filter(|(path, _)| path.contains("/l1-rerank/"))
        .collect();
    assert!(
        !rerank_range_calls.is_empty(),
        "expected direct-ordinal get_ranges call on l1-rerank"
    );
    // Chunk 0 ciphertext always begins immediately after the detached S3SE header.
    // Because keys_blob > 64 KiB and metadata sits after all vectors (> 150 KiB of
    // incompressible payloads), direct-ordinal reads of proven rows past chunk 0 must:
    // - never touch chunk 0 (range.start > header_len), and
    // - never fetch the trailing metadata chunks (range.end < encoded_bytes - 64 KiB).
    let header_len = desc.header().len() as u64;
    for (_, ranges) in &rerank_range_calls {
        for range in ranges {
            assert!(
                range.start > header_len,
                "expected 0 chunk-0 fetches on l1-rerank; got range {range:?} with header_len={header_len}"
            );
            assert!(
                range.end + 65_536 < desc.encoded_bytes(),
                "expected metadata suppression for proven rows; got range {range:?} near encoded_bytes={}",
                desc.encoded_bytes()
            );
        }
    }

    // Verify exact parity across compound AND, IN, numeric range, and unresolved fallback filters.
    let target_payload = records
        .values()
        .nth(550)
        .expect("target row")
        .document
        .metadata["payload"]
        .clone();
    let extra_filters = [
        Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "tier".into(),
                    value: serde_json::json!("gold"),
                },
                Filter::Gte {
                    field: "score".into(),
                    value: serde_json::Number::from(550),
                },
            ],
        },
        Filter::In {
            field: "bucket".into(),
            values: vec![serde_json::json!(5)],
        },
        Filter::Eq {
            field: "payload".into(),
            value: target_payload,
        },
    ];
    for filter in &extra_filters {
        let expected = exact_filtered_keys(&records, filter);
        let hits = run_hierarchical_filtered_query(
            base_store.as_ref(),
            &id,
            &schema,
            row_count as u64,
            cp_obj.clone(),
            &query_vec,
            Some(filter),
            1,
            expected.len().max(10),
        )
        .await;
        let got: BTreeSet<String> = hits.into_iter().map(|(k, _)| k).collect();
        assert_eq!(got, expected, "filter parity mismatch for {filter:?}");
    }
}

#[tokio::test]
async fn bulk_loader_emits_posting_filters_and_range_descriptors_with_encrypted_query_parity() {
    use crate::{
        catalog::{Catalog, MemoryCatalog},
        checkpoint::bulk_loader::{
            BulkEncoding, BulkInputSource, BulkLoadConfig, bulk_load_shards,
        },
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        metadata::object::ObjectMetadata,
        metrics::Metrics,
        model::{FORMAT_VERSION, Metric},
    };
    use s3v_filter::Filter;
    use std::sync::Arc;

    let mem = Arc::new(object_store::memory::InMemory::new());
    let trace_store = Arc::new(EncryptedRangeTraceStore::new(Arc::clone(&mem)));
    let tenant = "tenant-bulk-pf";
    let bucket = "bucket-bulk-pf";
    let keys = Arc::new(
        LocalKeyManager::new(tenant.into(), "kek".into(), SecretKey::new([47; 32])).unwrap(),
    );
    let codec = Arc::new(EnvelopeCodec::new(keys));
    let store = Arc::new(
        crate::storage::ObjectStoreBlob::new(trace_store.clone())
            .with_conditional_blobs()
            .with_encryption(codec),
    );
    let metadata = Arc::new(ObjectMetadata::new(mem.clone(), "bulk-pf-meta", None).unwrap());
    let catalog = MemoryCatalog::new(metadata.clone());
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, "idx-bulk-pf", &schema)
        .await
        .unwrap();

    let cfg = BulkLoadConfig {
        encoding: BulkEncoding::ExRaBitQ4,
        local_rerank: true,
        columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
        seed: 303,
        batch_size: 64,
        hierarchical_options: s3v_index::HierarchicalTrainingOptions {
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 64,
            colocated_max_bytes: None,
            ..s3v_index::HierarchicalTrainingOptions::default()
        },
        ..BulkLoadConfig::default()
    };
    let report = bulk_load_shards(
        store.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        1,
        &BulkInputSource::Synthetic { count: 320 },
        &cfg,
        Arc::new(tokio::sync::Semaphore::new(2)),
        Arc::new(Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(report.total_records_loaded, 320);
    let manifest = report.shards[0].manifest.as_ref().unwrap();

    let cp_raw: Checkpoint = decode(&store.get(&manifest.object).await.unwrap()).unwrap();
    let dir = cp_raw.hierarchical_ivf.as_ref().unwrap();
    let part_prefix = hierarchical_ivf::partition_prefix(&dir.l1_partitions[0]).unwrap();
    let l1_part: hierarchical_ivf::L1PartitionDir =
        decode(&store.get(&dir.l1_partitions[0]).await.unwrap()).unwrap();
    hierarchical_ivf::validate_l1_partition(&l1_part, part_prefix, &schema, dir, 0).unwrap();
    let pf_ref = l1_part
        .posting_filters
        .as_ref()
        .expect("bulk loader must emit posting_filters");
    assert_eq!(pf_ref.row_count, 320);
    assert!(
        l1_part
            .clusters
            .iter()
            .any(|c| { c.rerank_range_descriptors.iter().any(Option::is_some) }),
        "bulk loader must persist EnvelopeRangeDescriptor on > 64 KiB encrypted rerank pages"
    );

    let refs = checkpoint_references(
        store.as_ref(),
        &record.id,
        &schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await
    .unwrap();
    assert!(refs.iter().any(|r| r.key == pf_ref.object.key));

    let (all_docs, _) = load_checkpoint(
        store.as_ref(),
        &record.id,
        &schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await
    .unwrap();
    let filter = Filter::Eq {
        field: "cluster".into(),
        value: serde_json::json!(3),
    };
    let expected = exact_filtered_keys(&all_docs, &filter);
    let query_vec = all_docs.values().next().unwrap().document.vector.clone();
    trace_store.reset();
    let hits = run_hierarchical_filtered_query(
        store.as_ref(),
        &record.id,
        &schema,
        manifest.indexed_through,
        manifest.object.clone(),
        &query_vec,
        Some(&filter),
        1,
        expected.len().max(10),
    )
    .await;
    let got: BTreeSet<String> = hits.into_iter().map(|(k, _)| k).collect();
    assert_eq!(got, expected);
    let rerank_get_opts: Vec<_> = trace_store
        .take_get_opts()
        .into_iter()
        .filter(|(path, _)| path.contains("/l1-rerank/"))
        .collect();
    assert!(
        rerank_get_opts.is_empty(),
        "bulk-loaded encrypted rerank pages must skip prefix probes: {rerank_get_opts:?}"
    );
}

#[tokio::test]
async fn incremental_l1_update_preserves_untouched_posting_filters_and_rebuilds_mutated_l0() {
    use crate::{
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        metrics::Metrics,
        model::ManifestRef,
    };
    use s3v_filter::Filter;
    use std::sync::Arc;

    let id = IndexId {
        tenant: "tenant-inc-pf".into(),
        index: "idx-inc-pf".into(),
    };
    let keys = Arc::new(
        LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([53; 32])).unwrap(),
    );
    let codec = Arc::new(EnvelopeCodec::new(keys));
    let inner_store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()))
            .with_encryption(codec);
    let store = RecordingGetStore::new(inner_store);

    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: crate::model::Metric::Cosine,
    };

    // 4 orthogonal L0 groups * 280 rows (~78 KiB F16 rerank per group > 64 KiB).
    let mut records = BTreeMap::new();
    let mut seq = 0u64;
    for group in 0..4usize {
        for idx in 0..280usize {
            seq += 1;
            let key = format!("inc-g{group}-{idx:03}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector: make_orthogonal_group_vector(schema.dimension, group, idx, 0.0),
                        metadata: BTreeMap::from([
                            ("group".into(), serde_json::json!(group)),
                            (
                                "tag".into(),
                                serde_json::json!(if idx % 20 == 0 { "hot" } else { "cold" }),
                            ),
                        ]),
                        text: None,
                    },
                },
            );
        }
    }
    let base_cursor = seq;

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 4,
        l1_per_l0: 1,
        samples_per_centroid: 64,
        colocated_max_bytes: None,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let cp1_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: base_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("base encrypted hierarchical checkpoint");

    let cp1_raw: Checkpoint = decode(&store.get(&cp1_ref).await.unwrap()).unwrap();
    let cp1_dir = cp1_raw.hierarchical_ivf.as_ref().unwrap().clone();
    assert_eq!(cp1_dir.l0_count, 4);
    let mut cp1_pf_refs = Vec::with_capacity(4);
    for l0 in 0..4 {
        let part: hierarchical_ivf::L1PartitionDir =
            decode(&store.get(&cp1_dir.l1_partitions[l0]).await.unwrap()).unwrap();
        let pf = part
            .posting_filters
            .expect("base L0 partition must have posting_filters");
        assert!(
            part.clusters
                .iter()
                .any(|c| c.rerank_range_descriptors.iter().any(Option::is_some)),
            "base L0 {l0} must have rerank_range_descriptors"
        );
        cp1_pf_refs.push(pf);
    }

    let l0_centers = cp1_dir
        .hydrate_l0_centers(&store, schema.dimension)
        .await
        .unwrap();
    let target_l0 = s3v_index::rank_centers(
        schema.metric,
        &l0_centers,
        &records["inc-g0-000"].document.vector,
        1,
    )[0];

    // Mutate only target_l0 (group 0): update one key and insert a new tagged key.
    seq += 1;
    let updated_doc = VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: "inc-g0-001".into(),
            vector: make_orthogonal_group_vector(schema.dimension, 0, 1, 0.0),
            metadata: BTreeMap::from([
                ("group".into(), serde_json::json!(0)),
                ("tag".into(), serde_json::json!("promoted")),
            ]),
            text: None,
        },
    };
    seq += 1;
    let added_doc = VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: "inc-g0-new".into(),
            vector: make_orthogonal_group_vector(schema.dimension, 0, 5, 0.0),
            metadata: BTreeMap::from([
                ("group".into(), serde_json::json!(0)),
                ("tag".into(), serde_json::json!("promoted")),
            ]),
            text: None,
        },
    };
    records.insert(updated_doc.document.key.clone(), updated_doc.clone());
    records.insert(added_doc.document.key.clone(), added_doc.clone());
    let changed = BTreeSet::from([
        updated_doc.document.key.clone(),
        added_doc.document.key.clone(),
    ]);
    let upserts = BTreeMap::from([
        (updated_doc.document.key.clone(), updated_doc),
        (added_doc.document.key.clone(), added_doc),
    ]);

    let cp2_ref = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: seq,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: TREE_MANIFEST_VERSION,
                generation: 1,
                indexed_through: base_cursor,
                object: cp1_ref.clone(),
            }),
            wal: vec![],
        },
        &changed,
        upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("incremental encrypted hierarchical checkpoint");

    let cp2_raw: Checkpoint = decode(&store.get(&cp2_ref).await.unwrap()).unwrap();
    let cp2_dir = cp2_raw.hierarchical_ivf.as_ref().unwrap();
    let cp2_refs = checkpoint_references(&store, &id, &schema, seq, &cp2_ref)
        .await
        .unwrap();

    for (l0, base_pf) in cp1_pf_refs.iter().enumerate() {
        let part: hierarchical_ivf::L1PartitionDir =
            decode(&store.get(&cp2_dir.l1_partitions[l0]).await.unwrap()).unwrap();
        let pf = part
            .posting_filters
            .expect("cp2 L0 partition must have posting_filters");
        assert!(
            cp2_refs.iter().any(|r| r.key == pf.object.key),
            "cp2 checkpoint_references must include {}",
            pf.object.key
        );
        if l0 == target_l0 {
            assert_ne!(pf.object, base_pf.object);
            assert_eq!(cp2_dir.l1_partition_watermarks[l0], seq);
            assert_eq!(pf.row_count, base_pf.row_count + 1);
        } else {
            assert_eq!(pf, *base_pf);
            assert_eq!(cp2_dir.l1_partition_watermarks[l0], base_cursor);
        }
    }

    // Filtered queries on mutated L0 and untouched L0 both match ground truth.
    let mutated_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("promoted"),
    };
    let mutated_hits = run_hierarchical_filtered_query(
        &store,
        &id,
        &schema,
        seq,
        cp2_ref.clone(),
        &records["inc-g0-new"].document.vector,
        Some(&mutated_filter),
        4,
        10,
    )
    .await;
    assert_eq!(
        mutated_hits
            .into_iter()
            .map(|(k, _)| k)
            .collect::<BTreeSet<_>>(),
        exact_filtered_keys(&records, &mutated_filter)
    );

    let untouched_filter = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "group".into(),
                value: serde_json::json!(2),
            },
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("hot"),
            },
        ],
    };
    let expected_untouched = exact_filtered_keys(&records, &untouched_filter);
    let untouched_hits = run_hierarchical_filtered_query(
        &store,
        &id,
        &schema,
        seq,
        cp2_ref,
        &records["inc-g2-000"].document.vector,
        Some(&untouched_filter),
        4,
        expected_untouched.len().max(10),
    )
    .await;
    assert_eq!(
        untouched_hits
            .into_iter()
            .map(|(k, _)| k)
            .collect::<BTreeSet<_>>(),
        expected_untouched
    );
}

#[tokio::test]
async fn l1_partition_dir_legacy_compat_tamper_rejection_and_budget_priority() {
    use crate::{
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        metrics::Metrics,
        model::ManifestRef,
    };
    use s3v_query::snapshot::ProtectedCheckpointFactory;
    use std::sync::Arc;

    let id = IndexId {
        tenant: "tenant-compat".into(),
        index: "idx-compat".into(),
    };
    let keys = Arc::new(
        LocalKeyManager::new(id.tenant.clone(), "kek".into(), SecretKey::new([61; 32])).unwrap(),
    );
    let codec = Arc::new(EnvelopeCodec::new(keys));
    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()))
            .with_encryption(codec);

    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: crate::model::Metric::Cosine,
    };
    let row_count = 300usize;
    let mut records = BTreeMap::new();
    for idx in 0..row_count {
        let key = format!("compat-{idx:04}");
        let mut vector = vec![0.05_f32; schema.dimension];
        vector[idx % schema.dimension] = 1.0;
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (idx + 1) as u64,
                document: crate::model::Document {
                    key,
                    vector,
                    metadata: BTreeMap::from([("kind".into(), serde_json::json!(idx % 3))]),
                    text: None,
                },
            },
        );
    }

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options: s3v_index::HierarchicalTrainingOptions {
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 64,
                colocated_max_bytes: None,
                ..s3v_index::HierarchicalTrainingOptions::default()
            },
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let cp_obj = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: row_count as u64,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("checkpoint");

    let cp_raw: Checkpoint = decode(&store.get(&cp_obj).await.unwrap()).unwrap();
    let dir = cp_raw.hierarchical_ivf.as_ref().unwrap();
    let part_prefix = hierarchical_ivf::partition_prefix(&dir.l1_partitions[0]).unwrap();
    let raw_part_bytes = store.get(&dir.l1_partitions[0]).await.unwrap();
    let valid_part: hierarchical_ivf::L1PartitionDir = decode(&raw_part_bytes).unwrap();
    assert!(valid_part.posting_filters.is_some());
    assert!(!valid_part.clusters[0].rerank_range_descriptors.is_empty());

    // 1. Legacy JSON without `posting_filters` or `rerank_range_descriptors` deserializes,
    //    validates, and queries cleanly.
    let mut legacy_json: serde_json::Value = serde_json::from_slice(&raw_part_bytes).unwrap();
    legacy_json
        .as_object_mut()
        .unwrap()
        .remove("posting_filters");
    for cluster in legacy_json["clusters"].as_array_mut().unwrap() {
        cluster
            .as_object_mut()
            .unwrap()
            .remove("rerank_range_descriptors");
    }
    let legacy_bytes = serde_json::to_vec(&legacy_json).unwrap();
    let legacy_part: hierarchical_ivf::L1PartitionDir = decode(&legacy_bytes).unwrap();
    assert!(legacy_part.posting_filters.is_none());
    assert!(legacy_part.clusters[0].rerank_range_descriptors.is_empty());
    let mut legacy_dir = dir.clone();
    legacy_dir.l1_partition_leaf_counts.clear();
    hierarchical_ivf::validate_l1_partition(&legacy_part, part_prefix, &schema, &legacy_dir, 0)
        .unwrap();
    // Tampered persisted leaf count fails closed with Error::Corrupt.
    assert!(matches!(
        hierarchical_ivf::validate_l1_partition(&legacy_part, part_prefix, &schema, dir, 0),
        Err(Error::Corrupt(_))
    ));

    // 2. Tampered rerank_range_descriptors fail closed with Error::Corrupt.
    let orig_desc = valid_part.clusters[0].rerank_range_descriptors[0]
        .as_ref()
        .unwrap();
    let mut bad_encoded = valid_part.clone();
    bad_encoded.clusters[0].rerank_range_descriptors[0] = Some(
        s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            orig_desc.encoded_bytes() + 1,
            orig_desc.plaintext_bytes(),
            orig_desc.object_sha256(),
            orig_desc.header_bytes(),
        )
        .unwrap(),
    );
    assert!(matches!(
        hierarchical_ivf::validate_l1_partition(&bad_encoded, part_prefix, &schema, dir, 0),
        Err(Error::Corrupt(_))
    ));

    let mut bad_sha = valid_part.clone();
    let mut flipped_sha = orig_desc.object_sha256();
    flipped_sha[0] ^= 0xff;
    bad_sha.clusters[0].rerank_range_descriptors[0] = Some(
        s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            orig_desc.encoded_bytes(),
            orig_desc.plaintext_bytes(),
            flipped_sha,
            orig_desc.header_bytes(),
        )
        .unwrap(),
    );
    assert!(matches!(
        hierarchical_ivf::validate_l1_partition(&bad_sha, part_prefix, &schema, dir, 0),
        Err(Error::Corrupt(_))
    ));

    let mut bad_plaintext = valid_part.clone();
    bad_plaintext.clusters[0].rerank_range_descriptors[0] = Some(
        s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            orig_desc.encoded_bytes(),
            orig_desc.plaintext_bytes() + 1,
            orig_desc.object_sha256(),
            orig_desc.header_bytes(),
        )
        .unwrap(),
    );
    assert!(matches!(
        hierarchical_ivf::validate_l1_partition(&bad_plaintext, part_prefix, &schema, dir, 0),
        Err(Error::Corrupt(_))
    ));

    let mut bad_len = valid_part.clone();
    bad_len.clusters[0].rerank_range_descriptors.push(None);
    assert!(matches!(
        hierarchical_ivf::validate_l1_partition(&bad_len, part_prefix, &schema, dir, 0),
        Err(Error::Corrupt(_))
    ));

    // 3. Corrupt posting_filters layout_sha256 or corrupted payload fails closed in load_posting_filters.
    let manifest_ref = ManifestRef {
        format_version: TREE_MANIFEST_VERSION,
        generation: 1,
        indexed_through: row_count as u64,
        object: cp_obj.clone(),
    };
    let query_store = crate::storage::query::RootQueryStore::new(&store);
    let view = protected_view::RootCheckpointFactory::default()
        .open_view(&query_store, &id, &schema, &manifest_ref)
        .await
        .unwrap();
    let l1_loaded = view
        .load_hierarchical_l1_partition(&query_store, 0)
        .await
        .unwrap();
    let pf_loaded = view
        .load_posting_filters(&query_store, &l1_loaded)
        .await
        .unwrap()
        .expect("valid posting filter index loads");
    assert_eq!(pf_loaded.row_count(), row_count as u32);

    let mut tampered_part = (*l1_loaded).clone();
    tampered_part
        .posting_filters
        .as_mut()
        .unwrap()
        .layout_sha256[0] ^= 0xff;
    assert!(matches!(
        view.load_posting_filters(&query_store, &tampered_part)
            .await,
        Err(s3v_query::QueryError::Corrupt(_))
    ));

    let alt_store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let mut bad_payload_part = (*l1_loaded).clone();
    let bad_pf_key = format!("{part_prefix}/l1-filters/0");
    let bad_pf_obj = alt_store
        .put(
            &bad_pf_key,
            Bytes::from_static(b"NOT_A_VALID_POSTING_FILTER"),
        )
        .await
        .unwrap();
    let bad_pf = bad_payload_part.posting_filters.as_mut().unwrap();
    bad_pf.object = bad_pf_obj;
    bad_pf.plaintext_bytes = 26;
    let alt_query_store = crate::storage::query::RootQueryStore::new(&alt_store);
    assert!(matches!(
        view.load_posting_filters(&alt_query_store, &bad_payload_part)
            .await,
        Err(s3v_query::QueryError::Corrupt(_))
    ));

    // 4. finalize_l1_partition_dir enforces 128 KiB descriptor budget and drops descriptors before
    //    filter_hints while never dropping posting_filters.
    let big_header = Bytes::from(vec![0x5a_u8; 4096]);
    let big_desc = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        100_000, 90_000, [0x11; 32], big_header,
    )
    .unwrap();
    let pf_orig = valid_part.posting_filters.clone().unwrap();
    let mut budgeted_clusters = Vec::new();
    for i in 0..40usize {
        let mut c = valid_part.clusters[0].clone();
        c.rerank_range_descriptors = vec![Some(big_desc.clone())];
        c.pages[0].key = format!("{part_prefix}/l1-postings/0/{i}/0");
        c.rerank_pages[0].key = format!("{part_prefix}/l1-rerank/0/{i}/0");
        budgeted_clusters.push(c);
    }
    let finalized_budget = hierarchical_ivf::finalize_l1_partition_dir(
        0,
        valid_part.l1_centers.clone(),
        budgeted_clusters,
        Some(pf_orig.clone()),
    )
    .unwrap();
    let decoded_budget: hierarchical_ivf::L1PartitionDir = decode(&finalized_budget).unwrap();
    assert_eq!(decoded_budget.posting_filters.as_ref(), Some(&pf_orig));
    let kept_count = decoded_budget
        .clusters
        .iter()
        .filter(|c| c.rerank_range_descriptors.iter().any(Option::is_some))
        .count();
    let kept_est_bytes: usize = decoded_budget
        .clusters
        .iter()
        .flat_map(|c| c.rerank_range_descriptors.iter().flatten())
        .map(s3v_format::EnvelopeRangeDescriptor::estimated_json_bytes)
        .sum();
    assert!(kept_count > 0 && kept_count < 40);
    assert!(kept_est_bytes <= hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES);
    assert!(
        decoded_budget
            .clusters
            .iter()
            .skip(kept_count)
            .all(|c| c.rerank_range_descriptors.is_empty()),
        "trimmed clusters must collapse all-None descriptors to empty Vec"
    );

    // Build a directory > 1 MiB where dropping descriptors brings it under 1 MiB while keeping filter_hints.
    let large_hints = s3v_index::centroid_blocks::ClusterFilterHints {
        row_count: 100,
        fields: (0..40)
            .map(|field_idx| {
                (
                    format!("hint_field_{field_idx:02}_{}", "h".repeat(160)),
                    s3v_index::centroid_blocks::ClusterFieldHint::default(),
                )
            })
            .collect(),
        fields_truncated: false,
    };
    let mut priority_clusters = Vec::new();
    for i in 0..102usize {
        let mut c = valid_part.clusters[0].clone();
        c.filter_hints = Some(large_hints.clone());
        c.rerank_range_descriptors = if i < 20 {
            vec![Some(big_desc.clone())]
        } else {
            Vec::new()
        };
        priority_clusters.push(c);
    }
    let full_probe_bytes = serde_json::to_vec(&hierarchical_ivf::L1PartitionDir {
        l0: 0,
        l1_centers: valid_part.l1_centers.clone(),
        clusters: priority_clusters.clone(),
        posting_filters: Some(pf_orig.clone()),
    })
    .unwrap();
    let no_desc_probe = serde_json::to_vec(&hierarchical_ivf::L1PartitionDir {
        l0: 0,
        l1_centers: valid_part.l1_centers.clone(),
        clusters: priority_clusters
            .iter()
            .cloned()
            .map(|mut c| {
                c.rerank_range_descriptors.clear();
                c
            })
            .collect(),
        posting_filters: Some(pf_orig.clone()),
    })
    .unwrap();
    assert!(full_probe_bytes.len() > MAX_BATCH_BYTES);
    assert!(no_desc_probe.len() <= MAX_BATCH_BYTES);
    let finalized_priority = hierarchical_ivf::finalize_l1_partition_dir(
        0,
        valid_part.l1_centers.clone(),
        priority_clusters.clone(),
        Some(pf_orig.clone()),
    )
    .unwrap();
    assert!(finalized_priority.len() <= MAX_BATCH_BYTES);
    let decoded_priority: hierarchical_ivf::L1PartitionDir = decode(&finalized_priority).unwrap();
    assert_eq!(decoded_priority.posting_filters.as_ref(), Some(&pf_orig));
    assert!(
        decoded_priority
            .clusters
            .iter()
            .all(|c| c.rerank_range_descriptors.is_empty()),
        "descriptors must be dropped first under 1 MiB pressure"
    );
    assert!(
        decoded_priority
            .clusters
            .iter()
            .all(|c| c.filter_hints.is_some()),
        "filter_hints must be retained when dropping descriptors fits within 1 MiB"
    );

    // When even without descriptors the directory exceeds 1 MiB, filter_hints are dropped next
    // while committed posting_filters are still preserved.
    let mut larger_clusters = priority_clusters;
    for _ in 0..18 {
        let mut c = valid_part.clusters[0].clone();
        c.filter_hints = Some(large_hints.clone());
        larger_clusters.push(c);
    }
    let finalized_hints_dropped = hierarchical_ivf::finalize_l1_partition_dir(
        0,
        valid_part.l1_centers.clone(),
        larger_clusters,
        Some(pf_orig.clone()),
    )
    .unwrap();
    assert!(finalized_hints_dropped.len() <= MAX_BATCH_BYTES);
    let decoded_hints_dropped: hierarchical_ivf::L1PartitionDir =
        decode(&finalized_hints_dropped).unwrap();
    assert_eq!(
        decoded_hints_dropped.posting_filters.as_ref(),
        Some(&pf_orig),
        "committed posting_filters ref must never be dropped"
    );
    assert!(
        decoded_hints_dropped
            .clusters
            .iter()
            .all(|c| c.rerank_range_descriptors.is_empty() && c.filter_hints.is_none())
    );

    // 5. Conflicting duplicate reference identity fails closed in collect_all_references.
    let mut conflict_dir = dir.clone();
    let mut bad_l0_center = dir.l0_centers[0].clone();
    bad_l0_center.bytes += 1;
    conflict_dir.l0_centers.push(bad_l0_center);
    assert!(matches!(
        hierarchical_ivf::collect_all_references(&store, part_prefix, &schema, &conflict_dir).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn delta_checkpoints_preserve_reused_posting_filter_sidecars_across_multiple_deltas() {
    use crate::{metrics::Metrics, model::ManifestRef};
    use s3v_filter::Filter;
    use std::sync::Arc;

    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant-delta-pf".into(),
        index: "idx-delta-pf".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: crate::model::Metric::Euclidean,
    };

    let mut records = BTreeMap::new();
    let mut seq = 0u64;
    for group in 0..2usize {
        for idx in 0..80usize {
            seq += 1;
            let key = format!("dpf-g{group}-{idx:03}");
            let mut vector = vec![0.0_f32; schema.dimension];
            vector[group * 2] = 10.0 + (idx as f32) * 0.01;
            vector[group * 2 + 1] = ((idx % 7) as f32) * 0.1;
            let tag = if idx % 5 == 0 { "hot" } else { "cold" };
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector,
                        metadata: BTreeMap::from([
                            ("group".into(), serde_json::json!(group)),
                            ("tag".into(), serde_json::json!(tag)),
                            ("rank".into(), serde_json::json!(idx as i64)),
                        ]),
                        text: None,
                    },
                },
            );
        }
    }
    let base_cursor = seq;

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let build_cfg = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options: s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 512,
                l0_clusters: 2,
                l1_per_l0: 2,
                samples_per_centroid: 64,
                colocated_max_bytes: None,
                ..s3v_index::HierarchicalTrainingOptions::default()
            },
            spill_dir: None,
            max_l1_delta_segments: 4,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let base_manifest_obj = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: base_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(build_cfg()),
        true,
    )
    .await
    .unwrap()
    .expect("base hierarchical checkpoint");

    let base_cp: Checkpoint = decode(&store.get(&base_manifest_obj).await.unwrap()).unwrap();
    let base_dir = base_cp.hierarchical_ivf.as_ref().unwrap();
    assert!(
        base_dir.l1_partition_watermarks.is_empty(),
        "initial full build should have empty l1_partition_watermarks"
    );
    for l0 in 0..base_dir.l0_count {
        let part: hierarchical_ivf::L1PartitionDir =
            decode(&store.get(&base_dir.l1_partitions[l0]).await.unwrap()).unwrap();
        assert!(
            part.posting_filters.is_some(),
            "base L0 partition {l0} must carry posting_filters"
        );
    }

    // Delta 1: delete a hot base doc, demote a hot base doc to cold, promote a cold base doc to hot,
    // and insert a brand new hot doc.
    let mut delta1_changed = BTreeSet::new();
    let mut delta1_upserts = BTreeMap::new();

    let deleted_key_1 = "dpf-g0-000".to_string();
    records.remove(&deleted_key_1);
    delta1_changed.insert(deleted_key_1);

    seq += 1;
    let demoted_key = "dpf-g0-005".to_string();
    let mut demoted_doc = records[&demoted_key].clone();
    demoted_doc.sequence = seq;
    demoted_doc
        .document
        .metadata
        .insert("tag".into(), serde_json::json!("cold"));
    records.insert(demoted_key.clone(), demoted_doc.clone());
    delta1_changed.insert(demoted_key.clone());
    delta1_upserts.insert(demoted_key, demoted_doc);

    seq += 1;
    let promoted_key = "dpf-g1-001".to_string();
    let mut promoted_doc = records[&promoted_key].clone();
    promoted_doc.sequence = seq;
    promoted_doc
        .document
        .metadata
        .insert("tag".into(), serde_json::json!("hot"));
    records.insert(promoted_key.clone(), promoted_doc.clone());
    delta1_changed.insert(promoted_key.clone());
    delta1_upserts.insert(promoted_key, promoted_doc);

    seq += 1;
    let inserted_key_1 = "dpf-delta1-new".to_string();
    let inserted_doc_1 = VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: inserted_key_1.clone(),
            vector: vec![10.02, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::from([
                ("group".into(), serde_json::json!(0)),
                ("tag".into(), serde_json::json!("hot")),
                ("rank".into(), serde_json::json!(999)),
            ]),
            text: None,
        },
    };
    records.insert(inserted_key_1.clone(), inserted_doc_1.clone());
    delta1_changed.insert(inserted_key_1.clone());
    delta1_upserts.insert(inserted_key_1, inserted_doc_1);

    let delta1_cursor = seq;
    let delta1_manifest_obj = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: delta1_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: crate::model::FORMAT_VERSION,
                generation: 1,
                indexed_through: base_cursor,
                object: base_manifest_obj.clone(),
            }),
            wal: vec![],
        },
        &delta1_changed,
        delta1_upserts,
        &budget,
        Some(build_cfg()),
        true,
    )
    .await
    .unwrap()
    .expect("delta 1 checkpoint");

    let cp1: Checkpoint = decode(&store.get(&delta1_manifest_obj).await.unwrap()).unwrap();
    let deltas1 = cp1.delta_segments.as_ref().expect("delta 1 segments");
    assert_eq!(deltas1.len(), 1);
    assert_eq!(deltas1[0].base_through, base_cursor);
    assert!(
        cp1.hierarchical_ivf
            .as_ref()
            .unwrap()
            .l1_partition_watermarks
            .is_empty()
    );

    let filter_hot = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("hot"),
    };
    let query_vec = vec![10.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // Cold and warm selective queries on delta 1 must match exact ground truth with zero Corrupt errors.
    let expected_d1 = exact_filtered_keys(&records, &filter_hot);
    let metrics_d1 = Arc::new(Metrics::default());
    let shared_cache_d1 =
        crate::query::snapshot::SnapshotCache::new(64 * 1024 * 1024, metrics_d1.clone());
    let wal_budget_d1 =
        crate::query::snapshot::decoded_wal_batch_budget(16 * 1024 * 1024, metrics_d1.clone())
            .unwrap();
    let workspace_d1 =
        crate::query::snapshot::compact_workspace_budget(16 * 1024 * 1024, metrics_d1).unwrap();
    for pass in ["cold", "warm"] {
        let snapshot = crate::model::Snapshot {
            cursor: delta1_cursor,
            schema: schema.clone(),
            wal_floor: delta1_cursor,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: crate::model::FORMAT_VERSION,
                generation: 2,
                indexed_through: delta1_cursor,
                object: delta1_manifest_obj.clone(),
            }),
            wal: vec![],
        };
        let (hits, _) = s3v_query::snapshot::with_hierarchical_l0_probes(4, async {
            crate::query::snapshot::search_centroid_snapshot(
                &store,
                &id,
                snapshot,
                &shared_cache_d1,
                &wal_budget_d1,
                Arc::new(tokio::sync::Semaphore::new(4)),
                &workspace_d1,
                Some(512),
                crate::query::CentroidQuery {
                    vector: &query_vec,
                    top_k: expected_d1.len().max(64),
                    probes: 32,
                    filter: Some(&filter_hot),
                },
            )
            .await
        })
        .await
        .unwrap_or_else(|err| panic!("delta 1 {pass} filtered query failed: {err:?}"))
        .expect("hierarchical search route");
        let got: BTreeSet<String> = hits.into_iter().map(|h| h.key).collect();
        assert_eq!(got, expected_d1, "delta 1 {pass} parity mismatch");
    }

    // Delta 2: delete another base doc in L0=1, update metadata on another, insert another matching doc.
    let mut delta2_changed = BTreeSet::new();
    let mut delta2_upserts = BTreeMap::new();

    let deleted_key_2 = "dpf-g1-005".to_string();
    records.remove(&deleted_key_2);
    delta2_changed.insert(deleted_key_2);

    seq += 1;
    let promoted_key_2 = "dpf-g0-003".to_string();
    let mut promoted_doc_2 = records[&promoted_key_2].clone();
    promoted_doc_2.sequence = seq;
    promoted_doc_2
        .document
        .metadata
        .insert("tag".into(), serde_json::json!("hot"));
    records.insert(promoted_key_2.clone(), promoted_doc_2.clone());
    delta2_changed.insert(promoted_key_2.clone());
    delta2_upserts.insert(promoted_key_2, promoted_doc_2);

    seq += 1;
    let inserted_key_2 = "dpf-delta2-new".to_string();
    let inserted_doc_2 = VersionedDocument {
        sequence: seq,
        document: crate::model::Document {
            key: inserted_key_2.clone(),
            vector: vec![0.0, 0.0, 10.03, 0.05, 0.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::from([
                ("group".into(), serde_json::json!(1)),
                ("tag".into(), serde_json::json!("hot")),
                ("rank".into(), serde_json::json!(1000)),
            ]),
            text: None,
        },
    };
    records.insert(inserted_key_2.clone(), inserted_doc_2.clone());
    delta2_changed.insert(inserted_key_2.clone());
    delta2_upserts.insert(inserted_key_2, inserted_doc_2);

    let delta2_cursor = seq;
    let delta2_manifest_obj = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: delta2_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: crate::model::FORMAT_VERSION,
                generation: 2,
                indexed_through: delta1_cursor,
                object: delta1_manifest_obj.clone(),
            }),
            wal: vec![],
        },
        &delta2_changed,
        delta2_upserts,
        &budget,
        Some(build_cfg()),
        true,
    )
    .await
    .unwrap()
    .expect("delta 2 checkpoint");

    let cp2: Checkpoint = decode(&store.get(&delta2_manifest_obj).await.unwrap()).unwrap();
    let deltas2 = cp2.delta_segments.as_ref().expect("delta 2 segments");
    assert_eq!(deltas2.len(), 2);
    assert_eq!(deltas2[0].base_through, base_cursor);
    assert_eq!(cp2.indexed_through, delta2_cursor);

    let filter_group1_hot = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "group".into(),
                value: serde_json::json!(1),
            },
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("hot"),
            },
        ],
    };

    let metrics_d2 = Arc::new(Metrics::default());
    let shared_cache_d2 =
        crate::query::snapshot::SnapshotCache::new(64 * 1024 * 1024, metrics_d2.clone());
    let wal_budget_d2 =
        crate::query::snapshot::decoded_wal_batch_budget(16 * 1024 * 1024, metrics_d2.clone())
            .unwrap();
    let workspace_d2 =
        crate::query::snapshot::compact_workspace_budget(16 * 1024 * 1024, metrics_d2).unwrap();

    for (label, filter) in [
        ("tag=hot", &filter_hot),
        ("group=1&tag=hot", &filter_group1_hot),
    ] {
        let expected = exact_filtered_keys(&records, filter);
        for pass in ["cold", "warm"] {
            let snapshot = crate::model::Snapshot {
                cursor: delta2_cursor,
                schema: schema.clone(),
                wal_floor: delta2_cursor,
                slot_cut: None,
                manifest: Some(ManifestRef {
                    format_version: crate::model::FORMAT_VERSION,
                    generation: 3,
                    indexed_through: delta2_cursor,
                    object: delta2_manifest_obj.clone(),
                }),
                wal: vec![],
            };
            let (hits, _) = s3v_query::snapshot::with_hierarchical_l0_probes(4, async {
                crate::query::snapshot::search_centroid_snapshot(
                    &store,
                    &id,
                    snapshot,
                    &shared_cache_d2,
                    &wal_budget_d2,
                    Arc::new(tokio::sync::Semaphore::new(4)),
                    &workspace_d2,
                    Some(512),
                    crate::query::CentroidQuery {
                        vector: &query_vec,
                        top_k: expected.len().max(64),
                        probes: 32,
                        filter: Some(filter),
                    },
                )
                .await
            })
            .await
            .unwrap_or_else(|err| panic!("delta 2 {label} {pass} query failed: {err:?}"))
            .expect("hierarchical search route");
            let got: BTreeSet<String> = hits.into_iter().map(|h| h.key).collect();
            assert_eq!(got, expected, "delta 2 {label} {pass} parity mismatch");
        }
    }
}

#[tokio::test]
async fn incremental_hierarchical_l1_update_enforces_total_leaf_page_limit_including_reused_partitions()
 {
    use crate::metrics::Metrics;
    use std::sync::Arc;

    assert_eq!(
        s3v_format::layout::MAX_HIERARCHICAL_TOTAL_PAGES,
        s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES
    );

    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let id = IndexId {
        tenant: "tenant-inc-limit".into(),
        index: "idx-inc-limit".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 8,
        metric: crate::model::Metric::Euclidean,
    };

    let mut records = BTreeMap::new();
    let mut seq = 0u64;
    for group in 0..4usize {
        for idx in 0..32usize {
            seq += 1;
            let key = format!("lim-g{group}-{idx:03}");
            let mut vector = vec![0.0_f32; schema.dimension];
            vector[group * 2] = 20.0 + (idx as f32) * 0.01;
            vector[group * 2 + 1] = ((idx % 4) as f32) * 0.1;
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector,
                        metadata: BTreeMap::from([("group".into(), serde_json::json!(group))]),
                        text: None,
                    },
                },
            );
        }
    }
    let base_cursor = seq;

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options: s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 512,
                l0_clusters: 4,
                l1_per_l0: 1,
                samples_per_centroid: 64,
                colocated_max_bytes: None,
                ..s3v_index::HierarchicalTrainingOptions::default()
            },
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let base_manifest_obj = save_vector_checkpoint_with_options(
        &store,
        &id,
        &crate::model::Snapshot {
            cursor: base_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("base checkpoint");

    let base_cp: Checkpoint = decode(&store.get(&base_manifest_obj).await.unwrap()).unwrap();
    let mut base_dir = base_cp.hierarchical_ivf.unwrap();
    assert_eq!(base_dir.l0_count, 4);

    // Pick a single L0 partition to mutate and convert one reused partition into a legacy
    // partition (without posting_filters) so reused partitions are mixed legacy + sidecar.
    let l0_centers = base_dir
        .hydrate_l0_centers(&store, schema.dimension)
        .await
        .unwrap();
    let target_doc = records["lim-g0-000"].clone();
    let target_l0 =
        s3v_index::rank_centers(schema.metric, &l0_centers, &target_doc.document.vector, 1)[0];
    let legacy_reused_l0 = (target_l0 + 1) % base_dir.l0_count;
    let legacy_ref = &base_dir.l1_partitions[legacy_reused_l0];
    let mut legacy_part: hierarchical_ivf::L1PartitionDir =
        decode(&store.get(legacy_ref).await.unwrap()).unwrap();
    assert!(legacy_part.posting_filters.is_some());
    let with_pf_count = hierarchical_ivf::l1_partition_leaf_page_count(&legacy_part).unwrap();
    legacy_part.posting_filters = None;
    let without_pf_count = hierarchical_ivf::l1_partition_leaf_page_count(&legacy_part).unwrap();
    assert_eq!(
        with_pf_count,
        without_pf_count + 1,
        "posting_filters sidecar must count as exactly 1 physical leaf page"
    );

    // Verify colocated clusters count once rather than double-counting rerank_pages.
    let mut colocated_probe = legacy_part.clone();
    colocated_probe.clusters[0].colocated_rerank = true;
    colocated_probe.clusters[0].rerank_pages = colocated_probe.clusters[0].pages.clone();
    let expected_delta = legacy_part.clusters[0].rerank_pages.len();
    assert_eq!(
        hierarchical_ivf::l1_partition_leaf_page_count(&colocated_probe).unwrap() + expected_delta,
        without_pf_count
    );

    // Partition validation requires cluster page keys to share `partition_prefix(l1_partitions[l0])`,
    // so overwrite the legacy partition dir in a fresh in-memory store with the same prefix.
    let mem_mixed = Arc::new(object_store::memory::InMemory::new());
    let mixed_store = crate::storage::ObjectStoreBlob::new(mem_mixed.clone());
    // Re-populate mixed_store with all base objects, replacing legacy_reused_l0's dir with legacy_part.
    let base_refs = hierarchical_ivf::collect_all_references(
        &store,
        hierarchical_ivf::partition_prefix(&base_dir.l1_partitions[0]).unwrap(),
        &schema,
        &base_dir,
    )
    .await
    .unwrap();
    for obj in &base_refs {
        if obj.key == legacy_ref.key {
            continue;
        }
        let bytes = store.get(obj).await.unwrap();
        let _ = mixed_store.put(&obj.key, bytes).await.unwrap();
    }
    let legacy_dir_bytes = Bytes::from(serde_json::to_vec(&legacy_part).unwrap());
    let new_legacy_ref = mixed_store
        .put(&legacy_ref.key, legacy_dir_bytes)
        .await
        .unwrap();
    base_dir.l1_partitions[legacy_reused_l0] = new_legacy_ref;
    // Also test legacy directory without persisted l1_partition_leaf_counts AND modern directory
    // with persisted l1_partition_leaf_counts.
    let mut legacy_base_dir = base_dir.clone();
    legacy_base_dir.l1_partition_leaf_counts.clear();
    base_dir.l1_partition_leaf_counts[legacy_reused_l0] = without_pf_count as u32;

    let mut reused_leaf_pages = 0usize;
    for l0 in 0..base_dir.l0_count {
        if l0 == target_l0 {
            continue;
        }
        let part: hierarchical_ivf::L1PartitionDir =
            decode(&mixed_store.get(&base_dir.l1_partitions[l0]).await.unwrap()).unwrap();
        reused_leaf_pages += hierarchical_ivf::l1_partition_leaf_page_count(&part).unwrap();
    }
    assert!(reused_leaf_pages > 0);

    let mut updated_doc = target_doc.clone();
    updated_doc.sequence = base_cursor + 1;
    updated_doc
        .document
        .metadata
        .insert("group".into(), serde_json::json!(99));
    let old_vectors =
        BTreeMap::from([(target_doc.document.key.clone(), target_doc.document.vector)]);
    let new_docs = BTreeMap::from([(updated_doc.document.key.clone(), updated_doc)]);
    let cpu = Arc::new(tokio::sync::Semaphore::new(2));

    // Measure exact total leaf pages (reused mixed legacy+sidecar + rewritten target_l0).
    let probe_prefix = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let hierarchical_ivf::IncrementalL1Outcome::Applied(probe_boxed) =
        hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
            &mixed_store,
            &id,
            &schema,
            base_cursor + 1,
            base_cursor,
            &probe_prefix,
            &base_dir,
            cpu.clone(),
            old_vectors.clone(),
            new_docs.clone(),
            s3v_format::layout::MAX_HIERARCHICAL_TOTAL_PAGES,
        )
        .await
        .unwrap()
    else {
        panic!("incremental update must succeed under default limit");
    };
    let (probe_dir, _) = *probe_boxed;

    let mut expected_total_leaf_pages = 0usize;
    for l0 in 0..probe_dir.l0_count {
        let part: hierarchical_ivf::L1PartitionDir =
            decode(&mixed_store.get(&probe_dir.l1_partitions[l0]).await.unwrap()).unwrap();
        expected_total_leaf_pages += hierarchical_ivf::l1_partition_leaf_page_count(&part).unwrap();
    }
    assert!(expected_total_leaf_pages > reused_leaf_pages);

    // 1. At exact limit (== expected_total_leaf_pages): succeeds for both modern (persisted counts)
    //    and legacy (empty l1_partition_leaf_counts) directories.
    for (mode, dir_input) in [("modern", &base_dir), ("legacy", &legacy_base_dir)] {
        let exact_prefix = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{}",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4()
        );
        let exact_res = hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
            &mixed_store,
            &id,
            &schema,
            base_cursor + 1,
            base_cursor,
            &exact_prefix,
            dir_input,
            cpu.clone(),
            old_vectors.clone(),
            new_docs.clone(),
            expected_total_leaf_pages,
        )
        .await
        .unwrap();
        let hierarchical_ivf::IncrementalL1Outcome::Applied(exact_boxed) = exact_res else {
            panic!("{mode}: incremental update at exact total leaf page limit must succeed");
        };
        let (exact_dir, _) = *exact_boxed;
        assert_eq!(exact_dir.l1_partition_leaf_counts.len(), base_dir.l0_count);
        assert_eq!(
            exact_dir
                .l1_partition_leaf_counts
                .iter()
                .map(|&c| c as usize)
                .sum::<usize>(),
            expected_total_leaf_pages,
            "{mode}: persisted leaf counts must sum to exact total leaf pages"
        );

        // 2. One page over limit (limit == expected_total_leaf_pages - 1): fails closed with
        //    Capacity before publishing the rewritten L1 directory.
        let over_prefix = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{}",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4()
        );
        let over_res = hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
            &mixed_store,
            &id,
            &schema,
            base_cursor + 1,
            base_cursor,
            &over_prefix,
            dir_input,
            cpu.clone(),
            old_vectors.clone(),
            new_docs.clone(),
            expected_total_leaf_pages - 1,
        )
        .await;
        assert!(
            matches!(over_res, Err(Error::Capacity(_))),
            "{mode}: expected Error::Capacity when total leaf pages exceed limit by 1"
        );
        let unpublished_dir_path =
            object_store::path::Path::from(format!("{over_prefix}/l1-dir/{target_l0}"));
        assert!(
            object_store::ObjectStoreExt::head(mem_mixed.as_ref(), &unpublished_dir_path)
                .await
                .is_err(),
            "{mode}: rejected incremental update must not publish rewritten L1 directory"
        );

        // 3. Reused partitions alone exceeding limit also fails closed immediately with Capacity.
        let reused_over_prefix = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{}",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4()
        );
        let reused_over_res = hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
            &mixed_store,
            &id,
            &schema,
            base_cursor + 1,
            base_cursor,
            &reused_over_prefix,
            dir_input,
            cpu.clone(),
            old_vectors.clone(),
            new_docs.clone(),
            reused_leaf_pages - 1,
        )
        .await;
        assert!(
            matches!(reused_over_res, Err(Error::Capacity(_))),
            "{mode}: expected Error::Capacity when reused leaf pages alone exceed limit"
        );
    }
}

#[test]
fn finalize_l1_partition_dir_enforces_exact_serialized_json_descriptor_budget() {
    let prefix = "v1/tenants/t/indexes/i/checkpoints/00000000-0000-4000-8000-000000000001";
    let dummy_sha = "a".repeat(64);
    let l1_centers = vec![ObjectRef {
        key: format!("{prefix}/l1-centers/0/0"),
        sha256: dummy_sha.clone(),
        bytes: 1024,
    }];
    let pf_ref = s3v_format::PostingFilterRef {
        object: ObjectRef {
            key: format!("{prefix}/l1-filters/0"),
            sha256: dummy_sha.clone(),
            bytes: 2048,
        },
        plaintext_bytes: 1024,
        row_count: 100,
        layout_sha256: [0x33; 32],
    };

    // Use 7-digit encoded/plaintext lengths and 200-byte header with interspersed None slots:
    // estimated_json_bytes() undercounts the fixed fields + array wrapper + null slots so
    // 256 descriptors fit under the old estimator while actual serialized JSON exceeds 128 KiB.
    let desc = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        1_000_000,
        999_999,
        [0x44; 32],
        Bytes::from(vec![0xAB_u8; 200]),
    )
    .unwrap();
    let per_desc_est = desc.estimated_json_bytes();
    let cluster_count = hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES / per_desc_est;
    assert!(
        cluster_count * per_desc_est <= hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES,
        "input must pass the legacy per-descriptor estimate"
    );

    let mut clusters = Vec::with_capacity(cluster_count);
    for c_idx in 0..cluster_count {
        let mut rerank_pages = Vec::new();
        for slot in 0..4usize {
            rerank_pages.push(ObjectRef {
                key: format!("{prefix}/l1-rerank/0/{c_idx}/{slot}"),
                sha256: dummy_sha.clone(),
                bytes: 1_000_000,
            });
        }
        clusters.push(centroid_blocks::Cluster {
            center: Vec::new(),
            pages: vec![ObjectRef {
                key: format!("{prefix}/l1-postings/0/{c_idx}/0"),
                sha256: dummy_sha.clone(),
                bytes: 4096,
            }],
            encoding: Some(CompactEncoding::ExRaBitQ4),
            rerank_pages,
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: vec![0],
            rerank_range_descriptors: vec![None, Some(desc.clone()), None, None],
        });
    }

    // Confirm untrimmed actual serialized delta strictly exceeds 128 KiB.
    let untrimmed_with = serde_json::to_vec(&hierarchical_ivf::L1PartitionDir {
        l0: 0,
        l1_centers: l1_centers.clone(),
        clusters: clusters.clone(),
        posting_filters: Some(pf_ref.clone()),
    })
    .unwrap();
    let untrimmed_without = serde_json::to_vec(&hierarchical_ivf::L1PartitionDir {
        l0: 0,
        l1_centers: l1_centers.clone(),
        clusters: clusters
            .iter()
            .cloned()
            .map(|mut c| {
                c.rerank_range_descriptors.clear();
                c
            })
            .collect(),
        posting_filters: Some(pf_ref.clone()),
    })
    .unwrap();
    assert!(
        untrimmed_with.len() - untrimmed_without.len()
            > hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES,
        "untrimmed directory must exceed 128 KiB actual serialized JSON descriptor delta"
    );

    let finalized =
        hierarchical_ivf::finalize_l1_partition_dir(0, l1_centers, clusters, Some(pf_ref.clone()))
            .unwrap();
    let decoded: hierarchical_ivf::L1PartitionDir = decode(&finalized).unwrap();
    assert_eq!(decoded.posting_filters.as_ref(), Some(&pf_ref));

    let mut stripped = decoded.clone();
    for c in &mut stripped.clusters {
        c.rerank_range_descriptors.clear();
    }
    let without_desc = serde_json::to_vec(&stripped).unwrap();
    let actual_descriptor_json_bytes = finalized.len() - without_desc.len();
    assert!(
        actual_descriptor_json_bytes <= hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES,
        "exact serialized descriptor JSON overhead ({actual_descriptor_json_bytes}) exceeded budget ({})",
        hierarchical_ivf::MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES
    );

    let kept_desc_count: usize = decoded
        .clusters
        .iter()
        .flat_map(|c| c.rerank_range_descriptors.iter().flatten())
        .count();
    assert!(
        kept_desc_count > 0 && kept_desc_count < cluster_count,
        "expected partial trimming under exact serialized budget (kept={kept_desc_count}, total={cluster_count})"
    );
    assert!(
        decoded
            .clusters
            .iter()
            .skip(kept_desc_count)
            .all(|c| c.rerank_range_descriptors.is_empty()),
        "trimmed clusters must collapse all-None descriptor arrays to empty Vec"
    );
}

struct StreamingL1DirTrackingStore {
    inner: std::sync::Arc<dyn BlobStore>,
    l1_dir_gets: std::sync::atomic::AtomicUsize,
    active_l1_dir_gets: std::sync::atomic::AtomicUsize,
    peak_active_l1_dir_gets: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl BlobStore for StreamingL1DirTrackingStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn put_with_range_descriptor(
        &self,
        key: &str,
        bytes: Bytes,
    ) -> Result<crate::storage::UploadedObject> {
        self.inner.put_with_range_descriptor(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        if reference.key.contains("/l1-dir/") {
            self.l1_dir_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let active = self
                .active_l1_dir_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak_active_l1_dir_gets
                .fetch_max(active, std::sync::atomic::Ordering::SeqCst);
            tokio::task::yield_now().await;
            let result = self.inner.get(reference).await;
            self.active_l1_dir_gets
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            result
        } else {
            self.inner.get(reference).await
        }
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.inner.get_plaintext_ranges(reference, ranges).await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: crate::storage::PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.inner
            .get_plaintext_ranges_with_descriptor(target, ranges)
            .await
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        self.inner.delete(id, reference).await
    }
}

#[tokio::test]
async fn legacy_incremental_update_streams_reused_directories_with_bounded_concurrency_and_early_exit()
 {
    use crate::metrics::Metrics;
    use std::sync::Arc;

    let id = IndexId {
        tenant: "t-stream".into(),
        index: "idx-stream".into(),
    };
    let schema = IndexSchema {
        version: crate::model::FORMAT_VERSION,
        dimension: 8,
        metric: crate::model::Metric::Cosine,
    };
    let base_store: Arc<dyn BlobStore> = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();

    let mut records = BTreeMap::new();
    let mut seq = 1u64;
    for group in 0..12usize {
        for item in 0..12usize {
            let mut vec = vec![0.05f32; schema.dimension];
            vec[group % schema.dimension] = 1.0 + (group as f32) * 0.25;
            vec[(group + 1) % schema.dimension] = 0.2 + (item as f32) * 0.01;
            let key = format!("st-g{group:02}-{item:03}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: crate::model::Document {
                        key,
                        vector: vec,
                        metadata: BTreeMap::from([("group".into(), serde_json::json!(group))]),
                        text: None,
                    },
                },
            );
            seq += 1;
        }
    }
    let base_cursor = seq - 1;

    let training_budget =
        BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options: s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 512,
                l0_clusters: 12,
                l1_per_l0: 1,
                samples_per_centroid: 64,
                colocated_max_bytes: None,
                ..s3v_index::HierarchicalTrainingOptions::default()
            },
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    let base_manifest_obj = save_vector_checkpoint_with_options(
        base_store.as_ref(),
        &id,
        &crate::model::Snapshot {
            cursor: base_cursor,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("base checkpoint");

    let base_cp: Checkpoint = decode(&base_store.get(&base_manifest_obj).await.unwrap()).unwrap();
    let mut legacy_dir = base_cp.hierarchical_ivf.unwrap();
    assert!(
        legacy_dir.l0_count >= 10,
        "expected at least 10 L0 partitions to exercise streaming early exit, got {}",
        legacy_dir.l0_count
    );
    legacy_dir.l1_partition_leaf_counts.clear();

    let target_doc = records["st-g00-000"].clone();
    let mut updated_doc = target_doc.clone();
    updated_doc.sequence = base_cursor + 1;
    updated_doc
        .document
        .metadata
        .insert("group".into(), serde_json::json!(999));
    let old_vectors =
        BTreeMap::from([(target_doc.document.key.clone(), target_doc.document.vector)]);
    let new_docs = BTreeMap::from([(updated_doc.document.key.clone(), updated_doc)]);
    let cpu = Arc::new(tokio::sync::Semaphore::new(2));

    let tracking = StreamingL1DirTrackingStore {
        inner: base_store.clone(),
        l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
        active_l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
        peak_active_l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
    };
    let reject_prefix = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let err = match hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
        &tracking,
        &id,
        &schema,
        base_cursor + 1,
        base_cursor,
        &reject_prefix,
        &legacy_dir,
        cpu.clone(),
        old_vectors.clone(),
        new_docs.clone(),
        2,
    )
    .await
    {
        Err(err) => err,
        Ok(_) => {
            panic!(
                "tight leaf-page cap must reject early while streaming legacy reused directories"
            )
        }
    };
    assert!(
        matches!(err, Error::Capacity(_)),
        "expected Error::Capacity, got {err:?}"
    );
    let early_gets = tracking
        .l1_dir_gets
        .load(std::sync::atomic::Ordering::SeqCst);
    let peak_active = tracking
        .peak_active_l1_dir_gets
        .load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        peak_active <= 4,
        "legacy reused directory streaming must bound concurrent GETs to <= 4, saw {peak_active}"
    );
    assert!(
        early_gets < legacy_dir.l0_count - 1,
        "legacy reused directory streaming must fail fast before downloading all {} reused dirs (fetched {early_gets})",
        legacy_dir.l0_count - 1
    );

    // Under a sufficient limit, streaming counts all reused partitions with bounded concurrency.
    let tracking_ok = StreamingL1DirTrackingStore {
        inner: base_store,
        l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
        active_l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
        peak_active_l1_dir_gets: std::sync::atomic::AtomicUsize::new(0),
    };
    let ok_prefix = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let hierarchical_ivf::IncrementalL1Outcome::Applied(updated_boxed) =
        hierarchical_ivf::apply_incremental_l1_updates_with_page_limit(
            &tracking_ok,
            &id,
            &schema,
            base_cursor + 1,
            base_cursor,
            &ok_prefix,
            &legacy_dir,
            cpu,
            old_vectors,
            new_docs,
            s3v_format::layout::MAX_HIERARCHICAL_TOTAL_PAGES,
        )
        .await
        .unwrap()
    else {
        panic!("incremental update must succeed under normal limit");
    };
    let (updated_dir, _) = *updated_boxed;
    assert_eq!(
        updated_dir.l1_partition_leaf_counts.len(),
        legacy_dir.l0_count
    );
    assert!(
        tracking_ok
            .peak_active_l1_dir_gets
            .load(std::sync::atomic::Ordering::SeqCst)
            <= 4
    );
}
