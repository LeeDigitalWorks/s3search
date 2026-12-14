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
    let checkpoint = protected_view::RootCheckpointFactory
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
    assert!(matches!(
        load_lexical_checkpoint_pack(&store, &id, &schema, 1500, &manifest_ref).await,
        Err(Error::Capacity(_))
    ));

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
    let view = protected_view::RootCheckpointFactory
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
    let l0_centers = view.hierarchical_l0_centers().unwrap();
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
    let view = protected_view::RootCheckpointFactory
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
    let view = protected_view::RootCheckpointFactory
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
    let view = protected_view::RootCheckpointFactory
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
                colocated_rerank: None,
                columnar_meta: l1_part.clusters[0].columnar_rerank_meta.first(),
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
    let view = protected_view::RootCheckpointFactory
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
                colocated_rerank: Some(&colocated_slice),
                columnar_meta: cluster.columnar_rerank_meta.first(),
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
                colocated_rerank: None,
                columnar_meta: cluster.columnar_rerank_meta.first(),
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
    let view = protected_view::RootCheckpointFactory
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
