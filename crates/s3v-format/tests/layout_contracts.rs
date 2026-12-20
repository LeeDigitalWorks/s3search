use bytes::Bytes;
use object_store::path::Path;
use s3v_format::layout::{
    CheckpointObject, CoordinationKind, ENVELOPE_HEADER_BYTES, GlobalReadTreeObject, LayoutError,
    MAX_ARCHIVE_FILES, MAX_BATCH_BYTES, MAX_CANONICAL_BYTES, MAX_CENTROID_BYTES,
    MAX_CENTROID_DIR_CHUNKS, MAX_CENTROID_PAGES, MAX_CLUSTERS, MAX_GLOBAL_TREE_SHARD_REP_OBJECTS,
    MAX_HIERARCHICAL_L0_CENTER_OBJECTS, MAX_HIERARCHICAL_L0_CLUSTERS,
    MAX_HIERARCHICAL_L1_CENTER_OBJECTS, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
    MAX_HIERARCHICAL_L1_PER_L0, MAX_HIERARCHICAL_TOTAL_PAGES, MAX_L1_DELTA_PAGES_PER_SEGMENT,
    MAX_L1_DELTA_SEGMENTS, MAX_LEXICAL_PACK_SHARDS, MAX_OBJECT_BYTES, MAX_OBJECT_KEY_BYTES,
    MAX_PACKED_CANONICAL_BYTES, MAX_PACKED_CENTROID_BYTES, MAX_PACKED_CENTROID_PAGES,
    MAX_PACKED_RECORD_PAGES, MAX_PLAINTEXT_OBJECT_BYTES, MAX_RECORD_DIR_CHUNKS, MAX_RECORD_PAGES,
    MAX_RESOURCE_ID_BYTES, MAX_SCALED_CENTER_OBJECTS, MAX_SCALED_FLAT_CLUSTERS,
    MAX_SCALED_FLAT_PAGES, MAX_TEXT_CHUNKS, MAX_TREE_CANONICAL_BYTES, MAX_TREE_PACKED_RECORD_PAGES,
    ScopedContext, checked_path, checkpoint_object_key, checkpoint_prefix, checksum,
    coordination_context, decode_envelope, encode_envelope, encryption_context,
    global_read_tree_head_key, global_read_tree_object_key, scoped_retirement_path,
    valid_coordination_context, valid_global_read_tree_key, validate_checkpoint_prefix,
    validate_coordination_namespace, validate_global_read_tree_key, validate_index_id,
    validate_resource_id, wal_key,
};
use s3v_proto::{IndexId, ObjectRef};
use uuid::Uuid;

const UUID: &str = "11111111-1111-4111-8111-111111111111";

fn id() -> IndexId {
    IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    }
}

fn checkpoint_key(suffix: &str) -> String {
    format!("v1/tenants/tenant/indexes/index/checkpoints/{UUID}/{suffix}")
}

fn reference(key: impl Into<String>) -> ObjectRef {
    ObjectRef {
        key: key.into(),
        sha256: "0".repeat(64),
        bytes: ENVELOPE_HEADER_BYTES as u64,
    }
}

fn invalid(message: &str) -> LayoutError {
    LayoutError::Invalid(message.into())
}

fn corrupt(message: &str) -> LayoutError {
    LayoutError::Corrupt(message.into())
}

#[test]
fn shared_layout_limits_match_the_original_checkpoint_contract() {
    assert_eq!(MAX_BATCH_BYTES, 1024 * 1024);
    assert_eq!(ENVELOPE_HEADER_BYTES, 16);
    assert_eq!(MAX_PLAINTEXT_OBJECT_BYTES, MAX_BATCH_BYTES + 16);
    assert_eq!(MAX_OBJECT_BYTES, MAX_BATCH_BYTES + 8192);
    assert_eq!(MAX_RECORD_PAGES, 32);
    assert_eq!(MAX_TEXT_CHUNKS, 128);
    assert_eq!(MAX_ARCHIVE_FILES, 128);
    assert_eq!(MAX_CLUSTERS, 64);
    assert_eq!(MAX_CENTROID_PAGES, 95);
    assert_eq!(MAX_PACKED_RECORD_PAGES, 1024);
    assert_eq!(MAX_PACKED_CENTROID_PAGES, 896);
    assert_eq!(MAX_CANONICAL_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_CENTROID_BYTES, 32 * 1024 * 1024);
    assert_eq!(MAX_PACKED_CANONICAL_BYTES, 1024 * 1024 * 1024);
    assert_eq!(MAX_PACKED_CENTROID_BYTES, 896 * 1024 * 1024);
    assert_eq!(MAX_TREE_PACKED_RECORD_PAGES, 65_536);
    assert_eq!(
        MAX_TREE_CANONICAL_BYTES,
        65_536_u64 * MAX_BATCH_BYTES as u64
    );
    assert_eq!(MAX_RECORD_DIR_CHUNKS, 128);
    assert_eq!(MAX_CENTROID_DIR_CHUNKS, 128);
    assert_eq!(MAX_LEXICAL_PACK_SHARDS, 128);
}

#[test]
fn resource_and_index_ids_preserve_validation_reasons_and_order() {
    assert_eq!(MAX_RESOURCE_ID_BYTES, 128);
    for valid in ["a", "Tenant_1-index", &"z".repeat(128)] {
        assert_eq!(validate_resource_id(valid), Ok(()), "{valid}");
    }
    assert_eq!(
        validate_resource_id(&"z".repeat(129)),
        Err(invalid("resource/request id exceeds 128 bytes"))
    );
    assert_eq!(
        validate_resource_id("!"),
        Err(invalid(
            "id must contain 1..=256 ASCII letters, digits, '_' or '-'"
        ))
    );

    let bad_tenant = IndexId {
        tenant: "!".into(),
        index: "also!".into(),
    };
    assert_eq!(
        validate_index_id(&bad_tenant),
        Err(invalid(
            "id must contain 1..=256 ASCII letters, digits, '_' or '-'"
        ))
    );
}

#[test]
fn checked_path_accepts_original_provider_canonical_representations() {
    let mut valid = vec![
        "object".to_string(),
        "v1/tenants/tenant/indexes/index/wal/id".to_string(),
        "unicode/é/索引/🦀".to_string(),
        "percent/%2E%2E/%2e/%Z/%%".to_string(),
        "spaces/key with space".to_string(),
        "non-ascii-whitespace/\u{a0}".to_string(),
        "a".repeat(MAX_OBJECT_KEY_BYTES),
    ];
    valid.push(format!("{}/leaf", "d".repeat(255)));
    for key in valid {
        let parsed = Path::parse(&key).unwrap_or_else(|error| panic!("provider: {key}: {error}"));
        assert_eq!(parsed.as_ref(), key, "provider changed canonical input");
        assert_eq!(checked_path(&key).unwrap().as_ref(), key, "{key}");
    }
}

#[test]
fn checked_path_rejects_bad_segments_controls_and_pre_parse_normalization() {
    let mut cases = vec![
        "".to_string(),
        "/".to_string(),
        "/leading".to_string(),
        "trailing/".to_string(),
        "double//slash".to_string(),
        "./relative".to_string(),
        "nested/./relative".to_string(),
        "../parent".to_string(),
        "nested/../parent".to_string(),
        "back\\slash".to_string(),
        "line\nfeed".to_string(),
        "carriage\rreturn".to_string(),
        "nul\0byte".to_string(),
        "delete\u{7f}".to_string(),
    ];
    cases.push("a".repeat(MAX_OBJECT_KEY_BYTES + 1));
    for key in cases {
        assert_eq!(
            checked_path(&key),
            Err(invalid("invalid immutable object key")),
            "{key:?}"
        );
    }

    // These inputs are noncanonical for Path::parse, which strips the delimiter.
    // The original immutable-key prechecks intentionally reject them first.
    for (input, normalized) in [("/leading", "leading"), ("trailing/", "trailing")] {
        assert_eq!(Path::parse(input).unwrap().as_ref(), normalized);
        assert_eq!(
            checked_path(input),
            Err(invalid("invalid immutable object key"))
        );
    }
}

#[test]
fn retirement_accepts_every_original_family_and_last_valid_ordinal() {
    let suffixes = [
        "manifest".to_string(),
        format!("records/{}", MAX_RECORD_PAGES - 1),
        format!("candidate-bundles/{}", MAX_PACKED_CENTROID_PAGES - 1),
        format!("packed-records/{MAX_PACKED_RECORD_PAGES}"),
        format!("packed-records/{}", MAX_TREE_PACKED_RECORD_PAGES - 1),
        format!("record-dir/{}", MAX_RECORD_DIR_CHUNKS - 1),
        format!("centroid-dir/{}", MAX_CENTROID_DIR_CHUNKS - 1),
        format!("lexical/packs/{}/members", MAX_LEXICAL_PACK_SHARDS - 1),
        format!(
            "lexical/packs/{}/members/{}",
            MAX_LEXICAL_PACK_SHARDS - 1,
            MAX_TEXT_CHUNKS - 1
        ),
        format!(
            "lexical/packs/{}/files/{}/{}",
            MAX_LEXICAL_PACK_SHARDS - 1,
            MAX_ARCHIVE_FILES - 1,
            MAX_TEXT_CHUNKS - 1
        ),
        format!("scaled-centers/{}", MAX_SCALED_CENTER_OBJECTS - 1),
        format!(
            "scaled-postings/{}/{}",
            MAX_SCALED_FLAT_CLUSTERS - 1,
            MAX_SCALED_FLAT_PAGES - 1
        ),
        format!(
            "scaled-rerank/{}/{}",
            MAX_SCALED_FLAT_CLUSTERS - 1,
            MAX_SCALED_FLAT_PAGES - 1
        ),
        format!("centroids/{}/{}", MAX_CLUSTERS - 1, MAX_CENTROID_PAGES - 1),
        format!(
            "packed-centroids/{}/{}",
            MAX_CLUSTERS - 1,
            MAX_PACKED_CENTROID_PAGES - 1
        ),
        format!(
            "compact-centroids/{}/{}",
            MAX_CLUSTERS - 1,
            MAX_PACKED_CENTROID_PAGES - 1
        ),
        format!(
            "centroid-rerank/{}/{}",
            MAX_CLUSTERS - 1,
            MAX_PACKED_CENTROID_PAGES - 1
        ),
        format!("text/{}/{}", MAX_ARCHIVE_FILES - 1, MAX_TEXT_CHUNKS - 1),
        "lexical/members".into(),
        format!(
            "lexical/files/{}/{}",
            MAX_ARCHIVE_FILES - 1,
            MAX_TEXT_CHUNKS - 1
        ),
    ];
    for suffix in suffixes {
        let key = checkpoint_key(&suffix);
        assert_eq!(
            scoped_retirement_path(&id(), &reference(key.clone()))
                .unwrap()
                .as_ref(),
            key,
            "{suffix}"
        );
    }
    let wal = format!("v1/tenants/tenant/indexes/index/wal/{UUID}");
    assert_eq!(
        scoped_retirement_path(&id(), &reference(wal.clone()))
            .unwrap()
            .as_ref(),
        wal
    );

    let nil = "00000000-0000-0000-0000-000000000000";
    let nil_wal = format!("v1/tenants/tenant/indexes/index/wal/{nil}");
    // The original validates canonical UUID spelling, not UUID version/variant.
    assert!(scoped_retirement_path(&id(), &reference(nil_wal)).is_ok());
}

#[test]
fn retirement_rejects_first_out_of_range_ordinals_for_every_family() {
    let suffixes = [
        format!("records/{MAX_RECORD_PAGES}"),
        format!("candidate-bundles/{MAX_PACKED_CENTROID_PAGES}"),
        format!("packed-records/{MAX_TREE_PACKED_RECORD_PAGES}"),
        format!("record-dir/{MAX_RECORD_DIR_CHUNKS}"),
        format!("centroid-dir/{MAX_CENTROID_DIR_CHUNKS}"),
        format!("lexical/packs/{MAX_LEXICAL_PACK_SHARDS}/members"),
        format!("lexical/packs/{MAX_LEXICAL_PACK_SHARDS}/members/0"),
        format!("lexical/packs/0/members/{MAX_TEXT_CHUNKS}"),
        format!("lexical/packs/{MAX_LEXICAL_PACK_SHARDS}/files/0/0"),
        format!("lexical/packs/0/files/{MAX_ARCHIVE_FILES}/0"),
        format!("lexical/packs/0/files/0/{MAX_TEXT_CHUNKS}"),
        format!("scaled-centers/{MAX_SCALED_CENTER_OBJECTS}"),
        format!("scaled-postings/{MAX_SCALED_FLAT_CLUSTERS}/0"),
        format!("scaled-postings/0/{MAX_SCALED_FLAT_PAGES}"),
        format!("scaled-rerank/{MAX_SCALED_FLAT_CLUSTERS}/0"),
        format!("scaled-rerank/0/{MAX_SCALED_FLAT_PAGES}"),
        format!("centroids/{MAX_CLUSTERS}/0"),
        format!("centroids/0/{MAX_CENTROID_PAGES}"),
        format!("packed-centroids/{MAX_CLUSTERS}/0"),
        format!("packed-centroids/0/{MAX_PACKED_CENTROID_PAGES}"),
        format!("compact-centroids/{MAX_CLUSTERS}/0"),
        format!("compact-centroids/0/{MAX_PACKED_CENTROID_PAGES}"),
        format!("centroid-rerank/{MAX_CLUSTERS}/0"),
        format!("centroid-rerank/0/{MAX_PACKED_CENTROID_PAGES}"),
        format!("text/{MAX_ARCHIVE_FILES}/0"),
        format!("text/0/{MAX_TEXT_CHUNKS}"),
        format!("lexical/files/{MAX_ARCHIVE_FILES}/0"),
        format!("lexical/files/0/{MAX_TEXT_CHUNKS}"),
    ];
    for suffix in suffixes {
        assert_eq!(
            scoped_retirement_path(&id(), &reference(checkpoint_key(&suffix))),
            Err(invalid("invalid scoped retirement object reference")),
            "{suffix}"
        );
    }
}

#[test]
fn retirement_rejects_noncanonical_uuids_numbers_and_unknown_families() {
    let uppercase = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA";
    let simple = UUID.replace('-', "");
    let mut keys = vec![
        format!("v1/tenants/tenant/indexes/index/wal/{uppercase}"),
        format!("v1/tenants/tenant/indexes/index/wal/{simple}"),
        format!("v1/tenants/tenant/indexes/index/wal/{{{UUID}}}"),
        format!("v1/tenants/tenant/indexes/index/wal/urn:uuid:{UUID}"),
        format!("v1/tenants/tenant/indexes/index/wal/{UUID}/extra"),
        checkpoint_key("manifest/extra"),
        checkpoint_key("records/00"),
        checkpoint_key("records/+1"),
        checkpoint_key("records/-1"),
        checkpoint_key("records/ 1"),
        checkpoint_key("records/1 "),
        checkpoint_key("records/1.0"),
        checkpoint_key("records/١"),
        checkpoint_key("records/999999999999999999999999999999999"),
        checkpoint_key("candidate-bundles/01"),
        checkpoint_key("packed-records/00"),
        checkpoint_key("centroids/00/0"),
        checkpoint_key("centroids/0/00"),
        checkpoint_key("packed-centroids/0/01"),
        checkpoint_key("compact-centroids/00/0"),
        checkpoint_key("centroid-rerank/0/+0"),
        checkpoint_key("text/00/0"),
        checkpoint_key("text/0/00"),
        checkpoint_key("lexical/members/extra"),
        checkpoint_key("lexical/other"),
        checkpoint_key("lexical/files/00/0"),
        checkpoint_key("lexical/files/0/00"),
        checkpoint_key("unknown/0"),
        format!("v1/tenants/tenant/indexes/index/other/{UUID}"),
    ];
    keys.push(checkpoint_key(&format!("{uppercase}/manifest")));
    keys.push(format!(
        "v1/tenants/tenant/indexes/index/checkpoints/{simple}/manifest"
    ));
    for key in keys {
        assert_eq!(
            scoped_retirement_path(&id(), &reference(key.clone())),
            Err(invalid("invalid scoped retirement object reference")),
            "{key}"
        );
    }
}

#[test]
fn retirement_preserves_cross_scope_unauthorized_and_precheck_precedence() {
    let canonical_other_tenant = reference(format!(
        "v1/tenants/other/indexes/index/checkpoints/{UUID}/manifest"
    ));
    assert_eq!(
        scoped_retirement_path(&id(), &canonical_other_tenant),
        Err(LayoutError::Unauthorized)
    );
    let other_index = reference(format!("v1/tenants/tenant/indexes/other/wal/{UUID}"));
    assert_eq!(
        scoped_retirement_path(&id(), &other_index),
        Err(LayoutError::Unauthorized)
    );

    // Prefix scope is established before checksum/reference validation.
    let mut unauthorized_before_bounds = canonical_other_tenant;
    unauthorized_before_bounds.sha256 = "not hex".into();
    unauthorized_before_bounds.bytes = 0;
    assert_eq!(
        scoped_retirement_path(&id(), &unauthorized_before_bounds),
        Err(LayoutError::Unauthorized)
    );

    // Canonical path and index validation still precede the Unauthorized branch.
    let malformed_other_tenant = reference("v1/tenants/other//indexes/index/wal/id");
    assert_eq!(
        scoped_retirement_path(&id(), &malformed_other_tenant),
        Err(invalid("invalid immutable object key"))
    );
    let invalid_id = IndexId {
        tenant: "!".into(),
        index: "index".into(),
    };
    assert!(matches!(
        scoped_retirement_path(&invalid_id, &other_index),
        Err(LayoutError::Invalid(message))
            if message == "id must contain 1..=256 ASCII letters, digits, '_' or '-'"
    ));
}

#[test]
fn retirement_reference_bounds_and_checksum_preserve_the_generic_reason() {
    let key = checkpoint_key("manifest");
    for bytes in [
        0,
        ENVELOPE_HEADER_BYTES as u64 - 1,
        MAX_OBJECT_BYTES as u64 + 1,
        u64::MAX,
    ] {
        let mut object = reference(key.clone());
        object.bytes = bytes;
        assert_eq!(
            scoped_retirement_path(&id(), &object),
            Err(invalid("invalid scoped retirement object reference")),
            "bytes={bytes}"
        );
    }
    assert!(scoped_retirement_path(&id(), &reference(key.clone())).is_ok());
    let mut maximum = reference(key.clone());
    maximum.bytes = MAX_OBJECT_BYTES as u64;
    assert!(scoped_retirement_path(&id(), &maximum).is_ok());

    for sha256 in [
        "".to_string(),
        "0".repeat(63),
        "0".repeat(65),
        "A".repeat(64),
        "g".repeat(64),
        "é".repeat(32),
        format!("x{}", "0".repeat(63)),
        "-".repeat(64),
    ] {
        let mut object = reference(key.clone());
        object.sha256 = sha256;
        assert_eq!(
            scoped_retirement_path(&id(), &object),
            Err(invalid("invalid scoped retirement object reference"))
        );
    }
}

#[test]
fn pure_wal_and_checkpoint_constructors_emit_the_original_durable_grammar() {
    let uuid = Uuid::parse_str(UUID).unwrap();
    assert_eq!(
        wal_key(&id(), uuid).unwrap(),
        format!("v1/tenants/tenant/indexes/index/wal/{UUID}")
    );
    let prefix = format!("v1/tenants/tenant/indexes/index/checkpoints/{UUID}");
    assert_eq!(checkpoint_prefix(&id(), uuid).unwrap(), prefix);
    assert_eq!(validate_checkpoint_prefix(&id(), &prefix), Ok(()));

    let cases = [
        (CheckpointObject::Manifest, "manifest"),
        (CheckpointObject::Records { page: 7 }, "records/7"),
        (
            CheckpointObject::CandidateBundles { page: 8 },
            "candidate-bundles/8",
        ),
        (
            CheckpointObject::PackedRecords { page: 9 },
            "packed-records/9",
        ),
        (
            CheckpointObject::Centroids {
                cluster: 2,
                page: 3,
            },
            "centroids/2/3",
        ),
        (
            CheckpointObject::PackedCentroids {
                cluster: 2,
                page: 3,
            },
            "packed-centroids/2/3",
        ),
        (
            CheckpointObject::CompactCentroids {
                cluster: 2,
                page: 3,
            },
            "compact-centroids/2/3",
        ),
        (
            CheckpointObject::CentroidRerank {
                cluster: 2,
                page: 3,
            },
            "centroid-rerank/2/3",
        ),
        (
            CheckpointObject::ScaledRerank {
                cluster: 2,
                page: 3,
            },
            "scaled-rerank/2/3",
        ),
        (CheckpointObject::Text { file: 4, chunk: 5 }, "text/4/5"),
        (CheckpointObject::RecordDir { chunk: 3 }, "record-dir/3"),
        (CheckpointObject::CentroidDir { chunk: 7 }, "centroid-dir/7"),
        (
            CheckpointObject::LexicalPackMembers { shard: 2 },
            "lexical/packs/2/members",
        ),
        (
            CheckpointObject::LexicalPackMembersChunk { shard: 2, chunk: 1 },
            "lexical/packs/2/members/1",
        ),
        (
            CheckpointObject::LexicalPackFile {
                shard: 2,
                file: 4,
                chunk: 5,
            },
            "lexical/packs/2/files/4/5",
        ),
    ];
    for (object, suffix) in cases {
        let key = checkpoint_object_key(&id(), uuid, object).unwrap();
        assert_eq!(key, checkpoint_key(suffix));
        assert_eq!(
            scoped_retirement_path(&id(), &reference(key))
                .unwrap()
                .as_ref(),
            checkpoint_key(suffix)
        );
    }
}

#[test]
fn constructors_reject_out_of_range_ordinals_and_bad_external_prefixes() {
    let uuid = Uuid::parse_str(UUID).unwrap();
    for object in [
        CheckpointObject::Records {
            page: MAX_RECORD_PAGES,
        },
        CheckpointObject::CandidateBundles {
            page: MAX_PACKED_CENTROID_PAGES,
        },
        CheckpointObject::PackedRecords {
            page: MAX_TREE_PACKED_RECORD_PAGES,
        },
        CheckpointObject::RecordDir {
            chunk: MAX_RECORD_DIR_CHUNKS,
        },
        CheckpointObject::CentroidDir {
            chunk: MAX_CENTROID_DIR_CHUNKS,
        },
        CheckpointObject::LexicalPackMembers {
            shard: MAX_LEXICAL_PACK_SHARDS,
        },
        CheckpointObject::LexicalPackMembersChunk {
            shard: MAX_LEXICAL_PACK_SHARDS,
            chunk: 0,
        },
        CheckpointObject::LexicalPackMembersChunk {
            shard: 0,
            chunk: MAX_TEXT_CHUNKS,
        },
        CheckpointObject::LexicalPackFile {
            shard: MAX_LEXICAL_PACK_SHARDS,
            file: 0,
            chunk: 0,
        },
        CheckpointObject::LexicalPackFile {
            shard: 0,
            file: MAX_ARCHIVE_FILES,
            chunk: 0,
        },
        CheckpointObject::LexicalPackFile {
            shard: 0,
            file: 0,
            chunk: MAX_TEXT_CHUNKS,
        },
        CheckpointObject::Centroids {
            cluster: MAX_CLUSTERS,
            page: 0,
        },
        CheckpointObject::PackedCentroids {
            cluster: 0,
            page: MAX_PACKED_CENTROID_PAGES,
        },
        CheckpointObject::CompactCentroids {
            cluster: MAX_CLUSTERS,
            page: 0,
        },
        CheckpointObject::CentroidRerank {
            cluster: 0,
            page: MAX_PACKED_CENTROID_PAGES,
        },
        CheckpointObject::ScaledRerank {
            cluster: MAX_SCALED_FLAT_CLUSTERS,
            page: 0,
        },
        CheckpointObject::ScaledRerank {
            cluster: 0,
            page: MAX_SCALED_FLAT_PAGES,
        },
        CheckpointObject::Text {
            file: MAX_ARCHIVE_FILES,
            chunk: 0,
        },
        CheckpointObject::Text {
            file: 0,
            chunk: MAX_TEXT_CHUNKS,
        },
    ] {
        assert_eq!(
            checkpoint_object_key(&id(), uuid, object),
            Err(invalid("invalid checkpoint child ordinal")),
            "{object:?}"
        );
    }

    let prefix = checkpoint_prefix(&id(), uuid).unwrap();
    for bad in [
        format!("{prefix}/"),
        prefix.replace("tenant", "other"),
        prefix.replace(UUID, "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"),
        prefix.replace(UUID, "not-a-uuid"),
        format!("{prefix}/manifest"),
    ] {
        assert_eq!(
            validate_checkpoint_prefix(&id(), &bad),
            Err(invalid("checkpoint prefix")),
            "{bad}"
        );
    }
}

#[test]
fn encryption_context_preserves_scope_checks_without_retirement_authority() {
    for key in [
        format!("v1/tenants/tenant/indexes/index/wal/{UUID}"),
        checkpoint_key("manifest"),
        // Root encryption_context checks the logical scope, not retirement families.
        "v1/tenants/tenant/indexes/index/future/family".to_string(),
        "v1/tenants/tenant/indexes/index/future/family/extra".to_string(),
    ] {
        assert_eq!(
            encryption_context(&key).unwrap(),
            ScopedContext {
                index: id(),
                object_key: key,
            }
        );
    }

    for key in [
        "v1/tenants/tenant/indexes/index/wal",
        "v2/tenants/tenant/indexes/index/wal/id",
        "v1/not-tenants/tenant/indexes/index/wal/id",
        "v1/tenants/tenant/not-indexes/index/wal/id",
    ] {
        assert_eq!(
            encryption_context(key),
            Err(invalid("encrypted object requires a scoped logical key"))
        );
    }
    for key in [
        "/v1/tenants/tenant/indexes/index/wal/id",
        "v1/tenants//indexes/index/wal/id",
        "v1/tenants/tenant/indexes//wal/id",
    ] {
        assert_eq!(
            encryption_context(key),
            Err(invalid("invalid immutable object key"))
        );
    }
    assert_eq!(
        encryption_context("v1/tenants/bad!/indexes/index/wal/id"),
        Err(invalid(
            "id must contain 1..=256 ASCII letters, digits, '_' or '-'"
        ))
    );
    assert_eq!(
        encryption_context(&format!(
            "v1/tenants/{}/indexes/index/wal/id",
            "t".repeat(129)
        )),
        Err(invalid("resource/request id exceeds 128 bytes"))
    );
}

#[test]
fn coordination_namespace_and_all_typed_kinds_emit_exact_paths() {
    for namespace in ["namespace", "Namespace_1-test", &"n".repeat(128)] {
        assert_eq!(validate_coordination_namespace(namespace), Ok(()));
    }
    for namespace in [
        "".to_string(),
        "n".repeat(129),
        "with.dot".to_string(),
        "with/slash".to_string(),
        "with space".to_string(),
        "non-ascii-é".to_string(),
        "back\\slash".to_string(),
    ] {
        assert_eq!(
            validate_coordination_namespace(&namespace),
            Err(invalid("invalid object coordination namespace")),
            "{namespace:?}"
        );
    }

    for (kind, segment) in [
        (CoordinationKind::Head, "head"),
        (CoordinationKind::Catalog, "catalog"),
        (CoordinationKind::Probe, "probe"),
        (CoordinationKind::SlotControl, "slot-control"),
    ] {
        assert_eq!(kind.as_str(), segment);
        assert_eq!(CoordinationKind::parse(segment), Some(kind));
        let expected = format!("s3search-coordination/v1/namespace/tenant/{segment}/index");
        let context = coordination_context("namespace", &id(), kind).unwrap();
        assert_eq!(context.index, id());
        assert_eq!(context.object_key, expected);
        assert!(valid_coordination_context(&id(), &expected));
        // Constructing with Path::from reproduces ConditionalState::location exactly.
        assert_eq!(Path::from(context.object_key.as_str()).as_ref(), expected);
    }
    for invalid_kind in ["", "HEAD", "snapshot", "head ", "unknown"] {
        assert_eq!(CoordinationKind::parse(invalid_kind), None);
    }
}

#[test]
fn coordination_context_rejects_scope_namespace_kind_and_shape_mismatches() {
    let valid = "s3search-coordination/v1/namespace/tenant/head/index";
    assert!(valid_coordination_context(&id(), valid));
    let mismatched = IndexId {
        tenant: "other".into(),
        index: "index".into(),
    };
    assert!(!valid_coordination_context(&mismatched, valid));

    for key in [
        "s3search-coordination/v2/namespace/tenant/head/index",
        "other/v1/namespace/tenant/head/index",
        "s3search-coordination/v1//tenant/head/index",
        "s3search-coordination/v1/namespace//head/index",
        "s3search-coordination/v1/namespace/tenant/head/",
        "s3search-coordination/v1/namespace/tenant/head",
        "s3search-coordination/v1/namespace/tenant/head/index/extra",
        "s3search-coordination/v1/name.space/tenant/head/index",
        "s3search-coordination/v1/namespace/tenant/unknown/index",
        "s3search-coordination/v1/namespace/other/head/index",
        "s3search-coordination/v1/namespace/tenant/head/other",
    ] {
        assert!(!valid_coordination_context(&id(), key), "{key}");
    }
    let overlong = format!(
        "s3search-coordination/v1/{}/tenant/head/index",
        "n".repeat(129)
    );
    assert!(!valid_coordination_context(&id(), &overlong));

    assert_eq!(
        coordination_context("bad.namespace", &id(), CoordinationKind::Head),
        Err(invalid("invalid object coordination identity"))
    );
    let bad_id = IndexId {
        tenant: "bad!".into(),
        index: "index".into(),
    };
    assert_eq!(
        coordination_context("namespace", &bad_id, CoordinationKind::Catalog),
        Err(invalid("invalid object coordination identity"))
    );
}

#[test]
fn checksum_is_lowercase_sha256() {
    assert_eq!(
        checksum(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        checksum(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let digest = checksum(&[0, 1, 2, 0x7f, 0x80, 0xfe, 0xff]);
    assert_eq!(digest.len(), 64);
    assert!(
        digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
}

#[test]
fn envelope_golden_bytes_empty_typical_and_bounded_payloads() {
    let golden = Bytes::from_static(b"S3SW\x01\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00abc");
    assert_eq!(encode_envelope(b"abc").unwrap(), golden);
    assert_eq!(decode_envelope(golden.clone()).unwrap(), b"abc".as_slice());

    let empty = Bytes::from_static(b"S3SW\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    assert_eq!(encode_envelope(b"").unwrap(), empty);
    assert_eq!(decode_envelope(empty).unwrap(), Bytes::new());

    let payload: Vec<u8> = (0..=255).cycle().take(64 * 1024).collect();
    let encoded = encode_envelope(&payload).unwrap();
    assert_eq!(encoded.len(), ENVELOPE_HEADER_BYTES + payload.len());
    assert_eq!(&encoded[..4], b"S3SW");
    assert_eq!(&encoded[ENVELOPE_HEADER_BYTES..], payload);
    assert_eq!(decode_envelope(encoded).unwrap(), payload);

    let nonzero_offset = {
        let mut storage = b"ignored prefix".to_vec();
        storage.extend_from_slice(&encode_envelope(b"exact payload").unwrap());
        storage.extend_from_slice(b"ignored suffix");
        let start = b"ignored prefix".len();
        let end = start + ENVELOPE_HEADER_BYTES + b"exact payload".len();
        Bytes::from(storage).slice(start..end)
    };
    assert_eq!(
        decode_envelope(nonzero_offset).unwrap(),
        b"exact payload".as_slice()
    );

    let maximum = vec![0x5a; MAX_BATCH_BYTES];
    assert_eq!(
        decode_envelope(encode_envelope(&maximum).unwrap()).unwrap(),
        maximum
    );
    assert_eq!(
        encode_envelope(&vec![0; MAX_BATCH_BYTES + 1]),
        Err(LayoutError::Capacity("object payload exceeds 1 MiB".into()))
    );
}

#[test]
fn envelope_malformed_inputs_retain_exact_error_precedence_and_reasons() {
    let golden = Bytes::from_static(b"S3SW\x01\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00abc");
    for size in 0..ENVELOPE_HEADER_BYTES {
        assert_eq!(
            decode_envelope(golden.slice(..size)),
            Err(corrupt("invalid envelope size")),
            "truncated header {size}"
        );
    }
    for size in ENVELOPE_HEADER_BYTES..golden.len() {
        assert_eq!(
            decode_envelope(golden.slice(..size)),
            Err(corrupt("invalid envelope payload length")),
            "truncated payload {size}"
        );
    }

    let mut bad_magic = golden.to_vec();
    bad_magic[0] = b'X';
    let mut bad_version = golden.to_vec();
    bad_version[4] = 2;
    let mut overflow = golden.to_vec();
    overflow[8..16].fill(255);
    let mut gap = golden.to_vec();
    gap[8] = 10; // 16-byte header + 10 claimed payload bytes needs 26, not 19.
    let mut extra = golden.to_vec();
    extra.push(0);
    let mut declared_too_large = golden.to_vec();
    declared_too_large[8..16].copy_from_slice(&((MAX_BATCH_BYTES as u64) + 1).to_le_bytes());
    let mut bad_magic_and_version = bad_version.clone();
    bad_magic_and_version[0] = b'X';
    for (name, input, expected) in [
        ("magic", bad_magic, corrupt("invalid envelope magic")),
        (
            "version",
            bad_version,
            corrupt("unsupported envelope version"),
        ),
        (
            "magic before version",
            bad_magic_and_version,
            corrupt("invalid envelope magic"),
        ),
        (
            "absurd length",
            overflow,
            corrupt("invalid envelope payload length"),
        ),
        (
            "header plus payload gap",
            gap,
            corrupt("invalid envelope payload length"),
        ),
        (
            "trailing bytes",
            extra,
            corrupt("invalid envelope payload length"),
        ),
        (
            "declared capacity overflow",
            declared_too_large,
            corrupt("invalid envelope payload length"),
        ),
    ] {
        assert_eq!(decode_envelope(Bytes::from(input)), Err(expected), "{name}");
    }

    // Oversize is rejected before looking at any header fields or length arithmetic.
    let oversized = vec![0xff; MAX_PLAINTEXT_OBJECT_BYTES + 1];
    assert_eq!(
        decode_envelope(Bytes::from(oversized)),
        Err(corrupt("invalid envelope size"))
    );
}

#[test]
fn arbitrary_envelope_bytes_never_panic_and_valid_payloads_roundtrip() {
    // Deterministic xorshift input supplements the original proptest coverage
    // without adding a test-framework dependency to this pure crate.
    let mut state = 0x4d59_5df4_d0f3_3173_u64;
    for len in (0..=257).chain([511, 512, 4095, 4096, 16 * 1024]) {
        let mut input = vec![0_u8; len];
        for byte in &mut input {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        let _ = decode_envelope(Bytes::from(input.clone()));
        if len <= 4096 {
            assert_eq!(
                decode_envelope(encode_envelope(&input).unwrap()).unwrap(),
                input
            );
        }
    }
    for input in [vec![0_u8; 4096], vec![0xff_u8; 4096]] {
        let _ = decode_envelope(Bytes::from(input));
    }
}

#[test]
fn hierarchical_ivf_checkpoint_keys_validate_strictly() {
    assert_eq!(MAX_HIERARCHICAL_L0_CLUSTERS, 512);
    assert_eq!(MAX_HIERARCHICAL_L1_PER_L0, 128);
    assert_eq!(MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER, 1024);
    assert_eq!(MAX_HIERARCHICAL_TOTAL_PAGES, MAX_TREE_PACKED_RECORD_PAGES);

    let uuid = Uuid::parse_str(UUID).unwrap();
    let valid_cases = [
        (
            CheckpointObject::L0Centers {
                page: MAX_HIERARCHICAL_L0_CENTER_OBJECTS - 1,
            },
            format!("l0-centers/{}", MAX_HIERARCHICAL_L0_CENTER_OBJECTS - 1),
        ),
        (
            CheckpointObject::L1Dir {
                l0: MAX_HIERARCHICAL_L0_CLUSTERS - 1,
            },
            format!("l1-dir/{}", MAX_HIERARCHICAL_L0_CLUSTERS - 1),
        ),
        (CheckpointObject::L1Filters { l0: 0 }, "l1-filters/0".into()),
        (
            CheckpointObject::L1Filters {
                l0: MAX_HIERARCHICAL_L0_CLUSTERS - 1,
            },
            format!("l1-filters/{}", MAX_HIERARCHICAL_L0_CLUSTERS - 1),
        ),
        (
            CheckpointObject::L1Centers {
                l0: MAX_HIERARCHICAL_L0_CLUSTERS - 1,
                page: MAX_HIERARCHICAL_L1_CENTER_OBJECTS - 1,
            },
            format!(
                "l1-centers/{}/{}",
                MAX_HIERARCHICAL_L0_CLUSTERS - 1,
                MAX_HIERARCHICAL_L1_CENTER_OBJECTS - 1
            ),
        ),
        (
            CheckpointObject::L1Postings {
                l0: MAX_HIERARCHICAL_L0_CLUSTERS - 1,
                l1: MAX_HIERARCHICAL_L1_PER_L0 - 1,
                page: MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER - 1,
            },
            format!(
                "l1-postings/{}/{}/{}",
                MAX_HIERARCHICAL_L0_CLUSTERS - 1,
                MAX_HIERARCHICAL_L1_PER_L0 - 1,
                MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER - 1
            ),
        ),
        (
            CheckpointObject::L1Rerank {
                l0: 0,
                l1: 0,
                page: 0,
            },
            "l1-rerank/0/0/0".into(),
        ),
    ];
    for (object, suffix) in valid_cases {
        let key = checkpoint_object_key(&id(), uuid, object).unwrap();
        assert_eq!(key, checkpoint_key(&suffix));
        assert!(scoped_retirement_path(&id(), &reference(key)).is_ok());
    }

    for invalid_object in [
        CheckpointObject::L0Centers {
            page: MAX_HIERARCHICAL_L0_CENTER_OBJECTS,
        },
        CheckpointObject::L1Dir {
            l0: MAX_HIERARCHICAL_L0_CLUSTERS,
        },
        CheckpointObject::L1Filters {
            l0: MAX_HIERARCHICAL_L0_CLUSTERS,
        },
        CheckpointObject::L1Centers {
            l0: MAX_HIERARCHICAL_L0_CLUSTERS,
            page: 0,
        },
        CheckpointObject::L1Centers {
            l0: 0,
            page: MAX_HIERARCHICAL_L1_CENTER_OBJECTS,
        },
        CheckpointObject::L1Postings {
            l0: MAX_HIERARCHICAL_L0_CLUSTERS,
            l1: 0,
            page: 0,
        },
        CheckpointObject::L1Postings {
            l0: 0,
            l1: MAX_HIERARCHICAL_L1_PER_L0,
            page: 0,
        },
        CheckpointObject::L1Postings {
            l0: 0,
            l1: 0,
            page: MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
        },
        CheckpointObject::L1Rerank {
            l0: 0,
            l1: MAX_HIERARCHICAL_L1_PER_L0,
            page: 0,
        },
        CheckpointObject::L1Rerank {
            l0: 0,
            l1: 0,
            page: MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
        },
    ] {
        assert!(checkpoint_object_key(&id(), uuid, invalid_object).is_err());
    }

    for bad_suffix in [
        &format!("l0-centers/{MAX_HIERARCHICAL_L0_CENTER_OBJECTS}"),
        "l0-centers/01",
        &format!("l1-dir/{MAX_HIERARCHICAL_L0_CLUSTERS}"),
        "l1-dir/00",
        &format!("l1-filters/{MAX_HIERARCHICAL_L0_CLUSTERS}"),
        "l1-filters/00",
        "l1-filters/01",
        "l1-filters/bad",
        "l1-filters/0/0",
        &format!("l1-centers/{MAX_HIERARCHICAL_L0_CLUSTERS}/0"),
        &format!("l1-centers/0/{MAX_HIERARCHICAL_L1_CENTER_OBJECTS}"),
        &format!("l1-postings/{MAX_HIERARCHICAL_L0_CLUSTERS}/0/0"),
        &format!("l1-postings/0/{MAX_HIERARCHICAL_L1_PER_L0}/0"),
        &format!("l1-postings/0/0/{MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER}"),
        "l1-postings/0/01/0",
        &format!("l1-rerank/0/{MAX_HIERARCHICAL_L1_PER_L0}/0"),
        &format!("l1-rerank/0/0/{MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER}"),
        "l1-rerank/0/0/bad",
    ] {
        assert!(
            scoped_retirement_path(&id(), &reference(checkpoint_key(bad_suffix))).is_err(),
            "suffix must fail validation: {bad_suffix}"
        );
    }
}

#[test]
fn l1_delta_checkpoint_keys_validate_strictly() {
    let uuid = Uuid::parse_str(UUID).unwrap();
    for (object, expected_suffix) in [
        (
            CheckpointObject::L1DeltaRecords {
                segment: 0,
                page: 0,
            },
            "l1-deltas/0/records/0",
        ),
        (
            CheckpointObject::L1DeltaRecords {
                segment: MAX_L1_DELTA_SEGMENTS - 1,
                page: MAX_L1_DELTA_PAGES_PER_SEGMENT - 1,
            },
            "l1-deltas/15/records/255",
        ),
        (
            CheckpointObject::L1DeltaTombstones { segment: 0 },
            "l1-deltas/0/tombstones",
        ),
        (
            CheckpointObject::L1DeltaTombstones {
                segment: MAX_L1_DELTA_SEGMENTS - 1,
            },
            "l1-deltas/15/tombstones",
        ),
    ] {
        let key = checkpoint_object_key(&id(), uuid, object).unwrap();
        assert_eq!(key.as_str(), checkpoint_key(expected_suffix));
        assert!(scoped_retirement_path(&id(), &reference(key)).is_ok());
    }

    for invalid in [
        CheckpointObject::L1DeltaRecords {
            segment: MAX_L1_DELTA_SEGMENTS,
            page: 0,
        },
        CheckpointObject::L1DeltaRecords {
            segment: 0,
            page: MAX_L1_DELTA_PAGES_PER_SEGMENT,
        },
        CheckpointObject::L1DeltaTombstones {
            segment: MAX_L1_DELTA_SEGMENTS,
        },
    ] {
        assert!(
            checkpoint_object_key(&id(), uuid, invalid).is_err(),
            "expected out-of-range delta key to fail: {invalid:?}"
        );
    }

    for bad_suffix in [
        "l1-deltas/16/records/0",
        "l1-deltas/0/records/256",
        "l1-deltas/16/tombstones",
        "l1-deltas/00/tombstones",
        "l1-deltas/0/records/00",
        "l1-deltas/0/records",
        "l1-deltas/0/tombstones/0",
        "l1-deltas/0/other",
    ] {
        assert!(
            scoped_retirement_path(&id(), &reference(checkpoint_key(bad_suffix))).is_err(),
            "suffix must fail validation: {bad_suffix}"
        );
    }
}

#[test]
fn global_read_tree_keys_validate_strictly() {
    let uuid = Uuid::parse_str(UUID).unwrap();
    let head = global_read_tree_head_key("tenant-a", "logical-idx").unwrap();
    assert_eq!(head, "v1/tenants/tenant-a/global-trees/logical-idx/head");
    assert!(valid_global_read_tree_key(&head));

    let manifest = global_read_tree_object_key(
        "tenant-a",
        "logical-idx",
        uuid,
        GlobalReadTreeObject::Manifest,
    )
    .unwrap();
    assert_eq!(
        manifest,
        format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/manifest")
    );
    assert!(validate_global_read_tree_key(&manifest).is_ok());
    assert_eq!(
        encryption_context(&manifest).unwrap().index,
        IndexId {
            tenant: "tenant-a".into(),
            index: "logical-idx".into(),
        }
    );
    assert_eq!(
        encryption_context(&head).unwrap().index,
        IndexId {
            tenant: "tenant-a".into(),
            index: "logical-idx".into(),
        }
    );

    let last_page = MAX_HIERARCHICAL_L0_CENTER_OBJECTS - 1;
    for page in [0, last_page] {
        let centers = global_read_tree_object_key(
            "tenant-a",
            "logical-idx",
            uuid,
            GlobalReadTreeObject::L0Centers { page },
        )
        .unwrap();
        assert_eq!(
            centers,
            format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/l0-centers/{page}")
        );
        assert!(valid_global_read_tree_key(&centers));
    }

    assert!(
        global_read_tree_object_key(
            "tenant-a",
            "logical-idx",
            uuid,
            GlobalReadTreeObject::L0Centers {
                page: MAX_HIERARCHICAL_L0_CENTER_OBJECTS,
            },
        )
        .is_err()
    );

    let last_rep_page = MAX_GLOBAL_TREE_SHARD_REP_OBJECTS - 1;
    for page in [0, last_rep_page] {
        let reps = global_read_tree_object_key(
            "tenant-a",
            "logical-idx",
            uuid,
            GlobalReadTreeObject::ShardReps { page },
        )
        .unwrap();
        assert_eq!(
            reps,
            format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/shard-reps/{page}")
        );
        assert!(valid_global_read_tree_key(&reps));
    }
    assert!(
        global_read_tree_object_key(
            "tenant-a",
            "logical-idx",
            uuid,
            GlobalReadTreeObject::ShardReps {
                page: MAX_GLOBAL_TREE_SHARD_REP_OBJECTS,
            },
        )
        .is_err()
    );
    assert!(global_read_tree_head_key("tenant/bad", "idx").is_err());

    for bad_key in [
        format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/l0-centers/00"),
        format!(
            "v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/l0-centers/{MAX_HIERARCHICAL_L0_CENTER_OBJECTS}"
        ),
        format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/shard-reps/00"),
        format!(
            "v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/shard-reps/{MAX_GLOBAL_TREE_SHARD_REP_OBJECTS}"
        ),
        "v1/tenants/tenant-a/global-trees/logical-idx/550E8400-E29B-41D4-A716-446655440000/manifest".to_string(),
        "v1/tenants/tenant-a/global-trees/logical-idx/other".to_string(),
        format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/l0-centers"),
        format!("v1/tenants/tenant-a/global-trees/logical-idx/{UUID}/manifest/extra"),
        "v1/tenants/tenant-a/indexes/logical-idx/head".to_string(),
    ] {
        assert!(
            !valid_global_read_tree_key(&bad_key),
            "invalid global read tree key accepted: {bad_key}"
        );
    }
}

#[test]
fn encryption_keys_allow_freshness_and_group_directory_without_retirement_authority() {
    let target = id();
    let other_tenant = IndexId {
        tenant: "other-tenant".into(),
        index: "index".into(),
    };
    let other_index = IndexId {
        tenant: "tenant".into(),
        index: "other-index".into(),
    };

    let cases: Vec<(&str, String, Result<(), LayoutError>, bool)> = vec![
        (
            "freshness_head",
            "v1/tenants/tenant/indexes/index/snapshot-freshness/head".into(),
            Ok(()),
            true,
        ),
        (
            "freshness_bitmap_epoch_1",
            format!("v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/00000000000000000001/{UUID}"),
            Ok(()),
            true,
        ),
        (
            "group_directory_head",
            "v1/tenants/tenant/group-directories/index/head".into(),
            Ok(()),
            true,
        ),
        (
            "group_directory_manifest",
            format!("v1/tenants/tenant/group-directories/index/{UUID}/manifest"),
            Ok(()),
            true,
        ),
        (
            "rebalance_idempotency_receipt",
            format!("v1/tenants/tenant/indexes/index/rebalance-idempotency/{UUID}"),
            Ok(()),
            true,
        ),
        (
            "rebalance_idempotency_extra_segment",
            format!("v1/tenants/tenant/indexes/index/rebalance-idempotency/{UUID}/extra"),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "rebalance_idempotency_invalid_chars",
            "v1/tenants/tenant/indexes/index/rebalance-idempotency/bad:id".into(),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "rebalance_idempotency_oversized_write_id",
            format!("v1/tenants/tenant/indexes/index/rebalance-idempotency/{}", "a".repeat(129)),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_bitmap_epoch_zero",
            format!("v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/00000000000000000000/{UUID}"),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_bitmap_unpadded_epoch",
            format!("v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/1/{UUID}"),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_bitmap_non_digit_epoch",
            format!("v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/0000000000000000000a/{UUID}"),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_bitmap_uppercase_uuid",
            "v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/00000000000000000001/550E8400-E29B-41D4-A716-446655440000".into(),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_head_extra_segment",
            "v1/tenants/tenant/indexes/index/snapshot-freshness/head/extra".into(),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "freshness_bitmap_extra_segment",
            format!("v1/tenants/tenant/indexes/index/snapshot-freshness/bitmaps/00000000000000000001/{UUID}/extra"),
            Err(invalid("invalid scoped retirement object reference")),
            false,
        ),
        (
            "group_directory_manifest_extra_segment",
            format!("v1/tenants/tenant/group-directories/index/{UUID}/manifest/extra"),
            Err(LayoutError::Unauthorized),
            false,
        ),
    ];

    for (name, key, expected_enc, check_scope_and_retirement) in cases {
        assert_eq!(
            s3v_format::layout::validate_encryption_object_key(&target, &key),
            expected_enc,
            "case {name}: validate_encryption_object_key mismatch for {key}"
        );
        if check_scope_and_retirement {
            assert_eq!(
                encryption_context(&key).unwrap(),
                ScopedContext {
                    index: target.clone(),
                    object_key: key.clone(),
                },
                "case {name}: encryption_context mismatch"
            );
            assert_eq!(
                s3v_format::layout::validate_encryption_object_key(&other_tenant, &key),
                Err(LayoutError::Unauthorized),
                "case {name}: cross-tenant must fail Unauthorized"
            );
            assert_eq!(
                s3v_format::layout::validate_encryption_object_key(&other_index, &key),
                Err(LayoutError::Unauthorized),
                "case {name}: cross-index must fail Unauthorized"
            );
            let obj = ObjectRef {
                key: key.clone(),
                sha256: "a".repeat(64),
                bytes: 64,
            };
            assert!(
                scoped_retirement_path(&target, &obj).is_err(),
                "case {name}: scoped_retirement_path must forbid {key}"
            );
        }
    }
}
