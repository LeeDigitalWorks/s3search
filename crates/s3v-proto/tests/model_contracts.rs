use s3v_proto::model::*;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::hash::Hash;

fn round_trip<T>(value: &T) -> Value
where
    T: Serialize + DeserializeOwned,
{
    let encoded = serde_json::to_value(value).expect("serialize contract value");
    let decoded: T = serde_json::from_value(encoded.clone()).expect("deserialize contract value");
    assert_eq!(serde_json::to_value(&decoded).unwrap(), encoded);
    encoded
}

fn require_eq<T: Eq>() {}
fn require_copy<T: Copy>() {}
fn require_hash<T: Hash>() {}
fn require_ord<T: Ord>() {}

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    }
}

fn index() -> IndexId {
    IndexId {
        tenant: "tenant-a".into(),
        index: "index-b".into(),
    }
}

fn object(key: &str) -> ObjectRef {
    ObjectRef {
        key: key.into(),
        sha256: "abc123".into(),
        bytes: 42,
    }
}

fn manifest(generation: u64) -> ManifestRef {
    ManifestRef {
        format_version: FORMAT_VERSION,
        generation,
        indexed_through: 9,
        object: object("manifests/00000000000000000007"),
    }
}

fn snapshot() -> Snapshot {
    Snapshot {
        wal_floor: 3,
        schema: schema(),
        cursor: 9,
        wal: vec![WalRef {
            object: object("wal/00000000000000000009"),
            token: CommitToken {
                first_sequence: 8,
                last_sequence: 9,
            },
            request_id: "request-a".into(),
            digest: "digest-a".into(),
            slot: None,
        }],
        manifest: Some(manifest(7)),
        slot_cut: None,
    }
}

#[test]
fn constants_retain_their_published_values() {
    assert_eq!(FORMAT_VERSION, 1);
    assert_eq!(MAX_BATCH_BYTES, 1024 * 1024);
    assert_eq!(MAX_MUTATIONS, 256);
    assert_eq!(MAX_WAL_BATCHES, 256);
    assert_eq!(MAX_TAIL_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_MANIFEST_GENERATIONS, 256);
    assert_eq!(MAX_JOBS, 64);
    assert_eq!(MAX_PIN_SLOTS, 128);
}

#[test]
fn primitive_json_layout_defaults_and_reexports_remain_compatible() {
    let id = index();
    let root_export: s3v_proto::IndexId = id.clone();
    assert_eq!(root_export, id);
    assert_eq!(
        serde_json::to_string(&id).unwrap(),
        r#"{"tenant":"tenant-a","index":"index-b"}"#
    );
    assert_eq!(
        serde_json::to_string(&schema()).unwrap(),
        r#"{"version":1,"dimension":2,"metric":"cosine"}"#
    );
    let error =
        serde_json::from_str::<IndexId>(r#"{"tenant":"tenant-a","index":"index-b","extra":true}"#)
            .unwrap_err();
    assert!(error.to_string().contains("unknown field `extra`"));

    let document: Document = serde_json::from_value(json!({
        "key": "doc-a",
        "vector": [1.0, -0.25]
    }))
    .unwrap();
    assert_eq!(document.metadata, BTreeMap::new());
    assert_eq!(document.text, None);
    assert_eq!(
        serde_json::to_string(&document).unwrap(),
        r#"{"key":"doc-a","vector":[1.0,-0.25],"metadata":{},"text":null}"#
    );
}

#[test]
fn snapshot_requires_explicit_frontier_fields() {
    let origin = json!({
        "wal_floor": 0,
        "schema": schema(),
        "cursor": 0,
        "wal": [],
        "manifest": null
    });
    let snapshot: Snapshot = serde_json::from_value(origin.clone()).unwrap();
    assert_eq!(snapshot.wal_floor, 0);
    assert_eq!(snapshot.cursor, 0);
    assert!(snapshot.wal.is_empty());
    assert!(snapshot.manifest.is_none());
    for field in ["wal_floor", "manifest"] {
        let mut missing = origin.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<Snapshot>(missing).is_err(),
            "{field}"
        );
    }
}

#[test]
fn wal_and_canonical_document_records_round_trip() {
    let mut metadata = BTreeMap::new();
    metadata.insert("rank".into(), json!(2));
    metadata.insert("enabled".into(), json!(true));
    let document = Document {
        key: "doc-a".into(),
        vector: vec![1.0, -0.25],
        metadata,
        text: Some("body".into()),
    };
    assert_eq!(
        serde_json::to_string(&document).unwrap(),
        r#"{"key":"doc-a","vector":[1.0,-0.25],"metadata":{"enabled":true,"rank":2},"text":"body"}"#
    );

    let upsert = Mutation::Upsert {
        document: document.clone(),
    };
    assert_eq!(round_trip(&upsert)["op"], json!("upsert"));
    let delete = Mutation::Delete {
        key: "doc-a".into(),
    };
    assert_eq!(round_trip(&delete), json!({"op": "delete", "key": "doc-a"}));
    let record = VersionedDocument {
        sequence: 9,
        document: document.clone(),
    };
    assert_eq!(round_trip(&record)["sequence"], json!(9));
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: index(),
        schema_version: FORMAT_VERSION,
        request_id: "request-a".into(),
        mutations: vec![upsert, delete],
    };
    assert_eq!(round_trip(&batch)["mutations"].as_array().unwrap().len(), 2);

    for (metric, encoded) in [(Metric::Cosine, "cosine"), (Metric::Euclidean, "euclidean")] {
        assert_eq!(
            serde_json::to_string(&metric).unwrap(),
            format!("\"{encoded}\"")
        );
    }
}

#[test]
fn lifecycle_recovery_and_retirement_records_round_trip_complete_graphs() {
    let base = JobBase {
        schema: schema(),
        cursor: 9,
        manifest: Some(manifest(7)),
        expected_generation: 7,
        slot_cut: None,
    };
    let claim = JobClaim {
        owner: "worker-a".into(),
        epoch: 4,
        expires_at_ms: 1_000,
    };
    let record = JobRecord {
        job_id: "job-a".into(),
        phase: JobPhase::Completed,
        base: base.clone(),
        claim: Some(claim.clone()),
        completed: Some(manifest(8)),
        failure: None,
    };
    assert_eq!(round_trip(&record)["phase"], json!("completed"));

    let token = JobToken {
        index: index(),
        job_id: "job-a".into(),
        owner: "worker-a".into(),
        epoch: 4,
    };
    let claimed = ClaimedJob {
        record: record.clone(),
        token,
        snapshot: snapshot(),
    };
    assert_eq!(round_trip(&claimed)["record"]["job_id"], json!("job-a"));

    let pin = PinToken {
        index: index(),
        pin_id: "pin-a".into(),
        slot: 2,
        epoch: 4,
        kind: PinKind::Reader,
        expires_at_ms: 1_200,
    };
    let snapshot_pin = SnapshotPin {
        token: pin,
        snapshot: snapshot(),
    };
    assert_eq!(round_trip(&snapshot_pin)["token"]["kind"], json!("reader"));

    writer_and_reference_contracts();
    let ticket = RetirementTicket {
        next_object: 1,
        kind: RetirementKind::WalCompaction,
        ticket_id: "ticket-a".into(),
        index: index(),
        revision: 12,
        wal_floor: 9,
        generations: vec![7, 8],
        objects: vec![object("wal/00000000000000000009")],
        completed: false,
    };
    assert_eq!(round_trip(&ticket)["kind"], json!("wal_compaction"));

    let view = LifecycleView {
        revision: 12,
        pending_tickets: vec![ticket],
        current: snapshot(),
        retained_manifests: vec![manifest(7), manifest(8)],
        jobs: vec![JobView {
            record,
            snapshot: Some(snapshot()),
        }],
        pins: vec![snapshot_pin],
    };
    assert_eq!(round_trip(&view)["revision"], json!(12));

    let retirement = ResourceRetirement {
        index: index(),
        retired_at_ms: 1_300,
    };
    assert_eq!(round_trip(&retirement)["retired_at_ms"], json!(1_300));

    for failure in [
        JobFailure::ResourceRetired,
        JobFailure::GenerationConflict,
        JobFailure::InvalidOutput,
        JobFailure::Dependency,
        JobFailure::Capacity,
    ] {
        let failed = JobRecord {
            phase: JobPhase::Failed,
            completed: None,
            failure: Some(failure),
            ..record_for_failure(base.clone(), claim.clone())
        };
        assert_eq!(round_trip(&failed)["phase"], json!("failed"));
    }
    for (kind, expected) in [
        (RetirementKind::WalCompaction, "wal_compaction"),
        (RetirementKind::Manifests, "manifests"),
    ] {
        assert_eq!(
            serde_json::to_string(&kind).unwrap(),
            format!("\"{expected}\"")
        );
    }
    assert_eq!(
        serde_json::to_string(&PinKind::Checkpoint).unwrap(),
        "\"checkpoint\""
    );
}

fn record_for_failure(base: JobBase, claim: JobClaim) -> JobRecord {
    JobRecord {
        job_id: "job-failed".into(),
        phase: JobPhase::Queued,
        base,
        claim: Some(claim),
        completed: None,
        failure: None,
    }
}

fn writer_and_reference_contracts() {
    assert_eq!(round_trip(&schema())["metric"], json!("cosine"));
    assert_eq!(round_trip(&index())["tenant"], json!("tenant-a"));
    assert_eq!(round_trip(&object("objects/a"))["bytes"], json!(42));
    assert_eq!(round_trip(&manifest(7))["format_version"], json!(1));
    assert_eq!(round_trip(&snapshot())["wal_floor"], json!(3));

    let token = CommitToken {
        first_sequence: 8,
        last_sequence: 9,
    };
    assert_eq!(round_trip(&token)["last_sequence"], json!(9));
    let reference = WalRef {
        object: object("wal/00000000000000000009"),
        token,
        request_id: "request-a".into(),
        digest: "digest-a".into(),
        slot: None,
    };
    assert_eq!(round_trip(&reference)["request_id"], json!("request-a"));
    let writer = WriterToken {
        owner: "writer-a".into(),
        epoch: 4,
    };
    assert_eq!(round_trip(&writer)["epoch"], json!(4));
}

#[test]
fn derived_traits_needed_by_existing_callers_are_preserved() {
    require_eq::<IndexId>();
    require_ord::<IndexId>();
    require_hash::<IndexId>();
    require_eq::<Metric>();
    require_copy::<Metric>();
    require_hash::<Metric>();
    require_eq::<IndexSchema>();
    require_hash::<IndexSchema>();
    require_eq::<ObjectRef>();
    require_hash::<ObjectRef>();
    require_eq::<CommitToken>();
    require_hash::<CommitToken>();
    require_eq::<WalRef>();
    require_hash::<WalRef>();
    require_eq::<WriterToken>();
    require_eq::<ManifestRef>();
    require_hash::<ManifestRef>();
    require_eq::<JobPhase>();
    require_copy::<JobPhase>();
    require_eq::<JobFailure>();
    require_copy::<JobFailure>();
    require_eq::<JobBase>();
    require_eq::<JobClaim>();
    require_eq::<JobRecord>();
    require_eq::<JobToken>();
    require_eq::<PinKind>();
    require_copy::<PinKind>();
    require_eq::<PinToken>();
    require_eq::<RetirementTicket>();
    require_eq::<RetirementKind>();
    require_copy::<RetirementKind>();
    require_eq::<ResourceRetirement>();
}
