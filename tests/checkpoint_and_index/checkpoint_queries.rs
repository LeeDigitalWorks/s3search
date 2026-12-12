use s3search::{
    Error,
    model::*,
    query::{exact_search, replay, replay_from, validate_snapshot_membership},
};
use std::collections::BTreeMap;
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 1,
        metric: Metric::Euclidean,
    }
}
fn object(key: &str) -> ObjectRef {
    ObjectRef {
        key: key.into(),
        sha256: "a".repeat(64),
        bytes: 200,
    }
}
fn fixture() -> (Snapshot, Vec<WalBatch>, BTreeMap<String, VersionedDocument>) {
    let document = |key: &str, value: f32| Document {
        key: key.into(),
        vector: vec![value],
        text: Some("synthetic".into()),
        metadata: BTreeMap::new(),
    };
    let records = BTreeMap::from([
        (
            "a".into(),
            VersionedDocument {
                sequence: 1,
                document: document("a", 1.),
            },
        ),
        (
            "b".into(),
            VersionedDocument {
                sequence: 2,
                document: document("b", 2.),
            },
        ),
    ]);
    let batches = vec![WalBatch {
        format_version: 1,
        schema_version: 1,
        index: IndexId {
            tenant: "synthetic".into(),
            index: "compacted".into(),
        },
        request_id: "tail".into(),
        mutations: vec![
            Mutation::Delete { key: "a".into() },
            Mutation::Upsert {
                document: document("b", 4.),
            },
        ],
    }];
    let snapshot = Snapshot {
        schema: schema(),
        cursor: 4,
        wal_floor: 2,
        manifest: Some(ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 2,
            object: object("manifest/synthetic"),
        }),
        wal: vec![WalRef {
            object: object("wal/tail"),
            request_id: "tail".into(),
            digest: "b".repeat(64),
            slot: None,
            token: CommitToken {
                first_sequence: 3,
                last_sequence: 4,
            },
        }],
        slot_cut: None,
    };
    (snapshot, batches, records)
}
#[test]
fn compacted_checkpoint_replays_replacement_and_delete_with_original_sequences() {
    let (snapshot, batches, records) = fixture();
    validate_snapshot_membership(&snapshot).unwrap();
    let restored = replay_from(&snapshot, &batches, 2, records).unwrap();
    assert_eq!(restored.len(), 1);
    assert_eq!(restored["b"].document.vector, vec![4.]);
    assert_eq!(restored["b"].sequence, 4);
    let hits = exact_search(&schema(), &restored, &[3.], 1, None).unwrap();
    assert_eq!(
        (hits[0].key.as_str(), hits[0].distance, hits[0].sequence),
        ("b", 1., 4)
    );
}
#[test]
fn compacted_empty_tail_retains_checkpoint_and_full_replay_rejects_missing_prefix() {
    let (mut snapshot, _, records) = fixture();
    snapshot.cursor = 2;
    snapshot.wal.clear();
    validate_snapshot_membership(&snapshot).unwrap();
    assert_eq!(
        replay_from(&snapshot, &[], 2, records.clone()).unwrap(),
        records
    );
    assert!(matches!(replay(&snapshot, &[]), Err(Error::Corrupt(_))));
}
#[test]
fn retained_membership_rejects_floor_and_chain_corruption() {
    for name in [
        "floor_above_cursor",
        "manifest_below_floor",
        "no_manifest",
        "gap",
        "token_count",
        "does_not_reach",
        "duplicate_request",
        "bad_hash",
        "bad_path",
        "bad_bytes",
        "interior_watermark",
    ] {
        let (mut snapshot, _, _) = fixture();
        match name {
            "floor_above_cursor" => snapshot.wal_floor = 5,
            "manifest_below_floor" => snapshot.manifest.as_mut().unwrap().indexed_through = 1,
            "no_manifest" => snapshot.manifest = None,
            "gap" => snapshot.wal[0].token.first_sequence = 4,
            "token_count" => snapshot.wal[0].token.last_sequence = 259,
            "does_not_reach" => snapshot.cursor = 5,
            "duplicate_request" => {
                let mut next = snapshot.wal[0].clone();
                next.token = CommitToken {
                    first_sequence: 5,
                    last_sequence: 5,
                };
                snapshot.wal.push(next);
                snapshot.cursor = 5;
            }
            "bad_hash" => snapshot.wal[0].digest = "not_hash".into(),
            "bad_path" => snapshot.wal[0].object.key = "../escape".into(),
            "bad_bytes" => snapshot.wal[0].object.bytes = 0,
            "interior_watermark" => snapshot.manifest.as_mut().unwrap().indexed_through = 3,
            _ => unreachable!(),
        }
        assert!(
            matches!(
                validate_snapshot_membership(&snapshot),
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
}
#[test]
fn checkpoint_below_floor_fails_even_when_tail_is_otherwise_contiguous() {
    let (mut snapshot, batches, _) = fixture();
    snapshot.wal_floor = 3;
    assert!(matches!(
        replay_from(&snapshot, &batches, 2, BTreeMap::new()),
        Err(Error::Corrupt(_))
    ));
}
#[test]
fn explicit_empty_snapshot_requires_frontier_fields_and_replays_empty() {
    let old = serde_json::json!({"schema":{"version":1,"dimension":1,"metric":"euclidean"},"cursor":0,"wal":[],"manifest":null});
    assert!(serde_json::from_value::<Snapshot>(old.clone()).is_err());
    let mut explicit = old;
    explicit["wal_floor"] = serde_json::json!(0);
    let snapshot: Snapshot = serde_json::from_value(explicit.clone()).unwrap();
    assert_eq!(snapshot.wal_floor, 0);
    assert!(snapshot.manifest.is_none());
    validate_snapshot_membership(&snapshot).unwrap();
    assert!(replay(&snapshot, &[]).unwrap().is_empty());
    for field in ["wal_floor", "manifest"] {
        let mut incomplete = explicit.clone();
        incomplete.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<Snapshot>(incomplete).is_err(),
            "{field}"
        );
    }
}
proptest::proptest! {
    #[test]
    fn checkpoint_only_snapshot_survives_arbitrary_compacted_cursor(cursor in 1u64..=u64::MAX) {
        let mut snapshot=fixture().0;
        snapshot.cursor=cursor;snapshot.wal_floor=cursor;snapshot.wal.clear();snapshot.manifest.as_mut().unwrap().indexed_through=cursor;
        validate_snapshot_membership(&snapshot).unwrap();
        proptest::prop_assert!(replay_from(&snapshot,&[],cursor,BTreeMap::new()).unwrap().is_empty());
    }
}

#[test]
fn compacted_replay_requires_the_selected_checkpoint_identity() {
    for name in ["missing", "different_watermark", "unsupported_format"] {
        let (mut snapshot, batches, records) = fixture();
        match name {
            "missing" => snapshot.manifest = None,
            "different_watermark" => snapshot.manifest.as_mut().unwrap().indexed_through = 3,
            "unsupported_format" => snapshot.manifest.as_mut().unwrap().format_version = 99,
            _ => unreachable!(),
        }
        assert!(
            matches!(
                replay_from(&snapshot, &batches, 2, records),
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
}
