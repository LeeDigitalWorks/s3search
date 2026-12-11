use proptest::prelude::*;
use s3search::Error;
use s3search::model::*;
use s3search::query::*;
use serde_json::json;
use std::collections::BTreeMap;

fn schema(metric: Metric) -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric,
    }
}
fn document(key: &str, vector: Vec<f32>) -> Document {
    Document {
        key: key.into(),
        vector,
        metadata: BTreeMap::new(),
        text: None,
    }
}
fn record(key: &str, vector: Vec<f32>) -> VersionedDocument {
    VersionedDocument {
        sequence: 1,
        document: document(key, vector),
    }
}
fn batch(request: &str, mutations: Vec<Mutation>) -> WalBatch {
    WalBatch {
        format_version: 1,
        index: IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        },
        schema_version: 1,
        request_id: request.into(),
        mutations,
    }
}
fn snapshot(batches: &[WalBatch]) -> Snapshot {
    let mut cursor = 0;
    let wal = batches
        .iter()
        .map(|batch| {
            let first_sequence = cursor + 1;
            cursor += batch.mutations.len() as u64;
            WalRef {
                object: ObjectRef {
                    key: "wal/object".into(),
                    bytes: serde_json::to_vec(batch).unwrap().len() as u64,
                    sha256: "checksum".into(),
                },
                token: CommitToken {
                    first_sequence,
                    last_sequence: cursor,
                },
                request_id: batch.request_id.clone(),
                digest: "digest".into(),
                slot: None,
            }
        })
        .collect();
    Snapshot {
        wal_floor: 0,
        schema: schema(Metric::Cosine),
        cursor,
        wal,
        manifest: None,
        slot_cut: None,
    }
}
fn upsert(key: &str, vector: Vec<f32>) -> Mutation {
    Mutation::Upsert {
        document: document(key, vector),
    }
}

#[test]
fn vectors_and_schema_limits() {
    for (name, vector, expected) in [
        ("normal", vec![1., 2.], true),
        ("empty", vec![], false),
        ("short", vec![1.], false),
        ("long", vec![1., 2., 3.], false),
        ("zero_cosine", vec![0., -0.], false),
        ("nan", vec![f32::NAN, 1.], false),
        ("positive_infinite", vec![f32::INFINITY, 1.], false),
        ("negative_infinite", vec![1., f32::NEG_INFINITY], false),
        ("tiny_finite", vec![f32::from_bits(1), 0.], true),
        ("large_finite", vec![f32::MAX, f32::MAX], true),
    ] {
        let result = validate_vector(&schema(Metric::Cosine), &vector);
        assert_eq!(result.is_ok(), expected, "{name}");
        if !expected {
            assert!(matches!(result, Err(Error::Invalid(_))), "{name}");
        }
    }
    assert!(validate_vector(&schema(Metric::Euclidean), &[0., 0.]).is_ok());
    for (dimension, valid) in [
        (0, false),
        (1, true),
        (4095, true),
        (4096, true),
        (4097, false),
    ] {
        assert_eq!(
            validate_schema(&IndexSchema {
                dimension,
                ..schema(Metric::Cosine)
            })
            .is_ok(),
            valid,
            "dimension {dimension}"
        );
    }
    assert!(matches!(
        validate_schema(&IndexSchema {
            version: 2,
            ..schema(Metric::Cosine)
        }),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn identifiers_are_path_safe_and_bounded() {
    for (id, valid) in [
        ("", false),
        ("a", true),
        ("A-9_", true),
        ("../x", false),
        ("a/b", false),
        ("a.b", false),
        ("é", false),
        ("a b", false),
    ] {
        assert_eq!(validate_key(id).is_ok(), valid, "{id:?}");
    }
    for (length, valid) in [(255, true), (256, true), (257, false)] {
        assert_eq!(validate_key(&"a".repeat(length)).is_ok(), valid, "{length}");
    }
    for (length, valid) in [(127, true), (128, true), (129, false)] {
        assert_eq!(
            validate_request_id(&"a".repeat(length)).is_ok(),
            valid,
            "request {length}"
        );
        assert_eq!(
            validate_id(&IndexId {
                tenant: "a".repeat(length),
                index: "index".into()
            })
            .is_ok(),
            valid,
            "tenant {length}"
        );
    }
}

#[test]
fn mutation_and_document_limits() {
    let s = schema(Metric::Cosine);
    for (count, valid) in [
        (0, false),
        (1, true),
        (255, true),
        (256, true),
        (257, false),
    ] {
        assert_eq!(
            validate_mutations(&s, &vec![Mutation::Delete { key: "key".into() }; count]).is_ok(),
            valid,
            "count {count}"
        );
    }
    for (length, valid) in [
        (MAX_TEXT_BYTES - 1, true),
        (MAX_TEXT_BYTES, true),
        (MAX_TEXT_BYTES + 1, false),
    ] {
        let mut d = document("a", vec![1., 0.]);
        d.text = Some("t".repeat(length));
        assert_eq!(
            validate_mutations(&s, &[Mutation::Upsert { document: d }]).is_ok(),
            valid,
            "text {length}"
        );
    }
    for (name, value, valid) in [
        ("null", json!(null), true),
        ("bool", json!(true), true),
        ("number", json!(4), true),
        ("string", json!("four"), true),
        ("array", json!([1]), false),
        ("object", json!({"x":1}), false),
    ] {
        let mut d = document("a", vec![1., 0.]);
        d.metadata.insert("field".into(), value);
        assert_eq!(
            validate_mutations(&s, &[Mutation::Upsert { document: d }]).is_ok(),
            valid,
            "metadata {name}"
        );
    }
    for (count, valid) in [(31, true), (32, true), (33, false)] {
        let mut d = document("a", vec![1., 0.]);
        d.metadata = (0..count)
            .map(|i| (format!("field{i}"), json!(i)))
            .collect();
        assert_eq!(
            validate_mutations(&s, &[Mutation::Upsert { document: d }]).is_ok(),
            valid,
            "metadata count {count}"
        );
    }
    // Encoded object has 12 bytes of key/quote punctuation.
    for (length, valid) in [
        (MAX_METADATA_BYTES - 13, true),
        (MAX_METADATA_BYTES - 12, true),
        (MAX_METADATA_BYTES - 11, false),
    ] {
        let mut d = document("a", vec![1., 0.]);
        d.metadata.insert("field".into(), json!("a".repeat(length)));
        assert_eq!(
            validate_mutations(&s, &[Mutation::Upsert { document: d }]).is_ok(),
            valid,
            "encoded metadata {length}"
        );
    }
    let mut d = document("a", vec![1., 0.]);
    d.text = Some("a".repeat(MAX_TEXT_BYTES));
    assert!(matches!(
        validate_mutations(&s, &vec![Mutation::Upsert { document: d }; 17]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn ordered_replacements_deletes_and_original_vectors() {
    let original = vec![3., 4.];
    let batches = vec![
        batch(
            "one",
            vec![
                upsert("a", vec![1., 0.]),
                upsert("a", vec![0., 1.]),
                upsert("b", vec![1., 1.]),
            ],
        ),
        batch(
            "two",
            vec![
                Mutation::Delete { key: "a".into() },
                upsert("a", original.clone()),
                Mutation::Delete { key: "b".into() },
            ],
        ),
    ];
    let records = replay(&snapshot(&batches), &batches).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records["a"].document.vector, original);
    assert_eq!(records["a"].sequence, 5);
    assert!(replay(&snapshot(&[]), &[]).unwrap().is_empty());
}

#[test]
fn corrupted_replay_is_rejected() {
    let valid = vec![
        batch("one", vec![upsert("a", vec![1., 0.])]),
        batch("two", vec![upsert("b", vec![0., 1.])]),
    ];
    for name in [
        "gap",
        "count",
        "cursor",
        "request",
        "duplicate",
        "format",
        "schema",
        "index",
        "vector",
        "zero_bytes",
        "large_bytes",
        "missing_batch",
    ] {
        let mut batches = valid.clone();
        let mut snap = snapshot(&batches);
        match name {
            "gap" => snap.wal[1].token.first_sequence = 3,
            "count" => snap.wal[1].token.last_sequence = 3,
            "cursor" => snap.cursor = 3,
            "request" => batches[1].request_id = "wrong".into(),
            "duplicate" => {
                batches[1].request_id = "one".into();
                snap.wal[1].request_id = "one".into();
            }
            "format" => batches[1].format_version = 2,
            "schema" => batches[1].schema_version = 2,
            "index" => batches[1].index.index = "other".into(),
            "vector" => batches[1].mutations = vec![upsert("b", vec![0., 0.])],
            "zero_bytes" => snap.wal[1].object.bytes = 0,
            "large_bytes" => {
                snap.wal[1].object.bytes = s3search::storage::MAX_OBJECT_BYTES as u64 + 1
            }
            "missing_batch" => {
                batches.pop();
            }
            _ => unreachable!(),
        }
        assert!(
            matches!(replay(&snap, &batches), Err(Error::Corrupt(_))),
            "{name}"
        );
    }
}

#[test]
fn replay_encoded_envelope_and_aggregate_limits() {
    let batch = batch("one", vec![upsert("a", vec![1., 0.])]);
    let batches = vec![batch];
    let mut snap = snapshot(&batches);
    snap.wal[0].object.bytes = s3search::storage::MAX_OBJECT_BYTES as u64;
    assert!(replay(&snap, &batches).is_ok());
    let batches: Vec<_> = (0..17)
        .map(|i| self::batch(&format!("request{i}"), vec![upsert("a", vec![1., 0.])]))
        .collect();
    let mut snap = snapshot(&batches);
    for reference in &mut snap.wal {
        reference.object.bytes = s3search::storage::MAX_OBJECT_BYTES as u64;
    }
    assert!(matches!(replay(&snap, &batches), Err(Error::Corrupt(_))));
    let batches: Vec<_> = (0..257)
        .map(|i| self::batch(&format!("request{i}"), vec![upsert("a", vec![1., 0.])]))
        .collect();
    assert!(matches!(
        replay(&snapshot(&batches), &batches),
        Err(Error::Corrupt(_))
    ));
}

#[test]
fn metrics_have_explicit_distances_and_deterministic_ties() {
    for (metric, vector, candidate, expected) in [
        (Metric::Euclidean, vec![0., 0.], vec![3., 4.], 5.),
        (Metric::Cosine, vec![2., 0.], vec![4., 0.], 0.),
        (Metric::Cosine, vec![1., 0.], vec![0., 3.], 1.),
        (Metric::Cosine, vec![1., 0.], vec![-3., 0.], 2.),
    ] {
        let records = BTreeMap::from([
            ("b".into(), record("b", candidate.clone())),
            ("a".into(), record("a", candidate)),
        ]);
        let hits = exact_search(&schema(metric), &records, &vector, 2, None).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["a", "b"]
        );
        assert!((hits[0].distance - expected).abs() < 1e-12);
    }
    for value in [f32::MAX, f32::from_bits(1)] {
        let records = BTreeMap::from([("a".into(), record("a", vec![value, 0.]))]);
        assert_eq!(
            exact_search(&schema(Metric::Cosine), &records, &[value, 0.], 1, None).unwrap()[0]
                .distance,
            0.
        );
    }
}

#[test]
fn exact_top_k_replaces_a_worse_hit_and_keeps_the_first_tied_key() {
    let records = BTreeMap::from([
        ("a".into(), record("a", vec![3., 0.])),
        ("b".into(), record("b", vec![2., 0.])),
        ("c".into(), record("c", vec![1., 0.])),
        ("d".into(), record("d", vec![-2., 0.])),
    ]);
    let hits = exact_search(&schema(Metric::Euclidean), &records, &[0., 0.], 2, None).unwrap();
    assert_eq!(
        hits.iter()
            .map(|hit| (hit.key.as_str(), hit.distance))
            .collect::<Vec<_>>(),
        [("c", 1.), ("b", 2.)]
    );
}

#[test]
fn filters_apply_before_top_k_and_missing_is_not_null() {
    let mut records = BTreeMap::from([
        ("a".into(), record("a", vec![1., 0.])),
        ("b".into(), record("b", vec![0., 1.])),
        ("c".into(), record("c", vec![-1., 0.])),
    ]);
    records
        .get_mut("c")
        .unwrap()
        .document
        .metadata
        .insert("group".into(), json!("wanted"));
    let filter = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "group".into(),
                value: json!("wanted"),
            },
            Filter::Or {
                filters: vec![
                    Filter::Eq {
                        field: "group".into(),
                        value: json!("other"),
                    },
                    Filter::Eq {
                        field: "group".into(),
                        value: json!("wanted"),
                    },
                ],
            },
        ],
    };
    assert_eq!(
        exact_search(
            &schema(Metric::Cosine),
            &records,
            &[1., 0.],
            1,
            Some(&filter)
        )
        .unwrap()[0]
            .key,
        "c"
    );
    assert!(
        exact_search(
            &schema(Metric::Cosine),
            &records,
            &[1., 0.],
            1,
            Some(&Filter::Eq {
                field: "missing".into(),
                value: Value::Null
            })
        )
        .unwrap()
        .is_empty()
    );
}
use serde_json::Value;

#[test]
fn filter_and_query_limits() {
    let eq = Filter::Eq {
        field: "x".into(),
        value: json!(1),
    };
    for (children, valid) in [(62, true), (63, true), (64, false)] {
        assert_eq!(
            validate_filter(&Filter::And {
                filters: vec![eq.clone(); children]
            })
            .is_ok(),
            valid,
            "filter nodes {children}"
        );
    }
    for (depth, valid) in [(7, true), (8, true), (9, false)] {
        let mut filter = eq.clone();
        for _ in 1..depth {
            filter = Filter::And {
                filters: vec![filter],
            };
        }
        assert_eq!(validate_filter(&filter).is_ok(), valid, "depth {depth}");
    }
    for filter in [
        Filter::And { filters: vec![] },
        Filter::Or { filters: vec![] },
        Filter::Eq {
            field: "x".into(),
            value: json!([1]),
        },
    ] {
        assert!(matches!(validate_filter(&filter), Err(Error::Invalid(_))));
    }
    for (top_k, valid) in [(0, false), (1, true), (99, true), (100, true), (101, false)] {
        assert_eq!(
            exact_search(
                &schema(Metric::Cosine),
                &BTreeMap::new(),
                &[1., 0.],
                top_k,
                None
            )
            .is_ok(),
            valid,
            "top_k {top_k}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(proptest::test_runner::FileFailurePersistence::Direct("tests/query.proptest-regressions"))),
        ..ProptestConfig::default()
    })]
    #[test]
    fn euclidean_self_distance_and_original_values(x in -1e20f32..1e20f32,y in -1e20f32..1e20f32) {
        let vector=vec![x,y];
        let records=BTreeMap::from([("a".into(),record("a",vector.clone()))]);
        let hits=exact_search(&schema(Metric::Euclidean),&records,&vector,1,None).unwrap();
        prop_assert_eq!(hits[0].distance,0.);
        prop_assert_eq!(&records["a"].document.vector,&vector);
    }
    #[test]
    fn arbitrary_float_input_never_panics(vector in prop::collection::vec(any::<f32>(),0..8)) {
        let _=validate_vector(&schema(Metric::Cosine),&vector);
        let _=exact_search(&schema(Metric::Cosine),&BTreeMap::new(),&vector,1,None);
    }
    #[test]
    fn ordered_deletes_obey_reference_model(events in prop::collection::vec((0u8..4,any::<bool>()),1..100)) {
        let mut expected=BTreeMap::new();
        let mutations=events.iter().enumerate().map(|(i,(key,delete))| {
            let key=format!("key{key}");
            if *delete { expected.remove(&key); Mutation::Delete { key } }
            else { expected.insert(key.clone(),i as u64+1); upsert(&key,vec![1.,0.]) }
        }).collect();
        let batches=vec![batch("request",mutations)];
        let actual=replay(&snapshot(&batches),&batches).unwrap();
        prop_assert_eq!(actual.into_iter().map(|(k,v)|(k,v.sequence)).collect::<BTreeMap<_,_>>(),expected);
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(proptest::test_runner::FileFailurePersistence::Direct("tests/query.proptest-regressions"))),
        ..ProptestConfig::default()
    })]
    #[test]
    fn checkpoint_tail_obeys_independent_sequence_model(events in prop::collection::vec((0u8..4,any::<bool>()),1..100), split in 0usize..101) {
        let split=split%(events.len()+1);
        let mut base=BTreeMap::new();
        let mut expected=BTreeMap::new();
        let mut batches=Vec::new();
        for (i,(key,delete)) in events.iter().enumerate() {
            let key=format!("key{key}");
            let mutation=if *delete {
                expected.remove(&key);
                Mutation::Delete {key}
            } else {
                expected.insert(key.clone(),VersionedDocument {sequence:i as u64+1,document:document(&key,vec![1.,0.])});
                upsert(&key,vec![1.,0.])
            };
            batches.push(batch(&format!("request{i}"),vec![mutation]));
            if i+1==split {base=expected.clone();}
        }
        let mut tail=snapshot(&batches);
        tail.wal=tail.wal.split_off(split);
        let actual=replay_from(&tail,&batches[split..],split as u64,base).unwrap();
        prop_assert_eq!(actual,expected);
    }
}

#[test]
fn numeric_filter_equality_preserves_integer_precision_and_native_typed_equality() {
    for (name, left, right, expected) in [
        ("one", json!(1), json!(1.0), true),
        ("negative", json!(-1), json!(-1.0), true),
        ("negative_zero", json!(0), json!(-0.0), true),
        ("fractional", json!(1), json!(1.5), false),
        (
            "large_exact",
            json!(9_007_199_254_740_992u64),
            json!(9_007_199_254_740_992.0),
            true,
        ),
        (
            "large_adjacent",
            json!(9_007_199_254_740_993u64),
            json!(9_007_199_254_740_992.0),
            false,
        ),
        (
            "signed_max_rounded",
            json!(i64::MAX),
            json!(9_223_372_036_854_775_808.0),
            false,
        ),
        (
            "signed_min",
            json!(i64::MIN),
            json!(-9_223_372_036_854_775_808.0),
            true,
        ),
        (
            "unsigned_max_rounded",
            json!(u64::MAX),
            json!(18_446_744_073_709_551_616.0),
            false,
        ),
        (
            "large_unsigned_exact",
            json!(1u64 << 63),
            json!(9_223_372_036_854_775_808.0),
            true,
        ),
        ("negative_unsigned", json!(u64::MAX), json!(-1), false),
    ] {
        for (actual, wanted) in [(&left, &right), (&right, &left)] {
            let metadata = BTreeMap::from([("number".into(), actual.clone())]);
            let filter = Filter::NumericEq {
                field: "number".into(),
                value: wanted.as_number().unwrap().clone(),
            };
            validate_filter(&filter).unwrap();
            assert_eq!(matches(&filter, &metadata), expected, "{name}");
        }
    }
    let metadata = BTreeMap::from([("number".into(), json!(1))]);
    assert!(!matches(
        &Filter::Eq {
            field: "number".into(),
            value: json!(1.0)
        },
        &metadata
    ));
}
