use s3search::{
    Error,
    model::*,
    query::{Filter, SearchHit},
    text::*,
};
use serde_json::json;
use std::collections::BTreeMap;
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn record(key: &str, text: Option<&str>, vector: Vec<f32>, sequence: u64) -> VersionedDocument {
    VersionedDocument {
        sequence,
        document: Document {
            key: key.into(),
            vector,
            text: text.map(str::to_string),
            metadata: BTreeMap::new(),
        },
    }
}
fn keys(hits: &[TextHit]) -> Vec<&str> {
    hits.iter().map(|h| h.key.as_str()).collect()
}
fn corpus() -> BTreeMap<String, VersionedDocument> {
    BTreeMap::from([
        ("a".into(), record("a", Some("fox fox"), vec![0., 0.], 1)),
        ("b".into(), record("b", Some("fox dog"), vec![1., 0.], 2)),
        ("c".into(), record("c", Some("dog dog"), vec![2., 0.], 3)),
    ])
}
#[test]
fn lexical_bm25_order_literal_analysis_and_ties() {
    let records = corpus();
    let index = TextIndex::build(&schema(), &records).unwrap();
    let hits = index.search("FOX", 100, None).unwrap();
    assert_eq!(keys(&hits), vec!["a", "b"]);
    assert!(hits[0].score > hits[1].score && hits[1].score > 0.);
    // Hand calculation: N=3, n=2, all lengths/average length=2,
    // IDF=ln(1.6); f=2 => IDF*4.4/3.2, f=1 => IDF.
    assert!((hits[0].score - 1.6f64.ln() * 4.4 / 3.2).abs() < 1e-6);
    assert!((hits[1].score - 1.6f64.ln()).abs() < 1e-6);
    // OR is a literal token; no Boolean or query parser syntax is activated.
    let hits = index.search("fox OR dog", 100, None).unwrap();
    assert_eq!(keys(&hits), vec!["b", "a", "c"]);
    assert_eq!(hits[1].score, hits[2].score);
    assert_eq!(
        index.search("fox fox", 100, None).unwrap(),
        index.search("fox", 100, None).unwrap()
    );
    assert!(index.search("unmatched", 100, None).unwrap().is_empty());
}
#[test]
fn canonical_archive_roundtrip_and_filter_does_not_change_corpus_statistics() {
    let mut records = corpus();
    records
        .get_mut("b")
        .unwrap()
        .document
        .metadata
        .insert("kind".into(), json!("eligible"));
    let index = TextIndex::build(&schema(), &records).unwrap();
    let baseline = index.search("fox", 100, None).unwrap();
    let filter = Filter::Eq {
        field: "kind".into(),
        value: json!("eligible"),
    };
    let selected = index.search("fox", 1, Some(&filter)).unwrap();
    assert_eq!(keys(&selected), vec!["b"]);
    assert_eq!(selected[0].score, baseline[1].score);
    let archive = index.archive().unwrap();
    assert!(archive.files.iter().any(|f| f.name.ends_with(".term")));
    let encoded = serde_json::to_vec(&archive).unwrap();
    let restored: TextArchive = serde_json::from_slice(&encoded).unwrap();
    let opened = TextIndex::open(&schema(), &records, &restored).unwrap();
    assert_eq!(opened.search("fox", 100, None).unwrap(), baseline);
    assert_eq!(opened.search("fox", 1, Some(&filter)).unwrap(), selected);
}
#[test]
fn empty_vectoronly_and_cleared_text_are_valid_index_members() {
    for (name, records) in [
        ("empty", BTreeMap::new()),
        (
            "vectoronly",
            BTreeMap::from([("a".into(), record("a", None, vec![0., 0.], 1))]),
        ),
        (
            "empty_text",
            BTreeMap::from([("a".into(), record("a", Some(""), vec![0., 0.], 1))]),
        ),
    ] {
        let index = TextIndex::build(&schema(), &records).unwrap();
        assert!(index.search("fox", 1, None).unwrap().is_empty(), "{name}");
        let archive = index.archive().unwrap();
        let opened = TextIndex::open(&schema(), &records, &archive).unwrap();
        assert!(opened.search("fox", 1, None).unwrap().is_empty(), "{name}");
    }
}
#[test]
fn updates_deletes_and_text_clears_rebuild_all_statistics() {
    let records = corpus();
    let old = TextIndex::build(&schema(), &records).unwrap();
    let mut current = records.clone();
    current.insert("a".into(), record("a", Some("otter"), vec![4., 0.], 4));
    current.remove("c");
    current.get_mut("b").unwrap().document.text = None;
    current.get_mut("b").unwrap().sequence = 5;
    let fresh = lexical_search(&schema(), &current, "fox", 100, None).unwrap();
    assert!(fresh.is_empty());
    let rebuilt = TextIndex::build(&schema(), &current).unwrap();
    assert_eq!(
        keys(&rebuilt.search("otter", 100, None).unwrap()),
        vec!["a"]
    );
    assert!(matches!(
        TextIndex::open(&schema(), &current, &old.archive().unwrap()),
        Err(Error::Corrupt(_))
    ));
    let opened = TextIndex::open(&schema(), &current, &rebuilt.archive().unwrap()).unwrap();
    assert_eq!(
        opened.search("otter", 100, None).unwrap(),
        rebuilt.search("otter", 100, None).unwrap()
    );
}
#[test]
fn archive_rejects_malformed_membership_files_and_versions() {
    let records = corpus();
    let valid = TextIndex::build(&schema(), &records)
        .unwrap()
        .archive()
        .unwrap();
    for name in [
        "version",
        "missing_meta",
        "duplicate",
        "traversal",
        "excess_files",
        "bad_meta",
        "corrupt_segment",
        "sequence",
        "vector",
        "metadata",
        "schema",
    ] {
        let mut archive = valid.clone();
        let mut canonical = records.clone();
        let mut schema = schema();
        match name {
            "version" => archive.format_version = 2,
            "missing_meta" => archive.files.retain(|f| f.name != "meta.json"),
            "duplicate" => archive.files.push(archive.files[0].clone()),
            "traversal" => archive.files[0].name = "../escape".into(),
            "excess_files" => {
                archive.files = (0..129)
                    .map(|i| TextFile {
                        name: format!("file{i}"),
                        bytes: vec![],
                    })
                    .collect()
            }
            "bad_meta" => {
                archive
                    .files
                    .iter_mut()
                    .find(|f| f.name == "meta.json")
                    .unwrap()
                    .bytes = b"invalid JSON".to_vec()
            }
            "corrupt_segment" => {
                let f = archive
                    .files
                    .iter_mut()
                    .find(|f| f.name.ends_with(".term"))
                    .unwrap();
                f.bytes[0] ^= 1;
            }
            "sequence" => canonical.get_mut("a").unwrap().sequence = 9,
            "vector" => canonical.get_mut("a").unwrap().document.vector = vec![9., 0.],
            "metadata" => {
                canonical
                    .get_mut("a")
                    .unwrap()
                    .document
                    .metadata
                    .insert("extra".into(), json!(true));
            }
            "schema" => schema.metric = Metric::Cosine,
            _ => unreachable!(),
        }
        assert!(
            matches!(
                TextIndex::open(&schema, &canonical, &archive),
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
}
#[test]
fn text_query_bounds_are_checked_before_indexing() {
    for (name, query, top_k, valid) in [
        ("empty", "".to_string(), 1, false),
        ("punctuation", "!!!".into(), 1, false),
        ("one", "fox".into(), 1, true),
        ("top_zero", "fox".into(), 0, false),
        ("top_max", "fox".into(), 100, true),
        ("top_above", "fox".into(), 101, false),
        ("terms63", "a ".repeat(63), 1, true),
        ("terms64", "a ".repeat(64), 1, true),
        ("terms65", "a ".repeat(65), 1, false),
        ("bytes4095", format!("fox{}", " ".repeat(4092)), 1, true),
        ("bytes4096", format!("fox{}", " ".repeat(4093)), 1, true),
        ("bytes4097", format!("fox{}", " ".repeat(4094)), 1, false),
        ("long_token_removed", "x".repeat(40), 1, false),
    ] {
        assert_eq!(validate_query(&query, top_k, None).is_ok(), valid, "{name}");
    }
    assert!(matches!(
        validate_query("fox", 1, Some(&Filter::And { filters: vec![] })),
        Err(Error::Invalid(_))
    ));
}
#[test]
fn selective_filter_can_find_lexical_hit_beyond_branch_candidate_budget() {
    let mut records = BTreeMap::new();
    for i in 0..150 {
        let key = format!("key{i:03}");
        let mut r = record(&key, Some("fox"), vec![i as f32, 0.], i + 1);
        r.document
            .metadata
            .insert("selected".into(), json!(i == 149));
        records.insert(key, r);
    }
    let filter = Filter::Eq {
        field: "selected".into(),
        value: json!(true),
    };
    let hits = lexical_search(&schema(), &records, "fox", 1, Some(&filter)).unwrap();
    assert_eq!(keys(&hits), vec!["key149"]);
    let hybrid = hybrid_search(&schema(), &records, &[0., 0.], "fox", 1, Some(&filter)).unwrap();
    assert_eq!(hybrid[0].key, "key149");
    assert_eq!(hybrid[0].score, 2. / 61.);
}
#[test]
fn reciprocal_rank_fusion_has_hand_checked_scores_and_key_ties() {
    let lexical = vec![
        TextHit {
            key: "a".into(),
            score: 8.,
            sequence: 1,
        },
        TextHit {
            key: "b".into(),
            score: 4.,
            sequence: 2,
        },
    ];
    let vectors = vec![
        SearchHit {
            key: "b".into(),
            distance: 0.,
            sequence: 2,
        },
        SearchHit {
            key: "a".into(),
            distance: 1.,
            sequence: 1,
        },
        SearchHit {
            key: "c".into(),
            distance: 2.,
            sequence: 3,
        },
    ];
    let hits = fuse(&lexical, &vectors, 100).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c"]
    );
    assert_eq!(hits[0].score, 1. / 61. + 1. / 62.);
    assert_eq!(hits[1].score, hits[0].score);
    assert_eq!(hits[2].score, 1. / 63.);
    assert_eq!(
        (hits[0].lexical_rank, hits[0].vector_rank),
        (Some(1), Some(2))
    );
    let mut invalid = vectors.clone();
    invalid[0].sequence = 9;
    assert!(matches!(
        fuse(&lexical, &invalid, 1),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        fuse(&vec![lexical[0].clone(); 2], &[], 1),
        Err(Error::Corrupt(_))
    ));
}
#[test]
fn labeled_tiny_synthetic_relevance_baseline() {
    let records = BTreeMap::from([
        (
            "rust".into(),
            record(
                "rust",
                Some("rust ownership borrow checker"),
                vec![0., 0.],
                1,
            ),
        ),
        (
            "storage".into(),
            record(
                "storage",
                Some("immutable object storage durability"),
                vec![1., 0.],
                2,
            ),
        ),
        (
            "gardening".into(),
            record(
                "gardening",
                Some("flowers watering soil compost"),
                vec![2., 0.],
                3,
            ),
        ),
    ]);
    for (query, label) in [
        ("ownership borrow", "rust"),
        ("object durability", "storage"),
        ("flowers soil", "gardening"),
    ] {
        let hits = lexical_search(&schema(), &records, query, 1, None).unwrap();
        assert_eq!(hits[0].key, label, "labeled query {query}");
    }
    // This hand-labeled fixture checks behavior, not a general relevance claim.
}

#[test]
fn archive_structural_boundaries_and_empty_schema_binding() {
    let empty = TextIndex::build(&schema(), &BTreeMap::new())
        .unwrap()
        .archive()
        .unwrap();
    let mut different = schema();
    different.dimension = 3;
    assert!(matches!(
        TextIndex::open(&different, &BTreeMap::new(), &empty),
        Err(Error::Corrupt(_))
    ));
    for (length, valid) in [(127, true), (128, true), (129, false)] {
        let mut archive = empty.clone();
        archive.files.push(TextFile {
            name: "a".repeat(length),
            bytes: vec![],
        });
        assert_eq!(
            validate_archive(&archive).is_ok(),
            valid,
            "filename length {length}"
        );
    }
    for (count, valid) in [(127, true), (128, true), (129, false)] {
        let mut archive = TextArchive {
            format_version: 1,
            files: vec![
                TextFile {
                    name: "meta.json".into(),
                    bytes: vec![],
                },
                TextFile {
                    name: ".managed.json".into(),
                    bytes: vec![],
                },
            ],
        };
        archive.files.extend((2..count).map(|i| TextFile {
            name: format!("file{i}"),
            bytes: vec![],
        }));
        assert_eq!(
            validate_archive(&archive).is_ok(),
            valid,
            "archive file count {count}"
        );
    }
    let mut archive = TextArchive {
        format_version: 1,
        files: vec![
            TextFile {
                name: "meta.json".into(),
                bytes: vec![],
            },
            TextFile {
                name: ".managed.json".into(),
                bytes: vec![],
            },
            TextFile {
                name: "body".into(),
                bytes: vec![0; MAX_ARCHIVE_BYTES - 1],
            },
        ],
    };
    assert!(validate_archive(&archive).is_ok());
    archive.files[2].bytes.push(0);
    assert!(validate_archive(&archive).is_ok());
    archive.files[2].bytes.push(0);
    assert!(matches!(validate_archive(&archive), Err(Error::Corrupt(_))));
}

use proptest::prelude::*;
proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        failure_persistence: Some(Box::new(proptest::test_runner::FileFailurePersistence::Direct("tests/text.proptest-regressions"))),
        ..ProptestConfig::default()
    })]
    #[test]
    fn arbitrary_query_strings_never_panic(query in prop::collection::vec(any::<char>(),0..200)) {
        let text:String=query.into_iter().collect();
        let _=validate_query(&text,1,None);
    }
    #[test]
    fn archive_roundtrip_preserves_ranked_scores(words in prop::collection::vec("[a-z]{1,8}",1..8)) {
        let text=words.join(" ");
        let records=BTreeMap::from([("a".into(),record("a",Some(&text),vec![0.,0.],1)),("b".into(),record("b",Some("unrelated tokens"),vec![1.,0.],2))]);
        let index=TextIndex::build(&schema(),&records).unwrap();
        let archive=index.archive().unwrap();
        let reopened=TextIndex::open(&schema(),&records,&archive).unwrap();
        prop_assert_eq!(index.search(&words[0],100,None).unwrap(),reopened.search(&words[0],100,None).unwrap());
    }
    #[test]
    fn arbitrary_archive_metadata_never_panics(input in prop::collection::vec(any::<u8>(),0..256)) {
        let archive=TextArchive { format_version:1, files:vec![TextFile { name:"meta.json".into(),bytes:input },TextFile { name:".managed.json".into(),bytes:b"[]".to_vec() }] };
        let _=TextIndex::open(&schema(),&BTreeMap::new(),&archive);
    }
}

#[test]
fn vector_only_hybrid_uses_one_based_vector_rank() {
    let records = BTreeMap::from([("a".into(), record("a", None, vec![3., 4.], 1))]);
    let hits = hybrid_search(&schema(), &records, &[0., 0.], "fox", 1, None).unwrap();
    assert_eq!(
        hits,
        vec![HybridHit {
            key: "a".into(),
            score: 1. / 61.,
            sequence: 1,
            lexical_rank: None,
            vector_rank: Some(1),
            vector_score: Some(1. / 6.),
            lexical_score: None,
            vector_distance: Some(5.),
        }]
    );
}

#[test]
fn filter_pushdown_matches_post_filter_exactly_across_operators_and_edge_types() {
    let make_doc = |key: &str,
                    seq: u64,
                    text: &str,
                    extra: &[(&str, serde_json::Value)]|
     -> VersionedDocument {
        let metadata = extra
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect();
        VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector: vec![1.0, 0.0],
                text: Some(text.into()),
                metadata,
            },
        }
    };

    let mut records = BTreeMap::from([
        (
            "d01".into(),
            make_doc(
                "d01",
                1,
                "common signal alpha",
                &[
                    ("category", json!("pro")),
                    ("active", json!(true)),
                    ("rank", json!(5)),
                    ("signed", json!(-5)),
                    ("created_at", json!("2026-01-01T00:00:00Z")),
                    ("tag", json!("rust")),
                ],
            ),
        ),
        (
            "d02".into(),
            make_doc(
                "d02",
                2,
                "common signal alpha alpha",
                &[
                    ("category", json!("pro")),
                    ("active", json!(false)),
                    ("rank", json!(5.0)),
                    ("signed", json!(-5.0)),
                    ("zero", json!(0)),
                    ("created_at", json!("2026-01-02T00:00:00Z")),
                    ("tag", json!("fast")),
                ],
            ),
        ),
        (
            "d03".into(),
            make_doc(
                "d03",
                3,
                "common signal beta",
                &[
                    ("category", json!("free")),
                    ("active", json!(true)),
                    ("rank", json!(12)),
                    ("zero", json!(0.0)),
                    ("frac", json!(1.5)),
                    ("big", json!(9_007_199_254_740_993i64)),
                ],
            ),
        ),
        (
            "d04".into(),
            make_doc(
                "d04",
                4,
                "common signal gamma",
                &[
                    ("category", json!("enterprise")),
                    ("rank", json!(5)),
                    ("big", json!(9_007_199_254_740_992i64)),
                ],
            ),
        ),
        (
            "d05".into(),
            make_doc(
                "d05",
                5,
                "common signal",
                &[("category", json!("pro")), ("active", json!(false))],
            ),
        ),
    ]);
    // Equal-score tie-break group to verify min-heap tie ordering (`key asc`).
    for i in 0..8u64 {
        let key = format!("tie-{i:02}");
        records.insert(
            key.clone(),
            make_doc(
                &key,
                10 + i,
                "common tie",
                &[
                    ("category", json!("tie")),
                    ("rank", json!(if i % 2 == 0 { 5 } else { 7 })),
                ],
            ),
        );
    }

    let index = TextIndex::build(&schema(), &records).unwrap();
    let archive = index.archive().unwrap();
    let opened = TextIndex::open(&schema(), &records, &archive).unwrap();

    let filters: [(&str, Filter); 17] = [
        (
            "eq string",
            Filter::Eq {
                field: "category".into(),
                value: json!("pro"),
            },
        ),
        (
            "eq rfc3339 date string",
            Filter::Eq {
                field: "created_at".into(),
                value: json!("2026-01-01T00:00:00Z"),
            },
        ),
        (
            "eq bool",
            Filter::Eq {
                field: "active".into(),
                value: json!(true),
            },
        ),
        (
            "eq scalar tag match",
            Filter::Eq {
                field: "tag".into(),
                value: json!("fast"),
            },
        ),
        (
            "eq exact int vs float distinction",
            Filter::Eq {
                field: "rank".into(),
                value: json!(5),
            },
        ),
        (
            "numeric_eq int matches 5 and 5.0",
            Filter::NumericEq {
                field: "rank".into(),
                value: serde_json::Number::from(5),
            },
        ),
        (
            "numeric_eq negative int vs float",
            Filter::NumericEq {
                field: "signed".into(),
                value: serde_json::Number::from(-5),
            },
        ),
        (
            "numeric_eq zero int vs float",
            Filter::NumericEq {
                field: "zero".into(),
                value: serde_json::Number::from(0),
            },
        ),
        (
            "numeric_eq big 64-bit precision",
            Filter::NumericEq {
                field: "big".into(),
                value: serde_json::Number::from(9_007_199_254_740_993i64),
            },
        ),
        (
            "numeric_eq fractional",
            Filter::NumericEq {
                field: "frac".into(),
                value: serde_json::Number::from_f64(1.5).unwrap(),
            },
        ),
        (
            "in mixed scalars",
            Filter::In {
                field: "rank".into(),
                values: vec![json!(5.0), json!(12)],
            },
        ),
        (
            "and mixed pushable + post-filter exists/gt",
            Filter::And {
                filters: vec![
                    Filter::Eq {
                        field: "category".into(),
                        value: json!("pro"),
                    },
                    Filter::Exists {
                        field: "created_at".into(),
                        exists: true,
                    },
                ],
            },
        ),
        (
            "or all pushable",
            Filter::Or {
                filters: vec![
                    Filter::Eq {
                        field: "category".into(),
                        value: json!("free"),
                    },
                    Filter::Eq {
                        field: "category".into(),
                        value: json!("enterprise"),
                    },
                ],
            },
        ),
        (
            "or mixed pushable + non-pushable fallback",
            Filter::Or {
                filters: vec![
                    Filter::Eq {
                        field: "category".into(),
                        value: json!("enterprise"),
                    },
                    Filter::Gt {
                        field: "rank".into(),
                        value: serde_json::Number::from(10),
                    },
                ],
            },
        ),
        (
            "ne fallback",
            Filter::Ne {
                field: "category".into(),
                value: json!("pro"),
            },
        ),
        (
            "nin fallback",
            Filter::Nin {
                field: "category".into(),
                values: vec![json!("pro"), json!("free")],
            },
        ),
        (
            "missing field returns empty",
            Filter::Eq {
                field: "nonexistent".into(),
                value: json!("anything"),
            },
        ),
    ];

    let excluded = std::collections::BTreeSet::from(["tie-00".to_string()]);
    for (name, filter) in &filters {
        for (query_text, top_k) in [("common", 2), ("common", 10), ("common signal alpha", 5)] {
            let pushdown = opened
                .search_excluding(query_text, top_k, Some(filter), &excluded)
                .unwrap();
            let baseline = opened
                .search_excluding_without_pushdown(query_text, top_k, Some(filter), &excluded)
                .unwrap();
            assert_eq!(
                pushdown, baseline,
                "pushdown mismatch on filter `{name}` query `{query_text}` top_k={top_k}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]
    #[test]
    fn random_filters_and_top_k_match_unpushed_baseline(
        cat_pick in 0usize..4,
        flag_pick in prop::bool::ANY,
        rank_pick in 0usize..3,
        top_k in 1usize..12,
    ) {
        let cats = ["alpha", "beta", "gamma", "missing"];
        let ranks = [1, 2, 3];
        let mut records = BTreeMap::new();
        for i in 0..36usize {
            let key = format!("doc-{i:02}");
            let meta = BTreeMap::from([
                ("cat".into(), json!(cats[i % 3])),
                ("flag".into(), json!(i % 2 == 0)),
                ("rank".into(), json!(ranks[i % 3])),
            ]);
            let text = if i % 4 == 0 {
                "token shared"
            } else if i % 4 == 1 {
                "token token shared"
            } else {
                "token"
            };
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key,
                        vector: vec![1.0, 0.0],
                        text: Some(text.into()),
                        metadata: meta,
                    },
                },
            );
        }
        let index = TextIndex::build(&schema(), &records).unwrap();
        let filter = Filter::And {
            filters: vec![
                Filter::Or {
                    filters: vec![
                        Filter::Eq {
                            field: "cat".into(),
                            value: json!(cats[cat_pick]),
                        },
                        Filter::Eq {
                            field: "flag".into(),
                            value: json!(flag_pick),
                        },
                    ],
                },
                Filter::In {
                    field: "rank".into(),
                    values: vec![json!(ranks[rank_pick]), json!(3)],
                },
            ],
        };
        let actual = index.search("token shared", top_k, Some(&filter)).unwrap();
        let expected = index
            .search_excluding_without_pushdown(
                "token shared",
                top_k,
                Some(&filter),
                &std::collections::BTreeSet::new(),
            )
            .unwrap();
        prop_assert_eq!(actual, expected);
    }
}
