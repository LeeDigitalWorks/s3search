use super::*;
#[cfg(feature = "lexical-search")]
use crate::query::Filter;
use crate::query::SearchHit;

#[test]
fn fuse_with_strategy_supports_rrf_linear_and_deterministic_tie_breaking() {
    let lexical = vec![
        TextHit {
            key: "b".into(),
            score: 10.0,
            sequence: 1,
        },
        TextHit {
            key: "a".into(),
            score: 10.0,
            sequence: 1,
        },
    ];
    let vectors = vec![
        SearchHit {
            key: "a".into(),
            distance: 1.0,
            sequence: 1,
        },
        SearchHit {
            key: "c".into(),
            distance: 0.0,
            sequence: 1,
        },
    ];

    let rrf_default = fuse(&lexical, &vectors, 3).unwrap();
    let rrf_60 = fuse_with_strategy(&lexical, &vectors, 3, FusionStrategy::Rrf { k: 60 }).unwrap();
    assert_eq!(rrf_default, rrf_60);
    assert_eq!(rrf_60[0].key, "a");

    // RRF with k=1 yields higher weight for rank 1 (`b` gets 1/2, `c` gets 1/3, `a` gets 1/3 + 1/2 = 5/6).
    let rrf_1 = fuse_with_strategy(&lexical, &vectors, 3, FusionStrategy::Rrf { k: 1 }).unwrap();
    assert_eq!(rrf_1[0].key, "a");
    assert_eq!(rrf_1[1].key, "b");
    assert_eq!(rrf_1[2].key, "c");

    // Linear alpha=0.0 orders strictly by lexical score then key ascending ("a" before "b").
    let lex_only =
        fuse_with_strategy(&lexical, &vectors, 3, FusionStrategy::Linear { alpha: 0.0 }).unwrap();
    assert_eq!(lex_only[0].key, "a");
    assert_eq!(lex_only[1].key, "b");
    assert_eq!(lex_only[2].key, "c");
    assert!(lex_only[2].score.total_cmp(&0.0).is_eq());

    // Linear alpha=1.0 orders strictly by vector similarity ("c" distance 0.0 > "a" distance 1.0).
    let vec_only =
        fuse_with_strategy(&lexical, &vectors, 3, FusionStrategy::Linear { alpha: 1.0 }).unwrap();
    assert_eq!(vec_only[0].key, "c");
    assert_eq!(vec_only[1].key, "a");
    assert_eq!(vec_only[2].key, "b");
    assert!(vec_only[2].score.total_cmp(&0.0).is_eq());

    // Linear alpha=0.5 combines normalized lexical (1.0 for a,b) and vector (1.0 for c, 0.5 for a).
    let balanced =
        fuse_with_strategy(&lexical, &vectors, 3, FusionStrategy::Linear { alpha: 0.5 }).unwrap();
    assert_eq!(balanced[0].key, "a"); // 0.5*0.5 + 0.5*1.0 = 0.75
    assert_eq!(balanced[1].key, "b"); // 0.5*0.0 + 0.5*1.0 = 0.50 (tie with "c": "b" < "c")
    assert_eq!(balanced[2].key, "c"); // 0.5*1.0 + 0.5*0.0 = 0.50
}

#[test]
fn validate_fusion_strategy_rejects_out_of_bounds_parameters() {
    for invalid in [
        FusionStrategy::Rrf { k: 0 },
        FusionStrategy::Rrf { k: 10_001 },
        FusionStrategy::Linear { alpha: -0.1 },
        FusionStrategy::Linear { alpha: 1.5 },
        FusionStrategy::Linear { alpha: f64::NAN },
        FusionStrategy::Linear {
            alpha: f64::INFINITY,
        },
    ] {
        assert!(matches!(
            validate_fusion_strategy(invalid),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            fuse_with_strategy(&[], &[], 1, invalid),
            Err(Error::Invalid(_))
        ));
    }
}

#[cfg(feature = "lexical-search")]
#[test]
fn search_excluding_refills_top_k_and_merge_lexical_hits_breaks_ties_deterministically() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let doc = |key: &str, seq: u64, text: &str| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::new(),
            text: Some(text.into()),
        },
    };
    let base_records = BTreeMap::from([
        ("a".into(), doc("a", 1, "fox fox fox")),
        ("b".into(), doc("b", 2, "fox fox")),
        ("c".into(), doc("c", 3, "fox")),
    ]);
    let index = TextIndex::build(&schema, &base_records).unwrap();
    let excluded = BTreeSet::from(["a".to_string()]);
    let hits = index.search_excluding("fox", 2, None, &excluded).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].key, "b");
    assert_eq!(hits[1].key, "c");

    let base_hits = vec![
        TextHit {
            key: "b".into(),
            score: 2.0,
            sequence: 2,
        },
        TextHit {
            key: "a".into(),
            score: 1.0,
            sequence: 1,
        },
    ];
    let tail_hits = vec![
        TextHit {
            key: "a".into(),
            score: 2.0,
            sequence: 4,
        },
        TextHit {
            key: "d".into(),
            score: 1.5,
            sequence: 5,
        },
    ];
    let merged = merge_lexical_hits(base_hits, tail_hits, 3);
    assert_eq!(merged.len(), 3);
    assert_eq!(merged[0].key, "a");
    assert_eq!(merged[0].sequence, 4);
    assert_eq!(merged[1].key, "b");
    assert_eq!(merged[2].key, "d");
}

#[cfg(feature = "lexical-search")]
#[test]
fn score_tail_with_base_stats_calibrated_to_bm25_and_handles_empty_base_and_filters() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let make_doc = |key: &str, seq: u64, text: &str, env: &str| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::from([("env".into(), Value::String(env.into()))]),
            text: Some(text.into()),
        },
    };

    // Case 1: empty base index + populated live_tail still scores cleanly.
    let empty_base = TextIndex::build(&schema, &BTreeMap::new()).unwrap();
    let tail_only = BTreeMap::from([
        ("t1".into(), make_doc("t1", 1, "alpha beta", "prod")),
        ("t2".into(), make_doc("t2", 2, "alpha only", "dev")),
    ]);
    let filter_prod = Filter::Eq {
        field: "env".into(),
        value: Value::String("prod".into()),
    };
    let filtered_hits = empty_base
        .score_tail_with_base_stats(
            "alpha beta",
            5,
            Some(&filter_prod),
            &BTreeSet::new(),
            &tail_only,
        )
        .unwrap();
    assert_eq!(filtered_hits.len(), 1);
    assert_eq!(filtered_hits[0].key, "t1");

    // Case 2: populated base + superseded + tail multi-term calibration within 5% of fresh Tantivy build.
    let mut base_records = BTreeMap::new();
    for i in 0..48u64 {
        let text = if i % 6 == 0 {
            format!("shard 10 payload item {i}")
        } else {
            format!("background document number {i}")
        };
        base_records.insert(
            format!("base-{i:03}"),
            make_doc(&format!("base-{i:03}"), i + 1, &text, "prod"),
        );
    }
    let base_index = TextIndex::build(&schema, &base_records).unwrap();
    let superseded = BTreeSet::from(["base-000".to_string()]);
    let live_tail = BTreeMap::from([
        (
            "base-000".into(),
            make_doc("base-000", 100, "walchurn_10 updated doc", "prod"),
        ),
        (
            "tail-001".into(),
            make_doc("tail-001", 101, "walchurn_10 shard 10 second", "prod"),
        ),
    ]);

    let mut combined_records = base_records;
    combined_records.extend(live_tail.clone());
    let reference = TextIndex::build(&schema, &combined_records).unwrap();
    let expected_hits = reference.search("walchurn_10", 5, None).unwrap();
    let tail_hits = base_index
        .score_tail_with_base_stats("walchurn_10", 5, None, &superseded, &live_tail)
        .unwrap();
    assert_eq!(tail_hits.len(), 2);
    assert_eq!(tail_hits[0].key, expected_hits[0].key);
    for (actual, expected) in tail_hits.iter().zip(&expected_hits) {
        let rel_err = (actual.score - expected.score).abs() / expected.score.max(1e-9);
        assert!(
            rel_err < 0.05,
            "BM25 score drift >5% for {}: actual={} expected={} rel_err={rel_err}",
            actual.key,
            actual.score,
            expected.score
        );
    }
}

#[cfg(feature = "lexical-search")]
#[test]
fn legacy_v1_archive_opens_and_searches_with_post_filter_fallback() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = BTreeMap::from([
        (
            "doc-1".to_string(),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([("tier".into(), Value::String("pro".into()))]),
                    text: Some("vector search engine".into()),
                },
            },
        ),
        (
            "doc-2".to_string(),
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "doc-2".into(),
                    vector: vec![0.0, 1.0],
                    metadata: BTreeMap::from([("tier".into(), Value::String("free".into()))]),
                    text: Some("vector search storage".into()),
                },
            },
        ),
    ]);
    let entries = records
        .values()
        .map(|r| LexicalBuildEntry {
            key: r.document.key.as_str(),
            sequence: r.sequence,
            metadata: &r.document.metadata,
            text: r.document.text.as_deref(),
            digest: canonical_digest(&schema, r).unwrap(),
        })
        .collect();
    let v1 = TextIndex::build_from_entries_with_fields(&schema, entries, fields_v1()).unwrap();
    assert!(v1.metadata.is_none());
    let archive = v1.archive().unwrap();

    let opened = TextIndex::open(&schema, &records, &archive).unwrap();
    assert!(opened.metadata.is_none());
    let filter = Filter::Eq {
        field: "tier".into(),
        value: Value::String("pro".into()),
    };
    let hits = opened.search("vector search", 5, Some(&filter)).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].key, "doc-1");

    let from_members =
        TextIndex::open_from_members(&schema, v1.members().to_vec(), v1.total_tokens(), &archive)
            .unwrap();
    assert!(from_members.metadata.is_none());
    assert_eq!(
        from_members
            .search("vector search", 5, Some(&filter))
            .unwrap(),
        hits
    );
}

#[cfg(feature = "lexical-search")]
#[test]
fn e6_wand_top_docs_matches_for_each_across_ties_and_filters() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let mut records = BTreeMap::new();
    for i in 0..32 {
        let key = format!("doc-{i:02}");
        let tier = if i % 3 == 0 { "pro" } else { "free" };
        let text = if i < 6 {
            "search latency".to_string()
        } else if i % 2 == 0 {
            format!("search vector token_{i}")
        } else {
            format!("latency index token_{i}")
        };
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([
                        ("tier".into(), Value::String(tier.into())),
                        ("rank".into(), Value::from(i as u64)),
                    ]),
                    text: Some(text),
                },
            },
        );
    }
    let index = TextIndex::build(&schema, &records).unwrap();
    assert!(index.single_sorted_segment);
    let empty = BTreeSet::new();

    for top_k in [1, 3, 10, 50] {
        let wand = index.search("search latency", top_k, None).unwrap();
        let scan = index
            .search_excluding_without_pushdown("search latency", top_k, None, &empty)
            .unwrap();
        assert_eq!(wand, scan, "unfiltered WAND mismatch at top_k={top_k}");

        let eq_filter = Filter::Eq {
            field: "tier".into(),
            value: Value::String("pro".into()),
        };
        let wand_eq = index
            .search("search latency", top_k, Some(&eq_filter))
            .unwrap();
        let scan_eq = index
            .search_excluding_without_pushdown("search latency", top_k, Some(&eq_filter), &empty)
            .unwrap();
        assert_eq!(wand_eq, scan_eq, "filtered WAND mismatch at top_k={top_k}");

        // Non-pushdown predicate disables Tantivy pushdown cleanly and falls back to scan.
        let ne_filter = Filter::Ne {
            field: "tier".into(),
            value: Value::String("free".into()),
        };
        let wand_ne = index
            .search("search latency", top_k, Some(&ne_filter))
            .unwrap();
        let scan_ne = index
            .search_excluding_without_pushdown("search latency", top_k, Some(&ne_filter), &empty)
            .unwrap();
        assert_eq!(wand_ne, scan_ne, "fallback mismatch at top_k={top_k}");
    }
}

#[cfg(feature = "lexical-search")]
#[test]
fn disk_directory_stages_reuses_recovers_corruption_and_falls_back() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = BTreeMap::from([
        (
            "doc-1".to_string(),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([("tier".into(), Value::String("pro".into()))]),
                    text: Some("alpha vector search".into()),
                },
            },
        ),
        (
            "doc-2".to_string(),
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "doc-2".into(),
                    vector: vec![0.0, 1.0],
                    metadata: BTreeMap::from([("tier".into(), Value::String("free".into()))]),
                    text: Some("beta lexical storage".into()),
                },
            },
        ),
    ]);
    let built = TextIndex::build(&schema, &records).unwrap();
    let archive = built.archive().unwrap();
    let members = built.members().to_vec();
    let total_tokens = built.total_tokens();

    // Without cache dir -> RamDirectory fallback.
    let ram_only = TextIndex::open_from_members_with_cache_dir(
        &schema,
        members.clone(),
        total_tokens,
        &archive,
        None,
    )
    .unwrap();
    assert!(!ram_only.is_disk_backed());

    // With cache dir -> stages to disk & reuses.
    let tmp = tempfile::TempDir::new().unwrap();
    let disk_first = TextIndex::open_from_members_with_cache_dir(
        &schema,
        members.clone(),
        total_tokens,
        &archive,
        Some(tmp.path()),
    )
    .unwrap();
    assert!(disk_first.is_disk_backed());
    assert_eq!(
        disk_first.search("alpha vector", 5, None).unwrap(),
        built.search("alpha vector", 5, None).unwrap()
    );

    let disk_reused = TextIndex::open_from_members_with_cache_dir(
        &schema,
        members.clone(),
        total_tokens,
        &archive,
        Some(tmp.path()),
    )
    .unwrap();
    assert!(disk_reused.is_disk_backed());

    // Corrupt a staged file on disk -> verified, purged, re-staged cleanly.
    let tenant_dir = tenant_lexical_dir(tmp.path(), DEFAULT_LEXICAL_TENANT);
    let pack_dir = std::fs::read_dir(&tenant_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .find(|e| e.path().is_dir())
        .unwrap()
        .path();
    std::fs::write(pack_dir.join("meta.json"), b"{corrupt").unwrap();
    let recovered = TextIndex::open_from_members_with_cache_dir(
        &schema,
        members.clone(),
        total_tokens,
        &archive,
        Some(tmp.path()),
    )
    .unwrap();
    // Non-Unix platforms skip destructive detach on corrupt directories and fall back to RAM.
    #[cfg(unix)]
    assert!(recovered.is_disk_backed());
    assert_eq!(
        recovered.search("alpha vector", 5, None).unwrap(),
        built.search("alpha vector", 5, None).unwrap()
    );

    // Tenant scoping + bounded disk eviction + purge_tenant_lexical_cache.
    let second_records = BTreeMap::from([(
        "doc-9".to_string(),
        VersionedDocument {
            sequence: 9,
            document: Document {
                key: "doc-9".into(),
                vector: vec![0.5, 0.5],
                metadata: BTreeMap::new(),
                text: Some("gamma omega delta".into()),
            },
        },
    )]);
    let second_built = TextIndex::build(&schema, &second_records).unwrap();
    let second_archive = second_built.archive().unwrap();
    let second_bytes: u64 = second_archive
        .files
        .iter()
        .map(|f| f.bytes.len() as u64)
        .sum();
    let first_bytes: u64 = archive.files.iter().map(|f| f.bytes.len() as u64).sum();

    let bounded_tmp = tempfile::TempDir::new().unwrap();
    let cap = first_bytes.max(second_bytes) + (first_bytes.min(second_bytes) / 2).max(1024);
    let t1 = TextIndex::open_from_members_for_tenant(
        &schema,
        members,
        total_tokens,
        &archive,
        Some(bounded_tmp.path()),
        "tenant-a",
        cap,
    )
    .unwrap();
    assert!(t1.is_disk_backed());
    let t2 = TextIndex::open_from_members_for_tenant(
        &schema,
        second_built.members().to_vec(),
        second_built.total_tokens(),
        &second_archive,
        Some(bounded_tmp.path()),
        "tenant-b",
        cap,
    )
    .unwrap();
    assert!(t2.is_disk_backed());
    // Total staged bytes across tenants <= cap: tenant-a's oldest pack was evicted.
    assert_eq!(
        std::fs::read_dir(tenant_lexical_dir(bounded_tmp.path(), "tenant-a"))
            .unwrap()
            .count(),
        0
    );
    assert_eq!(
        std::fs::read_dir(tenant_lexical_dir(bounded_tmp.path(), "tenant-b"))
            .unwrap()
            .count(),
        1
    );
    #[cfg(unix)]
    assert_eq!(
        t1.search("alpha vector", 5, None).unwrap(),
        built.search("alpha vector", 5, None).unwrap()
    );
    purge_tenant_lexical_cache(bounded_tmp.path(), "tenant-b");
    assert!(!tenant_lexical_dir(bounded_tmp.path(), "tenant-b").exists());

    let fenced_tmp = tempfile::TempDir::new().unwrap();
    let fg_fenced = TextIndex::open_from_members_for_tenant_if(
        &schema,
        second_built.members().to_vec(),
        second_built.total_tokens(),
        &second_archive,
        Some(fenced_tmp.path()),
        "tenant-fenced",
        cap,
        &|| false,
        &|| true,
    )
    .unwrap()
    .expect("foreground lexical open must fall back to RAM when staging fence denies disk write");
    assert!(!fg_fenced.is_disk_backed());
    assert!(!tenant_lexical_dir(fenced_tmp.path(), "tenant-fenced").exists());
    let hits = fg_fenced.search("gamma", 5, None).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].key, "doc-9");

    let bg_fenced = TextIndex::open_from_members_for_tenant_if(
        &schema,
        second_built.members().to_vec(),
        second_built.total_tokens(),
        &second_archive,
        Some(fenced_tmp.path()),
        "tenant-fenced",
        cap,
        &|| false,
        &|| false,
    )
    .unwrap();
    assert!(bg_fenced.is_none());
    assert!(!tenant_lexical_dir(fenced_tmp.path(), "tenant-fenced").exists());
}

#[cfg(feature = "lexical-search")]
#[test]
fn marker_mtime_controls_lexical_lru_eviction_order() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let make_archive = |key: &str, text: &str| {
        let records = BTreeMap::from([(
            key.to_string(),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: key.into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: Some(text.into()),
                },
            },
        )]);
        TextIndex::build(&schema, &records)
            .unwrap()
            .archive()
            .unwrap()
    };
    let arch_a = make_archive("doc-a", "alpha marker cache");
    let arch_b = make_archive("doc-b", "beta marker cache");
    let arch_c = make_archive("doc-c", "gamma marker cache");
    let measure_root = tempfile::TempDir::new().unwrap();
    let measure_pack_bytes = |tenant: &str, arch: &TextArchive| -> u64 {
        let dir =
            ensure_staged_pack_dir_with_limit(measure_root.path(), tenant, arch, u64::MAX).unwrap();
        dir_total_bytes(&dir).unwrap()
    };
    let bytes_a = measure_pack_bytes("m-a", &arch_a);
    let bytes_b = measure_pack_bytes("m-b", &arch_b);
    let bytes_c = measure_pack_bytes("m-c", &arch_c);
    // Budget fits any two packs (including marker overhead) while excluding all three together.
    let sum_ab = bytes_a + bytes_b;
    let sum_ac = bytes_a + bytes_c;
    let sum_bc = bytes_b + bytes_c;
    let min_one = bytes_a.min(bytes_b).min(bytes_c);
    let cap = sum_ab.max(sum_ac).max(sum_bc) + (min_one / 2);
    assert!(cap > sum_ab.max(sum_ac).max(sum_bc) + 512);
    assert!(bytes_a + bytes_b + bytes_c > cap);

    let root = tempfile::TempDir::new().unwrap();
    let dir_a = ensure_staged_pack_dir_with_limit(root.path(), "tenant-a", &arch_a, cap).unwrap();
    let dir_b = ensure_staged_pack_dir_with_limit(root.path(), "tenant-b", &arch_b, cap).unwrap();

    // Make B's marker mtime explicitly older than A's even though B's directory was created
    // after A, so LRU must evict B rather than A when C arrives.
    let now = std::time::SystemTime::now();
    let old = now - std::time::Duration::from_secs(120);
    std::fs::OpenOptions::new()
        .write(true)
        .open(dir_b.join(LEXICAL_PACK_MARKER_FILE))
        .unwrap()
        .set_modified(old)
        .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(dir_a.join(LEXICAL_PACK_MARKER_FILE))
        .unwrap()
        .set_modified(now)
        .unwrap();

    let dir_c = ensure_staged_pack_dir_with_limit(root.path(), "tenant-c", &arch_c, cap).unwrap();
    assert!(dir_a.exists(), "newer marker mtime pack A must remain");
    assert!(!dir_b.exists(), "older marker mtime pack B must be evicted");
    assert!(dir_c.exists(), "newly staged pack C must exist");
}

#[cfg(feature = "lexical-search")]
#[test]
fn concurrent_staging_respects_lexical_cache_budget() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let archives: Vec<TextArchive> = (0..6)
        .map(|i| {
            let records = BTreeMap::from([(
                format!("doc-{i}"),
                VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key: format!("doc-{i}"),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: Some(format!("concurrent lexical staging token_{i}")),
                    },
                },
            )]);
            TextIndex::build(&schema, &records)
                .unwrap()
                .archive()
                .unwrap()
        })
        .collect();
    let max_pack_bytes = archives
        .iter()
        .map(|a| a.files.iter().map(|f| f.bytes.len() as u64).sum::<u64>())
        .max()
        .unwrap();
    let cap = max_pack_bytes * 2 + 4096;
    let root = std::sync::Arc::new(tempfile::TempDir::new().unwrap());
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(archives.len()));
    let staged_paths = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for (i, arch) in archives.iter().enumerate() {
            let root = std::sync::Arc::clone(&root);
            let barrier = std::sync::Arc::clone(&barrier);
            let staged_paths = std::sync::Arc::clone(&staged_paths);
            scope.spawn(move || {
                barrier.wait();
                let staged = ensure_staged_pack_dir_with_limit(
                    root.path(),
                    &format!("tenant-{i}"),
                    arch,
                    cap,
                )
                .unwrap();
                assert!(staged.starts_with(root.path()));
                staged_paths.lock().unwrap().push(staged);
            });
        }
    });
    let staged_paths = staged_paths.lock().unwrap();
    assert_eq!(staged_paths.len(), archives.len());
    assert!(
        staged_paths.iter().any(|p| p.exists()),
        "at least one staged pack must remain resident on disk"
    );
    let total_dir_bytes = dir_tree_bytes(root.path()).unwrap();
    assert!(
        total_dir_bytes <= cap,
        "staged cache-directory bytes {total_dir_bytes} exceeded cap {cap}"
    );
}

#[cfg(feature = "lexical-search")]
#[test]
fn persistent_field_postings_match_independent_bm25_oracle_with_exclusions_and_tail() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    // Empty 0-doc corpus still writes FIELD_POSTINGS_FILE and roundtrips cleanly.
    let empty = TextIndex::build(&schema, &BTreeMap::new()).unwrap();
    let empty_archive = empty.archive().unwrap();
    assert!(
        empty_archive
            .files
            .iter()
            .any(|f| f.name == FIELD_POSTINGS_FILE)
    );
    TextIndex::open_from_members(&schema, Vec::new(), 0, &empty_archive).unwrap();

    let make = |key: &str, seq: u64, title: &str, text: &str, tier: &str| {
        (
            key.to_string(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: key.into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([
                        ("title".into(), Value::String(title.into())),
                        ("tier".into(), Value::String(tier.into())),
                    ]),
                    text: Some(text.into()),
                },
            },
        )
    };
    let base_records = BTreeMap::from([
        make("doc-1", 1, "rust engine", "fast vector search", "pro"),
        make("doc-2", 2, "storage guide", "s3 checkpoint rust", "free"),
        make("doc-3", 3, "rust rust", "bm25 lexical index", "pro"),
        make("doc-4", 4, "archive notes", "immutable segment", "pro"),
    ]);
    let index = TextIndex::build(&schema, &base_records).unwrap();
    let roundtrip = TextIndex::open_from_members(
        &schema,
        index.members().to_vec(),
        index.total_tokens(),
        &index.archive().unwrap(),
    )
    .unwrap();

    let fields: BTreeMap<String, f64> = BTreeMap::from([
        ("title".into(), 2.5),
        ("text".into(), 1.0),
        ("missing".into(), 1.0),
    ]);
    let excluded = BTreeSet::from(["doc-2".to_string()]);
    let tail = BTreeMap::from([make("doc-5", 5, "rust search", "wal live vector", "pro")]);
    let filter = Filter::Eq {
        field: "tier".into(),
        value: Value::String("pro".into()),
    };

    // Independent multi-field BM25 reference oracle over active base + tail docs.
    let reference_bm25 = |query: &str, f_opt: Option<&Filter>, score_tail: bool| {
        let q_terms: Vec<String> = analyzed_terms(query).unwrap().into_iter().collect();
        let f_list: Vec<(&str, f64)> = fields.iter().map(|(k, &w)| (k.as_str(), w)).collect();
        let mut corpus: Vec<(&VersionedDocument, bool)> = base_records
            .values()
            .filter(|r| !excluded.contains(&r.document.key))
            .map(|r| (r, false))
            .collect();
        if score_tail {
            corpus.extend(tail.values().map(|r| (r, true)));
        }
        let mut analyzer = default_analyzer().unwrap();
        let mut df = vec![vec![0u64; q_terms.len()]; f_list.len()];
        let mut tot = vec![0u64; f_list.len()];
        let mut per_doc = Vec::with_capacity(corpus.len());
        for (rec, is_t) in &corpus {
            let mut f_tfs = Vec::with_capacity(f_list.len());
            for (fi, (fname, _)) in f_list.iter().enumerate() {
                let raw = if *fname == "text" {
                    rec.document.text.as_deref()
                } else {
                    rec.document.metadata.get(*fname).and_then(Value::as_str)
                };
                let mut len = 0u64;
                let mut tfs = vec![0u64; q_terms.len()];
                if let Some(s) = raw {
                    let mut st = analyzer.token_stream(s);
                    while st.advance() {
                        len += 1;
                        if let Ok(ti) =
                            q_terms.binary_search_by(|t| t.as_str().cmp(st.token().text.as_str()))
                        {
                            if tfs[ti] == 0 {
                                df[fi][ti] += 1;
                            }
                            tfs[ti] += 1;
                        }
                    }
                }
                tot[fi] += len;
                f_tfs.push((len, tfs));
            }
            per_doc.push((*rec, *is_t, f_tfs));
        }
        let n = corpus.len().max(1) as f64;
        let mut hits = Vec::new();
        for (rec, is_t, f_tfs) in per_doc {
            if is_t != score_tail
                || f_opt.is_some_and(|f| !query::matches(f, &rec.document.metadata))
            {
                continue;
            }
            let mut score = 0.0;
            let mut matched = false;
            for (fi, &(_, w)) in f_list.iter().enumerate() {
                let (len, ref tfs) = f_tfs[fi];
                if len == 0 {
                    continue;
                }
                let avgdl = (tot[fi] as f64 / n).max(1.0);
                let norm = 1.2 * (0.25 + 0.75 * (len as f64 / avgdl));
                for (ti, &tf) in tfs.iter().enumerate() {
                    if tf > 0 {
                        matched = true;
                        let idf = (1.0
                            + ((n - df[fi][ti] as f64 + 0.5) / (df[fi][ti] as f64 + 0.5)))
                            .ln();
                        score += w * idf * (tf as f64 * 2.2 / (tf as f64 + norm));
                    }
                }
            }
            if matched {
                hits.push(TextHit {
                    key: rec.document.key.clone(),
                    score,
                    sequence: rec.sequence,
                });
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        hits.truncate(5);
        hits
    };

    for f in [None, Some(&filter)] {
        let got_base = roundtrip
            .search_weighted_fields("rust vector", &fields, 5, f, &excluded)
            .unwrap();
        assert_eq!(got_base, reference_bm25("rust vector", f, false));

        let got_tail = roundtrip
            .score_tail_weighted_fields("rust vector", &fields, 5, f, &excluded, &tail)
            .unwrap();
        assert_eq!(got_tail, reference_bm25("rust vector", f, true));
    }
}

#[cfg(feature = "lexical-search")]
#[test]
fn archive_missing_field_postings_fails_closed() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = BTreeMap::from([(
        "doc-1".to_string(),
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "doc-1".into(),
                vector: vec![1.0, 0.0],
                metadata: BTreeMap::new(),
                text: Some("vector search".into()),
            },
        },
    )]);
    let built = TextIndex::build(&schema, &records).unwrap();
    let mut stripped = built.archive().unwrap();
    stripped.files.retain(|f| f.name != FIELD_POSTINGS_FILE);

    assert!(matches!(
        TextIndex::open(&schema, &records, &stripped),
        Err(Error::Corrupt(ref msg)) if msg.contains("missing Tantivy field postings")
    ));
    assert!(matches!(
        TextIndex::open_from_members(
            &schema,
            built.members().to_vec(),
            built.total_tokens(),
            &stripped,
        ),
        Err(Error::Corrupt(ref msg)) if msg.contains("missing Tantivy field postings")
    ));
}

#[cfg(feature = "lexical-search")]
#[test]
fn score_tail_with_base_stats_subtracts_superseded_tokens_and_df_without_skew() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let make_doc = |key: &str, seq: u64, text: &str| VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::new(),
            text: Some(text.into()),
        },
    };
    // Superseded base docs carry long filler + frequent "omega" tokens; surviving base docs
    // are short and do not match "omega".
    let padding = "omega filler ".repeat(15);
    let base_records = BTreeMap::from([
        ("doc-0".into(), make_doc("doc-0", 1, &padding)),
        ("doc-1".into(), make_doc("doc-1", 2, &padding)),
        ("doc-2".into(), make_doc("doc-2", 3, "short keep")),
        ("doc-3".into(), make_doc("doc-3", 4, "tiny note")),
    ]);
    let base_index = TextIndex::build(&schema, &base_records).unwrap();

    // Tombstone doc-1 and overwrite doc-0 with a short doc; also add tail-4.
    let superseded = BTreeSet::from(["doc-0".to_string(), "doc-1".to_string()]);
    let live_tail = BTreeMap::from([
        ("doc-0".into(), make_doc("doc-0", 5, "omega concise")),
        ("tail-4".into(), make_doc("tail-4", 6, "omega omega brief")),
    ]);

    // Build an independent single-segment Tantivy index over the true live corpus.
    let mut live_corpus = base_records;
    live_corpus.remove("doc-1");
    live_corpus.extend(live_tail.clone());
    let reference = TextIndex::build(&schema, &live_corpus).unwrap();
    let expected = reference.search("omega", 5, None).unwrap();

    let actual = base_index
        .score_tail_with_base_stats("omega", 5, None, &superseded, &live_tail)
        .unwrap();
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert_eq!(got.key, want.key);
        let rel_err = (got.score - want.score).abs() / want.score.max(1e-9);
        assert!(
            rel_err < 1e-5,
            "superseded-doc BM25 skew for {}: actual={} expected={} rel_err={rel_err}",
            got.key,
            got.score,
            want.score
        );
    }
}

#[cfg(feature = "lexical-search")]
#[test]
fn validate_records_with_limit_ignores_high_dim_vector_bytes_and_roundtrips_768d_corpus() {
    let schema = IndexSchema {
        version: 1,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let unit = vec![1.0f32 / (768.0f32).sqrt(); 768];
    let mut records = BTreeMap::new();
    let mut canonical_bytes = 0usize;
    for i in 0..16 {
        let key = format!("vec768-{i:02}");
        let text = if i == 7 {
            "distributed needle rank token"
        } else {
            "ordinary background paragraph"
        };
        let record = VersionedDocument {
            sequence: (i + 1) as u64,
            document: Document {
                key: key.clone(),
                vector: unit.clone(),
                metadata: BTreeMap::from([("shard".into(), Value::String("s0".into()))]),
                text: Some(text.into()),
            },
        };
        canonical_bytes += serde_json::to_vec(&record).unwrap().len();
        records.insert(key, record);
    }

    let max_bytes = 8 * 1024;
    assert!(
        canonical_bytes > max_bytes,
        "768d canonical JSON ({canonical_bytes} B) should exceed small test limit ({max_bytes} B)"
    );
    validate_records_with_limit(&schema, &records, max_bytes).unwrap();

    let built = TextIndex::build(&schema, &records).unwrap();
    let archive = built.archive().unwrap();
    let reopened = TextIndex::open(&schema, &records, &archive).unwrap();
    let hits = reopened.search("needle", 5, None).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].key, "vec768-07");
}

#[cfg(feature = "lexical-search")]
#[test]
fn validate_records_with_limit_rejects_oversized_lexical_projection() {
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let large_text = "alpha ".repeat(300);
    let mut records = BTreeMap::new();
    for i in 0..4 {
        let key = format!("lex-{i:02}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([("env".into(), Value::String("prod".into()))]),
                    text: Some(large_text.clone()),
                },
            },
        );
    }

    let err = validate_records_with_limit(&schema, &records, 4 * 1024).unwrap_err();
    assert!(matches!(err, Error::Capacity(ref msg) if msg == "text corpus exceeds 32 MiB"));
}
