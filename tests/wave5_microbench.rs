//! Wave 5 deterministic `--release` microbenchmarks for safe-Rust CPU, crypto,
//! format decoding, and centroid ranking optimizations.

use s3search::crypto::{EnvelopeCodec, KeyContext, LocalKeyManager, SecretKey};
use s3v_format::checkpoint::{
    decode_packed_records, decode_packed_selected_keys, decode_packed_selected_keys_with_admit,
    encode_packed_pages, inspect_packed_records,
};
use s3v_index::{
    Encoding, FlatCentersF32,
    compact_candidates::{decode, decode_owned, encode_with_metric},
    coordinates, rabitq, rank_centers, squared_distance,
};
use s3v_proto::{Document, IndexId, IndexSchema, Metric, VersionedDocument};
use std::{
    collections::{BTreeMap, BTreeSet},
    hint::black_box,
    sync::Arc,
    time::Instant,
};

fn make_doc(key: String, seq: u64, vector: Vec<f32>, with_meta: bool) -> VersionedDocument {
    let mut metadata = BTreeMap::new();
    if with_meta {
        metadata.insert("category".into(), serde_json::json!("electronics"));
        metadata.insert("brand".into(), serde_json::json!("acme"));
        metadata.insert("score".into(), serde_json::json!(seq % 100));
        metadata.insert("in_stock".into(), serde_json::json!(seq.is_multiple_of(2)));
    }
    VersionedDocument {
        sequence: seq,
        document: Document {
            key,
            vector,
            metadata,
            text: None,
        },
    }
}

#[test]
#[ignore = "Wave 5 release microbenchmark suite covering RaBitQ, FlatCentersF32, S3SE decrypt, and decode_packed_selected_keys"]
fn wave5_cpu_and_codec_microbench() {
    println!("\n=== WAVE 5 RELEASE MICROBENCHMARKS ===");

    // (a) RaBitQ 768d: legacy decode+score vs OwnedPage+NibbleTablesF32 vs BitPlaneTables<5> + threshold pruning
    {
        let dim = 768;
        let clusters = 24;
        let rows_per_cluster = 512;
        let queries = 20;
        let center: Vec<f64> = (0..dim).map(|i| ((i % 19) as f64 - 9.0) * 0.03).collect();
        let norm_c = center.iter().map(|v| v * v).sum::<f64>().sqrt();
        let center_unit: Vec<f64> = center.iter().map(|v| v / norm_c).collect();
        let docs: Vec<VersionedDocument> = (0..rows_per_cluster)
            .map(|r| {
                make_doc(
                    format!("doc-{r:04}"),
                    (r + 1) as u64,
                    (0..dim)
                        .map(|i| (((i * 7 + r * 13) % 31) as f32 - 15.0) * 0.05)
                        .collect(),
                    false,
                )
            })
            .collect();
        let payload = encode_with_metric(
            Encoding::RaBitQ,
            Metric::Cosine,
            &center_unit,
            dim,
            docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
        let c_rot = rabitq::rotate(dim, &center_unit).unwrap();
        let query: Vec<f32> = (0..dim)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let total_vecs = (queries * clusters * rows_per_cluster) as f64;

        let t_legacy = Instant::now();
        let mut legacy_acc = 0.0_f64;
        for _ in 0..queries {
            for _ in 0..clusters {
                let page = decode(&payload, Encoding::RaBitQ, dim).unwrap();
                page.score_with_metric(&center_unit, Metric::Cosine, &query, |_, _, _, d| {
                    legacy_acc += d;
                })
                .unwrap();
            }
        }
        let legacy_dt = t_legacy.elapsed();

        let t_nibble = Instant::now();
        let mut nibble_acc = 0.0_f64;
        for _ in 0..queries {
            let q_coord = coordinates(Metric::Cosine, &query);
            let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
            for _ in 0..clusters {
                owned
                    .score_with_metric_prepared(
                        &center_unit,
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        |_, _, _, d| nibble_acc += d,
                    )
                    .unwrap();
            }
        }
        let nibble_dt = t_nibble.elapsed();

        let t_bp5 = Instant::now();
        let mut bp5_acc = 0.0_f64;
        for _ in 0..queries {
            let q_coord = coordinates(Metric::Cosine, &query);
            let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
            let q_rel_norm_sq = squared_distance(&center_unit, &q_coord);
            let mut cutoff = f64::INFINITY;
            let mut kept = 0usize;
            for _ in 0..clusters {
                owned
                    .score_with_threshold_prepared::<5, _, _>(
                        None,
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, d, c| {
                            bp5_acc += d;
                            kept += 1;
                            if kept >= 128 {
                                *c = d;
                            }
                        },
                    )
                    .unwrap();
            }
        }
        let bp5_dt = t_bp5.elapsed();
        black_box((legacy_acc, nibble_acc, bp5_acc));

        println!(
            "(a) RaBitQ 768d (24x512=12,288 vecs/q): legacy={:.2} ms/q ({:.1} ns/v) | nibble_u64={:.2} ms/q ({:.1} ns/v) | wave5_bp5_cutoff={:.2} ms/q ({:.1} ns/v) | speedup_vs_legacy={:.2}x speedup_vs_nibble={:.2}x",
            legacy_dt.as_secs_f64() * 1e3 / queries as f64,
            legacy_dt.as_nanos() as f64 / total_vecs,
            nibble_dt.as_secs_f64() * 1e3 / queries as f64,
            nibble_dt.as_nanos() as f64 / total_vecs,
            bp5_dt.as_secs_f64() * 1e3 / queries as f64,
            bp5_dt.as_nanos() as f64 / total_vecs,
            legacy_dt.as_secs_f64() / bp5_dt.as_secs_f64(),
            nibble_dt.as_secs_f64() / bp5_dt.as_secs_f64(),
        );
    }

    // (b) 512 x 768d centroid ranking: f64 Vec<Vec<f64>> vs FlatCentersF32
    {
        let dim = 768;
        let count = 512;
        let iters = 200;
        let centers: Vec<Vec<f64>> = (0..count)
            .map(|c| {
                (0..dim)
                    .map(|d| (((c * 17 + d * 13) % 41) as f64 - 20.0) * 0.025)
                    .collect()
            })
            .collect();
        let flat_f32 = FlatCentersF32::from_f64_rows(&centers).unwrap();
        let query: Vec<f32> = (0..dim)
            .map(|d| (((d * 7 + 5) % 29) as f32 - 14.0) * 0.04)
            .collect();

        let t_f64 = Instant::now();
        let mut acc_f64 = 0usize;
        for _ in 0..iters {
            let r = rank_centers(Metric::Cosine, &centers, &query, 4);
            acc_f64 += r[0];
        }
        let dt_f64 = t_f64.elapsed();

        let t_f32 = Instant::now();
        let mut acc_f32 = 0usize;
        for _ in 0..iters {
            let r = flat_f32.rank(Metric::Cosine, &query, 4).unwrap();
            acc_f32 += r[0];
        }
        let dt_f32 = t_f32.elapsed();
        black_box((acc_f64, acc_f32));

        println!(
            "(b) Centroid Ranking 512x768d (top_k=4, Cosine): rank_centers_f64={:.1} us/q | FlatCentersF32={:.1} us/q | speedup={:.2}x",
            dt_f64.as_secs_f64() * 1e6 / iters as f64,
            dt_f32.as_secs_f64() * 1e6 / iters as f64,
            dt_f64.as_secs_f64() / dt_f32.as_secs_f64(),
        );
    }

    // (d) S3SE KeyContext::validate + 1 MiB decrypt (compressible + incompressible)
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let km = Arc::new(
            LocalKeyManager::new(
                "tenant-bench".into(),
                "kek-v1".into(),
                SecretKey::new([7u8; 32]),
            )
            .unwrap(),
        );
        let codec = EnvelopeCodec::new(km);
        let ctx = KeyContext {
            index: IndexId {
                tenant: "tenant-bench".into(),
                index: "idx-bench".into(),
            },
            object_key: "v1/tenants/tenant-bench/indexes/idx-bench/checkpoints/11111111-2222-4333-8444-555555555555/l1-rerank/0/1/0".into(),
        };

        let val_iters = 10_000;
        let t_val = Instant::now();
        for _ in 0..val_iters {
            ctx.validate().unwrap();
        }
        let val_dt = t_val.elapsed();

        let comp_plain = vec![0x42_u8; 1024 * 1024];
        let mut incomp_plain = vec![0_u8; 1024 * 1024];
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        for b in &mut incomp_plain {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        let (comp_enc, incomp_enc) = rt.block_on(async {
            (
                codec.encrypt(&ctx, &comp_plain).await.unwrap(),
                codec.encrypt(&ctx, &incomp_plain).await.unwrap(),
            )
        });
        let dec_iters = 50;
        let t_comp = Instant::now();
        let mut comp_len = 0usize;
        rt.block_on(async {
            for _ in 0..dec_iters {
                let plain = codec.decrypt(&ctx, &comp_enc).await.unwrap();
                comp_len += plain.len();
            }
        });
        let comp_dt = t_comp.elapsed();

        let t_incomp = Instant::now();
        let mut incomp_len = 0usize;
        rt.block_on(async {
            for _ in 0..dec_iters {
                let plain = codec.decrypt(&ctx, &incomp_enc).await.unwrap();
                incomp_len += plain.len();
            }
        });
        let incomp_dt = t_incomp.elapsed();
        black_box((comp_len, incomp_len));

        println!(
            "(d) S3SE 1 MiB decrypt: validate={:.2} us/call | compressible={:.1} us/MiB (enc={} B) | incompressible={:.1} us/MiB ({:.2} GiB/s)",
            val_dt.as_secs_f64() * 1e6 / val_iters as f64,
            comp_dt.as_secs_f64() * 1e6 / dec_iters as f64,
            comp_enc.len(),
            incomp_dt.as_secs_f64() * 1e6 / dec_iters as f64,
            (dec_iters as f64 * 1024.0 * 1024.0)
                / incomp_dt.as_secs_f64()
                / (1024.0 * 1024.0 * 1024.0),
        );
    }

    // (e) decode_packed_selected_keys (2 keys out of 300x768d metadata page) vs full decode_packed_records
    {
        let dim = 768;
        let count = 300;
        let id = IndexId {
            tenant: "tenant-bench".into(),
            index: "idx-bench".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let docs: Vec<VersionedDocument> = (0..count)
            .map(|i| {
                make_doc(
                    format!("doc-{i:04}"),
                    (i + 1) as u64,
                    vec![0.125_f32; dim],
                    true,
                )
            })
            .collect();
        let pages = encode_packed_pages(&id, &schema, 500, &docs).unwrap();
        let page = &pages[0].0;
        let selected = BTreeSet::from(["doc-0042", "doc-0199"]);
        let iters = 200;

        let t_full = Instant::now();
        let mut full_acc = 0usize;
        for _ in 0..iters {
            let recs = decode_packed_records(page, &id, &schema, 500).unwrap();
            full_acc += recs.len();
        }
        let full_dt = t_full.elapsed();

        let t_sel = Instant::now();
        let mut sel_acc = 0usize;
        for _ in 0..iters {
            let recs = decode_packed_selected_keys(page, &id, &schema, 500, &selected).unwrap();
            sel_acc += recs.len();
        }
        let sel_dt = t_sel.elapsed();
        black_box((full_acc, sel_acc));

        println!(
            "(e) Packed Rerank Page ({} KiB, {} docs): decode_packed_records={:.1} us/page | decode_packed_selected_keys(k=2)={:.1} us/page | speedup={:.2}x",
            page.len() / 1024,
            docs.len().min(full_acc / iters),
            full_dt.as_secs_f64() * 1e6 / iters as f64,
            sel_dt.as_secs_f64() * 1e6 / iters as f64,
            full_dt.as_secs_f64() / sel_dt.as_secs_f64(),
        );
    }
}

#[test]
#[ignore = "Wave 6 release microbenchmark covering S3SE DEK unwrap cache and adaptive GlobalReadTree pruning"]
fn wave6_dek_cache_and_tree_routing_microbench() {
    use s3search::checkpoint::global_read_tree::{
        GLOBAL_READ_TREE_FORMAT_VERSION, GlobalReadTreeManifest, LoadedGlobalReadTree,
    };
    use std::time::Duration;

    println!("\n=== WAVE 6 RELEASE MICROBENCHMARKS ===");

    // (a) S3SE small-object decrypt: DEK cache disabled vs bounded Zeroizing DEK cache
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let km = Arc::new(
            LocalKeyManager::new(
                "tenant-w6".into(),
                "kek-w1".into(),
                SecretKey::new([0x5A_u8; 32]),
            )
            .unwrap(),
        );
        let uncached = EnvelopeCodec::new(km.clone()).with_dek_cache(0, Duration::ZERO);
        let cached = EnvelopeCodec::new(km).with_dek_cache(4096, Duration::from_secs(60));
        let ctx = KeyContext {
            index: IndexId {
                tenant: "tenant-w6".into(),
                index: "idx-w6".into(),
            },
            object_key:
                "v1/tenants/tenant-w6/indexes/idx-w6/wal/11111111-2222-4333-8444-555555555555"
                    .into(),
        };
        let payload = vec![0x3C_u8; 2048];
        let sealed = rt
            .block_on(async { cached.encrypt(&ctx, &payload).await })
            .unwrap();
        // Warm cache once
        let _ = rt
            .block_on(async { cached.decrypt(&ctx, &sealed).await })
            .unwrap();

        let iters = 2000usize;
        let t_uncached = Instant::now();
        let mut bytes_u = 0usize;
        rt.block_on(async {
            for _ in 0..iters {
                bytes_u += uncached.decrypt(&ctx, &sealed).await.unwrap().len();
            }
        });
        let dt_uncached = t_uncached.elapsed();

        let t_cached = Instant::now();
        let mut bytes_c = 0usize;
        rt.block_on(async {
            for _ in 0..iters {
                bytes_c += cached.decrypt(&ctx, &sealed).await.unwrap().len();
            }
        });
        let dt_cached = t_cached.elapsed();
        black_box((bytes_u, bytes_c));

        println!(
            "(a) S3SE 2 KiB decrypt (LocalKeyManager): uncached={:.2} us/op | dek_cache_hit={:.2} us/op | speedup={:.2}x",
            dt_uncached.as_secs_f64() * 1e6 / iters as f64,
            dt_cached.as_secs_f64() * 1e6 / iters as f64,
            dt_uncached.as_secs_f64() / dt_cached.as_secs_f64(),
        );
    }

    // (b) GlobalReadTree 64 shards x 768d: unpruned max_shards=16 vs adaptive distance-ratio pruning
    {
        let dim = 768;
        let shards = 64usize;
        let centers: Vec<Vec<f64>> = (0..shards)
            .map(|s| {
                let mut v = vec![0.0_f64; dim];
                v[s * (dim / shards)] = 1.0;
                v
            })
            .collect();
        let tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "tenant-w6".into(),
                logical_index: "idx-w6".into(),
                shard_count: shards,
                shard_ids: (0..shards)
                    .map(|i| IndexId {
                        tenant: "tenant-w6".into(),
                        index: format!("s{i:03}"),
                    })
                    .collect(),
                l0_count: shards,
                l0_centers: Vec::new(),
                coarse_shard_routing: (0..shards).map(|i| vec![i]).collect(),
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                partition_map_version: None,
                partition_map_digest: None,
                created_at_ms: 1,
            },
            l0_centers_f32: FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };
        let mut query = vec![0.0_f32; dim];
        query[7 * (dim / shards)] = 1.0;
        let iters = 2000usize;

        let t_full = Instant::now();
        let mut probes_full = 0usize;
        for _ in 0..iters {
            probes_full += tree
                .route_shards_with_ratio(Metric::Cosine, &query, 16, f64::INFINITY)
                .len();
        }
        let dt_full = t_full.elapsed();

        let t_adapt = Instant::now();
        let mut probes_adapt = 0usize;
        for _ in 0..iters {
            probes_adapt += tree.route_shards(Metric::Cosine, &query, 16).len();
        }
        let dt_adapt = t_adapt.elapsed();
        black_box((probes_full, probes_adapt));

        println!(
            "(b) GlobalReadTree 64sh x 768d (cap=16): unpruned_probes={} ({:.1} us/q) | adaptive_probes={} ({:.1} us/q) | fanout_reduction={:.1}x",
            probes_full / iters,
            dt_full.as_secs_f64() * 1e6 / iters as f64,
            probes_adapt / iters,
            dt_adapt.as_secs_f64() * 1e6 / iters as f64,
            probes_full as f64 / probes_adapt.max(1) as f64,
        );
    }
}

#[test]
#[ignore = "Wave 7 release microbenchmark covering pure-vector decode_packed_records vs metadata pages"]
fn wave7_pure_vector_decode_microbench() {
    println!("\n=== WAVE 7 RELEASE MICROBENCHMARKS ===");

    let dim = 768;
    let count = 300;
    let id = IndexId {
        tenant: "tenant-w7".into(),
        index: "idx-w7".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let pure_docs: Vec<VersionedDocument> = (0..count)
        .map(|i| {
            make_doc(
                format!("doc-{i:04}"),
                (i + 1) as u64,
                vec![0.125_f32; dim],
                false,
            )
        })
        .collect();
    let meta_docs: Vec<VersionedDocument> = (0..count)
        .map(|i| {
            make_doc(
                format!("doc-{i:04}"),
                (i + 1) as u64,
                vec![0.125_f32; dim],
                true,
            )
        })
        .collect();
    let pure_pages = encode_packed_pages(&id, &schema, 500, &pure_docs).unwrap();
    let meta_pages = encode_packed_pages(&id, &schema, 500, &meta_docs).unwrap();
    let pure_page = &pure_pages[0].0;
    let meta_page = &meta_pages[0].0;
    let selected = BTreeSet::from([
        "doc-0010", "doc-0042", "doc-0088", "doc-0120", "doc-0165", "doc-0199", "doc-0240",
        "doc-0280",
    ]);
    let iters = 200usize;

    let t_pure_full = Instant::now();
    let mut pure_full_acc = 0usize;
    for _ in 0..iters {
        let recs = decode_packed_records(pure_page, &id, &schema, 500).unwrap();
        pure_full_acc += recs.len();
    }
    let pure_full_dt = t_pure_full.elapsed();

    let t_meta_full = Instant::now();
    let mut meta_full_acc = 0usize;
    for _ in 0..iters {
        let recs = decode_packed_records(meta_page, &id, &schema, 500).unwrap();
        meta_full_acc += recs.len();
    }
    let meta_full_dt = t_meta_full.elapsed();

    let t_pure_sel = Instant::now();
    let mut pure_sel_acc = 0usize;
    for _ in 0..iters {
        let recs = decode_packed_selected_keys(pure_page, &id, &schema, 500, &selected).unwrap();
        pure_sel_acc += recs.len();
    }
    let pure_sel_dt = t_pure_sel.elapsed();
    black_box((pure_full_acc, meta_full_acc, pure_sel_acc));

    println!(
        "(a) Packed 768d Rerank Page (300 docs, {} KiB pure / {} KiB meta): decode_pure={:.1} us/page | decode_meta={:.1} us/page | selected(k=8,pure)={:.1} us/page",
        pure_page.len() / 1024,
        meta_page.len() / 1024,
        pure_full_dt.as_secs_f64() * 1e6 / iters as f64,
        meta_full_dt.as_secs_f64() * 1e6 / iters as f64,
        pure_sel_dt.as_secs_f64() * 1e6 / iters as f64,
    );
}

#[test]
#[ignore = "Wave 8 release microbenchmark covering L1 FlatCentersF32 distance ranking and warm prevalidated rerank scoring"]
fn wave8_l1_flat_centers_and_rerank_microbench() {
    println!("\n=== WAVE 8 RELEASE MICROBENCHMARKS ===");

    // (a) 256 x 768d L1 cluster distance eval: scalar f64 squared_distance vs FlatCentersF32
    {
        let dim = 768usize;
        let clusters = 256usize;
        let rows: Vec<Vec<f64>> = (0..clusters)
            .map(|c| {
                (0..dim)
                    .map(|d| (((c * 31 + d * 17) % 101) as f64 - 50.0) * 0.01)
                    .collect()
            })
            .collect();
        let flat = FlatCentersF32::from_f64_rows(&rows).expect("flat centers");
        let query: Vec<f32> = (0..dim)
            .map(|d| (((d * 13 + 7) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let coords = coordinates(Metric::Cosine, &query);
        let iters = 2000usize;

        let t_f64 = Instant::now();
        let mut f64_sum = 0.0_f64;
        for _ in 0..iters {
            let mut best = f64::INFINITY;
            for row in &rows {
                best = best.min(squared_distance(row, &coords));
            }
            f64_sum += best;
        }
        let dt_f64 = t_f64.elapsed();

        let t_f32 = Instant::now();
        let mut f32_sum = 0.0_f64;
        for _ in 0..iters {
            let dists = flat
                .squared_distances_for_coordinates(&coords)
                .expect("f32 dists");
            f32_sum += dists.iter().copied().fold(f64::INFINITY, f64::min);
        }
        let dt_f32 = t_f32.elapsed();
        black_box((f64_sum, f32_sum));

        println!(
            "(a) L1 256x768d squared distances: f64_scalar={:.1} us/q | FlatCentersF32={:.1} us/q | speedup={:.2}x",
            dt_f64.as_secs_f64() * 1e6 / iters as f64,
            dt_f32.as_secs_f64() * 1e6 / iters as f64,
            dt_f64.as_secs_f64() / dt_f32.as_secs_f64(),
        );
    }

    // (b) 96 x 768d warm Cosine rerank scoring: BTreeMap + score_records vs flat Vec + prevalidated score_rerank_slice
    {
        let dim = 768usize;
        let cand_count = 96usize;
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let docs: Vec<VersionedDocument> = (0..cand_count)
            .map(|i| {
                let vec: Vec<f32> = (0..dim)
                    .map(|d| ((((i + 1) * 19 + d * 7) % 89) as f32 - 44.0) * 0.02)
                    .collect();
                make_doc(format!("cand-{i:04}"), (i + 1) as u64, vec, false)
            })
            .collect();
        let inv_norms: Vec<f64> = docs
            .iter()
            .map(|doc| {
                let norm_sq: f64 = doc
                    .document
                    .vector
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                1.0 / norm_sq.sqrt()
            })
            .collect();
        let query: Vec<f32> = (0..dim)
            .map(|d| (((d * 11 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let iters = 2000usize;

        let t_legacy = Instant::now();
        let mut legacy_acc = 0usize;
        for _ in 0..iters {
            let mut map: BTreeMap<String, &VersionedDocument> = BTreeMap::new();
            for doc in &docs {
                map.insert(doc.document.key.clone(), doc);
            }
            let hits = s3v_query::score_records(
                &schema,
                map.iter().map(|(k, &v)| (k, v)),
                &query,
                10,
                None,
            )
            .unwrap();
            legacy_acc += hits.len();
        }
        let dt_legacy = t_legacy.elapsed();

        let shared_docs: Vec<(Arc<VersionedDocument>, Option<f64>)> = docs
            .iter()
            .cloned()
            .zip(inv_norms.into_iter().map(Some))
            .map(|(doc, inv)| (Arc::new(doc), inv))
            .collect();

        let t_fast = Instant::now();
        let mut fast_acc = 0usize;
        for _ in 0..iters {
            let mut batch: Vec<(Arc<VersionedDocument>, Option<f64>)> =
                Vec::with_capacity(cand_count);
            for (doc, inv) in &shared_docs {
                batch.push((Arc::clone(doc), *inv));
            }
            let hits = s3v_query::score_prevalidated_and_overlay_records(
                &schema,
                batch.iter().map(|(doc, inv)| (doc.as_ref(), *inv)),
                std::iter::empty(),
                &query,
                10,
                None,
            )
            .unwrap();
            fast_acc += hits.len();
        }
        let dt_fast = t_fast.elapsed();
        black_box((legacy_acc, fast_acc));

        println!(
            "(b) Warm 96x768d Cosine Rerank: btreemap+score_records={:.1} us/q | prevalidated+inv_norm={:.1} us/q | speedup={:.2}x",
            dt_legacy.as_secs_f64() * 1e6 / iters as f64,
            dt_fast.as_secs_f64() * 1e6 / iters as f64,
            dt_legacy.as_secs_f64() / dt_fast.as_secs_f64(),
        );
    }
}

#[test]
#[ignore = "Wave 9 release microbenchmark for shared PreparedVectorQuery FWHT across 8 shards"]
fn wave9_prepared_query_fwht_microbench() {
    println!("\n=== WAVE 9 RELEASE MICROBENCHMARK ===");
    let dim = 768usize;
    let shards = 8usize;
    let iters = 2000usize;
    let query: Vec<f32> = (0..dim)
        .map(|d| (((d * 17 + 5) % 61) as f32 - 30.0) * 0.03)
        .collect();

    let t_legacy = Instant::now();
    let mut legacy_sum = 0.0f64;
    for _ in 0..iters {
        for _ in 0..shards {
            let coords = coordinates(Metric::Cosine, black_box(&query));
            let rot = rabitq::rotate(dim, &coords).unwrap();
            legacy_sum += rot[0];
        }
    }
    let dt_legacy = t_legacy.elapsed();

    let t_shared = Instant::now();
    let mut shared_sum = 0.0f64;
    for _ in 0..iters {
        let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
            Metric::Cosine,
            dim,
            black_box(&query),
        ));
        for _ in 0..shards {
            let rot = prepared.rotated_query_arc().unwrap();
            shared_sum += rot[0];
        }
    }
    let dt_shared = t_shared.elapsed();
    assert!((legacy_sum - shared_sum).abs() < 1e-12);
    black_box((legacy_sum, shared_sum));

    println!(
        "8-shard 768d Cosine FWHT prepare: per_shard={:.2} us/q | shared_prepared={:.2} us/q | speedup={:.2}x",
        dt_legacy.as_secs_f64() * 1e6 / iters as f64,
        dt_shared.as_secs_f64() * 1e6 / iters as f64,
        dt_legacy.as_secs_f64() / dt_shared.as_secs_f64(),
    );
}

#[test]
#[ignore = "Wave 10 release microbenchmark for branchless 4-bit BitPlaneTables<4> and skip-records rerank"]
fn wave10_rabitq_4bit_and_skip_docs_microbench() {
    println!("\n=== WAVE 10 RELEASE MICROBENCHMARKS ===");

    // (a) RaBitQ 768d (24x512=12,288 vecs/q): BitPlaneTables<5> vs BitPlaneTables<4>
    {
        let dim = 768;
        let clusters = 24;
        let rows_per_cluster = 512;
        let queries = 20;
        let center: Vec<f64> = (0..dim).map(|i| ((i % 19) as f64 - 9.0) * 0.03).collect();
        let norm_c = center.iter().map(|v| v * v).sum::<f64>().sqrt();
        let center_unit: Vec<f64> = center.iter().map(|v| v / norm_c).collect();
        let docs: Vec<VersionedDocument> = (0..rows_per_cluster)
            .map(|r| {
                make_doc(
                    format!("doc-{r:04}"),
                    (r + 1) as u64,
                    (0..dim)
                        .map(|i| (((i * 7 + r * 13) % 31) as f32 - 15.0) * 0.05)
                        .collect(),
                    false,
                )
            })
            .collect();
        let payload = encode_with_metric(
            Encoding::RaBitQ,
            Metric::Cosine,
            &center_unit,
            dim,
            docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
        let c_rot = rabitq::rotate(dim, &center_unit).unwrap();
        let query: Vec<f32> = (0..dim)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let q_coord = coordinates(Metric::Cosine, &query);
        let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
        let q_rel_norm_sq = squared_distance(&center_unit, &q_coord);
        let total_vecs = (queries * clusters * rows_per_cluster) as f64;

        let t_bp5 = Instant::now();
        let mut acc5 = 0.0_f64;
        for _ in 0..queries {
            let mut cutoff = f64::INFINITY;
            let mut kept = 0usize;
            for _ in 0..clusters {
                owned
                    .score_with_threshold_prepared::<5, _, _>(
                        None,
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, d, c| {
                            acc5 += d;
                            kept += 1;
                            if kept >= 128 {
                                *c = d;
                            }
                        },
                    )
                    .unwrap();
            }
        }
        let bp5_dt = t_bp5.elapsed();

        let t_bp4 = Instant::now();
        let mut acc4 = 0.0_f64;
        for _ in 0..queries {
            let mut cutoff = f64::INFINITY;
            let mut kept = 0usize;
            for _ in 0..clusters {
                owned
                    .score_with_threshold_prepared::<4, _, _>(
                        None,
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, d, c| {
                            acc4 += d;
                            kept += 1;
                            if kept >= 128 {
                                *c = d;
                            }
                        },
                    )
                    .unwrap();
            }
        }
        let bp4_dt = t_bp4.elapsed();
        black_box((acc5, acc4));

        println!(
            "(a) RaBitQ 768d (12,288 vecs/q): bp5={:.2} ms/q ({:.1} ns/v) | bp4={:.2} ms/q ({:.1} ns/v) | speedup={:.2}x",
            bp5_dt.as_secs_f64() * 1e3 / queries as f64,
            bp5_dt.as_nanos() as f64 / total_vecs,
            bp4_dt.as_secs_f64() * 1e3 / queries as f64,
            bp4_dt.as_nanos() as f64 / total_vecs,
            bp5_dt.as_secs_f64() / bp4_dt.as_secs_f64(),
        );
    }

    // (b) 8-shard x 10x768d matched Records clone vs skip-records EMPTY_RECORDS reuse
    {
        let dim = 768usize;
        let shards = 8usize;
        let top_k = 10usize;
        let iters = 2000usize;
        let shard_docs: Vec<Arc<VersionedDocument>> = (0..top_k)
            .map(|i| {
                Arc::new(make_doc(
                    format!("s0__bulk-{i:012}"),
                    (i + 1) as u64,
                    (0..dim)
                        .map(|d| (((d * 5 + i * 3) % 41) as f32 - 20.0) * 0.04)
                        .collect(),
                    true,
                ))
            })
            .collect();
        let empty_records: Arc<BTreeMap<String, VersionedDocument>> = Arc::new(BTreeMap::new());

        let t_clone = Instant::now();
        let mut clone_len = 0usize;
        for _ in 0..iters {
            for _ in 0..shards {
                let matched: BTreeMap<String, VersionedDocument> = shard_docs
                    .iter()
                    .map(|doc| {
                        (
                            doc.document.key.clone(),
                            Arc::unwrap_or_clone(Arc::clone(doc)),
                        )
                    })
                    .collect();
                let arc = Arc::new(matched);
                clone_len += arc.len();
            }
        }
        let dt_clone = t_clone.elapsed();

        let t_skip = Instant::now();
        let mut skip_len = 0usize;
        for _ in 0..iters {
            for _ in 0..shards {
                let arc = Arc::clone(&empty_records);
                skip_len += arc.len();
            }
        }
        let dt_skip = t_skip.elapsed();
        black_box((clone_len, skip_len));

        println!(
            "(b) 8-shard top_k=10x768d Records materialization: clone_btreemap={:.2} us/q | skip_empty_arc={:.2} us/q | speedup={:.1}x",
            dt_clone.as_secs_f64() * 1e6 / iters as f64,
            dt_skip.as_secs_f64() * 1e6 / iters as f64,
            dt_clone.as_secs_f64() / dt_skip.as_secs_f64(),
        );
    }
}

#[test]
#[ignore = "Wave 11 release microbenchmark covering cluster Arc<[f64]> borrow + partial select_nth_unstable_by and 8-shard NativeQueryMode::Vector skip-records"]
fn wave11_borrowed_cache_and_cluster_selection_microbench() {
    use s3search::api::{
        Api, ApiConfig,
        native::{
            NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
            NativeUpsertRequest,
        },
    };
    use s3search::catalog::MemoryCatalog;
    use s3search::engine::{Engine, EngineLimits, Principal, ReadConsistency};
    use s3search::metadata::memory::MemoryMetadata;
    use s3search::model::FORMAT_VERSION;
    use s3search::storage::ObjectStoreBlob;
    use s3search::text::FusionStrategy;
    use std::hash::{Hash, Hasher};

    println!("\n=== WAVE 11 RELEASE MICROBENCHMARKS ===");

    // (a) Borrowed key lookup vs owned CheckpointKey+ObjectRef clone per lookup (200k ops)
    {
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct OwnedKey {
            tenant: String,
            index: String,
            manifest_key: String,
            page_key: String,
            sha: String,
            bytes: u64,
        }
        #[derive(Hash)]
        struct RefKey<'a> {
            tenant: &'a str,
            index: &'a str,
            manifest_key: &'a str,
            page_key: &'a str,
            sha: &'a str,
            bytes: u64,
        }
        let hash_owned = |k: &OwnedKey| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            k.hash(&mut h);
            h.finish()
        };
        let hash_ref = |k: &RefKey<'_>| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            k.hash(&mut h);
            h.finish()
        };

        let entries: Vec<(OwnedKey, u64)> = (0..64usize)
            .map(|i| {
                (
                    OwnedKey {
                        tenant: format!("tenant-{}", i % 4),
                        index: format!("idx-{:04}", i % 16),
                        manifest_key: format!(
                            "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/manifest",
                            i % 4,
                            i % 16,
                            i
                        ),
                        page_key: format!(
                            "v1/tenants/tenant-{}/indexes/idx-{:04}/checkpoints/00000000-0000-4000-8000-{:012x}/l1-postings/0/{i}/0",
                            i % 4,
                            i % 16,
                            i
                        ),
                        sha: "b".repeat(64),
                        bytes: 65536,
                    },
                    i as u64,
                )
            })
            .collect();
        let mut table: std::collections::HashMap<u64, Vec<(OwnedKey, u64)>> =
            std::collections::HashMap::with_capacity(64);
        for (k, v) in &entries {
            table
                .entry(hash_owned(k))
                .or_default()
                .push((k.clone(), *v));
        }

        let iters = 200_000usize;
        let t_owned = Instant::now();
        let mut owned_sum = 0u64;
        for i in 0..iters {
            let src = &entries[i & 63].0;
            let k = src.clone();
            let h = hash_owned(&k);
            if let Some(bucket) = table.get(&h)
                && let Some((_, v)) = bucket.iter().find(|(ek, _)| *ek == k)
            {
                owned_sum = owned_sum.wrapping_add(*v);
            }
        }
        let dt_owned = t_owned.elapsed();

        let t_borrowed = Instant::now();
        let mut borrowed_sum = 0u64;
        for i in 0..iters {
            let src = &entries[i & 63].0;
            let kr = RefKey {
                tenant: &src.tenant,
                index: &src.index,
                manifest_key: &src.manifest_key,
                page_key: &src.page_key,
                sha: &src.sha,
                bytes: src.bytes,
            };
            let h = hash_ref(&kr);
            if let Some(bucket) = table.get(&h)
                && let Some((_, v)) = bucket.iter().find(|(ek, _)| {
                    ek.tenant == kr.tenant
                        && ek.index == kr.index
                        && ek.manifest_key == kr.manifest_key
                        && ek.page_key == kr.page_key
                        && ek.sha == kr.sha
                        && ek.bytes == kr.bytes
                })
            {
                borrowed_sum = borrowed_sum.wrapping_add(*v);
            }
        }
        let dt_borrowed = t_borrowed.elapsed();
        assert_eq!(owned_sum, borrowed_sum);
        black_box((owned_sum, borrowed_sum));

        println!(
            "(a) Cache lookup ({iters} ops): owned_clone={:.1} ns/op | borrowed_ref={:.1} ns/op | speedup={:.2}x",
            dt_owned.as_nanos() as f64 / iters as f64,
            dt_borrowed.as_nanos() as f64 / iters as f64,
            dt_owned.as_secs_f64() / dt_borrowed.as_secs_f64(),
        );
    }

    // (b) 1,024-cluster L1 Arc<[f64]> clone + full sort vs borrow + select_nth_unstable_by(12)
    {
        let clusters = 1024usize;
        let dim = 768usize;
        let probes = 12usize;
        let iters = 2000usize;
        let centers: Vec<Arc<[f64]>> = (0..clusters)
            .map(|c| {
                let row: Vec<f64> = (0..dim)
                    .map(|d| (((c * 17 + d * 11) % 97) as f64 - 48.0) * 0.01)
                    .collect();
                Arc::from(row)
            })
            .collect();
        let rots: Vec<Arc<[f64]>> = (0..clusters)
            .map(|c| Arc::clone(&centers[(c * 3) % clusters]))
            .collect();
        let distances: Vec<f64> = (0..clusters)
            .map(|c| ((c.wrapping_mul(73) ^ 0x5A) % 1024) as f64 * 0.001)
            .collect();

        let t_full = Instant::now();
        let mut full_sum = 0.0_f64;
        for _ in 0..iters {
            let cloned_centers: Vec<Arc<[f64]>> = centers.iter().map(Arc::clone).collect();
            let cloned_rots: Vec<Arc<[f64]>> = rots.iter().map(Arc::clone).collect();
            let mut ranked: Vec<(usize, f64)> = distances.iter().copied().enumerate().collect();
            ranked.sort_by_key(|a| a.1.to_bits());
            for &(idx, dist) in &ranked[..probes] {
                let _c = Arc::clone(&cloned_centers[idx]);
                let _r = Arc::clone(&cloned_rots[idx]);
                full_sum += dist + _c[0] + _r[0];
            }
        }
        let dt_full = t_full.elapsed();

        let t_fast = Instant::now();
        let mut fast_sum = 0.0_f64;
        for _ in 0..iters {
            let borrowed_centers: Vec<&Arc<[f64]>> = centers.iter().collect();
            let borrowed_rots: Vec<&Arc<[f64]>> = rots.iter().collect();
            let mut ranked: Vec<(usize, f64)> = distances.iter().copied().enumerate().collect();
            let cmp = |a: &(usize, f64), b: &(usize, f64)| {
                a.1.to_bits()
                    .cmp(&b.1.to_bits())
                    .then_with(|| a.0.cmp(&b.0))
            };
            ranked.select_nth_unstable_by(probes - 1, cmp);
            ranked[..probes].sort_by(cmp);
            for &(idx, dist) in &ranked[..probes] {
                let _c = Arc::clone(borrowed_centers[idx]);
                let _r = Arc::clone(borrowed_rots[idx]);
                fast_sum += dist + _c[0] + _r[0];
            }
        }
        let dt_fast = t_fast.elapsed();
        assert!((full_sum - fast_sum).abs() < 1e-6);
        black_box((full_sum, fast_sum));

        println!(
            "(b) 1,024 L1 clusters (top-{probes}): arc_clone+full_sort={:.2} us/q | borrow+select_nth={:.2} us/q | speedup={:.2}x",
            dt_full.as_secs_f64() * 1e6 / iters as f64,
            dt_fast.as_secs_f64() * 1e6 / iters as f64,
            dt_full.as_secs_f64() / dt_fast.as_secs_f64(),
        );
    }

    // (c) End-to-end 8-shard 768d Cosine NativeApi NativeQueryMode::Vector (need_docs=false vs need_docs=true)
    {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let dim = 768usize;
            let docs_count = 64usize;
            let iters = 200usize;
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    Arc::new(ObjectStoreBlob::new(Arc::new(
                        object_store::memory::InMemory::new(),
                    ))),
                    EngineLimits {
                        operations: 256,
                        cpu_tasks: 256,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_checkpoint_cache(64 * 1024 * 1024),
            );
            let api = Arc::new(
                Api::new(
                    engine,
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "wave11-bench".into(),
                    },
                )
                .unwrap(),
            );
            let native = NativeApi::new(api);
            let principal = Principal::local("wave11-tenant".into()).unwrap();
            let ns = NamespaceRef {
                namespace: "wave11-ns".into(),
                index: "default".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: dim,
                metric: Metric::Cosine,
            };
            native
                .create_namespace_with_shards(&principal, &ns, &schema, Vec::new(), Some(8))
                .await
                .unwrap();

            let docs: Vec<Document> = (0..docs_count)
                .map(|i| {
                    let mut v: Vec<f32> = (0..dim)
                        .map(|d| (((d * 7 + i * 13) % 41) as f32 - 20.0) * 0.03)
                        .collect();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in &mut v {
                        *x /= norm;
                    }
                    Document {
                        key: format!("doc-{i:04}"),
                        vector: v,
                        metadata: BTreeMap::from([
                            ("category".into(), serde_json::json!("electronics")),
                            ("rank".into(), serde_json::json!(i)),
                        ]),
                        text: Some(format!("document body payload {i}")),
                    }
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

            let mut query_vec: Vec<f32> = (0..dim)
                .map(|d| (((d * 11 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let qnorm: f32 = query_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut query_vec {
                *x /= qnorm;
            }

            let req_minimal = NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            };
            let req_full = NativeQueryRequest {
                include_vector: true,
                include_metadata: true,
                include_text: true,
                ..req_minimal.clone()
            };

            // Warm Eventual snapshot cache.
            let _ = native.query(&principal, req_minimal.clone()).await.unwrap();

            let eventual_opts = NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 30_000,
                },
                facets: Vec::new(),
                explain: false,
            };
            let mut minimal_hits = 0usize;
            let t_minimal = Instant::now();
            for _ in 0..iters {
                let res = native
                    .query_with_options(&principal, req_minimal.clone(), eventual_opts.clone())
                    .await
                    .unwrap();
                minimal_hits += res.hits.len();
            }
            let dt_minimal = t_minimal.elapsed();

            let mut full_hits = 0usize;
            let t_full = Instant::now();
            for _ in 0..iters {
                let res = native
                    .query_with_options(&principal, req_full.clone(), eventual_opts.clone())
                    .await
                    .unwrap();
                full_hits += res.hits.len();
            }
            let dt_full = t_full.elapsed();
            assert_eq!(minimal_hits, full_hits);
            black_box((minimal_hits, full_hits));

            println!(
                "(c) 8-shard 768d Cosine NativeQueryMode::Vector ({iters} q): need_docs=true={:.2} us/q | need_docs=false(skip)={:.2} us/q | speedup={:.2}x",
                dt_full.as_secs_f64() * 1e6 / iters as f64,
                dt_minimal.as_secs_f64() * 1e6 / iters as f64,
                dt_full.as_secs_f64() / dt_minimal.as_secs_f64(),
            );
        });
    }
}

#[test]
#[ignore = "Wave 12 release microbenchmark covering 256-shard Arc<IndexRecord>, bearer verify, Allocated empty-tail snapshot, and 8-task Eventual NativeApi query"]
fn wave12_control_plane_and_swr_microbench() {
    use s3search::api::auth::{BearerCredential, SigV4Verifier};
    use s3search::api::{
        Api, ApiConfig,
        native::{
            NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
        },
    };
    use s3search::catalog::{IndexRecord, MemoryCatalog};
    use s3search::engine::{Engine, EngineLimits, Principal, ReadConsistency};
    use s3search::metadata::memory::MemoryMetadata;
    use s3search::model::{FORMAT_VERSION, WriterToken};
    use s3search::storage::ObjectStoreBlob;
    use s3search::text::FusionStrategy;
    use std::{borrow::Borrow, collections::HashMap, sync::RwLock};

    println!("\n=== WAVE 12 RELEASE MICROBENCHMARKS ===");

    // (a) 256-shard IndexRecord Arc borrowed lookup vs owned-key + IndexRecord::clone() (100k ops)
    {
        #[derive(Clone, Eq, PartialEq, Hash)]
        struct KeyOwned(String, String, String);
        trait KeyBorrow {
            fn parts(&self) -> (&str, &str, &str);
        }
        impl KeyBorrow for KeyOwned {
            fn parts(&self) -> (&str, &str, &str) {
                (&self.0, &self.1, &self.2)
            }
        }
        impl KeyBorrow for (&str, &str, &str) {
            fn parts(&self) -> (&str, &str, &str) {
                (self.0, self.1, self.2)
            }
        }
        impl<'a> Borrow<dyn KeyBorrow + 'a> for KeyOwned {
            fn borrow(&self) -> &(dyn KeyBorrow + 'a) {
                self
            }
        }
        impl PartialEq for dyn KeyBorrow + '_ {
            fn eq(&self, other: &Self) -> bool {
                self.parts() == other.parts()
            }
        }
        impl Eq for dyn KeyBorrow + '_ {}
        impl std::hash::Hash for dyn KeyBorrow + '_ {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.parts().hash(state);
            }
        }

        let shard_ids: Vec<IndexId> = (0..256)
            .map(|s| IndexId {
                tenant: "tenant-bench".into(),
                index: format!("bench-1b__s{s:04}"),
            })
            .collect();
        let shard_buckets: Vec<String> = (0..256).map(|s| format!("pool-b{}", s % 4)).collect();
        let record = IndexRecord {
            id: IndexId {
                tenant: "tenant-bench".into(),
                index: "bench-1b".into(),
            },
            bucket: "bench-1b".into(),
            name: "default".into(),
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 768,
                metric: Metric::Cosine,
            },
            created_at_ms: 0,
            non_filterable_metadata_keys: Vec::new(),
            shard_ids,
            shard_buckets,
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            tags: BTreeMap::new(),
        };
        let owned_map: HashMap<(String, String, String), IndexRecord> = HashMap::from([(
            ("tenant-bench".into(), "bench-1b".into(), "default".into()),
            record.clone(),
        )]);
        let mut arc_inner: HashMap<KeyOwned, Arc<IndexRecord>> = HashMap::new();
        arc_inner.insert(
            KeyOwned("tenant-bench".into(), "bench-1b".into(), "default".into()),
            Arc::new(record),
        );
        let arc_map = RwLock::new(arc_inner);

        let iters = 100_000usize;
        let t_owned = Instant::now();
        let mut owned_shards = 0usize;
        for _ in 0..iters {
            let key = (
                "tenant-bench".to_owned(),
                "bench-1b".to_owned(),
                "default".to_owned(),
            );
            let rec = owned_map.get(&key).unwrap().clone();
            owned_shards += rec.shard_ids.len();
        }
        let dt_owned = t_owned.elapsed();

        let t_arc = Instant::now();
        let mut arc_shards = 0usize;
        for _ in 0..iters {
            let key: (&str, &str, &str) = ("tenant-bench", "bench-1b", "default");
            let guard = arc_map.read().unwrap();
            let rec = Arc::clone(guard.get(&key as &dyn KeyBorrow).unwrap());
            drop(guard);
            arc_shards += rec.shard_ids.len();
        }
        let dt_arc = t_arc.elapsed();
        assert_eq!(owned_shards, arc_shards);
        black_box((owned_shards, arc_shards));
        println!(
            "(a) 256-shard IndexRecord lookup ({iters} ops): owned_clone={:.1} ns/op | borrowed_arc={:.1} ns/op | speedup={:.2}x",
            dt_owned.as_nanos() as f64 / iters as f64,
            dt_arc.as_nanos() as f64 / iters as f64,
            dt_owned.as_secs_f64() / dt_arc.as_secs_f64(),
        );
    }

    // (b) Native bearer header verification throughput (100k ops)
    {
        let token = "s3s_live_kbench123456_secretvalue0000001";
        let verifier = SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "kbench123456".into(),
                token.into(),
                "tenant-bench".into(),
            )])
            .unwrap();
        let headers = vec![
            ("Host".into(), "129-212-242-17.sslip.io".into()),
            ("Content-Type".into(), "application/json".into()),
            ("Accept".into(), "application/json".into()),
            ("User-Agent".into(), "httpx/0.28.1".into()),
            ("X-Forwarded-Proto".into(), "https".into()),
            ("X-Request-Id".into(), "req-bench-0001".into()),
            ("Content-Length".into(), "17072".into()),
            ("Authorization".into(), format!("Bearer {token}")),
        ];
        let iters = 100_000usize;
        let t0 = Instant::now();
        let mut tenant_bytes = 0usize;
        for _ in 0..iters {
            let auth = verifier
                .verify_native_bearer_at(&headers, 1_700_000_000)
                .unwrap();
            tenant_bytes += auth.tenant.len();
        }
        let dt = t0.elapsed();
        black_box(tenant_bytes);
        println!(
            "(b) verify_native_bearer_at 8-header ({iters} ops): {:.1} ns/op ({:.2} Mops/s)",
            dt.as_nanos() as f64 / iters as f64,
            iters as f64 / dt.as_secs_f64() / 1e6,
        );
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        // (c) s3v_commit::ObjectMetadata::snapshot() Allocated cached base vs uncached cold (500 ops)
        {
            let shared = Arc::new(object_store::memory::InMemory::new());
            let writer_meta =
                s3v_commit::ObjectMetadata::new(shared.clone(), "w12_slot_bench", None)
                    .unwrap()
                    .with_production_defaults();
            let id = IndexId {
                tenant: "tenant-bench".into(),
                index: "idx-slot".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 768,
                metric: Metric::Cosine,
            };
            writer_meta.create_index(&id, &schema).await.unwrap();
            let token: WriterToken = writer_meta.claim_writer(&id, "writer").await.unwrap();
            drop(token);

            let warm_reader =
                s3v_commit::ObjectMetadata::new(shared.clone(), "w12_slot_bench", None)
                    .unwrap()
                    .with_production_defaults();
            let _ = warm_reader.snapshot(&id).await.unwrap();

            let iters = 500usize;
            let t_warm = Instant::now();
            let mut warm_cur = 0u64;
            for _ in 0..iters {
                let s = warm_reader.snapshot(&id).await.unwrap();
                warm_cur = warm_cur.wrapping_add(s.cursor);
            }
            let dt_warm = t_warm.elapsed();

            let t_cold = Instant::now();
            let mut cold_cur = 0u64;
            for _ in 0..iters {
                let uncached =
                    s3v_commit::ObjectMetadata::new(shared.clone(), "w12_slot_bench", None)
                        .unwrap()
                        .with_production_defaults();
                let s = uncached.snapshot(&id).await.unwrap();
                cold_cur = cold_cur.wrapping_add(s.cursor);
            }
            let dt_cold = t_cold.elapsed();
            assert_eq!(warm_cur, cold_cur);
            black_box((warm_cur, cold_cur));
            println!(
                "(c) Allocated slot snapshot ({iters} ops): uncached={:.2} us/op | overlapped_warm={:.2} us/op | speedup={:.2}x",
                dt_cold.as_secs_f64() * 1e6 / iters as f64,
                dt_warm.as_secs_f64() * 1e6 / iters as f64,
                dt_cold.as_secs_f64() / dt_warm.as_secs_f64(),
            );
        }

        // (d) 8-task concurrent warm Eventual NativeApi query (16-shard index_cache Arc + RwLock Eventual snapshot)
        {
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    Arc::new(ObjectStoreBlob::new(Arc::new(
                        object_store::memory::InMemory::new(),
                    ))),
                    EngineLimits {
                        operations: 256,
                        cpu_tasks: 256,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_checkpoint_cache(64 * 1024 * 1024),
            );
            let api = Arc::new(
                Api::new(
                    engine,
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "w12-ev-bench".into(),
                    },
                )
                .unwrap()
                .with_operation_limit(256),
            );
            let native = Arc::new(NativeApi::new(api));
            let principal = Principal::local("tenant-bench".into()).unwrap();
            let ns = NamespaceRef {
                namespace: "ns-ev".into(),
                index: "default".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            };
            native
                .create_namespace_with_shards(&principal, &ns, &schema, Vec::new(), Some(16))
                .await
                .unwrap();

            let qvec: Vec<f32> = (0..64).map(|d| if d == 0 { 1.0 } else { 0.0 }).collect();
            let req = NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some(qvec),
                text_query: None,
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            };
            let opts = NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 30_000,
                },
                facets: Vec::new(),
                explain: false,
            };
            let _ = native
                .query_with_options(&principal, req.clone(), opts.clone())
                .await
                .unwrap();

            let tasks = 8usize;
            let per_task = 200usize;
            let total_ops = tasks * per_task;
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tasks);
            for _ in 0..tasks {
                let native = Arc::clone(&native);
                let principal = principal.clone();
                let req = req.clone();
                let opts = opts.clone();
                handles.push(tokio::spawn(async move {
                    let mut sum = 0usize;
                    for _ in 0..per_task {
                        let res = native
                            .query_with_options(&principal, req.clone(), opts.clone())
                            .await
                            .unwrap();
                        sum = sum.wrapping_add(res.hits.len());
                    }
                    sum
                }));
            }
            let mut total_sum = 0usize;
            for h in handles {
                total_sum = total_sum.wrapping_add(h.await.unwrap());
            }
            let dt = t0.elapsed();
            black_box(total_sum);
            println!(
                "(d) 8-task concurrent warm 16-shard Eventual NativeApi::query ({total_ops} q): {:.1} us/q ({:.2} kQPS)",
                dt.as_secs_f64() * 1e6 / total_ops as f64,
                total_ops as f64 / dt.as_secs_f64() / 1e3,
            );
        }
    });
}

#[test]
#[ignore = "Wave 13 release microbenchmark covering PreparedRaBitQTables 2-stage pruning, single-pass point decode, cached slot-only snapshot, and strong query QPS"]
fn wave13_rabitq_point_read_and_slot_microbench() {
    use s3search::api::{
        Api, ApiConfig,
        native::{
            NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
        },
    };
    use s3search::catalog::MemoryCatalog;
    use s3search::engine::{Engine, EngineLimits, Principal, ReadConsistency};
    use s3search::metadata::memory::MemoryMetadata;
    use s3search::model::FORMAT_VERSION;
    use s3search::storage::ObjectStoreBlob;
    use s3search::text::FusionStrategy;

    println!("\n=== WAVE 13 RELEASE MICROBENCHMARKS ===");

    // (a) RaBitQ 768d (24x512=12,288 vecs/q): per-frame BitPlaneTables<4> vs PreparedRaBitQTables<4> + 2-stage pruning
    {
        let dim = 768usize;
        let clusters = 24usize;
        let rows_per_cluster = 512usize;
        let queries = 20usize;
        let center: Vec<f64> = (0..dim).map(|i| ((i % 19) as f64 - 9.0) * 0.03).collect();
        let norm_c = center.iter().map(|v| v * v).sum::<f64>().sqrt();
        let center_unit: Vec<f64> = center.iter().map(|v| v / norm_c).collect();
        let docs: Vec<VersionedDocument> = (0..rows_per_cluster)
            .map(|r| {
                make_doc(
                    format!("doc-{r:04}"),
                    (r + 1) as u64,
                    (0..dim)
                        .map(|i| (((i * 7 + r * 13) % 31) as f32 - 15.0) * 0.05)
                        .collect(),
                    false,
                )
            })
            .collect();
        let payload = encode_with_metric(
            Encoding::RaBitQ,
            Metric::Cosine,
            &center_unit,
            dim,
            docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
        let c_rot = rabitq::rotate(dim, &center_unit).unwrap();
        let query: Vec<f32> = (0..dim)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let coords = coordinates(Metric::Cosine, &query);
        let q_rot = rabitq::rotate(dim, &coords).unwrap();
        let q_norm = coords.iter().map(|v| v * v).sum::<f64>().sqrt();
        let q_rel_norm_sq: f64 = coords
            .iter()
            .zip(&center_unit)
            .map(|(a, b)| {
                let d = a - b;
                d * d
            })
            .sum();
        let tables = s3v_index::compact_candidates::PreparedRaBitQTables::<4>::from_rotated_diff(
            dim, &q_rot, &c_rot,
        )
        .unwrap()
        .unwrap();
        let total_vecs = (queries * clusters * rows_per_cluster) as f64;

        let t_per_frame = Instant::now();
        let mut sum_per_frame = 0.0_f64;
        for _ in 0..queries {
            for _ in 0..clusters {
                let mut cutoff = 0.45_f64;
                owned
                    .score_with_threshold_prepared::<4, _, _>(
                        Some(&center_unit),
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, d, c| {
                            sum_per_frame += d;
                            *c = (*c).min(d);
                        },
                    )
                    .unwrap();
            }
        }
        let dt_per_frame = t_per_frame.elapsed();

        let t_prepared = Instant::now();
        let mut sum_prepared = 0.0_f64;
        for _ in 0..queries {
            for _ in 0..clusters {
                let mut cutoff = 0.45_f64;
                owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        Some(&center_unit),
                        Metric::Cosine,
                        &query,
                        Some(Some(q_norm)),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(&tables),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, d, c| {
                            sum_prepared += d;
                            *c = (*c).min(d);
                        },
                    )
                    .unwrap();
            }
        }
        let dt_prepared = t_prepared.elapsed();
        assert!((sum_per_frame - sum_prepared).abs() < 1e-9);
        black_box((sum_per_frame, sum_prepared));
        println!(
            "(a) RaBitQ 768d bp4 (24x512=12,288 vecs/q): per_frame={:.2} ms/q ({:.1} ns/v) | cluster_prepared={:.2} ms/q ({:.1} ns/v) | speedup={:.2}x",
            dt_per_frame.as_secs_f64() * 1e3 / queries as f64,
            dt_per_frame.as_nanos() as f64 / total_vecs,
            dt_prepared.as_secs_f64() * 1e3 / queries as f64,
            dt_prepared.as_nanos() as f64 / total_vecs,
            dt_per_frame.as_secs_f64() / dt_prepared.as_secs_f64(),
        );
    }

    // (b) Single-pass decode_packed_selected_keys_with_admit vs inspect + decode double-scan (300x768d, k=8)
    {
        let dim = 768usize;
        let id = IndexId {
            tenant: "tenant-w13".into(),
            index: "idx-w13".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let meta_docs: Vec<VersionedDocument> = (0..300usize)
            .map(|i| {
                make_doc(
                    format!("doc-{i:04}"),
                    (i + 1) as u64,
                    vec![0.125_f32; dim],
                    true,
                )
            })
            .collect();
        let pages = encode_packed_pages(&id, &schema, 500, &meta_docs).unwrap();
        let page = &pages[0].0;
        let selected = BTreeSet::from([
            "doc-0010", "doc-0042", "doc-0088", "doc-0120", "doc-0165", "doc-0199", "doc-0240",
            "doc-0280",
        ]);
        let iters = 300usize;

        let t_double = Instant::now();
        let mut acc_double = 0usize;
        for _ in 0..iters {
            let stats = inspect_packed_records(page, &id, &schema, 500).unwrap();
            let recs = decode_packed_selected_keys(page, &id, &schema, 500, &selected).unwrap();
            acc_double += stats.header_bytes + recs.len();
        }
        let dt_double = t_double.elapsed();

        let t_single = Instant::now();
        let mut acc_single = 0usize;
        for _ in 0..iters {
            let (recs, header_bytes) = decode_packed_selected_keys_with_admit(
                page,
                &id,
                &schema,
                500,
                &selected,
                |stats| Ok::<usize, s3v_format::FormatError>(stats.header_bytes),
            )
            .unwrap();
            acc_single += header_bytes + recs.len();
        }
        let dt_single = t_single.elapsed();
        assert_eq!(acc_double, acc_single);
        black_box((acc_double, acc_single));
        println!(
            "(b) Packed 768d Selected k=8 ({} KiB meta, 300 docs): double_scan={:.1} us/page | single_pass_admit={:.1} us/page | speedup={:.2}x",
            page.len() / 1024,
            dt_double.as_secs_f64() * 1e6 / iters as f64,
            dt_single.as_secs_f64() * 1e6 / iters as f64,
            dt_double.as_secs_f64() / dt_single.as_secs_f64(),
        );
    }

    // (c) & (d) Cached-base slot-only snapshot (legacy head skipped) + 8-task Strong 16-shard NativeApi::query
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        // (c) Cached-base SlotRuntime::snapshot() vs uncached cold snapshot
        {
            let shared = Arc::new(object_store::memory::InMemory::new());
            let writer =
                s3v_commit::ObjectMetadata::new(shared.clone(), "w13_slot_bench", None)
                    .unwrap()
                    .with_production_defaults();
            let id = IndexId {
                tenant: "tenant-w13".into(),
                index: "idx-slot-w13".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            };
            writer.create_index(&id, &schema).await.unwrap();
            let _token = writer.claim_writer(&id, "writer").await.unwrap();
            let warm_reader =
                s3v_commit::ObjectMetadata::new(shared.clone(), "w13_slot_bench", None)
                    .unwrap()
                    .with_production_defaults();
            let _ = warm_reader.snapshot(&id).await.unwrap();

            let iters = 500usize;
            let t_warm = Instant::now();
            let mut warm_cur = 0u64;
            for _ in 0..iters {
                let s = warm_reader.snapshot(&id).await.unwrap();
                warm_cur = warm_cur.wrapping_add(s.cursor);
            }
            let dt_warm = t_warm.elapsed();

            let t_cold = Instant::now();
            let mut cold_cur = 0u64;
            for _ in 0..iters {
                let uncached =
                    s3v_commit::ObjectMetadata::new(shared.clone(), "w13_slot_bench", None)
                        .unwrap()
                        .with_production_defaults();
                let s = uncached.snapshot(&id).await.unwrap();
                cold_cur = cold_cur.wrapping_add(s.cursor);
            }
            let dt_cold = t_cold.elapsed();
            assert_eq!(warm_cur, cold_cur);
            black_box((warm_cur, cold_cur));
            println!(
                "(c) Allocated slot snapshot ({iters} ops): uncached={:.2} us/op | cached_slot_only={:.2} us/op | speedup={:.2}x",
                dt_cold.as_secs_f64() * 1e6 / iters as f64,
                dt_warm.as_secs_f64() * 1e6 / iters as f64,
                dt_cold.as_secs_f64() / dt_warm.as_secs_f64(),
            );
        }

        // (d) 8-task concurrent warm 16-shard Strong NativeApi::query
        {
            let metadata = Arc::new(MemoryMetadata::new());
            let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    Arc::new(ObjectStoreBlob::new(Arc::new(
                        object_store::memory::InMemory::new(),
                    ))),
                    EngineLimits {
                        operations: 256,
                        cpu_tasks: 256,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_checkpoint_cache(64 * 1024 * 1024),
            );
            let api = Arc::new(
                Api::new(
                    engine,
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "w13-str-bench".into(),
                    },
                )
                .unwrap()
                .with_operation_limit(256),
            );
            let native = Arc::new(NativeApi::new(api));
            let principal = Principal::local("tenant-bench".into()).unwrap();
            let ns = NamespaceRef {
                namespace: "ns-str".into(),
                index: "default".into(),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            };
            native
                .create_namespace_with_shards(&principal, &ns, &schema, Vec::new(), Some(16))
                .await
                .unwrap();

            let qvec: Vec<f32> = (0..64).map(|d| if d == 0 { 1.0 } else { 0.0 }).collect();
            let req = NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some(qvec),
                text_query: None,
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            };
            let opts = NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Strong,
                facets: Vec::new(),
                explain: false,
            };
            let _ = native
                .query_with_options(&principal, req.clone(), opts.clone())
                .await
                .unwrap();

            let tasks = 8usize;
            let per_task = 200usize;
            let total_ops = tasks * per_task;
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tasks);
            for _ in 0..tasks {
                let native = Arc::clone(&native);
                let principal = principal.clone();
                let req = req.clone();
                let opts = opts.clone();
                handles.push(tokio::spawn(async move {
                    let mut sum = 0usize;
                    for _ in 0..per_task {
                        let res = native
                            .query_with_options(&principal, req.clone(), opts.clone())
                            .await
                            .unwrap();
                        sum = sum.wrapping_add(res.hits.len());
                    }
                    sum
                }));
            }
            let mut total_sum = 0usize;
            for h in handles {
                total_sum = total_sum.wrapping_add(h.await.unwrap());
            }
            let dt = t0.elapsed();
            black_box(total_sum);
            println!(
                "(d) 8-task concurrent warm 16-shard Strong NativeApi::query ({total_ops} q): {:.1} us/q ({:.2} kQPS)",
                dt.as_secs_f64() * 1e6 / total_ops as f64,
                total_ops as f64 / dt.as_secs_f64() / 1e3,
            );
        }
    });
}
