use super::*;
use std::time::Duration;

fn sorted_opt(opt: Option<GlobalRerankSelection>) -> Option<Vec<usize>> {
    opt.map(|mut selection| {
        selection.keep.sort_unstable();
        selection.keep
    })
}

fn proven(scores: Vec<(f64, u64, usize)>) -> Vec<GlobalRerankCandidate> {
    scores
        .into_iter()
        .map(|(distance, sequence, local_idx)| GlobalRerankCandidate {
            distance,
            sequence,
            local_idx,
            proven_match: true,
        })
        .collect()
}

fn mixed(scores: Vec<(f64, u64, usize, bool)>) -> Vec<GlobalRerankCandidate> {
    scores
        .into_iter()
        .map(
            |(distance, sequence, local_idx, proven_match)| GlobalRerankCandidate {
                distance,
                sequence,
                local_idx,
                proven_match,
            },
        )
        .collect()
}

#[tokio::test]
async fn global_rerank_prunes_weak_shards_to_zero_candidates() {
    let coord = Arc::new(GlobalRerankCoordinator::new(3, 3));
    let (r0, r1, r2) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.1, 1, 0), (0.3, 2, 1), (0.9, 3, 2)]),
                )
                .await
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.2, 4, 0), (1.5, 5, 1)]),
                )
                .await
        }),
        with_global_rerank_shard(coord.clone(), 2, async {
            coord
                .submit_and_wait(
                    2,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(2.0, 6, 0), (3.0, 7, 1)]),
                )
                .await
        }),
    );
    assert_eq!(sorted_opt(r0), Some(vec![0, 1]));
    assert_eq!(sorted_opt(r1), Some(vec![0]));
    assert_eq!(sorted_opt(r2), Some(vec![]));
}

#[tokio::test]
async fn global_rerank_early_exit_sibling_releases_waiters() {
    let coord = Arc::new(GlobalRerankCoordinator::new(2, 2));
    let waiter = with_global_rerank_shard(coord.clone(), 0, async {
        coord
            .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.4, 10, 0)]))
            .await
    });
    let early_exit = with_global_rerank_shard(coord.clone(), 1, async {
        // Simulates a non-compact or empty shard returning before compact search.
        42usize
    });
    let (kept, exited) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(waiter, early_exit)
    })
    .await
    .expect("early-exit sibling must unblock waiting shard immediately");
    assert_eq!(exited, 42);
    assert_eq!(sorted_opt(kept), Some(vec![0]));
}

#[tokio::test]
async fn global_rerank_mixed_encoding_skips_pruning_safely() {
    let coord = Arc::new(GlobalRerankCoordinator::new(2, 1));
    let (r0, r1) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.1, 1, 0)]))
                .await
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(1, s3v_index::Encoding::Int8, proven(vec![(5.0, 2, 0)]))
                .await
        }),
    );
    assert_eq!(r0, None);
    assert_eq!(r1, None);
}

#[tokio::test]
async fn global_rerank_quorum_releases_fast_shards_and_filters_straggler() {
    tokio::time::pause();
    let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        2,
        Duration::from_millis(5),
    ));
    let (tx_straggler, rx_straggler) = tokio::sync::oneshot::channel::<()>();

    let c0 = Arc::clone(&coord);
    let c1 = Arc::clone(&coord);
    let c2 = Arc::clone(&coord);
    let c3 = Arc::clone(&coord);

    let quorum_fut = async move {
        tokio::join!(
            with_global_rerank_shard(c0.clone(), 0, async {
                c0.submit_and_wait(
                    0,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.2, 1, 0), (2.0, 2, 1)]),
                )
                .await
            }),
            with_global_rerank_shard(c1.clone(), 1, async {
                c1.submit_and_wait(
                    1,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.5, 3, 0), (1.0, 4, 1)]),
                )
                .await
            }),
            with_global_rerank_shard(c2.clone(), 2, async {
                c2.submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(1.5, 5, 0)]))
                    .await
            }),
        )
    };
    let straggler_fut = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
        let _ = rx_straggler.await;
        c3.submit_and_wait(
            3,
            s3v_index::Encoding::RaBitQ,
            proven(vec![(0.1, 10, 0), (0.9, 11, 1)]),
        )
        .await
    }));

    // Quorum (3/4 shards) must release after 5ms grace WITHOUT waiting for shard 3!
    let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_fut)
        .await
        .expect("quorum shards must release ahead of straggler");
    assert_eq!(sorted_opt(r0), Some(vec![0]));
    assert_eq!(sorted_opt(r1), Some(vec![0]));
    assert_eq!(sorted_opt(r2), Some(vec![]));

    // Now release straggler shard 3: its 0.1 candidate <= watermark (0.5) is kept,
    // while its 0.9 candidate > 0.5 is pruned immediately!
    tx_straggler.send(()).unwrap();
    let r3 = straggler_fut.await.unwrap();
    assert_eq!(sorted_opt(r3), Some(vec![0]));
}

#[tokio::test]
async fn global_rerank_quorum_watermark_exact_cutoff_parity() {
    tokio::time::pause();

    // Case 1: combined.len() == global_budget (max distance in unsorted combined sets cutoff).
    let coord_eq = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        4,
        Duration::from_millis(5),
    ));
    let (tx_eq, rx_eq) = tokio::sync::oneshot::channel::<()>();
    let (c0, c1, c2, c3) = (
        Arc::clone(&coord_eq),
        Arc::clone(&coord_eq),
        Arc::clone(&coord_eq),
        Arc::clone(&coord_eq),
    );
    let quorum_eq = async move {
        tokio::join!(
            with_global_rerank_shard(c0.clone(), 0, async {
                c0.submit_and_wait(
                    0,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.8, 1, 0), (0.2, 2, 1)]),
                )
                .await
            }),
            with_global_rerank_shard(c1.clone(), 1, async {
                c1.submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.5, 3, 0)]))
                    .await
            }),
            with_global_rerank_shard(c2.clone(), 2, async {
                c2.submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.8, 4, 0)]))
                    .await
            }),
        )
    };
    let straggler_eq = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
        let _ = rx_eq.await;
        c3.submit_and_wait(
            3,
            s3v_index::Encoding::RaBitQ,
            proven(vec![(0.800001, 12, 0), (0.8, 11, 1), (0.1, 10, 2)]),
        )
        .await
    }));
    let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_eq)
        .await
        .expect("quorum shards release for == budget");
    assert_eq!(sorted_opt(r0), Some(vec![0, 1]));
    assert_eq!(sorted_opt(r1), Some(vec![0]));
    assert_eq!(sorted_opt(r2), Some(vec![0]));
    tx_eq.send(()).unwrap();
    let r3 = straggler_eq.await.unwrap();
    assert_eq!(sorted_opt(r3), Some(vec![1, 2]));

    // Case 2: combined.len() > global_budget with ties at the cutoff boundary.
    let coord_gt = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        3,
        Duration::from_millis(5),
    ));
    let (tx_gt, rx_gt) = tokio::sync::oneshot::channel::<()>();
    let (c0, c1, c2, c3) = (
        Arc::clone(&coord_gt),
        Arc::clone(&coord_gt),
        Arc::clone(&coord_gt),
        Arc::clone(&coord_gt),
    );
    let quorum_gt = async move {
        tokio::join!(
            with_global_rerank_shard(c0.clone(), 0, async {
                c0.submit_and_wait(
                    0,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.9, 5, 0), (0.3, 2, 1), (0.5, 8, 2)]),
                )
                .await
            }),
            with_global_rerank_shard(c1.clone(), 1, async {
                c1.submit_and_wait(
                    1,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.5, 4, 0), (0.1, 1, 1)]),
                )
                .await
            }),
            with_global_rerank_shard(c2.clone(), 2, async {
                c2.submit_and_wait(
                    2,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.5, 3, 0), (1.2, 6, 1)]),
                )
                .await
            }),
        )
    };
    let straggler_gt = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
        let _ = rx_gt.await;
        c3.submit_and_wait(
            3,
            s3v_index::Encoding::RaBitQ,
            proven(vec![(0.5001, 22, 0), (0.5, 21, 1), (0.4, 20, 2)]),
        )
        .await
    }));
    let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_gt)
        .await
        .expect("quorum shards release for > budget");
    assert_eq!(sorted_opt(r0), Some(vec![1]));
    assert_eq!(sorted_opt(r1), Some(vec![1]));
    assert_eq!(sorted_opt(r2), Some(vec![0]));
    tx_gt.send(()).unwrap();
    let r3 = straggler_gt.await.unwrap();
    assert_eq!(sorted_opt(r3), Some(vec![1, 2]));
}

#[tokio::test]
async fn global_approx_cutoff_prunes_multi_wave_192_shards_as_superset() {
    let budget = 16usize;
    let shard_count = 192usize;
    let all_scores: Vec<Vec<(f64, u64, usize)>> = (0..shard_count)
        .map(|shard| {
            // First wave has crisp near candidates (0.01..0.16); wave 2 has one close tie/winner
            // (0.015 on shard 65); wave 3 has only distant candidates (0.50..0.90).
            if shard < 16 {
                vec![
                    (0.01 * (shard as f64 + 1.0), (shard as u64) + 1, 0),
                    (0.80 + 0.001 * shard as f64, (shard as u64) + 1000, 1),
                ]
            } else if shard == 65 {
                vec![(0.015, 5000, 0), (0.95, 5001, 1)]
            } else {
                vec![
                    (0.50 + 0.001 * shard as f64, (shard as u64) + 2000, 0),
                    (0.75 + 0.001 * shard as f64, (shard as u64) + 3000, 1),
                ]
            }
        })
        .collect();

    // Monolithic reference over all 192 shards.
    let mono_coord = Arc::new(GlobalRerankCoordinator::new(shard_count, budget));
    let mono_futs = all_scores.iter().enumerate().map(|(slot, scores)| {
        let coord = Arc::clone(&mono_coord);
        let scores = proven(scores.clone());
        with_global_rerank_shard(coord.clone(), slot, async move {
            coord
                .submit_and_wait(slot, s3v_index::Encoding::ExRaBitQ4, scores)
                .await
                .unwrap()
                .keep
        })
    });
    let mono_kept = futures::future::join_all(mono_futs).await;

    // Multi-wave (3 x 64 shards) sharing GlobalApproxCutoff.
    let cutoff = Arc::new(GlobalApproxCutoff::new(budget));
    let mut wave_kept = Vec::with_capacity(shard_count);
    for wave in all_scores.chunks(64) {
        let coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            wave.len(),
            budget,
            Some(Arc::clone(&cutoff)),
        ));
        let futs = wave.iter().enumerate().map(|(slot, scores)| {
            let c = Arc::clone(&coord);
            let scores = proven(scores.clone());
            with_global_rerank_shard(c.clone(), slot, async move {
                c.submit_and_wait(slot, s3v_index::Encoding::ExRaBitQ4, scores)
                    .await
                    .unwrap()
                    .keep
            })
        });
        wave_kept.extend(futures::future::join_all(futs).await);
    }

    // 1) Multi-wave kept set is a 100% superset of monolithic kept set.
    for (shard, (mono, wave)) in mono_kept.iter().zip(&wave_kept).enumerate() {
        for idx in mono {
            assert!(
                wave.contains(idx),
                "shard {shard} missing monolithic survivor {idx}"
            );
        }
    }
    // 2) Close candidate in wave 2 (shard 65) survives.
    assert!(wave_kept[65].contains(&0));
    // 3) All distant shards in wave 3 (128..192) skip rerank completely!
    for (shard, kept) in wave_kept.iter().enumerate().take(shard_count).skip(128) {
        assert!(
            kept.is_empty(),
            "expected wave-3 distant shard {shard} to prune to 0, got {kept:?}"
        );
    }

    // Single-shard trailing wave with prior cutoff (e.g. 65 shards = 64 + 1) still prunes!
    let cutoff_trail = Arc::new(GlobalApproxCutoff::new(1));
    let c1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        1,
        Some(Arc::clone(&cutoff_trail)),
    ));
    let _ = tokio::join!(
        with_global_rerank_shard(c1.clone(), 0, async {
            c1.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.05, 1, 0)]),
            )
            .await
        }),
        with_global_rerank_shard(c1.clone(), 1, async {
            c1.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.90, 2, 0)]),
            )
            .await
        }),
    );
    let c_tail = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        1,
        1,
        Some(Arc::clone(&cutoff_trail)),
    ));
    let tail_kept = with_global_rerank_shard(c_tail.clone(), 0, async {
        c_tail
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.80, 3, 0)]),
            )
            .await
    })
    .await;
    assert_eq!(sorted_opt(tail_kept), Some(Vec::new()));
}

#[tokio::test]
async fn global_approx_cutoff_handles_mixed_encoding_and_quorum_across_waves() {
    tokio::time::pause();
    // Mixed encodings across waves must disable cross-wave seeding safely without dropping
    // current-wave uniform candidates or panicking.
    let cutoff = Arc::new(GlobalApproxCutoff::new(1));
    let w1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        1,
        Some(Arc::clone(&cutoff)),
    ));
    let (r0, r1) = tokio::join!(
        with_global_rerank_shard(w1.clone(), 0, async {
            w1.submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.01, 1, 0)]))
                .await
        }),
        with_global_rerank_shard(w1.clone(), 1, async {
            w1.submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 2, 0)]))
                .await
        }),
    );
    assert_eq!(sorted_opt(r0), Some(vec![0]));
    assert_eq!(sorted_opt(r1), Some(vec![]));

    let w2 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        1,
        Some(Arc::clone(&cutoff)),
    ));
    let (e0, e1) = tokio::join!(
        with_global_rerank_shard(w2.clone(), 0, async {
            w2.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.80, 3, 0)]),
            )
            .await
        }),
        with_global_rerank_shard(w2.clone(), 1, async {
            w2.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.95, 4, 0)]),
            )
            .await
        }),
    );
    // Must still prune uniformly within Wave 2 rather than pruning Wave 2 against RaBitQ 0.01.
    assert_eq!(sorted_opt(e0), Some(vec![0]));
    assert_eq!(sorted_opt(e1), Some(vec![]));

    // Quorum grace inside Wave 1 still publishes cutoff for Wave 2 cleanly.
    let cutoff_q = Arc::new(GlobalApproxCutoff::new(2));
    let coord_q = Arc::new(GlobalRerankCoordinator::with_quorum_grace_and_cutoff(
        4,
        2,
        Duration::from_millis(5),
        Some(Arc::clone(&cutoff_q)),
    ));
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let coord_s = Arc::clone(&coord_q);
    let straggler = tokio::spawn(with_global_rerank_shard(coord_s.clone(), 3, async move {
        let _ = rx.await;
        coord_s
            .submit_and_wait(3, s3v_index::Encoding::RaBitQ, proven(vec![(0.90, 99, 0)]))
            .await
    }));
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(
            with_global_rerank_shard(coord_q.clone(), 0, async {
                coord_q
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(coord_q.clone(), 1, async {
                coord_q
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                    .await
            }),
            with_global_rerank_shard(coord_q.clone(), 2, async {
                coord_q
                    .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.40, 3, 0)]))
                    .await
            }),
        )
    })
    .await
    .expect("wave 1 quorum releases");
    tx.send(()).unwrap();
    assert_eq!(sorted_opt(straggler.await.unwrap()), Some(Vec::new()));

    let wave2_q = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&cutoff_q)),
    ));
    let (q0, q1) = tokio::join!(
        with_global_rerank_shard(wave2_q.clone(), 0, async {
            wave2_q
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.02, 10, 0)]))
                .await
        }),
        with_global_rerank_shard(wave2_q.clone(), 1, async {
            wave2_q
                .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.60, 11, 0)]))
                .await
        }),
    );
    assert_eq!(sorted_opt(q0), Some(vec![0]));
    assert_eq!(sorted_opt(q1), Some(Vec::new()));

    // Verify cross-wave exact `(distance, sequence)` ties prefer existing prior-wave
    // survivors rather than causing redundant canonical GETs on tied later-wave rows.
    let tie_cutoff = Arc::new(GlobalApproxCutoff::new(2));
    let tie_w1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&tie_cutoff)),
    ));
    let (tw1_a, tw1_b) = tokio::join!(
        with_global_rerank_shard(tie_w1.clone(), 0, async {
            tie_w1
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                .await
        }),
        with_global_rerank_shard(tie_w1.clone(), 1, async {
            tie_w1
                .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                .await
        }),
    );
    assert_eq!(sorted_opt(tw1_a), Some(vec![0]));
    assert_eq!(sorted_opt(tw1_b), Some(vec![0]));
    let tie_w2 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&tie_cutoff)),
    ));
    let (tw2_a, tw2_b) = tokio::join!(
        with_global_rerank_shard(tie_w2.clone(), 0, async {
            tie_w2
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                .await
        }),
        with_global_rerank_shard(tie_w2.clone(), 1, async {
            tie_w2
                .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.20, 3, 0)]))
                .await
        }),
    );
    assert_eq!(sorted_opt(tw2_a), Some(Vec::new()));
    assert_eq!(sorted_opt(tw2_b), Some(Vec::new()));
}

#[tokio::test]
async fn late_proven_count_and_merge_slot_cutoff_table() {
    let make_id = |name: &str| s3v_proto::IndexId {
        tenant: "t-late".into(),
        index: name.into(),
    };

    // 1. record_slot_proven_count is monotonic max and safe for out-of-bounds slots.
    let coord = GlobalRerankCoordinator::new_filtered_with_cutoff(2, 4, None);
    coord.record_slot_proven_count(1, 0);
    assert_eq!(coord.slot_proven_count(1), 0);
    coord.record_slot_proven_count(1, 3);
    assert_eq!(coord.slot_proven_count(1), 3);
    coord.record_slot_proven_count(1, 1);
    assert_eq!(coord.slot_proven_count(1), 3);
    coord.record_slot_proven_count(99, 7);
    assert_eq!(coord.slot_proven_count(99), 0);

    // 2. Slot initially submitted vec![] (Submitted), then supplied late proven candidates
    //    after finalization; merge_slot_cutoff must publish those late candidates.
    let c_sub = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        2, 2, None,
    ));
    c_sub.set_slot_shard_id(0, &make_id("s0"));
    c_sub.set_slot_shard_id(1, &make_id("s1"));
    let _ = tokio::join!(
        with_global_rerank_shard(c_sub.clone(), 0, async {
            c_sub
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                .await
        }),
        with_global_rerank_shard(c_sub.clone(), 1, async {
            c_sub
                .submit_and_wait(1, s3v_index::Encoding::RaBitQ, Vec::new())
                .await
        }),
    );
    let late_sel = c_sub
        .submit_and_wait(
            1,
            s3v_index::Encoding::RaBitQ,
            proven(vec![(0.10, 10, 0), (0.20, 11, 1), (0.90, 12, 2)]),
        )
        .await;
    assert!(late_sel.is_some());
    let target_sub = Arc::new(GlobalApproxCutoff::new(2));
    c_sub.merge_slot_cutoff(1, &target_sub);
    let probe_sub = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        1,
        2,
        Some(Arc::clone(&target_sub)),
    ));
    let pruned_sub = with_global_rerank_shard(probe_sub.clone(), 0, async {
        probe_sub
            .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.30, 99, 0)]))
            .await
    })
    .await;
    assert_eq!(
        sorted_opt(pruned_sub),
        Some(Vec::new()),
        "late proven candidates from Submitted slot must tighten target cutoff"
    );

    // 3. Slot arrived after quorum watermark (Left) and supplied late proven candidates;
    //    merge_slot_cutoff must resolve encoding from finalized_watermark and publish them.
    tokio::time::pause();
    let c_left = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
        4,
        2,
        Duration::from_millis(5),
        None,
        true,
    ));
    for i in 0..4 {
        c_left.set_slot_shard_id(i, &make_id(&format!("l{i}")));
    }
    let waiters = async {
        tokio::join!(
            with_global_rerank_shard(c_left.clone(), 0, async {
                c_left
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(c_left.clone(), 1, async {
                c_left
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.60, 2, 0)]))
                    .await
            }),
            with_global_rerank_shard(c_left.clone(), 2, async {
                c_left
                    .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.70, 3, 0)]))
                    .await
            }),
        )
    };
    let _ = waiters.await;
    assert!(
        c_left.quorum_deadline_triggered(),
        "quorum grace deadline must fire for straggling slot 3"
    );
    let _ = c_left
        .submit_and_wait(
            3,
            s3v_index::Encoding::RaBitQ,
            proven(vec![(0.05, 30, 0), (0.08, 31, 1)]),
        )
        .await;
    let target_left = Arc::new(GlobalApproxCutoff::new(2));
    c_left.merge_slot_cutoff(3, &target_left);
    let probe_left = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        1,
        2,
        Some(Arc::clone(&target_left)),
    ));
    let pruned_left = with_global_rerank_shard(probe_left.clone(), 0, async {
        probe_left
            .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.15, 99, 0)]))
            .await
    })
    .await;
    assert_eq!(
        sorted_opt(pruned_left),
        Some(Vec::new()),
        "late proven candidates from Left slot must tighten target cutoff"
    );

    // 4. Overlapping late retries for both Submitted and Left slots must deduplicate by
    //    sequence before truncating to global_budget so repeated (0.10, 10) never drops (0.20, 11).
    for (name, is_left) in [("submitted_slot", false), ("left_slot", true)] {
        let coord_dup = if is_left {
            Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                4,
                2,
                Duration::from_millis(5),
                None,
                true,
            ))
        } else {
            Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                2, 2, None,
            ))
        };
        let target_slot = if is_left { 3 } else { 1 };
        for i in 0..=target_slot {
            coord_dup.set_slot_shard_id(i, &make_id(&format!("{name}-s{i}")));
        }
        if is_left {
            let _ = tokio::join!(
                with_global_rerank_shard(coord_dup.clone(), 0, async {
                    coord_dup
                        .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord_dup.clone(), 1, async {
                    coord_dup
                        .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.60, 2, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord_dup.clone(), 2, async {
                    coord_dup
                        .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.70, 3, 0)]))
                        .await
                }),
            );
        } else {
            let _ = tokio::join!(
                with_global_rerank_shard(coord_dup.clone(), 0, async {
                    coord_dup
                        .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord_dup.clone(), 1, async {
                    coord_dup
                        .submit_and_wait(1, s3v_index::Encoding::RaBitQ, Vec::new())
                        .await
                }),
            );
        }
        let _ = coord_dup
            .submit_and_wait(
                target_slot,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.10, 10, 0)]),
            )
            .await;
        let _ = coord_dup
            .submit_and_wait(
                target_slot,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.10, 10, 0), (0.20, 11, 1)]),
            )
            .await;
        let target_dup = Arc::new(GlobalApproxCutoff::new(2));
        coord_dup.merge_slot_cutoff(target_slot, &target_dup);
        let probe_dup = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            1,
            2,
            Some(Arc::clone(&target_dup)),
        ));
        let pruned_dup = with_global_rerank_shard(probe_dup.clone(), 0, async {
            probe_dup
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 99, 0)]))
                .await
        })
        .await;
        assert_eq!(
            sorted_opt(pruned_dup),
            Some(Vec::new()),
            "case {name}: dedup-before-truncate must keep distinct second candidate (0.20, 11)"
        );
    }

    // 5. suppress_local_pruning (captured from !shared_seed.is_seeded() at probe start)
    //    prevents width-1 split coordinators of a 2-target probe from pruning against each
    //    other when the shared cutoff started empty, while seeding shared_seed for follow-up.
    let shared_seed = Arc::new(GlobalApproxCutoff::new(2));
    assert!(!shared_seed.is_seeded());
    let suppress_initial = !shared_seed.is_seeded();
    let initial_a = Arc::new(
        GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
            .with_suppress_local_pruning(suppress_initial),
    );
    initial_a.set_slot_shard_id(0, &make_id("init-a"));
    let sel_a = with_global_rerank_shard(initial_a.clone(), 0, async {
        initial_a
            .submit_and_wait(
                0,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.05, 1, 0), (0.10, 2, 1), (0.30, 3, 2), (0.40, 4, 3)]),
            )
            .await
    })
    .await
    .expect("initial shard A selection present");
    assert_eq!(sel_a.keep.len(), 4);
    assert!(!sel_a.pruned_by_cutoff);
    assert!(
        shared_seed.is_seeded(),
        "first width-1 coordinator must seed shared_seed for follow-up probes"
    );
    // Second width-1 coordinator from the SAME initial 2-target probe keeps suppress_initial=true.
    let initial_b = Arc::new(
        GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
            .with_suppress_local_pruning(suppress_initial),
    );
    initial_b.set_slot_shard_id(0, &make_id("init-b"));
    let sel_b = with_global_rerank_shard(initial_b.clone(), 0, async {
        initial_b
            .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 88, 0)]))
            .await
    })
    .await
    .expect("initial shard B selection present");
    assert_eq!(
        sel_b.keep,
        vec![0],
        "second width-1 coordinator of same initial probe must not prune against shard A"
    );
    assert!(!sel_b.pruned_by_cutoff);

    // Follow-up probe created after shared_seed is seeded captures suppress=false and prunes.
    let suppress_next = !shared_seed.is_seeded();
    assert!(!suppress_next);
    let followup_coord = Arc::new(
        GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
            .with_suppress_local_pruning(suppress_next),
    );
    followup_coord.set_slot_shard_id(0, &make_id("next-s0"));
    let next_sel = with_global_rerank_shard(followup_coord.clone(), 0, async {
        followup_coord
            .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 99, 0)]))
            .await
    })
    .await;
    assert_eq!(
        sorted_opt(next_sel),
        Some(Vec::new()),
        "follow-up coordinator must prune against cutoff seeded by initial probe"
    );
}

#[tokio::test]
async fn mixed_encoding_quorum_releases_waiters_before_straggler_without_spinning() {
    tokio::time::pause();
    let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        2,
        Duration::from_millis(5),
    ));
    let (straggler_tx, straggler_rx) = tokio::sync::oneshot::channel::<()>();
    let coord_s = Arc::clone(&coord);
    let straggler = tokio::spawn(with_global_rerank_shard(coord_s.clone(), 3, async move {
        let _ = straggler_rx.await;
        coord_s
            .submit_and_wait(3, s3v_index::Encoding::RaBitQ, proven(vec![(0.9, 9, 0)]))
            .await
    }));

    let waiter_fut = async {
        tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        proven(vec![(0.06, 2, 0)]),
                    )
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 3, 0)]))
                    .await
            }),
        )
    };
    tokio::pin!(waiter_fut);
    // Poll once to register all three fast shards before advancing paused clock past quorum grace.
    assert!(futures::poll!(waiter_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(6)).await;
    let (r0, r1, r2) = tokio::time::timeout(Duration::from_millis(50), waiter_fut)
        .await
        .expect("mixed-encoding quorum must release waiters immediately without spinning");
    assert_eq!((r0, r1, r2), (None, None, None));

    straggler_tx.send(()).unwrap();
    let r3 = tokio::time::timeout(Duration::from_millis(50), straggler)
        .await
        .expect("straggler must exit without waiting after skip_pruning is set")
        .unwrap();
    assert_eq!(r3, None);
}

#[tokio::test]
async fn global_rerank_unresolved_never_advances_cutoff_or_prunes_proven_matches() {
    struct Case {
        name: &'static str,
        global_budget: usize,
        shard0: Vec<(f64, u64, usize, bool)>,
        shard1: Vec<(f64, u64, usize, bool)>,
        expected0: GlobalRerankSelection,
        expected1: GlobalRerankSelection,
    }
    let cases = [
        Case {
            name: "very_close_unresolved_cannot_prune_proven_matches",
            global_budget: 2,
            shard0: vec![(0.01, 1, 0, false), (0.02, 2, 1, false)],
            shard1: vec![(5.0, 3, 0, true), (6.0, 4, 1, true)],
            expected0: GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            },
            expected1: GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            },
        },
        Case {
            name: "unresolved_cannot_combine_with_proven_to_meet_budget",
            global_budget: 3,
            shard0: vec![(0.05, 1, 0, false), (0.10, 2, 1, false)],
            shard1: vec![(1.0, 3, 0, true), (2.0, 4, 1, true)],
            expected0: GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            },
            expected1: GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            },
        },
    ];
    for case in cases {
        let coord = Arc::new(GlobalRerankCoordinator::new(2, case.global_budget));
        let coord0 = Arc::clone(&coord);
        let coord1 = Arc::clone(&coord);
        let s0 = case.shard0;
        let s1 = case.shard1;
        let (r0, r1) = tokio::join!(
            with_global_rerank_shard(coord0.clone(), 0, async move {
                coord0
                    .submit_and_wait(0, s3v_index::Encoding::ExRaBitQ4, mixed(s0))
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord1.clone(), 1, async move {
                coord1
                    .submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, mixed(s1))
                    .await
                    .unwrap()
            }),
        );
        let sort_sel = |mut sel: GlobalRerankSelection| {
            sel.keep.sort_unstable();
            sel
        };
        assert_eq!(sort_sel(r0), case.expected0, "{}", case.name);
        assert_eq!(sort_sel(r1), case.expected1, "{}", case.name);
    }
}

#[tokio::test]
async fn global_rerank_cold_all_unresolved_preserves_all_candidates_without_starvation() {
    let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        3, 2, None,
    ));
    let (r0, r1, r2) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.1, 1, 0, false), (0.2, 2, 1, false)]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.3, 3, 0, false), (0.9, 4, 1, false)]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 2, async {
            coord
                .submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(5.0, 5, 0, false)]),
                )
                .await
                .unwrap()
        }),
    );
    assert!(!r0.pruned_by_cutoff);
    assert!(!r1.pruned_by_cutoff);
    assert!(!r2.pruned_by_cutoff);
    assert_eq!(r0.keep, vec![0, 1]);
    assert_eq!(r1.keep, vec![0, 1]);
    assert_eq!(r2.keep, vec![0]);
}

#[tokio::test]
async fn global_rerank_proven_cutoff_prunes_distant_unresolved_and_keeps_close_unresolved() {
    let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        3, 2, None,
    ));
    let (r0, r1, r2) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![
                        (0.2, 1, 0, true),
                        (0.4, 2, 1, true),
                        (0.9, 3, 2, true),
                    ]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![
                        (0.1, 10, 0, false),
                        (0.4, 11, 1, false),
                        (0.5, 12, 2, false),
                    ]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 2, async {
            coord
                .submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.7, 20, 0, false), (0.8, 21, 1, false)]),
                )
                .await
                .unwrap()
        }),
    );
    assert_eq!(
        r0,
        GlobalRerankSelection {
            keep: vec![0, 1],
            pruned_by_cutoff: true,
        }
    );
    assert_eq!(
        r1,
        GlobalRerankSelection {
            keep: vec![0, 1],
            pruned_by_cutoff: true,
        }
    );
    assert_eq!(
        r2,
        GlobalRerankSelection {
            keep: vec![],
            pruned_by_cutoff: true,
        }
    );
}

#[tokio::test]
async fn global_rerank_cross_wave_cutoff_ignores_unresolved_and_propagates_proven() {
    let cutoff = Arc::new(GlobalApproxCutoff::new(2));

    // Wave 1 has only Unresolved candidates: must NOT seed GlobalApproxCutoff.
    let w1_cold = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&cutoff)),
    ));
    let (c0, c1) = tokio::join!(
        with_global_rerank_shard(w1_cold.clone(), 0, async {
            w1_cold
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.01, 1, 0, false), (0.02, 2, 1, false)]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(w1_cold.clone(), 1, async {
            w1_cold
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.03, 3, 0, false)]),
                )
                .await
                .unwrap()
        }),
    );
    assert!(!c0.pruned_by_cutoff && c0.keep == vec![0, 1]);
    assert!(!c1.pruned_by_cutoff && c1.keep == vec![0]);

    // Wave 2 establishes a ProvenMatch cutoff at 0.30.
    let w2_warm = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&cutoff)),
    ));
    let _ = tokio::join!(
        with_global_rerank_shard(w2_warm.clone(), 0, async {
            w2_warm
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.20, 10, 0, true), (0.80, 11, 1, false)]),
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(w2_warm.clone(), 1, async {
            w2_warm
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.30, 12, 0, true)]),
                )
                .await
                .unwrap()
        }),
    );

    // Wave 3 sees the ProvenMatch cutoff (0.30): keeps <= 0.30 (both proven and unresolved)
    // and prunes > 0.30 (both proven and unresolved).
    let w3 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        2,
        2,
        Some(Arc::clone(&cutoff)),
    ));
    let (p0, p1) = tokio::join!(
        with_global_rerank_shard(w3.clone(), 0, async {
            w3.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.25, 20, 0, false), (0.60, 21, 1, false)]),
            )
            .await
            .unwrap()
        }),
        with_global_rerank_shard(w3.clone(), 1, async {
            w3.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.50, 22, 0, true)]),
            )
            .await
            .unwrap()
        }),
    );
    assert_eq!(
        p0,
        GlobalRerankSelection {
            keep: vec![0],
            pruned_by_cutoff: true,
        }
    );
    assert_eq!(
        p1,
        GlobalRerankSelection {
            keep: vec![],
            pruned_by_cutoff: true,
        }
    );
}

#[tokio::test]
async fn global_rerank_quorum_watermark_preserves_unresolved_without_proven_cutoff_and_prunes_with_it()
 {
    tokio::time::pause();

    // Case A: fast shards only have Unresolved matches -> cutoff_distance is None ->
    // late straggler keeps both close and distant Unresolved rows without pruning.
    let cold_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        2,
        Duration::from_millis(5),
    ));
    let (tx_a, rx_a) = tokio::sync::oneshot::channel::<()>();
    let straggler_a_coord = Arc::clone(&cold_coord);
    let straggler_a = tokio::spawn(with_global_rerank_shard(
        straggler_a_coord.clone(),
        3,
        async move {
            let _ = rx_a.await;
            straggler_a_coord
                .submit_and_wait(
                    3,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.05, 10, 0, false), (9.0, 11, 1, false)]),
                )
                .await
                .unwrap()
        },
    ));
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(
            with_global_rerank_shard(cold_coord.clone(), 0, async {
                cold_coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.1, 1, 0, false)]),
                    )
                    .await
            }),
            with_global_rerank_shard(cold_coord.clone(), 1, async {
                cold_coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.2, 2, 0, false)]),
                    )
                    .await
            }),
            with_global_rerank_shard(cold_coord.clone(), 2, async {
                cold_coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.3, 3, 0, false)]),
                    )
                    .await
            }),
        )
    })
    .await
    .expect("cold quorum releases");
    tx_a.send(()).unwrap();
    let late_a = straggler_a.await.unwrap();
    assert_eq!(
        late_a,
        GlobalRerankSelection {
            keep: vec![0, 1],
            pruned_by_cutoff: false,
        }
    );

    // Case B: fast shards have 2 ProvenMatch rows (0.2, 0.4) -> cutoff_distance = Some(0.4) ->
    // late straggler keeps <= 0.4 Unresolved and prunes > 0.4 Unresolved.
    let warm_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
        4,
        2,
        Duration::from_millis(5),
    ));
    let (tx_b, rx_b) = tokio::sync::oneshot::channel::<()>();
    let straggler_b_coord = Arc::clone(&warm_coord);
    let straggler_b = tokio::spawn(with_global_rerank_shard(
        straggler_b_coord.clone(),
        3,
        async move {
            let _ = rx_b.await;
            straggler_b_coord
                .submit_and_wait(
                    3,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![
                        (0.1, 20, 0, false),
                        (0.4, 21, 1, false),
                        (0.8, 22, 2, false),
                    ]),
                )
                .await
                .unwrap()
        },
    ));
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(
            with_global_rerank_shard(warm_coord.clone(), 0, async {
                warm_coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.2, 1, 0, true)]),
                    )
                    .await
            }),
            with_global_rerank_shard(warm_coord.clone(), 1, async {
                warm_coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.4, 2, 0, true)]),
                    )
                    .await
            }),
            with_global_rerank_shard(warm_coord.clone(), 2, async {
                warm_coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.9, 3, 0, false)]),
                    )
                    .await
            }),
        )
    })
    .await
    .expect("warm quorum releases");
    tx_b.send(()).unwrap();
    let late_b = straggler_b.await.unwrap();
    assert_eq!(
        late_b,
        GlobalRerankSelection {
            keep: vec![0, 1],
            pruned_by_cutoff: true,
        }
    );
}

#[tokio::test]
async fn global_rerank_filtered_preserves_equal_distance_cutoff_ties_across_cold_warm_and_waves() {
    tokio::time::pause();

    // Single-wave cold vs warm vs mixed: global_budget = 2, with 4 equal-distance ties at 0.50
    // plus one strictly worse candidate at 0.90.
    for (name, p0, p1, p2, expect_pruned) in [
        ("all_cold", false, false, false, false),
        ("mixed_warm_cold", true, false, false, true),
        ("all_warm", true, true, true, true),
    ] {
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.50, 1, 0, p0), (0.50, 2, 1, p0)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.50, 100, 0, p1)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.50, 200, 0, p2), (0.90, 201, 1, p2)]),
                    )
                    .await
                    .unwrap()
            }),
        );
        assert_eq!(
            r0,
            GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            },
            "{name} r0"
        );
        assert_eq!(
            r1,
            GlobalRerankSelection {
                keep: vec![0],
                pruned_by_cutoff: false,
            },
            "{name} r1"
        );
        assert_eq!(
            r2,
            GlobalRerankSelection {
                keep: if expect_pruned { vec![0] } else { vec![0, 1] },
                pruned_by_cutoff: expect_pruned,
            },
            "{name} r2"
        );
    }

    // Cross-wave: Wave 1 establishes cutoff = 0.50 from 2 proven ties; Wave 2 has both proven
    // and unresolved 0.50 ties plus 0.90 -> all 0.50 ties survive while 0.90 is pruned!
    let shared = Arc::new(GlobalApproxCutoff::new(2));
    let w1 = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        2,
        2,
        Some(Arc::clone(&shared)),
    ));
    let _ = tokio::join!(
        with_global_rerank_shard(w1.clone(), 0, async {
            w1.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.50, 1, 0, true)]),
            )
            .await
        }),
        with_global_rerank_shard(w1.clone(), 1, async {
            w1.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.50, 2, 0, true)]),
            )
            .await
        }),
    );
    let w2 = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        2,
        2,
        Some(Arc::clone(&shared)),
    ));
    let (w2_a, w2_b) = tokio::join!(
        with_global_rerank_shard(w2.clone(), 0, async {
            w2.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.50, 50, 0, true), (0.90, 51, 1, true)]),
            )
            .await
            .unwrap()
        }),
        with_global_rerank_shard(w2.clone(), 1, async {
            w2.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![(0.50, 60, 0, false), (0.90, 61, 1, false)]),
            )
            .await
            .unwrap()
        }),
    );
    assert_eq!(
        w2_a,
        GlobalRerankSelection {
            keep: vec![0],
            pruned_by_cutoff: true,
        }
    );
    assert_eq!(
        w2_b,
        GlobalRerankSelection {
            keep: vec![0],
            pruned_by_cutoff: true,
        }
    );

    // Quorum straggler with preserve_cutoff_ties = true: keeps all > global_budget proven ties.
    let q_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
        4,
        2,
        Duration::from_millis(5),
        None,
        true,
    ));
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let q_coord_s = Arc::clone(&q_coord);
    let late = tokio::spawn(with_global_rerank_shard(q_coord_s.clone(), 3, async move {
        let _ = rx.await;
        q_coord_s
            .submit_and_wait(
                3,
                s3v_index::Encoding::ExRaBitQ4,
                mixed(vec![
                    (0.50, 90, 0, true),
                    (0.50, 91, 1, true),
                    (0.50, 92, 2, true),
                    (0.90, 93, 3, true),
                ]),
            )
            .await
            .unwrap()
    }));
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(
            with_global_rerank_shard(q_coord.clone(), 0, async {
                q_coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.50, 1, 0, true)]),
                    )
                    .await
            }),
            with_global_rerank_shard(q_coord.clone(), 1, async {
                q_coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.50, 2, 0, true)]),
                    )
                    .await
            }),
            with_global_rerank_shard(q_coord.clone(), 2, async {
                q_coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.90, 3, 0, false)]),
                    )
                    .await
            }),
        )
    })
    .await
    .expect("filtered tie quorum releases");
    tx.send(()).unwrap();
    assert_eq!(
        late.await.unwrap(),
        GlobalRerankSelection {
            keep: vec![0, 1, 2],
            pruned_by_cutoff: true,
        }
    );
}

#[tokio::test]
async fn global_rerank_coordinator_slot_proven_count_tracks_all_paths() {
    let cand = |dist: f64, seq: u64, idx: usize, proven: bool| GlobalRerankCandidate {
        distance: dist,
        sequence: seq,
        local_idx: idx,
        proven_match: proven,
    };

    // 1. Normal pruned wave + unproven slot + unsubmitted left slot + out-of-bounds slot.
    let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        4, 1, None,
    ));
    let (sel0, sel1, sel2, ()) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.1, 1, 0, true), cand(0.2, 2, 1, true)],
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![
                        cand(0.8, 3, 0, true),
                        cand(0.9, 4, 1, true),
                        cand(1.0, 5, 2, false),
                    ],
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 2, async {
            coord
                .submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.05, 6, 0, false), cand(0.06, 7, 1, false)],
                )
                .await
                .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 3, async {}),
    );
    assert_eq!(sel0.keep, vec![0]);
    assert!(sel1.keep.is_empty());
    assert_eq!(sel2.keep, vec![0, 1]);
    assert_eq!(coord.slot_proven_count(0), 2);
    assert_eq!(coord.slot_proven_count(1), 2);
    assert_eq!(coord.slot_proven_count(2), 0);
    assert_eq!(coord.slot_proven_count(3), 0);
    assert_eq!(coord.slot_proven_count(99), 0);

    // 2. Late straggler arriving after quorum_watermark still records proven count.
    let q_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
        3,
        1,
        Duration::from_millis(5),
        None,
        true,
    ));
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let q_coord_late = Arc::clone(&q_coord);
    let late = tokio::spawn(with_global_rerank_shard(
        q_coord_late.clone(),
        2,
        async move {
            let _ = rx.await;
            q_coord_late
                .submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.9, 10, 0, true), cand(0.95, 11, 1, false)],
                )
                .await
                .unwrap()
        },
    ));
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(
            with_global_rerank_shard(q_coord.clone(), 0, async {
                q_coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.1, 1, 0, true)],
                    )
                    .await
            }),
            with_global_rerank_shard(q_coord.clone(), 1, async {
                q_coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.2, 2, 0, true)],
                    )
                    .await
            }),
        )
    })
    .await
    .expect("quorum completes");
    tx.send(()).unwrap();
    let late_sel = late.await.unwrap();
    assert!(late_sel.keep.is_empty());
    assert_eq!(q_coord.slot_proven_count(2), 1);

    // 3. skip_pruning path (e.g. global_budget == 0) still records proven count.
    let skip_coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        2, 0, None,
    ));
    let res = skip_coord
        .submit_and_wait(
            0,
            s3v_index::Encoding::ExRaBitQ4,
            vec![
                cand(0.1, 1, 0, true),
                cand(0.2, 2, 1, true),
                cand(0.3, 3, 2, false),
            ],
        )
        .await;
    assert!(res.is_none());
    assert_eq!(skip_coord.slot_proven_count(0), 2);
    assert_eq!(skip_coord.slot_proven_count(1), 0);
}

#[tokio::test]
async fn global_rerank_repeat_submit_applies_finalized_watermark_table() {
    struct Case {
        name: &'static str,
        expected_shards: usize,
        quorum_grace: Duration,
        skip_pruning: bool,
        repeat_encoding: s3v_index::Encoding,
        expected_keep: Option<Vec<usize>>,
        expected_pruned: bool,
    }

    let cand =
        |distance: f64, sequence: u64, local_idx: usize, proven: bool| GlobalRerankCandidate {
            distance,
            sequence,
            local_idx,
            proven_match: proven,
        };
    let cases = [
        Case {
            name: "normal_finalize_prunes_above_cutoff_and_keeps_ties",
            expected_shards: 2,
            quorum_grace: Duration::from_secs(5),
            skip_pruning: false,
            repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
            // Default untagged constructors skip late tightening so untagged repeats
            // evaluate cleanly against the finalized 0.40 watermark.
            expected_keep: Some(vec![0, 1]),
            expected_pruned: true,
        },
        Case {
            name: "quorum_finalize_prunes_above_cutoff_and_keeps_ties",
            expected_shards: 3,
            quorum_grace: Duration::from_millis(5),
            skip_pruning: false,
            repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
            expected_keep: Some(vec![0, 1]),
            expected_pruned: true,
        },
        Case {
            name: "skip_pruning_returns_none",
            expected_shards: 2,
            quorum_grace: Duration::from_secs(5),
            skip_pruning: true,
            repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
            expected_keep: None,
            expected_pruned: false,
        },
        Case {
            name: "encoding_mismatch_returns_none",
            expected_shards: 2,
            quorum_grace: Duration::from_secs(5),
            skip_pruning: false,
            repeat_encoding: s3v_index::Encoding::Int8,
            expected_keep: None,
            expected_pruned: false,
        },
    ];

    for case in cases {
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            case.expected_shards,
            2,
            case.quorum_grace,
            None,
            true,
        ));
        if case.skip_pruning {
            coord.inner.lock().unwrap().skip_pruning = true;
            let _ = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.20, 1, 0, true)],
                )
                .await;
        } else if case.quorum_grace < Duration::from_secs(1) {
            // effective_quorum(3, 0) == 2; leave slot 2 pending so quorum grace finalizes.
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.20, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.40, 2, 0, true)],
                ),
            );
            assert!(coord.quorum_deadline_triggered());
        } else {
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.20, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.40, 2, 0, true)],
                ),
            );
        }

        let repeat = coord
            .submit_and_wait(
                0,
                case.repeat_encoding,
                vec![
                    cand(0.15, 10, 0, true),
                    cand(0.40, 11, 1, false),
                    cand(0.41, 12, 2, true),
                ],
            )
            .await;
        match case.expected_keep {
            None => assert!(repeat.is_none(), "case '{}': expected None", case.name),
            Some(expected) => {
                let sel = repeat
                    .unwrap_or_else(|| panic!("case '{}': expected Some selection", case.name));
                assert_eq!(sel.keep, expected, "case '{}'", case.name);
                assert_eq!(
                    sel.pruned_by_cutoff, case.expected_pruned,
                    "case '{}'",
                    case.name
                );
            }
        }
    }
}

#[tokio::test]
async fn global_rerank_late_and_repeat_monotonic_watermark_tightening_table() {
    let cand =
        |distance: f64, sequence: u64, local_idx: usize, proven: bool| GlobalRerankCandidate {
            distance,
            sequence,
            local_idx,
            proven_match: proven,
        };

    // 1. Initial finalize with < global_budget proven candidates (cutoff = None):
    //    repeat-slot proven candidates establish and tighten the cutoff and update GlobalApproxCutoff.
    {
        let shared = Arc::new(GlobalApproxCutoff::new(2));
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            2,
            2,
            Duration::from_secs(5),
            Some(Arc::clone(&shared)),
            true,
        ));
        {
            let mut inner = coord.inner.lock().unwrap();
            inner.shard_tags[0] = 101;
            inner.shard_tags[1] = 102;
        }
        let _ = tokio::join!(
            coord.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.50, 1, 0, true)],
            ),
            coord.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.80, 2, 0, false)],
            ),
        );
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .finalized_watermark
                .unwrap()
                .cutoff_distance,
            None
        );
        let sel1 = coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![
                    cand(0.20, 10, 0, true),
                    cand(0.30, 11, 1, true),
                    cand(0.45, 12, 2, false),
                    cand(0.90, 13, 3, true),
                ],
            )
            .await
            .expect("repeat selection");
        assert_eq!(sel1.keep, vec![0, 1]);
        assert!(sel1.pruned_by_cutoff);
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .finalized_watermark
                .unwrap()
                .cutoff_distance,
            Some(0.30)
        );
        let shared_entries = shared.snapshot_entries_for_test();
        assert_eq!(shared_entries.len(), 2);
        assert_eq!(shared_entries[0].0, 0.20);
        assert_eq!(shared_entries[1].0, 0.30);

        let sel2 = coord
            .submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.25, 20, 0, true), cand(0.31, 21, 1, false)],
            )
            .await
            .expect("subsequent repeat selection");
        assert_eq!(sel2.keep, vec![0]);
        assert!(sel2.pruned_by_cutoff);
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .finalized_watermark
                .unwrap()
                .cutoff_distance,
            Some(0.25)
        );
    }

    // 2. Late-quorum submission tightens Some(0.80) down to Some(0.20) for subsequent late/repeat submissions.
    {
        let shared = Arc::new(GlobalApproxCutoff::new(2));
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            4,
            2,
            Duration::from_millis(5),
            Some(Arc::clone(&shared)),
            true,
        ));
        {
            let mut inner = coord.inner.lock().unwrap();
            inner.shard_tags[0] = 301;
            inner.shard_tags[1] = 302;
            inner.shard_tags[2] = 303;
            inner.shard_tags[3] = 304;
        }
        // effective_quorum(4, 0) == 3; slots 0,1,2 finalize at cutoff Some(0.80).
        let _ = tokio::join!(
            coord.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.70, 1, 0, true)],
            ),
            coord.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.80, 2, 0, true)],
            ),
            coord.submit_and_wait(
                2,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.90, 3, 0, true)],
            ),
        );
        assert!(coord.quorum_deadline_triggered());
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .quorum_watermark
                .unwrap()
                .cutoff_distance,
            Some(0.80)
        );
        let late = coord
            .submit_and_wait(
                3,
                s3v_index::Encoding::ExRaBitQ4,
                vec![
                    cand(0.10, 4, 0, true),
                    cand(0.20, 5, 1, true),
                    cand(0.50, 6, 2, false),
                ],
            )
            .await
            .expect("late quorum selection");
        assert_eq!(late.keep, vec![0, 1]);
        assert!(late.pruned_by_cutoff);
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .quorum_watermark
                .unwrap()
                .cutoff_distance,
            Some(0.20)
        );
        let repeat = coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.20, 7, 0, false), cand(0.21, 8, 1, false)],
            )
            .await
            .expect("repeat after late quorum tightening");
        assert_eq!(repeat.keep, vec![0]);
        assert!(repeat.pruned_by_cutoff);
    }

    // 3. Duplicate (shard_tag, sequence) repeat submissions do not inflate finalized_best or tighten cutoff.
    {
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            2, 2, None,
        ));
        {
            let mut inner = coord.inner.lock().unwrap();
            inner.shard_tags[0] = 201;
            inner.shard_tags[1] = 202;
        }
        let _ = tokio::join!(
            coord.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.40, 55, 0, true)],
            ),
            coord.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.90, 66, 0, false)],
            ),
        );
        let dup = coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.40, 55, 0, true), cand(0.80, 56, 1, false)],
            )
            .await
            .expect("duplicate repeat");
        assert_eq!(dup.keep, vec![0, 1]);
        assert!(!dup.pruned_by_cutoff);
        let inner = coord.inner.lock().unwrap();
        assert_eq!(inner.finalized_best.len(), 1);
        assert_eq!(inner.finalized_watermark.unwrap().cutoff_distance, None);
    }

    // 4. Unproven candidates, NaN distances, and mismatched encodings never tighten watermark or shared cutoff.
    {
        let shared = Arc::new(GlobalApproxCutoff::new(2));
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            2,
            2,
            Duration::from_secs(5),
            Some(Arc::clone(&shared)),
            true,
        ));
        {
            let mut inner = coord.inner.lock().unwrap();
            inner.shard_tags[0] = 401;
            inner.shard_tags[1] = 402;
        }
        let _ = tokio::join!(
            coord.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.50, 1, 0, true)],
            ),
            coord.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.80, 2, 0, true)],
            ),
        );
        let _ = coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.01, 3, 0, false), cand(f64::NAN, 4, 1, true)],
            )
            .await;
        let mismatch = coord
            .submit_and_wait(0, s3v_index::Encoding::Int8, vec![cand(0.01, 5, 0, true)])
            .await;
        assert!(mismatch.is_none());
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .finalized_watermark
                .unwrap()
                .cutoff_distance,
            Some(0.80)
        );
        let shared_entries = shared.snapshot_entries_for_test();
        assert_eq!(shared_entries.len(), 2);
        assert_eq!(shared_entries[0].0, 0.50);
        assert_eq!(shared_entries[1].0, 0.80);
    }

    // 5. Untagged (shard_tag == 0) repeat submissions never double-count or tighten cutoff
    //    in either tie-preservation mode.
    for preserve_ties in [true, false] {
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            2,
            2,
            Duration::from_secs(5),
            None,
            preserve_ties,
        ));
        let _ = tokio::join!(
            coord.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.10, 1, 0, true)],
            ),
            coord.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.90, 9, 0, false)],
            ),
        );
        let repeat = coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.10, 1, 0, true), cand(0.20, 2, 1, true)],
            )
            .await
            .expect("untagged repeat selection");
        assert_eq!(repeat.keep, vec![0, 1], "preserve_ties={preserve_ties}");
        assert!(!repeat.pruned_by_cutoff, "preserve_ties={preserve_ties}");
        assert_eq!(
            coord
                .inner
                .lock()
                .unwrap()
                .finalized_watermark
                .unwrap()
                .cutoff_distance,
            None,
            "preserve_ties={preserve_ties}"
        );
    }
}

#[tokio::test]
async fn global_approx_cutoff_snapshot_isolated_and_merge_from_deduplicates_shard_attempts() {
    let cand = |distance: f64, sequence: u64, local_idx: usize| GlobalRerankCandidate {
        distance,
        sequence,
        local_idx,
        proven_match: true,
    };
    let shard0 = IndexId {
        tenant: "t".into(),
        index: "s0".into(),
    };
    let shard1 = IndexId {
        tenant: "t".into(),
        index: "s1".into(),
    };
    let shard2 = IndexId {
        tenant: "t".into(),
        index: "s2".into(),
    };
    let shared = Arc::new(GlobalApproxCutoff::new(3));

    // Initial wave establishes (0.10, s0), (0.20, s1), (0.30, s2).
    let init_coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        3,
        3,
        Some(Arc::clone(&shared)),
    ));
    init_coord.set_slot_shard_id(0, &shard0);
    init_coord.set_slot_shard_id(1, &shard1);
    init_coord.set_slot_shard_id(2, &shard2);
    let _ = tokio::join!(
        with_global_rerank_shard(init_coord.clone(), 0, async {
            init_coord
                .submit_and_wait(0, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.10, 1, 0)])
                .await
        }),
        with_global_rerank_shard(init_coord.clone(), 1, async {
            init_coord
                .submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.20, 1, 0)])
                .await
        }),
        with_global_rerank_shard(init_coord.clone(), 2, async {
            init_coord
                .submit_and_wait(2, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.30, 1, 0)])
                .await
        }),
    );

    // Speculative duplicate on shard0 uses isolated cutoff snapshot: must not duplicate
    // shard0's (0.10, seq=1) candidate or drop shard2's (0.30, seq=1) cutoff slot.
    let iso = shared.snapshot_isolated();
    let dup_coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        1,
        3,
        Some(Arc::clone(&iso)),
    ));
    dup_coord.set_slot_shard_id(0, &shard0);
    let dup_sel = with_global_rerank_shard(dup_coord.clone(), 0, async {
        dup_coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![cand(0.10, 1, 0), cand(0.25, 2, 1)],
            )
            .await
            .unwrap()
    })
    .await;
    assert_eq!(dup_sel.keep, vec![0, 1]);
    shared.merge_from(&iso);

    let entries: Vec<(f64, u64)> = {
        let guard = shared.inner.lock().unwrap();
        guard
            .best
            .iter()
            .map(|entry| (entry.distance, entry.sequence))
            .collect()
    };
    assert_eq!(entries, vec![(0.10, 1), (0.20, 1), (0.25, 2)]);
}

#[test]
fn score_compact_frame_flags_plaintext_truncation_when_heap_full() {
    use crate::snapshot::CandidateFrame;
    use s3v_index::Encoding;
    use s3v_index::compact_candidates;
    use s3v_proto::{Document, Metric};

    let dim = 2usize;
    let center = vec![0.0_f64, 0.0];
    let docs = [
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "k0".into(),
                vector: vec![0.1, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 2,
            document: Document {
                key: "k1".into(),
                vector: vec![5.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let p0 = compact_candidates::encode(
        Encoding::Int8,
        &center,
        dim,
        std::iter::once((0u32, &docs[0])),
    )
    .unwrap();
    let p1 = compact_candidates::encode(
        Encoding::Int8,
        &center,
        dim,
        std::iter::once((0u32, &docs[1])),
    )
    .unwrap();
    let decoded0 = compact_candidates::decode_owned(&p0, Encoding::Int8, dim).unwrap();
    let query = vec![0.0_f32, 0.0];
    let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
    let changed = BTreeSet::new();
    let ctx = CompactScoreContext {
        metric: Metric::Euclidean,
        vector: &query,
        prevalidated_query_norm: Some(prepared.query_norm()),
        q_rot: None,
        cursor: 10,
        limit: 1,
        top_k: 1,
        overlay_eligible: 0,
        has_changed: false,
        changed: &changed,
        ownership: None,
        has_filter: false,
    };
    let target0 = SelectedClusterTarget {
        index: 0,
        member: 0,
        center: ClusterCenter::Shared(Arc::from(center.clone())),
        c_rot: None,
        q_rel_norm_sq: 0.0,
        local: true,
        page_count: 1,
        page_row_offset: Some(0),
        eligible_mask: None,
        eligible_mask_rows: 0,
        eligible_mask_ones: 0,
        eligible_mask_all_proven: false,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    let target1 = SelectedClusterTarget {
        index: 1,
        member: 1,
        center: ClusterCenter::Shared(Arc::from(center)),
        c_rot: None,
        q_rel_norm_sq: 0.0,
        local: true,
        page_count: 1,
        page_row_offset: Some(0),
        eligible_mask: None,
        eligible_mask_rows: 0,
        eligible_mask_ones: 0,
        eligible_mask_all_proven: false,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
    let workspace = SharedCompactWorkspaceBudget::with_capacity(
        8 * 1024 * 1024,
        Arc::new(crate::snapshot::UnitObserver),
    )
    .unwrap();
    let mut candidates = workspace.candidates(1).unwrap();
    let mut cutoff = f64::INFINITY;
    let mut truncated = false;
    let mut masked_skipped = 0usize;
    let mut scorer0 = cluster_scratch
        .prepare(
            Encoding::Int8,
            dim,
            target0.center.as_deref(),
            ctx.metric,
            ctx.vector,
            ctx.prevalidated_query_norm,
            ctx.q_rot,
            None,
            Some(target0.q_rel_norm_sq),
            None,
        )
        .unwrap();
    let e0 = score_compact_frame(
        &ctx,
        &target0,
        &CandidateFrame::from_decoded(&decoded0),
        &mut scorer0,
        &mut cutoff,
        &mut candidates,
        &mut truncated,
        &mut masked_skipped,
        &[],
        &[],
        false,
    )
    .unwrap()
    .eligible;
    assert!(e0);
    assert!(!truncated);
    assert_eq!(masked_skipped, 0);

    // Plaintext frame whose row exceeds cutoff with empty `changed` must still mark
    // `candidates_truncated = true` when the heap is already full.
    let mut scorer1 = cluster_scratch
        .prepare(
            Encoding::Int8,
            dim,
            target1.center.as_deref(),
            ctx.metric,
            ctx.vector,
            ctx.prevalidated_query_norm,
            ctx.q_rot,
            None,
            Some(target1.q_rel_norm_sq),
            None,
        )
        .unwrap();
    let e1 = score_compact_frame(
        &ctx,
        &target1,
        &CandidateFrame::from_plaintext(&p1, Encoding::Int8),
        &mut scorer1,
        &mut cutoff,
        &mut candidates,
        &mut truncated,
        &mut masked_skipped,
        &[],
        &[],
        false,
    )
    .unwrap()
    .eligible;
    assert!(e1);
    assert!(truncated);
    assert_eq!(masked_skipped, 0);
}

#[test]
fn score_compact_frame_mask_row_mismatch_falls_back_to_unresolved() {
    use crate::snapshot::CandidateFrame;
    use s3v_index::Encoding;
    use s3v_index::compact_candidates;
    use s3v_proto::{Document, Metric};

    let dim = 2usize;
    let center = vec![0.0_f64, 0.0];
    let doc0 = VersionedDocument {
        sequence: 1,
        document: Document {
            key: "k-mismatch-0".into(),
            vector: vec![0.1, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let doc1 = VersionedDocument {
        sequence: 2,
        document: Document {
            key: "k-mismatch-1".into(),
            vector: vec![0.2, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let payload =
        compact_candidates::encode(Encoding::Int8, &center, dim, [(0u32, &doc0), (1u32, &doc1)])
            .unwrap();
    let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
    let query = vec![0.0_f32, 0.0];
    let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
    let changed = BTreeSet::new();
    let ctx = CompactScoreContext {
        metric: Metric::Euclidean,
        vector: &query,
        prevalidated_query_norm: Some(prepared.query_norm()),
        q_rot: None,
        cursor: 10,
        limit: 4,
        top_k: 2,
        overlay_eligible: 0,
        has_changed: false,
        changed: &changed,
        ownership: None,
        has_filter: true,
    };
    let target = SelectedClusterTarget {
        index: 0,
        member: 0,
        center: ClusterCenter::Shared(Arc::from(center)),
        c_rot: None,
        q_rel_norm_sq: 0.0,
        local: true,
        page_count: 2,
        page_row_offset: Some(0),
        eligible_mask: Some(0..1),
        eligible_mask_rows: 99,
        eligible_mask_ones: 1,
        eligible_mask_all_proven: true,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
    let workspace = SharedCompactWorkspaceBudget::with_capacity(
        8 * 1024 * 1024,
        Arc::new(crate::snapshot::UnitObserver),
    )
    .unwrap();
    let mut candidates = workspace.candidates(4).unwrap();
    let mut cutoff = f64::INFINITY;
    let mut truncated = false;
    let mut masked_skipped = 0usize;
    let mut scorer = cluster_scratch
        .prepare(
            Encoding::Int8,
            dim,
            target.center.as_deref(),
            ctx.metric,
            ctx.vector,
            ctx.prevalidated_query_norm,
            ctx.q_rot,
            None,
            Some(target.q_rel_norm_sq),
            None,
        )
        .unwrap();
    let eligible_mask_words = [1u64];
    let scored = score_compact_frame(
        &ctx,
        &target,
        &CandidateFrame::from_decoded(&decoded),
        &mut scorer,
        &mut cutoff,
        &mut candidates,
        &mut truncated,
        &mut masked_skipped,
        &eligible_mask_words,
        &[],
        true,
    )
    .unwrap();
    assert!(scored.eligible);
    assert_eq!(
        scored.scored_rows, 2,
        "mask length mismatch must count the full frame actually scored rather than stale eligible_mask_ones"
    );
    let emitted = candidates.into_parts().0.into_vec();
    assert_eq!(emitted.len(), 2);
    assert!(
        emitted.iter().all(|c| !c.proven_filter_match()),
        "mask length mismatch must fall back to unresolved"
    );
    let collector = Arc::new(crate::snapshot::QueryExplainCollector::new());
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(crate::snapshot::explain::scope(
        Arc::clone(&collector),
        async {
            crate::snapshot::explain::record_scored_rows(scored.scored_rows);
        },
    ));
    assert_eq!(collector.finish().observed.scored_rows, 2);
}

#[test]
fn score_compact_frame_valid_mask_excludes_wal_changed_and_non_owned_rows() {
    use crate::snapshot::{CandidateFrame, ShardKeyOwnership};
    use s3v_format::VirtualPartitionMap;
    use s3v_index::{Encoding, compact_candidates};
    use s3v_proto::{Document, Metric};

    let dim = 2usize;
    let center = vec![0.0_f64, 0.0];
    let docs = [
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "k-owned".into(),
                vector: vec![0.1, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 2,
            document: Document {
                key: "k-other".into(),
                vector: vec![0.2, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let payload = compact_candidates::encode(
        Encoding::Int8,
        &center,
        dim,
        [(0u32, &docs[0]), (1u32, &docs[1])],
    )
    .unwrap();
    let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
    let query = vec![0.0_f32, 0.0];
    let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
    let target = SelectedClusterTarget {
        index: 0,
        member: 0,
        center: ClusterCenter::Shared(Arc::from(center)),
        c_rot: None,
        q_rel_norm_sq: 0.0,
        local: true,
        page_count: 2,
        page_row_offset: Some(0),
        eligible_mask: Some(0..1),
        eligible_mask_rows: 2,
        eligible_mask_ones: 2,
        eligible_mask_all_proven: true,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    let mask_words = [0b11_u64];

    // Find a 2-shard virtual partition map that places k-owned and k-other on distinct shards.
    let mut pmap = VirtualPartitionMap::uniform(2, 64, s3v_format::ShardRouting::KeyHash).unwrap();
    let mut owner_shard = pmap.shard_for_key("k-owned");
    let mut other_shard = pmap.shard_for_key("k-other");
    if owner_shard == other_shard {
        let p_other = pmap.virtual_partition_for_key("k-other");
        let alt = ((owner_shard + 1) % 2) as u16;
        let mut next_owners = pmap.owners().to_vec();
        next_owners[p_other] = alt;
        pmap = VirtualPartitionMap::from_parts(
            2,
            2,
            2,
            s3v_format::ShardRouting::KeyHash,
            next_owners,
        )
        .unwrap();
        owner_shard = pmap.shard_for_key("k-owned");
        other_shard = pmap.shard_for_key("k-other");
    }
    assert_ne!(owner_shard, other_shard);
    let ownership = ShardKeyOwnership::new(Arc::new(pmap), owner_shard);

    let changed_one = BTreeSet::from(["k-other".to_owned()]);
    let changed_both = BTreeSet::from(["k-owned".to_owned(), "k-other".to_owned()]);
    let empty = BTreeSet::new();
    for (name, changed, owner, expected_scored) in [
        ("wal_changed_one", &changed_one, None, 1u64),
        ("ownership_excludes_one", &empty, Some(&ownership), 1u64),
        ("all_masked_excluded", &changed_both, None, 0u64),
    ] {
        let ctx = CompactScoreContext {
            metric: Metric::Euclidean,
            vector: &query,
            prevalidated_query_norm: Some(prepared.query_norm()),
            q_rot: None,
            cursor: 10,
            limit: 4,
            top_k: 2,
            overlay_eligible: 0,
            has_changed: true,
            changed,
            ownership: owner,
            has_filter: true,
        };
        let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
        let workspace = SharedCompactWorkspaceBudget::with_capacity(
            8 * 1024 * 1024,
            Arc::new(crate::snapshot::UnitObserver),
        )
        .unwrap();
        let mut candidates = workspace.candidates(4).unwrap();
        let mut cutoff = f64::INFINITY;
        let mut truncated = false;
        let mut masked_skipped = 0usize;
        let mut scorer = cluster_scratch
            .prepare(
                Encoding::Int8,
                dim,
                target.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(target.q_rel_norm_sq),
                None,
            )
            .unwrap();
        let scored = score_compact_frame(
            &ctx,
            &target,
            &CandidateFrame::from_decoded(&decoded),
            &mut scorer,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            &mask_words,
            &[],
            true,
        )
        .unwrap();
        assert_eq!(
            scored.scored_rows, expected_scored,
            "case {name}: valid mask must exclude skipped rows from scored_rows"
        );
    }

    // Exercise every distinct scoring-order contract:
    // - Plaintext masked Int8 computes distance before checking exclusion (2).
    // - Decoded unmasked Int8 computes distance before checking exclusion (2).
    // - Decoded masked ExRaBitQ4 at dim=2 uses NibbleF32 pre-exclusion (1).
    // - Decoded masked ExRaBitQ4 at dim=256 uses BitPlane post-exclusion on x86_64 and ARM64 (2).
    let unmasked_target = SelectedClusterTarget {
        index: target.index,
        member: target.member,
        center: ClusterCenter::Shared(Arc::from(target.center.as_deref().unwrap())),
        c_rot: None,
        q_rel_norm_sq: target.q_rel_norm_sq,
        local: target.local,
        page_count: target.page_count,
        page_row_offset: target.page_row_offset,
        eligible_mask: None,
        eligible_mask_rows: 0,
        eligible_mask_ones: 0,
        eligible_mask_all_proven: false,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    let exrabitq_payload = compact_candidates::encode(
        Encoding::ExRaBitQ4,
        target.center.as_deref().unwrap(),
        dim,
        [(0u32, &docs[0]), (1u32, &docs[1])],
    )
    .unwrap();
    let exrabitq_decoded =
        compact_candidates::decode_owned(&exrabitq_payload, Encoding::ExRaBitQ4, dim).unwrap();
    let bp_dim = 256usize;
    let bp_center = vec![0.0_f64; bp_dim];
    let bp_query = vec![0.0_f32; bp_dim];
    let bp_prepared =
        crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, bp_dim, &bp_query);
    let mut bp_vec_a = vec![0.0_f32; bp_dim];
    let mut bp_vec_b = vec![0.0_f32; bp_dim];
    bp_vec_a[0] = 0.1;
    bp_vec_b[0] = 0.2;
    let bp_docs = [
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "k-owned".into(),
                vector: bp_vec_a,
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 2,
            document: Document {
                key: "k-other".into(),
                vector: bp_vec_b,
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let bp_payload = compact_candidates::encode(
        Encoding::ExRaBitQ4,
        &bp_center,
        bp_dim,
        [(0u32, &bp_docs[0]), (1u32, &bp_docs[1])],
    )
    .unwrap();
    let bp_decoded =
        compact_candidates::decode_owned(&bp_payload, Encoding::ExRaBitQ4, bp_dim).unwrap();
    let bp_target = SelectedClusterTarget {
        index: 0,
        member: 0,
        center: ClusterCenter::Shared(Arc::from(bp_center)),
        c_rot: None,
        q_rel_norm_sq: 0.0,
        local: true,
        page_count: 2,
        page_row_offset: Some(0),
        eligible_mask: Some(0..1),
        eligible_mask_rows: 2,
        eligible_mask_ones: 2,
        eligible_mask_all_proven: true,
        proven_mask: None,
        proven_all_match_rows: None,
        expected_persistent_rows: None,
    };
    for (
        name,
        encoding,
        frame_dim,
        frame_query,
        frame_prepared,
        frame,
        frame_target,
        words,
        expected_scored,
    ) in [
        (
            "plaintext_masked_int8",
            Encoding::Int8,
            dim,
            &query,
            &prepared,
            CandidateFrame::from_plaintext(&payload, Encoding::Int8),
            &target,
            &mask_words[..],
            2u64,
        ),
        (
            "decoded_unmasked_int8",
            Encoding::Int8,
            dim,
            &query,
            &prepared,
            CandidateFrame::from_decoded(&decoded),
            &unmasked_target,
            &[][..],
            2u64,
        ),
        (
            "decoded_masked_exrabitq4_nibble",
            Encoding::ExRaBitQ4,
            dim,
            &query,
            &prepared,
            CandidateFrame::from_decoded(&exrabitq_decoded),
            &target,
            &mask_words[..],
            1u64,
        ),
        (
            "decoded_masked_exrabitq4_bitplane",
            Encoding::ExRaBitQ4,
            bp_dim,
            &bp_query,
            &bp_prepared,
            CandidateFrame::from_decoded(&bp_decoded),
            &bp_target,
            &mask_words[..],
            2u64,
        ),
    ] {
        let ctx = CompactScoreContext {
            metric: Metric::Euclidean,
            vector: frame_query,
            prevalidated_query_norm: Some(frame_prepared.query_norm()),
            q_rot: None,
            cursor: 10,
            limit: 4,
            top_k: 2,
            overlay_eligible: 0,
            has_changed: true,
            changed: &changed_one,
            ownership: None,
            has_filter: true,
        };
        let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
        let workspace = SharedCompactWorkspaceBudget::with_capacity(
            8 * 1024 * 1024,
            Arc::new(crate::snapshot::UnitObserver),
        )
        .unwrap();
        let mut candidates = workspace.candidates(4).unwrap();
        let mut cutoff = f64::INFINITY;
        let mut truncated = false;
        let mut masked_skipped = 0usize;
        let mut scorer = cluster_scratch
            .prepare(
                encoding,
                frame_dim,
                frame_target.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(frame_target.q_rel_norm_sq),
                None,
            )
            .unwrap();
        let scored = score_compact_frame(
            &ctx,
            frame_target,
            &frame,
            &mut scorer,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            words,
            &[],
            true,
        )
        .unwrap();
        assert_eq!(
            scored.scored_rows, expected_scored,
            "case {name}: scored_rows must match dispatched kernel distance count"
        );
    }
}

#[test]
fn compact_cluster_partial_selection_matches_full_sort_with_ties_and_expansion() {
    let distances = [0.75_f64, 0.25, 0.5, 0.25, 0.9, 0.5, 0.1, 0.5, 0.25];
    let clusters: Vec<s3v_index::centroid_blocks::Cluster> = distances
        .iter()
        .enumerate()
        .map(|(idx, _)| s3v_index::centroid_blocks::Cluster {
            center: vec![idx as f64],
            pages: Vec::new(),
            encoding: Some(s3v_index::Encoding::RaBitQ),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        })
        .collect();
    let make_ranked = || distances.iter().copied().enumerate().collect::<Vec<_>>();

    let mut expected = make_ranked();
    expected.sort_by_key(|a| a.1.to_bits());
    let expected_pairs: Vec<(usize, u64)> =
        expected.iter().map(|(i, d)| (*i, d.to_bits())).collect();

    for partial_probes in [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(5),
        Some(clusters.len() - 1),
        Some(clusters.len()),
        Some(clusters.len() + 3),
    ] {
        let mut ranked = make_ranked();
        let mut sorted_prefix = prepare_ranked_clusters(&mut ranked, partial_probes);
        let prefix_pairs: Vec<(usize, u64)> = ranked[..sorted_prefix]
            .iter()
            .map(|(i, d)| (*i, d.to_bits()))
            .collect();
        assert_eq!(
            prefix_pairs,
            expected_pairs[..sorted_prefix],
            "prefix mismatch for partial_probes={partial_probes:?}"
        );

        // Simulate repeated single-cluster expansion past `sorted_prefix`.
        let mut expand_end = sorted_prefix;
        while expand_end < ranked.len() {
            let next_end = (expand_end + 1).min(ranked.len());
            sorted_prefix = extend_ranked_clusters(&mut ranked, sorted_prefix, next_end);
            assert!(
                sorted_prefix >= next_end,
                "extend_ranked_clusters must cover requested end for partial_probes={partial_probes:?}"
            );
            let expanded_pairs: Vec<(usize, u64)> = ranked[..sorted_prefix]
                .iter()
                .map(|(i, d)| (*i, d.to_bits()))
                .collect();
            assert_eq!(
                expanded_pairs,
                expected_pairs[..sorted_prefix],
                "expanded prefix mismatch for partial_probes={partial_probes:?}"
            );
            expand_end = next_end;
        }
        assert_eq!(sorted_prefix, ranked.len());
        let full_pairs: Vec<(usize, u64)> = ranked.iter().map(|(i, d)| (*i, d.to_bits())).collect();
        assert_eq!(
            full_pairs, expected_pairs,
            "expanded full order mismatch for partial_probes={partial_probes:?}"
        );
    }

    // Exercise multiple doubling rounds (initial 1 -> 16 -> 32 -> 64 -> 80) with ties.
    let mut ranked_big: Vec<(usize, f64)> = (0..80)
        .map(|i| (i, ((i * 37) % 13) as f64 * 0.125))
        .collect();
    let mut expected_big = ranked_big.clone();
    expected_big.sort_by(cmp_ranked_cluster);
    let mut sorted_big = prepare_ranked_clusters(&mut ranked_big, Some(1));
    assert_eq!(sorted_big, 1);
    let mut seen_prefixes = vec![sorted_big];
    while sorted_big < ranked_big.len() {
        let next_end = sorted_big + 1;
        sorted_big = extend_ranked_clusters(&mut ranked_big, sorted_big, next_end);
        seen_prefixes.push(sorted_big);
        assert_eq!(
            &ranked_big[..sorted_big],
            &expected_big[..sorted_big],
            "multi-round doubling prefix mismatch at {sorted_big}"
        );
    }
    assert_eq!(seen_prefixes, vec![1, 16, 32, 64, 80]);
}
