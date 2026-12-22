use super::*;

fn candidate(
    distance: f64,
    key: &str,
    cluster: Option<usize>,
    ordinal: u16,
    sequence: u64,
) -> CompactCandidate {
    CompactCandidate {
        distance,
        key: CandidateKey::from_str(key),
        cluster_row: CLUSTER_ROW_NONE,
        ordinal,
        cluster: CompactCandidate::from_cluster(cluster).expect("test cluster fits in u16"),
        sequence,
    }
}

#[test]
fn compact_candidate_layout_is_at_most_72_bytes_and_round_trips_cluster() {
    assert_eq!(
        size_of::<CandidateKey>(),
        48,
        "expected CandidateKey == 48 bytes, got {}",
        size_of::<CandidateKey>()
    );
    assert!(
        size_of::<CompactCandidate>() <= 72,
        "expected CompactCandidate <= 72 bytes, got {}",
        size_of::<CompactCandidate>()
    );
    assert_eq!(CompactCandidate::from_cluster(None).unwrap(), CLUSTER_NONE);
    assert!(CompactCandidate::from_cluster(Some(CLUSTER_NONE as usize)).is_err());
    assert!(CompactCandidate::from_cluster(Some(usize::from(u16::MAX) + 1)).is_err());
    for cluster in [None, Some(0), Some(1), Some(CLUSTER_NONE as usize - 1)] {
        let item = candidate(0.5, "doc", cluster, 7, 9);
        assert_eq!(item.cluster(), cluster);
        assert_eq!(item.cluster_row(), None);
        assert!(!item.proven_filter_match());
    }
    let max_valid_row = CLUSTER_ROW_NONE_VALUE - 1;
    for (row, proven_match, expected_row) in [
        (Some(0), false, Some(0)),
        (Some(42), true, Some(42)),
        (Some(max_valid_row), true, Some(max_valid_row)),
        (Some(CLUSTER_ROW_NONE_VALUE), true, None),
        (Some(u32::MAX), true, None),
        (None, true, None),
    ] {
        let mut packed = candidate(0.25, "packed", Some(1), 2, 3);
        packed.cluster_row = CompactCandidate::pack_cluster_row(row, proven_match);
        assert_eq!(packed.cluster_row(), expected_row);
        assert_eq!(packed.proven_filter_match(), proven_match);
    }

    let mut heap = CompactCandidateHeap::with_capacity(2);
    assert!(heap.push_or_replace(2, candidate(5.0, "a", Some(0), 1, 1)));
    assert!(heap.push_or_replace(2, candidate(4.0, "b", Some(0), 2, 2)));
    heap.replace_worst_fields(3.0, "c", Some(11), true, 3, 0, 3);
    let vec_after_up = heap.into_vec();
    let c_entry = vec_after_up.iter().find(|c| c.key.as_str() == "c").unwrap();
    assert!(c_entry.proven_filter_match());
    assert_eq!(c_entry.cluster_row(), Some(11));

    let mut flip_heap = CompactCandidateHeap::with_capacity(1);
    let mut proven_cand = candidate(5.0, "p", Some(0), 1, 1);
    proven_cand.cluster_row = CompactCandidate::pack_cluster_row(Some(9), true);
    assert!(flip_heap.push_or_replace(1, proven_cand));
    flip_heap.replace_worst_fields(2.0, "u", Some(12), false, 2, 0, 2);
    let flipped = flip_heap.into_vec();
    assert!(!flipped[0].proven_filter_match());
    assert_eq!(flipped[0].cluster_row(), Some(12));
}

#[test]
fn candidate_key_round_trips_and_assign_transitions() {
    let uuid36 = "550e8400-e29b-41d4-a716-446655440000";
    assert_eq!(uuid36.len(), 36);
    let bench40 = "s255__bulk-000000000000002a-000000000000";
    assert_eq!(bench40.len(), 40);
    let k46 = "a".repeat(46);
    let k47 = "b".repeat(47);
    let utf8_inline = format!("{}ab", "🦀".repeat(11)); // 11 * 4 + 2 = 46 bytes
    let utf8_heap = "🦀".repeat(12); // 48 bytes

    for (raw, expect_inline) in [
        ("", true),
        ("x", true),
        (uuid36, true),
        (bench40, true),
        (k46.as_str(), true),
        (k47.as_str(), false),
        (utf8_inline.as_str(), true),
        (utf8_heap.as_str(), false),
    ] {
        let key = CandidateKey::from_str(raw);
        assert_eq!(matches!(key, CandidateKey::Inline { .. }), expect_inline);
        assert_eq!(key.as_str(), raw);
        let cloned = key.clone();
        assert_eq!(cloned, key);
        assert_eq!(cloned.as_str(), raw);
        assert_eq!(key.into_string(), raw);
    }

    // Inline -> Inline (shrink and grow without leaking stale tail bytes)
    let mut key = CandidateKey::from_str(&k46);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    key.assign("short");
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), "short");
    assert_eq!(key, CandidateKey::from_str("short"));
    key.assign(uuid36);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), uuid36);
    key.assign(bench40);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), bench40);
    key.assign(&utf8_inline);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), utf8_inline);
    key.assign("");
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), "");

    // Inline -> Heap
    key.assign(&k47);
    assert!(matches!(key, CandidateKey::Heap(_)));
    assert_eq!(key.as_str(), k47);
    assert_eq!(key.clone().into_string(), k47);

    // Heap -> Heap
    key.assign(&utf8_heap);
    assert!(matches!(key, CandidateKey::Heap(_)));
    assert_eq!(key.as_str(), utf8_heap);

    // Heap -> Inline (46B and 36B UUID)
    key.assign(&k46);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), k46);
    assert_eq!(key.clone().into_string(), k46);
    key.assign(uuid36);
    assert!(matches!(key, CandidateKey::Inline { .. }));
    assert_eq!(key.as_str(), uuid36);

    // Ordering across Inline and Heap variants matches &str ordering
    let ordered = [
        "",
        uuid36,
        "a",
        "aa",
        &k46,
        &k47,
        bench40,
        &utf8_inline,
        &utf8_heap,
    ];
    for (i, lhs_raw) in ordered.iter().enumerate() {
        let lhs = CandidateKey::from_str(lhs_raw);
        for (j, rhs_raw) in ordered.iter().enumerate() {
            let rhs = CandidateKey::from_str(rhs_raw);
            assert_eq!(lhs.cmp(&rhs), lhs_raw.cmp(rhs_raw), "pair ({i}, {j})");
            assert_eq!(lhs == rhs, lhs_raw == rhs_raw, "eq ({i}, {j})");
        }
    }
}

#[test]
fn compact_candidate_ord_preserves_exact_deterministic_tie_breaking() {
    let ordered = [
        candidate(-0.0, "a", None, 0, 0),
        candidate(0.0, "a", None, 0, 0),
        candidate(0.0, "a", None, 0, 1),
        candidate(0.0, "a", None, 1, 0),
        candidate(0.0, "a", Some(0), 0, 0),
        candidate(0.0, "a", Some(1), 0, 0),
        candidate(0.0, "b", None, 0, 0),
    ];
    for (i, lhs) in ordered.iter().enumerate() {
        assert_eq!(lhs.cmp(lhs), std::cmp::Ordering::Equal);
        assert!(lhs == lhs);
        for (j, rhs) in ordered.iter().enumerate() {
            let expected = i.cmp(&j);
            assert_eq!(lhs.cmp(rhs), expected, "pair ({i}, {j})");
            assert_eq!(lhs.partial_cmp(rhs), Some(expected), "pair ({i}, {j})");
            assert_eq!(lhs == rhs, expected.is_eq(), "pair ({i}, {j})");
        }
    }
}

#[test]
fn candidate_beats_worst_preserves_exact_tie_break_and_signed_zero() {
    let worst = candidate(1.0, "m", Some(1), 2, 10);
    assert!(!candidate_beats_worst(&worst, 1.5, "a"));
    assert!(!candidate_beats_worst(&worst, 1.0, "z"));
    assert!(!candidate_beats_worst(&worst, 1.0, "m"));
    assert!(candidate_beats_worst(&worst, 1.0, "a"));
    assert!(candidate_beats_worst(&worst, 0.5, "z"));

    let pos_zero = candidate(0.0, "a", None, 0, 1);
    assert!(candidate_beats_worst(&pos_zero, -0.0, "z"));
    assert!(!candidate_beats_worst(&pos_zero, 0.0, "a"));

    let neg_zero = candidate(-0.0, "m", None, 0, 1);
    assert!(!candidate_beats_worst(&neg_zero, 0.0, "a"));
    assert!(candidate_beats_worst(&neg_zero, -0.0, "a"));
}

#[test]
fn compact_candidate_heap_matches_binary_heap_across_ties_signed_zero_nan_and_eviction() {
    use std::collections::BinaryHeap;

    assert_eq!(size_of::<HeapEntry>(), 16);
    assert_eq!(size_of::<HeapEntry>(), size_of::<(f64, u32)>());

    let mut empty = CompactCandidateHeap::with_capacity(4);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.peek_distance(), None);
    assert!(empty.peek().is_none());
    assert!(!empty.push_or_replace(0, candidate(1.0, "zero", None, 0, 1)));
    assert!(empty.is_empty());
    assert!(empty.into_vec().is_empty());

    let long_a = format!("{}-a", "x".repeat(48));
    let long_b = format!("{}-b", "x".repeat(48));
    let neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
    let pos_nan = f64::NAN;

    let tie_inputs = vec![
        candidate(0.5, "m", Some(1), 2, 10),
        candidate(0.5, "m", Some(1), 2, 5),
        candidate(0.5, "m", Some(1), 1, 99),
        candidate(0.5, "m", Some(0), 9, 99),
        candidate(0.5, "m", None, 9, 99),
        candidate(0.5, "a", Some(5), 5, 5),
        candidate(0.5, &long_b, None, 0, 1),
        candidate(0.5, &long_a, None, 0, 2),
    ];

    let signed_zero_inputs = vec![
        candidate(0.0, "a", None, 0, 1),
        candidate(-0.0, "z", Some(3), 7, 9),
        candidate(0.0, "b", None, 0, 2),
        candidate(-0.0, "a", None, 0, 1),
        candidate(-0.0, "a", None, 0, 0),
        candidate(0.0, "a", None, 0, 0),
    ];

    let nan_inputs = vec![
        candidate(pos_nan, "pnan-b", None, 0, 2),
        candidate(f64::INFINITY, "inf", None, 0, 1),
        candidate(1.0, "one", None, 0, 1),
        candidate(pos_nan, "pnan-a", None, 0, 1),
        candidate(-1.0, "neg-one", None, 0, 1),
        candidate(f64::NEG_INFINITY, "ninf", None, 0, 1),
        candidate(neg_nan, "nnan-b", None, 0, 2),
        candidate(neg_nan, "nnan-a", None, 0, 1),
    ];

    let duplicate_inputs = vec![
        candidate(1.0, "dup", Some(1), 1, 1),
        candidate(1.0, "dup", Some(1), 1, 1),
        candidate(1.0, "dup", Some(1), 1, 1),
        candidate(0.5, "dup-low", None, 0, 2),
        candidate(1.0, "dup", Some(1), 1, 1),
        candidate(0.5, "dup-low", None, 0, 2),
        candidate(-0.0, "dup-zero", None, 0, 3),
        candidate(-0.0, "dup-zero", None, 0, 3),
    ];

    let mut prng_inputs = Vec::new();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let dist_pool = [
        -2.5,
        -0.0,
        0.0,
        0.25,
        0.25,
        1.0,
        pos_nan,
        neg_nan,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for step in 0..200u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let dist = dist_pool[((seed >> 32) as usize) % dist_pool.len()];
        let key = if (seed & 1) == 0 {
            format!("k-{}", (seed >> 8) % 12)
        } else {
            format!("{}-{}", "p".repeat(48), (seed >> 8) % 12)
        };
        let cluster = match (seed >> 16) % 4 {
            0 => None,
            v => Some(v as usize - 1),
        };
        let ordinal = ((seed >> 20) % 5) as u16;
        let seq = (step / 3) + ((seed >> 24) % 4);
        prng_inputs.push(candidate(dist, &key, cluster, ordinal, seq));
    }

    let cases: &[(&str, usize, &[CompactCandidate])] = &[
        ("ties_limit_1", 1, &tie_inputs),
        ("ties_limit_3", 3, &tie_inputs),
        ("ties_limit_5", 5, &tie_inputs),
        ("signed_zero_limit_1", 1, &signed_zero_inputs),
        ("signed_zero_limit_3", 3, &signed_zero_inputs),
        ("nan_limit_1", 1, &nan_inputs),
        ("nan_limit_3", 3, &nan_inputs),
        ("nan_limit_6", 6, &nan_inputs),
        ("duplicates_limit_2", 2, &duplicate_inputs),
        ("duplicates_limit_4", 4, &duplicate_inputs),
        ("prng_limit_1", 1, &prng_inputs),
        ("prng_limit_4", 4, &prng_inputs),
        ("prng_limit_16", 16, &prng_inputs),
    ];

    let snapshot_key = |c: &CompactCandidate| {
        (
            c.distance.to_bits(),
            c.key.as_str().to_owned(),
            c.cluster(),
            c.ordinal,
            c.sequence,
        )
    };

    for &(name, limit, inputs) in cases {
        let mut heap = CompactCandidateHeap::with_capacity(limit);
        let mut ref_heap: BinaryHeap<CompactCandidate> = BinaryHeap::with_capacity(limit);

        for (step, item) in inputs.iter().enumerate() {
            let inserted_fast = heap.push_or_replace(limit, item.clone());
            let inserted_ref = if ref_heap.len() < limit {
                ref_heap.push(item.clone());
                true
            } else if let Some(mut worst) = ref_heap.peek_mut() {
                if item < &*worst {
                    *worst = item.clone();
                    true
                } else {
                    false
                }
            } else {
                false
            };
            assert_eq!(inserted_fast, inserted_ref, "{name} step {step} inserted");
            assert_eq!(heap.len(), ref_heap.len(), "{name} step {step} len");
            assert_eq!(
                heap.is_empty(),
                ref_heap.is_empty(),
                "{name} step {step} empty"
            );
            assert_eq!(
                heap.peek_distance().map(f64::to_bits),
                ref_heap.peek().map(|c| c.distance.to_bits()),
                "{name} step {step} peek_distance"
            );
            assert_eq!(
                heap.peek().map(snapshot_key),
                ref_heap.peek().map(snapshot_key),
                "{name} step {step} peek"
            );
        }

        let mut got = heap.into_vec();
        got.sort();
        let mut expected = ref_heap.into_vec();
        expected.sort();
        let got_keys: Vec<_> = got.iter().map(snapshot_key).collect();
        let expected_keys: Vec<_> = expected.iter().map(snapshot_key).collect();
        assert_eq!(got_keys, expected_keys, "{name} final sorted set");
    }

    // Verify clear() resets state cleanly for subsequent reuse and replace_worst_fields works.
    let mut reusable = CompactCandidateHeap::with_capacity(2);
    assert!(reusable.push_or_replace(2, candidate(5.0, "first", Some(0), 1, 1)));
    assert!(reusable.push_or_replace(2, candidate(4.0, &long_b, Some(1), 2, 2)));
    reusable.replace_worst_fields(
        3.0,
        &long_a,
        Some(7),
        false,
        3,
        CompactCandidate::from_cluster(Some(2)).unwrap(),
        3,
    );
    assert_eq!(reusable.peek_distance(), Some(4.0));
    reusable.replace_worst_fields(2.0, "tiny", Some(8), false, 4, CLUSTER_NONE, 4);
    assert_eq!(reusable.peek_distance(), Some(3.0));
    reusable.clear();
    assert!(reusable.is_empty());
    assert_eq!(reusable.peek_distance(), None);
    assert!(reusable.push_or_replace(2, candidate(1.5, "after-clear", None, 0, 9)));
    assert_eq!(reusable.len(), 1);
    assert_eq!(reusable.peek_distance(), Some(1.5));
}
