use s3v_format::{FormatError, control::*, layout, slot::SlotError};
use s3v_proto::*;

const ORIGIN: &str = "00000000-0000-4000-8000-000000000001";
const FIRST: &str = "00000000-0000-4000-8000-000000000002";
const NEXT: &str = "00000000-0000-4000-8000-000000000003";

fn id() -> IndexId {
    IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn writer(epoch: u64) -> WriterAttempt {
    WriterAttempt {
        epoch,
        owner: format!("writer_{epoch}"),
        attempt_id: format!("00000000-0000-4000-8000-{epoch:012}"),
    }
}
fn origin() -> SealedCut {
    SealedCut {
        cut_version: SEALED_CUT_VERSION,
        index: id(),
        schema_version: 1,
        cut_id: ORIGIN.into(),
        compaction_generation: 0,
        body: CutBody::Origin {},
    }
}
fn reference(key: String) -> ObjectRef {
    ObjectRef {
        key,
        bytes: 128,
        sha256: "a".repeat(64),
    }
}
fn identity(cut: &SealedCut) -> SlotCutIdentity {
    let frontier = validate_cut(cut, &id(), &schema()).unwrap();
    SlotCutIdentity {
        cut_id: cut.cut_id.clone(),
        terminal_slot: frontier.last_sealed_slot,
        compaction_generation: frontier.compaction_generation,
        object: reference(cut_object_key(cut, &id(), &schema()).unwrap()),
    }
}
fn control(cut: &SealedCut, epoch: u64) -> SlotControl {
    SlotControl {
        control_version: SLOT_CONTROL_VERSION,
        index: id(),
        schema_version: 1,
        revision: epoch,
        allocation: SlotAllocation::Allocated {
            writer: writer(epoch),
        },
        sealed_cut: identity(cut),
        root: None,
    }
}
fn base(cut: &SealedCut) -> Box<CutBase> {
    Box::new(CutBase {
        identity: identity(cut),
        frontier: validate_cut(cut, &id(), &schema()).unwrap(),
    })
}
fn header(slot: u64, epoch: u64, kind: SlotKind) -> SlotHeader {
    let writer = writer(epoch);
    SlotHeader {
        slot_format_version: 1,
        index: id(),
        slot,
        kind,
        epoch,
        owner: writer.owner,
        attempt_id: writer.attempt_id,
    }
}
fn fence(slot: u64, epoch: u64, predecessor: &SealedCut) -> CutMember {
    CutMember::Fence {
        object: reference(layout::slot_key(&id(), slot).unwrap()),
        fence: SlotFence {
            header: header(slot, epoch, SlotKind::Fence),
            predecessor_frontier: validate_cut(predecessor, &id(), &schema()).unwrap(),
        },
    }
}
fn data(
    slot: u64,
    epoch: u64,
    sequence: u64,
    request: &str,
    disposition: DataDisposition,
) -> CutMember {
    // Structural references: actual encrypted bodies must be verified by the coordinator.
    CutMember::Data {
        object: reference(layout::slot_key(&id(), slot).unwrap()),
        plan: SlotPlan {
            header: header(slot, epoch, SlotKind::Data),
            schema_version: 1,
            request_id: request.into(),
            batch_digest: "b".repeat(64),
            token: CommitToken {
                first_sequence: sequence,
                last_sequence: sequence,
            },
        },
        disposition,
    }
}
fn compacted_identity(cut: &SealedCut) -> SlotCutIdentity {
    let frontier = validate_cut(cut, &id(), &schema()).unwrap();
    SlotCutIdentity {
        cut_id: cut.cut_id.clone(),
        terminal_slot: frontier.last_sealed_slot,
        compaction_generation: frontier.compaction_generation,
        object: reference(cut_object_key(cut, &id(), &schema()).unwrap()),
    }
}

fn compacted() -> SealedCut {
    let previous = first();
    let base = base(&previous);
    SealedCut {
        cut_id: NEXT.into(),
        compaction_generation: 1,
        body: CutBody::Compacted {
            publisher: writer(1),
            checkpoint: ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: reference(format!(
                    "{}/manifest",
                    layout::checkpoint_prefix(&id(), uuid::Uuid::nil()).unwrap()
                )),
            },
            wal_floor: 0,
            frontier: SlotFrontier {
                cut_id: NEXT.into(),
                last_sealed_slot: base.frontier.last_sealed_slot,
                next_sequence: base.frontier.next_sequence,
                nearest_fence_epoch: base.frontier.nearest_fence_epoch,
                nearest_attempt_id: base.frontier.nearest_attempt_id.clone(),
                compaction_generation: 1,
            },
            members: observations(&previous).to_vec(),
            base,
        },
        ..origin()
    }
}

fn compacted_extension() -> SealedCut {
    let previous = compacted();
    let mut next = SealedCut {
        cut_id: "00000000-0000-4000-8000-000000000004".into(),
        compaction_generation: 1,
        body: CutBody::Sealed {
            publisher: writer(2),
            base: Box::new(CutBase {
                identity: compacted_identity(&previous),
                frontier: validate_cut(&previous, &id(), &schema()).unwrap(),
            }),
            members: observations(&previous).to_vec(),
            next_sequence: 2,
        },
        ..origin()
    };
    observations_mut(&mut next).push(fence(3, 2, &previous));
    next
}

fn first() -> SealedCut {
    SealedCut {
        cut_id: FIRST.into(),
        body: CutBody::Sealed {
            publisher: writer(1),
            base: base(&origin()),
            members: vec![
                fence(1, 1, &origin()),
                data(2, 1, 1, "first", DataDisposition::Included),
            ],
            next_sequence: 2,
        },
        ..origin()
    }
}
fn takeover() -> SealedCut {
    let prior = first();
    let mut members = observations(&prior).to_vec();
    members.extend([
        data(3, 1, 2, "retry", DataDisposition::Excluded),
        fence(4, 2, &prior),
        data(5, 2, 2, "retry", DataDisposition::Included),
    ]);
    SealedCut {
        cut_id: NEXT.into(),
        body: CutBody::Sealed {
            publisher: writer(2),
            base: base(&prior),
            members,
            next_sequence: 3,
        },
        ..origin()
    }
}
fn observed_cut(
    previous: &SealedCut,
    admission: &SealedCut,
    epoch: u64,
    members: Vec<CutMember>,
    endpoint: u64,
    next_sequence: u64,
) -> SealedCut {
    let frontier = validate_cut(previous, &id(), &schema()).unwrap();
    let publisher = writer(epoch);
    let own_fence = members.iter().find_map(|member| match member {
        CutMember::Fence { fence, .. }
            if fence.header.epoch == publisher.epoch
                && fence.header.attempt_id == publisher.attempt_id =>
        {
            Some(fence)
        }
        _ => None,
    });
    let (nearest_epoch, nearest_attempt) = own_fence.map_or_else(
        || {
            members
                .iter()
                .rev()
                .find_map(|member| match member {
                    CutMember::Fence { fence, .. } => {
                        Some((fence.header.epoch, Some(fence.header.attempt_id.clone())))
                    }
                    _ => None,
                })
                .unwrap_or((
                    frontier.nearest_fence_epoch,
                    frontier.nearest_attempt_id.clone(),
                ))
        },
        |fence| (fence.header.epoch, Some(fence.header.attempt_id.clone())),
    );
    let cut_id = format!("10000000-0000-4000-8000-{endpoint:012}");
    SealedCut {
        cut_id: cut_id.clone(),
        compaction_generation: previous.compaction_generation,
        body: CutBody::Observed {
            publisher,
            base: base(previous),
            admission: base(admission),
            frontier: SlotFrontier {
                cut_id,
                last_sealed_slot: endpoint,
                next_sequence,
                nearest_fence_epoch: nearest_epoch,
                nearest_attempt_id: nearest_attempt,
                compaction_generation: previous.compaction_generation,
            },
            members,
        },
        ..origin()
    }
}
fn observations(cut: &SealedCut) -> &[CutMember] {
    s3v_format::control::cut_members(cut)
}
fn observations_mut(cut: &mut SealedCut) -> &mut Vec<CutMember> {
    match &mut cut.body {
        CutBody::Sealed { members, .. } => members,
        _ => panic!("sealed fixture"),
    }
}
fn corrupt<T: std::fmt::Debug>(result: Result<T, SlotError>, name: &str) {
    assert!(
        matches!(result, Err(SlotError::Codec(FormatError::Corrupt(_)))),
        "{name}: {result:?}"
    );
}

fn check_observed(previous: &SealedCut, next: &SealedCut) {
    let CutBody::Observed { publisher, .. } = &next.body else {
        panic!("observed fixture");
    };
    validate_cut_extension(
        &control(previous, publisher.epoch),
        previous,
        next,
        &id(),
        &schema(),
    )
    .unwrap();
}

#[test]
fn observation_from_origin_admits_the_first_writer_without_inventing_an_anchor() {
    let original = origin();
    let neutral = observed_cut(&original, &original, 2, vec![fence(1, 1, &original)], 1, 1);
    check_observed(&original, &neutral);
    assert_eq!(observations(&neutral), [fence(1, 1, &original)]);

    let closed = observed_cut(
        &neutral,
        &original,
        2,
        vec![fence(1, 1, &original), fence(2, 2, &original)],
        2,
        1,
    );
    check_observed(&neutral, &closed);
    let frontier = validate_cut(&closed, &id(), &schema()).unwrap();
    assert_eq!(frontier.nearest_fence_epoch, 2);
    assert_eq!(frontier.next_sequence, 1);
}

#[test]
fn observation_rollups_preserve_admission_and_dense_wal() {
    let original = takeover();
    let retained = vec![
        observations(&original)[1].clone(),
        observations(&original)[3].clone(),
        observations(&original)[4].clone(),
    ];
    let first = observed_cut(&original, &original, 3, retained.clone(), 6, 3);
    check_observed(&original, &first);
    assert_eq!(observations(&first), retained);

    let second = observed_cut(&first, &original, 3, retained.clone(), 7, 3);
    check_observed(&first, &second);

    let mut closing_members = observations(&second).to_vec();
    closing_members.push(fence(8, 3, &original));
    closing_members.push(data(9, 3, 3, "after", DataDisposition::Included));
    let closing = observed_cut(&second, &original, 3, closing_members, 9, 4);
    check_observed(&second, &closing);
    let bytes = encode_cut(&closing, &id(), &schema()).unwrap();
    let key = cut_object_key(&closing, &id(), &schema()).unwrap();
    assert_eq!(decode_cut(&bytes, &id(), &schema(), &key).unwrap(), closing);
    assert_eq!(
        observations(&closing)[3],
        fence(8, 3, &original),
        "the incoming fence must retain its original admission frontier"
    );
}

#[test]
fn observation_rollups_reject_lost_history_and_false_admission() {
    let original = takeover();
    let previous = observed_cut(
        &original,
        &original,
        3,
        observations(&original).to_vec(),
        6,
        3,
    );
    let mut members = observations(&previous).to_vec();
    members.push(fence(7, 3, &original));
    members.push(data(8, 3, 3, "after", DataDisposition::Included));
    let valid = observed_cut(&previous, &original, 3, members, 8, 4);
    check_observed(&previous, &valid);

    let mut wrong_admission = valid.clone();
    let CutBody::Observed { admission, .. } = &mut wrong_admission.body else {
        unreachable!()
    };
    admission.frontier = validate_cut(&previous, &id(), &schema()).unwrap();

    let mut dropped_included = valid.clone();
    let CutBody::Observed { members, .. } = &mut dropped_included.body else {
        unreachable!()
    };
    members.retain(|member| {
        !matches!(member, CutMember::Data { plan, disposition, .. }
            if plan.request_id == "first" && *disposition == DataDisposition::Included)
    });

    let mut wrong_fence = valid.clone();
    let CutBody::Observed { members, .. } = &mut wrong_fence.body else {
        unreachable!()
    };
    for member in members {
        if let CutMember::Fence { fence, .. } = member
            && fence.header.epoch == 3
        {
            fence.predecessor_frontier = validate_cut(&previous, &id(), &schema()).unwrap();
        }
    }

    let mut early_members = observations(&previous).to_vec();
    early_members.push(data(7, 3, 3, "early", DataDisposition::Included));
    early_members.push(fence(8, 3, &original));
    let early_data = observed_cut(&previous, &original, 3, early_members, 8, 4);

    let mut advanced_neutral = previous.clone();
    let CutBody::Observed { frontier, .. } = &mut advanced_neutral.body else {
        unreachable!()
    };
    frontier.next_sequence += 1;

    let result = validate_cut_extension(
        &control(&original, 3),
        &original,
        &advanced_neutral,
        &id(),
        &schema(),
    );
    assert!(result.is_err(), "neutral logical advancement: {result:?}");
    for (name, next) in [
        ("wrong admission", wrong_admission),
        ("dropped Included WAL", dropped_included),
        ("wrong fence admission", wrong_fence),
        ("publisher data before fence", early_data),
    ] {
        let result =
            validate_cut_extension(&control(&previous, 3), &previous, &next, &id(), &schema());
        assert!(result.is_err(), "{name}: {result:?}");
    }
}

#[test]
fn explicit_origin_has_golden_bytes_and_does_not_enable_slot_zero() {
    let cut = origin();
    let bytes = encode_cut(&cut, &id(), &schema()).unwrap();
    assert_eq!(bytes.as_ref(), br#"{"cut_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"cut_id":"00000000-0000-4000-8000-000000000001","compaction_generation":0,"body":{"kind":"origin"}}"#);
    let key = layout::origin_cut_key(&id(), ORIGIN).unwrap();
    assert_eq!(decode_cut(&bytes, &id(), &schema(), &key).unwrap(), cut);
    assert_eq!(
        key,
        format!("v1/tenants/tenant/indexes/index/slot-cuts/origin/{ORIGIN}")
    );
    assert!(layout::scoped_retirement_path(&id(), &reference(key)).is_ok());
    assert!(layout::slot_key(&id(), 0).is_err());
    assert!(layout::slot_cut_key(&id(), &identity(&cut)).is_err());
    let frontier = validate_cut(&cut, &id(), &schema()).unwrap();
    assert_eq!(
        (
            frontier.last_sealed_slot,
            frontier.next_sequence,
            frontier.nearest_fence_epoch
        ),
        (0, 1, 0)
    );
    assert_eq!(frontier.nearest_attempt_id, None);
}

#[test]
fn control_and_cut_roundtrip_at_exact_scoped_keys() {
    for cut in [origin(), first(), takeover()] {
        let key = cut_object_key(&cut, &id(), &schema()).unwrap();
        let bytes = encode_cut(&cut, &id(), &schema()).unwrap();
        assert_eq!(decode_cut(&bytes, &id(), &schema(), &key).unwrap(), cut);
        let selected = control(&cut, 3);
        let (decoded, frontier) = decode_control_cut(&bytes, &selected, &id(), &schema()).unwrap();
        assert_eq!(decoded, cut);
        assert_eq!(
            frontier,
            validate_control_cut(&selected, &cut, &id(), &schema()).unwrap()
        );
        let mut mismatched = selected.clone();
        mismatched.sealed_cut.compaction_generation += 1;
        assert!(decode_control_cut(&bytes, &mismatched, &id(), &schema()).is_err());
        let bytes = encode_control(&selected, &id(), &schema()).unwrap();
        let key =
            layout::coordination_context("test", &id(), layout::CoordinationKind::SlotControl)
                .unwrap()
                .object_key;
        assert_eq!(
            key,
            "s3search-coordination/v1/test/tenant/slot-control/index"
        );
        assert_eq!(
            decode_control(&bytes, "test", &id(), &schema(), &key).unwrap(),
            selected
        );
        assert!(matches!(
            decode_control(&bytes, "other", &id(), &schema(), &key),
            Err(SlotError::Unauthorized)
        ));
        assert!(matches!(
            decode_cut(
                &encode_cut(&cut, &id(), &schema()).unwrap(),
                &IndexId {
                    tenant: "other".into(),
                    ..id()
                },
                &schema(),
                &cut_object_key(&cut, &id(), &schema()).unwrap()
            ),
            Err(SlotError::Unauthorized)
        ));
        assert!(validate_control_cut(&selected, &cut, &id(), &schema()).is_ok());
    }
    let vacant = SlotControl {
        revision: 0,
        allocation: SlotAllocation::Vacant {},
        ..control(&origin(), 1)
    };
    assert!(validate_control_cut(&vacant, &origin(), &id(), &schema()).is_ok());
    let malformed = SlotControl {
        sealed_cut: identity(&first()),
        ..vacant
    };
    corrupt(
        validate_control(&malformed, &id(), &schema()),
        "vacant control cannot select data",
    );
}

#[test]
fn takeover_preserves_old_sealed_history_and_excludes_unsealed_overlapping_tokens() {
    let previous = first();
    let next = takeover();
    let allocated = control(&previous, 2);
    let frontier = validate_control_cut(&allocated, &previous, &id(), &schema()).unwrap();
    assert_eq!(
        (frontier.nearest_fence_epoch, frontier.next_sequence),
        (1, 2)
    );
    validate_cut_extension(&allocated, &previous, &next, &id(), &schema()).unwrap();
    let frontier = validate_cut(&next, &id(), &schema()).unwrap();
    assert_eq!(
        (
            frontier.last_sealed_slot,
            frontier.next_sequence,
            frontier.nearest_fence_epoch
        ),
        (5, 3, 2)
    );

    let mut stale = next.clone();
    if let CutBody::Sealed { publisher, .. } = &mut stale.body {
        *publisher = writer(1);
    }
    corrupt(
        validate_cut_extension(&allocated, &previous, &stale, &id(), &schema()),
        "old attempt",
    );
    let mut changed = next.clone();
    if let CutMember::Data { object, .. } = &mut observations_mut(&mut changed)[1] {
        object.sha256 = "c".repeat(64);
    }
    assert!(validate_cut(&changed, &id(), &schema()).is_ok());
    corrupt(
        validate_cut_extension(&allocated, &previous, &changed, &id(), &schema()),
        "changed sealed object",
    );

    let mut discarded = next.clone();
    if let CutBody::Sealed {
        members,
        base,
        next_sequence,
        ..
    } = &mut discarded.body
    {
        if let CutMember::Data { disposition, .. } = &mut members[1] {
            *disposition = DataDisposition::Excluded;
        }
        base.frontier.next_sequence = 1;
        if let CutMember::Fence { fence, .. } = &mut members[3] {
            fence.predecessor_frontier = base.frontier.clone();
        }
        if let CutMember::Data { plan, .. } = &mut members[4] {
            plan.token = CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            };
        }
        *next_sequence = 2;
    }
    assert!(
        validate_cut(&discarded, &id(), &schema()).is_ok(),
        "self-consistency alone is not publication authority"
    );
    corrupt(
        validate_cut_extension(&allocated, &previous, &discarded, &id(), &schema()),
        "discarded sealed history",
    );
    corrupt(
        validate_cut_extension(&control(&previous, 3), &previous, &next, &id(), &schema()),
        "new allocation fences late seal",
    );
    assert!(validate_control_cut(&control(&previous, 3), &previous, &id(), &schema()).is_ok());
}

#[test]
fn same_tenure_appends_and_out_of_order_tentative_fences_have_explicit_boundaries() {
    let previous = first();
    let mut next = SealedCut {
        cut_id: NEXT.into(),
        body: CutBody::Sealed {
            publisher: writer(1),
            base: base(&previous),
            members: observations(&previous).to_vec(),
            next_sequence: 3,
        },
        ..origin()
    };
    observations_mut(&mut next).push(data(3, 1, 2, "second", DataDisposition::Included));
    validate_cut_extension(&control(&previous, 1), &previous, &next, &id(), &schema()).unwrap();

    let mut late_fences = observations(&previous).to_vec();
    late_fences.extend([
        fence(3, 3, &previous),
        fence(4, 2, &previous),
        fence(5, 4, &previous),
        data(6, 4, 2, "second", DataDisposition::Included),
    ]);
    next.body = CutBody::Sealed {
        publisher: writer(4),
        base: base(&previous),
        members: late_fences,
        next_sequence: 3,
    };
    validate_cut_extension(&control(&previous, 4), &previous, &next, &id(), &schema()).unwrap();
    observations_mut(&mut next).push(fence(7, 2, &previous));
    corrupt(
        validate_cut(&next, &id(), &schema()),
        "unexpected fence after publisher",
    );
}

#[test]
fn compacted_frontiers_require_live_completion_and_current_tenure() {
    let valid = compacted_extension();
    let frontier = validate_cut(&valid, &id(), &schema()).unwrap();
    assert_eq!(frontier.last_sealed_slot, 3);
    assert_eq!(frontier.next_sequence, 2);

    let mut future_data = valid;
    observations_mut(&mut future_data).push(data(4, 3, 2, "future", DataDisposition::Excluded));
    corrupt(validate_cut(&future_data, &id(), &schema()), "future data");

    let mut missing_tail = compacted();
    if let CutBody::Compacted { base, frontier, .. } = &mut missing_tail.body {
        base.frontier.next_sequence = 3;
        frontier.next_sequence = 3;
    } else {
        unreachable!()
    }
    corrupt(
        validate_cut(&missing_tail, &id(), &schema()),
        "missing final logical batch",
    );

    let mut duplicate_fence = compacted_extension();
    observations_mut(&mut duplicate_fence).push(fence(4, 2, &compacted()));
    corrupt(
        validate_cut(&duplicate_fence, &id(), &schema()),
        "duplicate publisher fence",
    );
}

#[test]
fn malformed_cut_table_rejects_holes_identity_and_membership_conflicts() {
    type Case = (&'static str, fn(&mut SealedCut));
    let cases: &[Case] = &[
        ("version", |c| c.cut_version = 99),
        ("schema", |c| c.schema_version = 99),
        ("unsupported compacted base", |c| {
            c.compaction_generation = 1
        }),
        ("self base", |c| c.cut_id = FIRST.into()),
        ("hole", |c| {
            observations_mut(c).remove(2);
        }),
        ("wrong slot", |c| {
            if let CutMember::Data { plan, .. } = &mut observations_mut(c)[4] {
                plan.header.slot = 9;
            }
        }),
        ("wrong object key", |c| {
            if let CutMember::Data { object, .. } = &mut observations_mut(c)[4] {
                object.key = layout::slot_key(&id(), 6).unwrap();
            }
        }),
        ("wrong digest", |c| {
            if let CutMember::Data { object, .. } = &mut observations_mut(c)[4] {
                object.sha256 = "g".repeat(64);
            }
        }),
        ("foreign attempt", |c| {
            if let CutMember::Data { plan, .. } = &mut observations_mut(c)[4] {
                plan.header.attempt_id = writer(9).attempt_id;
            }
        }),
        ("included tentative data", |c| {
            if let CutMember::Data { disposition, .. } = &mut observations_mut(c)[2] {
                *disposition = DataDisposition::Included;
            }
        }),
        ("excluded own data", |c| {
            if let CutMember::Data { disposition, .. } = &mut observations_mut(c)[4] {
                *disposition = DataDisposition::Excluded;
            }
        }),
        ("logical hole", |c| {
            if let CutMember::Data { plan, .. } = &mut observations_mut(c)[4] {
                plan.token.first_sequence = 3;
                plan.token.last_sequence = 3;
            }
        }),
        ("duplicate committed request", |c| {
            if let CutMember::Data { plan, .. } = &mut observations_mut(c)[4] {
                plan.request_id = "first".into();
            }
        }),
        ("next sequence", |c| {
            if let CutBody::Sealed { next_sequence, .. } = &mut c.body {
                *next_sequence = 9;
            }
        }),
        ("base frontier", |c| {
            if let CutBody::Sealed { base, .. } = &mut c.body {
                base.frontier.next_sequence = 9;
            }
        }),
    ];
    for (name, change) in cases {
        let mut cut = takeover();
        change(&mut cut);
        corrupt(validate_cut(&cut, &id(), &schema()), name);
    }
}

#[test]
fn a_private_attempt_has_only_one_fence() {
    let previous = first();
    let mut repeated = SealedCut {
        cut_id: NEXT.into(),
        body: CutBody::Sealed {
            publisher: writer(1),
            base: base(&previous),
            members: observations(&previous).to_vec(),
            next_sequence: 3,
        },
        ..origin()
    };
    observations_mut(&mut repeated).extend([
        fence(3, 1, &origin()),
        data(4, 1, 2, "second", DataDisposition::Included),
    ]);
    corrupt(
        validate_cut_extension(
            &control(&previous, 1),
            &previous,
            &repeated,
            &id(),
            &schema(),
        ),
        "a second fence for the same private attempt",
    );

    // A later valid publisher cannot legitimize duplicate tentative fences.
    for (name, epoch) in [("duplicate epoch", 1), ("attempt reused across epochs", 2)] {
        let mut repeated = takeover();
        let CutBody::Sealed {
            publisher, members, ..
        } = &mut repeated.body
        else {
            unreachable!()
        };
        *publisher = writer(3);
        members[2] = fence(3, epoch, &origin());
        if let CutMember::Fence { fence, .. } = &mut members[2] {
            fence.header.attempt_id = writer(1).attempt_id;
        }
        members[3] = fence(4, 3, &previous);
        members[4] = data(5, 3, 2, "retry", DataDisposition::Included);
        corrupt(
            validate_cut_extension(
                &control(&previous, 3),
                &previous,
                &repeated,
                &id(),
                &schema(),
            ),
            name,
        );
    }
}

#[test]
fn a_new_fence_binds_the_selected_sealed_base() {
    let previous = first();
    let mut wrong_base = takeover();
    if let CutMember::Fence { fence, .. } = &mut observations_mut(&mut wrong_base)[3] {
        fence.predecessor_frontier = validate_cut(&origin(), &id(), &schema()).unwrap();
    }
    corrupt(
        validate_cut_extension(
            &control(&previous, 2),
            &previous,
            &wrong_base,
            &id(),
            &schema(),
        ),
        "new fence did not qualify against the selected sealed base",
    );
}

#[test]
fn allocation_and_selected_cut_conflicts_are_rejected() {
    let cut = first();
    let mut record = control(&cut, 1);
    if let SlotAllocation::Allocated { writer: allocated } = &mut record.allocation {
        allocated.attempt_id = writer(2).attempt_id;
    }
    corrupt(
        validate_control_cut(&record, &cut, &id(), &schema()),
        "same epoch different attempt",
    );
    let bytes = encode_cut(&cut, &id(), &schema()).unwrap();
    corrupt(
        decode_control_cut(&bytes, &record, &id(), &schema()),
        "decoded cut belongs to another writer attempt",
    );
    record = control(&cut, 1);
    record.sealed_cut.terminal_slot = u64::MAX;
    corrupt(
        validate_control(&record, &id(), &schema()),
        "exclusive endpoint overflow",
    );
    record = control(&cut, 1);
    record.sealed_cut.cut_id = NEXT.into();
    record.sealed_cut.object.key = layout::slot_cut_key(&id(), &record.sealed_cut).unwrap();
    corrupt(
        validate_control_cut(&record, &cut, &id(), &schema()),
        "different selected cut",
    );
}

fn cut_with_member_count(count: usize) -> SealedCut {
    let mut cut = first();
    let CutBody::Sealed {
        members,
        next_sequence,
        ..
    } = &mut cut.body
    else {
        unreachable!()
    };
    members.truncate(1);
    for slot in 2..=count as u64 {
        members.push(data(
            slot,
            1,
            slot - 1,
            &format!("r{slot}"),
            DataDisposition::Included,
        ));
    }
    *next_sequence = count as u64;
    cut
}

#[test]
fn byte_and_member_limits_hold_below_at_and_above_the_boundary() {
    let origin = origin();
    let bytes = encode_cut(&origin, &id(), &schema()).unwrap();
    let key = cut_object_key(&origin, &id(), &schema()).unwrap();
    for limit in [MAX_SEALED_CUT_BYTES - 1, MAX_SEALED_CUT_BYTES] {
        let mut padded = bytes.to_vec();
        padded.resize(limit, b' ');
        assert_eq!(decode_cut(&padded, &id(), &schema(), &key).unwrap(), origin);
    }
    assert!(matches!(
        decode_cut(&vec![0; MAX_SEALED_CUT_BYTES + 1], &id(), &schema(), &key),
        Err(SlotError::Codec(FormatError::Capacity(_)))
    ));
    let record = control(&origin, 1);
    let bytes = encode_control(&record, &id(), &schema()).unwrap();
    let key = layout::coordination_context("test", &id(), layout::CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    for limit in [MAX_CONTROL_BYTES - 1, MAX_CONTROL_BYTES] {
        let mut padded = bytes.to_vec();
        padded.resize(limit, b' ');
        assert_eq!(
            decode_control(&padded, "test", &id(), &schema(), &key).unwrap(),
            record
        );
    }
    assert!(matches!(
        decode_control(
            &vec![0; MAX_CONTROL_BYTES + 1],
            "test",
            &id(),
            &schema(),
            &key
        ),
        Err(SlotError::Codec(FormatError::Capacity(_)))
    ));

    for count in [MAX_CUT_MEMBERS - 1, MAX_CUT_MEMBERS, MAX_CUT_MEMBERS + 1] {
        let cut = cut_with_member_count(count);
        let result = encode_cut(&cut, &id(), &schema());
        if count <= MAX_CUT_MEMBERS {
            let bytes = result.unwrap();
            assert_eq!(
                decode_cut(
                    &bytes,
                    &id(),
                    &schema(),
                    &cut_object_key(&cut, &id(), &schema()).unwrap()
                )
                .unwrap(),
                cut
            );
        } else {
            assert!(matches!(
                result,
                Err(SlotError::Codec(FormatError::Capacity(_)))
            ));
            corrupt(
                decode_cut(
                    &serde_json::to_vec(&cut).unwrap(),
                    &id(),
                    &schema(),
                    "unused",
                ),
                "decoder bounds member allocation",
            );
        }
    }
}

#[test]
fn missing_frontier_null_is_rejected_instead_of_assumed_to_be_origin() {
    let cut = first();
    let mut value = serde_json::to_value(&cut).unwrap();
    value["body"]["base"]["frontier"]
        .as_object_mut()
        .unwrap()
        .remove("nearest_attempt_id");
    corrupt(
        decode_cut(
            &serde_json::to_vec(&value).unwrap(),
            &id(),
            &schema(),
            &cut_object_key(&cut, &id(), &schema()).unwrap(),
        ),
        "missing explicit origin null",
    );
}

#[test]
fn absent_and_unknown_fields_are_not_wire_defaults() {
    let cut = takeover();
    let key = cut_object_key(&cut, &id(), &schema()).unwrap();
    for path in [
        vec![],
        vec!["body"],
        vec!["body", "publisher"],
        vec!["body", "base"],
        vec!["body", "base", "identity"],
        vec!["body", "base", "frontier"],
    ] {
        let mut value = serde_json::to_value(&cut).unwrap();
        let mut object = &mut value;
        for component in &path {
            object = &mut object[*component];
        }
        object
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), serde_json::json!(true));
        corrupt(
            decode_cut(&serde_json::to_vec(&value).unwrap(), &id(), &schema(), &key),
            &format!("unknown at {path:?}"),
        );
    }
    let record = control(&cut, 2);
    let key = layout::coordination_context("test", &id(), layout::CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    for field in [
        "control_version",
        "index",
        "schema_version",
        "revision",
        "allocation",
        "sealed_cut",
    ] {
        let mut value = serde_json::to_value(&record).unwrap();
        value.as_object_mut().unwrap().remove(field);
        corrupt(
            decode_control(
                &serde_json::to_vec(&value).unwrap(),
                "test",
                &id(),
                &schema(),
                &key,
            ),
            field,
        );
    }
    let mut origin_value = serde_json::to_value(origin()).unwrap();
    origin_value["body"]["members"] = serde_json::json!([]);
    corrupt(
        decode_cut(
            &serde_json::to_vec(&origin_value).unwrap(),
            &id(),
            &schema(),
            &layout::origin_cut_key(&id(), ORIGIN).unwrap(),
        ),
        "origin cannot smuggle membership",
    );
}

#[test]
fn truncated_and_arbitrary_cut_control_inputs_never_panic() {
    let cut = takeover();
    let cut_key = cut_object_key(&cut, &id(), &schema()).unwrap();
    let record = control(&cut, 2);
    let control_key =
        layout::coordination_context("test", &id(), layout::CoordinationKind::SlotControl)
            .unwrap()
            .object_key;
    let encoded_cut = encode_cut(&cut, &id(), &schema()).unwrap();
    for length in 0..encoded_cut.len() {
        corrupt(
            decode_cut(&encoded_cut[..length], &id(), &schema(), &cut_key),
            &format!("cut prefix {length}"),
        );
    }
    let encoded_control = encode_control(&record, &id(), &schema()).unwrap();
    for length in 0..encoded_control.len() {
        corrupt(
            decode_control(
                &encoded_control[..length],
                "test",
                &id(),
                &schema(),
                &control_key,
            ),
            &format!("control prefix {length}"),
        );
    }
    let mut state = 0x9cfe218a1b42u64;
    let alphabet = b"{}[],:\" abc\0\xff";
    for length in 0..512 {
        let payload: Vec<_> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                alphabet[state as usize % alphabet.len()]
            })
            .collect();
        assert!(
            std::panic::catch_unwind(|| decode_cut(&payload, &id(), &schema(), &cut_key)).is_ok(),
            "cut seed length {length}"
        );
        assert!(
            std::panic::catch_unwind(|| decode_control(
                &payload,
                "test",
                &id(),
                &schema(),
                &control_key
            ))
            .is_ok(),
            "control seed length {length}"
        );
    }
}

#[test]
fn control_decoder_requires_post_selection_grace() {
    let control = control(&origin(), 1);
    let mut record = serde_json::to_value(&control).unwrap();
    let key = layout::coordination_context("test", &id(), layout::CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    let wire = serde_json::to_vec(&record).unwrap();
    assert!(decode_control(&wire, "test", &id(), &schema(), &key).is_ok());
    for unsupported in [0, SLOT_CONTROL_VERSION + 1] {
        record["control_version"] = serde_json::json!(unsupported);
        let wire = serde_json::to_vec(&record).unwrap();
        assert!(decode_control(&wire, "test", &id(), &schema(), &key).is_err());
    }
}

#[test]
#[ignore = "compare selected cut decoding on identical encoded bytes"]
fn selected_cut_decode_cost() {
    let id = id();
    let schema = schema();
    for count in [32, MAX_CUT_MEMBERS] {
        let cut = cut_with_member_count(count);
        let control = control(&cut, 1);
        let body = encode_cut(&cut, &id, &schema).unwrap();
        let expected = validate_cut(&cut, &id, &schema).unwrap();
        for single_pass in [false, true, true, false] {
            let start = std::time::Instant::now();
            for _ in 0..200 {
                let (cut, frontier) = if single_pass {
                    decode_control_cut(&body, &control, &id, &schema).unwrap()
                } else {
                    let cut =
                        decode_cut(&body, &id, &schema, &control.sealed_cut.object.key).unwrap();
                    let frontier = validate_control_cut(&control, &cut, &id, &schema).unwrap();
                    (cut, frontier)
                };
                assert_eq!(frontier, expected);
                std::hint::black_box(cut);
            }
            println!(
                "members={count} bytes={} single_pass={single_pass} calls=200 elapsed_us={}",
                body.len(),
                start.elapsed().as_micros()
            );
        }
    }
}

#[test]
fn encoded_extension_keeps_the_same_bytes_key_frontier_and_fence() {
    let previous = origin();
    let control = control(&previous, 1);
    let cut = cut_with_member_count(MAX_CUT_MEMBERS);
    let encoded = encode_cut_extension(&control, &previous, &cut, &id(), &schema()).unwrap();
    assert_eq!(encoded.key, cut_object_key(&cut, &id(), &schema()).unwrap());
    assert_eq!(encoded.body, encode_cut(&cut, &id(), &schema()).unwrap());
    assert_eq!(
        encoded.frontier,
        validate_cut(&cut, &id(), &schema()).unwrap()
    );

    let mut fenced = control;
    fenced.allocation = SlotAllocation::Allocated { writer: writer(2) };
    assert!(encode_cut_extension(&fenced, &previous, &cut, &id(), &schema()).is_err());
}

#[test]
#[ignore = "compare publisher preparation on identical cut extensions"]
fn cut_extension_preparation_cost() {
    let id = id();
    let schema = schema();
    let previous = origin();
    let control = control(&previous, 1);
    for count in [32, MAX_CUT_MEMBERS] {
        let next = cut_with_member_count(count);
        for single_pass in [false, true, true, false] {
            let start = std::time::Instant::now();
            for _ in 0..200 {
                let result = if single_pass {
                    encode_cut_extension(&control, &previous, &next, &id, &schema).unwrap()
                } else {
                    validate_cut_extension(&control, &previous, &next, &id, &schema).unwrap();
                    EncodedCutExtension {
                        key: cut_object_key(&next, &id, &schema).unwrap(),
                        body: encode_cut(&next, &id, &schema).unwrap(),
                        frontier: validate_cut(&next, &id, &schema).unwrap(),
                    }
                };
                std::hint::black_box(result);
            }
            println!(
                "members={count} single_pass={single_pass} calls=200 elapsed_us={}",
                start.elapsed().as_micros()
            );
        }
    }
}

#[test]
fn bulk_seeded_cut_validates_empty_predecessor_retains_fence_and_advances_frontier() {
    let original = origin();
    let fenced = observed_cut(&original, &original, 1, vec![fence(1, 1, &original)], 1, 1);
    let fenced_base = base(&fenced);
    let checkpoint = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 500,
        object: reference(format!(
            "{}/manifest",
            layout::checkpoint_prefix(&id(), uuid::Uuid::nil()).unwrap()
        )),
    };
    let seeded = SealedCut {
        cut_id: NEXT.into(),
        compaction_generation: 1,
        body: CutBody::BulkSeeded {
            publisher: writer(1),
            base: fenced_base.clone(),
            checkpoint: checkpoint.clone(),
            wal_floor: 500,
            frontier: SlotFrontier {
                cut_id: NEXT.into(),
                last_sealed_slot: 1,
                next_sequence: 501,
                nearest_fence_epoch: 1,
                nearest_attempt_id: Some(writer(1).attempt_id),
                compaction_generation: 1,
            },
            members: vec![fence(1, 1, &original)],
        },
        ..origin()
    };
    let ctrl = control(&fenced, 1);
    let encoded = encode_cut_extension(&ctrl, &fenced, &seeded, &id(), &schema()).unwrap();
    assert_eq!(encoded.frontier.next_sequence, 501);
    assert_eq!(encoded.frontier.compaction_generation, 1);
    assert_eq!(cut_members(&seeded), [fence(1, 1, &original)]);

    // Subsequent live Observed append begins at sequence N + 1 = 501.
    let appended = observed_cut(
        &seeded,
        &seeded,
        1,
        vec![
            fence(1, 1, &original),
            data(2, 1, 501, "req-501", DataDisposition::Included),
        ],
        2,
        502,
    );
    check_observed(&seeded, &appended);

    // Subsequent gen-2 compaction cannot retreat wal_floor below 500, and succeeds at 501.
    let appended_base = base(&appended);
    let mut retreating = SealedCut {
        cut_id: "20000000-0000-4000-8000-000000000004".into(),
        compaction_generation: 2,
        body: CutBody::Compacted {
            publisher: writer(1),
            base: appended_base.clone(),
            checkpoint: ManifestRef {
                generation: 2,
                indexed_through: 501,
                ..checkpoint.clone()
            },
            wal_floor: 499,
            frontier: SlotFrontier {
                cut_id: "20000000-0000-4000-8000-000000000004".into(),
                last_sealed_slot: 2,
                next_sequence: 502,
                nearest_fence_epoch: 1,
                nearest_attempt_id: Some(writer(1).attempt_id),
                compaction_generation: 2,
            },
            members: vec![
                fence(1, 1, &original),
                data(2, 1, 501, "req-501", DataDisposition::Included),
            ],
        },
        ..origin()
    };
    corrupt(
        validate_cut_extension(
            &control(&appended, 1),
            &appended,
            &retreating,
            &id(),
            &schema(),
        ),
        "compaction retreating below bulk wal_floor",
    );
    let CutBody::Compacted {
        wal_floor, members, ..
    } = &mut retreating.body
    else {
        unreachable!();
    };
    *wal_floor = 501;
    *members = vec![fence(1, 1, &original)];
    validate_cut_extension(
        &control(&appended, 1),
        &appended,
        &retreating,
        &id(),
        &schema(),
    )
    .unwrap();

    // Negative cases: non-empty WAL base, gen != 1, wal_floor mismatch, data member in BulkSeeded.
    let mut bad_gen = seeded.clone();
    if let CutBody::BulkSeeded { checkpoint, .. } = &mut bad_gen.body {
        checkpoint.generation = 2;
    }
    corrupt(
        validate_cut(&bad_gen, &id(), &schema()),
        "bulk-seeded generation != 1",
    );

    let mut bad_floor = seeded.clone();
    if let CutBody::BulkSeeded { wal_floor, .. } = &mut bad_floor.body {
        *wal_floor = 499;
    }
    corrupt(
        validate_cut(&bad_floor, &id(), &schema()),
        "bulk-seeded wal_floor != indexed_through",
    );

    let mut bad_members = seeded.clone();
    if let CutBody::BulkSeeded { members, .. } = &mut bad_members.body {
        members.push(data(2, 1, 1, "req-1", DataDisposition::Included));
    }
    corrupt(
        validate_cut(&bad_members, &id(), &schema()),
        "bulk-seeded cut with WAL data member",
    );

    let non_empty_base = observed_cut(
        &fenced,
        &fenced,
        1,
        vec![
            fence(1, 1, &original),
            data(2, 1, 1, "req-1", DataDisposition::Included),
        ],
        2,
        2,
    );
    let non_empty_seed = SealedCut {
        cut_id: "20000000-0000-4000-8000-000000000005".into(),
        compaction_generation: 1,
        body: CutBody::BulkSeeded {
            publisher: writer(1),
            base: base(&non_empty_base),
            checkpoint,
            wal_floor: 500,
            frontier: SlotFrontier {
                cut_id: "20000000-0000-4000-8000-000000000005".into(),
                last_sealed_slot: 2,
                next_sequence: 501,
                nearest_fence_epoch: 1,
                nearest_attempt_id: Some(writer(1).attempt_id),
                compaction_generation: 1,
            },
            members: vec![fence(1, 1, &original)],
        },
        ..origin()
    };
    corrupt(
        validate_cut(&non_empty_seed, &id(), &schema()),
        "bulk-seeded cut from non-empty base",
    );
}
