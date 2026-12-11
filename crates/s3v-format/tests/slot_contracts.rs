use s3v_format::{
    FormatError, layout,
    slot::{
        MAX_SLOT_PAYLOAD_BYTES, SlotError, decode_request, decode_slot, encode_request,
        encode_slot, validate_request,
    },
};
use s3v_proto::*;
use std::collections::BTreeMap;

const ATTEMPT: &str = "00000000-0000-4000-8000-000000000001";
const PRIOR_ATTEMPT: &str = "00000000-0000-4000-8000-000000000002";
const CUT: &str = "00000000-0000-4000-8000-000000000003";

fn id() -> IndexId {
    IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    }
}

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

fn header(slot: u64, epoch: u64, kind: SlotKind) -> SlotHeader {
    SlotHeader {
        slot_format_version: SLOT_FORMAT_VERSION,
        index: id(),
        slot,
        kind,
        epoch,
        owner: "writer".into(),
        attempt_id: ATTEMPT.into(),
    }
}

fn batch(slot: u64) -> WalBatch {
    let _ = slot;
    WalBatch {
        format_version: FORMAT_VERSION,
        index: id(),
        schema_version: FORMAT_VERSION,
        request_id: "request-1".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "document-1".into(),
                vector: vec![0.5, -0.0],
                metadata: BTreeMap::new(),
                text: Some("current text".into()),
            },
        }],
    }
}

fn data() -> SlotData {
    let batch = batch(2);
    let digest = layout::checksum(&serde_json::to_vec(&batch).unwrap());
    SlotData {
        plan: SlotPlan {
            header: header(2, 1, SlotKind::Data),
            schema_version: FORMAT_VERSION,
            request_id: batch.request_id.clone(),
            batch_digest: digest,
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
        },
        batch,
    }
}

fn data_record() -> SlotRecord {
    SlotRecord::Data(data())
}

fn frontier() -> SlotFrontier {
    SlotFrontier {
        cut_id: CUT.into(),
        last_sealed_slot: 1,
        next_sequence: 1,
        nearest_fence_epoch: 1,
        nearest_attempt_id: Some(PRIOR_ATTEMPT.into()),
        compaction_generation: 0,
    }
}

fn make_fence() -> SlotFence {
    SlotFence {
        header: header(2, 2, SlotKind::Fence),
        predecessor_frontier: frontier(),
    }
}

fn object_reference(key: String) -> ObjectRef {
    // Pure structural fixture, not sealed or provider acceptance evidence.
    ObjectRef {
        key,
        bytes: 128,
        sha256: "2".repeat(64),
    }
}

fn cut_identity() -> SlotCutIdentity {
    let mut cut = SlotCutIdentity {
        cut_id: CUT.into(),
        terminal_slot: 2,
        compaction_generation: 0,
        object: object_reference(String::new()),
    };
    cut.object.key = layout::slot_cut_key(&id(), &cut).unwrap();
    cut
}

fn request() -> RequestRecord {
    RequestRecord {
        request_record_version: REQUEST_RECORD_VERSION,
        index: id(),
        request_id: "request-1".into(),
        batch_digest: data().plan.batch_digest,
        decision: RequestDecision::Planned { plan: data().plan },
    }
}

fn committing_request() -> RequestRecord {
    let mut record = request();
    record.decision = RequestDecision::Committing {
        plan: data().plan,
        slot: object_reference(layout::slot_key(&id(), 2).unwrap()),
        sealed_cut: cut_identity(),
    };
    record
}

#[test]
fn canonical_slot_paths_round_trip_and_reject_ambiguous_alternatives() {
    for ordinal in [1, 9, 10, u64::MAX] {
        let key = layout::slot_key(&id(), ordinal).unwrap();
        assert_eq!(layout::slot_ordinal(&id(), &key).unwrap(), ordinal);
    }
    assert_eq!(
        layout::slot_key(&id(), 1).unwrap(),
        "v1/tenants/tenant/indexes/index/wal/slots/00000000000000000001"
    );
    for suffix in [
        "00000000000000000000",
        "0000000000000000001",
        "18446744073709551616",
        "0000000000000000000+",
    ] {
        let key = format!("v1/tenants/tenant/indexes/index/wal/slots/{suffix}");
        assert!(layout::slot_ordinal(&id(), &key).is_err(), "{suffix}");
    }
    assert!(layout::slot_key(&id(), 0).is_err());
    let wrong_tenant = "v1/tenants/other/indexes/index/wal/slots/00000000000000000001";
    assert!(matches!(
        layout::slot_ordinal(&id(), wrong_tenant),
        Err(layout::LayoutError::Unauthorized)
    ));
}

#[test]
fn slot_data_and_fence_require_complete_valid_identity() {
    let encoded = encode_slot(&data_record(), &id(), &schema()).unwrap();
    let decoded = decode_slot(
        &encoded,
        &id(),
        &schema(),
        &layout::slot_key(&id(), 2).unwrap(),
    )
    .unwrap();
    assert_eq!(decoded, data_record());
    assert!(encoded.starts_with(
        br#"{"kind":"data","record":{"plan":{"header":{"slot_format_version":1,"index":{"tenant":"tenant","index":"index"},"slot":2,"kind":"data","epoch":1,"owner":"writer""#
    ));
    let encoded = encode_slot(&SlotRecord::Fence(make_fence()), &id(), &schema()).unwrap();
    let fence_key = layout::slot_key(&id(), 2).unwrap();
    assert_eq!(
        decode_slot(&encoded, &id(), &schema(), &fence_key).unwrap(),
        SlotRecord::Fence(make_fence())
    );
    let fence = make_fence();
    assert!(
        encode_slot(&SlotRecord::Fence(fence), &id(), &schema())
            .unwrap()
            .starts_with(br#"{"kind":"fence","record":{"header":{"slot_format_version":1"#)
    );
}

#[test]
fn slot_validation_rejects_scope_batch_token_and_epoch_conflicts() {
    type Case = (&'static str, fn(&mut SlotData));
    let cases: Vec<Case> = vec![
        ("zero_slot", |data| data.plan.header.slot = 0),
        ("zero_epoch", |data| data.plan.header.epoch = 0),
        ("slot_version", |data| {
            data.plan.header.slot_format_version = 2
        }),
        ("wrong_record_kind", |data| {
            data.plan.header.kind = SlotKind::Fence
        }),
        ("wrong_index", |data| {
            data.plan.header.index.tenant = "other".into()
        }),
        ("wrong_attempt", |data| {
            data.plan.header.attempt_id = "not-a-uuid".into()
        }),
        ("wrong_request", |data| {
            data.plan.request_id = "different".into()
        }),
        ("wrong_schema", |data| data.plan.schema_version = 2),
        ("wrong_batch_schema", |data| data.batch.schema_version = 2),
        ("wrong_batch_identity", |data| {
            data.batch.index.tenant = "other".into()
        }),
        ("wrong_digest", |data| {
            data.plan.batch_digest = "0".repeat(64)
        }),
        ("zero_sequence", |data| data.plan.token.first_sequence = 0),
        ("inverted_token", |data| {
            data.plan.token.first_sequence = 2;
            data.plan.token.last_sequence = 1;
        }),
        ("token_count", |data| data.plan.token.last_sequence = 2),
        ("invalid_document", |data| {
            let Mutation::Upsert { document } = &mut data.batch.mutations[0] else {
                unreachable!()
            };
            document.vector = vec![1.0];
        }),
    ];
    for (name, change) in cases {
        let mut data = data();
        change(&mut data);
        assert!(
            encode_slot(&data_record_with(data), &id(), &schema()).is_err(),
            "{name}"
        );
    }
    assert!(
        decode_slot(
            &encode_slot(&data_record(), &id(), &schema()).unwrap(),
            &id(),
            &schema(),
            &layout::slot_key(&id(), 1).unwrap(),
        )
        .is_err()
    );
}

fn data_record_with(data: SlotData) -> SlotRecord {
    SlotRecord::Data(data)
}

#[test]
fn slot_validation_preserves_frontier_and_cut_separation() {
    let mut fence = make_fence();
    fence.predecessor_frontier.last_sealed_slot = 2;
    assert!(encode_slot(&SlotRecord::Fence(fence.clone()), &id(), &schema()).is_err());
    let mut fence = make_fence();
    fence.predecessor_frontier.nearest_fence_epoch = fence.header.epoch;
    assert!(encode_slot(&SlotRecord::Fence(fence), &id(), &schema()).is_err());
    let mut fence = make_fence();
    fence.predecessor_frontier.next_sequence = 0;
    assert!(encode_slot(&SlotRecord::Fence(fence), &id(), &schema()).is_err());
    let mut fence = make_fence();
    fence.predecessor_frontier.nearest_attempt_id = None;
    assert!(encode_slot(&SlotRecord::Fence(fence), &id(), &schema()).is_err());
    let origin = SlotFence {
        header: header(1, 1, SlotKind::Fence),
        predecessor_frontier: SlotFrontier {
            cut_id: CUT.into(),
            last_sealed_slot: 0,
            next_sequence: 1,
            nearest_fence_epoch: 0,
            nearest_attempt_id: None,
            compaction_generation: 0,
        },
    };
    assert!(encode_slot(&SlotRecord::Fence(origin), &id(), &schema()).is_ok());
    let mut cut = cut_identity();
    cut.cut_id = "00000000-0000-4000-8000-00000000000A".into();
    assert!(layout::slot_cut_key(&id(), &cut).is_err());
}

#[test]
fn decoder_bounds_and_all_prefix_truncations_fail_without_panicking() {
    let encoded = encode_slot(&data_record(), &id(), &schema()).unwrap();
    let key = layout::slot_key(&id(), 2).unwrap();
    assert!(decode_slot(&[], &id(), &schema(), &key).is_err());
    for length in 0..encoded.len() {
        assert!(
            decode_slot(&encoded[..length], &id(), &schema(), &key).is_err(),
            "prefix length {length}"
        );
    }
    assert!(
        decode_slot(
            &serde_json::to_vec(&batch(2)).unwrap(),
            &id(),
            &schema(),
            &key,
        )
        .is_err()
    );
    let oversized = vec![0; MAX_SLOT_PAYLOAD_BYTES + 1];
    assert!(matches!(
        decode_slot(&oversized, &id(), &schema(), &key),
        Err(SlotError::Codec(FormatError::Capacity(_)))
    ));
    let wrong_scope = IndexId {
        tenant: "other".into(),
        ..id()
    };
    assert!(matches!(
        decode_slot(&encoded, &wrong_scope, &schema(), &key),
        Err(SlotError::Unauthorized)
    ));
}

#[test]
fn request_records_bind_actual_cut_reference_and_scope() {
    let planned = request();
    let planned_encoded = encode_request(&planned, &id(), &schema()).unwrap();
    assert_eq!(
        decode_request(
            &planned_encoded,
            "prototype",
            &id(),
            &schema(),
            &request_key("prototype", &planned),
        )
        .unwrap(),
        planned
    );
    let committing = committing_request();
    let encoded = encode_request(&committing, &id(), &schema()).unwrap();
    let key = request_key("prototype", &committing);
    let decoded = decode_request(&encoded, "prototype", &id(), &schema(), &key).unwrap();
    assert_eq!(decoded, committing);
    let mut committed = committing.clone();
    committed.decision = RequestDecision::Committed {
        plan: data().plan,
        slot: object_reference(layout::slot_key(&id(), 2).unwrap()),
        sealed_cut: cut_identity(),
    };
    validate_request(&committed, &id(), &schema()).unwrap();

    type Case = (&'static str, fn(&mut RequestRecord));
    let cases: Vec<Case> = vec![
        ("record_identity", |record: &mut RequestRecord| {
            record.request_id = "changed".into()
        }),
        ("digest_identity", |record: &mut RequestRecord| {
            record.batch_digest = "0".repeat(64)
        }),
        ("slot_reference", |record: &mut RequestRecord| {
            let RequestDecision::Committing { slot, .. } = &mut record.decision else {
                unreachable!()
            };
            slot.bytes = 0;
        }),
        ("cut_reference", |record: &mut RequestRecord| {
            let RequestDecision::Committing { sealed_cut, .. } = &mut record.decision else {
                unreachable!()
            };
            sealed_cut.object.sha256 = "invalid".into();
        }),
        ("preceding_cut", |record: &mut RequestRecord| {
            let RequestDecision::Committing { sealed_cut, .. } = &mut record.decision else {
                unreachable!()
            };
            sealed_cut.terminal_slot = 1;
        }),
    ];
    for (name, change) in cases {
        let mut record = committing.clone();
        change(&mut record);
        assert!(
            validate_request(&record, &id(), &schema()).is_err(),
            "{name}"
        );
    }
    assert!(matches!(
        decode_request(&encoded, "other", &id(), &schema(), &key),
        Err(SlotError::Unauthorized)
    ));
    let other_key = layout::request_coordination_context("other", &id(), "request-1")
        .unwrap()
        .object_key;
    assert!(decode_request(&encoded, "other", &id(), &schema(), &other_key).is_ok());
    for wrong_key in [
        key.replace("request", "request-mismatch"),
        key.replace("/prototype/", "/other/"),
    ] {
        assert!(matches!(
            decode_request(&encoded, "prototype", &id(), &schema(), &wrong_key),
            Err(SlotError::Unauthorized)
        ));
    }
}

fn request_key(namespace: &str, record: &RequestRecord) -> String {
    layout::request_coordination_context(namespace, &record.index, &record.request_id)
        .unwrap()
        .object_key
}

#[test]
fn request_context_is_scoped_and_uses_the_full_request_id() {
    let context = layout::request_coordination_context("prototype", &id(), "request-1").unwrap();
    let digest = layout::checksum(b"request-1");
    assert_eq!(
        context.object_key,
        format!("s3search-coordination/v1/prototype/tenant/requests/index/{digest}")
    );
    assert!(layout::valid_coordination_context(
        &id(),
        &context.object_key
    ));
    for key in [
        "s3search-coordination/v1/prototype/other/requests/index/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "s3search-coordination/v1/prototype/tenant/requests/index/not-a-digest",
        "s3search-coordination/v1/prototype/tenant/requests/index/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "s3search-coordination/v1/prototype/tenant/requests/index",
    ] {
        assert!(!layout::valid_coordination_context(&id(), key), "{key}");
    }
}

#[test]
fn slot_paths_exactly_bound_retirement_scope() {
    let slot = layout::slot_key(&id(), 2).unwrap();
    assert_eq!(layout::slot_ordinal(&id(), &slot).unwrap(), 2);
    assert!(layout::scoped_retirement_path(&id(), &object_reference(slot)).is_ok());
    for key in [
        "v1/tenants/tenant/indexes/index/wal/slots/2",
        "v1/tenants/tenant/indexes/index/wal/slots/00000000000000000002/more",
        "v1/tenants/tenant/indexes/index/wal/slots/00000000000000000000",
    ] {
        assert!(layout::scoped_retirement_path(&id(), &object_reference(key.into())).is_err());
    }

    let cut = cut_identity();
    assert!(layout::scoped_retirement_path(&id(), &cut.object).is_ok());
    let mut bad_cut = cut;
    bad_cut.object.sha256 = "not-a-digest".into();
    assert!(layout::scoped_retirement_path(&id(), &bad_cut.object).is_err());
}

#[test]
fn slot_and_request_decoders_reject_unknown_fields() {
    let slot = data_record();
    let key = layout::slot_key(&id(), 2).unwrap();
    let mut value = serde_json::to_value(&slot).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("extra".into(), serde_json::json!(true));
    assert!(decode_slot(&serde_json::to_vec(&value).unwrap(), &id(), &schema(), &key).is_err());

    let mut value = serde_json::to_value(request()).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("extra".into(), serde_json::json!(true));
    assert!(
        decode_request(
            &serde_json::to_vec(&value).unwrap(),
            "prototype",
            &id(),
            &schema(),
            &request_key("prototype", &request()),
        )
        .is_err()
    );

    let mut plan = serde_json::to_value(request()).unwrap();
    plan["decision"]["plan"]["extra"] = serde_json::json!(true);
    assert!(
        decode_request(
            &serde_json::to_vec(&plan).unwrap(),
            "prototype",
            &id(),
            &schema(),
            &request_key("prototype", &request()),
        )
        .is_err()
    );
}

#[test]
fn request_decoding_rejects_wrong_digest_path_and_too_large_payload() {
    let planned = request();
    let encoded = encode_request(&planned, &id(), &schema()).unwrap();
    let key = request_key("prototype", &planned);
    let prefix = key.strip_suffix(&layout::checksum(b"request-1")).unwrap();
    let wrong_digest_key = format!("{prefix}{}", "0".repeat(64));
    assert!(layout::valid_coordination_context(&id(), &wrong_digest_key));
    assert!(matches!(
        decode_request(&encoded, "prototype", &id(), &schema(), &wrong_digest_key),
        Err(SlotError::Unauthorized)
    ));
    let different_id = IndexId {
        tenant: "other".into(),
        ..id()
    };
    let other_key = layout::request_coordination_context("prototype", &different_id, "request-1")
        .unwrap()
        .object_key;
    assert!(matches!(
        decode_request(&encoded, "prototype", &id(), &schema(), &other_key),
        Err(SlotError::Unauthorized)
    ));
    let oversized = vec![0; MAX_REQUEST_RECORD_BYTES + 1];
    assert!(matches!(
        decode_request(&oversized, "prototype", &id(), &schema(), &key),
        Err(SlotError::Codec(FormatError::Capacity(_)))
    ));
    for length in 0..encoded.len() {
        assert!(
            decode_request(&encoded[..length], "prototype", &id(), &schema(), &key).is_err(),
            "prefix length {length}"
        );
    }
}

#[test]
fn frontier_requires_exact_origin_or_a_nearest_fence_attempt() {
    let mut no_attempt = make_fence();
    no_attempt.predecessor_frontier.nearest_attempt_id = None;
    assert!(
        encode_slot(&SlotRecord::Fence(no_attempt), &id(), &schema()).is_err(),
        "a nonzero nearest-fence epoch must retain its attempt identity"
    );

    let mut origin = make_fence();
    origin.header.slot = 1;
    origin.header.epoch = 1;
    origin.predecessor_frontier.last_sealed_slot = 0;
    origin.predecessor_frontier.nearest_fence_epoch = 0;
    origin.predecessor_frontier.nearest_attempt_id = None;
    assert!(encode_slot(&SlotRecord::Fence(origin.clone()), &id(), &schema()).is_ok());
    assert_eq!(
        decode_slot(
            &encode_slot(&SlotRecord::Fence(origin.clone()), &id(), &schema()).unwrap(),
            &id(),
            &schema(),
            &layout::slot_key(&id(), 1).unwrap(),
        )
        .unwrap(),
        SlotRecord::Fence(origin.clone())
    );
    let mut missing_attempt = serde_json::to_value(SlotRecord::Fence(origin.clone())).unwrap();
    missing_attempt["record"]["predecessor_frontier"]
        .as_object_mut()
        .unwrap()
        .remove("nearest_attempt_id");
    assert!(matches!(
        decode_slot(
            &serde_json::to_vec(&missing_attempt).unwrap(),
            &id(),
            &schema(),
            &layout::slot_key(&id(), 1).unwrap()
        ),
        Err(SlotError::Codec(FormatError::Corrupt(_)))
    ));
    origin.predecessor_frontier.nearest_attempt_id = Some(PRIOR_ATTEMPT.into());
    assert!(encode_slot(&SlotRecord::Fence(origin), &id(), &schema()).is_err());
    let mut non_integrated = make_fence();
    non_integrated.predecessor_frontier.last_sealed_slot = 1;
    non_integrated.predecessor_frontier.nearest_fence_epoch = 0;
    non_integrated.predecessor_frontier.nearest_attempt_id = None;
    assert!(encode_slot(&SlotRecord::Fence(non_integrated), &id(), &schema()).is_err());
}

#[test]
fn slot_and_request_decoders_handle_arbitrary_input_without_panicking() {
    let key = layout::slot_key(&id(), 2).unwrap();
    let request = request();
    let request_key = request_key("prototype", &request);
    let mut state = 0x3ad6c11eef49f1u64;
    let alphabet = [
        0, b' ', b'"', b',', b':', b'[', b']', b'{', b'}', b'a', 0x80, 0xff,
    ];
    for length in 0..512usize {
        let mut payload = Vec::with_capacity(length);
        for _ in 0..length {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            payload.push(alphabet[state as usize % alphabet.len()]);
        }
        assert!(std::panic::catch_unwind(|| decode_slot(&payload, &id(), &schema(), &key)).is_ok());
        assert!(
            std::panic::catch_unwind(|| {
                decode_request(&payload, "prototype", &id(), &schema(), &request_key)
            })
            .is_ok()
        );
    }
}

#[test]
fn json_serialization_errors_retain_typed_sources() {
    let json = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let error = SlotError::from(json);
    assert!(matches!(&error, SlotError::Codec(FormatError::Json(_))));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn request_and_fence_validation_require_supported_schemas() {
    for (name, invalid_schema) in [
        (
            "unsupported version",
            IndexSchema {
                version: FORMAT_VERSION + 1,
                ..schema()
            },
        ),
        (
            "zero dimension",
            IndexSchema {
                dimension: 0,
                ..schema()
            },
        ),
        (
            "excessive dimension",
            IndexSchema {
                dimension: s3v_format::MAX_DIMENSION + 1,
                ..schema()
            },
        ),
    ] {
        let record = requesting_plan_for(invalid_schema.version);
        assert!(
            validate_request(&record, &id(), &invalid_schema).is_err(),
            "{name}"
        );
        for record in [SlotRecord::Data(data()), SlotRecord::Fence(make_fence())] {
            assert!(
                encode_slot(&record, &id(), &invalid_schema).is_err(),
                "{name}"
            );
        }
    }
}

fn requesting_plan_for(schema_version: u32) -> s3v_proto::RequestRecord {
    let mut record = request();
    match &mut record.decision {
        RequestDecision::Planned { plan }
        | RequestDecision::Committing { plan, .. }
        | RequestDecision::Committed { plan, .. } => plan.schema_version = schema_version,
    }
    record
}

#[test]
fn origin_frontier_requires_the_first_logical_sequence() {
    let origin = SlotFence {
        header: header(1, 1, SlotKind::Fence),
        predecessor_frontier: SlotFrontier {
            cut_id: CUT.into(),
            last_sealed_slot: 0,
            next_sequence: 1,
            nearest_fence_epoch: 0,
            nearest_attempt_id: None,
            compaction_generation: 0,
        },
    };
    let encoded = encode_slot(&SlotRecord::Fence(origin.clone()), &id(), &schema()).unwrap();
    assert_eq!(
        decode_slot(
            &encoded,
            &id(),
            &schema(),
            &layout::slot_key(&id(), 1).unwrap()
        )
        .unwrap(),
        SlotRecord::Fence(origin.clone())
    );
    let mut invalid = origin;
    invalid.predecessor_frontier.next_sequence = 2;
    assert!(encode_slot(&SlotRecord::Fence(invalid), &id(), &schema()).is_err());
}

#[test]
fn successor_fence_cannot_reuse_the_predecessor_attempt() {
    let mut fence = make_fence();
    assert!(fence.predecessor_frontier.nearest_fence_epoch < fence.header.epoch);
    fence.predecessor_frontier.nearest_attempt_id = Some(fence.header.attempt_id.clone());
    assert!(encode_slot(&SlotRecord::Fence(fence), &id(), &schema()).is_err());
}
