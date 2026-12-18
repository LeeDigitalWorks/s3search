use super::*;
use object_store::ObjectStoreExt;
use sha2::{Digest, Sha256};

#[test]
fn cross_visit_membership_proofs_bind_identity_and_share_one_eviction_limit() {
    let schema = SlotRuntime::control_schema();
    let plan = SlotPlan {
        header: SlotHeader {
            slot_format_version: SLOT_FORMAT_VERSION,
            index: IndexId {
                tenant: "a".into(),
                index: "i".into(),
            },
            slot: 1,
            kind: SlotKind::Data,
            epoch: 1,
            owner: "o".into(),
            attempt_id: "a".into(),
        },
        schema_version: schema.version,
        request_id: "r".into(),
        batch_digest: "d".into(),
        token: CommitToken {
            first_sequence: 1,
            last_sequence: 1,
        },
    };
    let slot = ObjectRef {
        key: "slot".into(),
        sha256: "a".repeat(64),
        bytes: 1,
    };
    let cut = SlotCutIdentity {
        cut_id: "cut".into(),
        terminal_slot: 1,
        compaction_generation: 1,
        object: ObjectRef {
            key: "cut".into(),
            ..slot.clone()
        },
    };
    let cache = CompactionProofs::default();
    cache.verified(1, &schema, &plan, &slot, &cut);
    let mut other = plan.clone();
    other.header.index.tenant = "b".into();
    assert_eq!(cache.verified_visit(&schema, &other, &slot, &cut), None);
    cache.verified(2, &schema, &other, &slot, &cut);
    assert_eq!(cache.verified_visit(&schema, &plan, &slot, &cut), Some(1));
    assert_eq!(cache.verified_visit(&schema, &other, &slot, &cut), Some(2));
    let mut changed = plan.clone();
    changed.header.epoch += 1;
    assert_eq!(cache.verified_visit(&schema, &changed, &slot, &cut), None);
    assert_eq!(
        cache.verified_visit(
            &IndexSchema {
                dimension: schema.dimension + 1,
                ..schema.clone()
            },
            &plan,
            &slot,
            &cut
        ),
        None
    );
    assert_eq!(
        cache.verified_visit(
            &schema,
            &plan,
            &ObjectRef {
                bytes: 2,
                ..slot.clone()
            },
            &cut
        ),
        None
    );
    assert_eq!(
        cache.verified_visit(
            &schema,
            &plan,
            &slot,
            &SlotCutIdentity {
                compaction_generation: 2,
                ..cut.clone()
            }
        ),
        None
    );
    for seq in 2..=MAX_CUT_MEMBERS as u64 {
        changed.token = CommitToken {
            first_sequence: seq,
            last_sequence: seq,
        };
        cache.verified(3, &schema, &changed, &slot, &cut);
    }
    assert_eq!(cache.verified_visit(&schema, &plan, &slot, &cut), None);
    assert_eq!(cache.verified_visit(&schema, &other, &slot, &cut), Some(2));
    let entries = cache.entries.lock().unwrap();
    assert_eq!(entries.by_slot.len(), MAX_CUT_MEMBERS);
    assert_eq!(entries.insertion_order.len(), MAX_CUT_MEMBERS);
}

async fn seed_interrupted_discovery(runtime: &SlotRuntime, id: &IndexId) {
    // Model a bounded, interrupted discovery with actual selected source
    // references. It is runtime state only and grants no new publication.
    let loaded = runtime.load(id).await.unwrap();
    let publisher = match &loaded.selected.control.allocation {
        SlotAllocation::Allocated { writer } => writer.clone(),
        _ => panic!("claim must allocate private execution"),
    };
    let base = CutBase {
        identity: loaded.selected.control.sealed_cut.clone(),
        frontier: loaded.selected.frontier.clone(),
    };
    runtime.discoveries.lock().await.insert(
        id.clone(),
        DiscoveryCursor {
            control_bytes: loaded.selected.bytes().unwrap().clone(),
            publisher,
            admission: base.clone(),
            base,
            compaction_generation: loaded.selected.control.sealed_cut.compaction_generation,
            purpose: ObservationPurpose::Claim,
            members: control::cut_members(&loaded.selected.cut).to_vec(),
            next_slot: loaded.selected.next_slot,
            next_sequence: loaded.selected.frontier.next_sequence,
            own_fence: false,
            incoming: false,
        },
    );
}

async fn synthetic_recovery_projection(
    runtime: &SlotRuntime,
    id: &IndexId,
) -> SlotRecoveryProjection {
    let loaded = runtime.load(id).await.unwrap();
    let source_root = loaded.selected.control.root.clone().unwrap();
    let point_id = uuid::Uuid::new_v4().to_string();
    let identity = layout::recovery_capture_identity(&point_id, &source_root.root_id).unwrap();
    let context =
        layout::slot_archive_path(id, layout::SlotArchiveKind::RecoveryCapture, &identity).unwrap();
    // This is an archive descriptor used to test Root persistence, not a
    // registered recovery point or evidence accepted by a restore path.
    let payload = loaded.root_bytes.clone().expect("native Root bytes");
    let serialized = payload.len() as u64;
    let archive = runtime
        .immutable(context.object_key, payload)
        .await
        .unwrap();
    let record = SlotRecoveryRecord {
        hold: SlotRecoveryHold {
            point_id: point_id.clone(),
            index: id.clone(),
            captured_cursor: loaded.state.cursor,
            captured_revision: source_root.revision + 1,
            released: false,
            resource_retired: loaded.state.resource_retirement.is_some(),
        },
        source_root,
        archive,
        serialized_capture_bytes: serialized,
    };
    SlotRecoveryProjection {
        projection_version: SLOT_RECOVERY_PROJECTION_VERSION,
        active: BTreeMap::from([(point_id, record)]),
        released_history: None,
        history_entries: 1,
        history_bytes: serialized,
    }
}

#[tokio::test]
async fn append_refresh_identity_precheck_rejects_stale_cut_without_granting_authority() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let mut runtime = SlotRuntime::new(store.clone(), "refresh_identity", None, false).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.ensure_api_writer(&id, "writer").await.unwrap();
    let old_control = runtime.load(&id).await.unwrap();
    let old_candidate = runtime.load(&id).await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "selected".into(),
        mutations: vec![Mutation::Delete { key: "v".into() }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    let ack = runtime
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let selected = runtime.load(&id).await.unwrap();
    assert_eq!(
        selected.selected.control.allocation,
        old_candidate.selected.control.allocation
    );
    assert_ne!(
        selected.selected.control.sealed_cut,
        old_candidate.selected.control.sealed_cut
    );
    let key =
        object_store::path::Path::from(selected.selected.control.sealed_cut.object.key.as_str());
    let body = store.get(&key).await.unwrap().bytes().await.unwrap();
    store.delete(&key).await.unwrap();
    assert!(runtime.refresh_append_base(old_control).await.is_err());
    runtime.append_refresh_identity_precheck = true;
    assert!(
        runtime
            .refresh_append_base(old_candidate)
            .await
            .unwrap()
            .is_none()
    );
    // Returning None cannot authorize a write or an ACK. Even a replay
    // must authenticate the cut that actually selected its durable receipt.
    assert!(
        runtime
            .commit_slot(&id, &writer, &batch, &digest)
            .await
            .is_err()
    );
    store.put(&key, body.into()).await.unwrap();
    assert_eq!(
        runtime
            .commit_slot(&id, &writer, &batch, &digest)
            .await
            .unwrap(),
        ack
    );
    assert_eq!(
        runtime.load(&id).await.unwrap().state.cursor,
        ack.last_sequence
    );
}

#[test]
fn inventory_reader_preserves_standalone_coordination_owners() {
    let runtime = SlotRuntime::new(
        Arc::new(object_store::memory::InMemory::new()),
        "standalone_coordination",
        None,
        false,
    )
    .unwrap();
    let reader = runtime
        .inventory_reader(Arc::new(
            super::super::inventory::InventoryBudget::new_for_test(),
        ))
        .unwrap();
    assert!(Arc::ptr_eq(
        &reader.state.shared_operation_budget(),
        &runtime.state.shared_operation_budget()
    ));
    assert!(Arc::ptr_eq(
        &reader.claims.state.shared_operation_budget(),
        &runtime.claims.state.shared_operation_budget()
    ));
    assert!(!Arc::ptr_eq(
        &reader.state.shared_operation_budget(),
        &reader.claims.state.shared_operation_budget()
    ));
    assert!(
        reader
            .state
            .conditional_budget()
            .shares_with(&runtime.state.conditional_budget())
    );
    assert!(
        reader
            .claims
            .state
            .conditional_budget()
            .shares_with(&runtime.claims.state.conditional_budget())
    );
    assert!(
        !reader
            .state
            .conditional_budget()
            .shares_with(&reader.claims.state.conditional_budget())
    );
}

#[test]
fn inventory_reader_shares_injected_coordination_owner() {
    let operations = Arc::new(tokio::sync::Semaphore::new(64));
    let runtime = SlotRuntime::new(
        Arc::new(object_store::memory::InMemory::new()),
        "shared_coordination",
        None,
        false,
    )
    .unwrap()
    .with_shared_operations(operations.clone());
    let reader = runtime
        .inventory_reader(Arc::new(
            super::super::inventory::InventoryBudget::new_for_test(),
        ))
        .unwrap();
    for budget in [
        reader.state.shared_operation_budget(),
        reader.claims.state.shared_operation_budget(),
    ] {
        assert!(Arc::ptr_eq(&budget, &operations));
    }
}

#[derive(Default)]
struct ConditionalObservations(
    std::sync::Mutex<
        Vec<(
            s3v_objstore::ConditionalOperation,
            s3v_objstore::ConditionalAdmissionRejection,
        )>,
    >,
);

impl s3v_objstore::ConditionalOperationObserver for ConditionalObservations {
    fn observe_conditional_admission_rejection(
        &self,
        operation: s3v_objstore::ConditionalOperation,
        reason: s3v_objstore::ConditionalAdmissionRejection,
    ) {
        self.0.lock().unwrap().push((operation, reason));
    }
}

#[derive(Default)]
struct RejectedProvider {
    calls: std::sync::atomic::AtomicUsize,
}

impl RejectedProvider {
    fn unexpected(&self) -> object_store::Error {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        object_store::Error::Generic {
            store: "conditional inventory probe",
            source: std::io::Error::other("expected rejection before provider access").into(),
        }
    }
}

impl std::fmt::Debug for RejectedProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("conditional inventory probe")
    }
}

impl std::fmt::Display for RejectedProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("conditional inventory probe")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RejectedProvider {
    async fn put_opts(
        &self,
        _location: &object_store::path::Path,
        _payload: object_store::PutPayload,
        _options: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        Err(self.unexpected())
    }

    async fn put_multipart_opts(
        &self,
        _location: &object_store::path::Path,
        _options: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        Err(self.unexpected())
    }

    async fn get_opts(
        &self,
        _location: &object_store::path::Path,
        _options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        Err(self.unexpected())
    }

    fn delete_stream(
        &self,
        _locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        futures::stream::iter([Err(self.unexpected())]).boxed()
    }

    fn list(
        &self,
        _prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        futures::stream::iter([Err(self.unexpected())]).boxed()
    }

    async fn list_with_delimiter(
        &self,
        _prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        Err(self.unexpected())
    }

    async fn copy_opts(
        &self,
        _from: &object_store::path::Path,
        _to: &object_store::path::Path,
        _options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        Err(self.unexpected())
    }
}

#[tokio::test]
async fn inventory_reader_preserves_distinct_full_budgets_and_their_rejections() {
    use s3v_objstore::{ConditionalAdmissionRejection, ConditionalOperation};

    let backend = Arc::new(RejectedProvider::default());
    let control = s3v_objstore::ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(1),
    ));
    let claims = s3v_objstore::ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(1),
    ));
    let control_events = Arc::new(ConditionalObservations::default());
    let claim_events = Arc::new(ConditionalObservations::default());
    control.attach_observer(&control_events);
    claims.attach_observer(&claim_events);
    let mut runtime = SlotRuntime::new(backend.clone(), "full_inventory_budgets", None, false)
        .unwrap()
        .with_shared_conditional_budget(&control);
    runtime.claims.state = runtime.claims.state.with_shared_conditional_budget(&claims);
    let reader = runtime
        .inventory_reader(Arc::new(
            super::super::inventory::InventoryBudget::new_for_test(),
        ))
        .unwrap();
    for (fork, parent) in [
        (&reader.state, &runtime.state),
        (&reader.claims.state, &runtime.claims.state),
    ] {
        assert!(
            fork.conditional_budget()
                .shares_with(&parent.conditional_budget())
        );
    }
    assert!(
        !reader
            .state
            .conditional_budget()
            .shares_with(&reader.claims.state.conditional_budget())
    );
    let _control_permit = control.operations().try_acquire().unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let error = reader
        .state
        .read(&id, "head")
        .await
        .map(|result| result.map(|versioned| versioned.bytes))
        .unwrap_err();
    assert!(matches!(
        error,
        s3v_objstore::Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(
        *control_events.0.lock().unwrap(),
        [(
            ConditionalOperation::Read,
            ConditionalAdmissionRejection::Capacity
        )]
    );
    assert!(claim_events.0.lock().unwrap().is_empty());
    drop(_control_permit);
    let _claim_permit = claims.operations().try_acquire().unwrap();
    let error = reader
        .claims
        .state
        .read(&id, "head")
        .await
        .map(|result| result.map(|versioned| versioned.bytes))
        .unwrap_err();
    assert!(matches!(
        error,
        s3v_objstore::Error::Capacity(message) if message == "object coordination operations"
    ));
    assert_eq!(
        *claim_events.0.lock().unwrap(),
        [(
            ConditionalOperation::Read,
            ConditionalAdmissionRejection::Capacity
        )]
    );
    assert_eq!(control_events.0.lock().unwrap().len(), 1);
    assert_eq!(backend.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn prompt_grace_batches_durable_tickets_after_stale_cas_and_cleaner_restart() {
    struct TestClock(std::sync::atomic::AtomicU64);
    impl Clock for TestClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }
    async fn retire_one(
        metadata: &crate::ObjectMetadata,
        id: &IndexId,
        writer: &WriterToken,
        generation: u64,
    ) -> String {
        let request_id = format!("row-{generation}");
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: 1,
            request_id: request_id.clone(),
            mutations: vec![Mutation::Delete { key: request_id }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        assert_eq!(
            metadata
                .commit_slot(id, writer, &batch, &digest)
                .await
                .unwrap()
                .last_sequence,
            generation
        );
        metadata
            .publish_manifest(PublishManifestRequest {
                id,
                writer,
                expected_generation: generation - 1,
                manifest: &ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation,
                    indexed_through: generation,
                    object: ObjectRef {
                        key: format!(
                            "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                            id.tenant,
                            id.index,
                            uuid::Uuid::new_v4()
                        ),
                        sha256: "a".repeat(64),
                        bytes: 32,
                    },
                },
            })
            .await
            .unwrap();
        let ticket = uuid::Uuid::new_v4().to_string();
        assert_eq!(
            metadata
                .compact_current(id, &ticket)
                .await
                .unwrap()
                .objects
                .len(),
            1
        );
        ticket
    }

    let backend = Arc::new(object_store::memory::InMemory::new());
    let clock = Arc::new(TestClock(std::sync::atomic::AtomicU64::new(1000)));
    let open = |enabled| {
        crate::ObjectMetadata::new(backend.clone(), "prompt_grace", None)
            .unwrap()
            .with_clock(clock.clone())
            .with_prompt_retirement_grace(enabled)
    };
    let metadata = open(true);
    let id = IndexId {
        tenant: "tenant".into(),
        index: "grace".into(),
    };
    metadata
        .create_index(&id, &SlotRuntime::control_schema())
        .await
        .unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let first = retire_one(&metadata, &id, &writer, 1).await;
    let mut cleaning = Box::pin(metadata.await_retirement_grace(&id, &first));
    assert!(
        tokio::time::timeout(Duration::from_millis(2), cleaning.as_mut())
            .await
            .is_err()
    );
    let first_deadline = 1000 + RECLAIM_GRACE_MS;
    assert_eq!(
        metadata
            .slots
            .load(&id)
            .await
            .unwrap()
            .state
            .retirement_grace(&id, &first)
            .unwrap(),
        first_deadline
    );

    clock.0.store(2000, Ordering::SeqCst);
    let second = retire_one(&metadata, &id, &writer, 2).await;
    let stale = metadata.slots.load(&id).await.unwrap();
    let third = retire_one(&metadata, &id, &writer, 3).await;
    let winner = metadata.slots.load(&id).await.unwrap();
    metadata
        .slots
        .stamp_selected_retirement_grace(&stale)
        .await
        .unwrap();
    open(false).compaction_planning_view(&id).await.unwrap();
    let unchanged = metadata.slots.load(&id).await.unwrap();
    assert_eq!(unchanged.selected.control, winner.selected.control);
    for ticket in [&second, &third] {
        assert_eq!(
            unchanged.state.retirement_grace(&id, ticket).unwrap(),
            u64::MAX
        );
    }
    clock.0.store(3000, Ordering::SeqCst);
    open(true).compaction_planning_view(&id).await.unwrap();
    drop(cleaning);
    let replacement = open(true);
    let stamped = replacement.slots.load(&id).await.unwrap();
    assert_eq!(
        stamped.selected.control.revision,
        winner.selected.control.revision + 1
    );
    assert_eq!(
        stamped.state.retirement_grace(&id, &first).unwrap(),
        first_deadline
    );
    for ticket in [&second, &third] {
        assert_eq!(
            stamped.state.retirement_grace(&id, ticket).unwrap(),
            3000 + RECLAIM_GRACE_MS
        );
        assert_eq!(stamped.state.tickets[ticket].ticket.next_object, 0);
    }
    assert!(matches!(
        replacement
            .capture_slot_recovery(&id, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(CommitError::RecoveryProtected)
    ));
    // Model a quiesced object-store copy, including the selected control
    // and immutable roots. New provider versions cannot renew the deadlines.
    let copy = Arc::new(object_store::memory::InMemory::new());
    let mut objects = backend.list(None);
    while let Some(object) = objects.try_next().await.unwrap() {
        let bytes = backend
            .get(&object.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        copy.put(&object.location, bytes.into()).await.unwrap();
    }
    let restored = crate::ObjectMetadata::new(copy, "prompt_grace", None)
        .unwrap()
        .with_clock(clock.clone())
        .with_prompt_retirement_grace(true);
    let restored_view = restored.compaction_planning_view(&id).await.unwrap();
    assert_eq!(restored_view.pending_tickets.len(), 3);
    let restored_root = restored.slots.load(&id).await.unwrap();
    assert_eq!(restored_root.selected.control, stamped.selected.control);
    for ticket in [&first, &second, &third] {
        assert_eq!(
            restored_root.state.retirement_grace(&id, ticket).unwrap(),
            stamped.state.retirement_grace(&id, ticket).unwrap()
        );
    }
    clock.0.store(first_deadline, Ordering::SeqCst);
    assert_eq!(
        replacement
            .await_retirement_grace(&id, &first)
            .await
            .unwrap(),
        first_deadline
    );
    replacement.compaction_planning_view(&id).await.unwrap();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(1),
            replacement.await_retirement_grace(&id, &third)
        )
        .await
        .is_err()
    );
    assert_eq!(
        replacement.slots.load(&id).await.unwrap().selected.control,
        stamped.selected.control
    );
    clock.0.store(3000 + RECLAIM_GRACE_MS, Ordering::SeqCst);
    assert_eq!(
        replacement
            .await_retirement_grace(&id, &third)
            .await
            .unwrap(),
        3000 + RECLAIM_GRACE_MS
    );
}

#[tokio::test]
async fn legacy_ticket_grace_initializes_once_without_renewal() {
    struct GraceClock(std::sync::atomic::AtomicU64);
    impl crate::Clock for GraceClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(self.0.load(std::sync::atomic::Ordering::SeqCst))
        }
    }
    let backend = Arc::new(object_store::memory::InMemory::new());
    let clock = Arc::new(GraceClock(std::sync::atomic::AtomicU64::new(5_000)));
    let metadata = crate::ObjectMetadata::new(backend.clone(), "legacy_grace_initialization", None)
        .unwrap()
        .with_clock(clock.clone());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "legacy_grace".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: 1,
        request_id: "one".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "one".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    metadata
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    metadata.retire_resource(&id).await.unwrap();
    let expected_revision = metadata.retired_lifecycle_view(&id).await.unwrap().revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();
    metadata
        .retire_closed_wal(&id, &ticket_id, expected_revision)
        .await
        .unwrap();

    let runtime = &metadata.slots;
    let mut legacy = runtime.load(&id).await.unwrap();
    legacy
        .state
        .tickets
        .get_mut(&ticket_id)
        .unwrap()
        .not_before_ms = 0;
    // One control transition creates the legacy-zero artifact and one stamps
    // it. Neither is a new logical write or a lease-epoch increment.
    let revision = legacy.selected.control.revision + 2;
    let legacy_state = legacy.state.clone();
    assert!(
        runtime
            .publish(&legacy, legacy_state, None, ())
            .await
            .unwrap()
            .is_some()
    );
    let deadline = metadata.retirement_grace(&id, &ticket_id).await.unwrap();
    assert_eq!(deadline, 5_000 + s3v_proto::RECLAIM_GRACE_MS);
    assert_eq!(
        runtime.load(&id).await.unwrap().selected.control.revision,
        revision,
        "legacy grace initialization must be one conditional Root transition"
    );
    assert_eq!(
        metadata.retirement_grace(&id, &ticket_id).await.unwrap(),
        deadline
    );
    assert_eq!(
        runtime.load(&id).await.unwrap().selected.control.revision,
        revision,
        "reconciliation of an initialized ticket cannot renew or advance it"
    );

    let loaded = runtime.load(&id).await.unwrap();
    let body = runtime
        .blobs
        .get(&loaded.selected.control.root.as_ref().unwrap().object)
        .await
        .unwrap();
    let mut old_wire: serde_json::Value = serde_json::from_slice(&body).unwrap();
    old_wire["tickets"][&ticket_id]
        .as_object_mut()
        .unwrap()
        .remove("not_before_ms");
    let old_root: SlotRoot = serde_json::from_value(old_wire).unwrap();
    let (state, _) = old_root
        .decode(
            &id,
            loaded.selected.control.root.as_ref().unwrap(),
            &loaded.selected.control.sealed_cut,
            runtime.encryption_required,
        )
        .unwrap();
    assert_eq!(state.retirement_grace(&id, &ticket_id).unwrap(), 0);
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct OlderTicket {
        #[serde(rename = "fingerprint")]
        _fingerprint: String,
        #[serde(rename = "ticket")]
        _ticket: RetirementTicket,
    }
    let current: SlotRoot = serde_json::from_slice(&body).unwrap();
    assert!(
        serde_json::from_value::<OlderTicket>(
            serde_json::to_value(&current.tickets[&ticket_id]).unwrap()
        )
        .is_err(),
        "an older reader that drops the new deadline must not accept the ticket"
    );

    clock.0.store(deadline, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        metadata
            .await_retirement_grace(&id, &ticket_id)
            .await
            .unwrap(),
        deadline
    );
    assert_eq!(
        runtime.load(&id).await.unwrap().selected.control.revision,
        revision
    );
}

#[tokio::test]
async fn oversized_root_reports_field_wire_bytes_without_object_identities() {
    let id = IndexId {
        tenant: "private-tenant".into(),
        index: "private-index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = crate::ObjectMetadata::new(backend, "root_size", None).unwrap();
    metadata.create_index(&id, &schema).await.unwrap();
    let loaded = metadata.slots.load(&id).await.unwrap();
    let mut root = SlotRoot::from_state(&id, loaded.state);
    for i in 0..6_000 {
        let key = format!("private-object-prefix/escaped-\"-雪/{i}");
        root.retired_objects.insert(
            key.clone(),
            ObjectRef {
                key,
                sha256: "a".repeat(64),
                bytes: 900,
            },
        );
    }
    let encoded = serde_json::to_vec(&root).unwrap();
    assert!(encoded.len() > MAX_BATCH_BYTES);
    let report = root.size_breakdown(&encoded).unwrap();
    let fields = report["fields"].as_object().unwrap();
    let expected: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
    let expected = expected.as_object().unwrap();
    assert_eq!(fields.len(), expected.len());
    let mut total = 2 + expected.len() - 1; // object braces and commas
    for (name, value) in expected {
        let bytes = serde_json::to_vec(value).unwrap().len();
        assert_eq!(fields[name]["bytes"], bytes);
        total += serde_json::to_vec(name).unwrap().len() + 1;
    }
    assert_eq!(report["framing_bytes"], total);
    let sum: u64 = fields.values().map(|v| v["bytes"].as_u64().unwrap()).sum();
    assert_eq!(sum + total as u64, encoded.len() as u64);
    assert_eq!(report["bytes"], encoded.len());
    assert_eq!(fields["retired_objects"]["records"], 6_000);
    assert_eq!(fields["manifest"]["records"], 0);
    assert!(!report.to_string().contains("private-"));
    assert!(!report.to_string().contains(&"a".repeat(64)));
    assert!(report.to_string().len() < 2048);
}

#[tokio::test]
async fn recovery_projection_survives_all_root_publications_and_old_reader_rejection() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = crate::ObjectMetadata::new(backend, "recovery_projection", None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "initial").await.unwrap();
    let runtime = &metadata.slots;
    let mut initial = runtime.load(&id).await.unwrap();
    let original_bytes = initial.root_bytes.clone().unwrap();
    let original = SlotRoot::from_state(&id, initial.state.clone());
    assert_eq!(
        &serde_json::to_vec(&original).unwrap(),
        original_bytes.as_ref()
    );
    let projection = synthetic_recovery_projection(runtime, &id).await;
    initial.recovery = Some(projection.clone());
    let state = initial.state.clone();
    assert!(
        runtime
            .publish(&initial, state, None, ())
            .await
            .unwrap()
            .is_some()
    );

    let mut loaded = runtime.load(&id).await.unwrap();
    assert_eq!(loaded.recovery, Some(projection.clone()));
    let before_cut = loaded.selected.control.sealed_cut.clone();
    metadata.claim_writer(&id, "successor").await.unwrap();
    loaded = runtime.load(&id).await.unwrap();
    assert_eq!(loaded.recovery, Some(projection));
    assert_ne!(loaded.selected.control.sealed_cut, before_cut);
    assert!(loaded.recovery.is_some());

    let identity = loaded.selected.control.root.clone().unwrap();
    let body = runtime.blobs.get(&identity.object).await.unwrap();
    let mut older_fields: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        older_fields["format"],
        serde_json::json!(RECOVERY_ROOT_FORMAT)
    );
    // Simulate the old decoder ignoring a field it did not know. Its format
    // check must still reject, rather than publish a successor without holds.
    older_fields.as_object_mut().unwrap().remove("recovery");
    let legacy: SlotRoot = serde_json::from_value(older_fields).unwrap();
    assert!(matches!(
        legacy.decode(
            &id,
            &identity,
            &loaded.selected.control.sealed_cut,
            runtime.encryption_required
        ),
        Err(CommitError::Corrupt(_))
    ));
}

#[test]
fn recovery_page_frames_reject_truncation_and_identity_mismatches() {
    fn frame(payload: &[u8], ordinal: u32) -> Vec<u8> {
        let mut bytes = Vec::from(&b"S3SRCP01"[..]);
        bytes.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&ordinal.to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    assert_eq!(
        SlotRuntime::decode_recovery_page(&frame(&[], 1), 1, 0).unwrap(),
        &[] as &[u8]
    );
    assert_eq!(
        SlotRuntime::decode_recovery_page(&frame(&[7], 1), 1, 1).unwrap(),
        &[7]
    );
    let mut partial = frame(&[1, 2, 3, 4, 5, 6, 7, 8], 1);
    partial.truncate(20);
    let mut ten_bytes_with_eight_claimed = Vec::from(&b"S3SRCP01"[..]);
    ten_bytes_with_eight_claimed.extend_from_slice(&8u32.to_be_bytes());
    ten_bytes_with_eight_claimed.truncate(10);
    let mut excessive = frame(&[], 1);
    excessive[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
    let mut magic = frame(&[1], 1);
    magic[0] ^= 1;
    for body in [
        Vec::new(),
        partial,
        ten_bytes_with_eight_claimed,
        excessive,
        magic,
    ] {
        assert!(matches!(
            SlotRuntime::decode_recovery_page(&body, 1, body.len().saturating_sub(16) as u64),
            Err(CommitError::Corrupt(_))
        ));
    }
    assert!(matches!(
        SlotRuntime::decode_recovery_page(&frame(&[1], 2), 1, 1),
        Err(CommitError::Corrupt(_))
    ));
    assert!(matches!(
        SlotRuntime::decode_recovery_page(&frame(&[1], 1), 1, 2),
        Err(CommitError::Corrupt(_))
    ));
    assert!(matches!(
        SlotRuntime::decode_recovery_page(&frame(&[], 1), u32::MAX as usize, 0),
        Err(CommitError::Corrupt(_))
    ));
}

#[tokio::test]
async fn recovery_capture_round_trip_is_exact_after_publication_reopen_and_retry() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "recovery_capture_round_trip";
    let metadata = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "initial").await.unwrap();
    let runtime = &metadata.slots;
    let before = runtime.load(&id).await.unwrap();
    let source_root = before.selected.control.root.clone().unwrap();
    let point = uuid::Uuid::new_v4().to_string();
    let original = metadata.capture_slot_recovery(&id, &point).await.unwrap();
    let encoded = serde_json::to_vec(&original).unwrap();
    let archive_encoded =
        serde_json::to_vec(&SlotRecoveryArchive::new(&original).unwrap()).unwrap();
    assert!(!original.hold.released);
    assert!(!original.hold.resource_retired);
    assert_eq!(original.source.lifecycle.revision, source_root.revision);
    assert_eq!(original.snapshot.revision, source_root.revision + 1);
    assert_eq!(original.hold.captured_revision, original.snapshot.revision);
    assert_eq!(
        original.hold.captured_cursor,
        original.snapshot.current.cursor
    );

    let captured = runtime.load(&id).await.unwrap();
    assert_eq!(captured.state.revision, source_root.revision + 1);
    let projection = captured.recovery.as_ref().unwrap();
    assert_eq!(projection.history_entries, 1);
    assert_eq!(projection.history_bytes, archive_encoded.len() as u64);
    assert_eq!(
        projection.active[&point].serialized_capture_bytes,
        archive_encoded.len() as u64
    );
    let manifest_bytes = runtime
        .blobs
        .get(&projection.active[&point].archive)
        .await
        .unwrap();
    let manifest: SlotRecoveryCaptureManifest = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest.source_root, source_root);
    assert_eq!(
        manifest.pages.len(),
        archive_encoded
            .len()
            .div_ceil(SLOT_RECOVERY_CAPTURE_PAGE_BYTES)
    );
    assert_eq!(
        manifest
            .pages
            .iter()
            .map(|page| page.serialized_bytes)
            .sum::<u64>(),
        archive_encoded.len() as u64
    );
    assert_eq!(
        serde_json::to_vec(&metadata.read_slot_recovery(&id, &point).await.unwrap()).unwrap(),
        encoded
    );

    // An ordinary cut-changing publication advances the live Root without
    // making the earlier captured Root or its hold current again.
    metadata.claim_writer(&id, "successor").await.unwrap();
    let after_publication = runtime.load(&id).await.unwrap();
    let second_point = uuid::Uuid::new_v4().to_string();
    let second = metadata
        .capture_slot_recovery(&id, &second_point)
        .await
        .unwrap();
    let second_encoded = serde_json::to_vec(&second).unwrap();
    let second_archive_encoded =
        serde_json::to_vec(&SlotRecoveryArchive::new(&second).unwrap()).unwrap();
    let second_source = second.source.control.root.clone().unwrap();
    assert_eq!(
        second.hold.captured_revision,
        after_publication.selected.control.root.unwrap().revision + 1
    );
    assert_eq!(
        second.source.lifecycle.revision + 1,
        second.snapshot.revision
    );

    let reopened = crate::ObjectMetadata::new(backend, namespace, None).unwrap();
    let reread = reopened.read_slot_recovery(&id, &point).await.unwrap();
    assert_eq!(serde_json::to_vec(&reread).unwrap(), encoded);
    let retried = reopened.capture_slot_recovery(&id, &point).await.unwrap();
    assert_eq!(serde_json::to_vec(&retried).unwrap(), encoded);
    let second_reread = reopened
        .read_slot_recovery(&id, &second_point)
        .await
        .unwrap();
    assert_eq!(serde_json::to_vec(&second_reread).unwrap(), second_encoded);
    let loaded = reopened.slots.load(&id).await.unwrap();
    assert_eq!(loaded.state.revision, second_source.revision + 1);
    let projection = loaded.recovery.unwrap();
    assert_eq!(projection.active.len(), 2);
    assert_eq!(projection.history_entries, 2);
    assert_eq!(
        projection.history_bytes,
        (archive_encoded.len() + second_archive_encoded.len()) as u64
    );
}

#[tokio::test]
async fn recovery_replay_rejects_semantically_invalid_archives() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "recovery_malformed_archives";
    let metadata = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "captured-request".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "captured".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    metadata
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let checkpoint = ObjectRef {
        key: format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4()
        ),
        sha256: "a".repeat(64),
        bytes: 32,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: checkpoint,
            },
        })
        .await
        .unwrap();
    let runtime = &metadata.slots;
    for case in [
        "missing_evidence",
        "included_record_missing",
        "wrong_lifecycle",
        "wrong_byte_count",
    ] {
        let point = uuid::Uuid::new_v4().to_string();
        metadata.capture_slot_recovery(&id, &point).await.unwrap();
        let source = metadata.read_slot_recovery(&id, &point).await.unwrap();
        assert!(
            source
                .source
                .requests
                .iter()
                .any(|request| request.record.is_some())
        );
        let mut faulty = source;
        let malformed_point = uuid::Uuid::new_v4().to_string();
        faulty.hold.point_id = malformed_point.clone();
        match case {
            "missing_evidence" => faulty.source.requests.clear(),
            "included_record_missing" => {
                let request = faulty
                    .source
                    .requests
                    .iter_mut()
                    .find(|request| request.record.is_some())
                    .unwrap();
                request.record = None;
                request.cut = None;
            }
            "wrong_lifecycle" => {
                faulty.source.lifecycle.retained_manifests.clear();
                faulty.snapshot.retained_manifests.clear();
            }
            "wrong_byte_count" => {}
            _ => unreachable!(),
        }
        let payload = serde_json::to_vec(&SlotRecoveryArchive::new(&faulty).unwrap()).unwrap();
        let replacement = runtime
            .write_recovery_archive(&faulty, payload)
            .await
            .unwrap();
        let replacement = SlotRecoveryRecord {
            serialized_capture_bytes: if case == "wrong_byte_count" {
                1
            } else {
                replacement.serialized_capture_bytes
            },
            ..replacement
        };
        let mut loaded = runtime.load(&id).await.unwrap();
        let mut projection = loaded.recovery.take().unwrap();
        let prior = projection.active.remove(&point).unwrap();
        projection
            .active
            .insert(malformed_point.clone(), replacement.clone());
        projection.history_bytes = projection.history_bytes - prior.serialized_capture_bytes
            + replacement.serialized_capture_bytes;
        loaded.recovery = Some(projection);
        let state = loaded.state.clone();
        assert!(
            runtime
                .publish(&loaded, state, None, ())
                .await
                .unwrap()
                .is_some()
        );
        let reopened = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
        assert!(
            matches!(
                reopened.read_slot_recovery(&id, &malformed_point).await,
                Err(CommitError::Corrupt(_))
            ),
            "{case}: malformed semantics must not survive cold reconstruction"
        );
    }
}

#[tokio::test]
async fn selected_cut_fences_a_stale_publication() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let open = || crate::ObjectMetadata::new(backend.clone(), "stale_publication", None).unwrap();
    let prior = open();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    prior.create_index(&id, &schema).await.unwrap();
    let successor = open();
    let stale = prior.slots.load(&id).await.unwrap();
    assert_eq!(stale.selected.control.control_version, SLOT_CONTROL_VERSION);
    let mut staged = stale.state.clone();
    staged.revision += 1;
    let writer = successor.claim_writer(&id, "successor").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "successor-write".into(),
        mutations: vec![Mutation::Delete {
            key: "absent".into(),
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    successor
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    assert!(
        prior
            .slots
            .publish(&stale, staged, None, ())
            .await
            .unwrap()
            .is_none()
    );
    let fresh = open();
    assert_eq!(fresh.snapshot(&id).await.unwrap().cursor, 1);
    assert_eq!(
        fresh
            .slots
            .selected(&id)
            .await
            .unwrap()
            .control
            .control_version,
        SLOT_CONTROL_VERSION
    );
}

#[tokio::test]
async fn recovery_capture_fences_a_stale_ticket_candidate() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "recovery_stale_ticket";
    let metadata = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "ticket-contender".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "nonempty-wal".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    metadata
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    metadata.retire_resource(&id).await.unwrap();
    let runtime = &metadata.slots;
    let stale = runtime.load(&id).await.unwrap();
    let mut pending_state = stale.state.clone();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = pending_state
        .retire_closed_wal(&id, &ticket_id, stale.state.revision)
        .unwrap();
    assert!(!ticket.completed);
    let mut candidate_root = SlotRoot::from_state(&id, pending_state.clone());
    candidate_root.with_recovery(&id, None).unwrap();
    let candidate_bytes = serde_json::to_vec(&candidate_root).unwrap();
    let candidate_identity = SlotRootIdentity {
        root_id: identity_uuid(&candidate_bytes),
        revision: pending_state.revision,
        object: ObjectRef {
            key: String::new(),
            sha256: String::new(),
            bytes: 0,
        },
    };
    let candidate_key = layout::slot_root_key(&id, &candidate_identity).unwrap();

    let point = uuid::Uuid::new_v4().to_string();
    let captured = metadata.capture_slot_recovery(&id, &point).await.unwrap();
    let current = runtime.load(&id).await.unwrap();
    assert!(
        runtime
            .publish(&stale, pending_state, None, ticket)
            .await
            .unwrap()
            .is_none(),
        "the exact-old-control CAS must reject the pre-capture deletion ticket"
    );
    let after = runtime.load(&id).await.unwrap();
    assert_eq!(after.state.revision, current.state.revision);
    assert!(!after.state.tickets.contains_key(&ticket_id));
    assert!(after.recovery.as_ref().unwrap().active.contains_key(&point));
    assert_eq!(
        serde_json::to_vec(&metadata.read_slot_recovery(&id, &point).await.unwrap()).unwrap(),
        serde_json::to_vec(&captured).unwrap()
    );
    assert!(matches!(
        metadata.ensure_deletion_allowed(&id).await,
        Err(CommitError::RecoveryProtected)
    ));
    assert!(matches!(
        metadata
            .retire_closed_wal(&id, &ticket_id, after.state.revision)
            .await,
        Err(CommitError::RecoveryProtected)
    ));
    // Losing immutable staging is observable and inventories must not
    // mistake it for publication or silently discard it as unreachable.
    backend
        .get(&object_store::path::Path::from(candidate_key))
        .await
        .unwrap();
}

#[tokio::test]
async fn recovery_release_history_survives_page_rollover_and_reopen() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "recovery_release_history";
    let metadata = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "writer").await.unwrap();
    let runtime = &metadata.slots;
    let mut first_point = String::new();
    let mut first_bytes = 0u64;
    let mut total_bytes = 0u64;
    let mut last_captured_revision = 0u64;
    for ordinal in 0..65u64 {
        let point = uuid::Uuid::new_v4().to_string();
        metadata.capture_slot_recovery(&id, &point).await.unwrap();
        let loaded = runtime.load(&id).await.unwrap();
        let bytes = loaded.recovery.as_ref().unwrap().active[&point].serialized_capture_bytes;
        last_captured_revision = loaded.recovery.as_ref().unwrap().active[&point]
            .hold
            .captured_revision;
        total_bytes += bytes;
        metadata.release_slot_recovery(&id, &point).await.unwrap();
        let loaded = runtime.load(&id).await.unwrap();
        let projection = loaded.recovery.as_ref().unwrap();
        assert!(projection.active.is_empty());
        assert_eq!(projection.history_entries, ordinal + 1);
        assert_eq!(projection.history_bytes, total_bytes);
        if ordinal == 0 {
            first_point = point.clone();
            first_bytes = bytes;
            let control = runtime
                .state
                .read(&id, CONTROL)
                .await
                .unwrap()
                .unwrap()
                .bytes;
            metadata.release_slot_recovery(&id, &point).await.unwrap();
            assert!(matches!(
                metadata.capture_slot_recovery(&id, &point).await,
                Err(CommitError::LeaseExpired)
            ));
            assert_eq!(
                runtime
                    .state
                    .read(&id, CONTROL)
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes,
                control,
                "release retry and released-point recapture must not advance Root"
            );
        }
    }
    let projection = runtime.load(&id).await.unwrap().recovery.unwrap();
    assert_eq!(projection.history_entries, 65);
    let reference = projection.released_history.clone().unwrap();
    let body = runtime.blobs.get(&reference).await.unwrap();
    let latest: SlotRecoveryHistoryPage = serde_json::from_slice(&body).unwrap();
    assert_eq!(latest.released_entries, 65);
    assert_eq!(latest.released_bytes, total_bytes);
    assert_eq!(latest.records.len(), 1);
    assert_eq!(
        latest.records[0].hold.captured_revision,
        last_captured_revision
    );
    let previous = latest.previous.clone().unwrap();
    let key =
        layout::slot_archive_path(&id, layout::SlotArchiveKind::RecoveryHistory, "64").unwrap();
    slot::validate_immutable_reference(&id, &previous, &key.object_key).unwrap();
    let body = runtime.blobs.get(&previous).await.unwrap();
    let older: SlotRecoveryHistoryPage = serde_json::from_slice(&body).unwrap();
    assert_eq!(older.released_entries, 64);
    assert_eq!(
        older.released_bytes,
        total_bytes - latest.records[0].serialized_capture_bytes
    );
    assert!(older.previous.is_none());
    assert_eq!(older.records.len(), SLOT_RECOVERY_HISTORY_PAGE_RECORDS);
    assert!(older.records.iter().all(|record| record.hold.released));

    let replayed = runtime
        .replay_recovery_history(&id, &projection)
        .await
        .unwrap();
    assert_eq!(replayed.released.len(), 65);
    assert_eq!(
        replayed.released[&first_point].serialized_capture_bytes,
        first_bytes
    );
    let reopened = crate::ObjectMetadata::new(backend, namespace, None).unwrap();
    assert!(matches!(
        reopened.read_slot_recovery(&id, &first_point).await,
        Err(CommitError::LeaseExpired)
    ));
    assert!(matches!(
        reopened.capture_slot_recovery(&id, &first_point).await,
        Err(CommitError::LeaseExpired)
    ));
    assert!(matches!(
        reopened
            .read_slot_recovery(&id, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(CommitError::NotFound)
    ));
    assert!(matches!(
        reopened
            .release_slot_recovery(&id, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(CommitError::NotFound)
    ));
}

#[tokio::test]
async fn recovery_release_history_rolls_on_bytes_with_long_scoped_names() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "recovery_history_byte_rollover";
    let metadata = crate::ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = IndexId {
        tenant: "t".repeat(128),
        index: "i".repeat(128),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "writer").await.unwrap();
    let runtime = &metadata.slots;
    let mut points = Vec::new();
    let mut rolled_on_bytes = false;
    for _ in 0..SLOT_RECOVERY_HISTORY_PAGE_RECORDS {
        let point = uuid::Uuid::new_v4().to_string();
        metadata.capture_slot_recovery(&id, &point).await.unwrap();
        metadata.release_slot_recovery(&id, &point).await.unwrap();
        points.push(point);
        let loaded = runtime.load(&id).await.unwrap();
        let history = runtime
            .replay_recovery_history(&id, loaded.recovery.as_ref().unwrap())
            .await
            .unwrap();
        let (_, page) = history.latest.as_ref().unwrap();
        if page.previous.is_some() {
            assert!(
                page.records.len() < SLOT_RECOVERY_HISTORY_PAGE_RECORDS,
                "byte rollover must not depend on filling all 64 entries"
            );
            rolled_on_bytes = true;
            break;
        }
    }
    assert!(
        rolled_on_bytes,
        "maximum legal scoped names must exercise a byte rollover"
    );
    assert!(points.len() < SLOT_RECOVERY_HISTORY_PAGE_RECORDS);
    for _ in 0..2 {
        let point = uuid::Uuid::new_v4().to_string();
        metadata.capture_slot_recovery(&id, &point).await.unwrap();
        assert!(matches!(
            metadata.ensure_deletion_allowed(&id).await,
            Err(CommitError::RecoveryProtected)
        ));
        metadata.release_slot_recovery(&id, &point).await.unwrap();
        points.push(point);
    }
    let loaded = runtime.load(&id).await.unwrap();
    let projection = loaded.recovery.as_ref().unwrap();
    assert_eq!(projection.history_entries, points.len() as u64);
    assert!(projection.active.is_empty());
    let replayed = runtime
        .replay_recovery_history(&id, projection)
        .await
        .unwrap();
    assert_eq!(replayed.released.len(), points.len());
    metadata.ensure_deletion_allowed(&id).await.unwrap();
    for point in points {
        assert!(matches!(
            metadata.capture_slot_recovery(&id, &point).await,
            Err(CommitError::LeaseExpired)
        ));
    }
}

#[tokio::test]
async fn retirement_reclaims_private_runtime_state_without_reopening_writer() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = crate::ObjectMetadata::new(backend.clone(), "runtime_cleanup", None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "writer").await.unwrap();
    let runtime = &metadata.slots;

    seed_interrupted_discovery(runtime, &id).await;
    assert!(runtime.active_attempts.lock().await.contains_key(&id));
    assert_eq!(runtime.discoveries.lock().await.len(), 1);

    let closer = crate::ObjectMetadata::new(backend, "runtime_cleanup", None).unwrap();
    closer.retire_resource(&id).await.unwrap();
    let closed = metadata.retired_lifecycle_view(&id).await.unwrap();
    assert_eq!(closed.current.cursor, 0);
    assert!(!runtime.active_attempts.lock().await.contains_key(&id));
    assert!(!runtime.discoveries.lock().await.contains_key(&id));
    let closed_control = runtime
        .state
        .read(&id, CONTROL)
        .await
        .unwrap()
        .unwrap()
        .bytes;
    assert!(matches!(
        metadata.claim_writer(&id, "writer").await,
        Err(CommitError::NotFound)
    ));
    assert_eq!(
        runtime
            .state
            .read(&id, CONTROL)
            .await
            .unwrap()
            .unwrap()
            .bytes,
        closed_control
    );

    // Another index's writer validates that idle tenure entries, rather
    // than active guards or surviving private execution, were reclaimed.
    let other = IndexId {
        tenant: id.tenant.clone(),
        index: "other".into(),
    };
    metadata.create_index(&other, &schema).await.unwrap();
    metadata.claim_writer(&other, "writer").await.unwrap();
    assert!(!runtime.tenures.lock().await.contains_key(&id));
    assert!(runtime.active_attempts.lock().await.contains_key(&other));
    let closed = metadata.retired_lifecycle_view(&id).await.unwrap();
    assert_eq!(closed.current.cursor, 0);
}

#[tokio::test]
async fn closed_observation_clears_private_state_when_tenure_is_absent() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata =
        crate::ObjectMetadata::new(backend.clone(), "runtime_closure_cleanup", None).unwrap();
    let closer = crate::ObjectMetadata::new(backend, "runtime_closure_cleanup", None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    metadata.claim_writer(&id, "writer").await.unwrap();
    let runtime = &metadata.slots;
    seed_interrupted_discovery(runtime, &id).await;

    // A different index's claim removes the idle tenure entry, but private
    // execution state must survive until closure is actually observed.
    let other = IndexId {
        tenant: id.tenant.clone(),
        index: "other".into(),
    };
    metadata.create_index(&other, &schema).await.unwrap();
    metadata.claim_writer(&other, "writer").await.unwrap();
    assert!(!runtime.tenures.lock().await.contains_key(&id));
    assert!(runtime.active_attempts.lock().await.contains_key(&id));
    assert!(runtime.discoveries.lock().await.contains_key(&id));

    closer.retire_resource(&id).await.unwrap();
    let observation = metadata.slot_closure(&id).await.unwrap();
    assert!(observation.resource_closed);
    assert!(!runtime.active_attempts.lock().await.contains_key(&id));
    assert!(!runtime.discoveries.lock().await.contains_key(&id));
    assert!(runtime.active_attempts.lock().await.contains_key(&other));

    let closed_control = runtime
        .state
        .read(&id, CONTROL)
        .await
        .unwrap()
        .unwrap()
        .bytes;
    assert!(matches!(
        metadata.claim_writer(&id, "writer").await,
        Err(CommitError::NotFound)
    ));
    assert_eq!(
        runtime
            .state
            .read(&id, CONTROL)
            .await
            .unwrap()
            .unwrap()
            .bytes,
        closed_control
    );
}

#[tokio::test]
async fn overlapping_api_claims_share_one_private_attempt_until_takeover() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let runtime = Arc::new(SlotRuntime::new(store.clone(), "overlap", None, false).unwrap());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();

    // Hold the tenure until all four requests have seen the same cold index.
    let guard = runtime.tenure(&id).await;
    let mut requests = Vec::new();
    for _ in 0..4 {
        let (runtime, id) = (runtime.clone(), id.clone());
        requests.push(tokio::spawn(async move {
            runtime.ensure_api_writer(&id, "api").await.unwrap()
        }));
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        // The map and the held guard each own one additional reference.
        while Arc::strong_count(runtime.tenures.lock().await.get(&id).unwrap()) < 2 + requests.len()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    drop(guard);
    let mut writers = Vec::new();
    for request in requests {
        writers.push(request.await.unwrap());
    }
    assert!(writers.iter().all(|writer| writer == &writers[0]));

    // A fresh process with the same configured owner must claim its own epoch.
    let successor = SlotRuntime::new(store, "overlap", None, false).unwrap();
    let next = successor.ensure_api_writer(&id, "api").await.unwrap();
    assert!(next.epoch > writers[0].epoch);
    assert!(matches!(
        runtime.ensure_api_writer(&id, "api").await,
        Err(CommitError::Fenced)
    ));
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "distinct".into(),
        mutations: vec![Mutation::Delete { key: "v".into() }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    assert!(matches!(
        runtime.commit_slot(&id, &writers[0], &batch, &digest).await,
        Err(CommitError::Fenced)
    ));
    successor
        .commit_slot(&id, &next, &batch, &digest)
        .await
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn reader_pin_publication_queues_only_on_its_own_index() {
    #[derive(Default)]
    struct PinTimings(std::sync::Mutex<Vec<(ReaderPinOperation, Duration, Duration)>>);

    impl ReaderPinObserver for PinTimings {
        fn observe_reader_pin(
            &self,
            operation: ReaderPinOperation,
            publication_lock_wait: Duration,
            root_update: Duration,
        ) {
            self.0
                .lock()
                .unwrap()
                .push((operation, publication_lock_wait, root_update));
        }
    }

    let store = Arc::new(object_store::memory::InMemory::new());
    let timings = Arc::new(PinTimings::default());
    let mut runtime = SlotRuntime::new(store, "pin_contention", None, false).unwrap();
    runtime.reader_pin_observer = Some(timings.clone());
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Euclidean,
    };
    let busy = IndexId {
        tenant: "busy".into(),
        index: "points".into(),
    };
    let quiet = IndexId {
        tenant: "quiet".into(),
        index: "points".into(),
    };
    for id in [&busy, &quiet] {
        runtime.create_index(id, &schema).await.unwrap();
    }
    let _writer = runtime.tenure(&busy).await;
    let guard = SlotRuntime::lock_index(&runtime.publications, &busy).await;
    let ttl = Duration::from_secs(120);
    let busy_pin = uuid::Uuid::new_v4().to_string();
    let mut acquire = Box::pin(runtime.acquire_pin(&busy, &busy_pin, PinKind::Reader, ttl));
    assert!(
        tokio::time::timeout(Duration::from_millis(10), acquire.as_mut())
            .await
            .is_err()
    );
    let other = runtime
        .acquire_pin(
            &quiet,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            ttl,
        )
        .await
        .unwrap();
    runtime.release_pin(&other.token).await.unwrap();
    drop(guard);
    let pin = acquire.await.unwrap();
    runtime.release_pin(&pin.token).await.unwrap();
    let timings = timings.0.lock().unwrap();
    assert_eq!(timings.len(), 4);
    assert_eq!(
        timings[0],
        (ReaderPinOperation::Acquire, Duration::ZERO, Duration::ZERO)
    );
    assert_eq!(timings[1].0, ReaderPinOperation::Release);
    assert_eq!(timings[2].0, ReaderPinOperation::Acquire);
    assert!(timings[2].1 >= Duration::from_millis(10));
    assert_eq!(timings[2].2, Duration::ZERO);
    assert_eq!(timings[3].0, ReaderPinOperation::Release);
}

#[tokio::test(start_paused = true)]
async fn retirement_progress_waits_for_local_append_on_only_its_index() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let runtime = SlotRuntime::new(store, "retirement_contention", None, false).unwrap();
    let busy = IndexId {
        tenant: "tenant".into(),
        index: "busy".into(),
    };
    let quiet = IndexId {
        tenant: "quiet".into(),
        index: "other".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let batch = |id: &IndexId, request_id: &str| WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: request_id.into(),
        mutations: vec![Mutation::Delete {
            key: request_id.into(),
        }],
    };
    let digest = |batch: &WalBatch| {
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(batch).unwrap()))
    };
    runtime.create_index(&busy, &schema).await.unwrap();
    let writer = runtime.ensure_api_writer(&busy, "api").await.unwrap();
    runtime.create_index(&quiet, &schema).await.unwrap();
    let quiet_writer = runtime.ensure_api_writer(&quiet, "api").await.unwrap();
    let seed = batch(&busy, "before-checkpoint");
    runtime
        .commit_slot(&busy, &writer, &seed, &digest(&seed))
        .await
        .unwrap();
    runtime
        .publish_manifest(PublishManifestRequest {
            id: &busy,
            writer: &writer,
            expected_generation: 0,
            manifest: &ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/tenant/indexes/busy/checkpoints/{}/manifest",
                        uuid::Uuid::new_v4()
                    ),
                    sha256: "a".repeat(64),
                    bytes: 32,
                },
            },
        })
        .await
        .unwrap();
    let revision = runtime.load(&busy).await.unwrap().state.revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = runtime
        .compact_index(&busy, &ticket_id, revision)
        .await
        .unwrap();
    assert_eq!(ticket.objects.len(), 1);
    let initial_control = runtime.load(&busy).await.unwrap().selected.control;

    let writer_guard = runtime.tenure(&busy).await;
    let mut progress = Box::pin(runtime.advance_retirement_ticket(&busy, &ticket_id, 0));
    assert!(
        tokio::time::timeout(Duration::from_millis(25), progress.as_mut())
            .await
            .is_err(),
        "maintenance must not publish its next Root during the local append"
    );
    assert_eq!(
        runtime.load(&busy).await.unwrap().selected.control,
        initial_control
    );
    let independent = batch(&quiet, "quiet-independent");
    assert_eq!(
        runtime
            .commit_slot(&quiet, &quiet_writer, &independent, &digest(&independent))
            .await
            .unwrap()
            .last_sequence,
        1
    );
    let fresh = batch(&busy, "after-checkpoint");
    let mut recoverable_slot = false;
    assert_eq!(
        runtime
            .commit_slot_guarded(
                &busy,
                &writer,
                &fresh,
                &digest(&fresh),
                &[],
                false,
                &writer_guard,
                &mut recoverable_slot,
            )
            .await
            .unwrap()
            .last_sequence,
        2
    );
    drop(writer_guard);
    progress.await.unwrap();

    let writer_guard = runtime.tenure(&busy).await;
    let mut completing = Box::pin(runtime.complete_retirement_ticket(&busy, &ticket_id));
    assert!(
        tokio::time::timeout(Duration::from_millis(25), completing.as_mut())
            .await
            .is_err()
    );
    drop(writer_guard);
    completing.await.unwrap();
    let completed = runtime.retirement_ticket(&busy, &ticket_id).await.unwrap();
    assert!(completed.completed);
    assert_eq!(completed.next_object, 1);
    assert_eq!(runtime.snapshot(&busy).await.unwrap().cursor, 2);
}

#[tokio::test]
async fn pending_writer_fence_survives_compaction_and_legacy_cut_reopens() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let writer = SlotRuntime::new(store.clone(), "compact_handoff", None, false).unwrap();
    let maintenance = SlotRuntime::new(store.clone(), "compact_handoff", None, false).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for index in ["preserved", "legacy"] {
        let id = IndexId {
            tenant: "tenant".into(),
            index: index.into(),
        };
        writer.create_index(&id, &schema).await.unwrap();
        let first = writer.ensure_api_writer(&id, "api").await.unwrap();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: "before-handoff".into(),
            mutations: vec![Mutation::Delete { key: "v".into() }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        let committed = writer
            .commit_slot(&id, &first, &batch, &digest)
            .await
            .unwrap();
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: committed.last_sequence,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                    id.tenant,
                    id.index,
                    uuid::Uuid::new_v4()
                ),
                sha256: "a".repeat(64),
                bytes: 32,
            },
        };
        writer
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &first,
                expected_generation: 0,
                manifest: &manifest,
            })
            .await
            .unwrap();

        let successor = SlotRuntime::new(store.clone(), "compact_handoff", None, false).unwrap();
        let before = successor.load(&id).await.unwrap();
        let claim = ApiClaim::new(before.selected.control.allocation.clone());
        let admission = successor.admit_writer(before, "api", &claim).await.unwrap();
        successor.api_claims.lock().await.insert(id.clone(), claim);
        let allocated = successor.load(&id).await.unwrap();
        let ordinal = allocated.selected.next_slot;
        successor
            .claims
            .observe_fence(
                &id,
                &schema,
                &admission.frontier,
                &admission.writer,
                ordinal,
                &allocated.selected,
            )
            .await
            .unwrap();

        let ticket_id = uuid::Uuid::new_v4().to_string();
        let revision = allocated.state.revision;
        assert!(matches!(
            maintenance.compact_index(&id, &ticket_id, revision).await,
            Err(CommitError::GenerationConflict)
        ));
        let unchanged = maintenance.load(&id).await.unwrap();
        assert_eq!(unchanged.selected.control, allocated.selected.control);

        if index == "legacy" {
            // Bypass the admission guard to reproduce a cut persisted by
            // the previous compactor after the physical fence was written.
            let mut state = unchanged.state.clone();
            state.compact_index(&id, &ticket_id, revision).unwrap();
            let (cut, key, body) = maintenance.compacted_cut(&unchanged, &state).unwrap();
            let identity = SlotCutIdentity {
                cut_id: cut.cut_id.clone(),
                terminal_slot: unchanged.selected.frontier.last_sealed_slot,
                compaction_generation: cut.compaction_generation,
                object: maintenance.immutable(key, body).await.unwrap(),
            };
            assert!(
                maintenance
                    .publish(&unchanged, state, Some(&(cut, identity)), ())
                    .await
                    .unwrap()
                    .is_some()
            );
            assert!(matches!(
                successor.finish_claim(&id, &admission).await,
                Err(CommitError::Fenced)
            ));
            assert!(matches!(
                successor.ensure_api_writer(&id, "api").await,
                Err(CommitError::Corrupt(message))
                    if message == "duplicate or stale publisher fence"
            ));
            let reopened = SlotRuntime::new(store.clone(), "compact_handoff", None, false).unwrap();
            let next = reopened.ensure_api_writer(&id, "api").await.unwrap();
            assert_eq!(next.epoch, admission.writer.epoch + 1);
            let selected = reopened.load(&id).await.unwrap();
            assert!(selected.selected.frontier.last_sealed_slot > ordinal);
            assert_eq!(selected.state.cursor, committed.last_sequence);
            assert_eq!(
                reopened
                    .lookup_request(&id, &batch.request_id, &digest)
                    .await
                    .unwrap(),
                Some(committed)
            );
        } else {
            let next = successor.ensure_api_writer(&id, "api").await.unwrap();
            assert_eq!(next.epoch, admission.writer.epoch);
            let selected = successor.load(&id).await.unwrap();
            assert_eq!(selected.selected.frontier.last_sealed_slot, ordinal);
            maintenance
                .compact_index(&id, &ticket_id, selected.state.revision)
                .await
                .unwrap();
        }
    }
}

#[tokio::test]
async fn writer_handoff_retries_pin_root_changes_on_each_index() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let initial = SlotRuntime::new(store.clone(), "handoff", None, false).unwrap();
    let successor = SlotRuntime::new(store.clone(), "handoff", None, false).unwrap();
    let competitor = SlotRuntime::new(store.clone(), "handoff", None, false).unwrap();
    let reader = SlotRuntime::new(store, "handoff", None, false).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for index in ["first", "second"] {
        let id = IndexId {
            tenant: "tenant".into(),
            index: index.into(),
        };
        initial.create_index(&id, &schema).await.unwrap();
        let previous = initial.ensure_api_writer(&id, "api").await.unwrap();
        let stale = successor.load(&id).await.unwrap();
        let claim = ApiClaim::new(stale.selected.control.allocation.clone());
        let lost_claim = ApiClaim::new(claim.predecessor.clone());
        competitor
            .api_claims
            .lock()
            .await
            .insert(id.clone(), lost_claim);
        assert!(matches!(
            reader.ensure_api_writer(&id, "other_owner").await,
            Err(CommitError::Fenced)
        ));
        reader
            .acquire_pin(
                &id,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                Duration::from_secs(30),
            )
            .await
            .unwrap();
        let pinned = reader.load(&id).await.unwrap();
        assert_ne!(stale.selected.control.root, pinned.selected.control.root);
        assert_eq!(
            stale.selected.control.allocation,
            pinned.selected.control.allocation
        );
        assert!(matches!(
            successor
                .claims
                .admit(
                    &id,
                    &schema,
                    &claim.predecessor,
                    ("api", &claim.attempt_id),
                    ClaimBudget {
                        root: stale.selected.control.root.as_ref(),
                        claims: stale.state.claims
                    },
                )
                .await,
            Err(CommitError::GenerationConflict)
        ));
        let admitted = successor.admit_writer(stale, "api", &claim).await.unwrap();
        let allocated = successor.load(&id).await.unwrap();
        reader
            .acquire_pin(
                &id,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                Duration::from_secs(30),
            )
            .await
            .unwrap();
        assert!(matches!(
            successor
                .seal_new_observations(&allocated, ObservationPurpose::Claim, None)
                .await,
            Err(CommitError::GenerationConflict)
        ));
        // Leave an immutable fence behind without publishing its Root.
        let fresh = successor.load(&id).await.unwrap();
        let ordinal = fresh.selected.next_slot;
        let fence = successor
            .claims
            .observe_fence(
                &id,
                &schema,
                &admitted.frontier,
                &admitted.writer,
                ordinal,
                &fresh.selected,
            )
            .await
            .unwrap();
        reader
            .acquire_pin(
                &id,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                Duration::from_secs(30),
            )
            .await
            .unwrap();
        assert!(matches!(
            successor
                .claims
                .observe_fence(
                    &id,
                    &schema,
                    &admitted.frontier,
                    &admitted.writer,
                    ordinal,
                    &fresh.selected
                )
                .await,
            Err(CommitError::GenerationConflict)
        ));
        // Simulate cancellation after the conditional allocation and retry
        // in the same process. The first mutation can finish its own fence.
        successor
            .api_claims
            .lock()
            .await
            .insert(id.clone(), claim.clone());
        let current = successor.ensure_api_writer(&id, "api").await.unwrap();
        assert_eq!(current.epoch, previous.epoch + 1);
        // The same immutable fence was selected. A changed cut cannot
        // qualify as Root-only contention even under the same allocation.
        assert_eq!(
            successor
                .claims
                .blobs
                .observe_slot(&id, ordinal)
                .await
                .unwrap()
                .unwrap()
                .0,
            fence.object
        );
        assert!(matches!(
            successor
                .claims
                .observe_fence(
                    &id,
                    &schema,
                    &admitted.frontier,
                    &admitted.writer,
                    ordinal,
                    &fresh.selected
                )
                .await,
            Err(CommitError::Fenced)
        ));

        for runtime in [&initial, &competitor] {
            assert!(matches!(
                runtime.ensure_api_writer(&id, "api").await,
                Err(CommitError::Fenced)
            ));
        }
        assert_eq!(
            successor.ensure_api_writer(&id, "api").await.unwrap(),
            current
        );
    }
}

#[tokio::test]
async fn fresh_append_finishes_interrupted_same_tenure_slot() {
    for committing in [false, true] {
        let runtime = SlotRuntime::new(
            Arc::new(object_store::memory::InMemory::new()),
            "interrupted_append",
            None,
            false,
        )
        .unwrap();
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        runtime.create_index(&id, &schema).await.unwrap();
        let writer = runtime.claim_writer(&id, "api").await.unwrap();
        let loaded = runtime.load(&id).await.unwrap();
        let attempt = SlotRuntime::current_attempt(&loaded).unwrap();
        let batch = |name: &str| WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: name.into(),
            mutations: vec![Mutation::Delete { key: name.into() }],
        };
        let digest = |b: &WalBatch| {
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(b).unwrap()))
        };
        let original = batch("interrupted");
        let plan = SlotPlan {
            header: SlotHeader {
                slot_format_version: SLOT_FORMAT_VERSION,
                index: id.clone(),
                slot: loaded.selected.next_slot,
                kind: SlotKind::Data,
                epoch: attempt.epoch,
                owner: attempt.owner,
                attempt_id: attempt.attempt_id,
            },
            schema_version: schema.version,
            request_id: original.request_id.clone(),
            batch_digest: digest(&original),
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
        };
        let record = RequestRecord {
            request_record_version: REQUEST_RECORD_VERSION,
            index: id.clone(),
            request_id: original.request_id.clone(),
            batch_digest: digest(&original),
            decision: RequestDecision::Planned { plan: plan.clone() },
        };
        assert!(
            runtime
                .state
                .write_request(
                    &id,
                    &original.request_id,
                    None,
                    slot::encode_request(&record, &id, &schema).unwrap()
                )
                .await
                .unwrap()
        );
        let prepared = runtime
            .prepare_slot_data(&id, &schema, &plan, &original, MAX_TAIL_BYTES)
            .await
            .unwrap();
        let object = runtime.immutable_prepared(prepared).await.unwrap();
        if committing {
            let candidate = runtime
                .seal_new_observations(&loaded, ObservationPurpose::Append, None)
                .await
                .unwrap()
                .unwrap();
            let (prior, _) = runtime
                .request(&id, &schema, &original.request_id)
                .await
                .unwrap()
                .unwrap();
            runtime
                .put_request(
                    &id,
                    &schema,
                    &prior,
                    RequestRecord {
                        decision: RequestDecision::Committing {
                            plan: plan.clone(),
                            slot: object,
                            sealed_cut: candidate.identity,
                        },
                        ..record
                    },
                )
                .await
                .unwrap();
        }
        assert_eq!(
            runtime
                .lookup_request(&id, &original.request_id, &digest(&original))
                .await
                .unwrap(),
            None
        );
        let fresh = batch("fresh");
        let token = runtime
            .commit_slot(&id, &writer, &fresh, &digest(&fresh))
            .await
            .unwrap();
        assert_eq!(
            token,
            CommitToken {
                first_sequence: 2,
                last_sequence: 2
            }
        );
        assert_eq!(
            runtime
                .commit_slot(&id, &writer, &original, &digest(&original))
                .await
                .unwrap(),
            plan.token
        );
        assert_eq!(
            runtime
                .commit_slot(&id, &writer, &fresh, &digest(&fresh))
                .await
                .unwrap(),
            token
        );
        assert_eq!(runtime.snapshot(&id).await.unwrap().cursor, 2);
    }
}

#[tokio::test]
async fn oversized_slot_data_is_rejected_before_durable_write() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let runtime = SlotRuntime::new(backend.clone(), "slot_capacity_test", None, false).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let attempt = WriterAttempt {
        epoch: 1,
        owner: "writer".into(),
        attempt_id: uuid::Uuid::new_v4().to_string(),
    };
    let mut plan = SlotPlan {
        header: SlotHeader {
            slot_format_version: SLOT_FORMAT_VERSION,
            index: id.clone(),
            slot: 1,
            kind: SlotKind::Data,
            epoch: attempt.epoch,
            owner: attempt.owner.clone(),
            attempt_id: attempt.attempt_id.clone(),
        },
        schema_version: schema.version,
        request_id: "capacity".into(),
        batch_digest: "b".repeat(64),
        token: CommitToken {
            first_sequence: 1,
            last_sequence: 1,
        },
    };
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "capacity".into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: "near".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    plan.batch_digest =
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    assert!(matches!(
        runtime
            .prepare_slot_data(&id, &schema, &plan, &batch, 0)
            .await,
        Err(CommitError::Capacity(_))
    ));
    assert!(
        runtime
            .state
            .read_request(&id, "capacity")
            .await
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        backend
            .get(&object_store::path::Path::from(
                layout::slot_key(&id, 1).unwrap()
            ))
            .await,
        Err(object_store::Error::NotFound { .. })
    ));
}

#[tokio::test]
async fn allocation_budget_tracks_the_exact_published_root() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let runtime = SlotRuntime::new(backend.clone(), "slot_budget_test", None, false).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    runtime.claim_writer(&id, "incumbent").await.unwrap();

    let loaded = runtime.load(&id).await.unwrap();
    let mut state = loaded.state.clone();
    state.claims = crate::state::MAX_CLAIMS - 1;
    runtime.publish(&loaded, state, None, ()).await.unwrap();
    let admitted = runtime.load(&id).await.unwrap();
    let old_root = admitted.selected.control.root.clone().unwrap();
    let budget = ClaimBudget {
        root: Some(&old_root),
        claims: admitted.state.claims,
    };
    let claimed = runtime
        .claims
        .admit(
            &id,
            &schema,
            &admitted.selected.control.allocation,
            ("last", &uuid::Uuid::new_v4().to_string()),
            budget,
        )
        .await
        .unwrap();

    let following_slot = claimed.frontier.last_sealed_slot.checked_add(2).unwrap();
    let loaded = runtime.load(&id).await.unwrap();
    let next = runtime
        .seal_new_observations(&loaded, ObservationPurpose::Claim, None)
        .await
        .unwrap()
        .expect("admission must produce a sealed fence");
    assert!(next.selects_incoming_fence);
    let mut state = loaded.state.clone();
    state.writer = Some(WriterToken {
        owner: claimed.writer.owner.clone(),
        epoch: claimed.writer.epoch,
    });
    assert_eq!(state.claims, crate::state::MAX_CLAIMS - 1);
    state.claims += 1;
    runtime
        .publish(&loaded, state, Some(&(next.cut, next.identity)), ())
        .await
        .unwrap();
    let last = runtime.load(&id).await.unwrap();
    assert_eq!(last.state.claims, crate::state::MAX_CLAIMS);
    let published = last.selected.bytes().unwrap().clone();

    assert!(matches!(
        runtime
            .claims
            .admit(
                &id,
                &schema,
                &last.selected.control.allocation,
                ("stale-budget", &uuid::Uuid::new_v4().to_string()),
                budget,
            )
            .await,
        Err(CommitError::GenerationConflict)
    ));
    assert!(matches!(
        runtime
            .claims
            .admit(
                &id,
                &schema,
                &last.selected.control.allocation,
                ("over-limit", &uuid::Uuid::new_v4().to_string()),
                ClaimBudget {
                    root: last.selected.control.root.as_ref(),
                    claims: last.state.claims,
                },
            )
            .await,
        Err(CommitError::Capacity(message)) if message == "writer claims"
    ));
    assert_eq!(
        runtime
            .load(&id)
            .await
            .unwrap()
            .selected
            .bytes()
            .unwrap()
            .clone(),
        published
    );
    assert!(matches!(
        backend
            .get(&object_store::path::Path::from(
                layout::slot_key(&id, following_slot).unwrap()
            ))
            .await,
        Err(object_store::Error::NotFound { .. })
    ));
}

#[test]
fn claim_capacity_precondition_preserves_current_writer() {
    let mut state = IndexState::new(
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        },
        false,
    );
    state.writer = Some(WriterToken {
        owner: "active-writer".into(),
        epoch: 7,
    });
    state.claims = crate::state::MAX_CLAIMS;
    assert!(SlotRuntime::ensure_claim_capacity(&state).is_err());
    assert_eq!(
        state.writer,
        Some(WriterToken {
            owner: "active-writer".into(),
            epoch: 7,
        })
    );
}

#[tokio::test]
async fn same_cut_lifecycle_prefix_is_fail_closed_across_boundary_changes() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let runtime = SlotRuntime::new(backend, "same_cut_prefix_test", None, false).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: "req-1".into(),
        mutations: vec![Mutation::Delete { key: "k1".into() }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    runtime
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let previous = runtime.load(&id).await.unwrap();
    let member_count = control::cut_members(&previous.selected.cut).len();
    assert_eq!(member_count, 2);

    let clone_loaded = |src: &Loaded| Loaded {
        id: src.id.clone(),
        selected: crate::slot_claim::SelectedSlot {
            raw: None,
            control: src.selected.control.clone(),
            cut: src.selected.cut.clone(),
            frontier: src.selected.frontier.clone(),
            next_slot: src.selected.next_slot,
        },
        root_bytes: src.root_bytes.clone(),
        retirement_pages: src.retirement_pages.clone(),
        recovery: src.recovery.clone(),
        state: src.state.clone(),
    };

    // 1. Cleanup-only revision bump (revision +3, updated tickets/retired_objects) succeeds.
    let mut cleanup = clone_loaded(&previous);
    cleanup.selected.control.revision += 3;
    cleanup.state.retired_objects.insert(
        "retired".into(),
        ObjectRef {
            key: "v1/tenants/tenant/indexes/index/wal/old".into(),
            sha256: "b".repeat(64),
            bytes: 12,
        },
    );
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &cleanup),
        Some(member_count)
    );
    assert_eq!(
        runtime
            .appended_member_prefix(&previous, &cleanup)
            .await
            .unwrap(),
        Some(member_count)
    );

    // 2. Non-advancing revision is rejected.
    let same_rev = clone_loaded(&previous);
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &same_rev),
        None
    );

    // 3. Cut identity or compaction generation change is rejected.
    let mut changed_cut_id = clone_loaded(&cleanup);
    changed_cut_id.selected.control.sealed_cut.cut_id = "other-cut".into();
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_cut_id),
        None
    );

    let mut changed_gen = clone_loaded(&cleanup);
    changed_gen
        .selected
        .control
        .sealed_cut
        .compaction_generation += 1;
    changed_gen.selected.cut.compaction_generation += 1;
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_gen),
        None
    );

    // 4. Frontier change is rejected.
    let mut changed_frontier = clone_loaded(&cleanup);
    changed_frontier.selected.frontier.last_sealed_slot += 1;
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_frontier),
        None
    );

    // 5. Allocation change is rejected.
    let mut changed_alloc = clone_loaded(&cleanup);
    changed_alloc.selected.control.allocation = SlotAllocation::Vacant {};
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_alloc),
        None
    );

    // 6. Manifest / WAL floor / pin / recovery changes are rejected fail-closed.
    let mut changed_manifest = clone_loaded(&cleanup);
    changed_manifest.state.manifest = Some(ManifestRef {
        format_version: 1,
        generation: 99,
        indexed_through: 1,
        object: ObjectRef {
            key: "v1/tenants/tenant/indexes/index/checkpoints/m/manifest".into(),
            sha256: "c".repeat(64),
            bytes: 64,
        },
    });
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_manifest),
        None
    );

    let mut changed_floor = clone_loaded(&cleanup);
    changed_floor.state.wal_floor += 1;
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_floor),
        None
    );

    let mut changed_recovery = clone_loaded(&cleanup);
    changed_recovery.recovery = Some(synthetic_recovery_projection(&runtime, &id).await);
    assert_eq!(
        SlotRuntime::same_cut_lifecycle_prefix(&previous, &changed_recovery),
        None
    );
}

#[tokio::test]
async fn group_commit_member_locator_writes_run_concurrently_and_persist_all_members() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct ConcurrentMemberPutStore {
        inner: object_store::memory::InMemory,
        barrier: Arc<tokio::sync::Barrier>,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl std::fmt::Display for ConcurrentMemberPutStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ConcurrentMemberPutStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ConcurrentMemberPutStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            if location.as_ref().contains("request-members/") {
                let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_in_flight.fetch_max(current, Ordering::SeqCst);
                self.barrier.wait().await;
                let result = self.inner.put_opts(location, payload, opts).await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                return result;
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            opts: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, opts).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(ConcurrentMemberPutStore {
        inner: object_store::memory::InMemory::new(),
        barrier: Arc::new(tokio::sync::Barrier::new(8)),
        in_flight: AtomicUsize::new(0),
        max_in_flight: AtomicUsize::new(0),
    });
    let runtime =
        SlotRuntime::new(store.clone(), "concurrent_group_locators", None, false).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let member_ids: Vec<String> = (0..8).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let member_batches: Vec<(String, WalBatch, String)> = member_ids
        .iter()
        .enumerate()
        .map(|(i, req_id)| {
            let b = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: schema.version,
                request_id: req_id.clone(),
                mutations: vec![Mutation::Delete {
                    key: format!("k-{i}"),
                }],
            };
            let digest =
                s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
            (req_id.clone(), b, digest)
        })
        .collect();
    let group_id = crate::encode_queued_group_id(
        member_batches
            .iter()
            .map(|(req_id, b, _)| (req_id.as_str(), b.mutations.len())),
    )
    .unwrap();
    let group_batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: group_id,
        mutations: member_batches
            .iter()
            .flat_map(|(_, b, _)| b.mutations.iter().cloned())
            .collect(),
    };
    let group_digest =
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&group_batch).unwrap()));
    let token = tokio::time::timeout(
        Duration::from_secs(5),
        runtime.commit_slot(&id, &writer, &group_batch, &group_digest),
    )
    .await
    .expect("8-member locator barrier must complete concurrently")
    .unwrap();
    assert_eq!((token.first_sequence, token.last_sequence), (1, 8));
    assert_eq!(store.max_in_flight.load(Ordering::SeqCst), 8);

    for (i, (req_id, _, digest)) in member_batches.iter().enumerate() {
        let expected_seq = (i + 1) as u64;
        assert_eq!(
            runtime.lookup_request(&id, req_id, digest).await.unwrap(),
            Some(CommitToken {
                first_sequence: expected_seq,
                last_sequence: expected_seq,
            })
        );
    }
}

#[tokio::test]
async fn write_immutable_skips_readback_on_confirmed_create_and_verifies_conflicts() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
        path::Path,
    };
    use s3v_objstore::BlobStore as _;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingImmutableStore {
        inner: InMemory,
        gets: AtomicUsize,
        puts: AtomicUsize,
        fail_next_put_unknown: AtomicBool,
    }

    impl std::fmt::Display for CountingImmutableStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingImmutableStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingImmutableStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts.fetch_add(1, Ordering::SeqCst);
            let result = self.inner.put_opts(location, payload, opts).await?;
            if self.fail_next_put_unknown.swap(false, Ordering::SeqCst) {
                return Err(object_store::Error::Generic {
                    store: "counting",
                    source: Box::new(std::io::Error::other("ambiguous post-put")),
                });
            }
            Ok(result)
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(CountingImmutableStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
        puts: AtomicUsize::new(0),
        fail_next_put_unknown: AtomicBool::new(false),
    });
    let runtime = SlotRuntime::new(store.clone(), "write_immutable_readback", None, false).unwrap();
    let key1 = "v1/tenants/t/indexes/i/slot-cuts/cut-1";
    let payload = Bytes::from_static(b"slot-cut-payload");

    // Confirmed create_first = true: 1 put, 0 GET readbacks, sets recoverable_slot = true.
    let prepared1 = runtime
        .blobs
        .prepare_put(key1, payload.clone())
        .await
        .unwrap();
    let expected1 = prepared1.reference().clone();
    let mut recoverable = false;
    let got1 = runtime
        .write_immutable(prepared1, Some(&mut recoverable), true)
        .await
        .unwrap();
    assert_eq!(got1, expected1);
    assert!(recoverable);
    assert_eq!(store.puts.load(Ordering::SeqCst), 1);
    assert_eq!(store.gets.load(Ordering::SeqCst), 0);

    // create_first = false performs 1 preflight GET (put_prepared) + 1 readback GET.
    let key2 = "v1/tenants/t/indexes/i/slot-cuts/cut-2";
    let prepared2 = runtime
        .blobs
        .prepare_put(key2, payload.clone())
        .await
        .unwrap();
    runtime
        .write_immutable(prepared2, None, false)
        .await
        .unwrap();
    assert_eq!(store.gets.load(Ordering::SeqCst), 2);

    // IdempotencyConflict on create_first = true still reads back and rejects winner mismatch.
    let prepared_conflict = runtime
        .blobs
        .prepare_put(key1, Bytes::from_static(b"different-payload"))
        .await
        .unwrap();
    let gets_before = store.gets.load(Ordering::SeqCst);
    let err = runtime
        .write_immutable(prepared_conflict, None, true)
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::UnknownOutcome));
    assert_eq!(store.gets.load(Ordering::SeqCst), gets_before + 2);

    // UnknownOutcome on create_first = true still reads back and recovers matching payload.
    let key3 = "v1/tenants/t/indexes/i/slot-cuts/cut-3";
    let prepared3 = runtime
        .blobs
        .prepare_put(key3, payload.clone())
        .await
        .unwrap();
    store.fail_next_put_unknown.store(true, Ordering::SeqCst);
    let gets_before = store.gets.load(Ordering::SeqCst);
    let recovered = runtime
        .write_immutable(prepared3, None, true)
        .await
        .unwrap();
    assert_eq!(recovered.key, key3);
    assert_eq!(store.gets.load(Ordering::SeqCst), gets_before + 1);

    // Corrupted pre-existing object on conflict fails closed.
    let key4 = "v1/tenants/t/indexes/i/slot-cuts/cut-4";
    store
        .inner
        .put(&Path::from(key4), Bytes::from_static(b"corrupt").into())
        .await
        .unwrap();
    let prepared4 = runtime.blobs.prepare_put(key4, payload).await.unwrap();
    assert!(
        runtime
            .write_immutable(prepared4, None, true)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn grouped_32_members_parallelizes_reservations_and_locators_with_zero_readbacks() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Grouped32Store {
        inner: InMemory,
        locator_puts: tokio::sync::Barrier,
        in_flight_locators: AtomicUsize,
        max_locators_in_flight: AtomicUsize,
        immutable_gets: AtomicUsize,
        control_gets: AtomicUsize,
    }

    impl std::fmt::Display for Grouped32Store {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Grouped32Store")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for Grouped32Store {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            if location.as_ref().contains("/request-members/") {
                let current = self.in_flight_locators.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_locators_in_flight
                    .fetch_max(current, Ordering::SeqCst);
                self.locator_puts.wait().await;
                let result = self.inner.put_opts(location, payload, opts).await;
                self.in_flight_locators.fetch_sub(1, Ordering::SeqCst);
                return result;
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/wal/slots/")
                || path.contains("/slot-cuts/")
                || path.contains("/slot-roots/")
            {
                self.immutable_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-control") {
                self.control_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(Grouped32Store {
        inner: InMemory::new(),
        locator_puts: tokio::sync::Barrier::new(32),
        in_flight_locators: AtomicUsize::new(0),
        max_locators_in_flight: AtomicUsize::new(0),
        immutable_gets: AtomicUsize::new(0),
        control_gets: AtomicUsize::new(0),
    });
    let mut runtime = SlotRuntime::new(store.clone(), "grouped_32", None, false).unwrap();
    runtime.create_first = true;
    runtime.use_planned_version = true;
    runtime.use_committing_version = true;
    runtime.overlap_append_reads = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let member_ids: Vec<String> = (0..32).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let member_batches: Vec<(String, WalBatch, String)> = member_ids
        .iter()
        .enumerate()
        .map(|(i, req_id)| {
            let b = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: schema.version,
                request_id: req_id.clone(),
                mutations: vec![Mutation::Delete {
                    key: format!("k-{i}"),
                }],
            };
            let digest =
                s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
            (req_id.clone(), b, digest)
        })
        .collect();
    let group_id = format!("g4_{}", uuid::Uuid::new_v4());
    let group_batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: group_id,
        mutations: member_batches
            .iter()
            .flat_map(|(_, b, _)| b.mutations.iter().cloned())
            .collect(),
    };
    let group_digest =
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&group_batch).unwrap()));
    let members: Vec<(&str, usize)> = member_batches
        .iter()
        .map(|(req_id, b, _)| (req_id.as_str(), b.mutations.len()))
        .collect();

    store.immutable_gets.store(0, Ordering::SeqCst);
    store.control_gets.store(0, Ordering::SeqCst);
    let token = tokio::time::timeout(
        Duration::from_secs(5),
        runtime.commit_grouped_manifest_slot(&id, &writer, &group_batch, &group_digest, &members),
    )
    .await
    .expect("all 32 MemberLocator writes must run in 1 wave")
    .unwrap();
    assert_eq!((token.first_sequence, token.last_sequence), (1, 32));
    assert_eq!(store.max_locators_in_flight.load(Ordering::SeqCst), 32);
    // create_first skips all 3 post-PUT readbacks and clean single-slot Append
    // skips the trailing observe_slot(3) 404 probe (load cut/root 2 + observe_slot(2) 1 = 3 immutable GETs).
    assert_eq!(store.immutable_gets.load(Ordering::SeqCst), 3);
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 2);

    for (i, (req_id, _, digest)) in member_batches.iter().enumerate() {
        let expected_seq = (i + 1) as u64;
        assert_eq!(
            runtime.lookup_request(&id, req_id, digest).await.unwrap(),
            Some(CommitToken {
                first_sequence: expected_seq,
                last_sequence: expected_seq,
            })
        );
    }
}

#[tokio::test]
async fn published_writer_base_cache_skips_immutable_cut_and_root_gets_and_invalidates_on_remote_change()
 {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct BaseCacheStore {
        inner: Arc<InMemory>,
        control_gets: AtomicUsize,
        cut_gets: AtomicUsize,
        root_gets: AtomicUsize,
    }

    impl std::fmt::Display for BaseCacheStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("BaseCacheStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for BaseCacheStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/slot-control") {
                self.control_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                self.cut_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.root_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let store = Arc::new(BaseCacheStore {
        inner: shared.clone(),
        control_gets: AtomicUsize::new(0),
        cut_gets: AtomicUsize::new(0),
        root_gets: AtomicUsize::new(0),
    });
    let mut runtime = SlotRuntime::new(store.clone(), "base_cache", None, false).unwrap();
    runtime.create_first = true;
    runtime.published_writer_base_cache = true;
    let remote = SlotRuntime::new(shared, "base_cache", None, false).unwrap();

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let batch1 = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: uuid::Uuid::new_v4().to_string(),
        mutations: vec![Mutation::Delete { key: "k1".into() }],
    };
    let digest1 =
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch1).unwrap()));
    let t1 = runtime
        .commit_slot(&id, &writer, &batch1, &digest1)
        .await
        .unwrap();
    assert_eq!((t1.first_sequence, t1.last_sequence), (1, 1));

    store.control_gets.store(0, Ordering::SeqCst);
    store.cut_gets.store(0, Ordering::SeqCst);
    store.root_gets.store(0, Ordering::SeqCst);
    for _ in 0..2 {
        let resolved = runtime
            .publication_writer_schema(&id, "writer", Some(writer.epoch))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.0, writer);
        assert_eq!(resolved.1, schema);
    }
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 2);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 0);

    // Remote writer updates slot-control behind this runtime's back.
    let remote_writer = remote.claim_writer(&id, "remote-writer").await.unwrap();
    let batch2 = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: uuid::Uuid::new_v4().to_string(),
        mutations: vec![Mutation::Delete { key: "k2".into() }],
    };
    let digest2 =
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch2).unwrap()));
    remote
        .commit_slot(&id, &remote_writer, &batch2, &digest2)
        .await
        .unwrap();

    store.control_gets.store(0, Ordering::SeqCst);
    store.cut_gets.store(0, Ordering::SeqCst);
    store.root_gets.store(0, Ordering::SeqCst);
    let reloaded = runtime.load_writer(&id).await.unwrap();
    assert_eq!(reloaded.state.writer.as_ref(), Some(&remote_writer));
    assert_eq!(reloaded.state.cursor, 2);
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 1);

    // Second load_writer after reload hits the refreshed cache cleanly.
    let reloaded_again = runtime.load_writer(&id).await.unwrap();
    assert_eq!(reloaded_again.state.cursor, 2);
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 2);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 1);

    // Close clears the cached base entry.
    runtime.clear_idle_closed_runtime(&id).await;
    assert!(
        !runtime
            .published_bases
            .read()
            .expect("published_bases read")
            .contains_key(&id)
    );
}

#[tokio::test]
async fn fresh_members_skips_precheck_gets_and_falls_back_on_locator_collision() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct FreshMembersStore {
        inner: InMemory,
        group_request_key: std::sync::Mutex<Option<String>>,
        request_member_gets: AtomicUsize,
        group_request_gets: AtomicUsize,
        member_request_gets: AtomicUsize,
    }

    impl std::fmt::Display for FreshMembersStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("FreshMembersStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for FreshMembersStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/request-members/") {
                self.request_member_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/requests/") {
                let is_group = self
                    .group_request_key
                    .lock()
                    .unwrap()
                    .as_deref()
                    .is_some_and(|key| key == path);
                if is_group {
                    self.group_request_gets.fetch_add(1, Ordering::SeqCst);
                } else {
                    self.member_request_gets.fetch_add(1, Ordering::SeqCst);
                }
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(FreshMembersStore {
        inner: InMemory::new(),
        group_request_key: std::sync::Mutex::new(None),
        request_member_gets: AtomicUsize::new(0),
        group_request_gets: AtomicUsize::new(0),
        member_request_gets: AtomicUsize::new(0),
    });
    let mut runtime = SlotRuntime::new(store.clone(), "fresh_members", None, false).unwrap();
    runtime.create_first = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_group = |member_ids: &[String], key_prefix: &str| {
        let member_batches: Vec<(String, WalBatch, String)> = member_ids
            .iter()
            .enumerate()
            .map(|(i, req_id)| {
                let b = WalBatch {
                    format_version: FORMAT_VERSION,
                    index: id.clone(),
                    schema_version: schema.version,
                    request_id: req_id.clone(),
                    mutations: vec![Mutation::Delete {
                        key: format!("{key_prefix}-{i}"),
                    }],
                };
                let digest =
                    s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
                (req_id.clone(), b, digest)
            })
            .collect();
        let group_id = format!("g4_{}", uuid::Uuid::new_v4());
        let group_batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: group_id,
            mutations: member_batches
                .iter()
                .flat_map(|(_, b, _)| b.mutations.iter().cloned())
                .collect(),
        };
        let group_digest = s3v_format::encode_hex_lower(&Sha256::digest(
            serde_json::to_vec(&group_batch).unwrap(),
        ));
        (member_batches, group_batch, group_digest)
    };

    let member_ids: Vec<String> = (0..16).map(|_| uuid::Uuid::new_v4().to_string()).collect();
    let (member_batches, group_batch, group_digest) = make_group(&member_ids, "fresh");
    let members: Vec<(&str, usize)> = member_batches
        .iter()
        .map(|(req_id, b, _)| (req_id.as_str(), b.mutations.len()))
        .collect();

    *store.group_request_key.lock().unwrap() = Some(
        layout::request_coordination_context("fresh_members", &id, &group_batch.request_id)
            .unwrap()
            .object_key,
    );
    store.request_member_gets.store(0, Ordering::SeqCst);
    store.group_request_gets.store(0, Ordering::SeqCst);
    store.member_request_gets.store(0, Ordering::SeqCst);
    let token = runtime
        .commit_grouped_manifest_slot_fresh_members(
            &id,
            &writer,
            &group_batch,
            &group_digest,
            &members,
        )
        .await
        .unwrap();
    assert_eq!((token.first_sequence, token.last_sequence), (1, 16));
    assert_eq!(store.request_member_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.member_request_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.group_request_gets.load(Ordering::SeqCst), 3);

    // Reuse one existing member ID with a conflicting mutation to force
    // If-None-Match: * rejection on attempt 0 and fallback reconciliation on attempt 1.
    let colliding_id = member_ids[0].clone();
    let original_locator = runtime
        .member_locator(&id, &colliding_id)
        .await
        .unwrap()
        .expect("existing member locator must be present")
        .1;

    let mut conflicting_ids = vec![colliding_id.clone()];
    conflicting_ids.extend((1..4).map(|_| uuid::Uuid::new_v4().to_string()));
    let (conflict_batches, conflict_group_batch, conflict_group_digest) =
        make_group(&conflicting_ids, "conflict");
    let conflict_members: Vec<(&str, usize)> = conflict_batches
        .iter()
        .map(|(req_id, b, _)| (req_id.as_str(), b.mutations.len()))
        .collect();

    *store.group_request_key.lock().unwrap() = Some(
        layout::request_coordination_context(
            "fresh_members",
            &id,
            &conflict_group_batch.request_id,
        )
        .unwrap()
        .object_key,
    );
    store.request_member_gets.store(0, Ordering::SeqCst);
    store.group_request_gets.store(0, Ordering::SeqCst);
    store.member_request_gets.store(0, Ordering::SeqCst);
    let err = runtime
        .commit_grouped_manifest_slot_fresh_members(
            &id,
            &writer,
            &conflict_group_batch,
            &conflict_group_digest,
            &conflict_members,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::IdempotencyConflict));
    assert!(store.request_member_gets.load(Ordering::SeqCst) > 0);
    assert!(store.member_request_gets.load(Ordering::SeqCst) > 0);
    assert!(store.group_request_gets.load(Ordering::SeqCst) >= 2);
    let surviving_locator = runtime
        .member_locator(&id, &colliding_id)
        .await
        .unwrap()
        .expect("colliding locator must not be overwritten")
        .1;
    assert_eq!(surviving_locator, original_locator);
}

#[tokio::test]
async fn collapsed_direct_wal_commits_in_one_put_and_rolls_up_at_interval() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CollapsedCountStore {
        inner: Arc<InMemory>,
        slot_puts: AtomicUsize,
        control_puts: AtomicUsize,
        cut_puts: AtomicUsize,
        root_puts: AtomicUsize,
        request_puts: AtomicUsize,
        member_puts: AtomicUsize,
        slot_gets: AtomicUsize,
    }

    impl std::fmt::Display for CollapsedCountStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CollapsedCountStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CollapsedCountStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            let path = location.as_ref();
            if path.contains("/wal/slots/") {
                self.slot_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-control") {
                self.control_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                self.cut_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.root_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/request-members/") {
                self.member_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/requests/") {
                self.request_puts.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if location.as_ref().contains("/wal/slots/") {
                self.slot_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let writer_store = Arc::new(CollapsedCountStore {
        inner: shared.clone(),
        slot_puts: AtomicUsize::new(0),
        control_puts: AtomicUsize::new(0),
        cut_puts: AtomicUsize::new(0),
        root_puts: AtomicUsize::new(0),
        request_puts: AtomicUsize::new(0),
        member_puts: AtomicUsize::new(0),
        slot_gets: AtomicUsize::new(0),
    });
    let reader_store = Arc::new(CollapsedCountStore {
        inner: shared,
        slot_puts: AtomicUsize::new(0),
        control_puts: AtomicUsize::new(0),
        cut_puts: AtomicUsize::new(0),
        root_puts: AtomicUsize::new(0),
        request_puts: AtomicUsize::new(0),
        member_puts: AtomicUsize::new(0),
        slot_gets: AtomicUsize::new(0),
    });

    let mut runtime = SlotRuntime::new(writer_store.clone(), "collapsed_1", None, false).unwrap();
    runtime.create_first = true;
    runtime.published_writer_base_cache = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 4;

    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "collapsed_1", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    writer_store.slot_puts.store(0, Ordering::SeqCst);
    writer_store.control_puts.store(0, Ordering::SeqCst);
    writer_store.cut_puts.store(0, Ordering::SeqCst);
    writer_store.root_puts.store(0, Ordering::SeqCst);
    writer_store.request_puts.store(0, Ordering::SeqCst);
    writer_store.member_puts.store(0, Ordering::SeqCst);

    for i in 1..=3 {
        let (b, d) = make_batch(&format!("k-{i}"));
        let token = runtime
            .commit_slot_fresh(&id, &writer, &b, &d)
            .await
            .unwrap();
        assert_eq!((token.first_sequence, token.last_sequence), (i, i));
    }
    assert_eq!(writer_store.slot_puts.load(Ordering::SeqCst), 3);
    assert_eq!(writer_store.control_puts.load(Ordering::SeqCst), 0);
    assert_eq!(writer_store.cut_puts.load(Ordering::SeqCst), 0);
    assert_eq!(writer_store.root_puts.load(Ordering::SeqCst), 0);
    assert_eq!(writer_store.request_puts.load(Ordering::SeqCst), 0);
    assert_eq!(writer_store.member_puts.load(Ordering::SeqCst), 0);

    // Writer runtime snapshot discovers unsealed slots from slot_header_cache (0 slot GETs).
    writer_store.slot_gets.store(0, Ordering::SeqCst);
    let local_snap = runtime.snapshot(&id).await.unwrap();
    assert_eq!(local_snap.cursor, 3);
    assert_eq!(local_snap.wal.len(), 3);
    // Only the trailing empty slot-5 probe touches S3.
    assert_eq!(writer_store.slot_gets.load(Ordering::SeqCst), 1);

    // Remote stateless reader discovers slots 2..=4 from S3 on first snapshot, then caches headers.
    reader_store.slot_gets.store(0, Ordering::SeqCst);
    let remote_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(remote_snap.cursor, 3);
    assert_eq!(remote_snap.wal.len(), 3);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 4);

    reader_store.slot_gets.store(0, Ordering::SeqCst);
    let remote_snap_cached = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(remote_snap_cached.cursor, 3);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 1);

    // 4th write hits collapsed_rollup_interval = 4 and seals all 4 slots into 1 Cut+Root+Control.
    let (b4, d4) = make_batch("k-4");
    let t4 = runtime
        .commit_slot_fresh(&id, &writer, &b4, &d4)
        .await
        .unwrap();
    assert_eq!((t4.first_sequence, t4.last_sequence), (4, 4));
    assert_eq!(writer_store.slot_puts.load(Ordering::SeqCst), 4);
    assert_eq!(writer_store.control_puts.load(Ordering::SeqCst), 1);
    assert_eq!(writer_store.cut_puts.load(Ordering::SeqCst), 1);
    assert_eq!(writer_store.root_puts.load(Ordering::SeqCst), 1);
    assert_eq!(
        runtime
            .collapsed_writers
            .lock()
            .await
            .get(&id)
            .map(|w| w.unsealed.len()),
        Some(0)
    );
    let final_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(final_snap.cursor, 4);
    assert_eq!(final_snap.wal.len(), 4);
}

#[tokio::test]
async fn collapsed_direct_wal_fences_stale_writer_and_recovers_unsealed_slots_with_rpo_zero() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut runtime_a = SlotRuntime::new(shared.clone(), "collapsed_rpo", None, false).unwrap();
    runtime_a.create_first = true;
    runtime_a.collapsed_direct_wal = true;
    runtime_a.collapsed_rollup_interval = 16;

    let mut runtime_b = SlotRuntime::new(shared, "collapsed_rpo", None, false).unwrap();
    runtime_b.create_first = true;
    runtime_b.collapsed_direct_wal = true;
    runtime_b.collapsed_rollup_interval = 16;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime_a.create_index(&id, &schema).await.unwrap();
    let writer_a = runtime_a.claim_writer(&id, "writer-a").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    for i in 1..=3 {
        let (b, d) = make_batch(&format!("rpo-{i}"));
        let t = runtime_a
            .commit_slot_fresh(&id, &writer_a, &b, &d)
            .await
            .unwrap();
        assert_eq!((t.first_sequence, t.last_sequence), (i, i));
    }

    // Independent runtime_b takes over while runtime_a still has 3 unsealed slots in memory.
    let writer_b = runtime_b.claim_writer(&id, "writer-b").await.unwrap();
    let snap_b = runtime_b.snapshot(&id).await.unwrap();
    assert_eq!(snap_b.cursor, 3);
    assert_eq!(snap_b.wal.len(), 3);

    // Stale writer_a is deterministically fenced and cannot commit seq 4.
    let (b_stale, d_stale) = make_batch("stale-4");
    let stale_err = runtime_a
        .commit_slot_fresh(&id, &writer_a, &b_stale, &d_stale)
        .await
        .unwrap_err();
    assert!(matches!(stale_err, CommitError::Fenced));

    // writer_b continues cleanly at seq 4 with RPO = 0.
    let (b4, d4) = make_batch("b-4");
    let t4 = runtime_b
        .commit_slot_fresh(&id, &writer_b, &b4, &d4)
        .await
        .unwrap();
    assert_eq!((t4.first_sequence, t4.last_sequence), (4, 4));
    assert_eq!(runtime_b.snapshot(&id).await.unwrap().cursor, 4);
}

#[tokio::test]
async fn collapsed_direct_wal_ambiguous_put_evicts_state_and_reconciles() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicU8, Ordering};

    #[derive(Debug)]
    struct AmbiguousSlotStore {
        inner: InMemory,
        // 0 = normal, 1 = apply then fail, 2 = fail before apply
        mode: AtomicU8,
    }

    impl std::fmt::Display for AmbiguousSlotStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("AmbiguousSlotStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for AmbiguousSlotStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            if location.as_ref().contains("/wal/slots/") {
                match self.mode.swap(0, Ordering::SeqCst) {
                    1 => {
                        let _ = self.inner.put_opts(location, payload, opts).await?;
                        return Err(object_store::Error::Generic {
                            store: "ambiguous",
                            source: Box::new(std::io::Error::other("lost ack after put")),
                        });
                    }
                    2 => {
                        return Err(object_store::Error::Generic {
                            store: "ambiguous",
                            source: Box::new(std::io::Error::other("failed before put")),
                        });
                    }
                    _ => {}
                }
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let store = Arc::new(AmbiguousSlotStore {
        inner: InMemory::new(),
        mode: AtomicU8::new(0),
    });
    let mut runtime = SlotRuntime::new(store.clone(), "collapsed_ambig", None, false).unwrap();
    runtime.create_first = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 16;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    // Case (a): PUT applied on S3 before response was lost.
    let (b1, d1) = make_batch("applied-1");
    store.mode.store(1, Ordering::SeqCst);
    let err = runtime
        .commit_slot_fresh(&id, &writer, &b1, &d1)
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::UnknownOutcome));
    assert!(!runtime.collapsed_writers.lock().await.contains_key(&id));

    // Next write recovers the durable ambiguous slot (seq 1) and commits seq 2.
    let (b2, d2) = make_batch("next-2");
    let t2 = runtime
        .commit_slot_fresh(&id, &writer, &b2, &d2)
        .await
        .unwrap();
    assert_eq!((t2.first_sequence, t2.last_sequence), (2, 2));
    assert_eq!(runtime.snapshot(&id).await.unwrap().cursor, 2);

    // Case (b): PUT failed before reaching S3.
    let (b3_lost, d3_lost) = make_batch("lost-3");
    store.mode.store(2, Ordering::SeqCst);
    let err = runtime
        .commit_slot_fresh(&id, &writer, &b3_lost, &d3_lost)
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::UnknownOutcome));
    assert!(!runtime.collapsed_writers.lock().await.contains_key(&id));

    // Next write reuses seq 3 cleanly without advancing cursor past 3.
    let (b3, d3) = make_batch("retry-3");
    let t3 = runtime
        .commit_slot_fresh(&id, &writer, &b3, &d3)
        .await
        .unwrap();
    assert_eq!((t3.first_sequence, t3.last_sequence), (3, 3));
    assert_eq!(runtime.snapshot(&id).await.unwrap().cursor, 3);
}

#[tokio::test]
async fn collapsed_direct_wal_caller_idempotency_flushes_and_preserves_receipts() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let mut runtime = SlotRuntime::new(store, "collapsed_idem", None, false).unwrap();
    runtime.create_first = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 16;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_batch = |request_id: String, key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id,
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    // Buffer 2 unsealed fresh writes via 1-RTT direct WAL.
    for i in 1..=2 {
        let (b, d) = make_batch(uuid::Uuid::new_v4().to_string(), &format!("fresh-{i}"));
        let t = runtime
            .commit_slot_fresh(&id, &writer, &b, &d)
            .await
            .unwrap();
        assert_eq!((t.first_sequence, t.last_sequence), (i, i));
    }

    // Caller-supplied idempotency write (fresh_request = false) flushes seq 1..=2
    // and records a full RequestRecord receipt at seq 3.
    let caller_id = "caller-idem-key-1".to_string();
    let (caller_batch, caller_digest) = make_batch(caller_id.clone(), "caller-3");
    let caller_token = runtime
        .commit_slot(&id, &writer, &caller_batch, &caller_digest)
        .await
        .unwrap();
    assert_eq!(
        (caller_token.first_sequence, caller_token.last_sequence),
        (3, 3)
    );
    assert_eq!(
        runtime
            .lookup_request(&id, &caller_id, &caller_digest)
            .await
            .unwrap(),
        Some(caller_token.clone())
    );

    // Exact replay returns the original token without incrementing sequence.
    let replay = runtime
        .commit_slot(&id, &writer, &caller_batch, &caller_digest)
        .await
        .unwrap();
    assert_eq!(replay, caller_token);
    assert_eq!(runtime.snapshot(&id).await.unwrap().cursor, 3);

    // Conflicting payload with the same caller idempotency key is rejected.
    let (conflict_batch, conflict_digest) = make_batch(caller_id, "caller-different");
    let err = runtime
        .commit_slot(&id, &writer, &conflict_batch, &conflict_digest)
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::IdempotencyConflict));
}

#[tokio::test]
async fn collapsed_direct_wal_reloads_compacted_base_when_cut_capacity_reached() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut runtime = SlotRuntime::new(shared.clone(), "collapsed_cap", None, false).unwrap();
    runtime.create_first = true;
    runtime.published_writer_base_cache = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 16;

    let mut compactor = SlotRuntime::new(shared, "collapsed_cap", None, false).unwrap();
    compactor.create_first = true;
    compactor.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    // 1 initial fence + 255 data slots reaches MAX_CUT_MEMBERS (256) and triggers rollup.
    let limit = MAX_CUT_MEMBERS - 1;
    for i in 1..=limit {
        let (b, d) = make_batch(&format!("cap-{i}"));
        let t = runtime
            .commit_slot_fresh(&id, &writer, &b, &d)
            .await
            .unwrap();
        assert_eq!((t.first_sequence, t.last_sequence), (i as u64, i as u64));
    }

    // Next write sees cut capacity reached and returns CUT_MEMBER_CAPACITY while keeping writer cached.
    let (b_blocked, d_blocked) = make_batch("cap-blocked");
    let err = runtime
        .commit_slot_fresh(&id, &writer, &b_blocked, &d_blocked)
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        CommitError::Capacity(ref reason) if reason == CUT_MEMBER_CAPACITY
    ));

    // Independent compactor publishes a manifest and compacts out all 255 sealed batches.
    compactor
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: limit as u64,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                        id.tenant,
                        id.index,
                        uuid::Uuid::new_v4()
                    ),
                    sha256: "a".repeat(64),
                    bytes: 32,
                },
            },
        })
        .await
        .unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    compactor.compact_current(&id, &ticket).await.unwrap();

    // Stale writer reloads the compacted base via load_writer and unblocks immediately.
    let (b_next, d_next) = make_batch("cap-after-compact");
    let token = runtime
        .commit_slot_fresh(&id, &writer, &b_next, &d_next)
        .await
        .unwrap();
    assert_eq!(
        (token.first_sequence, token.last_sequence),
        ((limit + 1) as u64, (limit + 1) as u64)
    );
    assert_eq!(
        runtime.snapshot(&id).await.unwrap().cursor,
        (limit + 1) as u64
    );
}

#[tokio::test]
async fn collapsed_tail_wave_probe_discovers_twelve_unsealed_slots_and_caches_headers() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct SlotGetCounter {
        inner: Arc<InMemory>,
        slot_gets: AtomicUsize,
    }

    impl std::fmt::Display for SlotGetCounter {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SlotGetCounter")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for SlotGetCounter {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if location.as_ref().contains("/wal/slots/") {
                self.slot_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "wave_12", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 16;

    let reader_store = Arc::new(SlotGetCounter {
        inner: shared,
        slot_gets: AtomicUsize::new(0),
    });
    let mut remote_reader = SlotRuntime::new(reader_store.clone(), "wave_12", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();

    for i in 1..=12u64 {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete {
                key: format!("w-{i}"),
            }],
        };
        let d = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        writer_runtime
            .commit_slot_fresh(&id, &writer, &b, &d)
            .await
            .unwrap();
    }

    // Cold reader probes 4 then 8 (and trailing probe wave) to discover all 12 slots in order.
    let snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(snap.cursor, 12);
    assert_eq!(snap.wal.len(), 12);
    for (idx, wal) in snap.wal.iter().enumerate() {
        let seq = (idx + 1) as u64;
        assert_eq!(
            (wal.token.first_sequence, wal.token.last_sequence),
            (seq, seq)
        );
    }

    // Second snapshot drains all 12 from slot_header_cache and probes only 1 trailing 404.
    reader_store.slot_gets.store(0, Ordering::SeqCst);
    let warm_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(warm_snap.cursor, 12);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn collapsed_tail_wave_probe_stops_on_gap_without_caching_later_slot() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "wave_gap", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 16;

    let mut remote_reader = SlotRuntime::new(shared.clone(), "wave_gap", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();

    for i in 1..=4u64 {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete {
                key: format!("gap-{i}"),
            }],
        };
        let d = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        writer_runtime
            .commit_slot_fresh(&id, &writer, &b, &d)
            .await
            .unwrap();
    }

    // Delete the 3rd unsealed slot (ordinal 4) while keeping the 4th unsealed slot (ordinal 5).
    let full_snap = writer_runtime.snapshot(&id).await.unwrap();
    assert_eq!(full_snap.wal.len(), 4);
    let missing_key = object_store::path::Path::from(full_snap.wal[2].object.key.as_str());
    let skipped_ordinal = full_snap.wal[3].slot.unwrap();
    shared.delete(&missing_key).await.unwrap();

    let snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(snap.cursor, 2);
    assert_eq!(snap.wal.len(), 2);
    let cache = remote_reader
        .slot_header_cache
        .read()
        .expect("slot_header_cache read");
    assert!(cache.contains_key(&(id.clone(), full_snap.wal[0].slot.unwrap())));
    assert!(cache.contains_key(&(id.clone(), full_snap.wal[1].slot.unwrap())));
    assert!(!cache.contains_key(&(id, skipped_ordinal)));
}

#[tokio::test]
async fn collapsed_tail_wave_probe_evicts_and_reloads_on_fence_takeover() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    #[derive(Debug)]
    struct PauseOnTrailingSlotStore {
        inner: Arc<InMemory>,
        target_suffix: OnceLock<String>,
        armed: AtomicBool,
        entered: Notify,
        release: Notify,
    }

    impl std::fmt::Display for PauseOnTrailingSlotStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("PauseOnTrailingSlotStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for PauseOnTrailingSlotStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if self
                .target_suffix
                .get()
                .is_some_and(|suffix| location.as_ref().ends_with(suffix))
                && self.armed.swap(false, Ordering::SeqCst)
            {
                self.entered.notify_one();
                self.release.notified().await;
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let mut runtime_a = SlotRuntime::new(shared.clone(), "wave_fence", None, false).unwrap();
    runtime_a.create_first = true;
    runtime_a.collapsed_direct_wal = true;
    runtime_a.collapsed_rollup_interval = 16;

    let mut runtime_b = SlotRuntime::new(shared.clone(), "wave_fence", None, false).unwrap();
    runtime_b.create_first = true;
    runtime_b.collapsed_direct_wal = true;
    runtime_b.collapsed_rollup_interval = 16;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let reader_store = Arc::new(PauseOnTrailingSlotStore {
        inner: shared,
        target_suffix: OnceLock::new(),
        armed: AtomicBool::new(false),
        entered: Notify::new(),
        release: Notify::new(),
    });
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "wave_fence", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime_a.create_index(&id, &schema).await.unwrap();
    let writer_a = runtime_a.claim_writer(&id, "writer-a").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    for i in 1..=2 {
        let (b, d) = make_batch(&format!("fence-a-{i}"));
        runtime_a
            .commit_slot_fresh(&id, &writer_a, &b, &d)
            .await
            .unwrap();
    }
    let first_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(first_snap.cursor, 2);
    let trailing_slot = first_snap.wal.last().unwrap().slot.unwrap() + 1;
    reader_store
        .target_suffix
        .set(layout::slot_key(&id, trailing_slot).unwrap())
        .unwrap();

    // Arm pause right as remote_reader begins probing the uncached trailing slot under writer-a.
    reader_store.armed.store(true, Ordering::SeqCst);
    let remote_reader = Arc::new(remote_reader);
    let reader_task = {
        let remote_reader = remote_reader.clone();
        let id = id.clone();
        tokio::spawn(async move { remote_reader.snapshot(&id).await })
    };
    tokio::time::timeout(Duration::from_secs(5), reader_store.entered.notified())
        .await
        .expect("timed out waiting for trailing slot probe");

    // Take over with writer-b (writes Fence at trailing_slot) and commit seq 3 at trailing_slot + 1.
    let writer_b = runtime_b.claim_writer(&id, "writer-b").await.unwrap();
    let (b3, d3) = make_batch("fence-b-3");
    let t3 = runtime_b
        .commit_slot_fresh(&id, &writer_b, &b3, &d3)
        .await
        .unwrap();
    assert_eq!((t3.first_sequence, t3.last_sequence), (3, 3));

    reader_store.release.notify_one();
    let snap = tokio::time::timeout(Duration::from_secs(5), reader_task)
        .await
        .expect("timed out waiting for snapshot reload")
        .unwrap()
        .unwrap();
    assert_eq!(snap.cursor, 3);
    assert_eq!(snap.wal.len(), 3);
}

#[tokio::test]
async fn collapsed_direct_wal_slot_closure_allows_absent_request_records_while_non_collapsed_rejects()
 {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut runtime = SlotRuntime::new(shared.clone(), "closure_collapsed", None, false).unwrap();
    runtime.create_first = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 2;

    let strict_reader = SlotRuntime::new(shared, "closure_collapsed", None, false).unwrap();
    assert!(!strict_reader.collapsed_direct_wal);

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    for i in 1..=2 {
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete {
                key: format!("k-{i}"),
            }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        runtime
            .commit_slot_fresh(&id, &writer, &batch, &digest)
            .await
            .unwrap();
    }

    // Collapsed runtime accepts sealed direct-WAL CutMembers without per-request records.
    let closure = runtime.slot_closure(&id).await.unwrap();
    assert_eq!(closure.requests.len(), 2);
    for evidence in &closure.requests {
        assert!(matches!(
            evidence.member,
            CutMember::Data {
                disposition: DataDisposition::Included,
                ..
            }
        ));
        assert!(evidence.record.is_none());
        assert!(evidence.cut.is_none());
    }

    // Non-collapsed runtime continues rejecting missing Included request records.
    let err = strict_reader.slot_closure(&id).await.unwrap_err();
    assert!(matches!(
        err,
        CommitError::Corrupt(ref reason) if reason == "included request record is missing"
    ));
}

#[tokio::test]
async fn async_collapsed_rollup_acks_foreground_write_before_background_seal_completes() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Default)]
    struct BarrierState {
        block_cuts: AtomicBool,
        slot_puts: AtomicUsize,
        cut_puts: AtomicUsize,
        root_puts: AtomicUsize,
        control_puts: AtomicUsize,
        cut_entered: tokio::sync::Notify,
        release_cuts: tokio::sync::Notify,
    }

    struct BarrierStore {
        inner: Arc<InMemory>,
        state: Arc<BarrierState>,
    }

    impl std::fmt::Debug for BarrierStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("BarrierStore").finish_non_exhaustive()
        }
    }

    impl std::fmt::Display for BarrierStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("BarrierStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for BarrierStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            let path = location.as_ref();
            if path.contains("/wal/slots/") {
                self.state.slot_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                if self.state.block_cuts.load(Ordering::SeqCst) {
                    self.state.cut_entered.notify_waiters();
                    self.state.release_cuts.notified().await;
                }
                self.state.cut_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.state.root_puts.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-control") {
                self.state.control_puts.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let barrier = Arc::new(BarrierState::default());
    let writer_store = Arc::new(BarrierStore {
        inner: shared.clone(),
        state: barrier.clone(),
    });
    let mut runtime =
        SlotRuntime::new(writer_store, "async_collapsed_barrier", None, false).unwrap();
    runtime.create_first = true;
    runtime.published_writer_base_cache = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 4;
    runtime.async_collapsed_rollup = true;
    let runtime = Arc::new(runtime);

    let mut remote_reader =
        SlotRuntime::new(shared.clone(), "async_collapsed_barrier", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer-a").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    barrier.slot_puts.store(0, Ordering::SeqCst);
    barrier.cut_puts.store(0, Ordering::SeqCst);
    barrier.root_puts.store(0, Ordering::SeqCst);
    barrier.control_puts.store(0, Ordering::SeqCst);

    for i in 1..=3 {
        let (b, d) = make_batch(&format!("k-{i}"));
        let tok = runtime
            .commit_slot_fresh_arc(&id, &writer, &b, &d)
            .await
            .unwrap();
        assert_eq!((tok.first_sequence, tok.last_sequence), (i, i));
    }

    // Arm the /slot-cuts/ barrier before the 4th write triggers the rollup.
    barrier.block_cuts.store(true, Ordering::SeqCst);
    let (b4, d4) = make_batch("k-4");
    let t4 = tokio::time::timeout(
        Duration::from_secs(2),
        runtime.commit_slot_fresh_arc(&id, &writer, &b4, &d4),
    )
    .await
    .expect("4th write must ACK before background cut PUT finishes")
    .unwrap();
    assert_eq!((t4.first_sequence, t4.last_sequence), (4, 4));
    assert_eq!(barrier.slot_puts.load(Ordering::SeqCst), 4);
    assert_eq!(barrier.cut_puts.load(Ordering::SeqCst), 0);

    // Background rollup reaches /slot-cuts/ PUT while foreground write already returned.
    tokio::time::timeout(Duration::from_secs(2), barrier.cut_entered.notified())
        .await
        .expect("background rollup should start /slot-cuts/ PUT");

    // Strong remote reader immediately observes all 4 writes via tail probing before seal lands.
    let strong_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(strong_snap.cursor, 4);
    assert_eq!(strong_snap.wal.len(), 4);

    // Release barrier and wait for background seal to finish.
    barrier.block_cuts.store(false, Ordering::SeqCst);
    barrier.release_cuts.notify_waiters();
    let mut sealed = false;
    for _ in 0..200 {
        let inflight = !runtime.collapsed_rollup_inflight.lock().unwrap().is_empty();
        let unsealed = runtime
            .collapsed_writers
            .lock()
            .await
            .get(&id)
            .map(|w| w.unsealed.len());
        if !inflight && unsealed == Some(0) && barrier.control_puts.load(Ordering::SeqCst) == 1 {
            sealed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(sealed, "background rollup should seal all 4 slots cleanly");
    assert_eq!(barrier.cut_puts.load(Ordering::SeqCst), 1);
    assert_eq!(barrier.root_puts.load(Ordering::SeqCst), 1);
    assert_eq!(barrier.control_puts.load(Ordering::SeqCst), 1);

    // Subsequent writer takeover and write preserve RPO=0.
    let (b5, d5) = make_batch("k-5");
    let t5 = runtime
        .commit_slot_fresh_arc(&id, &writer, &b5, &d5)
        .await
        .unwrap();
    assert_eq!((t5.first_sequence, t5.last_sequence), (5, 5));

    let mut successor = SlotRuntime::new(shared, "async_collapsed_barrier", None, false).unwrap();
    successor.collapsed_direct_wal = true;
    successor.async_collapsed_rollup = true;
    let successor = Arc::new(successor);
    let writer_b = successor.claim_writer(&id, "writer-b").await.unwrap();
    let (b6, d6) = make_batch("k-6");
    let t6 = successor
        .commit_slot_fresh_arc(&id, &writer_b, &b6, &d6)
        .await
        .unwrap();
    assert_eq!((t6.first_sequence, t6.last_sequence), (6, 6));
    let final_snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(final_snap.cursor, 6);
    assert_eq!(final_snap.wal.len(), 6);
}

#[tokio::test]
async fn async_collapsed_rollup_falls_back_to_sync_at_double_interval_safety_cap() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CapStore {
        inner: Arc<InMemory>,
        fail_cuts: AtomicBool,
        block_cuts: AtomicBool,
        cut_puts: AtomicUsize,
        cut_entered: tokio::sync::Notify,
        release_cuts: tokio::sync::Notify,
    }

    impl std::fmt::Debug for CapStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CapStore").finish_non_exhaustive()
        }
    }

    impl std::fmt::Display for CapStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CapStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CapStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            if location.as_ref().contains("/slot-cuts/") {
                if self.fail_cuts.load(Ordering::SeqCst) {
                    return Err(object_store::Error::Generic {
                        store: "CapStore",
                        source: "transient rollup error".into(),
                    });
                }
                if self.block_cuts.load(Ordering::SeqCst) {
                    self.cut_entered.notify_waiters();
                    self.release_cuts.notified().await;
                }
                self.cut_puts.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let cap_store = Arc::new(CapStore {
        inner: shared,
        fail_cuts: AtomicBool::new(false),
        block_cuts: AtomicBool::new(false),
        cut_puts: AtomicUsize::new(0),
        cut_entered: tokio::sync::Notify::new(),
        release_cuts: tokio::sync::Notify::new(),
    });
    let mut runtime =
        SlotRuntime::new(cap_store.clone(), "async_collapsed_cap", None, false).unwrap();
    runtime.create_first = true;
    runtime.published_writer_base_cache = true;
    runtime.collapsed_direct_wal = true;
    runtime.collapsed_rollup_interval = 2;
    runtime.async_collapsed_rollup = true;
    let runtime = Arc::new(runtime);

    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();
    let writer = runtime.claim_writer(&id, "writer").await.unwrap();

    let make_batch = |key: &str| {
        let b = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: key.into() }],
        };
        let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&b).unwrap()));
        (b, digest)
    };

    // Fail transient rollups across writes 2 and 3 so unsealed grows to 3 (< 2 * 2 = 4).
    cap_store.cut_puts.store(0, Ordering::SeqCst);
    cap_store.fail_cuts.store(true, Ordering::SeqCst);
    for i in 1..=3 {
        let (b, d) = make_batch(&format!("k-{i}"));
        let tok = runtime
            .commit_slot_fresh_arc(&id, &writer, &b, &d)
            .await
            .unwrap();
        assert_eq!((tok.first_sequence, tok.last_sequence), (i, i));
        // Wait until any background rollup finishes its failed attempt before the next write.
        for _ in 0..100 {
            if runtime.collapsed_rollup_inflight.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    assert_eq!(cap_store.cut_puts.load(Ordering::SeqCst), 0);
    assert_eq!(
        runtime
            .collapsed_writers
            .lock()
            .await
            .get(&id)
            .map(|w| w.unsealed.len()),
        Some(3)
    );

    // Write #4 hits unsealed.len() == 4 == 2 * interval, forcing synchronous rollup on foreground.
    cap_store.fail_cuts.store(false, Ordering::SeqCst);
    cap_store.block_cuts.store(true, Ordering::SeqCst);
    let (b4, d4) = make_batch("k-4");
    let mut w4 = Box::pin(runtime.commit_slot_fresh_arc(&id, &writer, &b4, &d4));
    tokio::select! {
        res = &mut w4 => panic!("4th write at 2x interval must wait for synchronous rollup, got {res:?}"),
        _ = cap_store.cut_entered.notified() => {}
    }
    cap_store.block_cuts.store(false, Ordering::SeqCst);
    cap_store.release_cuts.notify_waiters();
    let t4 = w4.await.unwrap();
    assert_eq!((t4.first_sequence, t4.last_sequence), (4, 4));
    assert_eq!(cap_store.cut_puts.load(Ordering::SeqCst), 1);
    assert_eq!(
        runtime
            .collapsed_writers
            .lock()
            .await
            .get(&id)
            .map(|w| w.unsealed.len()),
        Some(0)
    );
}

#[tokio::test]
async fn strong_snapshot_and_resource_retirement_reuse_published_base_and_invalidate_on_closure() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct StrongBaseCacheStore {
        inner: Arc<InMemory>,
        control_gets: AtomicUsize,
        cut_gets: AtomicUsize,
        root_gets: AtomicUsize,
    }

    impl std::fmt::Display for StrongBaseCacheStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("StrongBaseCacheStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for StrongBaseCacheStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/slot-control") {
                self.control_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                self.cut_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.root_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let store = Arc::new(StrongBaseCacheStore {
        inner: shared.clone(),
        control_gets: AtomicUsize::new(0),
        cut_gets: AtomicUsize::new(0),
        root_gets: AtomicUsize::new(0),
    });
    let metadata = crate::ObjectMetadata::new(store.clone(), "strong_base_cache", None)
        .unwrap()
        .with_production_defaults();
    let remote = crate::ObjectMetadata::new(shared, "strong_base_cache", None)
        .unwrap()
        .with_production_defaults();

    let id = IndexId {
        tenant: "tenant".into(),
        index: "local-close".into(),
    };
    let remote_id = IndexId {
        tenant: "tenant".into(),
        index: "remote-close".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for target in [&id, &remote_id] {
        metadata.create_index(target, &schema).await.unwrap();
        let writer = metadata.slots.claim_writer(target, "writer").await.unwrap();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: target.clone(),
            schema_version: schema.version,
            request_id: uuid::Uuid::new_v4().to_string(),
            mutations: vec![Mutation::Delete { key: "k1".into() }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        metadata
            .slots
            .commit_slot(target, &writer, &batch, &digest)
            .await
            .unwrap();
        // Warm published_bases via strong collapsed-tail load + resource_retirement.
        let loaded = metadata
            .slots
            .load_snapshot_with_collapsed_tail(target)
            .await
            .unwrap();
        assert_eq!(loaded.state.cursor, 1);
        assert!(
            metadata
                .resource_retirement(target)
                .await
                .unwrap()
                .is_none()
        );
    }

    store.control_gets.store(0, Ordering::SeqCst);
    store.cut_gets.store(0, Ordering::SeqCst);
    store.root_gets.store(0, Ordering::SeqCst);
    for _ in 0..3 {
        let loaded = metadata
            .slots
            .load_snapshot_with_collapsed_tail(&id)
            .await
            .unwrap();
        assert_eq!(loaded.state.cursor, 1);
        assert!(metadata.resource_retirement(&id).await.unwrap().is_none());
    }
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 6);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 0);
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .contains_key(&id)
    );

    // Local closure invalidates published_bases and immediately makes resource_retirement observe Some(_).
    metadata.retire_resource(&id).await.unwrap();
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .get(&id)
            .is_none()
    );
    assert!(metadata.resource_retirement(&id).await.unwrap().is_some());
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .get(&id)
            .is_none()
    );

    // Remote closure updates slot-control behind this runtime's cache; resource_retirement
    // immediately observes Some(_) and clears the stale published_bases entry.
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .contains_key(&remote_id)
    );
    remote.retire_resource(&remote_id).await.unwrap();
    assert!(
        metadata
            .resource_retirement(&remote_id)
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .get(&remote_id)
            .is_none()
    );
}

#[tokio::test]
async fn unallocated_snapshot_and_resource_retirement_hit_published_base_cache_and_detect_closure()
{
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct UnallocatedCacheStore {
        inner: Arc<InMemory>,
        control_gets: AtomicUsize,
        cut_gets: AtomicUsize,
        root_gets: AtomicUsize,
    }

    impl std::fmt::Display for UnallocatedCacheStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("UnallocatedCacheStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for UnallocatedCacheStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let path = location.as_ref();
            if path.contains("/slot-control") {
                self.control_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-cuts/") {
                self.cut_gets.fetch_add(1, Ordering::SeqCst);
            } else if path.contains("/slot-roots/") {
                self.root_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let store = Arc::new(UnallocatedCacheStore {
        inner: shared.clone(),
        control_gets: AtomicUsize::new(0),
        cut_gets: AtomicUsize::new(0),
        root_gets: AtomicUsize::new(0),
    });
    let metadata = crate::ObjectMetadata::new(store.clone(), "unallocated_base_cache", None)
        .unwrap()
        .with_production_defaults();
    let remote = crate::ObjectMetadata::new(shared, "unallocated_base_cache", None)
        .unwrap()
        .with_production_defaults();

    let id = IndexId {
        tenant: "tenant".into(),
        index: "unallocated-local".into(),
    };
    let remote_id = IndexId {
        tenant: "tenant".into(),
        index: "unallocated-remote".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for target in [&id, &remote_id] {
        metadata.create_index(target, &schema).await.unwrap();
        // Warm published_bases via snapshot + resource_retirement without claiming an API writer.
        let snap = metadata.snapshot(target).await.unwrap();
        assert_eq!(snap.cursor, 0);
        assert!(
            metadata
                .resource_retirement(target)
                .await
                .unwrap()
                .is_none()
        );
    }

    store.control_gets.store(0, Ordering::SeqCst);
    store.cut_gets.store(0, Ordering::SeqCst);
    store.root_gets.store(0, Ordering::SeqCst);
    for _ in 0..3 {
        let snap = metadata.snapshot(&id).await.unwrap();
        assert_eq!(snap.cursor, 0);
        assert!(metadata.resource_retirement(&id).await.unwrap().is_none());
    }
    // Each iteration performs 2 control GETs in snapshot (due to index_initializer's unsealed
    // fence at slot 1 triggering 1 reload) + 1 control GET in resource_retirement, and 0 cut/root GETs.
    assert_eq!(store.control_gets.load(Ordering::SeqCst), 9);
    assert_eq!(store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.root_gets.load(Ordering::SeqCst), 0);
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .contains_key(&id)
    );

    // Local closure clears published_bases and immediately makes resource_retirement and snapshot detect closure.
    metadata.retire_resource(&id).await.unwrap();
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .get(&id)
            .is_none()
    );
    assert!(metadata.resource_retirement(&id).await.unwrap().is_some());
    assert!(matches!(
        metadata.snapshot(&id).await,
        Err(CommitError::NotFound)
    ));

    // Remote closure invalidates the cached published_bases entry and is observed immediately.
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .contains_key(&remote_id)
    );
    remote.retire_resource(&remote_id).await.unwrap();
    assert!(
        metadata
            .resource_retirement(&remote_id)
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        metadata
            .slots
            .published_bases
            .read()
            .expect("published_bases read")
            .get(&remote_id)
            .is_none()
    );
    assert!(matches!(
        metadata.snapshot(&remote_id).await,
        Err(CommitError::NotFound)
    ));
}

#[tokio::test]
async fn collapsed_tail_uncached_empty_probes_single_slot_and_published_base_cache_holds_over_128()
{
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct SlotGetCounter {
        inner: Arc<InMemory>,
        slot_gets: AtomicUsize,
    }

    impl std::fmt::Display for SlotGetCounter {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SlotGetCounter")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for SlotGetCounter {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if location.as_ref().contains("/wal/slots/") {
                self.slot_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    assert_eq!(MAX_PUBLISHED_WRITER_BASE_CACHE, 2048);

    let shared = Arc::new(InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "wave_empty", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;

    let reader_store = Arc::new(SlotGetCounter {
        inner: shared,
        slot_gets: AtomicUsize::new(0),
    });
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "wave_empty", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let id = IndexId {
        tenant: "tenant".into(),
        index: "empty-tail".into(),
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let _writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();

    // Uncached empty collapsed-tail probe issues 1 slot GET (not 4).
    let snap = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(snap.cursor, 0);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 1);

    // Cache holds > 128 published bases without evicting.
    let template = remote_reader.load_published_base(&id).await.unwrap();
    let base = SlotRuntime::build_published_base_from_loaded(&template).unwrap();
    for i in 0..200usize {
        let extra = IndexId {
            tenant: "tenant".into(),
            index: format!("idx-{i}"),
        };
        remote_reader
            .insert_published_base(&extra, Arc::clone(&base))
            .await;
    }
    assert_eq!(
        remote_reader
            .published_bases
            .read()
            .expect("published_bases read")
            .len(),
        201
    );
}

#[tokio::test]
async fn with_read_backend_routes_reads_and_preserves_inventory_reader() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<InMemory>,
        gets: AtomicUsize,
        puts: AtomicUsize,
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts.fetch_add(1, Ordering::SeqCst);
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let write_backend = Arc::new(CountingStore {
        inner: shared.clone(),
        gets: AtomicUsize::new(0),
        puts: AtomicUsize::new(0),
    });
    let read_backend = Arc::new(CountingStore {
        inner: shared,
        gets: AtomicUsize::new(0),
        puts: AtomicUsize::new(0),
    });

    let metadata = crate::ObjectMetadata::new(write_backend.clone(), "read_backend_ns", None)
        .unwrap()
        .with_read_backend(read_backend.clone());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    assert!(write_backend.puts.load(Ordering::SeqCst) > 0);
    assert_eq!(read_backend.puts.load(Ordering::SeqCst), 0);

    write_backend.gets.store(0, Ordering::SeqCst);
    read_backend.gets.store(0, Ordering::SeqCst);
    let snap = metadata.snapshot(&id).await.unwrap();
    assert_eq!(snap.cursor, 0);
    assert_eq!(read_backend.gets.load(Ordering::SeqCst), 4);
    assert_eq!(write_backend.gets.load(Ordering::SeqCst), 0);

    // SlotClaims::with_read_backend routes lease reads through read_backend and writes to write_backend.
    let claims = crate::SlotClaims::new(write_backend.clone(), "read_backend_ns", None)
        .unwrap()
        .with_read_backend(read_backend.clone());
    write_backend.gets.store(0, Ordering::SeqCst);
    read_backend.gets.store(0, Ordering::SeqCst);
    let _ = claims
        .acquire_writer_lease(&id, "w", "ep", 10, 1000)
        .await
        .unwrap();
    assert_eq!(read_backend.gets.load(Ordering::SeqCst), 1);
    assert_eq!(write_backend.gets.load(Ordering::SeqCst), 0);
    write_backend.gets.store(0, Ordering::SeqCst);
    read_backend.gets.store(0, Ordering::SeqCst);
    assert!(claims.read_writer_lease(&id).await.unwrap().is_some());
    assert_eq!(read_backend.gets.load(Ordering::SeqCst), 1);
    assert_eq!(write_backend.gets.load(Ordering::SeqCst), 0);

    // inventory_reader preserves read_backend on both state and claims.state.
    let reader = metadata
        .slots
        .inventory_reader(Arc::new(
            super::super::inventory::InventoryBudget::new_for_test(),
        ))
        .unwrap();
    write_backend.gets.store(0, Ordering::SeqCst);
    read_backend.gets.store(0, Ordering::SeqCst);
    assert!(reader.state.read(&id, CONTROL).await.unwrap().is_some());
    assert!(
        reader
            .claims
            .state
            .read(&id, CONTROL)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(read_backend.gets.load(Ordering::SeqCst), 2);
    assert_eq!(write_backend.gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn with_read_backend_routes_collapsed_tail_and_observe_slot_while_keeping_conditional_puts_on_backend()
 {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMode,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
    };

    #[derive(Debug)]
    struct RecordingStore {
        inner: Arc<InMemory>,
        gets: std::sync::Mutex<Vec<String>>,
        puts: std::sync::Mutex<Vec<(String, bool)>>,
    }

    impl std::fmt::Display for RecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("RecordingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RecordingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts
                .lock()
                .unwrap()
                .push((location.to_string(), matches!(opts.mode, PutMode::Create)));
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.lock().unwrap().push(location.to_string());
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared = Arc::new(InMemory::new());
    let write_backend = Arc::new(RecordingStore {
        inner: shared.clone(),
        gets: std::sync::Mutex::new(Vec::new()),
        puts: std::sync::Mutex::new(Vec::new()),
    });
    let read_backend = Arc::new(RecordingStore {
        inner: shared,
        gets: std::sync::Mutex::new(Vec::new()),
        puts: std::sync::Mutex::new(Vec::new()),
    });

    let writer = crate::ObjectMetadata::new(write_backend.clone(), "collapsed_read_routing", None)
        .unwrap()
        .with_collapsed_direct_wal(true)
        .with_collapsed_rollup_interval(2)
        .with_read_backend(read_backend.clone());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "collapsed-idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer.create_index(&id, &schema).await.unwrap();
    let token = writer.claim_writer(&id, "writer").await.unwrap();
    for seq in 0..3 {
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: format!("req-{seq}"),
            mutations: vec![Mutation::Delete {
                key: format!("k-{seq}"),
            }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        if seq == 2 {
            // Confirm the final unsealed collapsed-tail write issues only a conditional slot PUT.
            write_backend.puts.lock().unwrap().clear();
        }
        writer
            .commit_slot_fresh(&id, &token, &batch, &digest)
            .await
            .unwrap();
        if seq == 1 {
            let rollup_puts = write_backend.puts.lock().unwrap().clone();
            assert!(
                rollup_puts
                    .iter()
                    .any(|(path, is_create)| *is_create && path.contains("/wal/slots/")),
                "expected conditional slot PUT on write_backend, got {rollup_puts:?}"
            );
            assert!(
                rollup_puts
                    .iter()
                    .any(|(path, is_create)| *is_create && path.contains("/slot-cuts/")),
                "expected conditional cut PUT on write_backend, got {rollup_puts:?}"
            );
            assert!(
                rollup_puts
                    .iter()
                    .any(|(path, is_create)| *is_create && path.contains("/slot-roots/")),
                "expected conditional root PUT on write_backend, got {rollup_puts:?}"
            );
        } else if seq == 2 {
            let tail_puts = write_backend.puts.lock().unwrap().clone();
            assert_eq!(
                tail_puts.len(),
                1,
                "expected 1-RTT slot PUT, got {tail_puts:?}"
            );
            assert!(tail_puts[0].1 && tail_puts[0].0.contains("/wal/slots/"));
        }
    }

    assert!(read_backend.puts.lock().unwrap().is_empty());

    write_backend.gets.lock().unwrap().clear();
    read_backend.gets.lock().unwrap().clear();

    let reader = crate::ObjectMetadata::new(write_backend.clone(), "collapsed_read_routing", None)
        .unwrap()
        .with_collapsed_direct_wal(true)
        .with_read_backend(read_backend.clone());
    let snap = reader.snapshot(&id).await.unwrap();
    assert_eq!(snap.cursor, 3);
    assert_eq!(snap.wal.len(), 3);

    assert!(
        write_backend.gets.lock().unwrap().is_empty(),
        "expected no GETs on write_backend during collapsed snapshot"
    );
    let read_gets = read_backend.gets.lock().unwrap().clone();
    assert!(
        read_gets.iter().any(|path| path.contains("/wal/slots/")),
        "expected collapsed-tail slot GETs on read_backend, got {read_gets:?}"
    );
    assert!(
        read_gets.iter().any(|path| path.contains("/slot-cuts/")),
        "expected cut GET on read_backend, got {read_gets:?}"
    );
    assert!(
        read_gets.iter().any(|path| path.contains("/slot-roots/")),
        "expected root GET on read_backend, got {read_gets:?}"
    );

    write_backend.gets.lock().unwrap().clear();
    read_backend.gets.lock().unwrap().clear();
    assert!(
        reader
            .slots
            .claims
            .blobs
            .observe_slot(&id, 1)
            .await
            .unwrap()
            .is_some()
    );
    assert!(write_backend.gets.lock().unwrap().is_empty());
    assert_eq!(read_backend.gets.lock().unwrap().len(), 1);
    assert!(read_backend.puts.lock().unwrap().is_empty());
}

#[derive(Debug)]
struct SpeculativeSnapshotTestStore {
    inner: Arc<object_store::memory::InMemory>,
    control_gets: std::sync::atomic::AtomicUsize,
    control_completed: std::sync::atomic::AtomicUsize,
    head_gets: std::sync::atomic::AtomicUsize,
    slot_gets: std::sync::atomic::AtomicUsize,
    slot_completed: std::sync::atomic::AtomicUsize,
    cut_gets: std::sync::atomic::AtomicUsize,
    root_gets: std::sync::atomic::AtomicUsize,
    slot_get_paths: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    overlap_barrier: std::sync::Mutex<Option<Arc<tokio::sync::Barrier>>>,
    pause_control: std::sync::atomic::AtomicBool,
    control_entered: tokio::sync::Notify,
    control_release: tokio::sync::Notify,
    pause_slot_suffix: std::sync::Mutex<Option<String>>,
    slot_entered: tokio::sync::Notify,
    slot_release: tokio::sync::Notify,
}

impl SpeculativeSnapshotTestStore {
    fn new(inner: Arc<object_store::memory::InMemory>) -> Self {
        Self {
            inner,
            control_gets: std::sync::atomic::AtomicUsize::new(0),
            control_completed: std::sync::atomic::AtomicUsize::new(0),
            head_gets: std::sync::atomic::AtomicUsize::new(0),
            slot_gets: std::sync::atomic::AtomicUsize::new(0),
            slot_completed: std::sync::atomic::AtomicUsize::new(0),
            cut_gets: std::sync::atomic::AtomicUsize::new(0),
            root_gets: std::sync::atomic::AtomicUsize::new(0),
            slot_get_paths: std::sync::Mutex::new(std::collections::HashMap::new()),
            overlap_barrier: std::sync::Mutex::new(None),
            pause_control: std::sync::atomic::AtomicBool::new(false),
            control_entered: tokio::sync::Notify::new(),
            control_release: tokio::sync::Notify::new(),
            pause_slot_suffix: std::sync::Mutex::new(None),
            slot_entered: tokio::sync::Notify::new(),
            slot_release: tokio::sync::Notify::new(),
        }
    }

    fn reset_counts(&self) {
        self.control_gets.store(0, Ordering::SeqCst);
        self.control_completed.store(0, Ordering::SeqCst);
        self.head_gets.store(0, Ordering::SeqCst);
        self.slot_gets.store(0, Ordering::SeqCst);
        self.slot_completed.store(0, Ordering::SeqCst);
        self.cut_gets.store(0, Ordering::SeqCst);
        self.root_gets.store(0, Ordering::SeqCst);
        self.slot_get_paths.lock().unwrap().clear();
    }

    fn slot_get_count_for(&self, id: &IndexId, ordinal: u64) -> usize {
        let key = layout::slot_key(id, ordinal).unwrap();
        self.slot_get_paths
            .lock()
            .unwrap()
            .iter()
            .filter(|(path, _)| path.ends_with(&key))
            .map(|(_, count)| *count)
            .sum()
    }
}

impl std::fmt::Display for SpeculativeSnapshotTestStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpeculativeSnapshotTestStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for SpeculativeSnapshotTestStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let path = location.as_ref();
        let is_control = path.contains("/slot-control/");
        let is_head = path.contains("/head/");
        let is_slot = path.contains("/wal/slots/");
        if is_control {
            self.control_gets.fetch_add(1, Ordering::SeqCst);
        } else if is_head {
            self.head_gets.fetch_add(1, Ordering::SeqCst);
        } else if is_slot {
            self.slot_gets.fetch_add(1, Ordering::SeqCst);
            *self
                .slot_get_paths
                .lock()
                .unwrap()
                .entry(path.to_owned())
                .or_default() += 1;
        } else if path.contains("/slot-cuts/") {
            self.cut_gets.fetch_add(1, Ordering::SeqCst);
        } else if path.contains("/slot-roots/") {
            self.root_gets.fetch_add(1, Ordering::SeqCst);
        }

        if is_control || is_slot {
            let barrier = self.overlap_barrier.lock().unwrap().clone();
            if let Some(barrier) = barrier {
                barrier.wait().await;
            }
        }
        if is_control && self.pause_control.swap(false, Ordering::SeqCst) {
            self.control_entered.notify_one();
            self.control_release.notified().await;
        }
        if is_slot
            && self
                .pause_slot_suffix
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|suffix| path.ends_with(suffix))
        {
            *self.pause_slot_suffix.lock().unwrap() = None;
            self.slot_entered.notify_one();
            self.slot_release.notified().await;
        }

        let result = self.inner.get_opts(location, options).await;
        if is_control {
            self.control_completed.fetch_add(1, Ordering::SeqCst);
        } else if is_slot {
            self.slot_completed.fetch_add(1, Ordering::SeqCst);
        }
        result
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn make_test_batch(id: &IndexId, schema: &IndexSchema, key: &str) -> (WalBatch, String) {
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: uuid::Uuid::new_v4().to_string(),
        mutations: vec![Mutation::Delete { key: key.into() }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    (batch, digest)
}

#[tokio::test]
async fn snapshot_allocated_cached_base_empty_tail_overlaps_control_and_slot_read_linearizably() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "spec_empty", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 1;

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "spec_empty", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "empty-overlap".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();
    let (b1, d1) = make_test_batch(&id, &schema, "k-1");
    writer_runtime
        .commit_slot_fresh(&id, &writer, &b1, &d1)
        .await
        .unwrap();

    // Warm published_bases with an empty collapsed tail (next_slot = 3).
    let warm = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(warm.cursor, 1);
    assert_eq!(warm.wal.len(), 1);

    // Proof of 1 overlapped RTT: both slot-control and speculative slot-3 GET must meet at barrier.
    reader_store.reset_counts();
    *reader_store.overlap_barrier.lock().unwrap() = Some(Arc::new(tokio::sync::Barrier::new(2)));
    let snap = tokio::time::timeout(Duration::from_secs(2), remote_reader.snapshot(&id))
        .await
        .expect("control and speculative slot GETs must overlap in one round")
        .unwrap();
    *reader_store.overlap_barrier.lock().unwrap() = None;
    assert_eq!(snap.cursor, 1);
    assert_eq!(snap.wal.len(), 1);
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 1);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 1);
    assert_eq!(reader_store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(reader_store.root_gets.load(Ordering::SeqCst), 0);

    // Linearizability: if slot-3 is appended AFTER the speculative 404 completes but BEFORE
    // slot-control returns (with unchanged slot-control), the snapshot linearizes before the write.
    writer_runtime.collapsed_rollup_interval = 16;
    let reader = Arc::new(remote_reader);
    reader_store.reset_counts();
    reader_store.pause_control.store(true, Ordering::SeqCst);
    let reader_task = {
        let reader = Arc::clone(&reader);
        let id = id.clone();
        tokio::spawn(async move { reader.snapshot(&id).await })
    };
    reader_store.control_entered.notified().await;
    // Wait until the overlapped speculative slot-3 GET has finished (returning 404).
    while reader_store.slot_completed.load(Ordering::SeqCst) == 0 {
        tokio::task::yield_now().await;
    }
    let (b2, d2) = make_test_batch(&id, &schema, "k-2");
    writer_runtime
        .commit_slot_fresh(&id, &writer, &b2, &d2)
        .await
        .unwrap();
    reader_store.control_release.notify_one();

    let concurrent_snap = reader_task.await.unwrap().unwrap();
    assert_eq!(concurrent_snap.cursor, 1);
    assert_eq!(reader_store.slot_gets.load(Ordering::SeqCst), 1);

    let after_snap = reader.snapshot(&id).await.unwrap();
    assert_eq!(after_snap.cursor, 2);
    assert_eq!(after_snap.wal.len(), 2);
}

#[tokio::test]
async fn snapshot_allocated_cached_base_reuses_prefetched_direct_wal_slot_for_single_and_multi_slot_tails()
 {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "spec_reuse", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 16;

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "spec_reuse", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };

    // Case 1: 1-slot direct-WAL tail reuses prefetched next_slot without re-fetching it.
    let id1 = IndexId {
        tenant: "tenant".into(),
        index: "single-tail".into(),
    };
    writer_runtime.create_index(&id1, &schema).await.unwrap();
    let writer1 = writer_runtime.claim_writer(&id1, "writer").await.unwrap();
    let warm1 = remote_reader.snapshot(&id1).await.unwrap();
    assert_eq!(warm1.cursor, 0);

    let first_slot_1 = remote_reader
        .peek_cached_published_base(&id1)
        .unwrap()
        .next_slot;

    let (b1, d1) = make_test_batch(&id1, &schema, "s-1");
    writer_runtime
        .commit_slot_fresh(&id1, &writer1, &b1, &d1)
        .await
        .unwrap();

    reader_store.reset_counts();
    let snap1 = remote_reader.snapshot(&id1).await.unwrap();
    assert_eq!(snap1.cursor, 1);
    assert_eq!(snap1.wal.len(), 1);
    assert_eq!(reader_store.slot_get_count_for(&id1, first_slot_1), 1);
    assert_eq!(reader_store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(reader_store.root_gets.load(Ordering::SeqCst), 0);

    // Case 2: multi-slot direct-WAL tail reuses prefetched next_slot once and wave-probes the rest.
    let id2 = IndexId {
        tenant: "tenant".into(),
        index: "multi-tail".into(),
    };
    writer_runtime.create_index(&id2, &schema).await.unwrap();
    let writer2 = writer_runtime.claim_writer(&id2, "writer").await.unwrap();
    let warm2 = remote_reader.snapshot(&id2).await.unwrap();
    assert_eq!(warm2.cursor, 0);
    let first_slot_2 = remote_reader
        .peek_cached_published_base(&id2)
        .unwrap()
        .next_slot;

    for i in 1..=3 {
        let (b, d) = make_test_batch(&id2, &schema, &format!("m-{i}"));
        writer_runtime
            .commit_slot_fresh(&id2, &writer2, &b, &d)
            .await
            .unwrap();
    }

    reader_store.reset_counts();
    let snap2 = remote_reader.snapshot(&id2).await.unwrap();
    assert_eq!(snap2.cursor, 3);
    assert_eq!(snap2.wal.len(), 3);
    assert_eq!(reader_store.slot_get_count_for(&id2, first_slot_2), 1);
    assert_eq!(reader_store.slot_get_count_for(&id2, first_slot_2 + 1), 1);
    assert_eq!(reader_store.slot_get_count_for(&id2, first_slot_2 + 2), 1);
    assert_eq!(reader_store.cut_gets.load(Ordering::SeqCst), 0);
    assert_eq!(reader_store.root_gets.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn snapshot_allocated_cached_base_invalidates_stale_speculative_slot_when_control_advances() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut writer_runtime = SlotRuntime::new(shared.clone(), "spec_stale", None, false).unwrap();
    writer_runtime.create_first = true;
    writer_runtime.collapsed_direct_wal = true;
    writer_runtime.collapsed_rollup_interval = 1;

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "spec_stale", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "advance-control".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    writer_runtime.create_index(&id, &schema).await.unwrap();
    let writer = writer_runtime.claim_writer(&id, "writer").await.unwrap();

    // Warm reader on Base_A (next_slot = 2).
    let warm = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(warm.cursor, 0);

    let reader = Arc::new(remote_reader);
    reader_store.reset_counts();
    reader_store.pause_control.store(true, Ordering::SeqCst);
    let reader_task = {
        let reader = Arc::clone(&reader);
        let id = id.clone();
        tokio::spawn(async move { reader.snapshot(&id).await })
    };
    reader_store.control_entered.notified().await;
    // Ensure the speculative GET on slot 2 completed against the pre-advance state (404).
    while reader_store.slot_completed.load(Ordering::SeqCst) == 0 {
        tokio::task::yield_now().await;
    }

    // Advance slot-control (rollup seals slot 2) and write an unsealed slot 3.
    let (b1, d1) = make_test_batch(&id, &schema, "adv-1");
    writer_runtime
        .commit_slot_fresh(&id, &writer, &b1, &d1)
        .await
        .unwrap();
    writer_runtime.collapsed_rollup_interval = 16;
    let (b2, d2) = make_test_batch(&id, &schema, "adv-2");
    writer_runtime
        .commit_slot_fresh(&id, &writer, &b2, &d2)
        .await
        .unwrap();

    reader_store.control_release.notify_one();
    let snap = reader_task.await.unwrap().unwrap();
    assert_eq!(snap.cursor, 2);
    assert_eq!(snap.wal.len(), 2);
}

#[tokio::test]
async fn snapshot_allocated_cached_base_reloads_cleanly_on_prefetched_fence_slot() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let mut runtime_a = SlotRuntime::new(shared.clone(), "spec_fence", None, false).unwrap();
    runtime_a.create_first = true;
    runtime_a.collapsed_direct_wal = true;
    runtime_a.collapsed_rollup_interval = 16;

    let mut runtime_b = SlotRuntime::new(shared.clone(), "spec_fence", None, false).unwrap();
    runtime_b.create_first = true;
    runtime_b.collapsed_direct_wal = true;
    runtime_b.collapsed_rollup_interval = 16;

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "spec_fence", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let id = IndexId {
        tenant: "tenant".into(),
        index: "fence-reload".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime_a.create_index(&id, &schema).await.unwrap();
    let _writer_a = runtime_a.claim_writer(&id, "writer-a").await.unwrap();

    // Warm reader on writer-a's Base_A.
    let warm = remote_reader.snapshot(&id).await.unwrap();
    assert_eq!(warm.cursor, 0);
    let fence_slot = remote_reader
        .peek_cached_published_base(&id)
        .unwrap()
        .next_slot;

    // Pause speculative next_slot GET after slot-control has returned Base_A.
    let fence_slot_key = layout::slot_key(&id, fence_slot).unwrap();
    reader_store.reset_counts();
    *reader_store.pause_slot_suffix.lock().unwrap() = Some(fence_slot_key);

    let reader = Arc::new(remote_reader);
    let reader_task = {
        let reader = Arc::clone(&reader);
        let id = id.clone();
        tokio::spawn(async move { reader.snapshot(&id).await })
    };
    tokio::time::timeout(Duration::from_secs(5), reader_store.slot_entered.notified())
        .await
        .expect("reader must enter speculative next_slot probe");
    while reader_store.control_completed.load(Ordering::SeqCst) == 0 {
        tokio::task::yield_now().await;
    }
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 1);

    // Writer-b takes over, writing a Fence at fence_slot and advancing slot-control,
    // then commits an unsealed data batch at fence_slot + 1.
    let writer_b = runtime_b.claim_writer(&id, "writer-b").await.unwrap();
    let (b1, d1) = make_test_batch(&id, &schema, "after-fence");
    runtime_b
        .commit_slot_fresh(&id, &writer_b, &b1, &d1)
        .await
        .unwrap();

    reader_store.slot_release.notify_one();
    let snap = tokio::time::timeout(Duration::from_secs(5), reader_task)
        .await
        .expect("reader snapshot must complete after releasing fence probe")
        .unwrap()
        .unwrap();
    assert_eq!(snap.cursor, 1);
    assert_eq!(snap.wal.len(), 1);
    // Prefetched Fence slot was fetched only once and triggered a clean base reload.
    assert_eq!(reader_store.slot_get_count_for(&id, fence_slot), 1);
    assert_eq!(reader_store.slot_get_count_for(&id, fence_slot + 1), 1);
}

#[tokio::test]
async fn snapshot_retired_state_never_served_from_cached_fast_path() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let writer_meta = crate::ObjectMetadata::new(shared.clone(), "spec_retired", None)
        .unwrap()
        .with_production_defaults();

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "spec_retired", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };

    // Case 1: poisoning published_bases with a retired entry while index is open never returns retired.
    let open_id = IndexId {
        tenant: "tenant".into(),
        index: "open-with-retired-cache".into(),
    };
    writer_meta.create_index(&open_id, &schema).await.unwrap();
    let _writer = writer_meta
        .slots
        .claim_writer(&open_id, "writer")
        .await
        .unwrap();
    let warm = remote_reader.snapshot(&open_id).await.unwrap();
    assert_eq!(warm.cursor, 0);

    let cached = remote_reader.peek_cached_published_base(&open_id).unwrap();
    let mut retired_clone = (*cached).clone();
    retired_clone.state.resource_retirement = Some(ResourceRetirement {
        index: open_id.clone(),
        retired_at_ms: 1,
    });
    remote_reader
        .insert_published_base(&open_id, Arc::new(retired_clone))
        .await;

    reader_store.reset_counts();
    let recovered_open = remote_reader.snapshot(&open_id).await.unwrap();
    assert_eq!(recovered_open.cursor, 0);
    assert_eq!(reader_store.cut_gets.load(Ordering::SeqCst), 1);
    assert_eq!(reader_store.root_gets.load(Ordering::SeqCst), 1);

    // Case 2: remote retirement invalidates cached base and returns NotFound.
    writer_meta.retire_resource(&open_id).await.unwrap();
    reader_store.reset_counts();
    let err = remote_reader.snapshot(&open_id).await.unwrap_err();
    assert!(
        matches!(err, CommitError::NotFound),
        "unexpected err: {err:?}"
    );
    assert!(remote_reader.peek_cached_published_base(&open_id).is_none());
}

#[tokio::test]
async fn snapshot_and_retirement_reject_legacy_head_on_first_open_and_skip_when_base_cached() {
    let shared = Arc::new(object_store::memory::InMemory::new());
    let writer_meta = crate::ObjectMetadata::new(shared.clone(), "legacy_head_skip", None)
        .unwrap()
        .with_production_defaults();

    let reader_store = Arc::new(SpeculativeSnapshotTestStore::new(shared.clone()));
    let mut remote_reader =
        SlotRuntime::new(reader_store.clone(), "legacy_head_skip", None, false).unwrap();
    remote_reader.collapsed_direct_wal = true;
    remote_reader.published_writer_base_cache = true;
    remote_reader.overlap_control_reads = true;

    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };

    // 1. Legacy "head" written before first open must always fail closed with AlreadyExists.
    let legacy_id = IndexId {
        tenant: "tenant".into(),
        index: "has-legacy-head".into(),
    };
    writer_meta.create_index(&legacy_id, &schema).await.unwrap();
    let legacy_state =
        s3v_objstore::ConditionalState::new(shared, "legacy_head_skip", None::<Arc<CipherAdapter>>)
            .unwrap();
    assert!(
        legacy_state
            .write(&legacy_id, "head", None, Bytes::from_static(b"{}"))
            .await
            .unwrap()
    );
    assert!(matches!(
        remote_reader.snapshot(&legacy_id).await,
        Err(CommitError::AlreadyExists)
    ));
    assert!(matches!(
        remote_reader.resource_retirement(&legacy_id).await,
        Err(CommitError::AlreadyExists)
    ));
    assert_eq!(reader_store.head_gets.load(Ordering::SeqCst), 2);

    // 2. Clean index: cold first open checks "head" once; warm cached published_base skips "head".
    let clean_id = IndexId {
        tenant: "tenant".into(),
        index: "clean-index".into(),
    };
    writer_meta.create_index(&clean_id, &schema).await.unwrap();
    let _writer = writer_meta
        .slots
        .claim_writer(&clean_id, "writer")
        .await
        .unwrap();
    reader_store.reset_counts();
    let cold = remote_reader.snapshot(&clean_id).await.unwrap();
    assert_eq!(cold.cursor, 0);
    assert_eq!(reader_store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 1);
    assert!(
        remote_reader
            .peek_cached_published_base(&clean_id)
            .is_some()
    );

    reader_store.reset_counts();
    let warm = remote_reader.snapshot(&clean_id).await.unwrap();
    assert_eq!(warm.cursor, 0);
    assert_eq!(reader_store.head_gets.load(Ordering::SeqCst), 0);
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 1);
    assert!(
        remote_reader
            .resource_retirement(&clean_id)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(reader_store.head_gets.load(Ordering::SeqCst), 0);
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 2);

    // 3. Retirement invalidates the cached base so subsequent calls re-check "head".
    writer_meta.retire_resource(&clean_id).await.unwrap();
    assert!(
        remote_reader
            .resource_retirement(&clean_id)
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        remote_reader
            .peek_cached_published_base(&clean_id)
            .is_none()
    );

    reader_store.reset_counts();
    assert!(matches!(
        remote_reader.snapshot(&clean_id).await,
        Err(CommitError::NotFound)
    ));
    assert_eq!(reader_store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(reader_store.control_gets.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn conditional_fence_claim_recovers_after_partial_admission_before_finish_claim() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let runtime = SlotRuntime::new(store.clone(), "fencerecovery", None, false).unwrap();
    let other_runtime = SlotRuntime::new(store.clone(), "fencerecovery", None, false).unwrap();
    let third_runtime = SlotRuntime::new(store, "fencerecovery", None, false).unwrap();
    let id = IndexId {
        tenant: "t".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    runtime.create_index(&id, &schema).await.unwrap();

    // Establish initial fence_epoch 1 under cf1__api.
    let w1 = runtime
        .claim_writer_for_fence_epoch(&id, "cf1__api", 1)
        .await
        .unwrap();
    assert_eq!(w1.owner, "cf1__api");
    assert_eq!(w1.epoch, 2);

    // Partial admission for fence_epoch 2 (cf2__api): admit_writer succeeds durably, simulating
    // a timeout/failure before finish_claim activates the local attempt.
    let before = runtime.load(&id).await.unwrap();
    let claim = ApiClaim::new(before.selected.control.allocation.clone());
    runtime.fenced_claims.lock().await.insert(
        (
            id.clone(),
            "cf2__api".into(),
            crate::WriterFenceEpochs {
                cell: 2,
                rebalance: 0,
            },
            0,
        ),
        claim.clone(),
    );
    let admitted = runtime
        .admit_writer(before, "cf2__api", &claim)
        .await
        .unwrap();
    assert!(runtime.active_attempts.lock().await.get(&id) != Some(&admitted.writer));

    // Intervening stale gen-1 request fails Fenced and must NOT evict gen-2's recovery entry.
    assert!(matches!(
        runtime
            .claim_writer_for_fence_epoch(&id, "cf1__api", 1)
            .await,
        Err(CommitError::Fenced)
    ));
    assert!(runtime.fenced_claims.lock().await.contains_key(&(
        id.clone(),
        "cf2__api".into(),
        crate::WriterFenceEpochs {
            cell: 2,
            rebalance: 0,
        },
        0
    )));

    // Retry claim_writer_for_fence_epoch on the same runtime: must resume the in-flight admission
    // without self-fencing or advancing another slot epoch.
    let recovered = runtime
        .claim_writer_for_fence_epoch(&id, "cf2__api", 2)
        .await
        .unwrap();
    assert_eq!(recovered.owner, "cf2__api");
    assert_eq!(recovered.epoch, admitted.writer.epoch);
    assert_eq!(recovered.epoch, 3);
    assert!(runtime.fenced_claims.lock().await.is_empty());

    // Subsequent call hits reusable_writer fast path cleanly at the same epoch.
    let reused = runtime
        .claim_writer_for_fence_epoch(&id, "cf2__api", 2)
        .await
        .unwrap();
    assert_eq!(reused, recovered);

    // Predecessor advance within older generation: other_runtime advances cf2__api to epoch 4,
    // and runtime's stale cached predecessor for gen-3 refreshes cleanly rather than wedging.
    let peer_w2 = other_runtime
        .claim_writer_for_fence_epoch(&id, "cf2__api", 2)
        .await
        .unwrap();
    assert_eq!(peer_w2.epoch, 4);

    runtime.fenced_claims.lock().await.insert(
        (
            id.clone(),
            "cf3__api".into(),
            crate::WriterFenceEpochs {
                cell: 3,
                rebalance: 0,
            },
            0,
        ),
        ApiClaim {
            predecessor: SlotAllocation::Vacant {},
            attempt_id: uuid::Uuid::new_v4().to_string(),
        },
    );
    let w3 = runtime
        .claim_writer_for_fence_epoch(&id, "cf3__api", 3)
        .await
        .unwrap();
    assert_eq!(w3.owner, "cf3__api");
    assert_eq!(w3.epoch, 5);

    // Competing same-generation claim with stale cached predecessor fails closed with Fenced and
    // preserves the rejected predecessor binding across repeated retries so the winner cannot be
    // displaced.
    let peer_w3 = other_runtime
        .claim_writer_for_fence_epoch(&id, "cf3__api", 3)
        .await
        .unwrap();
    assert_eq!(peer_w3.epoch, 6);
    third_runtime.fenced_claims.lock().await.insert(
        (
            id.clone(),
            "cf3__api".into(),
            crate::WriterFenceEpochs {
                cell: 3,
                rebalance: 0,
            },
            0,
        ),
        ApiClaim {
            predecessor: SlotAllocation::Vacant {},
            attempt_id: uuid::Uuid::new_v4().to_string(),
        },
    );
    for retry in 0..3 {
        assert!(
            matches!(
                third_runtime
                    .claim_writer_for_fence_epoch(&id, "cf3__api", 3)
                    .await,
                Err(CommitError::Fenced)
            ),
            "retry {retry} must remain fenced"
        );
        assert!(
            third_runtime.fenced_claims.lock().await.contains_key(&(
                id.clone(),
                "cf3__api".into(),
                crate::WriterFenceEpochs {
                    cell: 3,
                    rebalance: 0,
                },
                0
            )),
            "retry {retry} must retain rejected predecessor binding"
        );
    }
    let durable_after = other_runtime.load(&id).await.unwrap();
    assert!(matches!(
        &durable_after.selected.control.allocation,
        SlotAllocation::Allocated { writer }
            if writer.owner == "cf3__api" && writer.epoch == peer_w3.epoch
    ));

    // Saturation without durable advance must NOT evict gen-3's predecessor binding; instead,
    // higher-gen claims fail closed with Capacity until durable_fence_epoch advances past gen 3.
    {
        let mut claims = third_runtime.fenced_claims.lock().await;
        for epoch in 4..=(super::MAX_FENCED_CLAIMS_PER_INDEX as u64 + 2) {
            claims.insert(
                (
                    id.clone(),
                    format!("cf{epoch}__api"),
                    crate::WriterFenceEpochs {
                        cell: epoch,
                        rebalance: 0,
                    },
                    0,
                ),
                ApiClaim::new(SlotAllocation::Vacant {}),
            );
        }
        assert_eq!(claims.len(), super::MAX_FENCED_CLAIMS_PER_INDEX);
    }
    assert!(matches!(
        third_runtime
            .claim_writer_for_fence_epoch(&id, "cf19__api", 19)
            .await,
        Err(CommitError::Capacity(_))
    ));
    assert!(matches!(
        third_runtime
            .claim_writer_for_fence_epoch(&id, "cf3__api", 3)
            .await,
        Err(CommitError::Fenced)
    ));
    assert!(third_runtime.fenced_claims.lock().await.contains_key(&(
        id.clone(),
        "cf3__api".into(),
        crate::WriterFenceEpochs {
            cell: 3,
            rebalance: 0,
        },
        0
    )));
    let durable_still = other_runtime.load(&id).await.unwrap();
    assert!(matches!(
        &durable_still.selected.control.allocation,
        SlotAllocation::Allocated { writer }
            if writer.owner == "cf3__api" && writer.epoch == peer_w3.epoch
    ));

    // Once durable control advances to gen 4, gen 3 becomes provably obsolete so gen 19 can
    // prune it safely and succeed.
    let peer_w4 = other_runtime
        .claim_writer_for_fence_epoch(&id, "cf4__api", 4)
        .await
        .unwrap();
    assert_eq!(peer_w4.epoch, 7);
    let w19 = third_runtime
        .claim_writer_for_fence_epoch(&id, "cf19__api", 19)
        .await
        .unwrap();
    assert_eq!(w19.owner, "cf19__api");
    assert_eq!(w19.epoch, 8);
    assert!(third_runtime.fenced_claims.lock().await.is_empty());
}

#[tokio::test]
async fn stale_lease_paused_after_validation_cannot_displace_standby_slot_claim() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use std::sync::atomic::AtomicUsize;

    struct PauseClock(std::sync::atomic::AtomicU64);
    impl crate::Clock for PauseClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    #[derive(Debug)]
    struct LeasePauseStore {
        inner: Arc<object_store::memory::InMemory>,
        pause_on_lease_get: AtomicUsize,
        lease_gets: AtomicUsize,
        paused: tokio::sync::Notify,
        resume: tokio::sync::Notify,
    }

    impl std::fmt::Display for LeasePauseStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "LeasePauseStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for LeasePauseStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let res = self.inner.get_opts(location, options).await?;
            if location.as_ref().contains("writer-lease") {
                let target = self.pause_on_lease_get.load(Ordering::SeqCst);
                if target > 0 {
                    let count = self.lease_gets.fetch_add(1, Ordering::SeqCst) + 1;
                    if count == target {
                        self.paused.notify_one();
                        self.resume.notified().await;
                    }
                }
            }
            Ok(res)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared_inner = Arc::new(object_store::memory::InMemory::new());
    let paused_store = Arc::new(LeasePauseStore {
        inner: shared_inner.clone(),
        pause_on_lease_get: AtomicUsize::new(0),
        lease_gets: AtomicUsize::new(0),
        paused: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
    });
    let clock = Arc::new(PauseClock(std::sync::atomic::AtomicU64::new(100_000)));
    let mut rt_a = SlotRuntime::new(paused_store.clone(), "leaseinterleave", None, false).unwrap();
    rt_a.clock = clock.clone();
    let rt_a = Arc::new(rt_a);

    let mut rt_b = SlotRuntime::new(shared_inner, "leaseinterleave", None, false).unwrap();
    rt_b.clock = clock.clone();
    let rt_b = Arc::new(rt_b);

    let id = IndexId {
        tenant: "t".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    rt_a.create_index(&id, &schema).await.unwrap();
    let ttl_ms = 5_000;

    // Part 1: Delayed async lease read expires while in flight; post-read now_ms check rejects it.
    let lease_a1 = rt_a
        .claims
        .acquire_writer_lease(&id, "writer-a", "http://127.0.0.1:9001", 100_000, ttl_ms)
        .await
        .unwrap();
    paused_store.lease_gets.store(0, Ordering::SeqCst);
    paused_store.pause_on_lease_get.store(1, Ordering::SeqCst);
    let task_delayed = tokio::spawn({
        let rt_a = rt_a.clone();
        let id = id.clone();
        async move {
            rt_a.claim_writer_for_lease_fence(&id, 1, "writer-a", lease_a1.epoch)
                .await
        }
    });
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        paused_store.paused.notified(),
    )
    .await
    .expect("task_a should pause inside CONTROL conditional PUT");
    clock.0.store(100_000 + ttl_ms, Ordering::SeqCst);
    paused_store.resume.notify_one();
    assert!(matches!(
        task_delayed.await.unwrap(),
        Err(CommitError::Fenced)
    ));

    // Part 2: Runtime A passes initial verify_active_lease BEFORE admit_writer_checked, then pauses
    // right after reading the lease inside admit_writer_checked while B takes over lease + slot.
    let now2 = 200_000;
    clock.0.store(now2, Ordering::SeqCst);
    let lease_a2 = rt_a
        .claims
        .takeover_expired_writer_lease(&id, "writer-a", "http://127.0.0.1:9001", now2, ttl_ms)
        .await
        .unwrap();
    paused_store.lease_gets.store(0, Ordering::SeqCst);
    paused_store.pause_on_lease_get.store(2, Ordering::SeqCst);
    let task_a = tokio::spawn({
        let rt_a = rt_a.clone();
        let id = id.clone();
        async move {
            rt_a.claim_writer_for_lease_fence(&id, 1, "writer-a", lease_a2.epoch)
                .await
        }
    });
    // Task A passed initial check #1 cleanly and is now paused on check #2 inside admit_writer_checked.
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        paused_store.paused.notified(),
    )
    .await
    .expect("task_a should pause inside CONTROL conditional PUT");

    // Lease expires; Runtime B takes over the lease and claims durable slot owner cf1__writer-b.
    let now_b = now2 + ttl_ms;
    clock.0.store(now_b, Ordering::SeqCst);
    let lease_b = rt_b
        .claims
        .takeover_expired_writer_lease(&id, "writer-b", "http://127.0.0.1:9002", now_b, ttl_ms)
        .await
        .unwrap();
    let tok_b = rt_b
        .claim_writer_for_lease_fence(&id, 1, "writer-b", lease_b.epoch)
        .await
        .unwrap();
    assert_eq!(tok_b.owner, "cf1__writer-b");

    // Resume Runtime A: it must fail Fenced without displacing Runtime B's cf1__writer-b slot.
    paused_store.pause_on_lease_get.store(0, Ordering::SeqCst);
    paused_store.resume.notify_one();
    let a_result = tokio::time::timeout(std::time::Duration::from_secs(5), task_a)
        .await
        .expect("task_a should finish after resume")
        .unwrap();
    assert!(matches!(a_result, Err(CommitError::Fenced)));

    let final_loaded = rt_b.load(&id).await.unwrap();
    assert!(matches!(
        &final_loaded.selected.control.allocation,
        SlotAllocation::Allocated { writer }
            if writer.owner == "cf1__writer-b" && writer.epoch == tok_b.epoch
    ));
}

#[tokio::test]
async fn returning_lease_holder_mints_new_fence_blocking_paused_stale_admit() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use std::sync::atomic::AtomicUsize;

    struct PauseClock(std::sync::atomic::AtomicU64);
    impl crate::Clock for PauseClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    #[derive(Debug)]
    struct ControlPutPauseStore {
        inner: Arc<object_store::memory::InMemory>,
        pause_on_control_put: AtomicUsize,
        control_puts: AtomicUsize,
        paused: tokio::sync::Notify,
        resume: tokio::sync::Notify,
    }

    impl std::fmt::Display for ControlPutPauseStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ControlPutPauseStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ControlPutPauseStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            if !location.as_ref().contains("writer-lease")
                && matches!(opts.mode, PutMode::Update(_))
            {
                let target = self.pause_on_control_put.load(Ordering::SeqCst);
                if target > 0 {
                    let count = self.control_puts.fetch_add(1, Ordering::SeqCst) + 1;
                    if count == target {
                        self.paused.notify_one();
                        self.resume.notified().await;
                    }
                }
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let shared_inner = Arc::new(object_store::memory::InMemory::new());
    let paused_store = Arc::new(ControlPutPauseStore {
        inner: shared_inner.clone(),
        pause_on_control_put: AtomicUsize::new(0),
        control_puts: AtomicUsize::new(0),
        paused: tokio::sync::Notify::new(),
        resume: tokio::sync::Notify::new(),
    });
    let clock = Arc::new(PauseClock(std::sync::atomic::AtomicU64::new(100_000)));
    let mut rt_a = SlotRuntime::new(paused_store.clone(), "returning-lease", None, false).unwrap();
    rt_a.clock = clock.clone();
    let rt_a = Arc::new(rt_a);
    let mut rt_b = SlotRuntime::new(shared_inner, "returning-lease", None, false).unwrap();
    rt_b.clock = clock.clone();
    let rt_b = Arc::new(rt_b);
    let id = IndexId {
        tenant: "acme".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    rt_b.create_index(&id, &schema).await.unwrap();
    let ttl_ms = 5_000;

    // 1. Runtime B acquires lease #1 and claims durable slot allocation P (epoch 2).
    let lease_b1 = rt_b
        .claims
        .acquire_writer_lease(&id, "writer-b", "http://127.0.0.1:9002", 100_000, ttl_ms)
        .await
        .unwrap();
    let tok_b1 = rt_b
        .claim_writer_for_lease_fence(&id, 1, "writer-b", lease_b1.epoch)
        .await
        .unwrap();
    assert_eq!(tok_b1.owner, "cf1__writer-b");
    assert_eq!(tok_b1.epoch, 2);

    // 2. Lease #1 expires; Runtime A acquires lease #2 and pauses inside CONTROL conditional PUT
    // after passing both verify_active_lease checks with predecessor = P.
    let now_a = 100_000 + ttl_ms;
    clock.0.store(now_a, Ordering::SeqCst);
    let lease_a = rt_a
        .claims
        .takeover_expired_writer_lease(&id, "writer-a", "http://127.0.0.1:9001", now_a, ttl_ms)
        .await
        .unwrap();
    paused_store.control_puts.store(0, Ordering::SeqCst);
    paused_store.pause_on_control_put.store(1, Ordering::SeqCst);
    let task_a = tokio::spawn({
        let rt_a = rt_a.clone();
        let id = id.clone();
        async move {
            rt_a.claim_writer_for_lease_fence(&id, 1, "writer-a", lease_a.epoch)
                .await
        }
    });
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        paused_store.paused.notified(),
    )
    .await
    .expect("task_a should pause inside CONTROL conditional PUT");

    // 3. Lease #2 expires; Runtime B returns and acquires lease #3. Returning lease holder B must
    // NOT short-circuit reusable_writer: it must mint durable allocation P' (epoch 3 > 2).
    let now_b2 = now_a + ttl_ms;
    clock.0.store(now_b2, Ordering::SeqCst);
    let lease_b2 = rt_b
        .claims
        .takeover_expired_writer_lease(&id, "writer-b", "http://127.0.0.1:9002", now_b2, ttl_ms)
        .await
        .unwrap();
    let tok_b2 = rt_b
        .claim_writer_for_lease_fence(&id, 1, "writer-b", lease_b2.epoch)
        .await
        .unwrap();
    assert_eq!(tok_b2.owner, "cf1__writer-b");
    assert_eq!(tok_b2.epoch, 3);

    // 4. Resume A's in-flight conditional PUT: P -> P' already changed CONTROL, so A's CAS loses
    // and predecessor P != P' forces Err(CommitError::Fenced).
    paused_store.pause_on_control_put.store(0, Ordering::SeqCst);
    paused_store.resume.notify_one();
    let a_result = tokio::time::timeout(std::time::Duration::from_secs(5), task_a)
        .await
        .expect("task_a should finish after resume")
        .unwrap();
    assert!(matches!(a_result, Err(CommitError::Fenced)));

    let final_loaded = rt_b.load(&id).await.unwrap();
    assert!(matches!(
        &final_loaded.selected.control.allocation,
        SlotAllocation::Allocated { writer }
            if writer.owner == "cf1__writer-b" && writer.epoch == tok_b2.epoch
    ));
}

#[tokio::test]
async fn unscoped_claim_and_transfer_and_unplaced_lease_preserve_durable_fences() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let rt_a = crate::ObjectMetadata::new(store.clone(), "fence-preserve", None).unwrap();
    let rt_b = crate::ObjectMetadata::new(store, "fence-preserve", None).unwrap();
    let id = IndexId {
        tenant: "t".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    rt_a.create_index(&id, &schema).await.unwrap();

    // Advance durable rebalance fence to 3 and cell fence to 2.
    let cf2_rf0 = crate::format_scoped_writer_owner("writer-a", Some(2), None).unwrap();
    let _t0 = rt_a
        .claim_writer_for_fence_epoch(&id, &cf2_rf0, 2)
        .await
        .unwrap();
    let t_fenced = rt_a
        .fence_rebalance_epoch(&id, "writer-a", 3)
        .await
        .unwrap();
    assert_eq!(
        crate::parse_writer_fence_epochs(&t_fenced.owner),
        crate::WriterFenceEpochs {
            cell: 2,
            rebalance: 3,
        }
    );

    // Ordinary unscoped claim_writer, ensure_api_writer, and transfer_writer must fail closed.
    assert!(matches!(
        rt_b.claim_writer(&id, "unscoped-claimer").await,
        Err(CommitError::Fenced)
    ));
    assert!(matches!(
        rt_b.ensure_api_writer(&id, "unscoped-api").await,
        Err(CommitError::Fenced)
    ));
    assert!(matches!(
        rt_b.writer_transfer(&id, &t_fenced, "unscoped-transfer")
            .unwrap()
            .execute()
            .await,
        Err(CommitError::Fenced)
    ));

    // Unplaced lease takeover (`cell_epoch = None`) preserves both durable epochs (cell=2, rebal=3).
    let lease = rt_b
        .acquire_writer_lease(
            &id,
            "lease-holder",
            "http://127.0.0.1:9000",
            std::time::Duration::from_secs(30),
        )
        .await
        .unwrap();
    let lease_tok = rt_b
        .claim_writer_for_lease_preserve_fences(&id, None, &lease.owner, lease.epoch)
        .await
        .unwrap();
    assert_eq!(
        crate::parse_writer_fence_epochs(&lease_tok.owner),
        crate::WriterFenceEpochs {
            cell: 2,
            rebalance: 3,
        }
    );

    // Stale lower rebalance generation (cell=2, rebal=1) remains fenced after lease takeover.
    let stale_owner = crate::format_scoped_writer_owner("stale", Some(2), Some(1)).unwrap();
    assert!(matches!(
        rt_a.claim_writer_for_fence_epochs(
            &id,
            &stale_owner,
            crate::WriterFenceEpochs {
                cell: 2,
                rebalance: 1,
            },
        )
        .await,
        Err(CommitError::Fenced)
    ));
}
