#[cfg(test)]
mod persistence_tests {
    use crate::*;
    use s3v_proto::model::*;
    use std::time::Duration;
    #[test]
    fn resource_retirement_changes_persisted_format_and_rejects_old_decoder() {
        #[allow(dead_code)]
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct OldState {
            #[serde(default)]
            metadata_format: Option<u32>,
            #[serde(default)]
            wal_floor: u64,
            schema: IndexSchema,
            writer: Option<WriterToken>,
            cursor: u64,
            bytes: u64,
            batches: usize,
            claims: usize,
        }
        let mut state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        assert!(serde_json::from_slice::<OldState>(&serde_json::to_vec(&state).unwrap()).is_ok());
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "retired".into(),
        };
        state.close(&id, 1).unwrap();
        let encoded = serde_json::to_vec(&state).unwrap();
        assert!(serde_json::from_slice::<OldState>(&encoded).is_err());
        let reopened: IndexState = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(reopened.metadata_format, Some(3));
        assert_eq!(reopened.resource_retirement.unwrap().index, id);
    }
    #[test]
    fn job_claim_history_rotates_without_lifetime_epoch_limit() {
        let state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "claims".into(),
        };
        let mut life = LifecycleState::default();
        life.enqueue(&state, "job").unwrap();
        let first_nonce = uuid::Uuid::new_v4().to_string();
        let mut first = None;
        for epoch in 1..=258 {
            let nonce = if epoch == 1 {
                first_nonce.clone()
            } else {
                uuid::Uuid::new_v4().to_string()
            };
            let claim = life
                .claim(
                    &state,
                    JobClaimArgs {
                        id: &id,
                        job_id: "job",
                        owner: "worker",
                        ttl: Duration::from_secs(30),
                        now: epoch * 30_000,
                        nonce: &nonce,
                        ambiguous: false,
                    },
                )
                .unwrap();
            assert_eq!(claim.token.epoch, epoch);
            if first.is_none() {
                first = Some(claim.token);
            }
        }
        assert_eq!(life.jobs["job"].claims.len(), 256);
        let before = serde_json::to_vec(&life).unwrap();
        assert!(matches!(
            life.claim(
                &state,
                JobClaimArgs {
                    id: &id,
                    job_id: "job",
                    owner: "worker",
                    ttl: Duration::from_secs(30),
                    now: 259 * 30_000,
                    nonce: &first_nonce,
                    ambiguous: true
                }
            ),
            Err(CommitError::UnknownOutcome)
        ));
        assert_eq!(before, serde_json::to_vec(&life).unwrap());
        assert!(matches!(
            life.fail(&first.unwrap(), JobFailure::Dependency, 259 * 30_000),
            Err(CommitError::Fenced)
        ));
        life.integrity(&state).unwrap();
    }
    #[test]
    fn reclamation_state_deliberately_rejects_legacy_decoders() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Legacy {
            #[serde(rename = "schema")]
            _schema: IndexSchema,
            #[serde(rename = "writer")]
            _writer: Option<WriterToken>,
            #[serde(rename = "cursor")]
            _cursor: u64,
            #[serde(rename = "bytes")]
            _bytes: u64,
            #[serde(rename = "batches")]
            _batches: usize,
            #[serde(rename = "claims")]
            _claims: usize,
        }
        let mut state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        assert!(serde_json::from_value::<Legacy>(serde_json::to_value(&state).unwrap()).is_ok());
        state.metadata_format = Some(2);
        let encoded = serde_json::to_value(&state).unwrap();
        assert_eq!(encoded["metadata_format"], 2);
        assert!(serde_json::from_value::<Legacy>(encoded).is_err());
    }
    #[test]
    fn ambiguous_pin_retry_reconciles_or_fails_closed_after_proof_reuse() {
        let state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "proof".into(),
        };
        let pin_id = uuid::Uuid::new_v4().to_string();
        let nonce = uuid::Uuid::new_v4().to_string();
        let mut life = LifecycleState::default();
        let args = || PinAcquireArgs {
            id: &id,
            pin_id: &pin_id,
            kind: PinKind::Reader,
            ttl: Duration::from_secs(30),
            now: 1000,
            nonce: &nonce,
            ambiguous: false,
        };
        let first = life.acquire(&state, args()).unwrap();
        life.release(&first.token).unwrap();
        let mut replay = args();
        replay.ambiguous = true;
        assert_eq!(life.acquire(&state, replay).unwrap().token, first.token);
        let next_id = uuid::Uuid::new_v4().to_string();
        let next_nonce = uuid::Uuid::new_v4().to_string();
        let next = life
            .acquire(
                &state,
                PinAcquireArgs {
                    id: &id,
                    pin_id: &next_id,
                    kind: PinKind::Reader,
                    ttl: Duration::from_secs(30),
                    now: 1000,
                    nonce: &next_nonce,
                    ambiguous: false,
                },
            )
            .unwrap();
        let before = serde_json::to_vec(&life).unwrap();
        let mut retry = args();
        retry.ambiguous = true;
        assert!(matches!(
            life.acquire(&state, retry),
            Err(CommitError::UnknownOutcome)
        ));
        assert_eq!(before, serde_json::to_vec(&life).unwrap());
        life.validate(&next.token, 1000).unwrap();
        assert!(matches!(
            life.release(&first.token),
            Err(CommitError::Fenced)
        ));
        assert_eq!(life.pins.len(), 1);
        assert_eq!(next.token.epoch, 2);
    }
    #[test]
    fn manifest_pointer_preserves_legacy_state_encoding() {
        let mut state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        let before = serde_json::to_value(&state).unwrap();
        state.manifest = Some(ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 0,
            object: ObjectRef {
                key: "manifest/test".into(),
                sha256: "a".repeat(64),
                bytes: 32,
            },
        });
        let after = serde_json::to_value(&state).unwrap();
        assert_eq!(before, after);
        assert!(!after.as_object().unwrap().contains_key("manifest"));
    }

    #[test]
    fn advance_retirement_ticket_to_enforces_monotonicity_and_idempotency() {
        let mut state = IndexState::new(
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            false,
        );
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "ticket-batch".into(),
        };
        let ticket_id = "00000000-0000-0000-0000-000000000001";
        let objects: Vec<ObjectRef> = (0..20)
            .map(|i| ObjectRef {
                key: format!("v1/tenants/synthetic/indexes/ticket-batch/wal/{i}"),
                sha256: "a".repeat(64),
                bytes: 16,
            })
            .collect();
        state.tickets.insert(
            ticket_id.into(),
            StoredTicket {
                fingerprint: "fp".into(),
                ticket: RetirementTicket {
                    ticket_id: ticket_id.into(),
                    index: id.clone(),
                    kind: RetirementKind::WalCompaction,
                    revision: 1,
                    wal_floor: 20,
                    generations: Vec::new(),
                    objects,
                    next_object: 0,
                    completed: false,
                },
                not_before_ms: 1,
            },
        );
        let start_rev = state.revision;

        // Invalid range: next <= expected or next > objects.len().
        assert!(matches!(
            state.advance_retirement_ticket_to(&id, ticket_id, 0, 0),
            Err(CommitError::GenerationConflict)
        ));
        assert!(matches!(
            state.advance_retirement_ticket_to(&id, ticket_id, 5, 4),
            Err(CommitError::GenerationConflict)
        ));
        assert!(matches!(
            state.advance_retirement_ticket_to(&id, ticket_id, 0, 21),
            Err(CommitError::GenerationConflict)
        ));
        // Skipping past unconfirmed prefix (next_object == 0 < expected == 1).
        assert!(matches!(
            state.advance_retirement_ticket_to(&id, ticket_id, 1, 16),
            Err(CommitError::GenerationConflict)
        ));
        assert_eq!(state.revision, start_rev);

        // Advance from 0 -> 16 bumps revision once.
        state
            .advance_retirement_ticket_to(&id, ticket_id, 0, 16)
            .unwrap();
        assert_eq!(state.tickets[ticket_id].ticket.next_object, 16);
        assert_eq!(state.revision, start_rev + 1);

        // Idempotent replay of 0 -> 16 or earlier target 0 -> 8 does not bump revision.
        state
            .advance_retirement_ticket_to(&id, ticket_id, 0, 16)
            .unwrap();
        state
            .advance_retirement_ticket_to(&id, ticket_id, 0, 8)
            .unwrap();
        assert_eq!(state.tickets[ticket_id].ticket.next_object, 16);
        assert_eq!(state.revision, start_rev + 1);

        // Partial-batch recovery from expected=10..next=20 while next_object=16 succeeds.
        state
            .advance_retirement_ticket_to(&id, ticket_id, 10, 20)
            .unwrap();
        assert_eq!(state.tickets[ticket_id].ticket.next_object, 20);
        assert_eq!(state.revision, start_rev + 2);
        state.complete_retirement_ticket(&id, ticket_id).unwrap();
        assert!(state.tickets[ticket_id].ticket.completed);
    }

    #[test]
    fn seed_bulk_manifest_enforces_fencing_empty_shard_and_idempotent_replay() {
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "bulk-seed".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let mut state = IndexState::new(schema.clone(), false);
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 500,
            object: ObjectRef {
                key: "v1/tenants/synthetic/indexes/bulk-seed/checkpoints/00000000-0000-4000-8000-000000000001/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 128,
            },
        };

        // No claimed writer -> Fenced.
        let unowned = WriterToken {
            owner: "bulk-loader".into(),
            epoch: 1,
        };
        assert!(matches!(
            state.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &unowned,
                manifest: &manifest,
            }),
            Err(CommitError::Fenced)
        ));

        let writer = state.claim_writer(&id, "bulk-loader").unwrap();
        let stale = WriterToken {
            owner: "old-loader".into(),
            epoch: writer.epoch - 1,
        };
        assert!(matches!(
            state.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &stale,
                manifest: &manifest,
            }),
            Err(CommitError::Fenced)
        ));

        // Validation errors on generation != 1, indexed_through == 0, bad format_version, bad object.
        for (name, bad) in [
            (
                "generation zero",
                ManifestRef {
                    generation: 0,
                    ..manifest.clone()
                },
            ),
            (
                "generation two",
                ManifestRef {
                    generation: 2,
                    ..manifest.clone()
                },
            ),
            (
                "indexed_through zero",
                ManifestRef {
                    indexed_through: 0,
                    ..manifest.clone()
                },
            ),
            (
                "unsupported format_version",
                ManifestRef {
                    format_version: FORMAT_VERSION + 1,
                    ..manifest.clone()
                },
            ),
            (
                "invalid object hash",
                ManifestRef {
                    object: ObjectRef {
                        sha256: "not-hex".into(),
                        ..manifest.object.clone()
                    },
                    ..manifest.clone()
                },
            ),
        ] {
            assert!(
                matches!(
                    state.seed_bulk_manifest(SeedBulkManifestRequest {
                        id: &id,
                        writer: &writer,
                        manifest: &bad,
                    }),
                    Err(CommitError::Invalid(_))
                ),
                "{name}"
            );
        }

        // Empty shard seed commits gen 1 atomically and sets cursor & wal_floor = N.
        let rev_before = state.revision;
        let seeded = state
            .seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &writer,
                manifest: &manifest,
            })
            .unwrap();
        assert_eq!(seeded, manifest);
        assert_eq!(state.revision, rev_before + 1);
        let snap = state.snapshot(&id).unwrap();
        assert_eq!(snap.cursor, 500);
        assert_eq!(snap.wal_floor, 500);
        assert_eq!(snap.manifest.as_ref(), Some(&manifest));
        assert!(snap.wal.is_empty());

        // Idempotent retry with identical gen-1 manifest succeeds without bumping revision.
        let replayed = state
            .seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &writer,
                manifest: &manifest,
            })
            .unwrap();
        assert_eq!(replayed, manifest);
        assert_eq!(state.revision, rev_before + 1);

        // Mismatched gen-1 replay fails with GenerationConflict.
        let mismatched = ManifestRef {
            indexed_through: 501,
            ..manifest.clone()
        };
        assert!(matches!(
            state.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &writer,
                manifest: &mismatched,
            }),
            Err(CommitError::GenerationConflict)
        ));

        // Subsequent live commit advances cleanly at sequence N + 1.
        let req_id = uuid::Uuid::new_v4().to_string();
        let token = state
            .commit(CommitRequest {
                id: &id,
                writer: &writer,
                schema_version: FORMAT_VERSION,
                request_id: &req_id,
                digest: &"b".repeat(64),
                object: &ObjectRef {
                    key: format!("v1/tenants/synthetic/indexes/bulk-seed/wal/{req_id}"),
                    sha256: "c".repeat(64),
                    bytes: 64,
                },
                mutation_count: 3,
            })
            .unwrap();
        assert_eq!(
            token,
            CommitToken {
                first_sequence: 501,
                last_sequence: 503,
            }
        );

        // Non-empty shard (WAL / cursor > 0 / existing manifest / retired) rejects bulk seed.
        let mut non_empty = IndexState::new(schema.clone(), false);
        let non_empty_writer = non_empty.claim_writer(&id, "live-writer").unwrap();
        let live_req = uuid::Uuid::new_v4().to_string();
        non_empty
            .commit(CommitRequest {
                id: &id,
                writer: &non_empty_writer,
                schema_version: FORMAT_VERSION,
                request_id: &live_req,
                digest: &"d".repeat(64),
                object: &ObjectRef {
                    key: format!("v1/tenants/synthetic/indexes/bulk-seed/wal/{live_req}"),
                    sha256: "e".repeat(64),
                    bytes: 64,
                },
                mutation_count: 1,
            })
            .unwrap();
        assert!(matches!(
            non_empty.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &non_empty_writer,
                manifest: &manifest,
            }),
            Err(CommitError::GenerationConflict)
        ));

        // Existing manifest with empty WAL (gen 1 at 0) rejects mismatched bulk seed.
        let mut existing_manifest = IndexState::new(schema.clone(), false);
        let existing_writer = existing_manifest.claim_writer(&id, "writer").unwrap();
        existing_manifest
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &existing_writer,
                expected_generation: 0,
                manifest: &ManifestRef {
                    indexed_through: 0,
                    ..manifest.clone()
                },
            })
            .unwrap();
        assert!(matches!(
            existing_manifest.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &existing_writer,
                manifest: &manifest,
            }),
            Err(CommitError::GenerationConflict)
        ));

        // Closed resource fails with NotFound.
        let mut closed = IndexState::new(schema, false);
        let closed_writer = closed.claim_writer(&id, "writer").unwrap();
        closed.close(&id, 10).unwrap();
        assert!(matches!(
            closed.seed_bulk_manifest(SeedBulkManifestRequest {
                id: &id,
                writer: &closed_writer,
                manifest: &manifest,
            }),
            Err(CommitError::NotFound)
        ));
    }
}
