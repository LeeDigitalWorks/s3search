//! Completed replay for one selected checkpoint and exact ordered native WAL suffix.
//! Fresh snapshot selection and membership validation must precede lookup.
use super::*;

#[derive(Clone)]
pub(super) struct ReplayKey {
    pub(super) checkpoint: CheckpointKey,
    pub(super) cut: SlotCutIdentity,
    pub(super) cursor: u64,
    pub(super) wal: Vec<WalRef>,
}

impl PartialEq for ReplayKey {
    fn eq(&self, other: &Self) -> bool {
        self.checkpoint == other.checkpoint
            && self.cut.terminal_slot == other.cut.terminal_slot
            && self.cursor == other.cursor
            && self.wal == other.wal
    }
}

impl Eq for ReplayKey {}

impl std::hash::Hash for ReplayKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        self.cut.terminal_slot.hash(state);
        self.cursor.hash(state);
        self.wal.hash(state);
    }
}

impl CacheScope for ReplayKey {
    fn tenant(&self) -> &str {
        &self.checkpoint.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.checkpoint.index
    }
}

impl CacheKeyCharge for ReplayKey {
    fn heap_bytes(&self) -> usize {
        let mut bytes = self
            .checkpoint
            .heap_bytes()
            .saturating_add(self.cut.cut_id.capacity())
            .saturating_add(self.cut.object.key.capacity())
            .saturating_add(self.cut.object.sha256.capacity())
            .saturating_add(self.wal.capacity().saturating_mul(size_of::<WalRef>()));
        for member in &self.wal {
            bytes = bytes
                .saturating_add(member.object.key.capacity())
                .saturating_add(member.object.sha256.capacity())
                .saturating_add(member.digest.capacity())
                .saturating_add(member.request_id.capacity());
        }
        bytes
    }
}

#[derive(Clone, Default)]
pub(super) struct ReplayOverlay {
    pub(super) changed: BTreeSet<String>,
    pub(super) records: Records,
}

impl ReplayKey {
    pub(super) fn extends(&self, prior: &Self) -> bool {
        if self.checkpoint != prior.checkpoint
            || self.cursor <= prior.cursor
            || !self.wal.starts_with(&prior.wal)
        {
            return false;
        }
        let extra = &self.wal[prior.wal.len()..];
        let Some(first) = extra.first() else {
            return false;
        };
        if Some(first.token.first_sequence) != prior.cursor.checked_add(1) {
            return false;
        }
        let contiguous_sequences = extra
            .iter()
            .all(|r| r.token.first_sequence <= r.token.last_sequence)
            && extra.windows(2).all(|w| {
                Some(w[1].token.first_sequence) == w[0].token.last_sequence.checked_add(1)
            })
            && extra.last().unwrap().token.last_sequence == self.cursor;
        if !contiguous_sequences {
            return false;
        }
        // Native owner changes seal a fence in its own slot. A prefix match
        // on data references alone would miss an intervening or trailing fence.
        let prior_last_slot = prior
            .wal
            .last()
            .and_then(|r| r.slot)
            .unwrap_or(prior.cut.terminal_slot);
        extra.iter().enumerate().all(|(i, reference)| {
            reference.slot.is_some() && reference.slot == prior_last_slot.checked_add(i as u64 + 1)
        }) && extra.last().and_then(|r| r.slot) == Some(self.cut.terminal_slot)
    }

    fn charge(&self, overlay: &ReplayOverlay) -> usize {
        let object_heap = |object: &ObjectRef| object.key.capacity() + object.sha256.capacity();
        let mut bytes = 512
            + size_of::<Self>()
            + self.checkpoint.index.tenant.capacity()
            + self.checkpoint.index.index.capacity()
            + object_heap(&self.checkpoint.manifest.object)
            + self.cut.cut_id.capacity()
            + object_heap(&self.cut.object)
            + self.wal.capacity() * size_of::<WalRef>();
        for member in &self.wal {
            bytes += object_heap(&member.object)
                + member.digest.capacity()
                + member.request_id.capacity();
        }
        for changed in &overlay.changed {
            bytes += 128 + changed.capacity();
        }
        for record in overlay.records.values() {
            bytes += record_charge(record);
        }
        bytes
    }
}

pub(super) type AnnOverlayFlight =
    tokio::sync::OnceCell<(TrackedArc<ReplayOverlay>, Option<usize>)>;
pub(super) type AnnOverlayFlightMap = std::sync::Mutex<
    std::collections::HashMap<
        ReplayKey,
        std::sync::Weak<AnnOverlayFlight>,
        read_cache::FastBuildHasher,
    >,
>;

struct AnnOverlayFlightGuard<'a> {
    flights: &'a AnnOverlayFlightMap,
    key: ReplayKey,
    flight: Option<Arc<AnnOverlayFlight>>,
}

impl Drop for AnnOverlayFlightGuard<'_> {
    fn drop(&mut self) {
        let Some(flight) = self.flight.take() else {
            return;
        };
        let ptr = Arc::as_ptr(&flight);
        let mut map = self.flights.lock().unwrap_or_else(|e| e.into_inner());
        // Drop our Arc while holding the map lock so two concurrently exiting guards
        // cannot both observe strong_count == 2 and leave a stale weak entry behind.
        drop(flight);
        if let std::collections::hash_map::Entry::Occupied(occ) = map.entry(self.key.clone())
            && occ.get().as_ptr() == ptr
            && occ.get().strong_count() == 0
        {
            occ.remove();
        }
    }
}

fn replay_overlay_sync(
    schema: &IndexSchema,
    cursor: u64,
    refs: &[WalRef],
    batches: &[TrackedArc<wal_batch_budget::BudgetedWalBatch>],
    from: u64,
    prior: Option<TrackedArc<ReplayOverlay>>,
) -> Result<ReplayOverlay> {
    let mut overlay = prior.as_deref().cloned().unwrap_or_else(|| ReplayOverlay {
        changed: BTreeSet::new(),
        records: BTreeMap::new(),
    });
    overlay.records = crate::replay_selected_refs(
        schema,
        cursor,
        refs,
        batches.iter().map(|b| b.batch()),
        from,
        overlay.records,
        crate::validate_wal_pair_identity,
    )?;
    overlay
        .changed
        .extend(
            batches
                .iter()
                .flat_map(|b| &b.mutations)
                .map(|mutation| match mutation {
                    Mutation::Upsert { document } => document.key.clone(),
                    Mutation::Delete { key } => key.clone(),
                }),
        );
    Ok(overlay)
}

impl SnapshotCache {
    /// Qualify bounded append reuse with the existing replay allocation.
    pub fn enable_append_replay(&mut self) {
        self.append_replay = true;
    }

    #[cfg(test)]
    pub(super) async fn ann_overlay(
        &self,
        blobs: SnapshotReadRef<'_>,
        checkpoint: &CheckpointKey,
        snapshot: &Snapshot,
        budget: &SharedWalBatchBudget,
        timing: Option<&mut MaterializationTiming>,
    ) -> Result<TrackedArc<ReplayOverlay>> {
        self.ann_overlay_with_cpu(blobs, checkpoint, snapshot, budget, None, timing)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_ann_overlay(
        &self,
        blobs: SnapshotReadRef<'_>,
        checkpoint: &CheckpointKey,
        snapshot: &Snapshot,
        budget: &SharedWalBatchBudget,
        cpu: Option<&Arc<Semaphore>>,
        mut timing: Option<&mut MaterializationTiming>,
        prior: Option<TrackedArc<ReplayOverlay>>,
        from: u64,
        refs: &[WalRef],
        store_in: Option<(&ReadCache<ReplayKey, ReplayOverlay>, &ReplayKey)>,
    ) -> Result<(TrackedArc<ReplayOverlay>, Option<usize>)> {
        let batches = self
            .load_ann_wal_refs(
                blobs,
                &checkpoint.index,
                &snapshot.schema,
                refs,
                budget,
                timing.as_deref_mut(),
            )
            .await?;
        let offload_replay = prior.is_some() || batches.len() >= 4;
        let permit = if offload_replay {
            match cpu {
                Some(sem) => Some(
                    bounded_read_cpu_permit_with_observer(
                        Arc::clone(sem),
                        timing.as_deref_mut(),
                        "wal_replay",
                        self.centroid_scoring_cpu_wait,
                        None,
                        Some(self.metrics.as_ref()),
                    )
                    .await?,
                ),
                None => None,
            }
        } else {
            None
        };
        let _replay = PhaseTimer::start(timing.map(|t| &mut t.replay));
        let overlay = if offload_replay {
            let schema = snapshot.schema.clone();
            let cursor = snapshot.cursor;
            let refs_owned = refs.to_vec();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                replay_overlay_sync(&schema, cursor, &refs_owned, &batches, from, prior)
            })
            .await
            .map_err(|_| Error::Dependency("ANN overlay replay worker failed".into()))??
        } else {
            replay_overlay_sync(
                &snapshot.schema,
                snapshot.cursor,
                refs,
                &batches,
                from,
                prior,
            )?
        };
        if let Some((cache, key)) = store_in {
            let charge = key.charge(&overlay);
            let value = cache.remember(key.clone(), overlay, charge);
            let admitted = cache.peek_ref(key).is_some().then_some(charge);
            return Ok((value, admitted));
        }
        Ok((TrackedArc::untracked(overlay), None))
    }

    pub(super) async fn ann_overlay_with_cpu(
        &self,
        blobs: SnapshotReadRef<'_>,
        checkpoint: &CheckpointKey,
        snapshot: &Snapshot,
        budget: &SharedWalBatchBudget,
        cpu: Option<&Arc<Semaphore>>,
        mut timing: Option<&mut MaterializationTiming>,
    ) -> Result<TrackedArc<ReplayOverlay>> {
        let watermark = checkpoint.manifest.indexed_through;
        let tail_start = snapshot
            .wal
            .partition_point(|r| r.token.last_sequence <= watermark);
        let tail = &snapshot.wal[tail_start..];
        let cache_key = snapshot
            .slot_cut
            .as_ref()
            .filter(|_| !tail.is_empty())
            .zip(self.replayed.as_ref())
            .map(|(cut, cache)| {
                (
                    cache,
                    ReplayKey {
                        checkpoint: checkpoint.clone(),
                        cut: cut.clone(),
                        cursor: snapshot.cursor,
                        wal: tail.to_vec(),
                    },
                )
            });
        if let Some((hit, charge)) = cache_key
            .as_ref()
            .and_then(|(cache, key)| cache.get_charged(key))
        {
            if let Some(timing) = timing.as_deref_mut() {
                timing.ann_replay_cache_hit = true;
                timing.ann_replay_entry_bytes = charge;
            }
            let _replay = PhaseTimer::start(timing.map(|t| &mut t.replay));
            return Ok(hit);
        }
        if let Some((cache, key)) = cache_key {
            let guard = {
                let mut map = self
                    .ann_overlay_flights
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let flight =
                    if let Some(existing) = map.get(&key).and_then(std::sync::Weak::upgrade) {
                        existing
                    } else {
                        if map.len() >= 64 {
                            map.retain(|_, weak| weak.strong_count() > 0);
                        }
                        let created = Arc::new(AnnOverlayFlight::new());
                        map.insert(key.clone(), Arc::downgrade(&created));
                        created
                    };
                AnnOverlayFlightGuard {
                    flights: &self.ann_overlay_flights,
                    key: key.clone(),
                    flight: Some(flight),
                }
            };
            let mut ran_leader = false;
            let result = guard
                .flight
                .as_ref()
                .expect("flight present while guard alive")
                .get_or_try_init(|| async {
                    ran_leader = true;
                    if let Some((hit, charge)) = cache.peek_charged(&key) {
                        if let Some(t) = timing.as_deref_mut() {
                            t.ann_replay_cache_hit = true;
                            t.ann_replay_entry_bytes = charge;
                        }
                        return Ok((hit, Some(charge)));
                    }
                    let prefix = self
                        .append_replay
                        .then(|| {
                            cache.find_max_by(
                                |prior, _| key.extends(prior),
                                |prior| prior.cursor,
                                |prior, value| (prior.cursor, prior.wal.len(), value.clone()),
                            )
                        })
                        .flatten();
                    let (from, refs, prior) = match prefix {
                        Some((cursor, len, prior)) => {
                            if let Some(t) = timing.as_deref_mut() {
                                t.ann_prefix_batches = len;
                            }
                            (cursor, &tail[len..], Some(prior))
                        }
                        None => (watermark, tail, None),
                    };
                    self.build_ann_overlay(
                        blobs,
                        checkpoint,
                        snapshot,
                        budget,
                        cpu,
                        timing.as_deref_mut(),
                        prior,
                        from,
                        refs,
                        Some((cache, &key)),
                    )
                    .await
                })
                .await;
            return match result {
                Ok((hit, admitted_charge)) => {
                    if !ran_leader
                        && let Some(charge) = admitted_charge
                        && let Some(t) = timing.as_deref_mut()
                    {
                        t.ann_replay_cache_hit = true;
                        t.ann_replay_entry_bytes = *charge;
                    }
                    Ok(hit.clone())
                }
                Err(err) => Err(err),
            };
        }
        let (overlay, _) = self
            .build_ann_overlay(
                blobs, checkpoint, snapshot, budget, cpu, timing, None, watermark, tail, None,
            )
            .await?;
        Ok(overlay)
    }
}
