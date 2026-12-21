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

impl SnapshotCache {
    /// Qualify bounded append reuse with the existing replay allocation.
    pub fn enable_append_replay(&mut self) {
        self.append_replay = true;
    }

    pub(super) async fn ann_overlay(
        &self,
        blobs: SnapshotReadRef<'_>,
        checkpoint: &CheckpointKey,
        snapshot: &Snapshot,
        budget: &SharedWalBatchBudget,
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
        let prefix = cache_key
            .as_ref()
            .filter(|_| self.append_replay)
            .and_then(|(cache, key)| {
                cache.find_max_by(
                    |prior, _| key.extends(prior),
                    |prior| prior.cursor,
                    |prior, value| (prior.cursor, prior.wal.len(), value.clone()),
                )
            });
        let (from, refs, prior) = match prefix {
            Some((cursor, len, prior)) => {
                if let Some(t) = timing.as_deref_mut() {
                    t.ann_prefix_batches = len;
                }
                (cursor, &tail[len..], Some(prior))
            }
            None => (watermark, tail, None),
        };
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
        let _replay = PhaseTimer::start(timing.map(|t| &mut t.replay));
        let mut overlay = prior.as_deref().cloned().unwrap_or_else(|| ReplayOverlay {
            changed: BTreeSet::new(),
            records: BTreeMap::new(),
        });
        overlay.records = crate::replay_selected_refs(
            &snapshot.schema,
            snapshot.cursor,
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
        if let Some((cache, key)) = cache_key {
            let charge = key.charge(&overlay);
            return Ok(cache.remember(key, overlay, charge));
        }
        Ok(TrackedArc::untracked(overlay))
    }
}
