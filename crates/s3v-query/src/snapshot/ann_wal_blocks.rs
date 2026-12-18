//! Adjacent selected cuts can contain identical groups of immutable WAL references.
//! Each reader independently validates membership and replays its freshly selected cut.
use super::*;
use wal_batch_budget::BudgetedWalBatch;

pub const DEFAULT_ANN_WAL_GROUP_SLOTS: u64 = 16;
const PARTICIPANTS: usize = 16;

pub(super) struct AnnWalBlocks {
    owner: SharedWalBatchBudget,
    loader_budget: Option<SharedWalBatchBudget>,
    key_bytes: usize,
    group_slots: u64,
    participants: Semaphore,
    blocks: Mutex<Vec<Arc<Block>>>,
}

struct Block {
    index: IndexId,
    schema: IndexSchema,
    refs: Box<[WalRef]>,
    charge: usize,
    loading: tokio::sync::Mutex<()>,
    ready: Mutex<Vec<WeakTrackedArc<BudgetedWalBatch>>>,
}

impl AnnWalBlocks {
    pub(super) fn new(owner: SharedWalBatchBudget, key_bytes: usize, group_slots: u64) -> Self {
        Self {
            owner,
            loader_budget: None,
            key_bytes,
            group_slots,
            participants: Semaphore::new(PARTICIPANTS),
            blocks: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn set_loader_width(&mut self, width: usize) -> Result<()> {
        self.loader_budget = Some(self.owner.clone().with_fetch_width(width)?);
        Ok(())
    }

    fn join(
        &self,
        index: &IndexId,
        schema: &IndexSchema,
        refs: &[WalRef],
    ) -> Option<(Arc<Block>, tokio::sync::SemaphorePermit<'_>)> {
        let participant = self.participants.try_acquire().ok()?;
        let mut blocks = self.blocks.lock().expect("ANN WAL block directory");
        let mut bytes = 0;
        let mut matched = None;
        blocks.retain(|block| {
            let live = Arc::strong_count(block) > 1 || {
                let ready = block.ready.lock().expect("ANN WAL weak values");
                !ready.is_empty() && ready.iter().all(|value| value.strong_count() > 0)
            };
            if live {
                bytes += block.charge;
                if block.index == *index && block.schema == *schema && &*block.refs == refs {
                    matched = Some(block.clone());
                }
            }
            live
        });
        let block = if let Some(block) = matched {
            block
        } else {
            let charge = 512
                + index.tenant.len()
                + index.index.len()
                + refs
                    .iter()
                    .map(|r| {
                        size_of::<WalRef>()
                            + size_of::<WeakTrackedArc<BudgetedWalBatch>>()
                            + r.object.key.len()
                            + r.object.sha256.len()
                            + r.digest.len()
                            + r.request_id.len()
                    })
                    .sum::<usize>();
            if charge > self.key_bytes.saturating_sub(bytes) {
                return None;
            }
            let block = Arc::new(Block {
                index: index.clone(),
                schema: schema.clone(),
                refs: refs.into(),
                charge,
                loading: tokio::sync::Mutex::new(()),
                ready: Mutex::new(Vec::new()),
            });
            blocks.push(block.clone());
            block
        };
        Some((block, participant))
    }
}

impl SnapshotCache {
    pub(super) async fn load_ann_wal_refs(
        &self,
        blobs: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        refs: &[WalRef],
        budget: &SharedWalBatchBudget,
        mut timing: Option<&mut MaterializationTiming>,
    ) -> Result<Vec<TrackedArc<BudgetedWalBatch>>> {
        let Some(pool) = self.ann_wal_blocks.as_ref().filter(|p| {
            p.owner.shares_budget_with(budget) && refs.iter().all(|r| r.slot.is_some_and(|s| s > 0))
        }) else {
            return load_wal_refs(blobs, id, schema, refs, Some(self), budget, timing).await;
        };
        let mut result = Vec::with_capacity(refs.len());
        let group = |r: &WalRef| (r.slot.unwrap() - 1) / pool.group_slots;
        for members in refs.chunk_by(|a, b| group(a) == group(b)) {
            let mut trace = super::ann_wal_trace::GroupTimer::start(result.len(), members.len());
            let Some((block, _participant)) = pool.join(id, schema, members) else {
                if let Some(t) = &mut trace {
                    t.acquired();
                    t.role("bypass");
                }
                result.extend(
                    load_wal_refs(
                        blobs,
                        id,
                        schema,
                        members,
                        Some(self),
                        budget,
                        timing.as_deref_mut(),
                    )
                    .await?,
                );
                if let Some(t) = &mut trace {
                    t.verified();
                }
                continue;
            };
            // If the initializer fails or its request is cancelled, the next caller retries
            // under its own deadline, tracing scope and existing storage permits.
            let _loading = match block.loading.try_lock() {
                Ok(guard) => guard,
                Err(_) => {
                    let _wait =
                        PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.ann_wal_join_wait));
                    block.loading.lock().await
                }
            };
            if let Some(t) = &mut trace {
                t.acquired();
            }
            let shared: Option<Vec<_>> = {
                let ready = block.ready.lock().expect("ANN WAL weak values");
                if ready.is_empty() {
                    None
                } else {
                    ready.iter().map(WeakTrackedArc::upgrade).collect()
                }
            };
            if let Some(shared) = shared {
                if let Some(t) = &mut trace {
                    t.role("borrower");
                }
                super::explain::record_wal_cache_hit(shared.len() as u64);
                if let Some(t) = timing.as_deref_mut() {
                    t.ann_shared_wal_batches += shared.len();
                    t.wal_cache_hits += shared.len() as u64;
                }
                result.extend(shared);
            } else {
                if let Some(t) = &mut trace {
                    t.role("loader");
                }
                let loaded = load_wal_refs(
                    blobs,
                    id,
                    schema,
                    members,
                    Some(self),
                    pool.loader_budget.as_ref().unwrap_or(budget),
                    timing.as_deref_mut(),
                )
                .await?;
                *block.ready.lock().expect("ANN WAL weak values") =
                    loaded.iter().map(TrackedArc::downgrade).collect();
                result.extend(loaded);
            }
            if let Some(t) = &mut trace {
                t.verified();
            }
        }
        Ok(result)
    }
}
