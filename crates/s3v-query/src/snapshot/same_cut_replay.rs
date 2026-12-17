//! Share full-vector materialization only among active readers of the exact same cut.
use super::*;

pub(super) struct SameCutReplays {
    owner: SharedWalBatchBudget,
    // All keys together fit in this metadata slice of the configured reader budget.
    key_bytes: usize,
    peak_key_bytes: std::sync::atomic::AtomicUsize,
    participants: Semaphore,
    flights: Mutex<Vec<Arc<Flight>>>,
}

struct Flight {
    index: IndexId,
    selected: Snapshot,
    cpu: Arc<Semaphore>,
    charge: usize,
    records: OnceCell<WeakTrackedArc<Records>>,
}

impl Flight {
    fn matches(&self, id: &IndexId, cut: &Snapshot, cpu: &Arc<Semaphore>) -> bool {
        let selected = &self.selected;
        self.index == *id
            && Arc::ptr_eq(&self.cpu, cpu)
            && selected.schema == cut.schema
            && selected.cursor == cut.cursor
            && selected.wal_floor == cut.wal_floor
            && selected.slot_cut == cut.slot_cut
            && selected.manifest == cut.manifest
            && selected.wal == cut.wal
    }
}

fn object_bytes(r: &ObjectRef) -> usize {
    r.key.len() + r.sha256.len()
}

fn key_charge(id: &IndexId, cut: &Snapshot) -> usize {
    1024 + id.tenant.len()
        + id.index.len()
        + cut
            .slot_cut
            .as_ref()
            .map_or(0, |c| c.cut_id.len() + object_bytes(&c.object))
        + cut.manifest.as_ref().map_or(0, |m| object_bytes(&m.object))
        + cut
            .wal
            .iter()
            .map(|r| {
                std::mem::size_of::<WalRef>()
                    + object_bytes(&r.object)
                    + r.digest.len()
                    + r.request_id.len()
            })
            .sum::<usize>()
}

pub(super) struct Participant<'a> {
    flight: Arc<Flight>,
    _permit: tokio::sync::SemaphorePermit<'a>,
}

impl SameCutReplays {
    pub(super) fn new(owner: SharedWalBatchBudget, key_bytes: usize) -> Self {
        Self {
            owner,
            key_bytes,
            peak_key_bytes: Default::default(),
            participants: Semaphore::new(16),
            flights: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn usage(&self) -> (usize, usize, usize, usize) {
        let flights = self.flights.lock().expect("replay flights");
        let live = flights
            .iter()
            .filter(|f| {
                f.records
                    .get()
                    .is_some_and(|records| records.strong_count() > 0)
            })
            .count();
        (
            16 - self.participants.available_permits(),
            live,
            self.peak_key_bytes.load(Relaxed),
            self.key_bytes,
        )
    }

    pub(super) fn join(
        &self,
        id: &IndexId,
        cut: &Snapshot,
        owner: &SharedWalBatchBudget,
        cpu: &Arc<Semaphore>,
    ) -> Option<Participant<'_>> {
        if !self.owner.shares_budget_with(owner)
            || cut.slot_cut.is_none()
            || cut
                .manifest
                .as_ref()
                .is_none_or(|m| m.indexed_through >= cut.cursor)
        {
            return None;
        }
        let permit = self.participants.try_acquire().ok()?;
        let mut flights = self.flights.lock().expect("replay flights");
        let mut total = 0;
        let mut matched = None;
        flights.retain(|f| {
            // Keep only metadata after materialization. A later query can borrow an
            // output still owned by scoring; an idle cut has no strong result here.
            let live = Arc::strong_count(f) > 1
                || f.records
                    .get()
                    .is_some_and(|records| records.strong_count() > 0);
            if live {
                total += f.charge;
                if f.matches(id, cut, cpu) {
                    matched = Some(Arc::clone(f));
                }
            }
            live
        });
        let flight = match matched {
            Some(f) => f,
            None => {
                let charge = key_charge(id, cut);
                if charge > self.key_bytes.saturating_sub(total) {
                    return None;
                }
                let f = Arc::new(Flight {
                    index: id.clone(),
                    selected: cut.clone(),
                    cpu: cpu.clone(),
                    charge,
                    records: OnceCell::new(),
                });
                self.peak_key_bytes.fetch_max(total + charge, Relaxed);
                flights.push(Arc::clone(&f));
                f
            }
        };
        Some(Participant {
            flight,
            _permit: permit,
        })
    }
}

impl Participant<'_> {
    pub(super) async fn materialize(
        self,
        work: impl Future<Output = Result<TrackedArc<Records>>>,
    ) -> Result<(TrackedArc<Records>, bool)> {
        let mut work = Some(work);
        let mut own = None;
        let result = self
            .flight
            .records
            .get_or_try_init(|| async {
                let records = work.take().expect("one initializer per caller").await?;
                let weak = records.downgrade();
                own = Some(records);
                Ok::<_, Error>(weak)
            })
            .await?;
        if let Some(records) = own {
            return Ok((records, false));
        }
        if let Some(records) = result.upgrade() {
            return Ok((records, true));
        }
        // Nobody still owns the plaintext. The directory never extends its lifetime.
        Ok((work.expect("unconsumed follower work").await?, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (IndexId, Snapshot) {
        let object = ObjectRef {
            key: "object".into(),
            sha256: "1".repeat(64),
            bytes: 100,
        };
        let cut = SlotCutIdentity {
            cut_id: "cut".into(),
            terminal_slot: 2,
            compaction_generation: 1,
            object: object.clone(),
        };
        let member = WalRef {
            object: object.clone(),
            token: CommitToken {
                first_sequence: 2,
                last_sequence: 2,
            },
            request_id: "put".into(),
            digest: "2".repeat(64),
            slot: Some(2),
        };
        (
            IndexId {
                tenant: "t".into(),
                index: "i".into(),
            },
            Snapshot {
                wal_floor: 1,
                cursor: 2,
                schema: IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
                wal: vec![member],
                manifest: Some(ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 1,
                    object,
                }),
                slot_cut: Some(cut),
            },
        )
    }

    #[tokio::test]
    async fn protected_same_cut_replay_checks_identity_and_bounds_participants_and_key_bytes() {
        let (id, cut) = fixture();
        let owner = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let foreign = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(4));
        let pool = SameCutReplays::new(owner.clone(), key_charge(&id, &cut));
        let join = |s: &Snapshot| pool.join(&id, s, &owner, &cpu);
        let mut readers = vec![join(&cut).unwrap()];
        assert!(pool.join(&id, &cut, &foreign, &cpu).is_none());
        assert!(
            pool.join(&id, &cut, &owner, &Arc::new(Semaphore::new(4)))
                .is_none()
        );
        for mutate in [
            (|s: &mut Snapshot| s.wal[0].digest.push('x')) as fn(&mut Snapshot),
            |s| s.cursor += 1,
            |s| s.wal_floor += 1,
            |s| s.schema.dimension += 1,
            |s| s.slot_cut.as_mut().unwrap().cut_id.push('x'),
            |s| s.manifest.as_mut().unwrap().generation += 1,
            |s| s.wal.push(s.wal[0].clone()),
        ] {
            let mut changed = cut.clone();
            mutate(&mut changed);
            // Only the original key fits. A false identity match would admit the changed cut.
            assert!(join(&changed).is_none());
        }
        let mut other = id.clone();
        other.tenant.push('x');
        assert!(pool.join(&other, &cut, &owner, &cpu).is_none());
        for _ in 1..16 {
            readers.push(join(&cut).unwrap());
        }
        assert!(join(&cut).is_none());
        readers.pop();
        assert!(join(&cut).is_some());
    }

    #[tokio::test]
    async fn protected_same_cut_replay_cancellation_and_weak_result_lifetime() {
        let (id, cut) = fixture();
        let owner = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(4));
        let pool = SameCutReplays::new(owner.clone(), 128 << 10);
        let join = || pool.join(&id, &cut, &owner, &cpu).unwrap();
        let (release, wait) = tokio::sync::oneshot::channel();
        let mut leader = Box::pin(join().materialize(async {
            wait.await.unwrap();
            Ok(TrackedArc::untracked(Records::new()))
        }));
        assert!(futures::poll!(&mut leader).is_pending());
        let mut waiter =
            Box::pin(join().materialize(async { Ok(TrackedArc::untracked(Records::new())) }));
        assert!(futures::poll!(&mut waiter).is_pending());
        drop(leader);
        assert!(release.send(()).is_err());
        let (recovered, hit) = waiter.await.unwrap();
        assert!(!hit);
        let weak = recovered.downgrade();
        // No materializer remains. Only the scoring caller owns the returned result.
        let (same, hit) = join()
            .materialize(async { panic!("duplicate work") })
            .await
            .unwrap();
        assert!(hit && TrackedArc::ptr_eq(&same, &recovered));
        let late = join();
        drop(same);
        drop(recovered);
        assert!(weak.upgrade().is_none());
        // Even an existing waiter cannot resurrect plaintext after the last reader drains.
        let (_, hit) = late
            .materialize(async { Ok(TrackedArc::untracked(Records::new())) })
            .await
            .unwrap();
        assert!(!hit);
        assert_eq!(pool.participants.available_permits(), 16);
    }
}
