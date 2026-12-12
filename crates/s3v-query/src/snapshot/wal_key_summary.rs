//! Reader-local key membership for one fully decoded, verified WAL identity.
use super::{ReadCache, WalKey, wal_batch_budget::BudgetedWalBatch};
use s3v_proto::{IndexId, IndexSchema, Mutation, WalBatch, WalRef};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

#[derive(Default)]
pub(super) struct WalKeySummary([u64; 4]);

impl WalKeySummary {
    pub(super) fn fingerprint(key: &str) -> u64 {
        let mut hash = DefaultHasher::new();
        key.hash(&mut hash);
        hash.finish()
    }

    fn positions(hash: u64) -> [usize; 3] {
        [hash as u8, (hash >> 8) as u8, (hash >> 16) as u8].map(usize::from)
    }

    fn contains(&self, hash: u64) -> bool {
        Self::positions(hash)
            .iter()
            .all(|&p| self.0[p / 64] & (1 << (p % 64)) != 0)
    }

    pub(super) fn remember(
        cache: &ReadCache<WalKey, Self>,
        batches: &ReadCache<WalKey, BudgetedWalBatch>,
        key: &WalKey,
        batch: &WalBatch,
    ) {
        if key.reference.slot.is_none() || cache.get(key).is_some() {
            return;
        }
        // Account for the inline key, value, cache node, allocation overhead and
        // independent owned strings retained by the LRU.
        let charge = 512 + key.owned_key_bytes();
        if charge > cache.budget
            || cache.budget == 0
            || cache
                .per_tenant_budget
                .is_some_and(|cap| charge > cap || cap == 0)
        {
            return;
        }
        let mut summary = Self::default();
        for mutation in &batch.mutations {
            let name = match mutation {
                Mutation::Upsert { document } => &document.key,
                Mutation::Delete { key } => key,
            };
            for p in Self::positions(Self::fingerprint(name)) {
                summary.0[p / 64] |= 1 << (p % 64);
            }
        }
        let _summaries_guard = cache.evict_lock.lock().expect("WAL key summaries evict");
        cache
            .evicting
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let _reset = super::ResetEvictingFlag(&cache.evicting);
        if cache.get(key).is_some() {
            return;
        }
        let next_bytes = {
            let _batches_guard = batches.evict_lock.lock().expect("WAL batches evict");
            batches
                .evicting
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let _reset_batches = super::ResetEvictingFlag(&batches.evicting);
            let evicted_summaries = cache.trim_to_locked(cache.budget.saturating_sub(charge));
            let next_bytes = cache.bytes() + charge;
            batches.trim_to_locked(batches.budget.saturating_sub(next_bytes));
            let _ = evicted_summaries;
            next_bytes
        };
        let _ = next_bytes;
        cache.remember_with_budget_locked(
            key.clone(),
            Arc::new(summary),
            charge,
            cache.budget,
            None,
        );
    }

    pub(super) fn excludes_chunk(
        cache: &ReadCache<WalKey, Self>,
        id: &IndexId,
        schema: &IndexSchema,
        refs: &[WalRef],
        hashes: &[u64],
    ) -> bool {
        refs.iter().all(|reference| {
            let identity = WalKey {
                index: id.clone(),
                schema: schema.clone(),
                reference: reference.clone(),
            };
            cache
                .get(&identity)
                .is_some_and(|summary| hashes.iter().all(|&hash| !summary.contains(hash)))
        })
    }
}
