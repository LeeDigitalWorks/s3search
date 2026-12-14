//! Soft namespace/tenant reader affinity with load-aware fallback and health failover.
//!
//! Computes deterministic Rendezvous (HRW) affinity weights per reader node so
//! removing or draining a reader keeps surviving namespaces pinned to their existing
//! readers without central coordination. Authorization and snapshot validation remain
//! strictly local to the serving reader.

use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

/// Fleet selection policy used by [`ReaderPool::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderRoutingMode {
    RoundRobin,
    SoftNamespaceAffinity,
}

/// Configuration for [`ReaderPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaderAffinityConfig {
    pub mode: ReaderRoutingMode,
    pub max_primary_inflight: usize,
}

impl Default for ReaderAffinityConfig {
    fn default() -> Self {
        Self {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 64,
        }
    }
}

impl ReaderAffinityConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_primary_inflight == 0 {
            return Err(Error::Invalid(
                "reader_affinity.max_primary_inflight must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Logical routing identity used to establish soft reader affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinityKey<'a> {
    pub tenant: &'a str,
    pub namespace: &'a str,
    pub cluster_hint: Option<&'a str>,
}

impl<'a> AffinityKey<'a> {
    pub fn new(tenant: &'a str, namespace: &'a str) -> Self {
        Self {
            tenant,
            namespace,
            cluster_hint: None,
        }
    }

    pub fn with_cluster_hint(mut self, cluster_hint: Option<&'a str>) -> Self {
        self.cluster_hint = cluster_hint;
        self
    }
}

/// Static descriptor for one eligible serving reader in a [`ReaderPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReaderNodeSpec {
    pub id: String,
    pub endpoint: String,
}

/// Live health, draining, and in-flight state for one reader in a [`ReaderPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReaderNodeSnapshot {
    pub id: String,
    pub endpoint: String,
    pub healthy: bool,
    pub draining: bool,
    pub inflight: usize,
}

/// Aggregate routing decision counters for [`ReaderPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReaderAffinityMetrics {
    pub primary_hits: u64,
    pub load_fallbacks: u64,
    pub unhealthy_fallbacks: u64,
    pub no_eligible: u64,
    pub round_robin_dispatches: u64,
}

const HEALTHY_BIT: u64 = 1 << 63;
const DRAINING_BIT: u64 = 1 << 62;
const INFLIGHT_MASK: u64 = (1 << 62) - 1;
const MAX_OVERFLOW_RETRIES: usize = 8;

#[inline]
fn is_eligible_bits(bits: u64) -> bool {
    (bits & HEALTHY_BIT) != 0 && (bits & DRAINING_BIT) == 0
}

#[inline]
fn inflight_from_bits(bits: u64) -> usize {
    usize::try_from(bits & INFLIGHT_MASK).unwrap_or(usize::MAX)
}

struct NodeSlot {
    id: String,
    endpoint: String,
    state: AtomicU64,
}

struct PoolCounters {
    primary_hits: AtomicU64,
    load_fallbacks: AtomicU64,
    unhealthy_fallbacks: AtomicU64,
    no_eligible: AtomicU64,
    round_robin_dispatches: AtomicU64,
}

impl Default for PoolCounters {
    fn default() -> Self {
        Self {
            primary_hits: AtomicU64::new(0),
            load_fallbacks: AtomicU64::new(0),
            unhealthy_fallbacks: AtomicU64::new(0),
            no_eligible: AtomicU64::new(0),
            round_robin_dispatches: AtomicU64::new(0),
        }
    }
}

struct ReaderPoolInner {
    nodes: Vec<NodeSlot>,
    config: ReaderAffinityConfig,
    rr_cursor: AtomicUsize,
    counters: PoolCounters,
}

/// Client/edge-side reader pool implementing soft namespace affinity with load-aware fallback.
///
/// `max_primary_inflight` is a soft placement threshold that triggers spill to alternate readers
/// and falls back to balanced overflow when all eligible readers are above threshold. Hard tenant
/// overload and concurrency enforcement belongs to `crate::admission::LocalAdmission`.
#[derive(Clone)]
pub struct ReaderPool {
    inner: Arc<ReaderPoolInner>,
}

/// RAII lease releasing a reader slot on drop (including request cancellation).
pub struct ReaderLease {
    inner: Arc<ReaderPoolInner>,
    node_index: usize,
}

impl Drop for ReaderLease {
    fn drop(&mut self) {
        self.inner.nodes[self.node_index]
            .state
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Selected reader endpoint and RAII lease returned by [`ReaderPool::route`].
pub struct RoutingDecision {
    pub reader_index: usize,
    pub reader_id: String,
    pub endpoint: String,
    pub used_fallback: bool,
    pub lease: ReaderLease,
}

impl ReaderPool {
    pub fn new(nodes: Vec<ReaderNodeSpec>, config: ReaderAffinityConfig) -> Result<Self> {
        config.validate()?;
        if nodes.is_empty() {
            return Err(Error::Invalid(
                "reader pool requires at least one node".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(nodes.len());
        let mut slots = Vec::with_capacity(nodes.len());
        for spec in nodes {
            if spec.id.trim().is_empty() || spec.endpoint.trim().is_empty() {
                return Err(Error::Invalid(
                    "reader node id and endpoint must be non-empty".into(),
                ));
            }
            if !seen.insert(spec.id.clone()) {
                return Err(Error::Invalid(format!(
                    "duplicate reader node id `{}`",
                    spec.id
                )));
            }
            slots.push(NodeSlot {
                id: spec.id,
                endpoint: spec.endpoint,
                state: AtomicU64::new(HEALTHY_BIT),
            });
        }
        Ok(Self {
            inner: Arc::new(ReaderPoolInner {
                nodes: slots,
                config,
                rr_cursor: AtomicUsize::new(0),
                counters: PoolCounters::default(),
            }),
        })
    }

    pub fn set_node_health(&self, index: usize, healthy: bool) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        if healthy {
            slot.state.fetch_or(HEALTHY_BIT, Ordering::AcqRel);
        } else {
            slot.state.fetch_and(!HEALTHY_BIT, Ordering::AcqRel);
        }
        Ok(())
    }

    pub fn set_node_draining(&self, index: usize, draining: bool) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        if draining {
            slot.state.fetch_or(DRAINING_BIT, Ordering::AcqRel);
        } else {
            slot.state.fetch_and(!DRAINING_BIT, Ordering::AcqRel);
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Vec<ReaderNodeSnapshot> {
        self.inner
            .nodes
            .iter()
            .map(|slot| {
                let bits = slot.state.load(Ordering::Acquire);
                ReaderNodeSnapshot {
                    id: slot.id.clone(),
                    endpoint: slot.endpoint.clone(),
                    healthy: (bits & HEALTHY_BIT) != 0,
                    draining: (bits & DRAINING_BIT) != 0,
                    inflight: inflight_from_bits(bits),
                }
            })
            .collect()
    }

    pub fn metrics_snapshot(&self) -> ReaderAffinityMetrics {
        ReaderAffinityMetrics {
            primary_hits: self.inner.counters.primary_hits.load(Ordering::Relaxed),
            load_fallbacks: self.inner.counters.load_fallbacks.load(Ordering::Relaxed),
            unhealthy_fallbacks: self
                .inner
                .counters
                .unhealthy_fallbacks
                .load(Ordering::Relaxed),
            no_eligible: self.inner.counters.no_eligible.load(Ordering::Relaxed),
            round_robin_dispatches: self
                .inner
                .counters
                .round_robin_dispatches
                .load(Ordering::Relaxed),
        }
    }

    pub fn route(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        match self.inner.config.mode {
            ReaderRoutingMode::RoundRobin => {
                let n = self.inner.nodes.len();
                let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
                for offset in 0..n {
                    let chosen = (start + offset) % n;
                    if try_acquire_lease(&self.inner.nodes[chosen], None) {
                        self.inner
                            .counters
                            .round_robin_dispatches
                            .fetch_add(1, Ordering::Relaxed);
                        return Some(self.build_decision(chosen, false));
                    }
                }
                self.inner
                    .counters
                    .no_eligible
                    .fetch_add(1, Ordering::Relaxed);
                None
            }
            ReaderRoutingMode::SoftNamespaceAffinity => self.route_soft_affinity(key),
        }
    }

    fn route_soft_affinity(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        let n = self.inner.nodes.len();
        let mut primary_idx = 0usize;
        let mut best_global_weight = 0u64;
        let mut primary_eligible = false;
        let mut eligible: Vec<(u64, usize)> = Vec::with_capacity(n);

        for (idx, slot) in self.inner.nodes.iter().enumerate() {
            let w = hrw_weight(&slot.id, key);
            if idx == 0
                || w > best_global_weight
                || (w == best_global_weight && slot.id < self.inner.nodes[primary_idx].id)
            {
                best_global_weight = w;
                primary_idx = idx;
                primary_eligible = is_eligible_bits(slot.state.load(Ordering::Acquire));
            }
            if is_eligible_bits(slot.state.load(Ordering::Acquire)) {
                eligible.push((w, idx));
            }
        }

        if eligible.is_empty() {
            self.inner
                .counters
                .no_eligible
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let cap = self.inner.config.max_primary_inflight;
        // Fast path: acquire global primary without sorting remaining candidates.
        if primary_eligible && try_acquire_lease(&self.inner.nodes[primary_idx], Some(cap)) {
            self.inner
                .counters
                .primary_hits
                .fetch_add(1, Ordering::Relaxed);
            return Some(self.build_decision(primary_idx, false));
        }

        eligible.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| self.inner.nodes[a.1].id.cmp(&self.inner.nodes[b.1].id))
        });

        let mut chosen = None;
        for &(_, idx) in &eligible {
            if idx == primary_idx && !primary_eligible {
                continue;
            }
            if try_acquire_lease(&self.inner.nodes[idx], Some(cap)) {
                chosen = Some(idx);
                break;
            }
        }

        let chosen = match chosen {
            Some(idx) => idx,
            None => match self.acquire_saturated_least_loaded(&eligible) {
                Some(idx) => idx,
                None => {
                    self.inner
                        .counters
                        .no_eligible
                        .fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
        };

        let used_fallback = chosen != primary_idx;
        if !used_fallback {
            self.inner
                .counters
                .primary_hits
                .fetch_add(1, Ordering::Relaxed);
        } else if !is_eligible_bits(self.inner.nodes[primary_idx].state.load(Ordering::Acquire)) {
            self.inner
                .counters
                .unhealthy_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.inner
                .counters
                .load_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
        Some(self.build_decision(chosen, used_fallback))
    }

    fn acquire_saturated_least_loaded(&self, eligible: &[(u64, usize)]) -> Option<usize> {
        let len = eligible.len();
        for _ in 0..MAX_OVERFLOW_RETRIES {
            let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
            let mut best: Option<(usize, u64, usize)> = None;
            for offset in 0..len {
                let idx = eligible[(start + offset) % len].1;
                let cur = self.inner.nodes[idx].state.load(Ordering::Acquire);
                if !is_eligible_bits(cur) {
                    continue;
                }
                let inflight = inflight_from_bits(cur);
                if best.is_none_or(|(_, _, best_inflight)| inflight < best_inflight) {
                    best = Some((idx, cur, inflight));
                }
            }
            let (best_idx, observed_bits, _) = best?;
            if (observed_bits & INFLIGHT_MASK) < INFLIGHT_MASK
                && self.inner.nodes[best_idx]
                    .state
                    .compare_exchange(
                        observed_bits,
                        observed_bits + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                return Some(best_idx);
            }
        }
        let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        for offset in 0..len {
            let idx = eligible[(start + offset) % len].1;
            if try_acquire_lease(&self.inner.nodes[idx], None) {
                return Some(idx);
            }
        }
        None
    }

    fn build_decision(&self, chosen: usize, used_fallback: bool) -> RoutingDecision {
        let slot = &self.inner.nodes[chosen];
        RoutingDecision {
            reader_index: chosen,
            reader_id: slot.id.clone(),
            endpoint: slot.endpoint.clone(),
            used_fallback,
            lease: ReaderLease {
                inner: Arc::clone(&self.inner),
                node_index: chosen,
            },
        }
    }
}

fn try_acquire_lease(slot: &NodeSlot, cap: Option<usize>) -> bool {
    let mut cur = slot.state.load(Ordering::Acquire);
    loop {
        if !is_eligible_bits(cur) {
            return false;
        }
        let inflight = cur & INFLIGHT_MASK;
        if inflight >= INFLIGHT_MASK {
            return false;
        }
        if cap.is_some_and(|limit| inflight >= limit as u64) {
            return false;
        }
        match slot
            .state
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
}

fn hrw_weight(node_id: &str, key: &AffinityKey<'_>) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(node_id.as_bytes());
    hasher.update([0xff]);
    hasher.update(key.tenant.as_bytes());
    hasher.update([0xff]);
    hasher.update(key.namespace.as_bytes());
    if let Some(hint) = key.cluster_hint {
        hasher.update([0xfe]);
        hasher.update(hint.as_bytes());
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 has >= 8 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nodes(n: usize) -> Vec<ReaderNodeSpec> {
        (0..n)
            .map(|i| ReaderNodeSpec {
                id: format!("reader-{i}"),
                endpoint: format!("http://127.0.0.1:{}", 8080 + i),
            })
            .collect()
    }

    #[test]
    fn config_and_pool_validation_table() {
        assert!(
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 0,
            }
            .validate()
            .is_err()
        );
        assert!(ReaderPool::new(vec![], ReaderAffinityConfig::default()).is_err());
        assert!(
            ReaderPool::new(
                vec![
                    ReaderNodeSpec {
                        id: "dup".into(),
                        endpoint: "http://a".into()
                    },
                    ReaderNodeSpec {
                        id: "dup".into(),
                        endpoint: "http://b".into()
                    },
                ],
                ReaderAffinityConfig::default(),
            )
            .is_err()
        );
        assert!(
            ReaderPool::new(
                vec![ReaderNodeSpec {
                    id: "".into(),
                    endpoint: "http://a".into()
                }],
                ReaderAffinityConfig::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn soft_affinity_is_deterministic_loads_balance_on_saturation_and_recovers_on_drop() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 2,
            },
        )
        .unwrap();

        let key_hint = AffinityKey::new("tenant-a", "ns-hot").with_cluster_hint(Some("shard-3"));
        let hint_a = pool.route(&key_hint).unwrap();
        let hint_a_idx = hint_a.reader_index;
        assert!(!hint_a.used_fallback);
        drop(hint_a);
        let hint_b = pool.route(&key_hint).unwrap();
        assert_eq!(hint_b.reader_index, hint_a_idx);
        assert!(!hint_b.used_fallback);
        drop(hint_b);

        let key_plain = AffinityKey::new("tenant-a", "ns-hot");
        let first = pool.route(&key_plain).unwrap();
        let primary_idx = first.reader_index;
        assert!(!first.used_fallback);

        let second = pool.route(&key_plain).unwrap();
        assert_eq!(second.reader_index, primary_idx);
        assert!(!second.used_fallback);

        // Primary now holds 2/2 inflight; 3rd concurrent request falls back deterministically.
        let fallback = pool.route(&key_plain).unwrap();
        assert_ne!(fallback.reader_index, primary_idx);
        assert!(fallback.used_fallback);
        let fallback_idx = fallback.reader_index;

        // Releasing one primary lease immediately restores primary routing.
        drop(second);
        let recovered = pool.route(&key_plain).unwrap();
        assert_eq!(recovered.reader_index, primary_idx);
        assert!(!recovered.used_fallback);
        drop((first, recovered, fallback));

        let snap = pool.snapshot();
        assert!(snap.iter().all(|n| n.inflight == 0));
        assert_ne!(fallback_idx, primary_idx);
        let metrics = pool.metrics_snapshot();
        assert_eq!(metrics.primary_hits, 5);
        assert_eq!(metrics.load_fallbacks, 1);
    }

    #[test]
    fn unhealthy_or_draining_nodes_failover_and_all_down_returns_none() {
        let pool = ReaderPool::new(sample_nodes(3), ReaderAffinityConfig::default()).unwrap();
        let key = AffinityKey::new("tenant-b", "ns-1");
        let primary = pool.route(&key).unwrap();
        let primary_idx = primary.reader_index;
        drop(primary);

        pool.set_node_health(primary_idx, false).unwrap();
        let backup_a = pool.route(&key).unwrap();
        assert_ne!(backup_a.reader_index, primary_idx);
        assert!(backup_a.used_fallback);
        let backup_idx = backup_a.reader_index;
        drop(backup_a);

        // Draining backup triggers failover to remaining healthy reader.
        pool.set_node_draining(backup_idx, true).unwrap();
        let survivor = pool.route(&key).unwrap();
        assert_ne!(survivor.reader_index, primary_idx);
        assert_ne!(survivor.reader_index, backup_idx);
        let survivor_idx = survivor.reader_index;
        drop(survivor);

        pool.set_node_health(survivor_idx, false).unwrap();
        assert!(pool.route(&key).is_none());
        let metrics = pool.metrics_snapshot();
        assert_eq!(metrics.unhealthy_fallbacks, 2);
        assert_eq!(metrics.no_eligible, 1);
        assert!(pool.snapshot().iter().all(|n| n.inflight == 0));
    }

    #[test]
    fn round_robin_distributes_uniformly_across_eligible_nodes() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::RoundRobin,
                max_primary_inflight: 8,
            },
        )
        .unwrap();
        let key = AffinityKey::new("tenant-a", "ns-single");
        let mut counts = [0usize; 4];
        for _ in 0..40 {
            let dec = pool.route(&key).unwrap();
            counts[dec.reader_index] += 1;
        }
        assert_eq!(counts, [10, 10, 10, 10]);
        assert_eq!(pool.metrics_snapshot().round_robin_dispatches, 40);
    }

    #[test]
    fn concurrent_drain_fence_prevents_subsequent_lease_acquisition() {
        use std::sync::atomic::AtomicBool;

        let pool = ReaderPool::new(
            sample_nodes(3),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 64,
            },
        )
        .unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let drained = Arc::new(AtomicBool::new(false));
        let post_drain_violation = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for tid in 0..4 {
            let pool = pool.clone();
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained);
            let post_drain_violation = Arc::clone(&post_drain_violation);
            handles.push(std::thread::spawn(move || {
                let key =
                    AffinityKey::new("tenant-fence", if tid % 2 == 0 { "ns-a" } else { "ns-b" });
                while !stop.load(Ordering::Acquire) {
                    if let Some(dec) = pool.route(&key) {
                        if drained.load(Ordering::SeqCst) && dec.reader_index == 0 {
                            // Confirm if a post-drain route acquired node 0 after drain became visible.
                            post_drain_violation.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(dec);
                    }
                }
            }));
        }

        std::thread::sleep(std::time::Duration::from_millis(20));
        pool.set_node_draining(0, true).unwrap();
        // Wait until all pre-drain leases on node 0 drain down to zero.
        while pool.snapshot()[0].inflight > 0 {
            std::thread::yield_now();
        }
        drained.store(true, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(30));
        stop.store(true, Ordering::Release);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            post_drain_violation.load(Ordering::Relaxed),
            0,
            "drained node must never acquire a new lease after draining starts"
        );
        assert_eq!(pool.snapshot()[0].inflight, 0);
    }

    #[test]
    fn saturated_least_loaded_fallback_spreads_equal_load_ties_across_nodes() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 1,
            },
        )
        .unwrap();
        let key = AffinityKey::new("tenant-hot", "ns-saturated");
        // First 4 leases fill all 4 nodes to cap=1.
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(pool.route(&key).unwrap());
        }
        assert!(pool.snapshot().iter().all(|n| n.inflight == 1));

        // Next 8 saturated overflow leases must spread evenly across all 4 nodes (+2 each).
        for _ in 0..8 {
            held.push(pool.route(&key).unwrap());
        }
        let inflights: Vec<usize> = pool.snapshot().into_iter().map(|n| n.inflight).collect();
        assert_eq!(
            inflights,
            vec![3, 3, 3, 3],
            "saturated ties must balance evenly rather than concentrating on one node"
        );
        drop(held);
        assert!(pool.snapshot().iter().all(|n| n.inflight == 0));
    }
}
