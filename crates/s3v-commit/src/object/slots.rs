//! Exclusive serial slot-and-fence coordination and immutable Root projections.
//!
//! Sealed membership and the lifecycle projection publish in one conditional
//! control transition. Request receipts publish only after that transition.
//! Immutable uploads that lose the control race are never adopted as authority.
use super::root_trace;
use super::{CipherAdapter, Clock, ReaderPinObserver};
use crate::{Result, SharedClosedRetirementInspector};
use object_store::ObjectStore;
use s3v_objstore::{ConditionalState, ImmutableIoBudget, ObjectCipher, ObjectStoreBlob};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, OwnedMutexGuard, Semaphore};

mod append;
mod claim;
#[cfg(test)]
mod collapsed_frontier_tests;
mod compaction;
mod lifecycle;
mod load;
mod proofs;
mod receipts;
mod recovery;
mod retirement;
mod rollup;
#[cfg(test)]
mod tests;
mod types;

pub use types::with_publication_base_reuse;

pub(super) use proofs::*;
pub(super) use retirement::validate_retirement_page;
pub(super) use types::*;

// Shared re-exports used across slots submodules (including recovery, retirement, and tests).
#[cfg(test)]
pub(super) use super::super::slot_claim::ClaimBudget;
#[cfg(test)]
pub(super) use super::ReaderPinOperation;
#[cfg(test)]
pub(super) use crate::PublishManifestRequest;
pub(super) use crate::{CUT_MEMBER_CAPACITY, CommitError, IndexState, validate_schema};
pub(super) use bytes::Bytes;
pub(super) use futures::{StreamExt, TryStreamExt};
#[cfg(test)]
use recovery::SlotRecoveryArchive;
pub(super) use s3v_format::{control, layout, slot};
pub(super) use s3v_objstore::BlobStore;
pub(super) use s3v_proto::*;
pub(super) use serde::{Deserialize, Serialize};
#[cfg(test)]
pub(super) use std::sync::atomic::AtomicBool;
pub(super) use std::sync::atomic::Ordering;

pub(super) const HISTORICAL_MEMBERSHIP_DEADLINE: &str = "compaction historical membership deadline";
// Leaves headroom for 2–5 historical cut link checks and compacted cut/root upload under S3 latency
// while still bounding how long an owner retry turn holds the per-index writer guard.
const OWNER_TURN_LIMIT: Duration = Duration::from_millis(500);

const CONTROL: &str = "slot-control";
const ROOT_FORMAT: u32 = 1;
const RECOVERY_ROOT_FORMAT: u32 = 2;
pub(super) const ROOT_WRITE_BYTES: &str = "slot lifecycle projection bytes";
pub(super) const ROOT_READ_BYTES: &str = "slot lifecycle root bytes";
pub(super) const RETIREMENT_PAGE_BUDGET: &str = "retirement evidence page budget";
const CONTEND_ATTEMPTS: usize = 8;
const COMPACTION_CLAIM_MS: u64 = 60_000;
const DISCOVERY_PAGE_SLOTS: usize = 64;
pub(super) const CLOSURE_REQUEST_READS: usize = 4;

const MAX_PUBLISHED_WRITER_BASE_CACHE: usize = 2048;
const MAX_COLLAPSED_WRITERS: usize = 128;
const MAX_SLOT_HEADER_CACHE: usize = 4096;
const MAX_FENCED_CLAIMS_PER_INDEX: usize = 16;
const MAX_COLLAPSED_TAIL_PROBE: usize = 64;
const COLLAPSED_TAIL_PROBE_WIDTH: usize = 8;
const DEFAULT_COLLAPSED_ROLLUP_INTERVAL: usize = 16;

pub(super) struct SlotRuntime {
    pub(super) retirement_pages: bool,
    retirement_cache: retirement::PageCache,
    inventory_retirement_pages: Option<retirement::InventoryPages>,
    pub(super) create_first: bool,
    pub(super) published_writer_base_cache: bool,
    pub(super) member_locator_concurrency: usize,
    pub(super) collapsed_direct_wal: bool,
    pub(super) collapsed_rollup_interval: usize,
    pub(super) async_collapsed_rollup: bool,
    pub(super) reuse_retry_slot: bool,
    pub(super) use_planned_version: bool,
    pub(super) use_committing_version: bool,
    pub(super) retry_committing_cpu: bool,
    pub(super) overlap_writer_reads: bool,
    pub(super) overlap_control_reads: bool,
    pub(super) overlap_append_reads: bool,
    pub(super) append_refresh_identity_precheck: bool,
    pub(super) overlap_receipt_precheck: bool,
    pub(super) compaction_receipt_reads: usize,
    pub(super) compaction_membership_wait: Duration,
    pub(super) historical_membership_reads: Option<Semaphore>,
    pub(super) reuse_compaction_membership: bool,
    pub(super) prompt_retirement_grace: bool,
    pub(super) cross_visit_proofs: Option<Arc<CompactionProofs>>,
    pub(super) preverify_owner_receipts: bool,
    pub(super) compaction_append_links: u8,
    pub(super) compaction_retry_turn: bool,
    pub(super) retry_predecessor_cas: bool,
    pub(super) stale_compaction_hint: bool,
    pub(super) preload_compaction: bool,
    pub(super) waiting_appends: Option<WaitingAppends>,
    pub(super) compaction_writer_turn: Duration,
    pub(super) overlap_compaction_resume_reads: bool,
    pub(super) optimistic_compaction_attempts: usize,
    pub(super) fresh_projections: bool,
    runtime_id: std::sync::OnceLock<uuid::Uuid>,
    pub(crate) claims: crate::SlotClaims,
    pub(super) state: ConditionalState,
    pub(super) blobs: ObjectStoreBlob,
    namespace: String,
    encryption_required: bool,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) closed_inspector: Option<SharedClosedRetirementInspector>,
    pub(super) checkpoint_retention_inspector: Option<Arc<dyn crate::CheckpointRetentionInspector>>,
    pub(super) reader_pin_observer: Option<Arc<dyn ReaderPinObserver>>,
    tenures: IndexLocks,
    publications: IndexLocks,
    active_attempts: Mutex<BTreeMap<IndexId, WriterAttempt>>,
    api_claims: Mutex<BTreeMap<IndexId, ApiClaim>>,
    fenced_claims: Mutex<BTreeMap<(IndexId, String, crate::WriterFenceEpochs, u64), ApiClaim>>,
    discoveries: Mutex<BTreeMap<IndexId, DiscoveryCursor>>,
    published_bases: std::sync::RwLock<HashMap<IndexId, Arc<CachedPublishedBase>>>,
    collapsed_writers: Mutex<HashMap<IndexId, Box<CollapsedWriterState>>>,
    collapsed_rollup_inflight: std::sync::Mutex<HashSet<IndexId>>,
    slot_header_cache: std::sync::RwLock<HashMap<(IndexId, u64), (ObjectRef, SlotPlan)>>,
    // One bounded hint per runtime. A cut enters this cache only after its
    // predecessor receipts were reconciled and its sole new receipt is durable.
    finalized_cut: Mutex<Option<(IndexId, SlotCutIdentity)>>,
}

impl SlotRuntime {
    pub(super) fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        cipher: Option<Arc<dyn ObjectCipher>>,
        encryption_required: bool,
    ) -> Result<Self> {
        let claims = crate::SlotClaims::new(backend.clone(), namespace, cipher.clone())?;
        let adapter = cipher.map(|cipher| Arc::new(CipherAdapter(cipher)));
        let mut blobs = ObjectStoreBlob::new(backend.clone()).with_conditional_blobs();
        if let Some(cipher) = &adapter {
            blobs = blobs.with_encryption(cipher.clone());
        }
        Ok(Self {
            retirement_pages: false,
            retirement_cache: Default::default(),
            inventory_retirement_pages: None,
            create_first: false,
            published_writer_base_cache: false,
            member_locator_concurrency: 64,
            collapsed_direct_wal: false,
            collapsed_rollup_interval: DEFAULT_COLLAPSED_ROLLUP_INTERVAL,
            async_collapsed_rollup: false,
            reuse_retry_slot: false,
            use_planned_version: false,
            use_committing_version: false,
            retry_committing_cpu: false,
            overlap_writer_reads: false,
            overlap_control_reads: false,
            overlap_append_reads: false,
            append_refresh_identity_precheck: false,
            overlap_receipt_precheck: false,
            compaction_receipt_reads: CLOSURE_REQUEST_READS,
            compaction_membership_wait: Duration::ZERO,
            historical_membership_reads: None,
            reuse_compaction_membership: false,
            cross_visit_proofs: None,
            prompt_retirement_grace: false,
            preverify_owner_receipts: false,
            compaction_append_links: 1,
            compaction_retry_turn: false,
            retry_predecessor_cas: false,
            stale_compaction_hint: false,
            preload_compaction: false,
            waiting_appends: None,
            compaction_writer_turn: Duration::ZERO,
            overlap_compaction_resume_reads: false,
            optimistic_compaction_attempts: 0,
            fresh_projections: false,
            runtime_id: Default::default(),
            claims,
            state: ConditionalState::new(backend.clone(), namespace, adapter)?,
            blobs,
            namespace: namespace.into(),
            encryption_required,
            clock: Arc::new(super::SystemClock),
            closed_inspector: None,
            checkpoint_retention_inspector: None,
            reader_pin_observer: None,
            tenures: Mutex::new(BTreeMap::new()),
            publications: Mutex::new(BTreeMap::new()),
            active_attempts: Mutex::new(BTreeMap::new()),
            api_claims: Mutex::new(BTreeMap::new()),
            fenced_claims: Mutex::new(BTreeMap::new()),
            discoveries: Mutex::new(BTreeMap::new()),
            published_bases: std::sync::RwLock::new(HashMap::new()),
            collapsed_writers: Mutex::new(HashMap::new()),
            collapsed_rollup_inflight: std::sync::Mutex::new(HashSet::new()),
            slot_header_cache: std::sync::RwLock::new(HashMap::new()),
            finalized_cut: Mutex::new(None),
        })
    }

    pub fn with_shared_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.state = self.state.with_cleanup_io_budget(budget);
        self.blobs = self.blobs.with_shared_io_budget(budget);
        self.claims = self.claims.with_shared_io_budget(budget);
        self
    }

    pub fn shares_io_budget_with(&self, budget: &ImmutableIoBudget) -> bool {
        self.blobs.shares_io_budget(budget) && self.claims.blobs.shares_io_budget(budget)
    }

    pub(super) fn with_shared_operations(
        mut self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.state = self.state.with_shared_operations(operations.clone());
        self.claims = self.claims.with_shared_operations(operations);
        self
    }

    pub(super) fn with_shared_conditional_budget(
        mut self,
        budget: &s3v_objstore::ConditionalOperationBudget,
    ) -> Self {
        self.state = self.state.with_shared_conditional_budget(budget);
        self.claims = self.claims.with_shared_conditional_budget(budget);
        self
    }

    pub(super) fn with_spaces_etags(mut self, enabled: bool) -> Self {
        self.claims = self.claims.with_spaces_etags(enabled);
        self.state = self.state.with_spaces_etags(enabled);
        self
    }

    pub(super) fn with_read_backend(mut self, read_backend: Arc<dyn ObjectStore>) -> Self {
        let conditional = self.blobs.conditional_backend();
        self.blobs = self
            .blobs
            .with_routed_backends(read_backend.clone(), conditional);
        self.state = self.state.with_read_backend(read_backend.clone());
        self.claims = self.claims.with_read_backend(read_backend);
        self
    }

    async fn tenure(&self, id: &IndexId) -> OwnedMutexGuard<()> {
        Self::lock_index(&self.tenures, id).await
    }

    async fn lock_index(locks: &IndexLocks, id: &IndexId) -> OwnedMutexGuard<()> {
        let lock = {
            let mut entries = locks.lock().await;
            // A holder or waiter keeps its entry alive across map operations.
            entries.retain(|_, lock| Arc::strong_count(lock) > 1);
            entries
                .entry(id.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        lock.lock_owned().await
    }

    async fn publication_guard(
        &self,
        id: &IndexId,
        owner: &'static str,
    ) -> root_trace::PublicationGuard<OwnedMutexGuard<()>> {
        let _wait = self
            .waiting_appends
            .as_ref()
            .filter(|_| owner == "append")
            .map(|w| w.register(id));
        root_trace::publication_guard(
            std::ptr::from_ref(&self.publications) as usize,
            id,
            owner,
            Self::lock_index(&self.publications, id),
        )
        .await
    }

    async fn clear_idle_closed_runtime(&self, id: &IndexId) {
        let idle = {
            let mut tenures = self.tenures.lock().await;
            // Absence is idle too: tenure() installs the Arc before cloning a
            // guard, and all map changes serialize Arc creation/removal here.
            let idle = tenures
                .get(id)
                .is_none_or(|lock| Arc::strong_count(lock) == 1);
            if idle {
                tenures.remove(id);
            }
            idle
        };
        if idle {
            self.active_attempts.lock().await.remove(id);
            self.api_claims.lock().await.remove(id);
            self.fenced_claims
                .lock()
                .await
                .retain(|(index, _, _, _), _| index != id);
            self.discoveries.lock().await.remove(id);
            self.published_bases
                .write()
                .expect("published_bases write")
                .remove(id);
            self.evict_collapsed_index_caches(id).await;
        }
    }

    async fn clear_closed_runtime(&self, id: &IndexId, _guard: &OwnedMutexGuard<()>) {
        // The caller holds the same index tenure used by all commit/claim paths.
        // Only a known closed Root reaches here; receipt recovery never needs
        // this private execution or interrupted-discovery cache.
        self.active_attempts.lock().await.remove(id);
        self.api_claims.lock().await.remove(id);
        self.fenced_claims
            .lock()
            .await
            .retain(|(index, _, _, _), _| index != id);
        self.discoveries.lock().await.remove(id);
        self.published_bases
            .write()
            .expect("published_bases write")
            .remove(id);
        self.evict_collapsed_index_caches(id).await;
    }

    pub(super) fn peek_cached_published_base(
        &self,
        id: &IndexId,
    ) -> Option<Arc<CachedPublishedBase>> {
        self.published_bases
            .read()
            .expect("published_bases read")
            .get(id)
            .cloned()
    }

    pub(super) fn has_live_published_base(&self, id: &IndexId) -> bool {
        self.published_writer_base_cache
            && self
                .peek_cached_published_base(id)
                .is_some_and(|base| base.state.resource_retirement.is_none())
    }

    pub(super) fn invalidate_published_base(&self, id: &IndexId) {
        self.published_bases
            .write()
            .expect("published_bases write")
            .remove(id);
    }

    pub(super) fn has_cached_slot_header(&self, id: &IndexId, ordinal: u64) -> bool {
        self.slot_header_cache
            .read()
            .expect("slot_header_cache read")
            .contains_key(&(id.clone(), ordinal))
    }

    async fn evict_collapsed_index_caches(&self, id: &IndexId) {
        self.collapsed_writers.lock().await.remove(id);
        self.slot_header_cache
            .write()
            .expect("slot_header_cache write")
            .retain(|(index, _), _| index != id);
    }

    async fn evict_slot_headers_from(&self, id: &IndexId, min_ordinal: u64) {
        self.slot_header_cache
            .write()
            .expect("slot_header_cache write")
            .retain(|(index, ordinal), _| index != id || *ordinal < min_ordinal);
    }

    async fn cache_slot_header(
        &self,
        id: &IndexId,
        ordinal: u64,
        object: ObjectRef,
        plan: SlotPlan,
    ) {
        let mut cache = self
            .slot_header_cache
            .write()
            .expect("slot_header_cache write");
        let key = (id.clone(), ordinal);
        if !cache.contains_key(&key)
            && cache.len() >= MAX_SLOT_HEADER_CACHE
            && let Some(evict) = cache.keys().next().cloned()
        {
            cache.remove(&evict);
        }
        cache.insert(key, (object, plan));
    }

    async fn insert_collapsed_writer(&self, id: &IndexId, state: Box<CollapsedWriterState>) {
        let mut writers = self.collapsed_writers.lock().await;
        if !writers.contains_key(id)
            && writers.len() >= MAX_COLLAPSED_WRITERS
            && let Some(evict) = writers
                .iter()
                .find(|(_, entry)| entry.unsealed.is_empty())
                .map(|(k, _)| k.clone())
                .or_else(|| writers.keys().next().cloned())
        {
            writers.remove(&evict);
        }
        writers.insert(id.clone(), state);
    }
}

fn same_writer(header: &SlotHeader, writer: &WriterAttempt) -> bool {
    header.epoch == writer.epoch
        && header.owner == writer.owner
        && header.attempt_id == writer.attempt_id
}

fn identity_uuid(payload: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(payload);
    let mut id = [0; 16];
    id.copy_from_slice(&digest[..16]);
    uuid::Uuid::from_bytes(id).to_string()
}
