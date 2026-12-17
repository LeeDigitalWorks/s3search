//! Deferred winner provenance and Stage B metadata/text materialization.
//!
//! Stage A keeps winning vectors and lightweight source provenance only for
//! shard winners, dropping losing handles immediately during deduplication and
//! selection. Stage B resolves only the final `<= top_k` winners against
//! ready documents, cached rerank pages, or targeted columnar range reads.

use super::{
    CachedRerankPage, CheckpointKey, Error, ProtectedCheckpointView, Records,
    SharedCompactWorkspaceBudget, SnapshotReadRef, TrackedArc, WinnerMetadataRequest,
    WinnerMetadataRow, compact_workspace::CompactWorkspaceReservation,
};
use crate::{Result, SearchHit, SearchHitDedupOrder, compare_search_hits, corrupt, invalid};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use s3v_format::EnvelopeRangeDescriptor;
use s3v_proto::{Document, IndexSchema, ObjectRef, VersionedDocument};
use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::sync::Semaphore;

const STAGE_B_CONCURRENT_PAGES: usize = 8;
const MAX_STAGE_B_WAIT_SAMPLES: usize = 64;

/// Shared per-request Stage B page-read counters across surviving shards.
#[derive(Default)]
pub struct StageBPageStats {
    pub pages: AtomicU64,
    pub waits: AtomicU64,
    pub wait_ns: AtomicU64,
    wait_samples: parking_lot::Mutex<Vec<Duration>>,
}

impl StageBPageStats {
    pub fn record_wait(&self, wait: Duration) {
        self.waits.fetch_add(1, Relaxed);
        self.wait_ns
            .fetch_add(u64::try_from(wait.as_nanos()).unwrap_or(u64::MAX), Relaxed);
        let mut samples = self.wait_samples.lock();
        if samples.len() < MAX_STAGE_B_WAIT_SAMPLES {
            samples.push(wait);
        }
    }

    pub fn take_wait_samples(&self) -> Vec<Duration> {
        let mut samples = self.wait_samples.lock();
        std::mem::take(&mut *samples)
    }
}

/// Authenticated columnar rerank page metadata retained between Stage A and Stage B.
#[derive(Clone)]
pub struct AuthenticatedRerankPage {
    pub(crate) cut_key: CheckpointKey,
    pub(crate) reference: ObjectRef,
    pub(crate) meta: s3v_format::ColumnarRerankPageMeta,
    pub(crate) range_descriptor: Option<EnvelopeRangeDescriptor>,
    pub(crate) base_offset: u64,
    pub(crate) colocated: Option<Bytes>,
    pub(crate) expected_colocated: bool,
}

impl AuthenticatedRerankPage {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cut_key: CheckpointKey,
        reference: ObjectRef,
        meta: s3v_format::ColumnarRerankPageMeta,
        range_descriptor: Option<EnvelopeRangeDescriptor>,
        base_offset: u64,
        colocated: Option<Bytes>,
        expected_colocated: bool,
    ) -> Self {
        Self {
            cut_key,
            reference,
            meta,
            range_descriptor,
            base_offset,
            colocated,
            expected_colocated,
        }
    }

    pub fn reference(&self) -> &ObjectRef {
        &self.reference
    }

    pub fn meta(&self) -> &s3v_format::ColumnarRerankPageMeta {
        &self.meta
    }

    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    pub fn expected_colocated(&self) -> bool {
        self.expected_colocated
    }
}

/// Verified columnar row locator inside an [`AuthenticatedRerankPage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedRerankRow {
    pub(crate) row_in_page: u32,
    pub(crate) expected_sequence: u64,
}

impl VerifiedRerankRow {
    pub(crate) fn new(row_in_page: u32, expected_sequence: u64) -> Self {
        Self {
            row_in_page,
            expected_sequence,
        }
    }

    pub fn row_in_page(&self) -> u32 {
        self.row_in_page
    }

    pub fn expected_sequence(&self) -> u64 {
        self.expected_sequence
    }
}

pub(super) enum HitSource {
    Ready {
        doc: Arc<VersionedDocument>,
        _reservation: Option<CompactWorkspaceReservation>,
    },
    Cached {
        page: TrackedArc<CachedRerankPage>,
        row: usize,
    },
    Columnar {
        page: Arc<AuthenticatedRerankPage>,
        row: VerifiedRerankRow,
        vector: Arc<[f32]>,
        _vector_reservation: Option<CompactWorkspaceReservation>,
    },
}

/// A ranked search hit paired with crate-private provenance for deferred materialization.
pub struct RerankedHit {
    pub hit: SearchHit,
    pub(super) source: HitSource,
}

impl RerankedHit {
    pub(super) fn ready(
        hit: SearchHit,
        doc: Arc<VersionedDocument>,
        reservation: Option<CompactWorkspaceReservation>,
    ) -> Self {
        Self {
            hit,
            source: HitSource::Ready {
                doc,
                _reservation: reservation,
            },
        }
    }

    pub(super) fn cached(hit: SearchHit, page: TrackedArc<CachedRerankPage>, row: usize) -> Self {
        Self {
            hit,
            source: HitSource::Cached { page, row },
        }
    }

    pub(super) fn columnar(
        hit: SearchHit,
        page: Arc<AuthenticatedRerankPage>,
        row: VerifiedRerankRow,
        vector: Arc<[f32]>,
        vector_reservation: Option<CompactWorkspaceReservation>,
    ) -> Self {
        Self {
            hit,
            source: HitSource::Columnar {
                page,
                row,
                vector,
                _vector_reservation: vector_reservation,
            },
        }
    }

    pub fn key(&self) -> &str {
        &self.hit.key
    }

    pub fn hit(&self) -> &SearchHit {
        &self.hit
    }

    pub fn into_hit(self) -> SearchHit {
        self.hit
    }

    pub fn sequence(&self) -> u64 {
        match &self.source {
            HitSource::Ready { doc, .. } => doc.sequence,
            HitSource::Cached { page, row } => page.sequence_at(*row),
            HitSource::Columnar { row, .. } => row.expected_sequence(),
        }
    }
}

/// Output mode returned by snapshot search paths supporting deferred Stage B materialization.
pub enum SearchOutput {
    HitsOnly(Vec<SearchHit>),
    Deferred(Vec<RerankedHit>),
    Materialized {
        hits: Vec<SearchHit>,
        records: Arc<Records>,
    },
}

impl SearchOutput {
    /// Number of hits currently held by this search output.
    pub fn len(&self) -> usize {
        match self {
            Self::HitsOnly(hits) => hits.len(),
            Self::Deferred(hits) => hits.len(),
            Self::Materialized { hits, .. } => hits.len(),
        }
    }

    /// Returns true if this search output contains no hits.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Materialize records when needed, or return empty records on `HitsOnly`.
    pub async fn into_materialized_or_hits(
        self,
        view: Option<&dyn ProtectedCheckpointView>,
        store: Option<SnapshotReadRef<'_>>,
        schema: &IndexSchema,
        cursor: u64,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<(Vec<SearchHit>, Arc<Records>)> {
        match self {
            Self::HitsOnly(hits) => Ok((hits, Arc::clone(&super::compact_search::EMPTY_RECORDS))),
            Self::Materialized { hits, records } => Ok((hits, records)),
            Self::Deferred(winners) => {
                let records =
                    materialize_reranked_hits(&winners, view, store, schema, cursor, workspace)
                        .await?;
                let hits = winners.into_iter().map(RerankedHit::into_hit).collect();
                Ok((hits, records))
            }
        }
    }
}

/// Deferred shard search outcome carrying the protected checkpoint view and scope for Stage B.
pub struct DeferredCentroidSearch {
    pub output: SearchOutput,
    pub view: Option<Arc<dyn ProtectedCheckpointView>>,
    pub schema: IndexSchema,
    pub cursor: u64,
}

impl DeferredCentroidSearch {
    /// Resolve any deferred winners into full `Records` or return empty records for `HitsOnly`.
    pub async fn into_materialized_or_hits(
        self,
        store: Option<SnapshotReadRef<'_>>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<(Vec<SearchHit>, Arc<Records>)> {
        self.output
            .into_materialized_or_hits(
                self.view.as_deref(),
                store,
                &self.schema,
                self.cursor,
                workspace,
            )
            .await
    }
}

/// Deduplicate tagged [`RerankedHit`]s by key and retain the top `top_k` winners,
/// dropping losing [`HitSource`] handles and reservations immediately.
pub fn dedup_and_select_top_reranked_hits(
    mut tagged_hits: Vec<(RerankedHit, usize)>,
    top_k: usize,
    dedup_order: SearchHitDedupOrder,
) -> Vec<RerankedHit> {
    if top_k == 0 || tagged_hits.is_empty() {
        return Vec::new();
    }
    tagged_hits.sort_unstable_by(|a, b| {
        a.0.hit
            .key
            .cmp(&b.0.hit.key)
            .then_with(|| match dedup_order {
                SearchHitDedupOrder::ByRank => a.1.cmp(&b.1),
                SearchHitDedupOrder::ByDistanceThenRank => {
                    a.0.hit
                        .distance
                        .total_cmp(&b.0.hit.distance)
                        .then_with(|| a.1.cmp(&b.1))
                }
            })
    });
    tagged_hits.dedup_by(|a, b| a.0.hit.key == b.0.hit.key);
    if tagged_hits.len() > top_k {
        tagged_hits
            .select_nth_unstable_by(top_k - 1, |a, b| compare_search_hits(&a.0.hit, &b.0.hit));
        tagged_hits.truncate(top_k);
    }
    tagged_hits.sort_unstable_by(|a, b| compare_search_hits(&a.0.hit, &b.0.hit));
    tagged_hits.into_iter().map(|(hit, _)| hit).collect()
}

struct ColumnarWinnerItem<'a> {
    key: &'a str,
    expected_sequence: u64,
    row_in_page: u32,
    vector: &'a [f32],
    page_cursor: u64,
}

struct ColumnarWinnerGroup<'a> {
    page: &'a Arc<AuthenticatedRerankPage>,
    items: Vec<ColumnarWinnerItem<'a>>,
}

/// Materialize full [`VersionedDocument`]s for the winning [`RerankedHit`] slice only.
///
/// Columnar winners are grouped by unique page (`Arc::ptr_eq` or `(reference, base_offset)`)
/// and resolved with one `read_winner_metadata_with_workspace` call per page.
pub async fn materialize_reranked_hits(
    winners: &[RerankedHit],
    view: Option<&dyn ProtectedCheckpointView>,
    store: Option<SnapshotReadRef<'_>>,
    schema: &IndexSchema,
    cursor: u64,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<Arc<Records>> {
    materialize_reranked_hits_with_page_budget(
        winners, view, store, schema, cursor, workspace, None, None,
    )
    .await
}

/// Same as [`materialize_reranked_hits`], bounded by a shared per-request page semaphore.
#[allow(clippy::too_many_arguments)]
pub async fn materialize_reranked_hits_with_page_budget(
    winners: &[RerankedHit],
    view: Option<&dyn ProtectedCheckpointView>,
    store: Option<SnapshotReadRef<'_>>,
    schema: &IndexSchema,
    cursor: u64,
    workspace: &SharedCompactWorkspaceBudget,
    page_budget: Option<&Arc<Semaphore>>,
    page_stats: Option<&StageBPageStats>,
) -> Result<Arc<Records>> {
    if winners.is_empty() {
        return Ok(Arc::clone(&super::compact_search::EMPTY_RECORDS));
    }
    crate::validate_schema(schema)?;

    let mut records = Records::new();
    let mut seen_keys: BTreeSet<&str> = BTreeSet::new();
    let mut columnar_groups: Vec<ColumnarWinnerGroup<'_>> = Vec::new();

    for winner in winners {
        if !seen_keys.insert(winner.hit.key.as_str()) {
            return Err(corrupt("duplicate winner key"));
        }
        match &winner.source {
            HitSource::Ready { doc, .. } => {
                if doc.document.key != winner.hit.key || doc.sequence != winner.hit.sequence {
                    return Err(corrupt("ready winner identity mismatch"));
                }
                crate::validate_document(schema, &doc.document)
                    .map_err(|_| corrupt("ready winner failed validation"))?;
                records.insert(winner.hit.key.clone(), doc.as_ref().clone());
            }
            HitSource::Cached { page, row } => {
                if *row >= page.len()
                    || page.key_at(*row) != winner.hit.key
                    || page.sequence_at(*row) != winner.hit.sequence
                {
                    return Err(corrupt("cached winner identity mismatch"));
                }
                let doc = page.materialize_document_at(*row)?;
                if doc.document.key != winner.hit.key || doc.sequence != winner.hit.sequence {
                    return Err(corrupt("cached winner materialized identity mismatch"));
                }
                crate::validate_document(schema, &doc.document)
                    .map_err(|_| corrupt("cached winner failed validation"))?;
                records.insert(winner.hit.key.clone(), doc);
            }
            HitSource::Columnar {
                page, row, vector, ..
            } => {
                if row.expected_sequence != winner.hit.sequence {
                    return Err(corrupt("columnar winner sequence mismatch"));
                }
                let page_cursor = page.cut_key.manifest.indexed_through;
                if page.cut_key.schema != *schema
                    || page_cursor > cursor
                    || row.expected_sequence == 0
                    || row.expected_sequence > page_cursor
                    || vector.len() != schema.dimension
                {
                    return Err(corrupt("columnar winner scope or dimension mismatch"));
                }
                let meta_end = page
                    .meta
                    .first_cluster_row
                    .saturating_add(page.meta.row_count);
                if row.row_in_page < page.meta.first_cluster_row || row.row_in_page >= meta_end {
                    return Err(corrupt("columnar winner row_in_page out of page bounds"));
                }
                let item = ColumnarWinnerItem {
                    key: winner.hit.key.as_str(),
                    expected_sequence: row.expected_sequence,
                    row_in_page: row.row_in_page,
                    vector: vector.as_ref(),
                    page_cursor,
                };
                if let Some(existing) = columnar_groups.iter_mut().find(|g| {
                    Arc::ptr_eq(g.page, page)
                        || (g.page.reference == page.reference
                            && g.page.base_offset == page.base_offset
                            && g.page.cut_key == page.cut_key)
                }) {
                    existing.items.push(item);
                } else {
                    columnar_groups.push(ColumnarWinnerGroup {
                        page,
                        items: vec![item],
                    });
                }
            }
        }
    }

    if !columnar_groups.is_empty() {
        let view = view.ok_or_else(|| {
            invalid("missing checkpoint view for columnar winner materialization")
        })?;
        let store = store.ok_or_else(|| {
            invalid("missing snapshot reader for columnar winner materialization")
        })?;

        let mut futs = Vec::with_capacity(columnar_groups.len());
        for group in columnar_groups {
            futs.push(fetch_columnar_winner_group(
                group,
                view,
                store,
                schema,
                workspace,
                page_budget,
                page_stats,
            ));
        }
        let fetched_groups: Vec<Vec<(String, VersionedDocument)>> = futures::stream::iter(futs)
            .buffer_unordered(STAGE_B_CONCURRENT_PAGES)
            .try_collect()
            .await?;

        for group_docs in fetched_groups {
            for (doc_key, doc) in group_docs {
                if records.insert(doc_key, doc).is_some() {
                    return Err(corrupt("duplicate winner record during materialization"));
                }
            }
        }
    }

    Ok(Arc::new(records))
}

async fn fetch_columnar_winner_group(
    group: ColumnarWinnerGroup<'_>,
    view: &dyn ProtectedCheckpointView,
    store: SnapshotReadRef<'_>,
    schema: &IndexSchema,
    workspace: &SharedCompactWorkspaceBudget,
    page_budget: Option<&Arc<Semaphore>>,
    page_stats: Option<&StageBPageStats>,
) -> Result<Vec<(String, VersionedDocument)>> {
    let rows: Vec<WinnerMetadataRow<'_>> = group
        .items
        .iter()
        .map(|item| WinnerMetadataRow {
            key: item.key,
            expected_sequence: item.expected_sequence,
            row_in_page: item.row_in_page,
        })
        .collect();
    let request = WinnerMetadataRequest {
        reference: &group.page.reference,
        meta: &group.page.meta,
        range_descriptor: group.page.range_descriptor.as_ref(),
        base_offset: group.page.base_offset,
        colocated_rerank: group.page.colocated.as_ref(),
        rows: &rows,
    };
    let meta_rows = {
        let _page_permit = if let Some(sem) = page_budget {
            let permit = match sem.clone().try_acquire_owned() {
                Ok(permit) => permit,
                Err(_) => {
                    let wait_started = tokio::time::Instant::now();
                    let permit = sem
                        .clone()
                        .acquire_owned()
                        .await
                        .map_err(|_| Error::Capacity("Stage B page budget".into()))?;
                    if let Some(stats) = page_stats {
                        stats.record_wait(wait_started.elapsed());
                    }
                    permit
                }
            };
            if let Some(stats) = page_stats {
                stats.pages.fetch_add(1, Relaxed);
            }
            Some(permit)
        } else {
            if let Some(stats) = page_stats {
                stats.pages.fetch_add(1, Relaxed);
            }
            None
        };
        view.read_winner_metadata_with_workspace(store, request, workspace)
            .await?
    };
    if meta_rows.len() != group.items.len() {
        return Err(corrupt("winner metadata response length mismatch"));
    }
    let mut out = Vec::with_capacity(group.items.len());
    for (item, meta_row) in group.items.into_iter().zip(meta_rows) {
        let doc = VersionedDocument {
            sequence: item.expected_sequence,
            document: Document {
                key: item.key.to_owned(),
                vector: item.vector.to_vec(),
                metadata: meta_row.metadata,
                text: meta_row.text,
            },
        };
        s3v_format::validate_record(schema, item.page_cursor, &doc)
            .map_err(|_| corrupt("columnar winner record failed validation"))?;
        out.push((item.key.to_owned(), doc));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{
        CanonicalPageIdentity, CentroidPageData, CompactPageRecords, ProtectedCandidateBatch,
        SharedDecodedCentroidPageBudget, UnitObserver,
    };
    use s3v_format::{ColumnarRerankPageMeta, ColumnarRowMetadata, VectorStoragePrecision};
    use s3v_proto::{FORMAT_VERSION, IndexId, ManifestRef, Metric};
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicUsize, Ordering},
    };

    fn test_schema() -> IndexSchema {
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        }
    }

    fn test_key(schema: &IndexSchema, indexed_through: u64) -> CheckpointKey {
        CheckpointKey::new(
            IndexId {
                tenant: "t".into(),
                index: "i".into(),
            },
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through,
                object: ObjectRef {
                    key: "manifest".into(),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
            },
        )
    }

    fn test_meta(first_cluster_row: u32, row_count: u32) -> ColumnarRerankPageMeta {
        ColumnarRerankPageMeta {
            row_count,
            first_cluster_row,
            precision: VectorStoragePrecision::F32,
            sequences_offset: 64,
            vectors_offset: 64 + u64::from(row_count) * 8,
            metadata_offsets_offset: 64 + u64::from(row_count) * 16,
            metadata_blob_offset: 64 + u64::from(row_count) * 16 + (u64::from(row_count) + 1) * 4,
            metadata_blob_len: 128,
            total_plaintext_bytes: 64
                + u64::from(row_count) * 16
                + (u64::from(row_count) + 1) * 4
                + 128,
        }
    }

    struct DummyStore;

    #[async_trait::async_trait]
    impl super::super::SnapshotRead for DummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
            unreachable!()
        }
    }

    type RequestedWinnerBatch = (String, Vec<(String, u64, u32)>);

    struct WinnerSpyView {
        calls: AtomicUsize,
        inflight: AtomicUsize,
        max_inflight: AtomicUsize,
        requested_rows: std::sync::Mutex<Vec<RequestedWinnerBatch>>,
        release: Option<Arc<tokio::sync::Notify>>,
    }

    impl WinnerSpyView {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                inflight: AtomicUsize::new(0),
                max_inflight: AtomicUsize::new(0),
                requested_rows: std::sync::Mutex::new(Vec::new()),
                release: None,
            }
        }
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for WinnerSpyView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            Some(s3v_index::Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
        async fn read_winner_metadata_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            request: WinnerMetadataRequest<'_>,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<Vec<ColumnarRowMetadata>> {
            let active = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_inflight.fetch_max(active, Ordering::SeqCst);
            if let Some(release) = &self.release {
                release.notified().await;
            }
            self.inflight.fetch_sub(1, Ordering::SeqCst);
            self.calls.fetch_add(1, Ordering::SeqCst);
            let rows: Vec<(String, u64, u32)> = request
                .rows
                .iter()
                .map(|r| (r.key.to_owned(), r.expected_sequence, r.row_in_page))
                .collect();
            self.requested_rows
                .lock()
                .unwrap()
                .push((request.reference.key.clone(), rows));
            Ok(request
                .rows
                .iter()
                .map(|r| ColumnarRowMetadata {
                    text: Some(format!("body-{}", r.key)),
                    metadata: BTreeMap::from([(
                        "tag".into(),
                        serde_json::json!(r.expected_sequence),
                    )]),
                })
                .collect())
        }
    }

    #[test]
    fn dedup_and_select_top_reranked_hits_drops_losers_and_releases_reservations() {
        let schema = test_schema();
        let ckpt_key = test_key(&schema, 10);
        let page = Arc::new(AuthenticatedRerankPage::new(
            ckpt_key,
            ObjectRef {
                key: "rerank-0".into(),
                sha256: "b".repeat(64),
                bytes: 512,
            },
            test_meta(0, 4),
            None,
            0,
            None,
            false,
        ));
        let ws = SharedCompactWorkspaceBudget::with_capacity(1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
        let r0 = ws.try_reserve(8).unwrap();
        let r1 = ws.try_reserve(8).unwrap();
        let r2 = ws.try_reserve(8).unwrap();
        assert_eq!(ws.reserved_bytes(), 24);

        let hits = vec![
            (
                RerankedHit::columnar(
                    SearchHit {
                        key: "k-dup".into(),
                        distance: 0.4,
                        sequence: 1,
                    },
                    Arc::clone(&page),
                    VerifiedRerankRow::new(0, 1),
                    Arc::from([0.1_f32, 0.0]),
                    Some(r0),
                ),
                1,
            ),
            (
                RerankedHit::columnar(
                    SearchHit {
                        key: "k-dup".into(),
                        distance: 0.2,
                        sequence: 2,
                    },
                    Arc::clone(&page),
                    VerifiedRerankRow::new(1, 2),
                    Arc::from([0.2_f32, 0.0]),
                    Some(r1),
                ),
                0,
            ),
            (
                RerankedHit::columnar(
                    SearchHit {
                        key: "k-lose".into(),
                        distance: 0.9,
                        sequence: 3,
                    },
                    Arc::clone(&page),
                    VerifiedRerankRow::new(2, 3),
                    Arc::from([0.9_f32, 0.0]),
                    Some(r2),
                ),
                2,
            ),
        ];

        let winners = dedup_and_select_top_reranked_hits(hits, 1, SearchHitDedupOrder::ByRank);
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].key(), "k-dup");
        assert_eq!(winners[0].hit().sequence, 2);
        // Both duplicate loser and rank loser released their workspace reservations immediately.
        assert_eq!(ws.reserved_bytes(), 8);
        drop(winners);
        assert_eq!(ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn materialize_reranked_hits_batches_unique_pages_and_validates_all_sources() {
        let schema = test_schema();
        let ckpt_key = test_key(&schema, 20);
        let page_a = Arc::new(AuthenticatedRerankPage::new(
            ckpt_key.clone(),
            ObjectRef {
                key: "rerank-a".into(),
                sha256: "b".repeat(64),
                bytes: 512,
            },
            test_meta(0, 4),
            None,
            0,
            None,
            false,
        ));
        let cached_doc = VersionedDocument {
            sequence: 5,
            document: Document {
                key: "cached-1".into(),
                vector: vec![0.3, 0.4],
                metadata: BTreeMap::from([("kind".into(), serde_json::json!("cached"))]),
                text: Some("cached-text".into()),
            },
        };
        let cached_page = TrackedArc::untracked(CachedRerankPage::from_validated_sorted_vec(
            vec![cached_doc],
            Metric::Euclidean,
        ));
        let ready_doc = Arc::new(VersionedDocument {
            sequence: 21,
            document: Document {
                key: "overlay-1".into(),
                vector: vec![0.1, 0.2],
                metadata: BTreeMap::from([("kind".into(), serde_json::json!("overlay"))]),
                text: Some("overlay-text".into()),
            },
        });
        let ws = SharedCompactWorkspaceBudget::with_capacity(1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
        let winners = vec![
            RerankedHit::columnar(
                SearchHit {
                    key: "col-0".into(),
                    distance: 0.1,
                    sequence: 2,
                },
                Arc::clone(&page_a),
                VerifiedRerankRow::new(0, 2),
                Arc::from([0.1_f32, 0.0]),
                Some(ws.try_reserve(8).unwrap()),
            ),
            RerankedHit::columnar(
                SearchHit {
                    key: "col-1".into(),
                    distance: 0.2,
                    sequence: 4,
                },
                Arc::clone(&page_a),
                VerifiedRerankRow::new(2, 4),
                Arc::from([0.2_f32, 0.0]),
                Some(ws.try_reserve(8).unwrap()),
            ),
            RerankedHit::cached(
                SearchHit {
                    key: "cached-1".into(),
                    distance: 0.3,
                    sequence: 5,
                },
                cached_page,
                0,
            ),
            RerankedHit::ready(
                SearchHit {
                    key: "overlay-1".into(),
                    distance: 0.4,
                    sequence: 21,
                },
                ready_doc,
                None,
            ),
        ];

        let spy = WinnerSpyView::new();
        let records =
            materialize_reranked_hits(&winners, Some(&spy), Some(&DummyStore), &schema, 25, &ws)
                .await
                .unwrap();
        assert_eq!(spy.calls.load(Ordering::SeqCst), 1);
        let reqs = spy.requested_rows.lock().unwrap();
        assert_eq!(reqs[0].0, "rerank-a");
        assert_eq!(
            reqs[0].1,
            vec![("col-0".into(), 2, 0), ("col-1".into(), 4, 2)]
        );
        assert_eq!(records.len(), 4);
        assert_eq!(
            records["col-0"].document.text.as_deref(),
            Some("body-col-0")
        );
        assert_eq!(
            records["col-1"].document.metadata["tag"],
            serde_json::json!(4)
        );
        assert_eq!(
            records["cached-1"].document.text.as_deref(),
            Some("cached-text")
        );
        assert_eq!(
            records["overlay-1"].document.text.as_deref(),
            Some("overlay-text")
        );
        drop(winners);
        assert_eq!(ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn search_output_into_materialized_or_hits_and_fail_closed_validation() {
        let schema = test_schema();
        let ckpt_key = test_key(&schema, 10);
        let ws = SharedCompactWorkspaceBudget::with_capacity(1024 * 1024, Arc::new(UnitObserver))
            .unwrap();

        let hits_only = SearchOutput::HitsOnly(vec![SearchHit {
            key: "h0".into(),
            distance: 0.1,
            sequence: 1,
        }]);
        let (hits, recs) = hits_only
            .into_materialized_or_hits(None, None, &schema, 10, &ws)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(recs.is_empty());

        // Columnar winner whose sequence exceeds checkpoint indexed_through must fail closed
        // before issuing any Stage B read.
        let page = Arc::new(AuthenticatedRerankPage::new(
            ckpt_key,
            ObjectRef {
                key: "rerank-bad".into(),
                sha256: "b".repeat(64),
                bytes: 512,
            },
            test_meta(0, 2),
            None,
            0,
            None,
            false,
        ));
        let bad_winners = vec![RerankedHit::columnar(
            SearchHit {
                key: "bad-seq".into(),
                distance: 0.1,
                sequence: 99,
            },
            page,
            VerifiedRerankRow::new(0, 99),
            Arc::from([0.1_f32, 0.0]),
            None,
        )];
        let spy = WinnerSpyView::new();
        let err = materialize_reranked_hits(
            &bad_winners,
            Some(&spy),
            Some(&DummyStore),
            &schema,
            20,
            &ws,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, crate::QueryError::Corrupt(_)));
        assert_eq!(spy.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn shared_stage_b_page_budget_bounds_concurrent_reads_with_identical_records() {
        let schema = test_schema();
        let ckpt_key = test_key(&schema, 100);
        let ws = SharedCompactWorkspaceBudget::with_capacity(1024 * 1024, Arc::new(UnitObserver))
            .unwrap();

        let shard_tasks = 12usize;
        let pages_per_shard = 3usize;
        let mut per_shard_winners = Vec::with_capacity(shard_tasks);
        for shard in 0..shard_tasks {
            let mut winners = Vec::with_capacity(pages_per_shard);
            for p in 0..pages_per_shard {
                let page = Arc::new(AuthenticatedRerankPage::new(
                    ckpt_key.clone(),
                    ObjectRef {
                        key: format!("rerank-s{shard}-p{p}"),
                        sha256: "b".repeat(64),
                        bytes: 512,
                    },
                    test_meta(0, 2),
                    None,
                    0,
                    None,
                    false,
                ));
                let seq = (shard * pages_per_shard + p + 1) as u64;
                winners.push(RerankedHit::columnar(
                    SearchHit {
                        key: format!("doc-{shard}-{p}"),
                        distance: seq as f64 * 0.01,
                        sequence: seq,
                    },
                    page,
                    VerifiedRerankRow::new(0, seq),
                    Arc::from([0.1_f32, 0.0]),
                    None,
                ));
            }
            per_shard_winners.push(winners);
        }

        // Baseline without shared page budget: all 36 pages execute concurrently.
        let baseline_spy = WinnerSpyView::new();
        let mut baseline_records = Records::new();
        for winners in &per_shard_winners {
            let recs = materialize_reranked_hits(
                winners,
                Some(&baseline_spy),
                Some(&DummyStore),
                &schema,
                100,
                &ws,
            )
            .await
            .unwrap();
            baseline_records.extend(recs.iter().map(|(k, v)| (k.clone(), v.clone())));
        }

        // Bounded shared budget: cap at 24 concurrent pages across all 12 tasks.
        let release = Arc::new(tokio::sync::Notify::new());
        let gated_spy = Arc::new(WinnerSpyView {
            calls: AtomicUsize::new(0),
            inflight: AtomicUsize::new(0),
            max_inflight: AtomicUsize::new(0),
            requested_rows: std::sync::Mutex::new(Vec::new()),
            release: Some(Arc::clone(&release)),
        });
        let budget = Arc::new(Semaphore::new(24));
        let stats = Arc::new(StageBPageStats::default());
        let mut futs = futures::stream::FuturesUnordered::new();
        for winners in &per_shard_winners {
            let spy = Arc::clone(&gated_spy);
            let budget = Arc::clone(&budget);
            let stats = Arc::clone(&stats);
            let schema = &schema;
            let ws = &ws;
            futs.push(async move {
                materialize_reranked_hits_with_page_budget(
                    winners,
                    Some(spy.as_ref()),
                    Some(&DummyStore),
                    schema,
                    100,
                    ws,
                    Some(&budget),
                    Some(&stats),
                )
                .await
            });
        }

        // Poll tasks forward while holding the release gate until 24 pages enter flight.
        let mut bounded_records = Records::new();
        let mut released = false;
        let driver = async {
            while let Some(res) = futs.next().await {
                let recs = res.unwrap();
                bounded_records.extend(recs.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
        };
        let controller = async {
            while gated_spy.inflight.load(Ordering::SeqCst) < 24 {
                tokio::task::yield_now().await;
            }
            for _ in 0..8 {
                tokio::task::yield_now().await;
                assert!(
                    gated_spy.max_inflight.load(Ordering::SeqCst) <= 24,
                    "Stage B concurrency exceeded budget 24"
                );
            }
            released = true;
            loop {
                if gated_spy.calls.load(Ordering::SeqCst) == shard_tasks * pages_per_shard {
                    break;
                }
                release.notify_waiters();
                tokio::task::yield_now().await;
            }
        };
        tokio::join!(driver, controller);
        assert!(released);

        assert_eq!(gated_spy.max_inflight.load(Ordering::SeqCst), 24);
        assert_eq!(stats.pages.load(Ordering::Relaxed), 36);
        assert!(stats.waits.load(Ordering::Relaxed) >= 12);
        assert_eq!(bounded_records, baseline_records);
        assert_eq!(ws.reserved_bytes(), 0);
    }
}
