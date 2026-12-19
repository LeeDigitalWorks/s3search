//! Narrow trusted ports between protected query execution and root storage/checkpoint adapters.
//!
//! A view certifies already decoded and validated checkpoint metadata, not
//! retention, publication, upload, deletion, authentication or admission
//! authority. The caller owns those concerns and lends object access per call.

use super::{
    SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
    compact_workspace::CompactWorkspaceReservation,
    decoded_centroid_page::DecodedCentroidPageReservation,
};
pub use crate::Result;
use crate::{QueryError, corrupt};
use async_trait::async_trait;
use bytes::Bytes;
pub use s3v_format::{
    EnvelopeRangeDescriptor, FilterCardinality, FilterProof, PostingFilterIndex, PostingFilterMask,
    PostingFilterRef,
};
use s3v_index::{Encoding, centroid_blocks::Cluster};
use s3v_proto::{IndexId, IndexSchema, ManifestRef, Metric, ObjectRef, VersionedDocument};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

pub type Records = BTreeMap<String, VersionedDocument>;

#[doc(hidden)]
pub type RotatedCenterCache = Arc<OnceLock<Option<Vec<Arc<[f64]>>>>>;

#[doc(hidden)]
pub type RotatedCenterF32Cache = Arc<OnceLock<Option<Vec<Arc<[f32]>>>>>;

#[doc(hidden)]
pub type SharedCenterCache = Arc<OnceLock<Vec<Arc<[f64]>>>>;

/// One lazily fetched L1 partition directory belonging to a Format 16 hierarchical IVF checkpoint.
#[derive(Clone)]
pub struct HierarchicalL1Partition {
    pub l0: usize,
    pub clusters: Vec<Cluster>,
    pub compact_encoding: Option<Encoding>,
    pub local_rerank: bool,
    pub posting_filters: Option<PostingFilterRef>,
    #[doc(hidden)]
    pub rotated_centers: RotatedCenterCache,
    #[doc(hidden)]
    pub rotated_centers_f32: RotatedCenterF32Cache,
    #[doc(hidden)]
    pub shared_centers: SharedCenterCache,
    #[doc(hidden)]
    pub flat_centers: Arc<OnceLock<Option<s3v_index::FlatCentersF32>>>,
}

impl HierarchicalL1Partition {
    #[doc(hidden)]
    pub fn new(
        l0: usize,
        clusters: Vec<Cluster>,
        compact_encoding: Option<Encoding>,
        local_rerank: bool,
    ) -> Self {
        Self {
            l0,
            clusters,
            compact_encoding,
            local_rerank,
            posting_filters: None,
            rotated_centers: Arc::default(),
            rotated_centers_f32: Arc::default(),
            shared_centers: Arc::default(),
            flat_centers: Arc::default(),
        }
    }

    pub fn with_posting_filters(mut self, posting_filters: Option<PostingFilterRef>) -> Self {
        self.posting_filters = posting_filters;
        self
    }

    pub(crate) fn flat_centers(&self) -> Option<&s3v_index::FlatCentersF32> {
        self.flat_centers
            .get_or_init(|| {
                s3v_index::FlatCentersF32::from_f64_slices(
                    self.clusters.iter().map(|c| c.center.as_slice()),
                )
            })
            .as_ref()
    }

    pub(crate) fn shared_centers(&self) -> &[Arc<[f64]>] {
        self.shared_centers.get_or_init(|| {
            self.clusters
                .iter()
                .map(|cluster| Arc::from(cluster.center.as_slice()))
                .collect()
        })
    }

    #[cfg(test)]
    pub(crate) fn rotated_centers(&self, dimension: usize) -> Option<&[Arc<[f64]>]> {
        if !matches!(
            self.compact_encoding,
            Some(Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4)
        ) || dimension == 0
        {
            return None;
        }
        self.rotated_centers
            .get_or_init(|| {
                self.clusters
                    .iter()
                    .map(|cluster| {
                        s3v_index::rabitq::rotate(dimension, &cluster.center)
                            .ok()
                            .map(Arc::from)
                    })
                    .collect()
            })
            .as_deref()
    }

    pub(crate) fn rotated_centers_f32(&self, dimension: usize) -> Option<&[Arc<[f32]>]> {
        if !matches!(
            self.compact_encoding,
            Some(Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4)
        ) || dimension == 0
        {
            return None;
        }
        self.rotated_centers_f32
            .get_or_init(|| {
                self.clusters
                    .iter()
                    .map(|cluster| {
                        let rot = s3v_index::rabitq::rotate(dimension, &cluster.center).ok()?;
                        narrow_f64_to_f32_arc(&rot)
                    })
                    .collect()
            })
            .as_deref()
    }
}

pub(crate) fn narrow_f64_to_f32_arc(values: &[f64]) -> Option<Arc<[f32]>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        let f = v as f32;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    Some(Arc::from(out))
}

/// A private canonical or local-rerank page whose reservation encloses its
/// owned document/map payload, including the Root page-to-map key copies.
#[doc(hidden)]
pub struct CompactPageRecords {
    records: Records,
    verified_rows: BTreeMap<String, u32>,
    _reservation: CompactWorkspaceReservation,
}

impl CompactPageRecords {
    #[doc(hidden)]
    pub fn new(records: Records, reservation: CompactWorkspaceReservation) -> Self {
        Self {
            records,
            verified_rows: BTreeMap::new(),
            _reservation: reservation,
        }
    }

    #[doc(hidden)]
    pub fn with_verified_rows(mut self, verified_rows: BTreeMap<String, u32>) -> Self {
        self.verified_rows = verified_rows;
        self
    }

    /// Move one selected record out along with its Stage-A-verified physical columnar `row_in_page` (if any).
    #[doc(hidden)]
    pub fn select_record_with_verified_row(
        &mut self,
        key: &str,
        sequence: u64,
    ) -> Option<(VersionedDocument, Option<u32>)> {
        let record = self
            .records
            .remove(key)
            .filter(|record| record.sequence == sequence)?;
        let verified_row = self.verified_rows.remove(key);
        Some((record, verified_row))
    }

    /// Move one selected record out, or reject a canonical sequence disagreement.
    #[doc(hidden)]
    pub fn select_record(&mut self, key: &str, sequence: u64) -> Option<VersionedDocument> {
        self.select_record_with_verified_row(key, sequence)
            .map(|(record, _)| record)
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }
}

#[async_trait]
pub trait SnapshotRead: Send + Sync {
    /// Read validated plaintext from the existing root BlobStore boundary.
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes>;

    /// Read validated plaintext byte slices from `reference` (using verified range reads when supported).
    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        let map_layout = |err: s3v_format::layout::LayoutError| match err {
            s3v_format::layout::LayoutError::Invalid(m) => QueryError::Invalid(m),
            s3v_format::layout::LayoutError::Corrupt(m) => QueryError::Corrupt(m),
            s3v_format::layout::LayoutError::Capacity(m) => QueryError::Capacity(m),
            s3v_format::layout::LayoutError::Unauthorized => {
                QueryError::Invalid("unauthorized layout access".into())
            }
        };
        s3v_format::layout::validate_plaintext_ranges(ranges).map_err(map_layout)?;
        let plaintext = self.get(reference).await?;
        s3v_format::layout::slice_plaintext_ranges(&plaintext, ranges).map_err(map_layout)
    }

    /// Read validated plaintext byte slices from `reference`, optionally using a detached
    /// authenticated range descriptor to avoid a header-probe request on encrypted objects.
    async fn get_plaintext_ranges_with_descriptor(
        &self,
        reference: &ObjectRef,
        descriptor: Option<&EnvelopeRangeDescriptor>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if descriptor.is_some() {
            return Err(QueryError::Corrupt(
                "range descriptor supplied for unsupported snapshot reader".into(),
            ));
        }
        self.get_plaintext_ranges(reference, ranges).await
    }

    /// Maximum concurrent `get_plaintext_ranges` batches safe for a single caller.
    fn max_concurrent_range_batches(&self) -> usize {
        4
    }

    /// Optional work observation owned by the current protected query.
    fn route_work(&self) -> Option<&super::QueryRouteWork> {
        None
    }
}

pub type SnapshotReadRef<'a> = &'a (dyn SnapshotRead + 'a);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextFileData {
    pub name: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextArchiveData {
    pub format_version: u32,
    pub files: Vec<TextFileData>,
}

#[derive(Clone)]
pub struct CanonicalPageIdentity<'a> {
    pub object: Cow<'a, ObjectRef>,
    pub watermark: u64,
    pub first: &'a str,
    pub last: &'a str,
    pub bytes: u64,
    pub summary: Option<[u64; 4]>,
}

pub struct CentroidPageData {
    pub records: Vec<VersionedDocument>,
    pub encoded_bytes: usize,
    pub(crate) scratch_charge: usize,
    prevalidated: Option<(IndexSchema, Option<Vec<f64>>)>,
    // The value must be destroyed before its decoded-page reservation.
    _reservation: Option<DecodedCentroidPageReservation>,
}

impl CentroidPageData {
    #[doc(hidden)]
    pub fn from_records(records: Vec<VersionedDocument>, encoded_bytes: usize) -> Self {
        let scratch_charge = super::centroid_page_scratch_charge(&records);
        Self {
            records,
            encoded_bytes,
            scratch_charge,
            prevalidated: None,
            _reservation: None,
        }
    }

    #[doc(hidden)]
    pub fn from_reserved_records(
        records: Vec<VersionedDocument>,
        encoded_bytes: usize,
        reservation: DecodedCentroidPageReservation,
    ) -> Self {
        let scratch_charge = super::centroid_page_scratch_charge(&records);
        Self {
            records,
            encoded_bytes,
            scratch_charge,
            prevalidated: None,
            _reservation: Some(reservation),
        }
    }

    pub(crate) fn prevalidate_for(&mut self, schema: &IndexSchema) {
        if self
            .records
            .iter()
            .any(|record| crate::validate_document(schema, &record.document).is_err())
        {
            self.prevalidated = None;
            return;
        }
        let norms = (schema.metric == Metric::Cosine).then(|| {
            self.records
                .iter()
                .map(|record| crate::vector_l2_norm(&record.document.vector))
                .collect()
        });
        self.prevalidated = Some((schema.clone(), norms));
    }

    pub(crate) fn precomputed_norms(&self, schema: &IndexSchema) -> Option<Option<&[f64]>> {
        self.prevalidated
            .as_ref()
            .filter(|(validated, _)| validated == schema)
            .map(|(_, norms)| norms.as_deref())
    }
}

enum CandidateFrameInner<'a> {
    Plaintext {
        payload: &'a [u8],
        encoding: Encoding,
    },
    Decoded(&'a s3v_index::compact_candidates::OwnedPage),
}

/// Opaque framed compact plaintext (or pre-decoded page) borrowed from a trusted candidate batch.
/// Its bytes are never exposed for unchecked independent parsing. The shared
/// index codec validates approximate rows before canonical full-precision
/// records are selected and scored by the query engine.
pub struct CandidateFrame<'a> {
    inner: CandidateFrameInner<'a>,
}

impl<'a> CandidateFrame<'a> {
    #[doc(hidden)]
    pub fn from_plaintext(payload: &'a [u8], encoding: Encoding) -> Self {
        Self {
            inner: CandidateFrameInner::Plaintext { payload, encoding },
        }
    }

    #[doc(hidden)]
    pub fn from_decoded(page: &'a s3v_index::compact_candidates::OwnedPage) -> Self {
        Self {
            inner: CandidateFrameInner::Decoded(page),
        }
    }

    pub(crate) fn decoded_len(&self) -> Option<usize> {
        match self.inner {
            CandidateFrameInner::Decoded(page) => Some(page.len()),
            CandidateFrameInner::Plaintext { .. } => None,
        }
    }

    pub(crate) fn frame_len(&self, dimension: usize) -> Result<usize> {
        match self.inner {
            CandidateFrameInner::Decoded(page) => {
                if page.dimension() != dimension {
                    return Err(corrupt("invalid compact candidate page format"));
                }
                Ok(page.len())
            }
            CandidateFrameInner::Plaintext { payload, encoding } => Ok(
                s3v_index::compact_candidates::payload_row_count(payload, encoding, dimension)?,
            ),
        }
    }

    pub(crate) fn count_unmasked_unchanged_up_to<F>(
        &self,
        dimension: usize,
        eligible_mask: &[u64],
        cap: usize,
        is_changed: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        match self.inner {
            CandidateFrameInner::Decoded(page) => {
                if page.dimension() != dimension {
                    return Err(corrupt("invalid compact candidate page format"));
                }
                Ok(page.count_unmasked_unchanged_up_to(eligible_mask, cap, is_changed)?)
            }
            CandidateFrameInner::Plaintext { payload, encoding } => {
                let page = s3v_index::compact_candidates::decode(payload, encoding, dimension)?;
                Ok(page.count_unmasked_unchanged_up_to(eligible_mask, cap, is_changed)?)
            }
        }
    }

    pub(crate) fn count_scored_rows<F>(
        &self,
        dimension: usize,
        eligible_mask: Option<&[u64]>,
        is_excluded: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        match self.inner {
            CandidateFrameInner::Decoded(page) => {
                if page.dimension() != dimension {
                    return Err(corrupt("invalid compact candidate page format"));
                }
                Ok(page.count_scored_rows(eligible_mask, is_excluded)?)
            }
            CandidateFrameInner::Plaintext { payload, encoding } => {
                let page = s3v_index::compact_candidates::decode(payload, encoding, dimension)?;
                Ok(page.count_scored_rows(eligible_mask, is_excluded)?)
            }
        }
    }

    #[inline]
    pub(crate) fn skips_excluded_before_scoring(&self, eligible_mask: Option<&[u64]>) -> bool {
        eligible_mask.is_some()
            && matches!(
                self.inner,
                CandidateFrameInner::Decoded(page)
                    if matches!(
                        page.encoding(),
                        s3v_index::Encoding::Int8 | s3v_index::Encoding::OneBit
                    )
            )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_threshold_with_cluster_scorer_masked<F, V>(
        &self,
        scorer: &mut s3v_index::compact_candidates::PreparedClusterScorer<'_, 4>,
        center: Option<&[f64]>,
        metric: Metric,
        vector: &[f32],
        page_count: usize,
        cursor: u64,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        eligible_mask: Option<&[u64]>,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        match self.inner {
            CandidateFrameInner::Plaintext { payload, encoding } => score_plaintext_frame_masked(
                payload,
                encoding,
                center,
                metric,
                vector,
                page_count,
                cursor,
                cutoff,
                has_changed,
                is_changed,
                eligible_mask,
                visit,
            ),
            CandidateFrameInner::Decoded(page) => {
                if page.dimension() != vector.len() {
                    return Err(corrupt("invalid compact candidate page format"));
                }
                if page.max_ordinal() as usize >= page_count || page.max_sequence() > cursor {
                    return Err(corrupt("invalid compact candidate address"));
                }
                Ok(scorer.score_page_with_rows_masked(
                    page,
                    cutoff,
                    has_changed,
                    is_changed,
                    eligible_mask,
                    visit,
                )?)
            }
        }
    }
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn score_plaintext_frame_masked<F, V>(
    payload: &[u8],
    encoding: Encoding,
    center: Option<&[f64]>,
    metric: Metric,
    vector: &[f32],
    page_count: usize,
    cursor: u64,
    cutoff: &mut f64,
    has_changed: bool,
    mut is_changed: F,
    eligible_mask: Option<&[u64]>,
    mut visit: V,
) -> Result<bool>
where
    F: FnMut(&str) -> bool,
    V: FnMut(u32, u32, u64, &str, f64, &mut f64),
{
    let center = center.ok_or_else(|| corrupt("missing compact candidate center"))?;
    let page = s3v_index::compact_candidates::decode(payload, encoding, vector.len())?;
    if page.rows().any(|(ordinal, sequence, _)| {
        ordinal as usize >= page_count || sequence == 0 || sequence > cursor
    }) {
        return Err(corrupt("invalid compact candidate address"));
    }
    let mut eligible = false;
    page.score_with_metric_rows_masked(
        center,
        metric,
        vector,
        eligible_mask,
        |row_in_page, ordinal, sequence, key, distance| {
            if distance <= *cutoff {
                if has_changed && is_changed(key) {
                    return;
                }
                eligible = true;
                visit(row_in_page, ordinal, sequence, key, distance, cutoff);
            } else if !eligible && (!has_changed || !is_changed(key)) {
                eligible = true;
            }
        },
    )?;
    if eligible_mask.is_some() && !eligible {
        if !has_changed {
            eligible = !page.is_empty();
        } else {
            eligible = page.rows().any(|(_, _, key)| !is_changed(key));
        }
    }
    Ok(eligible)
}

/// Framed and bounded candidate data split from one immutable object by a
/// trusted root checkpoint adapter. The query side retains candidate ranking,
/// changed-key handling, member selection and canonical disagreement checks.
pub trait ProtectedCandidateBatch: Send + Sync {
    fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>>;

    fn frame_for_member(&self, member: usize) -> Result<Option<CandidateFrame<'_>>> {
        Ok(self
            .frames(member)?
            .into_iter()
            .find_map(|(frame_member, frame)| (frame_member == member).then_some(frame)))
    }

    fn supports_prepared_rabitq(&self) -> bool {
        false
    }

    fn colocated_rerank_slice(&self) -> Option<Bytes> {
        None
    }

    /// Estimated total resident heap + payload bytes owned by this batch (including any lazy decode state).
    fn resident_bytes_estimate(&self) -> usize {
        0
    }
}

/// One selected candidate row for selective rerank page materialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedRerankCandidate<'a> {
    pub key: &'a str,
    pub sequence: u64,
    pub cluster_row: Option<u32>,
}

/// One winning columnar row whose text and metadata were deferred during Stage A.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinnerMetadataRow<'a> {
    pub key: &'a str,
    pub expected_sequence: u64,
    pub row_in_page: u32,
}

/// Request for Stage B range-reading only winning rows' metadata/text from a columnar rerank page.
#[derive(Clone, Copy, Debug)]
pub struct WinnerMetadataRequest<'a> {
    pub reference: &'a ObjectRef,
    pub meta: &'a s3v_format::ColumnarRerankPageMeta,
    pub range_descriptor: Option<&'a EnvelopeRangeDescriptor>,
    pub base_offset: u64,
    pub colocated_rerank: Option<&'a Bytes>,
    pub rows: &'a [WinnerMetadataRow<'a>],
}

/// Parameters for selective rerank page reads.
#[derive(Clone, Copy)]
pub struct SelectedRerankRequest<'a> {
    pub selected: &'a [SelectedRerankCandidate<'a>],
    pub include_metadata: bool,
    pub per_row_metadata: Option<&'a [bool]>,
    pub colocated_rerank: Option<&'a Bytes>,
    pub columnar_meta: Option<&'a s3v_format::ColumnarRerankPageMeta>,
    pub range_descriptor: Option<&'a EnvelopeRangeDescriptor>,
    pub index_cache: &'a super::ColumnarRerankIndexCache,
}

impl<'a> SelectedRerankRequest<'a> {
    /// Attach per-row predicate metadata flags to this selective rerank request.
    pub fn with_per_row_metadata(mut self, per_row_metadata: &'a [bool]) -> Self {
        self.per_row_metadata = Some(per_row_metadata);
        self
    }
}

/// Bounded CPU admission policy for eager candidate-batch decoding.
#[derive(Clone)]
pub struct CandidateDecodeBudget {
    /// Process-wide candidate decode concurrency semaphore.
    pub shared: Arc<tokio::sync::Semaphore>,
    /// Maximum time to wait for a permit from `shared`.
    pub wait: std::time::Duration,
    /// Optional per-query serializer acquired after storage I/O and before `shared`,
    /// preserving parallel storage fetches without zero-wait self-rejection.
    pub query_gate: Option<Arc<tokio::sync::Semaphore>>,
}

#[async_trait]
pub trait ProtectedCheckpointView: Send + Sync {
    fn packed(&self) -> bool;
    fn page_count(&self) -> usize;
    fn page_may_match(&self, ordinal: usize, filter: &s3v_filter::Filter) -> bool;
    fn aggregate_page_filter(&self) -> Option<&s3v_format::checkpoint::PageFilter> {
        None
    }
    fn packed_totals(&self) -> Option<(usize, u64, u64)> {
        None
    }
    fn page_filter_bits(&self, _ordinal: usize) -> Option<&s3v_format::checkpoint::PageFilter> {
        None
    }
    fn resident_bytes_estimate(&self) -> usize {
        0
    }
    fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_>;
    fn page_key_bounds(&self, ordinal: usize) -> (&str, &str) {
        let identity = self.page_identity(ordinal);
        (identity.first, identity.last)
    }
    /// This view's rankable clusters, with center coordinates present.
    fn clusters(&self) -> Option<&[Cluster]>;
    /// Validated posting references and filter summaries. External coordinates
    /// may be absent until an ANN reader needs them.
    fn posting_metadata(&self) -> Option<&[Cluster]> {
        self.clusters()
    }
    /// Return an ANN-capable view of this same manifest when the canonical
    /// view omitted external coordinates. None means no hydration is needed.
    async fn with_centroid_coordinates(
        &self,
        _store: SnapshotReadRef<'_>,
    ) -> Result<Option<ProtectedView>> {
        Ok(None)
    }
    /// Centroid coordinates retained outside the decoded manifest.
    fn external_centroid_bytes(&self) -> usize {
        0
    }
    fn scaled_flat(&self) -> bool {
        false
    }
    fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
        None
    }

    fn hierarchical_l0_centers_f32(&self) -> Option<&s3v_index::FlatCentersF32> {
        None
    }
    fn has_hierarchical_l0_centers(&self) -> bool {
        self.hierarchical_l0_centers_f32().is_some() || self.hierarchical_l0_centers().is_some()
    }
    fn hierarchical_l0_centers_len(&self) -> usize {
        if let Some(flat) = self.hierarchical_l0_centers_f32() {
            flat.len()
        } else {
            self.hierarchical_l0_centers().map_or(0, <[Vec<f64>]>::len)
        }
    }
    fn hierarchical_l0_count(&self) -> usize {
        0
    }
    fn hierarchical_l1_encoded_bytes(&self, _l0: usize) -> Option<usize> {
        None
    }
    fn delta_overlay_encoded_bytes(&self) -> usize {
        0
    }
    fn checkpoint_directory_objects_bytes(&self) -> usize {
        0
    }
    fn has_delta_overlay(&self) -> bool {
        true
    }
    async fn load_hierarchical_l1_partition(
        &self,
        _store: SnapshotReadRef<'_>,
        _l0: usize,
    ) -> Result<Arc<HierarchicalL1Partition>> {
        Err(corrupt("checkpoint lacks hierarchical L1 partitions"))
    }
    async fn load_posting_filters(
        &self,
        _store: SnapshotReadRef<'_>,
        _partition: &HierarchicalL1Partition,
    ) -> Result<Option<Arc<PostingFilterIndex>>> {
        Ok(None)
    }
    /// Optional L1 delta overlay (`(deleted_keys, upserted_records)`) layered
    /// above the L2 base checkpoint and strictly beneath the live L0 WAL tail.
    async fn load_delta_overlay(
        &self,
        _store: SnapshotReadRef<'_>,
    ) -> Result<(BTreeSet<String>, Records)> {
        Ok((BTreeSet::new(), BTreeMap::new()))
    }
    async fn load_delta_overlay_for_keys(
        &self,
        store: SnapshotReadRef<'_>,
        _keys: &BTreeSet<&str>,
    ) -> Result<(BTreeSet<String>, Records)> {
        self.load_delta_overlay(store).await
    }
    fn full_precision_posting_byte_limit(&self) -> u64 {
        use s3v_format::layout::{
            MAX_CENTROID_BYTES, MAX_PACKED_CENTROID_BYTES, MAX_SCALED_FLAT_BYTES,
            MAX_TREE_CANONICAL_BYTES,
        };
        if self.has_hierarchical_l0_centers() {
            MAX_TREE_CANONICAL_BYTES
        } else if self.scaled_flat() {
            MAX_SCALED_FLAT_BYTES
        } else if self.packed() {
            MAX_PACKED_CENTROID_BYTES
        } else {
            MAX_CENTROID_BYTES
        }
    }
    fn compact_encoding(&self) -> Option<Encoding>;

    /// Return one validated, full-precision canonical page.
    async fn read_page(&self, store: SnapshotReadRef<'_>, ordinal: usize) -> Result<Records>;
    async fn read_page_keys(
        &self,
        store: SnapshotReadRef<'_>,
        ordinal: usize,
        _keys: &BTreeSet<&str>,
    ) -> Result<Records> {
        self.read_page(store, ordinal).await
    }
    async fn read_centroid_page(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
    ) -> Result<CentroidPageData>;

    /// Inspect framing and admit a fresh decoded value before page decode.
    /// The returned value carries ownership through every shared page `Arc`.
    /// Query caching deliberately has no unbudgeted fallback on this path.
    async fn read_centroid_page_with_budget(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        budget: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData>;
    async fn read_rerank_page(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>>;

    /// Fresh compact canonical pages must authenticate and validate framing,
    /// then admit document/map payload before materializing owned records.
    /// There is deliberately no legacy/unbudgeted default implementation.
    async fn read_page_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        ordinal: usize,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords>;

    /// Fresh local-rerank materialization, including its later map-key copies.
    async fn read_rerank_page_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords>;
    async fn read_selected_rerank_page_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        _request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        self.read_rerank_page_with_workspace(store, reference, workspace)
            .await
    }
    /// Selective rerank read supporting per-row predicate metadata flags (`per_row_metadata`).
    /// Views without a mixed-row reader fall back to `read_selected_rerank_page_with_workspace`
    /// with `include_metadata` set if any selected row requires metadata.
    async fn read_selected_rerank_page_mixed_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        mut request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        if let Some(flags) = request.per_row_metadata {
            if flags.len() != request.selected.len() {
                return Err(corrupt("selected rerank metadata mask length mismatch"));
            }
            request.include_metadata |= flags.iter().copied().any(std::convert::identity);
        }
        self.read_selected_rerank_page_with_workspace(store, reference, request, workspace)
            .await
    }
    /// Stage B range read fetching metadata and text only for winning columnar rows.
    async fn read_winner_metadata_with_workspace(
        &self,
        _store: SnapshotReadRef<'_>,
        _request: WinnerMetadataRequest<'_>,
        _workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<Vec<s3v_format::ColumnarRowMetadata>> {
        Err(QueryError::Invalid(
            "winner metadata range read unsupported by checkpoint view".into(),
        ))
    }
    /// Returns true if cold reads of `reference` should use selective range reads
    /// before promoting the full page into RAM cache on a repeat hit.
    fn rerank_page_prefers_selective(&self, _reference: &ObjectRef) -> bool {
        false
    }
    async fn read_candidate_batch(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        encoding: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>>;

    /// Reads and prepares a candidate batch using an explicit bounded CPU admission budget.
    async fn read_candidate_batch_with_cpu(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        encoding: Encoding,
        cpu: Option<CandidateDecodeBudget>,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        let _ = cpu;
        self.read_candidate_batch(store, reference, encoding).await
    }
}

pub type ProtectedView = Arc<dyn ProtectedCheckpointView>;

/// Root-owned trusted checkpoint readers. Every view returned by `open_view`
/// must own a fully decoded and aggregate-validated manifest. Methods returning
/// records use the existing canonical validation and page ordering checks.
#[async_trait]
pub trait ProtectedCheckpointFactory: Send + Sync {
    async fn original(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)>;

    async fn records(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<(Records, u64)>;

    async fn keys(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        keys: &BTreeSet<&str>,
    ) -> Result<Records>;

    // Keep Root pagination parameters explicit at the trusted reader boundary.
    #[allow(clippy::too_many_arguments)]
    async fn page(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        after: &str,
        limit: usize,
        changed: &BTreeSet<&str>,
    ) -> Result<Records>;

    async fn open_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<Arc<dyn ProtectedCheckpointView>>;

    /// Authenticate and validate the same manifest as an ANN view. Any
    /// external coordinates can be loaded later from that validated view.
    async fn open_canonical_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<ProtectedView> {
        self.open_view(store, id, schema, manifest).await
    }

    /// Authenticate and validate a manifest when only packed record pages (not
    /// external centroid directories) will be read.
    async fn open_record_view(
        &self,
        store: SnapshotReadRef<'_>,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<ProtectedView> {
        self.open_canonical_view(store, id, schema, manifest).await
    }
}

/// The existing process-local metrics sink, with no registry or transport in
/// this crate. All labels passed by snapshot execution are fixed internal
/// strings identical to the legacy call sites.
pub trait SnapshotObserver: Send + Sync {
    fn observe_checkpoint_load(&self, kind: &'static str);
    fn observe_centroid_page_lookup(&self, cache_hit: bool);
    fn observe_centroid_page_read(&self, encoded_bytes: usize);
    fn observe_compact_page_read(&self, kind: &'static str);
    fn observe_filtered_page_lookup(&self, cache_hit: bool);
    fn observe_posting_filter_lookup(&self, _source: &'static str, _outcome: &'static str) {}
    fn observe_centroid_query_route(&self, route: &'static str);
    fn observe_decoded_centroid_page(&self, _outcome: &'static str) {}
    fn set_decoded_centroid_page_gauge(&self, _kind: &'static str, _value: usize) {}
    fn adjust_decoded_centroid_page_reserved(&self, _delta: i64) {}
    fn observe_centroid_page_scratch(&self, _outcome: &'static str) {}
    fn set_centroid_page_scratch_gauge(&self, _kind: &'static str, _value: usize) {}
    fn set_decoded_wal_batch_gauge(&self, _kind: &'static str, _value: usize) {}
    fn adjust_decoded_wal_batch_reserved(&self, _delta: i64) {}
    fn observe_decoded_wal_batch(&self, _outcome: &'static str) {}
    fn set_compact_workspace_gauge(&self, _kind: &'static str, _value: usize) {}
    fn adjust_compact_workspace_reserved(&self, _delta: i64) {}
    fn observe_compact_workspace(&self, _outcome: &'static str) {}
    fn adjust_centroid_page_scratch_reserved(&self, _delta: i64) {}
}

#[cfg(test)]
pub(crate) struct UnitObserver;

#[cfg(test)]
impl SnapshotObserver for UnitObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}
}

impl QueryError {
    /// Retain a concrete root/backend error as a downcastable typed source.
    pub fn backend(source: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Backend(std::sync::Arc::new(source))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cluster(center: Vec<f64>) -> Cluster {
        Cluster {
            center,
            pages: Vec::new(),
            encoding: Some(Encoding::RaBitQ),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        }
    }

    #[test]
    fn hierarchical_l1_partition_rotated_centers_f32_lazily_caches_without_f64_cache() {
        let dim = 12;
        let c0: Vec<f64> = (0..dim).map(|i| (i as f64 - 5.0) * 0.25).collect();
        let c1: Vec<f64> = (0..dim).map(|i| ((i * 3) as f64 - 7.0) * 0.125).collect();
        let partition = HierarchicalL1Partition::new(
            0,
            vec![test_cluster(c0.clone()), test_cluster(c1.clone())],
            Some(Encoding::RaBitQ),
            false,
        );

        let f32_centers = partition
            .rotated_centers_f32(dim)
            .expect("valid f32 rotated centers");
        assert_eq!(f32_centers.len(), 2);
        // Must not populate the f64 rotated_centers cache when only f32 is requested.
        assert!(partition.rotated_centers.get().is_none());

        let f64_centers = partition
            .rotated_centers(dim)
            .expect("valid f64 rotated centers");
        assert_eq!(f32_centers.len(), f64_centers.len());
        for (got, expected_f64) in f32_centers.iter().zip(f64_centers) {
            let expected_f32: Vec<f32> = expected_f64.iter().map(|&v| v as f32).collect();
            assert_eq!(got.as_ref(), expected_f32.as_slice());
        }

        // Non-RaBitQ, zero dimension, and f32-overflowing center return None.
        let int8_partition =
            HierarchicalL1Partition::new(1, vec![test_cluster(c0)], Some(Encoding::Int8), false);
        assert!(int8_partition.rotated_centers_f32(dim).is_none());
        assert!(partition.rotated_centers_f32(0).is_none());

        let overflow_partition = HierarchicalL1Partition::new(
            2,
            vec![test_cluster(vec![f64::from(f32::MAX) * 2.0; 4])],
            Some(Encoding::RaBitQ),
            false,
        );
        assert!(overflow_partition.rotated_centers_f32(4).is_none());
    }
}
