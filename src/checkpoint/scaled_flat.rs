//! Full-precision postings and center objects for the scaled flat recipe.
use super::{
    CompactEncoding, centroid_blocks::Cluster, checked_reference, corrupt,
    page_budget::PageReservation,
};
use crate::{
    Error, Result,
    checkpoint::BuildPageBudget,
    model::{IndexId, IndexSchema, MAX_BATCH_BYTES, ObjectRef, VersionedDocument},
    storage::BlobStore,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use s3v_format::layout::{
    MAX_CLUSTERS, MAX_PACKED_CENTROID_PAGES, MAX_SCALED_FLAT_CLUSTERS, MAX_SCALED_FLAT_DIMENSION,
    MAX_SCALED_FLAT_PAGES,
};
use s3v_index::{
    FlatTrainingOptions,
    centroid_blocks::{ClusterFilterHints, MAX_FILTER_TERMS, term},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod reuse;
pub(crate) use reuse::{ReusablePostings, ReuseResources};

const RECIPE: u32 = 1;
const RECIPE_COMPACT: u32 = 2;
const SCALED_CENTER_DOWNLOAD_CONCURRENCY: usize = 4;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ScaledFlatDirectory {
    recipe: u32,
    training: FlatTrainingOptions,
    pub(super) centers: Vec<ObjectRef>,
    #[serde(default)]
    center_f32: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reused: Option<ReusedPostingScopes>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReusedPostingScopes {
    trained_through: u64,
    // Keys appear only for pages with a scope earlier than this checkpoint.
    watermarks: BTreeMap<String, u64>,
}

impl ScaledFlatDirectory {
    pub(super) fn retained_bytes(&self) -> u64 {
        let centers_bytes = super::object_ref_vec_bytes(&self.centers);
        let reused_bytes = self.reused.as_ref().map_or(0, |r| {
            r.watermarks.iter().fold(0_u64, |acc, (k, _)| {
                acc.saturating_add(
                    (k.capacity() as u64)
                        .saturating_add((size_of::<String>() + size_of::<u64>() + 48) as u64),
                )
            })
        });
        centers_bytes.saturating_add(reused_bytes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompactRerankMode {
    Canonical,
    LegacyLocal,
    ScaledLocal,
}

impl CompactRerankMode {
    fn from_clusters(prefix: &str, clusters: &[Cluster]) -> Self {
        match clusters
            .first()
            .and_then(|block| block.rerank_pages.first())
        {
            None => Self::Canonical,
            Some(first) if first.key.starts_with(&format!("{prefix}/scaled-rerank/")) => {
                Self::ScaledLocal
            }
            Some(_) => Self::LegacyLocal,
        }
    }

    fn is_local(self) -> bool {
        !matches!(self, Self::Canonical)
    }

    fn max_clusters(self) -> usize {
        match self {
            Self::LegacyLocal => MAX_CLUSTERS,
            Self::Canonical | Self::ScaledLocal => MAX_SCALED_FLAT_CLUSTERS,
        }
    }

    fn max_rerank_pages(self) -> usize {
        match self {
            Self::Canonical => 0,
            Self::LegacyLocal => MAX_PACKED_CENTROID_PAGES,
            Self::ScaledLocal => MAX_SCALED_FLAT_PAGES,
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Canonical | Self::LegacyLocal => super::centroid_blocks::RERANK_BLOCK_BYTES,
            Self::ScaledLocal => super::centroid_blocks::SCALED_RERANK_BLOCK_BYTES,
        }
    }

    fn rerank_family(self) -> &'static str {
        match self {
            Self::Canonical | Self::LegacyLocal => "centroid-rerank",
            Self::ScaledLocal => "scaled-rerank",
        }
    }
}

impl ScaledFlatDirectory {
    pub(super) fn validate(
        &self,
        id: &IndexId,
        prefix: &str,
        indexed_through: u64,
        clusters: &[Cluster],
        schema: &IndexSchema,
        canonical_pages: usize,
    ) -> Result<()> {
        let dimension = schema.dimension;
        let compact = self.recipe == RECIPE_COMPACT;
        let compact_mode = CompactRerankMode::from_clusters(prefix, clusters);
        let compact_encoding = if compact {
            let Some(
                encoding @ (CompactEncoding::Int8
                | CompactEncoding::RaBitQ
                | CompactEncoding::ExRaBitQ2
                | CompactEncoding::ExRaBitQ4),
            ) = clusters.first().and_then(|block| block.encoding)
            else {
                return Err(corrupt("scaled flat compact encoding invalid"));
            };
            encoding
        } else {
            CompactEncoding::Int8
        };
        if !matches!(self.recipe, RECIPE | RECIPE_COMPACT)
            || !self.center_f32
            || self.training.validate().is_err()
            || !(1..=MAX_SCALED_FLAT_CLUSTERS).contains(&clusters.len())
            || !(1..=MAX_SCALED_FLAT_DIMENSION).contains(&dimension)
            || (compact
                && (self.reused.is_some()
                    || clusters.len() > compact_mode.max_clusters()
                    || !compact_encoding.supported(schema)))
            || self.centers.len()
                != (clusters.len() * dimension * size_of::<f32>()).div_ceil(MAX_BATCH_BYTES)
        {
            return Err(corrupt("scaled flat directory bounds"));
        }
        let center_prefix = match &self.reused {
            Some(reused) if (1..indexed_through).contains(&reused.trained_through) => {
                let first = &self.centers[0];
                let source = child_prefix(id, first, "/scaled-centers/0")?;
                if source == prefix {
                    return Err(corrupt("reused scaled flat centers use current prefix"));
                }
                source
            }
            Some(_) => return Err(corrupt("invalid scaled flat center watermark")),
            None => prefix,
        };
        for (ordinal, reference) in self.centers.iter().enumerate() {
            checked_reference(
                reference,
                &format!("{center_prefix}/scaled-centers/{ordinal}"),
            )?;
        }
        let mut seen = BTreeSet::new();
        let mut reused_pages = 0;
        let mut pages = 0;
        let mut rerank_total = 0;
        let rerank_family = compact_mode.rerank_family();
        for (cluster, block) in clusters.iter().enumerate() {
            pages += block.pages.len();
            rerank_total += block.rerank_pages.len();
            let encoding_valid = if compact {
                block.encoding == Some(compact_encoding)
                    && (!block.rerank_pages.is_empty() == compact_mode.is_local())
            } else {
                block.encoding.is_none() && block.rerank_pages.is_empty()
            };
            if !block.center.is_empty()
                || !encoding_valid
                || block.pages.is_empty()
                || pages > MAX_SCALED_FLAT_PAGES
                || rerank_total > compact_mode.max_rerank_pages()
                || block.filter_terms.as_ref().is_some_and(|terms| {
                    terms.len() > MAX_FILTER_TERMS
                        || terms.windows(2).any(|pair| pair[0] >= pair[1])
                })
                || block
                    .filter_hints
                    .as_ref()
                    .is_some_and(|hints| !hints.is_valid())
            {
                return Err(corrupt("invalid scaled flat posting"));
            }
            for (ordinal, reference) in block.rerank_pages.iter().enumerate() {
                checked_reference(
                    reference,
                    &format!("{prefix}/{rerank_family}/{cluster}/{ordinal}"),
                )?;
                if !seen.insert(&reference.key) {
                    return Err(corrupt("duplicate scaled flat rerank reference"));
                }
            }
            for (ordinal, reference) in block.pages.iter().enumerate() {
                if let Some(watermark) = self
                    .reused
                    .as_ref()
                    .and_then(|scopes| scopes.watermarks.get(&reference.key))
                {
                    let source_ordinal = reference.key.rsplit('/').next().unwrap_or_default();
                    let suffix = format!("/scaled-postings/{cluster}/{source_ordinal}");
                    let source = child_prefix(id, reference, &suffix)?;
                    if source == prefix
                        || !(self.reused.as_ref().unwrap().trained_through..indexed_through)
                            .contains(watermark)
                    {
                        return Err(corrupt("invalid reused scaled flat posting scope"));
                    }
                    reused_pages += 1;
                } else {
                    checked_reference(
                        reference,
                        &format!("{prefix}/scaled-postings/{cluster}/{ordinal}"),
                    )?;
                }
                if !seen.insert(&reference.key) {
                    return Err(corrupt("duplicate scaled flat posting reference"));
                }
            }
        }
        if self
            .reused
            .as_ref()
            .is_some_and(|scopes| scopes.watermarks.len() != reused_pages)
        {
            return Err(corrupt("unexpected reused scaled flat posting scope"));
        }
        if 1 + canonical_pages + pages + rerank_total + self.centers.len()
            > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            return Err(corrupt("scaled flat checkpoint reference count"));
        }
        Ok(())
    }

    pub(super) fn has_reused_scopes(&self) -> bool {
        self.reused.is_some()
    }

    pub(super) fn page_watermark(&self, reference: &ObjectRef, current: u64) -> u64 {
        self.reused
            .as_ref()
            .and_then(|scopes| scopes.watermarks.get(&reference.key))
            .copied()
            .unwrap_or(current)
    }

    pub(super) async fn hydrate(
        &self,
        store: &dyn BlobStore,
        clusters: &mut [Cluster],
        dimension: usize,
    ) -> Result<()> {
        if !self.center_f32 {
            return Err(corrupt("unsupported legacy f64 scaled flat centers"));
        }
        let scalar_bytes = size_of::<f32>();
        let total = clusters.len() * dimension;
        let values_per_object = MAX_BATCH_BYTES / scalar_bytes;
        let expected_counts: Vec<usize> = (0..total)
            .step_by(values_per_object)
            .map(|first| (total - first).min(values_per_object))
            .collect();
        if self.centers.len() != expected_counts.len() {
            return Err(corrupt("scaled flat center object length"));
        }
        for cluster in clusters.iter_mut() {
            cluster.center.reserve_exact(dimension);
        }
        let mut payloads: Vec<Option<Bytes>> = vec![None; self.centers.len()];
        let mut in_flight = futures::stream::FuturesUnordered::new();
        for (idx, reference) in self.centers.iter().enumerate() {
            if in_flight.len() >= SCALED_CENTER_DOWNLOAD_CONCURRENCY {
                let (done_idx, payload) = in_flight
                    .next()
                    .await
                    .expect("bounded scaled center queue non-empty")?;
                payloads[done_idx] = Some(payload);
            }
            in_flight.push(async move {
                let payload = store.get(reference).await?;
                Ok::<_, Error>((idx, payload))
            });
        }
        while let Some(item) = in_flight.next().await {
            let (done_idx, payload) = item?;
            payloads[done_idx] = Some(payload);
        }

        let mut row = 0;
        for (payload, expected) in payloads.into_iter().zip(expected_counts) {
            let payload = payload.ok_or_else(|| corrupt("missing scaled flat center chunk"))?;
            if payload.len() != expected * scalar_bytes {
                return Err(corrupt("scaled flat center object length"));
            }
            for bytes in payload.chunks_exact(size_of::<f32>()) {
                let coordinate = f32::from_le_bytes(bytes.try_into().expect("four bytes"));
                if !coordinate.is_finite() {
                    return Err(corrupt("invalid scaled flat center coordinate"));
                }
                clusters[row / dimension].center.push(f64::from(coordinate));
                row += 1;
            }
        }
        Ok(())
    }
}

fn child_prefix<'a>(
    id: &crate::model::IndexId,
    reference: &'a ObjectRef,
    suffix: &str,
) -> Result<&'a str> {
    let prefix = reference
        .key
        .strip_suffix(suffix)
        .ok_or_else(|| corrupt("invalid reusable scaled flat path"))?;
    crate::storage::deletion_path(id, reference)?;
    Ok(prefix)
}

fn append_filter_terms(summary: &mut Option<BTreeSet<u64>>, record: &VersionedDocument) {
    if let Some(terms) = summary {
        for (field, value) in &record.document.metadata {
            terms.insert(term(field, value));
            if terms.len() > MAX_FILTER_TERMS {
                *summary = None;
                break;
            }
        }
    }
}

struct Page {
    body: Vec<u8>,
    _charge: PageReservation,
}

struct Posting {
    pages: Vec<Page>,
    filter_terms: Option<BTreeSet<u64>>,
    filter_hints: ClusterFilterHints,
}

pub(crate) struct PostingPages {
    postings: Vec<Posting>,
    prefix: Vec<u8>,
    budget: BuildPageBudget,
    pages: usize,
}

impl PostingPages {
    pub(crate) fn new(clusters: usize, prefix: Vec<u8>, budget: BuildPageBudget) -> Self {
        Self {
            postings: (0..clusters)
                .map(|_| Posting {
                    pages: Vec::new(),
                    filter_terms: Some(BTreeSet::new()),
                    filter_hints: ClusterFilterHints::default(),
                })
                .collect(),
            prefix,
            budget,
            pages: 0,
        }
    }

    pub(crate) fn append(
        &mut self,
        cluster: usize,
        frame: &[u8],
        record: &VersionedDocument,
    ) -> Result<()> {
        let posting = &mut self.postings[cluster];
        if posting
            .pages
            .last()
            .is_none_or(|page| page.body.len() + frame.len() > MAX_BATCH_BYTES)
        {
            if self.pages == MAX_SCALED_FLAT_PAGES {
                return Err(Error::Capacity("scaled flat posting page count".into()));
            }
            let charge = self.budget.try_reserve(MAX_BATCH_BYTES)?;
            let mut body = Vec::with_capacity(MAX_BATCH_BYTES);
            body.extend_from_slice(&self.prefix);
            posting.pages.push(Page {
                body,
                _charge: charge,
            });
            self.pages += 1;
        }
        posting
            .pages
            .last_mut()
            .expect("an admitted posting page")
            .body
            .extend_from_slice(frame);
        append_filter_terms(&mut posting.filter_terms, record);
        posting
            .filter_hints
            .observe_metadata(&record.document.metadata);
        Ok(())
    }

    pub(crate) fn finish(
        self,
        centers: Vec<Vec<f64>>,
        training: FlatTrainingOptions,
    ) -> ScaledPostings {
        ScaledPostings {
            postings: self.postings,
            centers,
            training,
            pages: self.pages,
        }
    }
}

pub(crate) struct ScaledPostings {
    postings: Vec<Posting>,
    centers: Vec<Vec<f64>>,
    training: FlatTrainingOptions,
    pages: usize,
}

impl ScaledPostings {
    pub(super) async fn upload(
        self,
        store: &dyn BlobStore,
        prefix: &str,
        canonical_pages: usize,
    ) -> Result<(Vec<Cluster>, ScaledFlatDirectory)> {
        let dimension = self.centers.first().map_or(0, Vec::len);
        let occupied = self
            .postings
            .iter()
            .filter(|posting| !posting.pages.is_empty())
            .count();
        let coordinate_bytes = occupied * dimension * size_of::<f32>();
        let center_objects = coordinate_bytes.div_ceil(MAX_BATCH_BYTES);
        if 1 + canonical_pages + self.pages + center_objects
            > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            return Err(Error::Capacity(
                "scaled flat checkpoint reference count".into(),
            ));
        }
        let mut center_values = Vec::with_capacity(coordinate_bytes);
        let mut clusters = Vec::with_capacity(occupied);
        let mut posting_uploads = Vec::with_capacity(self.pages);
        for (center, posting) in self.centers.into_iter().zip(self.postings) {
            if posting.pages.is_empty() {
                continue;
            }
            for coordinate in center {
                let narrowed = coordinate as f32;
                if !coordinate.is_finite() || !narrowed.is_finite() {
                    return Err(corrupt("invalid scaled flat center coordinate"));
                }
                center_values.extend_from_slice(&narrowed.to_le_bytes());
            }
            let cluster = clusters.len();
            let page_count = posting.pages.len();
            for (ordinal, page) in posting.pages.into_iter().enumerate() {
                posting_uploads.push((cluster, ordinal, page));
            }
            clusters.push(Cluster {
                center: Vec::new(),
                pages: Vec::with_capacity(page_count),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: posting
                    .filter_terms
                    .map(|terms| terms.into_iter().collect()),
                filter_hints: Some(posting.filter_hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
        }
        let uploaded_postings: Vec<(usize, ObjectRef)> = futures::stream::iter(posting_uploads)
            .map(|(cluster, ordinal, page)| async move {
                let key = format!("{prefix}/scaled-postings/{cluster}/{ordinal}");
                let reference = store.put(&key, Bytes::from(page.body)).await?;
                checked_reference(&reference, &key)?;
                drop(page._charge);
                Ok::<_, Error>((cluster, reference))
            })
            .buffered(4)
            .try_collect()
            .await?;
        for (cluster, reference) in uploaded_postings {
            clusters[cluster].pages.push(reference);
        }
        let centers = upload_centers(store, prefix, center_values, coordinate_bytes).await?;
        Ok((
            clusters,
            ScaledFlatDirectory {
                recipe: RECIPE,
                training: self.training,
                centers,
                center_f32: true,
                reused: None,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn upload_compact(
        mut self,
        store: &dyn BlobStore,
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
        prefix: &str,
        canonical_pages: usize,
        encoding: CompactEncoding,
        local_rerank: bool,
        canonical_ranges: Option<&[super::RecordPageRange]>,
    ) -> Result<(Vec<Cluster>, ScaledFlatDirectory)> {
        let dimension = self.centers.first().map_or(0, Vec::len);
        let occupied = self
            .postings
            .iter()
            .filter(|posting| !posting.pages.is_empty())
            .count();
        if !matches!(
            encoding,
            CompactEncoding::Int8
                | CompactEncoding::RaBitQ
                | CompactEncoding::ExRaBitQ2
                | CompactEncoding::ExRaBitQ4
        ) || dimension == 0
            || !encoding.supported(schema)
            || occupied == 0
            || occupied > MAX_SCALED_FLAT_CLUSTERS
            || (!local_rerank && canonical_ranges.is_none())
        {
            return self.upload(store, prefix, canonical_pages).await;
        }
        let coordinate_bytes = occupied * dimension * size_of::<f32>();
        let center_objects = coordinate_bytes.div_ceil(MAX_BATCH_BYTES);
        let mut center_values = Vec::with_capacity(coordinate_bytes);
        for (center, posting) in self.centers.iter().zip(&self.postings) {
            if posting.pages.is_empty() {
                continue;
            }
            for &coordinate in center {
                let narrowed = coordinate as f32;
                if !coordinate.is_finite() || !narrowed.is_finite() {
                    return Err(corrupt("invalid scaled flat center coordinate"));
                }
                center_values.extend_from_slice(&narrowed.to_le_bytes());
            }
        }

        let has_canonical_fallback = canonical_ranges.is_some();
        let mut built = None;
        if local_rerank {
            if occupied <= MAX_CLUSTERS {
                built = build_compact_uploads(
                    &self.centers,
                    &mut self.postings,
                    id,
                    schema,
                    cursor,
                    encoding,
                    CompactRerankMode::LegacyLocal,
                    false,
                    canonical_pages,
                    center_objects,
                    None,
                )?;
            }
            if built.is_none() {
                built = build_compact_uploads(
                    &self.centers,
                    &mut self.postings,
                    id,
                    schema,
                    cursor,
                    encoding,
                    CompactRerankMode::ScaledLocal,
                    !has_canonical_fallback,
                    canonical_pages,
                    center_objects,
                    canonical_ranges,
                )?;
            }
        }
        let built = match built {
            Some(built) => built,
            None => build_compact_uploads(
                &self.centers,
                &mut self.postings,
                id,
                schema,
                cursor,
                encoding,
                CompactRerankMode::Canonical,
                true,
                canonical_pages,
                center_objects,
                canonical_ranges,
            )?
            .ok_or_else(|| corrupt("canonical rerank requires canonical ranges"))?,
        };
        drop(self.postings);

        let mut clusters = built.clusters;
        let rerank_uploads = built.rerank_uploads;
        let rerank_family = built.rerank_mode.rerank_family();
        if 1 + canonical_pages + built.compact_total + rerank_uploads.len() + center_objects
            > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            return Err(Error::Capacity(
                "scaled flat checkpoint reference count".into(),
            ));
        }

        let uploaded_compact: Vec<(usize, ObjectRef)> =
            futures::stream::iter(built.compact_uploads)
                .map(|(cluster, ordinal, bytes)| async move {
                    let key = format!("{prefix}/scaled-postings/{cluster}/{ordinal}");
                    let reference = store.put(&key, bytes).await?;
                    checked_reference(&reference, &key)?;
                    Ok::<_, Error>((cluster, reference))
                })
                .buffered(4)
                .try_collect()
                .await?;
        for (cluster, reference) in uploaded_compact {
            clusters[cluster].pages.push(reference);
        }

        let uploaded_rerank: Vec<(usize, ObjectRef)> = futures::stream::iter(rerank_uploads)
            .map(|(cluster, ordinal, bytes)| async move {
                let key = format!("{prefix}/{rerank_family}/{cluster}/{ordinal}");
                let reference = store.put(&key, bytes).await?;
                checked_reference(&reference, &key)?;
                Ok::<_, Error>((cluster, reference))
            })
            .buffered(4)
            .try_collect()
            .await?;
        for (cluster, reference) in uploaded_rerank {
            clusters[cluster].rerank_pages.push(reference);
        }

        let centers = upload_centers(store, prefix, center_values, coordinate_bytes).await?;
        Ok((
            clusters,
            ScaledFlatDirectory {
                recipe: RECIPE_COMPACT,
                training: self.training,
                centers,
                center_f32: true,
                reused: None,
            },
        ))
    }
}

struct CompactUploads {
    clusters: Vec<Cluster>,
    compact_uploads: Vec<(usize, usize, Bytes)>,
    rerank_uploads: Vec<(usize, usize, Bytes)>,
    compact_total: usize,
    rerank_mode: CompactRerankMode,
}

#[allow(clippy::too_many_arguments)]
fn build_compact_uploads(
    centers: &[Vec<f64>],
    postings: &mut [Posting],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    encoding: CompactEncoding,
    rerank_mode: CompactRerankMode,
    drain_pages: bool,
    canonical_pages: usize,
    center_objects: usize,
    canonical_ranges: Option<&[super::RecordPageRange]>,
) -> Result<Option<CompactUploads>> {
    let dimension = centers.first().map_or(0, Vec::len);
    if dimension == 0 {
        return Err(corrupt("empty scaled flat centers"));
    }
    let rows_per_page = encoding.max_page_rows(dimension);
    let max_rerank_pages = rerank_mode.max_rerank_pages();
    let rerank_block_bytes = rerank_mode.block_bytes();
    let mut clusters = Vec::new();
    let mut compact_uploads = Vec::new();
    let mut rerank_uploads = Vec::new();
    let mut compact_total = 0usize;
    let mut rerank_total = 0usize;

    for (center, posting) in centers.iter().zip(postings.iter_mut()) {
        if posting.pages.is_empty() {
            continue;
        }
        let drained = if drain_pages {
            std::mem::take(&mut posting.pages)
        } else {
            Vec::new()
        };
        let source_pages = if drain_pages {
            drained.as_slice()
        } else {
            posting.pages.as_slice()
        };
        let mut cluster_records = Vec::new();
        for page in source_pages {
            let decoded =
                super::packed_vectors::decode_packed_records(&page.body, id, schema, cursor)?;
            cluster_records.extend(decoded);
        }
        drop(drained);
        cluster_records.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        let rerank_blocks = if rerank_mode.is_local() {
            let blocks = super::packed_vectors::encode_pages_with_limit(
                id,
                schema,
                cursor,
                cluster_records.iter(),
                rerank_block_bytes,
            )?;
            rerank_total += blocks.len();
            if rerank_total > max_rerank_pages {
                if matches!(rerank_mode, CompactRerankMode::LegacyLocal)
                    || canonical_ranges.is_some()
                {
                    return Ok(None);
                }
                return Err(Error::Capacity(
                    "scaled flat compact rerank page count".into(),
                ));
            }
            blocks
        } else {
            Vec::new()
        };

        let cluster = clusters.len();
        let mut compact_count = 0usize;
        for chunk in cluster_records.chunks(rows_per_page) {
            let rows = chunk
                .iter()
                .map(|record| {
                    let key = record.document.key.as_str();
                    if rerank_mode.is_local() {
                        let ordinal =
                            rerank_blocks.partition_point(|(_, range)| range.last() < key);
                        rerank_blocks
                            .get(ordinal)
                            .filter(|(_, range)| range.first() <= key)
                            .map(|_| (ordinal as u32, record))
                            .ok_or_else(|| corrupt("missing scaled flat compact rerank block"))
                    } else {
                        let ranges = canonical_ranges.ok_or_else(|| {
                            corrupt("missing canonical ranges for compact scaled flat")
                        })?;
                        let ordinal = ranges.partition_point(|range| range.last() < key);
                        ranges
                            .get(ordinal)
                            .filter(|range| range.first() <= key)
                            .map(|_| (ordinal as u32, record))
                            .ok_or_else(|| corrupt("missing scaled flat canonical record range"))
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let payload = super::compact_candidates::encode_with_metric(
                encoding,
                schema.metric,
                center,
                dimension,
                rows,
            )?;
            compact_uploads.push((cluster, compact_count, payload));
            compact_count += 1;
        }
        compact_total += compact_count;
        if compact_total > MAX_SCALED_FLAT_PAGES {
            return Err(Error::Capacity(
                "scaled flat compact posting page count".into(),
            ));
        }
        if 1 + canonical_pages + compact_total + rerank_total + center_objects
            > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            if matches!(rerank_mode, CompactRerankMode::LegacyLocal)
                || (rerank_mode.is_local() && canonical_ranges.is_some())
            {
                return Ok(None);
            }
            return Err(Error::Capacity(
                "scaled flat checkpoint reference count".into(),
            ));
        }
        let rerank_len = rerank_blocks.len();
        for (ordinal, (bytes, _)) in rerank_blocks.into_iter().enumerate() {
            rerank_uploads.push((cluster, ordinal, bytes));
        }
        clusters.push(Cluster {
            center: Vec::new(),
            pages: Vec::with_capacity(compact_count),
            encoding: Some(encoding),
            rerank_pages: Vec::with_capacity(rerank_len),
            filter_terms: posting
                .filter_terms
                .as_ref()
                .map(|terms| terms.iter().copied().collect()),
            filter_hints: Some(posting.filter_hints.clone()),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
    }

    Ok(Some(CompactUploads {
        clusters,
        compact_uploads,
        rerank_uploads,
        compact_total,
        rerank_mode,
    }))
}

async fn upload_centers(
    store: &dyn BlobStore,
    prefix: &str,
    center_values: Vec<u8>,
    coordinate_bytes: usize,
) -> Result<Vec<ObjectRef>> {
    let center_values = Bytes::from(center_values);
    futures::stream::iter(
        (0..coordinate_bytes)
            .step_by(MAX_BATCH_BYTES)
            .enumerate()
            .map(|(ordinal, first)| {
                let bytes =
                    center_values.slice(first..(first + MAX_BATCH_BYTES).min(coordinate_bytes));
                (ordinal, bytes)
            }),
    )
    .map(|(ordinal, bytes)| async move {
        let key = format!("{prefix}/scaled-centers/{ordinal}");
        let reference = store.put(&key, bytes).await?;
        checked_reference(&reference, &key)?;
        Ok::<_, Error>(reference)
    })
    .buffered(4)
    .try_collect()
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::IndexId;

    #[test]
    fn reused_postings_require_current_or_exact_prior_cluster_scope() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let source = crate::checkpoint::new_prefix(&id);
        let current = crate::checkpoint::new_prefix(&id);
        let reference = |key: String| ObjectRef {
            key,
            sha256: "a".repeat(64),
            bytes: 128,
        };
        let previous = reference(format!("{source}/scaled-postings/0/2"));
        let training = crate::engine::FlatCutTrainingOptions::default().trainer;
        let directory = ScaledFlatDirectory {
            recipe: RECIPE,
            training,
            centers: vec![reference(format!("{source}/scaled-centers/0"))],
            center_f32: true,
            reused: Some(ReusedPostingScopes {
                trained_through: 10,
                watermarks: BTreeMap::from([(previous.key.clone(), 10)]),
            }),
        };
        let cluster = Cluster {
            center: Vec::new(),
            pages: vec![
                previous.clone(),
                reference(format!("{current}/scaled-postings/0/1")),
            ],
            filter_terms: None,
            filter_hints: None,
            encoding: None,
            rerank_pages: Vec::new(),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 1,
            metric: crate::model::Metric::Euclidean,
        };
        let validate = |directory: &ScaledFlatDirectory, cluster: &Cluster| {
            directory.validate(&id, &current, 12, std::slice::from_ref(cluster), &schema, 0)
        };
        validate(&directory, &cluster).unwrap();
        assert_eq!(directory.page_watermark(&previous, 12), 10);
        assert_eq!(directory.page_watermark(&cluster.pages[1], 12), 12);

        let mut changed = directory.clone();
        changed
            .reused
            .as_mut()
            .unwrap()
            .watermarks
            .insert(previous.key.clone(), 12);
        assert!(validate(&changed, &cluster).is_err());

        let mut changed = directory.clone();
        changed.reused.as_mut().unwrap().watermarks.clear();
        assert!(validate(&changed, &cluster).is_err());

        for key in [
            format!("{source}/scaled-postings/1/2"),
            format!("{source}/scaled-postings/0/02"),
            previous.key.replace("/indexes/index/", "/indexes/foreign/"),
            format!("{current}/scaled-postings/0/0"),
        ] {
            let mut wrong_cluster = cluster.clone();
            wrong_cluster.pages[0] = reference(key.clone());
            let mut changed = directory.clone();
            changed.reused.as_mut().unwrap().watermarks = BTreeMap::from([(key, 10)]);
            assert!(validate(&changed, &wrong_cluster).is_err());
        }
    }

    #[tokio::test]
    async fn scaled_flat_int8_build_validate_and_query_recall() {
        use crate::{
            engine::{Engine, FlatCutTrainingOptions, Principal, VectorReadStage},
            metadata::object::ObjectMetadata,
            model::{Document, FORMAT_VERSION, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use s3v_query::snapshot::ProtectedCheckpointFactory as _;
        use std::sync::Arc;

        let backend = Arc::new(object_store::memory::InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata = Arc::new(ObjectMetadata::new(backend, "scaled_int8_test", None).unwrap());
        let mut flat = FlatCutTrainingOptions::default();
        flat.trainer.target_posting_bytes = 64 * 1024;
        let engine = crate::object_runtime::configure_int8_compact_candidates(
            Engine::new(metadata.clone(), store.clone())
                .with_vector_only_checkpoints(true)
                .with_scaled_flat_centroids(flat)
                .unwrap()
                .with_centroid_probes(6)
                .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
                .with_shared_checkpoint_loads(true)
                .with_centroid_training_budget(32 * 1024 * 1024)
                .unwrap(),
            Some(64),
            true,
        );
        let id = IndexId {
            tenant: "tenant".into(),
            index: "scaled-int8".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 32,
            metric: Metric::Cosine,
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .ensure_api_writer(&principal, &id, "writer")
            .await
            .unwrap();

        let count = s3v_index::MIN_RECORDS;
        let mut docs = Vec::with_capacity(count);
        for i in 0..count {
            let mut vec = vec![0.05_f32; 32];
            vec[i % 16] = 1.0;
            vec[(i * 7 + 3) % 32] += 0.35;
            let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in &mut vec {
                *v /= norm;
            }
            docs.push(Document {
                key: format!("doc-{i:04}"),
                vector: vec,
                metadata: BTreeMap::from([("bucket".into(), serde_json::json!(i % 4))]),
                text: None,
            });
        }
        for (chunk_idx, chunk) in docs.chunks(128).enumerate() {
            let mutations = chunk
                .iter()
                .cloned()
                .map(|document| Mutation::Upsert { document })
                .collect();
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("seed-{chunk_idx}"),
                    mutations,
                )
                .await
                .unwrap();
        }
        let manifest = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        engine.compact_if_needed(&principal, &id).await.unwrap();

        let query_store = crate::storage::query::RootQueryStore::new(store.as_ref());
        let view = crate::checkpoint::protected_view::RootCheckpointFactory::default()
            .open_view(&query_store, &id, &schema, &manifest)
            .await
            .unwrap();
        assert!(view.scaled_flat());
        assert_eq!(view.compact_encoding(), Some(CompactEncoding::Int8));

        let query = docs[17].vector.clone();
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .map(|doc| {
                let dot: f64 = doc
                    .vector
                    .iter()
                    .zip(&query)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                (1.0 - dot, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let truth: BTreeSet<String> = exact.into_iter().take(10).map(|(_, k)| k).collect();

        let (res, _) = engine
            .query_vector_documents(
                &principal,
                &id,
                &query,
                10,
                None,
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        let hits: BTreeSet<String> = res.hits.into_iter().map(|h| h.key).collect();
        let overlap = hits.intersection(&truth).count();
        assert!(overlap >= 9, "expected recall@10 >= 0.90, got {overlap}/10");
    }

    #[tokio::test]
    async fn scaled_flat_directory_hydrates_f32_and_rejects_legacy_f64_centers() {
        use crate::{model::Metric, storage::ObjectStoreBlob};
        use std::sync::Arc;

        let backend = Arc::new(object_store::memory::InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let id = IndexId {
            tenant: "tenant-hydrate".into(),
            index: "idx".into(),
        };
        let prefix = crate::checkpoint::new_prefix(&id);
        let clusters_len = 200_usize;
        let dimension = 1_536_usize;
        let training = crate::engine::FlatCutTrainingOptions::default().trainer;

        // 200 * 1536 * 4 = 1,228,800 B (> 1 MiB -> 2 center chunks for f32).
        let f32_values: Vec<f32> = (0..clusters_len * dimension)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.5)
            .collect();
        let f32_bytes: Vec<u8> = f32_values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f32_refs = upload_centers(
            store.as_ref(),
            &format!("{prefix}/f32"),
            f32_bytes.clone(),
            f32_bytes.len(),
        )
        .await
        .unwrap();
        assert_eq!(f32_refs.len(), 2);

        let dir_f32 = ScaledFlatDirectory {
            recipe: RECIPE,
            training,
            centers: f32_refs,
            center_f32: true,
            reused: None,
        };
        let mut hydrated_f32: Vec<Cluster> = (0..clusters_len)
            .map(|_| Cluster {
                center: Vec::new(),
                pages: vec![ObjectRef {
                    key: format!("{prefix}/scaled-postings/0/0"),
                    sha256: "b".repeat(64),
                    bytes: 64,
                }],
                filter_terms: None,
                filter_hints: None,
                encoding: None,
                rerank_pages: Vec::new(),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        dir_f32
            .hydrate(store.as_ref(), &mut hydrated_f32, dimension)
            .await
            .unwrap();
        assert_eq!(
            hydrated_f32[0].center[0].to_bits(),
            f64::from(f32_values[0]).to_bits()
        );
        assert_eq!(
            hydrated_f32[clusters_len - 1].center[dimension - 1].to_bits(),
            f64::from(f32_values[clusters_len * dimension - 1]).to_bits()
        );

        // Legacy f64 manifest (`center_f32` omitted in JSON -> false) is rejected fail-closed.
        let f64_bytes: Vec<u8> = f32_values
            .iter()
            .flat_map(|&v| f64::from(v).to_le_bytes())
            .collect();
        let f64_refs = upload_centers(
            store.as_ref(),
            &format!("{prefix}/f64"),
            f64_bytes.clone(),
            f64_bytes.len(),
        )
        .await
        .unwrap();
        assert_eq!(f64_refs.len(), 3);
        let legacy_json = serde_json::json!({
            "recipe": RECIPE,
            "training": training,
            "centers": f64_refs,
        });
        let dir_f64: ScaledFlatDirectory = serde_json::from_value(legacy_json).unwrap();
        assert!(!dir_f64.center_f32);
        let mut hydrated_f64: Vec<Cluster> = (0..clusters_len)
            .map(|_| Cluster {
                center: Vec::new(),
                pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                encoding: None,
                rerank_pages: Vec::new(),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        let schema = IndexSchema {
            version: 1,
            dimension,
            metric: Metric::Euclidean,
        };
        assert!(matches!(
            dir_f64.validate(&id, &prefix, 1, &hydrated_f64, &schema, 0),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            dir_f64
                .hydrate(store.as_ref(), &mut hydrated_f64, dimension)
                .await,
            Err(Error::Corrupt(_))
        ));

        // Non-finite f32 coordinate fails closed as Corrupt.
        let bad_ref = store
            .put(
                &format!("{prefix}/bad/scaled-centers/0"),
                Bytes::copy_from_slice(&f32::NAN.to_le_bytes()),
            )
            .await
            .unwrap();
        let bad_dir = ScaledFlatDirectory {
            recipe: RECIPE,
            training,
            centers: vec![bad_ref],
            center_f32: true,
            reused: None,
        };
        let mut bad_clusters = vec![Cluster {
            center: Vec::new(),
            pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            encoding: None,
            rerank_pages: Vec::new(),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        }];
        let _ = Metric::Euclidean;
        assert!(matches!(
            bad_dir.hydrate(store.as_ref(), &mut bad_clusters, 1).await,
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn compact_directory_validate_allows_canonical_above_max_clusters_and_enforces_uniform_rerank()
    {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let prefix = crate::checkpoint::new_prefix(&id);
        let reference = |key: String| ObjectRef {
            key,
            sha256: "a".repeat(64),
            bytes: 128,
        };
        let training = crate::engine::FlatCutTrainingOptions::default().trainer;
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: crate::model::Metric::Cosine,
        };
        let cluster_count = MAX_CLUSTERS + 8;
        let directory = ScaledFlatDirectory {
            recipe: RECIPE_COMPACT,
            training,
            centers: vec![reference(format!("{prefix}/scaled-centers/0"))],
            center_f32: true,
            reused: None,
        };
        let canonical_clusters: Vec<Cluster> = (0..cluster_count)
            .map(|cluster| Cluster {
                center: Vec::new(),
                pages: vec![reference(format!("{prefix}/scaled-postings/{cluster}/0"))],
                filter_terms: None,
                filter_hints: None,
                encoding: Some(CompactEncoding::Int8),
                rerank_pages: Vec::new(),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        directory
            .validate(&id, &prefix, 1, &canonical_clusters, &schema, 1)
            .unwrap();

        // Mixing local and canonical rerank modes across clusters fails closed.
        let mut mixed = canonical_clusters.clone();
        mixed[0].rerank_pages = vec![reference(format!("{prefix}/centroid-rerank/0/0"))];
        assert!(matches!(
            directory.validate(&id, &prefix, 1, &mixed, &schema, 1),
            Err(Error::Corrupt(_))
        ));

        // Legacy centroid-rerank above MAX_CLUSTERS is rejected.
        let local_over: Vec<Cluster> = (0..cluster_count)
            .map(|cluster| Cluster {
                center: Vec::new(),
                pages: vec![reference(format!("{prefix}/scaled-postings/{cluster}/0"))],
                filter_terms: None,
                filter_hints: None,
                encoding: Some(CompactEncoding::Int8),
                rerank_pages: vec![reference(format!("{prefix}/centroid-rerank/{cluster}/0"))],
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        assert!(matches!(
            directory.validate(&id, &prefix, 1, &local_over, &schema, 1),
            Err(Error::Corrupt(_))
        ));

        // Scaled-rerank above MAX_CLUSTERS is accepted.
        let scaled_over: Vec<Cluster> = (0..cluster_count)
            .map(|cluster| Cluster {
                center: Vec::new(),
                pages: vec![reference(format!("{prefix}/scaled-postings/{cluster}/0"))],
                filter_terms: None,
                filter_hints: None,
                encoding: Some(CompactEncoding::Int8),
                rerank_pages: vec![reference(format!("{prefix}/scaled-rerank/{cluster}/0"))],
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        directory
            .validate(&id, &prefix, 1, &scaled_over, &schema, 1)
            .unwrap();

        // Mixing scaled-rerank with centroid-rerank or empty rerank_pages fails closed.
        let mut mixed_scaled_legacy = scaled_over.clone();
        mixed_scaled_legacy[1].rerank_pages =
            vec![reference(format!("{prefix}/centroid-rerank/1/0"))];
        assert!(matches!(
            directory.validate(&id, &prefix, 1, &mixed_scaled_legacy, &schema, 1),
            Err(Error::Corrupt(_))
        ));
        let mut mixed_scaled_empty = scaled_over;
        mixed_scaled_empty[1].rerank_pages.clear();
        assert!(matches!(
            directory.validate(&id, &prefix, 1, &mixed_scaled_empty, &schema, 1),
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn upload_compact_above_max_clusters_emits_scaled_rerank_and_validates() {
        use crate::storage::ObjectStoreBlob;
        use std::sync::Arc;

        let backend = Arc::new(object_store::memory::InMemory::new());
        let store = ObjectStoreBlob::new(backend);
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: crate::model::Metric::Cosine,
        };
        let prefix = crate::checkpoint::new_prefix(&id);
        let training = crate::engine::FlatCutTrainingOptions::default().trainer;
        let cluster_count = MAX_CLUSTERS + 8;
        let budget = crate::checkpoint::BuildPageBudget::new(
            (cluster_count as u64 + 1) * MAX_BATCH_BYTES as u64,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let cursor = cluster_count as u64;
        let prefix_hdr = s3v_format::checkpoint::packed_page_prefix(&id, &schema, cursor).unwrap();
        let mut pages = PostingPages::new(cluster_count, prefix_hdr, budget);
        let mut centers = Vec::with_capacity(cluster_count);
        for cluster in 0..cluster_count {
            let mut vec = vec![0.0_f32; schema.dimension];
            vec[cluster % schema.dimension] = 1.0;
            centers.push(vec.iter().map(|&v| f64::from(v)).collect());
            let doc = VersionedDocument {
                sequence: (cluster + 1) as u64,
                document: crate::model::Document {
                    key: format!("doc-{cluster:03}"),
                    vector: vec,
                    metadata: BTreeMap::new(),
                    text: None,
                },
            };
            let frame = s3v_format::checkpoint::encode_packed_record_frame(&doc).unwrap();
            pages.append(cluster, &frame, &doc).unwrap();
        }
        let postings = pages.finish(centers, training);
        let (clusters, directory) = postings
            .upload_compact(
                &store,
                &id,
                &schema,
                cursor,
                &prefix,
                1,
                CompactEncoding::Int8,
                true,
                None,
            )
            .await
            .unwrap();
        assert_eq!(clusters.len(), cluster_count);
        assert!(clusters.iter().all(|c| {
            c.encoding == Some(CompactEncoding::Int8)
                && c.rerank_pages.len() == 1
                && c.rerank_pages[0].key.contains("/scaled-rerank/")
                && !c.rerank_pages[0].key.contains("/centroid-rerank/")
        }));
        directory
            .validate(&id, &prefix, cursor, &clusters, &schema, 1)
            .unwrap();
    }

    #[tokio::test]
    async fn upload_compact_handles_empty_centers_and_drains_canonical_pages() {
        use crate::storage::ObjectStoreBlob;
        use std::sync::Arc;

        let backend = Arc::new(object_store::memory::InMemory::new());
        let store = ObjectStoreBlob::new(backend);
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: crate::model::Metric::Cosine,
        };
        let prefix = crate::checkpoint::new_prefix(&id);
        let training = crate::engine::FlatCutTrainingOptions::default().trainer;

        // 1. Empty centers must not panic in upload_compact or upload.
        let empty = ScaledPostings {
            postings: Vec::new(),
            centers: Vec::new(),
            training,
            pages: 0,
        };
        let (empty_clusters, empty_dir) = empty
            .upload_compact(
                &store,
                &id,
                &schema,
                1,
                &prefix,
                1,
                CompactEncoding::Int8,
                true,
                None,
            )
            .await
            .unwrap();
        assert!(empty_clusters.is_empty());
        assert!(empty_dir.centers.is_empty());

        // 2. Canonical Int8 mode drains posting.pages per cluster, freeing BuildPageBudget.
        let budget = crate::checkpoint::BuildPageBudget::new(
            MAX_BATCH_BYTES as u64,
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap();
        let doc = VersionedDocument {
            sequence: 1,
            document: crate::model::Document {
                key: "doc-0".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let frame = s3v_format::checkpoint::encode_packed_record_frame(&doc).unwrap();
        let prefix_hdr = s3v_format::checkpoint::packed_page_prefix(&id, &schema, 1).unwrap();
        let mut pages = PostingPages::new(1, prefix_hdr, budget.clone());
        pages.append(0, &frame, &doc).unwrap();
        let mut postings = pages.finish(vec![vec![1.0, 0.0, 0.0, 0.0]], training);

        // Exhaust remaining budget while `postings` holds its 1 MiB PageReservation.
        assert!(budget.try_reserve(MAX_BATCH_BYTES).is_err());
        let ranges = vec![crate::checkpoint::RecordPageRange::new(
            "doc-0".into(),
            "doc-0".into(),
            frame.len() as u64,
        )];
        let result = build_compact_uploads(
            &postings.centers,
            &mut postings.postings,
            &id,
            &schema,
            1,
            CompactEncoding::Int8,
            CompactRerankMode::Canonical,
            true,
            1,
            1,
            Some(&ranges),
        )
        .unwrap()
        .expect("canonical compact build succeeds");
        assert_eq!(result.clusters.len(), 1);
        assert!(postings.postings[0].pages.is_empty());
        // Budget reservation released per cluster during build_compact_uploads!
        assert!(budget.try_reserve(MAX_BATCH_BYTES).is_ok());
    }
}
