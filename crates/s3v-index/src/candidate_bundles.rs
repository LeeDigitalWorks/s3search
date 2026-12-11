//! Whole-object encryption covers the frame directory and every compact page.
use crate::centroids::squared_distance;
use crate::{MAX_CLUSTERS, MAX_PACKED_CENTROID_PAGES, Result, centroid_blocks, corrupt};
use bytes::{Buf, BufMut, Bytes, BytesMut};
use s3v_proto::MAX_BATCH_BYTES;
use std::collections::BTreeSet;

const MAGIC: &[u8] = b"S3CB\x01";
const FRAME_HEADER: usize = 1 + size_of::<u32>();
pub const STANDARD_TARGET_BYTES: usize = 768 * 1024;
pub const SELECTIVE_TARGET_BYTES: usize = 384 * 1024;
pub const NARROW_TARGET_BYTES: usize = 128 * 1024;
pub const STANDARD_RERANK_BLOCK_BYTES: usize = 128 * 1024;
pub const SELECTIVE_RERANK_BLOCK_BYTES: usize = 64 * 1024;
pub const NARROW_RERANK_BLOCK_BYTES: usize = 32 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundleProfile {
    Standard,
    Selective,
    Narrow,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BundleSummary {
    pub bundle_count: usize,
    pub total_bytes: usize,
    pub max_bundle_bytes: usize,
}

impl BundleProfile {
    pub const fn target_bytes(self) -> usize {
        match self {
            Self::Standard => STANDARD_TARGET_BYTES,
            Self::Selective => SELECTIVE_TARGET_BYTES,
            Self::Narrow => NARROW_TARGET_BYTES,
        }
    }

    pub const fn max_members(self) -> usize {
        match self {
            Self::Standard => MAX_CLUSTERS,
            Self::Selective => 2,
            Self::Narrow => 1,
        }
    }

    pub const fn rerank_block_bytes(self) -> usize {
        match self {
            Self::Standard => STANDARD_RERANK_BLOCK_BYTES,
            Self::Selective => SELECTIVE_RERANK_BLOCK_BYTES,
            Self::Narrow => NARROW_RERANK_BLOCK_BYTES,
        }
    }

    fn limits(self) -> (usize, usize) {
        (self.target_bytes(), self.max_members())
    }
}

/// Evaluate authenticated bundle sizing for a profile without consuming `clusters`.
pub fn evaluate_profile(
    clusters: &centroid_blocks::PlannedClusters,
    profile: BundleProfile,
) -> BundleSummary {
    let mut cloned: centroid_blocks::PlannedClusters = clusters
        .iter()
        .map(|cluster| centroid_blocks::PlannedCluster {
            center: cluster.center.clone(),
            pages: cluster.pages.clone(),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
        })
        .collect();
    let bundles = pack(&mut cloned, profile);
    let mut max_bundle_bytes = 0usize;
    let mut total_bytes = 0usize;
    for bundle in &bundles {
        let len = bundle.bytes.len();
        total_bytes = total_bytes.saturating_add(len);
        max_bundle_bytes = max_bundle_bytes.max(len);
    }
    BundleSummary {
        bundle_count: bundles.len(),
        total_bytes,
        max_bundle_bytes,
    }
}

pub struct Bundle {
    bytes: Bytes,
    clusters: BTreeSet<usize>,
}

impl Bundle {
    /// Consume a packed bundle into its immutable bytes and member ordinals.
    pub fn into_parts(self) -> (Bytes, BTreeSet<usize>) {
        (self.bytes, self.clusters)
    }
}

pub fn pack(
    clusters: &mut centroid_blocks::PlannedClusters,
    profile: BundleProfile,
) -> Vec<Bundle> {
    let (target_bytes, max_members) = profile.limits();
    let mut pending: Vec<_> = clusters
        .iter_mut()
        .map(|cluster| std::mem::take(&mut cluster.pages).into_iter().peekable())
        .collect();
    let mut bundles = Vec::new();
    while let Some(seed) = pending.iter_mut().position(|pages| pages.peek().is_some()) {
        let mut order: Vec<_> = (0..clusters.len()).collect();
        order.sort_by_cached_key(|&other| {
            (
                other != seed,
                squared_distance(&clusters[seed].center, &clusters[other].center).to_bits(),
            )
        });
        let mut bytes = BytesMut::from(MAGIC);
        let mut members = BTreeSet::new();
        for index in order {
            if members.len() == max_members {
                break;
            }
            let pages = &mut pending[index];
            while let Some(page) = pages.peek() {
                // A single already-legal compact page may exceed the target.
                // The writer reserves the bundle framing when sizing pages.
                if !members.is_empty() && bytes.len() + FRAME_HEADER + page.len() > target_bytes {
                    break;
                }
                let page = pages.next().expect("peeked compact page");
                bytes.put_u8(index as u8);
                bytes.put_u32_le(page.len() as u32);
                bytes.extend_from_slice(&page);
                members.insert(index);
            }
        }
        bundles.push(Bundle {
            bytes: bytes.freeze(),
            clusters: members,
        });
    }
    bundles
}

pub const OVERHEAD: usize = MAGIC.len() + FRAME_HEADER;

pub fn decode(mut bytes: &[u8]) -> Result<Vec<(usize, &[u8])>> {
    if bytes.len() > MAX_BATCH_BYTES || !bytes.starts_with(MAGIC) {
        return Err(corrupt("invalid candidate bundle header"));
    }
    bytes.advance(MAGIC.len());
    let mut pages = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() < FRAME_HEADER || pages.len() >= MAX_PACKED_CENTROID_PAGES {
            return Err(corrupt("invalid candidate bundle frame"));
        }
        let cluster = usize::from(bytes.get_u8());
        let length = bytes.get_u32_le() as usize;
        if cluster >= MAX_CLUSTERS || length == 0 || length > bytes.len() {
            return Err(corrupt("invalid candidate bundle page"));
        }
        let (page, rest) = bytes.split_at(length);
        pages.push((cluster, page));
        bytes = rest;
    }
    if pages.is_empty() {
        return Err(corrupt("empty candidate bundle"));
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, centroid_blocks::PlannedCluster};

    #[test]
    fn selective_bundles_limit_neighbors_and_preserve_large_postings() {
        let mut clusters = [(0., 200), (1., 100), (2., 60), (3., 400)]
            .into_iter()
            .map(|(center, kib)| PlannedCluster {
                center: vec![center],
                pages: vec![Bytes::from(vec![0; kib * 1024])],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            })
            .collect();
        let bundles = pack(&mut clusters, BundleProfile::Selective);
        assert_eq!(bundles.len(), 3);
        assert_eq!(bundles[0].clusters, BTreeSet::from([0, 1]));
        assert_eq!(bundles[1].clusters, BTreeSet::from([2]));
        assert_eq!(bundles[2].clusters, BTreeSet::from([3]));
        assert_eq!(decode(&bundles[2].bytes).unwrap()[0].1.len(), 400 * 1024);
    }

    #[test]
    fn pack_groups_neighboring_centroids_and_preserves_their_frames() {
        let page = Bytes::from(vec![7; 300 * 1024]);
        let mut clusters = [0.0, 99.0, 1.0]
            .into_iter()
            .map(|center| PlannedCluster {
                center: vec![center],
                pages: vec![page.clone()],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            })
            .collect();
        let bundles = pack(&mut clusters, BundleProfile::Standard);
        assert_eq!(bundles.len(), 2);
        assert_eq!(bundles[0].clusters, BTreeSet::from([0, 2]));
        assert_eq!(
            decode(&bundles[0].bytes).unwrap(),
            [(0, &page[..]), (2, &page[..])]
        );
        assert!(clusters.iter().all(|cluster| cluster.pages.is_empty()));

        let mut truncated = bundles[0].bytes.clone();
        truncated.truncate(truncated.len() - 1);
        assert!(matches!(decode(&truncated), Err(Error::Corrupt(_))));
    }

    #[test]
    fn narrow_profile_isolates_single_cluster_and_evaluates_profiles_cleanly() {
        let clusters: Vec<_> = [(0.0, 90), (1.0, 90), (2.0, 140)]
            .into_iter()
            .map(|(center, kib)| PlannedCluster {
                center: vec![center],
                pages: vec![Bytes::from(vec![3; kib * 1024])],
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
            })
            .collect();
        let std_summary = evaluate_profile(&clusters, BundleProfile::Standard);
        let sel_summary = evaluate_profile(&clusters, BundleProfile::Selective);
        let nar_summary = evaluate_profile(&clusters, BundleProfile::Narrow);
        assert_eq!(std_summary.bundle_count, 1);
        assert_eq!(sel_summary.bundle_count, 2);
        assert_eq!(nar_summary.bundle_count, 3);
        assert_eq!(BundleProfile::Standard.target_bytes(), 768 * 1024);
        assert_eq!(BundleProfile::Selective.target_bytes(), 384 * 1024);
        assert_eq!(BundleProfile::Narrow.target_bytes(), 128 * 1024);
        assert_eq!(BundleProfile::Standard.rerank_block_bytes(), 128 * 1024);
        assert_eq!(BundleProfile::Selective.rerank_block_bytes(), 64 * 1024);
        assert_eq!(BundleProfile::Narrow.rerank_block_bytes(), 32 * 1024);

        let mut cloned = clusters;
        let bundles = pack(&mut cloned, BundleProfile::Narrow);
        assert_eq!(bundles.len(), 3);
        for (idx, bundle) in bundles.iter().enumerate() {
            assert_eq!(bundle.clusters, BTreeSet::from([idx]));
            let decoded = decode(&bundle.bytes).unwrap();
            assert_eq!(decoded.len(), 1);
            assert_eq!(decoded[0].0, idx);
        }
    }
}
