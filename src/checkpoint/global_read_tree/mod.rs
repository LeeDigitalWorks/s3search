//! Decoupled Global 2-Level Centroid Read Tree (`L0` coarse shard router)
//! for `K`-shard logical indexes (`v1/tenants/{tenant}/global-trees/...`).
use crate::model::{IndexId, ObjectRef};
use s3v_format::layout::MAX_HIERARCHICAL_L0_CLUSTERS;
use serde::{Deserialize, Serialize};

mod build;
mod codec;
mod routing;
#[cfg(test)]
mod tests;

pub(crate) use self::build::scan_global_tree_orphans_from_with_deadline;
pub use self::{
    build::{
        GlobalTreeOrphanScanReport, build_and_publish_global_read_tree,
        build_and_publish_global_read_tree_from_representatives,
        build_and_publish_global_read_tree_from_representatives_with_partition_map,
        build_and_publish_global_read_tree_with_partition_map,
        build_and_publish_global_read_tree_with_partition_map_and_budget, scan_global_tree_orphans,
        scan_global_tree_orphans_from,
    },
    routing::{DEFAULT_ROUTE_DISTANCE_RATIO, LoadedGlobalReadTree, load_global_read_tree},
};
#[cfg(test)]
use self::{
    build::{
        GroupShardDist, MAX_GLOBAL_TRAIN_SAMPLES, SHARD_SAMPLE_CONCURRENCY,
        apply_delta_routing_update, blocking_worker_test_hooks,
        build_and_publish_global_read_tree_with_prior_centers, coarse_routing_workspace_bytes,
        delta_routing_workspace_bytes, fetch_and_decode_cached_shard_reps,
        fetch_and_decode_cached_shard_reps_with_chunk_bytes, load_prior_tree_manifest,
        now_epoch_ms, publish_global_read_tree, ranking_scratch_bytes, replay_wal_sampling_overlay,
        sample_global_training_representatives, sample_shard_representatives_from_snapshot,
        sampled_vector_bytes, scan_global_tree_orphans_with_page_size,
        select_evenly_spaced_indices, select_record_page_ordinals, take_evenly_spaced,
        upload_shard_reps_f32_streamed, upload_shard_reps_f32_streamed_with_chunk_bytes,
        vecs_retained_bytes,
    },
    codec::{
        GLOBAL_TREE_MANIFEST_ZSTD_LEVEL, GLOBAL_TREE_MANIFEST_ZSTD_MAGIC,
        GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG, MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES,
        ManifestFrameReader, ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES,
        coarse_routing_retained_bytes, decode_global_tree_manifest,
        decode_global_tree_manifest_budgeted, decode_wal_payload_budgeted,
        encode_global_tree_manifest, encode_global_tree_manifest_budgeted,
        fetch_and_decode_global_centers, global_tree_manifest_retained_bytes,
        json_token_scratch_bound, scan_max_json_token_bytes, validate_tree_manifest,
    },
    routing::RankedL0Groups,
};

pub const GLOBAL_READ_TREE_FORMAT_VERSION: u32 = 1;
pub const MAX_GLOBAL_READ_TREE_L0_CLUSTERS: usize = MAX_HIERARCHICAL_L0_CLUSTERS;
pub const DEFAULT_GLOBAL_TREE_L0_CLUSTERS: usize = 64;
pub const DEFAULT_GLOBAL_TREE_MULTI_ASSIGN: usize = 2;

const MAX_SAMPLES_PER_SHARD: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalReadTreeManifest {
    pub format_version: u32,
    pub tenant: String,
    pub logical_index: String,
    pub shard_count: usize,
    pub shard_ids: Vec<IndexId>,
    pub l0_count: usize,
    pub l0_centers: Vec<ObjectRef>,
    pub coarse_shard_routing: Vec<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_manifest_digests: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_rep_counts: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_rep_objects: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_digest: Option<String>,
    pub created_at_ms: u64,
}

/// Deterministic content digest over the partition map's routing generation and ownership table.
pub fn virtual_partition_map_digest(map: &s3v_format::VirtualPartitionMap) -> String {
    let encoded = serde_json::to_vec(&(
        map.map_version(),
        map.shard_count(),
        map.pin_shard_count(),
        map.routing(),
        map.owners(),
    ))
    .expect("VirtualPartitionMap fields serialize cleanly");
    crate::engine::hex_digest(&encoded)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalReadTreeHead {
    pub tree_uuid: String,
    pub manifest: ObjectRef,
    pub shard_count: usize,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_assign: Option<usize>,
}
