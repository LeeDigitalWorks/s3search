#[path = "support/object_coordinator.rs"]
#[allow(dead_code)]
mod root_object_coordinator;

#[allow(dead_code, unused_imports)]
mod support {
    pub(crate) use crate::root_object_coordinator as object_coordinator;
}

#[path = "checkpoint_and_index/checkpoint.rs"]
mod checkpoint;
#[path = "checkpoint_and_index/checkpoint_planning_compatibility.rs"]
mod checkpoint_planning_compatibility;
#[path = "checkpoint_and_index/checkpoint_queries.rs"]
mod checkpoint_queries;
#[path = "checkpoint_and_index/flat_training.rs"]
mod flat_training;
#[path = "checkpoint_and_index/indexing.rs"]
mod indexing;
#[cfg(feature = "lexical-search")]
#[path = "checkpoint_and_index/original_snapshot_materialization.rs"]
mod original_snapshot_materialization;
#[cfg(feature = "lexical-search")]
#[path = "checkpoint_and_index/writer_checkpoint_collision.rs"]
mod writer_checkpoint_collision;
