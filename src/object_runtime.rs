//! Signed API and maintenance backed by one conditional-write object store.
#[allow(unused_imports)]
use crate::{
    Error, Result,
    api::{
        Api, ApiConfig, DEFAULT_INDEX_WRITE_WAIT_MS, MAX_INDEX_WRITE_WAIT_MS, WriterMtlsConfig,
        WriterRoutes,
        group_commit::MAX_QUEUE_GROUP_BYTES,
        native_http::NativeApiServer,
        resolver::{FileTenantResolver, TenantResolver},
    },
    auth::SigV4Verifier,
    catalog::ObjectCatalog,
    config::{
        ServerConfig,
        server::{
            ConfigResolver, DEFAULT_CONDITIONAL_OPERATIONS, EnvLookup, ProcessEnv, parse_usize_in,
            queue_collection_fill,
        },
    },
    crypto::EnvelopeCodec,
    engine::{CheckpointCadence, Engine, FilteredQueryRoute, Principal},
    http::{ApiServer, HttpBind},
    key_config::KeyProfile,
    maintenance::{ActiveWork, MaintenanceScheduler, OrphanScanner as InnerOrphanScanner},
    metadata::object::ObjectMetadata,
    metrics::{Metrics, MetricsServer, Readiness},
    storage::{ObjectStoreBlob, S3Config},
};
#[allow(unused_imports)]
use object_store::ObjectStore;
#[allow(unused_imports)]
use s3v_objstore::{CheckpointDiskCacheLimits, ConditionalOperationBudget};
#[allow(unused_imports)]
use std::{collections::BTreeSet, path::Path, sync::Arc, time::Duration};
#[allow(unused_imports)]
use tokio::sync::{Semaphore, watch};

mod assigned_maintenance;
mod auth_watch;
mod builder_cli;
mod bulk_load_cli;
mod hooks;
mod lifecycle;
mod orphan_scanner;
mod recovery_cli;
mod roster;
mod tenant_storage;
mod wiring;
mod writer_handoff;
mod writer_lease;
mod writer_routes_file;

#[allow(unused_imports)]
use auth_watch::*;
#[allow(unused_imports)]
use hooks::*;
pub use hooks::{RuntimeBuilder, RuntimeHooks, run_api_with_hooks, run_native_api_with_hooks};
#[allow(unused_imports)]
use lifecycle::*;
pub use lifecycle::{
    configure_process_memory_policy, run_api, run_api_with_args, run_ingest, run_ingest_with_args,
    run_native_api, run_native_api_with_args, run_query, run_query_with_args,
    try_validate_config_args,
};
pub use tenant_storage::{BucketOpenRequest, BucketStoreOpener, StaticCredentialsOpener};

pub async fn try_run_builder_args(args: &[std::ffi::OsString]) -> Option<Result<String>> {
    match builder_cli::parse_build_global_tree_args(args, RuntimeRole::Api) {
        Ok(Some(cmd)) => return Some(builder_cli::execute_build_global_tree(cmd).await),
        Ok(None) => {}
        Err(err) => return Some(Err(err)),
    }
    match bulk_load_cli::parse_bulk_load_args(args, RuntimeRole::Api) {
        Ok(Some(cmd)) => Some(bulk_load_cli::execute_bulk_load(cmd).await),
        Ok(None) => None,
        Err(err) => Some(Err(err)),
    }
}
pub use orphan_scanner::{OrphanScanReport, OrphanScanner};
use roster::MaintenanceRoster;
#[allow(unused_imports)]
use wiring::*;
pub use wiring::{
    configure_int8_compact_candidates, configure_one_bit_compact_candidates, resolve_worker_threads,
};
pub(crate) use wiring::{configured_store_without_disk, require_slot_protocol};
use writer_handoff::WriterHandoff;
pub use writer_lease::WriterLeaseSupervisor;

const CONDITIONAL_OPERATION_PERMITS: usize = DEFAULT_CONDITIONAL_OPERATIONS;
/// Default wait for admitted foreground work acquiring internal CPU or
/// immutable-I/O permits; outer HTTP/query deadlines still abort sooner.
pub(super) const DEFAULT_ADMITTED_WAIT_MS: usize = 5_000;
pub(super) const MAX_ADMITTED_WAIT_MS: usize = 30_000;
pub(super) const MAINTENANCE_DRAIN_LIMIT: Duration = Duration::from_secs(35);
const DIRECTORY_RESOLVER_ACTIVE_LOOKUPS: usize = 9;
const DIRECTORY_RESOLVER_PENDING_LOOKUPS: usize = 64;
const DIRECTORY_RESOLVER_CACHE_BYTES: usize = 4 * 1024 * 1024;
const DIRECTORY_RESOLVER_CACHE_TTL: Duration = Duration::from_secs(30);
const DIRECTORY_RESOLVER_LOOKUP_TIMEOUT: Duration = Duration::from_secs(15);

#[cfg(test)]
mod tests;

#[cfg(test)]
mod recovery_audit;

#[cfg(test)]
mod checkpoint_schedule_tests;
