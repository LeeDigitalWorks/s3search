#[cfg(test)]
extern crate self as s3search;

pub mod admission;
pub mod api;
pub use api::auth;
pub use api::{
    CachedTenantResolver, LookupError, LookupResult, PlacementAssignment, PlacementSnapshot,
    PlacementSource, PlacementUpdate, RouteAuthority, TenantContext, TenantDirectoryCursor,
    TenantDirectoryPage, TenantResolver, TenantRoster, WriterMtlsConfig, WriterRoutes,
};
pub mod catalog;
pub mod cell_placement;
pub use cell_placement::{CellPlacementEntry, CellPlacementFence};
pub mod checkpoint;
pub mod crypto;
pub use crypto::{KeyManager, TenantChangeHook, TenantKeyProvider};
#[doc(hidden)]
pub mod demo_dataset;
pub(crate) mod diag;
pub mod engine;

pub mod history;
pub use api::http;
pub mod config;
pub use config::keys as key_config;
pub mod kms;
pub mod lifecycle;
pub(crate) mod maintenance;
pub mod metadata;
pub mod metering;
pub mod metrics;
pub mod model;
#[doc(hidden)]
pub mod object_runtime;
pub use object_runtime::{
    BucketOpenRequest, BucketStoreOpener, RuntimeBuilder, RuntimeHooks, StaticCredentialsOpener,
    run_api_with_hooks, run_native_api_with_hooks,
};
pub mod observability;
pub mod policy;
pub use policy::refresh as policy_refresh;
pub use policy::service as policy_service;
pub use policy::transport as policy_transport;
pub mod query;
pub mod quota;
mod read_trace;
pub mod recovery;
pub mod resource_lifecycle;
pub mod storage;
pub mod text;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("resource not found")]
    NotFound,
    #[error("resource already exists")]
    AlreadyExists,
    #[error("authorization denied")]
    Unauthorized,
    #[error("operation unsupported: {0}")]
    Unsupported(&'static str),
    #[error("writer has been fenced")]
    Fenced,
    #[error("request identity conflicts with prior content")]
    IdempotencyConflict,
    #[error("manifest generation conflicts with current publication")]
    GenerationConflict,
    #[error("snapshot or job lease expired")]
    LeaseExpired,
    #[error("durable quota exceeded: {0}")]
    QuotaExceeded(&'static str),
    #[error("tenant policy denies this mutation")]
    PolicyDenied,
    #[error("resource retained by a recovery point")]
    RecoveryProtected,
    #[error("capacity limit reached: {0}")]
    Capacity(String),
    #[error("committed data is corrupt: {0}")]
    Corrupt(String),
    #[error("dependency failed: {0}")]
    Dependency(String),
    #[cfg(feature = "lexical-search")]
    #[error("text index dependency failed")]
    TextIndex {
        #[source]
        source: tantivy::TantivyError,
    },
    #[error("object storage {category}")]
    ObjectStorage {
        category: &'static str,
        #[source]
        source: object_store::Error,
    },
    #[error("write outcome unknown; reconcile using request id")]
    UnknownOutcome,
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

// Preserve the root error contract across pure core-library validation.
impl From<s3v_format::ValidationError> for Error {
    fn from(error: s3v_format::ValidationError) -> Self {
        match error {
            s3v_format::ValidationError::Invalid(message) => Error::Invalid(message),
            s3v_format::ValidationError::Json(error) => Error::Json(error),
        }
    }
}

impl From<s3v_ingest::IngestError> for Error {
    fn from(error: s3v_ingest::IngestError) -> Self {
        match error {
            s3v_ingest::IngestError::Invalid(message) => Error::Invalid(message),
            s3v_ingest::IngestError::Json(error) => Error::Json(error),
            s3v_ingest::IngestError::Backend(source) => match source.downcast::<Error>() {
                Ok(source) => *source,
                Err(source) => match source.downcast::<s3v_commit::CommitError>() {
                    Ok(source) => (*source).into(),
                    Err(source) => match source.downcast::<s3v_objstore::Error>() {
                        Ok(source) => (*source).into(),
                        Err(source) => match source.downcast::<s3v_format::layout::LayoutError>() {
                            Ok(source) => (*source).into(),
                            // An unknown foreign source may contain provider URLs or credentials.
                            // Preserve all known concrete sources above; never expose arbitrary text.
                            Err(_) => Error::Dependency("ingest backend operation failed".into()),
                        },
                    },
                },
            },
        }
    }
}

impl From<s3v_format::FormatError> for Error {
    fn from(error: s3v_format::FormatError) -> Self {
        match error {
            s3v_format::FormatError::Invalid(message) => Error::Invalid(message),
            s3v_format::FormatError::Corrupt(message) => Error::Corrupt(message),
            s3v_format::FormatError::Capacity(message) => Error::Capacity(message),
            s3v_format::FormatError::Json(error) => Error::Json(error),
        }
    }
}

impl From<s3v_format::layout::LayoutError> for Error {
    fn from(error: s3v_format::layout::LayoutError) -> Self {
        match error {
            s3v_format::layout::LayoutError::Invalid(message) => Error::Invalid(message),
            s3v_format::layout::LayoutError::Corrupt(message) => Error::Corrupt(message),
            s3v_format::layout::LayoutError::Capacity(message) => Error::Capacity(message),
            s3v_format::layout::LayoutError::Unauthorized => Error::Unauthorized,
        }
    }
}

impl From<s3v_query::QueryError> for Error {
    fn from(error: s3v_query::QueryError) -> Self {
        match error {
            s3v_query::QueryError::Invalid(message) => Error::Invalid(message),
            s3v_query::QueryError::Corrupt(message) => Error::Corrupt(message),
            s3v_query::QueryError::Capacity(message) => Error::Capacity(message),
            s3v_query::QueryError::Dependency(message) => Error::Dependency(message),
            s3v_query::QueryError::Json(error) => Error::Json(error),
            s3v_query::QueryError::Index(error) => Error::from(error),
            s3v_query::QueryError::Backend(source) => match source.downcast::<Error>() {
                Ok(error) => *error,
                Err(source) => match source.downcast::<s3v_commit::CommitError>() {
                    Ok(error) => (*error).into(),
                    Err(source) => match source.downcast::<s3v_objstore::Error>() {
                        Ok(error) => (*error).into(),
                        Err(source) => match source.downcast::<s3v_format::layout::LayoutError>() {
                            Ok(error) => (*error).into(),
                            // Unknown foreign providers may return endpoint/credential text.
                            Err(_) => Error::Dependency("query backend operation failed".into()),
                        },
                    },
                },
            },
        }
    }
}

impl From<s3v_index::Error> for Error {
    fn from(error: s3v_index::Error) -> Self {
        match error {
            s3v_index::Error::Invalid(message) => Error::Invalid(message),
            s3v_index::Error::Capacity(message) => Error::Capacity(message),
            s3v_index::Error::Corrupt(message) => Error::Corrupt(message),
            s3v_index::Error::Json(error) => Error::Json(error),
            s3v_index::Error::Format(error) => Error::from(error),
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod object_coordinator {
    use crate as s3search;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/object_coordinator.rs"
    ));
}
