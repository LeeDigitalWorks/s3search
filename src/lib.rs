#[cfg(test)]
extern crate self as s3search;

pub mod admission;
pub mod api;
pub use api::auth;
pub use api::rebalance;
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
pub(crate) mod maintenance_io;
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
pub mod resource_policy;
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

#[derive(Debug)]
struct SharedErrorMessage(String);

impl std::fmt::Display for SharedErrorMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SharedErrorMessage {}

fn clone_object_store_error(error: &object_store::Error) -> object_store::Error {
    let boxed = |source: &dyn std::error::Error| {
        Box::new(SharedErrorMessage(source.to_string()))
            as Box<dyn std::error::Error + Send + Sync + 'static>
    };
    match error {
        object_store::Error::Generic { store, source } => object_store::Error::Generic {
            store,
            source: boxed(source.as_ref()),
        },
        object_store::Error::NotFound { path, source } => object_store::Error::NotFound {
            path: path.clone(),
            source: boxed(source.as_ref()),
        },
        object_store::Error::NotSupported { source } => object_store::Error::NotSupported {
            source: boxed(source.as_ref()),
        },
        object_store::Error::AlreadyExists { path, source } => object_store::Error::AlreadyExists {
            path: path.clone(),
            source: boxed(source.as_ref()),
        },
        object_store::Error::Precondition { path, source } => object_store::Error::Precondition {
            path: path.clone(),
            source: boxed(source.as_ref()),
        },
        object_store::Error::NotModified { path, source } => object_store::Error::NotModified {
            path: path.clone(),
            source: boxed(source.as_ref()),
        },
        object_store::Error::NotImplemented {
            operation,
            implementer,
        } => object_store::Error::NotImplemented {
            operation: operation.clone(),
            implementer: implementer.clone(),
        },
        object_store::Error::PermissionDenied { path, source } => {
            object_store::Error::PermissionDenied {
                path: path.clone(),
                source: boxed(source.as_ref()),
            }
        }
        object_store::Error::Unauthenticated { path, source } => {
            object_store::Error::Unauthenticated {
                path: path.clone(),
                source: boxed(source.as_ref()),
            }
        }
        object_store::Error::UnknownConfigurationKey { store, key } => {
            object_store::Error::UnknownConfigurationKey {
                store,
                key: key.clone(),
            }
        }
        object_store::Error::InvalidPath { source } => clone_path_error(source).map_or_else(
            || object_store::Error::Generic {
                store: "object_store",
                source: boxed(source),
            },
            |cloned| object_store::Error::InvalidPath { source: cloned },
        ),
        // `tokio::task::JoinError` and future non-exhaustive variants do not expose cloneable state.
        other => object_store::Error::Generic {
            store: "object_store",
            source: boxed(other),
        },
    }
}

fn clone_path_error(error: &object_store::path::Error) -> Option<object_store::path::Error> {
    match error {
        object_store::path::Error::EmptySegment { path } => {
            Some(object_store::path::Error::EmptySegment { path: path.clone() })
        }
        object_store::path::Error::InvalidPath { path } => {
            Some(object_store::path::Error::InvalidPath { path: path.clone() })
        }
        object_store::path::Error::PrefixMismatch { path, prefix } => {
            Some(object_store::path::Error::PrefixMismatch {
                path: path.clone(),
                prefix: prefix.clone(),
            })
        }
        object_store::path::Error::NonUnicode { path, source } => {
            Some(object_store::path::Error::NonUnicode {
                path: path.clone(),
                source: *source,
            })
        }
        object_store::path::Error::Canonicalize { path, source } => {
            Some(object_store::path::Error::Canonicalize {
                path: path.clone(),
                source: std::io::Error::new(source.kind(), source.to_string()),
            })
        }
        object_store::path::Error::BadSegment { path, .. } => {
            match object_store::path::Path::parse(path) {
                Err(err @ object_store::path::Error::BadSegment { .. }) => Some(err),
                _ => None,
            }
        }
        // Future non-exhaustive variants or un-reconstructible bad segments fall back to Generic.
        _ => None,
    }
}

fn clone_root_error(error: &Error) -> Error {
    match error {
        Error::Invalid(message) => Error::Invalid(message.clone()),
        Error::NotFound => Error::NotFound,
        Error::AlreadyExists => Error::AlreadyExists,
        Error::Unauthorized => Error::Unauthorized,
        Error::Unsupported(message) => Error::Unsupported(message),
        Error::Fenced => Error::Fenced,
        Error::IdempotencyConflict => Error::IdempotencyConflict,
        Error::GenerationConflict => Error::GenerationConflict,
        Error::LeaseExpired => Error::LeaseExpired,
        Error::QuotaExceeded(category) => Error::QuotaExceeded(category),
        Error::PolicyDenied => Error::PolicyDenied,
        Error::RecoveryProtected => Error::RecoveryProtected,
        Error::Capacity(message) => Error::Capacity(message.clone()),
        Error::Corrupt(message) => Error::Corrupt(message.clone()),
        Error::Dependency(message) => Error::Dependency(message.clone()),
        #[cfg(feature = "lexical-search")]
        Error::TextIndex { source } => Error::TextIndex {
            source: source.clone(),
        },
        Error::ObjectStorage { category, source } => Error::ObjectStorage {
            category,
            source: clone_object_store_error(source),
        },
        Error::UnknownOutcome => Error::UnknownOutcome,
        Error::Json(error) => Error::Json(serde::de::Error::custom(error.to_string())),
    }
}

fn clone_objstore_error(error: &s3v_objstore::Error) -> Error {
    match error {
        s3v_objstore::Error::Invalid(message) => Error::Invalid(message.clone()),
        s3v_objstore::Error::Unauthorized => Error::Unauthorized,
        s3v_objstore::Error::Capacity(message) => Error::Capacity(message.clone()),
        s3v_objstore::Error::Corrupt(message) => Error::Corrupt(message.clone()),
        s3v_objstore::Error::Dependency(message) => Error::Dependency(message.clone()),
        s3v_objstore::Error::IdempotencyConflict => Error::IdempotencyConflict,
        s3v_objstore::Error::UnknownOutcome => Error::UnknownOutcome,
        s3v_objstore::Error::ObjectStorage { category, source } => Error::ObjectStorage {
            category,
            source: clone_object_store_error(source),
        },
        s3v_objstore::Error::Cipher(source) => clone_known_backend_source(source.as_ref())
            .unwrap_or_else(|| Error::Dependency("object cipher operation failed".into())),
    }
}

fn clone_commit_error(error: &s3v_commit::CommitError) -> Error {
    match error {
        s3v_commit::CommitError::Invalid(message) => Error::Invalid(message.clone()),
        s3v_commit::CommitError::NotFound => Error::NotFound,
        s3v_commit::CommitError::AlreadyExists => Error::AlreadyExists,
        s3v_commit::CommitError::Unauthorized => Error::Unauthorized,
        s3v_commit::CommitError::Fenced => Error::Fenced,
        s3v_commit::CommitError::GenerationConflict => Error::GenerationConflict,
        s3v_commit::CommitError::LeaseExpired => Error::LeaseExpired,
        s3v_commit::CommitError::RecoveryProtected => Error::RecoveryProtected,
        s3v_commit::CommitError::QuotaExceeded(category) => Error::QuotaExceeded(category),
        s3v_commit::CommitError::Capacity(message) => Error::Capacity(message.clone()),
        s3v_commit::CommitError::Corrupt(message) => Error::Corrupt(message.clone()),
        s3v_commit::CommitError::Dependency(message) => Error::Dependency(message.clone()),
        s3v_commit::CommitError::IdempotencyConflict => Error::IdempotencyConflict,
        s3v_commit::CommitError::Inspection(source) => clone_known_backend_source(source.as_ref())
            .unwrap_or_else(|| Error::Dependency("closed retirement inspection failed".into())),
        s3v_commit::CommitError::UnknownOutcome => Error::UnknownOutcome,
        s3v_commit::CommitError::Json(error) => {
            Error::Json(serde::de::Error::custom(error.to_string()))
        }
        s3v_commit::CommitError::Object(error) => clone_objstore_error(error),
    }
}

fn clone_layout_error(error: &s3v_format::layout::LayoutError) -> Error {
    match error {
        s3v_format::layout::LayoutError::Invalid(message) => Error::Invalid(message.clone()),
        s3v_format::layout::LayoutError::Corrupt(message) => Error::Corrupt(message.clone()),
        s3v_format::layout::LayoutError::Capacity(message) => Error::Capacity(message.clone()),
        s3v_format::layout::LayoutError::Unauthorized => Error::Unauthorized,
    }
}

fn clone_known_backend_source(
    source: &(dyn std::error::Error + Send + Sync + 'static),
) -> Option<Error> {
    if let Some(error) = source.downcast_ref::<Error>() {
        return Some(clone_root_error(error));
    }
    if let Some(error) = source.downcast_ref::<s3v_commit::CommitError>() {
        return Some(clone_commit_error(error));
    }
    if let Some(error) = source.downcast_ref::<s3v_objstore::Error>() {
        return Some(clone_objstore_error(error));
    }
    source
        .downcast_ref::<s3v_format::layout::LayoutError>()
        .map(clone_layout_error)
}

fn owned_or_clone_error_from_backend_source(
    mut source: std::sync::Arc<dyn std::error::Error + Send + Sync + 'static>,
) -> Error {
    if let Some(unique) = std::sync::Arc::get_mut(&mut source) {
        if let Some(error) = unique.downcast_mut::<Error>() {
            return std::mem::replace(error, Error::NotFound);
        }
        if let Some(error) = unique.downcast_mut::<s3v_commit::CommitError>() {
            return std::mem::replace(error, s3v_commit::CommitError::Invalid(String::new()))
                .into();
        }
        if let Some(error) = unique.downcast_mut::<s3v_objstore::Error>() {
            return std::mem::replace(error, s3v_objstore::Error::Invalid(String::new())).into();
        }
        if let Some(error) = unique.downcast_mut::<s3v_format::layout::LayoutError>() {
            return std::mem::replace(error, s3v_format::layout::LayoutError::Unauthorized).into();
        }
    }
    // Unknown foreign providers may return endpoint/credential text.
    clone_known_backend_source(source.as_ref())
        .unwrap_or_else(|| Error::Dependency("query backend operation failed".into()))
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
            s3v_query::QueryError::Backend(source) => {
                owned_or_clone_error_from_backend_source(source)
            }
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
