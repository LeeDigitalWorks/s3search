use s3v_format::layout::LayoutError;

pub type Result<T> = std::result::Result<T, CommitError>;

/// Coordination failures retain consumer-visible identities and typed dependency sources.
#[derive(Debug, thiserror::Error)]
pub enum CommitError {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("resource not found")]
    NotFound,
    #[error("resource already exists")]
    AlreadyExists,
    #[error("authorization denied")]
    Unauthorized,
    #[error("writer has been fenced")]
    Fenced,
    #[error("manifest generation conflicts with current publication")]
    GenerationConflict,
    #[error("snapshot or job lease expired")]
    LeaseExpired,
    #[error("resource is retained by a recovery point")]
    RecoveryProtected,
    #[error("durable quota exceeded: {0}")]
    QuotaExceeded(&'static str),
    #[error("capacity limit reached: {0}")]
    Capacity(String),
    #[error("committed data is corrupt: {0}")]
    Corrupt(String),
    #[error("dependency failed: {0}")]
    Dependency(String),
    #[error("request identity conflicts with prior content")]
    IdempotencyConflict,
    #[error("closed retirement inspection failed")]
    Inspection(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("write outcome unknown; reconcile using request id")]
    UnknownOutcome,

    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Object(#[from] s3v_objstore::Error),
}

impl From<LayoutError> for CommitError {
    fn from(error: LayoutError) -> Self {
        match error {
            LayoutError::Invalid(message) => Self::Invalid(message),
            LayoutError::Corrupt(message) => Self::Corrupt(message),
            LayoutError::Capacity(message) => Self::Capacity(message),
            LayoutError::Unauthorized => Self::Unauthorized,
        }
    }
}
