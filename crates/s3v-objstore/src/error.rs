use s3v_format::layout::LayoutError;

pub type Result<T> = std::result::Result<T, Error>;

/// Object-core failures, including the exact provider and cipher error sources.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("authorization denied")]
    Unauthorized,
    #[error("capacity limit reached: {0}")]
    Capacity(String),
    #[error("committed data is corrupt: {0}")]
    Corrupt(String),
    #[error("dependency failed: {0}")]
    Dependency(String),
    #[error("request identity conflicts with prior content")]
    IdempotencyConflict,
    #[error("write outcome unknown; reconcile using request id")]
    UnknownOutcome,
    #[error("object storage {category}")]
    ObjectStorage {
        category: &'static str,
        #[source]
        source: object_store::Error,
    },
    /// The consumer retains its concrete key-management and corruption errors.
    #[error("object cipher operation failed")]
    Cipher(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl From<LayoutError> for Error {
    fn from(error: LayoutError) -> Self {
        match error {
            LayoutError::Invalid(message) => Self::Invalid(message),
            LayoutError::Corrupt(message) => Self::Corrupt(message),
            LayoutError::Capacity(message) => Self::Capacity(message),
            LayoutError::Unauthorized => Self::Unauthorized,
        }
    }
}
