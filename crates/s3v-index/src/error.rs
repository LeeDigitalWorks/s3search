//! Pure indexing failures, without the root API's display prefixes.

/// Errors produced while building or decoding derived index data.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Capacity(String),
    #[error("{0}")]
    Corrupt(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Format(#[from] s3v_format::FormatError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Derived-data corruption retains the durable checkpoint's existing context.
pub(crate) fn corrupt(message: &str) -> Error {
    Error::Corrupt(format!("checkpoint {message}"))
}
