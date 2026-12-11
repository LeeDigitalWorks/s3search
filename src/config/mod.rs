//! Validated startup configuration, resolved before serving requests or database retries.
pub mod keys;
mod projected;
pub mod server;

pub(crate) use projected::ProjectedSecretRoot;
pub use server::ServerConfig;

/// Maximum input size of each private credential or encryption profile loaded at startup.
pub const MAX_PRIVATE_PROFILE_BYTES: usize = 1024 * 1024;
