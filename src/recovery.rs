//! Coordinated recovery contracts. Index checkpoints alone are not backups.
use crate::{
    Error, Result,
    model::{IndexId, LifecycleView},
};
use serde::{Deserialize, Serialize};
pub const MAX_RECOVERY_HOLDS: usize = 64;
pub const MAX_CAPTURE_BYTES: usize = 8 * 1024 * 1024;
pub const CAPTURE_PAGE_BYTES: usize = 64 * 1024;
pub const MAX_CAPTURE_HISTORY_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_CAPTURE_HISTORY_COUNT: u64 = 4096;
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RecoveryHold {
    pub point_id: String,
    pub index: IndexId,
    pub captured_cursor: u64,
    pub captured_revision: u64,
    pub released: bool,
    pub resource_retired: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecoveryCapture {
    pub hold: RecoveryHold,
    pub snapshot: LifecycleView,
}
pub(crate) fn point_id(value: &str) -> Result<()> {
    if uuid::Uuid::parse_str(value)
        .ok()
        .is_none_or(|id| id.to_string() != value)
    {
        return Err(Error::Invalid(
            "recovery point ID must be a canonical UUID".into(),
        ));
    }
    Ok(())
}

impl RecoveryCapture {
    pub(crate) fn validate(&self, id: &IndexId, point: &str) -> Result<()> {
        point_id(point)?;
        if self.hold.index != *id
            || self.hold.point_id != point
            || self.hold.captured_cursor != self.snapshot.current.cursor
            || self.hold.captured_revision != self.snapshot.revision
        {
            return Err(Error::Corrupt("recovery capture identity".into()));
        }
        crate::query::validate_schema(&self.snapshot.current.schema)
            .map_err(|_| Error::Corrupt("recovery schema".into()))?;
        if !self.hold.resource_retired {
            crate::query::validate_snapshot_membership(&self.snapshot.current)?;
        }
        Ok(())
    }
}

pub mod inventory;
pub mod policy_inventory;
