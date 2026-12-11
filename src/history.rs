//! Conservative encoded metadata accounting; this is not physical FDB disk usage.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

pub const MAIN_HISTORY_BYTES: u64 = 128 * 1024 * 1024;
pub const PRIVILEGED_HISTORY_BYTES: u64 = 16 * 1024 * 1024;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryClass {
    Main,
    Privileged,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HistoryUsage {
    pub main_bytes: u64,
    pub privileged_bytes: u64,
}
impl HistoryUsage {
    pub fn reserve(&mut self, class: HistoryClass, bytes: u64) -> Result<()> {
        let total = self
            .main_bytes
            .checked_add(self.privileged_bytes)
            .ok_or_else(|| Error::Corrupt("metadata history counter".into()))?;
        if self.main_bytes > MAIN_HISTORY_BYTES
            || total > MAIN_HISTORY_BYTES + PRIVILEGED_HISTORY_BYTES
        {
            return Err(Error::Corrupt("metadata history counter".into()));
        }
        let next_total = total
            .checked_add(bytes)
            .ok_or(Error::QuotaExceeded("retained metadata bytes"))?;
        let main = self
            .main_bytes
            .checked_add(if class == HistoryClass::Main {
                bytes
            } else {
                0
            })
            .ok_or(Error::QuotaExceeded("retained metadata bytes"))?;
        if main > MAIN_HISTORY_BYTES || next_total > MAIN_HISTORY_BYTES + PRIVILEGED_HISTORY_BYTES {
            return Err(Error::QuotaExceeded("retained metadata bytes"));
        }
        match class {
            HistoryClass::Main => self.main_bytes = main,
            HistoryClass::Privileged => self.privileged_bytes += bytes,
        }
        Ok(())
    }
}
/// New keys include key bytes. Rewrites charge only positive value growth; deletion
/// never refunds history, preserving bounded lifetime proof and safe name reuse.
pub fn growth_bytes(key: &[u8], previous: Option<&[u8]>, value: &[u8]) -> Result<u64> {
    let bytes = match previous {
        Some(old) => value.len().saturating_sub(old.len()),
        None => key
            .len()
            .checked_add(value.len())
            .ok_or(Error::QuotaExceeded("retained metadata bytes"))?,
    };
    u64::try_from(bytes).map_err(|_| Error::QuotaExceeded("retained metadata bytes"))
}
