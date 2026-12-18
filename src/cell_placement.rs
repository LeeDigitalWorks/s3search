//! Cell placement ownership and monotonic writer-epoch fencing for data-plane binaries.
use crate::{Error, Result};
use parking_lot::RwLock;
pub use s3v_commit::{MAX_BASE_WRITER_OWNER_LEN, parse_cell_fence_epoch};
use std::collections::{BTreeMap, HashMap};

/// Validate an un-scoped configured base writer owner against length and prefix invariants.
pub fn validate_base_writer_owner(owner: &str) -> Result<()> {
    s3v_commit::validate_base_writer_owner(owner).map_err(Into::into)
}

/// Format a canonical placement-fenced writer owner (`cf<E>__<base_owner>`).
pub fn fenced_writer_owner(owner: &str, fence_epoch: u64) -> Result<String> {
    s3v_commit::format_cell_fence_owner(owner, fence_epoch).map_err(Into::into)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct CellPlacementEntry {
    pub org_id: String,
    pub cell_id: String,
    pub placement_version: u64,
    #[serde(default)]
    pub writer_fence_epoch: u64,
}

/// Parses and validates a control-plane `cell-placements.json` map (`org_id -> placement`).
pub fn parse_cell_placements_json(bytes: &[u8]) -> Result<HashMap<String, CellPlacementEntry>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| Error::Invalid("cell placements file must be valid UTF-8".into()))?;
    let parsed: BTreeMap<String, CellPlacementEntry> = serde_json::from_str(text)
        .map_err(|err| Error::Invalid(format!("invalid cell placements JSON: {err}")))?;
    let mut out = HashMap::with_capacity(parsed.len());
    for (org_key, entry) in parsed {
        if org_key.trim().is_empty() || org_key != entry.org_id {
            return Err(Error::Invalid(format!(
                "cell placement entry key '{org_key}' does not match org_id '{}'",
                entry.org_id
            )));
        }
        if entry.cell_id.trim().is_empty() {
            return Err(Error::Invalid(format!(
                "cell placement for '{org_key}' must have a non-empty cell_id"
            )));
        }
        if entry.placement_version == 0 || entry.writer_fence_epoch == 0 {
            return Err(Error::Invalid(format!(
                "cell placement for '{org_key}' must have positive placement_version and writer_fence_epoch"
            )));
        }
        out.insert(org_key, entry);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) type AfterOwnerCheckHook = std::sync::Arc<dyn Fn(&CellPlacementFence) + Send + Sync>;

/// Thread-safe, hot-reloadable cell ownership and writer-epoch fence for this serving cell.
pub struct CellPlacementFence {
    local_cell_id: String,
    placements: RwLock<HashMap<String, CellPlacementEntry>>,
    #[cfg(test)]
    after_owner_check_hook: RwLock<Option<AfterOwnerCheckHook>>,
    #[cfg(test)]
    read_lock_acquisitions: std::sync::atomic::AtomicUsize,
}

impl std::fmt::Debug for CellPlacementFence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CellPlacementFence")
            .field("local_cell_id", &self.local_cell_id)
            .finish_non_exhaustive()
    }
}

impl CellPlacementFence {
    pub fn new(
        local_cell_id: String,
        placements: HashMap<String, CellPlacementEntry>,
    ) -> Result<Self> {
        let local_cell_id = local_cell_id.trim().to_owned();
        if local_cell_id.is_empty() {
            return Err(Error::Invalid("S3SEARCH_CELL_ID must not be empty".into()));
        }
        Ok(Self {
            local_cell_id,
            placements: RwLock::new(placements),
            #[cfg(test)]
            after_owner_check_hook: RwLock::new(None),
            #[cfg(test)]
            read_lock_acquisitions: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn from_json(local_cell_id: String, bytes: &[u8]) -> Result<Self> {
        let placements = parse_cell_placements_json(bytes)?;
        Self::new(local_cell_id, placements)
    }

    pub fn local_cell_id(&self) -> &str {
        &self.local_cell_id
    }

    pub fn reload_from_json(&self, bytes: &[u8]) -> Result<()> {
        let updated = parse_cell_placements_json(bytes)?;
        *self.placements.write() = updated;
        Ok(())
    }

    /// Atomically verify cell ownership and resolve the authoritative `writer_fence_epoch`
    /// under a single read lock, returning `Ok(None)` only when the tenant is unplaced and
    /// `Err(Error::Fenced)` whenever it belongs to another cell.
    pub fn resolve_write_fence(&self, tenant: &str) -> Result<Option<u64>> {
        let guard = self.placements.read();
        #[cfg(test)]
        self.read_lock_acquisitions
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let Some(entry) = guard.get(tenant) else {
            return Ok(None);
        };
        if entry.cell_id != self.local_cell_id {
            return Err(Error::Fenced);
        }
        #[cfg(test)]
        if let Some(hook) = self.after_owner_check_hook.read().clone() {
            hook(self);
        }
        Ok(Some(entry.writer_fence_epoch))
    }

    #[cfg(test)]
    pub(crate) fn set_after_owner_check_hook(&self, hook: Option<AfterOwnerCheckHook>) {
        *self.after_owner_check_hook.write() = hook;
    }

    #[cfg(test)]
    pub(crate) fn reset_read_lock_acquisitions(&self) {
        self.read_lock_acquisitions
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn read_lock_acquisitions(&self) -> usize {
        self.read_lock_acquisitions
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn try_reload_from_json(&self, bytes: &[u8]) -> Result<bool> {
        let updated = parse_cell_placements_json(bytes)?;
        let Some(mut guard) = self.placements.try_write() else {
            return Ok(false);
        };
        *guard = updated;
        Ok(true)
    }

    pub fn verify_write_owner(&self, tenant: &str, writer_epoch: Option<u64>) -> Result<()> {
        let Some(required_epoch) = self.resolve_write_fence(tenant)? else {
            return Ok(());
        };
        if let Some(epoch) = writer_epoch
            && epoch < required_epoch
        {
            return Err(Error::Fenced);
        }
        Ok(())
    }

    pub fn verify_write_token(
        &self,
        tenant: &str,
        writer: Option<&crate::model::WriterToken>,
    ) -> Result<()> {
        let Some(required_epoch) = self.resolve_write_fence(tenant)? else {
            return Ok(());
        };
        if let Some(token) = writer {
            let durable_fence = parse_cell_fence_epoch(&token.owner).unwrap_or(0);
            if durable_fence < required_epoch {
                return Err(Error::Fenced);
            }
        }
        Ok(())
    }

    #[deprecated(note = "use resolve_write_fence for atomic cell ownership and fence resolution")]
    pub fn required_writer_epoch(&self, tenant: &str) -> Option<u64> {
        self.resolve_write_fence(tenant).ok().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reloads_and_fences_cell_ownership_and_writer_epoch() {
        let raw = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 2,
                "writer_fence_epoch": 3,
                "reserved_compute_units": 8,
                "borrowed_burst_units": 0,
                "max_borrow_units": 2,
                "updated_at_ms": 12345
            }
        }"#;
        let fence = CellPlacementFence::from_json("cell-a".into(), raw).unwrap();
        assert_eq!(fence.local_cell_id(), "cell-a");
        assert_eq!(fence.resolve_write_fence("acme").unwrap(), Some(3));
        assert_eq!(fence.resolve_write_fence("unplaced").unwrap(), None);

        assert!(fence.verify_write_owner("unplaced", Some(1)).is_ok());
        assert!(fence.verify_write_owner("acme", None).is_ok());
        assert!(fence.verify_write_owner("acme", Some(3)).is_ok());
        assert!(matches!(
            fence.verify_write_owner("acme", Some(2)),
            Err(Error::Fenced)
        ));

        // Invalid reload preserves prior map.
        assert!(
            fence
                .reload_from_json(br#"{"acme":{"org_id":"wrong"}}"#)
                .is_err()
        );
        assert!(fence.verify_write_owner("acme", Some(3)).is_ok());

        // Cutover reload transfers ownership away from cell-a and fails closed atomically.
        let moved = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 3,
                "writer_fence_epoch": 4
            }
        }"#;
        fence.reload_from_json(moved).unwrap();
        assert!(matches!(
            fence.resolve_write_fence("acme"),
            Err(Error::Fenced)
        ));
        assert!(matches!(
            fence.verify_write_owner("acme", None),
            Err(Error::Fenced)
        ));
    }

    #[test]
    fn base_writer_owner_enforces_reserved_prefix_and_u64_max_headroom() {
        let max_owner = "a".repeat(MAX_BASE_WRITER_OWNER_LEN);
        validate_base_writer_owner(&max_owner).unwrap();
        for epoch in [1_u64, 9, 10, u64::MAX] {
            let scoped = fenced_writer_owner(&max_owner, epoch).unwrap();
            assert!(
                scoped.len() <= 128,
                "len {} for epoch {epoch}",
                scoped.len()
            );
            assert_eq!(parse_cell_fence_epoch(&scoped), Some(epoch));
            let combined =
                s3v_commit::format_scoped_writer_owner(&max_owner, Some(epoch), Some(u64::MAX))
                    .unwrap();
            assert!(
                combined.len() <= 128,
                "combined len {} for epoch {epoch}",
                combined.len()
            );
            assert_eq!(parse_cell_fence_epoch(&combined), Some(epoch));
            assert_eq!(
                s3v_commit::parse_rebalance_fence_epoch(&combined),
                Some(u64::MAX)
            );
        }
        let max_combined =
            s3v_commit::format_scoped_writer_owner(&max_owner, Some(u64::MAX), Some(u64::MAX))
                .unwrap();
        assert_eq!(max_combined.len(), 128);

        let too_long = "a".repeat(MAX_BASE_WRITER_OWNER_LEN + 1);
        assert!(matches!(
            validate_base_writer_owner(&too_long),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            fenced_writer_owner(&too_long, 1),
            Err(Error::Invalid(_))
        ));

        for reserved in ["cf1__api", "cf42__writer"] {
            assert!(matches!(
                validate_base_writer_owner(reserved),
                Err(Error::Invalid(_))
            ));
        }
        // Valid base owners outside the `cf<non-zero-digits>__` prefix remain accepted.
        for allowed in ["cf0__api", "cf__api", "cf1_api", "cfabc__api"] {
            validate_base_writer_owner(allowed).unwrap();
            let scoped = fenced_writer_owner(allowed, 7).unwrap();
            assert_eq!(parse_cell_fence_epoch(&scoped), Some(7));
        }
    }

    #[test]
    fn rejects_invalid_cell_placement_entries() {
        assert!(CellPlacementFence::new("   ".into(), HashMap::new()).is_err());
        for bad in [
            b"{}".as_slice(),
            br#"{"acme":{"org_id":"acme","cell_id":"cell-a","placement_version":0,"writer_fence_epoch":1}}"#,
            br#"{"acme":{"org_id":"acme","cell_id":"cell-a","placement_version":1,"writer_fence_epoch":0}}"#,
            br#"{"acme":{"org_id":"other","cell_id":"cell-a","placement_version":1,"writer_fence_epoch":1}}"#,
            br#"{"acme":{"org_id":"acme","cell_id":" ","placement_version":1,"writer_fence_epoch":1}}"#,
        ] {
            if bad == b"{}".as_slice() {
                assert!(parse_cell_placements_json(bad).unwrap().is_empty());
            } else {
                assert!(parse_cell_placements_json(bad).is_err());
            }
        }
    }

    #[test]
    fn resolve_write_fence_holds_single_lock_blocking_interleaved_reload() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        let initial = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 3
            }
        }"#;
        let moved_to_cell_b = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 2,
                "writer_fence_epoch": 4
            }
        }"#;
        let fence = CellPlacementFence::from_json("cell-a".into(), initial).unwrap();
        let interleaved = Arc::new(AtomicBool::new(false));
        let hook_calls = Arc::new(AtomicUsize::new(0));

        fence.set_after_owner_check_hook(Some(Arc::new({
            let interleaved = interleaved.clone();
            let hook_calls = hook_calls.clone();
            move |f| {
                hook_calls.fetch_add(1, Ordering::SeqCst);
                if f.try_reload_from_json(b"{}").unwrap()
                    || f.try_reload_from_json(moved_to_cell_b).unwrap()
                {
                    interleaved.store(true, Ordering::SeqCst);
                }
            }
        })));

        fence.reset_read_lock_acquisitions();
        assert_eq!(fence.resolve_write_fence("acme").unwrap(), Some(3));
        assert!(!interleaved.load(Ordering::SeqCst));
        assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fence.read_lock_acquisitions(), 1);

        fence.set_after_owner_check_hook(None);
        assert!(fence.try_reload_from_json(moved_to_cell_b).unwrap());
        assert!(matches!(
            fence.resolve_write_fence("acme"),
            Err(Error::Fenced)
        ));
    }
}
