//! Cell placement ownership and monotonic writer-epoch fencing for data-plane binaries.
use crate::{Error, Result};
use parking_lot::RwLock;
pub use s3v_commit::parse_cell_fence_epoch;
use std::collections::{BTreeMap, HashMap};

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

/// Thread-safe, hot-reloadable cell ownership and writer-epoch fence for this serving cell.
#[derive(Debug)]
pub struct CellPlacementFence {
    local_cell_id: String,
    placements: RwLock<HashMap<String, CellPlacementEntry>>,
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

    pub fn verify_write_owner(&self, tenant: &str, writer_epoch: Option<u64>) -> Result<()> {
        let guard = self.placements.read();
        let Some(entry) = guard.get(tenant) else {
            return Ok(());
        };
        if entry.cell_id != self.local_cell_id {
            return Err(Error::Fenced);
        }
        if let Some(epoch) = writer_epoch
            && epoch < entry.writer_fence_epoch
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
        let guard = self.placements.read();
        let Some(entry) = guard.get(tenant) else {
            return Ok(());
        };
        if entry.cell_id != self.local_cell_id {
            return Err(Error::Fenced);
        }
        if let Some(token) = writer {
            let durable_fence = parse_cell_fence_epoch(&token.owner).unwrap_or(0);
            if durable_fence < entry.writer_fence_epoch {
                return Err(Error::Fenced);
            }
        }
        Ok(())
    }

    pub fn required_writer_epoch(&self, tenant: &str) -> Option<u64> {
        let guard = self.placements.read();
        let entry = guard.get(tenant)?;
        (entry.cell_id == self.local_cell_id).then_some(entry.writer_fence_epoch)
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
        assert_eq!(fence.required_writer_epoch("acme"), Some(3));
        assert_eq!(fence.required_writer_epoch("unplaced"), None);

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

        // Cutover reload transfers ownership away from cell-a.
        let moved = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 3,
                "writer_fence_epoch": 4
            }
        }"#;
        fence.reload_from_json(moved).unwrap();
        assert_eq!(fence.required_writer_epoch("acme"), None);
        assert!(matches!(
            fence.verify_write_owner("acme", None),
            Err(Error::Fenced)
        ));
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
}
