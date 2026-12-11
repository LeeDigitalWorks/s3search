use super::*;
use crate::model::{IndexId, ObjectRef};
use std::collections::BTreeMap;
#[derive(Clone, Default)]
pub(crate) struct Ledger {
    pub tenants: BTreeMap<String, QuotaUsage>,
    pub indexes: BTreeMap<IndexId, Account>,
    pub uploads: BTreeMap<String, UploadReservation>,
}
#[derive(Clone, Default)]
pub(crate) struct Account {
    pub usage: IndexUsage,
    pub records: BTreeMap<String, u64>,
    pub closed: bool,
}
impl Ledger {
    pub fn initialize(
        &mut self,
        id: &IndexId,
        policy: &crate::policy::EffectivePolicy,
        tenant_empty: bool,
    ) -> Result<()> {
        if self.indexes.contains_key(id) {
            return Ok(());
        }
        require_policy(policy, UploadClass::Write)?;
        if !self.tenants.contains_key(&id.tenant) && !tenant_empty {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let tenant = self.tenants.entry(id.tenant.clone()).or_default();
        let indexes = checked_add(tenant.indexes, 1)?;
        limit(
            tenant.indexes,
            indexes,
            policy.limits.quotas.max_indexes,
            "indexes",
        )?;
        tenant.indexes = indexes;
        self.indexes.insert(id.clone(), Account::default());
        Ok(())
    }
    pub fn changes(
        &mut self,
        id: &IndexId,
        cursor: u64,
        changes: &[RecordChange],
        policy: &crate::policy::EffectivePolicy,
    ) -> Result<()> {
        require_policy(policy, class(changes))?;
        let account = self
            .indexes
            .get_mut(id)
            .ok_or_else(|| Error::Invalid("index quota initialization required".into()))?;
        if account.closed {
            return Err(Error::NotFound);
        }
        if account.usage.initialized_cursor != cursor {
            return Err(Error::Corrupt(
                "quota cursor disagrees with committed cursor".into(),
            ));
        }
        let tenant = self
            .tenants
            .get_mut(&id.tenant)
            .ok_or_else(|| Error::Corrupt("tenant quota missing".into()))?;
        apply_changes(
            changes,
            &mut account.records,
            &mut account.usage,
            tenant,
            &policy.limits.quotas,
        )
    }
    pub fn reserve(
        &mut self,
        id: &IndexId,
        object: &ObjectRef,
        class: UploadClass,
        policy: &crate::policy::EffectivePolicy,
    ) -> Result<()> {
        crate::storage::deletion_path(id, object)?;
        require_policy(policy, class)?;
        if self.indexes.get(id).is_none_or(|a| a.closed) {
            return Err(Error::NotFound);
        }
        if let Some(prior) = self.uploads.get(&object.key) {
            if prior.index != *id
                || prior.object != *object
                || prior.class != class
                || prior.released
            {
                return Err(Error::IdempotencyConflict);
            }
            return Ok(());
        }
        let tenant = self
            .tenants
            .get_mut(&id.tenant)
            .ok_or_else(|| Error::Corrupt("tenant quota missing".into()))?;
        reserve_bytes(tenant, object.bytes, class, &policy.limits.quotas)?;
        self.uploads.insert(
            object.key.clone(),
            UploadReservation {
                index: id.clone(),
                object: object.clone(),
                class,
                released: false,
            },
        );
        Ok(())
    }
    pub fn verify_reserved(&self, id: &IndexId, object: &ObjectRef) -> Result<()> {
        let prior = self
            .uploads
            .get(&object.key)
            .ok_or_else(|| Error::Corrupt("committed upload has no reservation".into()))?;
        if prior.index != *id || prior.object != *object || prior.released {
            return Err(Error::Corrupt(
                "committed reservation identity mismatch".into(),
            ));
        }
        Ok(())
    }
    pub fn release(&mut self, id: &IndexId, object: &ObjectRef) -> Result<()> {
        self.verify_reserved(id, object)?;
        let reservation = self.uploads.get_mut(&object.key).unwrap();
        release_bytes(
            self.tenants
                .get_mut(&id.tenant)
                .ok_or_else(|| Error::Corrupt("tenant quota missing".into()))?,
            reservation,
        )?;
        reservation.released = true;
        Ok(())
    }
    pub fn close(&mut self, id: &IndexId) -> Result<()> {
        let account = self
            .indexes
            .get_mut(id)
            .ok_or_else(|| Error::Corrupt("closed index quota missing".into()))?;
        if account.closed {
            return Ok(());
        }
        let tenant = self
            .tenants
            .get_mut(&id.tenant)
            .ok_or_else(|| Error::Corrupt("tenant quota missing".into()))?;
        tenant.indexes = checked_sub(tenant.indexes, 1)?;
        tenant.live_records = checked_sub(tenant.live_records, account.usage.live_records)?;
        tenant.logical_bytes = checked_sub(tenant.logical_bytes, account.usage.logical_bytes)?;
        account.usage.live_records = 0;
        account.usage.logical_bytes = 0;
        account.records.clear();
        account.closed = true;
        Ok(())
    }
}

impl Ledger {
    #[allow(dead_code)] // Standalone helper also supports focused internal inventory tests.
    pub fn inventory(
        &self,
        tenant: &str,
    ) -> Result<Option<crate::recovery::inventory::QuotaInventory>> {
        self.inventory_with_budget(
            tenant,
            &mut crate::recovery::inventory::InventoryBudget::default(),
        )
    }
    pub(crate) fn inventory_with_budget(
        &self,
        tenant: &str,
        budget: &mut crate::recovery::inventory::InventoryBudget,
    ) -> Result<Option<crate::recovery::inventory::QuotaInventory>> {
        use crate::recovery::inventory::{
            MAX_INVENTORY_RESOURCES, MAX_INVENTORY_UPLOADS, QuotaIndexInventory, QuotaInventory,
            UploadInventory,
        };
        crate::query::validate_id(&IndexId {
            tenant: tenant.into(),
            index: "inventory".into(),
        })?;
        let usage = self.tenants.get(tenant);
        if let Some(usage) = usage {
            budget.charge_serialized(&(tenant, usage))?;
        }
        let mut indexes = Vec::new();
        let mut records = BTreeMap::new();
        for (id, account) in &self.indexes {
            if id.tenant != tenant {
                continue;
            }
            if indexes.len() >= MAX_INVENTORY_RESOURCES {
                return Err(Error::Capacity("quota inventory resources".into()));
            }
            budget.charge_serialized(&(id, &account.usage, account.closed))?;
            let mut totals = (0u64, 0u64);
            for (key, &bytes) in &account.records {
                budget.charge_serialized(&(id, key, bytes))?;
                crate::query::validate_key(key)
                    .map_err(|_| Error::Corrupt("quota inventory record key".into()))?;
                if bytes == 0 || bytes > crate::model::MAX_BATCH_BYTES as u64 {
                    return Err(Error::Corrupt("quota inventory record size".into()));
                }
                totals.0 = checked_add(totals.0, 1)?;
                totals.1 = checked_add(totals.1, bytes)?;
            }
            records.insert(id.clone(), totals);
            indexes.push(QuotaIndexInventory {
                index: id.clone(),
                usage: account.usage.clone(),
                closed: account.closed,
            });
        }
        let mut uploads = Vec::new();
        let prefix = format!("v1/tenants/{tenant}/indexes/");
        for (key, upload) in &self.uploads {
            if upload.index.tenant != tenant && !key.starts_with(&prefix) {
                continue;
            }
            if uploads.len() >= MAX_INVENTORY_UPLOADS {
                return Err(Error::Capacity("quota inventory uploads".into()));
            }
            budget.charge_serialized(&(key, upload))?;
            if key != &upload.object.key {
                return Err(Error::Corrupt("quota upload inventory key".into()));
            }
            uploads.push(UploadInventory {
                index: upload.index.clone(),
                object: upload.object.clone(),
                class: upload.class,
                released: upload.released,
            });
        }
        let Some(usage) = usage else {
            if !indexes.is_empty() || !uploads.is_empty() {
                return Err(Error::Corrupt("quota inventory authority missing".into()));
            }
            return Ok(None);
        };
        let inventory = QuotaInventory {
            usage: usage.clone(),
            indexes,
            uploads,
        };
        super::validate_inventory(tenant, &inventory, &records)?;
        Ok(Some(inventory))
    }
}

#[cfg(test)]
mod inventory_tests {
    use super::*;
    fn id(name: &str) -> IndexId {
        IndexId {
            tenant: "synthetic_inventory".into(),
            index: name.into(),
        }
    }
    fn object(index: &IndexId, bytes: u64) -> ObjectRef {
        ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/wal/{}",
                index.tenant,
                index.index,
                uuid::Uuid::new_v4()
            ),
            bytes,
            sha256: "a".repeat(64),
        }
    }
    fn fixture() -> Ledger {
        let active = id("active");
        let closed = id("closed");
        let mut ledger = Ledger::default();
        ledger.tenants.insert(
            active.tenant.clone(),
            QuotaUsage {
                indexes: 1,
                live_records: 2,
                logical_bytes: 24,
                reserved_physical_bytes: 448,
                maintenance_reserved_physical_bytes: 256,
            },
        );
        ledger.indexes.insert(
            active.clone(),
            Account {
                usage: IndexUsage {
                    initialized_cursor: 2,
                    live_records: 2,
                    logical_bytes: 24,
                },
                records: BTreeMap::from([("one".into(), 11), ("two".into(), 13)]),
                closed: false,
            },
        );
        // FDB retains historical record rows on close; inventory excludes their live totals.
        ledger.indexes.insert(
            closed.clone(),
            Account {
                usage: IndexUsage {
                    initialized_cursor: 3,
                    ..Default::default()
                },
                records: BTreeMap::from([("historical".into(), 17)]),
                closed: true,
            },
        );
        for (index, bytes, class, released) in [
            (&active, 128, UploadClass::Write, false),
            (&closed, 256, UploadClass::Maintenance, false),
            (&active, 64, UploadClass::Write, false), // reserved but no committed object: orphan
            (&closed, 128, UploadClass::Write, true),
        ] {
            let object = object(index, bytes);
            ledger.uploads.insert(
                object.key.clone(),
                UploadReservation {
                    index: index.clone(),
                    object,
                    class,
                    released,
                },
            );
        }
        ledger
    }
    #[test]
    fn inventory_keeps_closed_orphan_and_released_receipts_and_reconciles_changes() {
        let mut ledger = fixture();
        let inventory = ledger.inventory("synthetic_inventory").unwrap().unwrap();
        assert_eq!(inventory.indexes.len(), 2);
        assert_eq!(inventory.uploads.len(), 4);
        assert_eq!(inventory.uploads.iter().filter(|u| u.released).count(), 1);
        assert_eq!(inventory.usage.reserved_physical_bytes, 448);
        assert_eq!(
            inventory
                .indexes
                .iter()
                .find(|a| a.closed)
                .unwrap()
                .usage
                .initialized_cursor,
            3
        );
        let reference = inventory
            .uploads
            .iter()
            .find(|u| !u.released && u.object.bytes == 128)
            .unwrap()
            .object
            .clone();
        ledger.release(&id("active"), &reference).unwrap();
        ledger.close(&id("active")).unwrap();
        let inventory = ledger.inventory("synthetic_inventory").unwrap().unwrap();
        assert_eq!(
            (
                inventory.usage.indexes,
                inventory.usage.live_records,
                inventory.usage.logical_bytes
            ),
            (0, 0, 0)
        );
        assert_eq!(inventory.usage.reserved_physical_bytes, 320);
        assert_eq!(inventory.uploads.len(), 4);
        assert_eq!(inventory.uploads.iter().filter(|u| u.released).count(), 2);
    }
    #[test]
    fn malformed_inventory_rows_and_authority_fail_closed() {
        for name in [
            "missing authority",
            "missing account",
            "record zero",
            "record oversized",
            "record key",
            "record counter",
            "physical counter",
            "class counter",
            "closed live usage",
            "upload key",
            "upload hash",
            "cross tenant",
        ] {
            let mut ledger = fixture();
            match name {
                "missing authority" => {
                    ledger.tenants.clear();
                }
                "missing account" => {
                    ledger.indexes.remove(&id("active"));
                }
                "record zero" => {
                    ledger
                        .indexes
                        .get_mut(&id("active"))
                        .unwrap()
                        .records
                        .insert("one".into(), 0);
                }
                "record oversized" => {
                    ledger
                        .indexes
                        .get_mut(&id("active"))
                        .unwrap()
                        .records
                        .insert("one".into(), crate::model::MAX_BATCH_BYTES as u64 + 1);
                }
                "record key" => {
                    ledger
                        .indexes
                        .get_mut(&id("active"))
                        .unwrap()
                        .records
                        .insert("/bad".into(), 1);
                }
                "record counter" => {
                    ledger
                        .indexes
                        .get_mut(&id("active"))
                        .unwrap()
                        .usage
                        .live_records += 1
                }
                "physical counter" => {
                    ledger
                        .tenants
                        .get_mut("synthetic_inventory")
                        .unwrap()
                        .reserved_physical_bytes += 1
                }
                "class counter" => {
                    ledger
                        .tenants
                        .get_mut("synthetic_inventory")
                        .unwrap()
                        .maintenance_reserved_physical_bytes += 1
                }
                "closed live usage" => {
                    ledger
                        .indexes
                        .get_mut(&id("closed"))
                        .unwrap()
                        .usage
                        .live_records = 1
                }
                "upload key" => {
                    let (_, upload) = ledger.uploads.pop_first().unwrap();
                    ledger.uploads.insert("wrong_key".into(), upload);
                }
                "upload hash" => {
                    ledger
                        .uploads
                        .first_entry()
                        .unwrap()
                        .get_mut()
                        .object
                        .sha256 = "not_hash".into()
                }
                "cross tenant" => {
                    ledger.uploads.first_entry().unwrap().get_mut().index.tenant = "neighbor".into()
                }
                _ => unreachable!(),
            }
            assert!(
                matches!(
                    ledger.inventory("synthetic_inventory"),
                    Err(Error::Corrupt(_))
                ),
                "{name}"
            );
        }
        assert!(
            Ledger::default()
                .inventory("synthetic_inventory")
                .unwrap()
                .is_none()
        );
        assert!(fixture().inventory("unmarked_neighbor").unwrap().is_none());
    }
    #[test]
    fn resource_upload_and_shared_scan_limits_reject_without_truncation() {
        use crate::recovery::inventory::{
            InventoryBudget, MAX_INVENTORY_BYTES, MAX_INVENTORY_RESOURCES, MAX_INVENTORY_UPLOADS,
        };
        let mut ledger = Ledger::default();
        ledger
            .tenants
            .insert("synthetic_inventory".into(), QuotaUsage::default());
        for n in 0..=MAX_INVENTORY_RESOURCES {
            if n == MAX_INVENTORY_RESOURCES {
                assert_eq!(
                    ledger
                        .inventory("synthetic_inventory")
                        .unwrap()
                        .unwrap()
                        .indexes
                        .len(),
                    n
                );
            }
            ledger.indexes.insert(
                id(&format!("closed_{n}")),
                Account {
                    closed: true,
                    ..Default::default()
                },
            );
        }
        assert!(matches!(
            ledger.inventory("synthetic_inventory"),
            Err(Error::Capacity(_))
        ));
        let mut ledger = Ledger::default();
        ledger.tenants.insert(
            "synthetic_inventory".into(),
            QuotaUsage {
                indexes: 1,
                ..Default::default()
            },
        );
        let index = id("active");
        ledger.indexes.insert(index.clone(), Account::default());
        for n in 0..=MAX_INVENTORY_UPLOADS {
            if n == MAX_INVENTORY_UPLOADS {
                assert_eq!(
                    ledger
                        .inventory("synthetic_inventory")
                        .unwrap()
                        .unwrap()
                        .uploads
                        .len(),
                    n
                );
            }
            let object = object(&index, 32);
            ledger.uploads.insert(
                object.key.clone(),
                UploadReservation {
                    index: index.clone(),
                    object,
                    class: UploadClass::Write,
                    released: true,
                },
            );
        }
        assert!(matches!(
            ledger.inventory("synthetic_inventory"),
            Err(Error::Capacity(_))
        ));
        let mut budget = InventoryBudget::default();
        budget.charge_bytes(MAX_INVENTORY_BYTES).unwrap();
        assert!(matches!(
            fixture().inventory_with_budget("synthetic_inventory", &mut budget),
            Err(Error::Capacity(_))
        ));
        assert_eq!(
            fixture()
                .inventory("synthetic_inventory")
                .unwrap()
                .unwrap()
                .usage
                .reserved_physical_bytes,
            448
        );
    }
}
