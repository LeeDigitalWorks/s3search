#[path = "support/object_coordinator.rs"]
#[allow(dead_code)]
mod root_object_coordinator;

#[allow(dead_code, unused_imports)]
mod support {
    pub(crate) use crate::root_object_coordinator as object_coordinator;
}

#[path = "recovery/recovery_delete_races.rs"]
mod recovery_delete_races;
#[path = "recovery/recovery_fault_injection.rs"]
mod recovery_fault_injection;
#[path = "recovery/recovery_holds.rs"]
mod recovery_holds;
#[path = "recovery/recovery_inventory_capture.rs"]
mod recovery_inventory_capture;
#[path = "recovery/recovery_inventory_catalog.rs"]
mod recovery_inventory_catalog;
#[path = "recovery/recovery_inventory_metadata.rs"]
mod recovery_inventory_metadata;
#[path = "recovery/recovery_inventory_native.rs"]
mod recovery_inventory_native;
#[path = "recovery/recovery_policy_inventory.rs"]
mod recovery_policy_inventory;
#[path = "recovery/recovery_sharded_scale.rs"]
mod recovery_sharded_scale;
