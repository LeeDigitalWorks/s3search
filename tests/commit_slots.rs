#[path = "support/object_coordinator.rs"]
#[allow(dead_code)]
mod root_object_coordinator;

#[allow(dead_code, unused_imports)]
mod support {
    pub(crate) use crate::root_object_coordinator as object_coordinator;
}

#[path = "commit_slots/slot_archive.rs"]
mod slot_archive;
#[path = "commit_slots/slot_budget.rs"]
mod slot_budget;
#[path = "commit_slots/slot_closure.rs"]
mod slot_closure;
#[path = "commit_slots/slot_concurrency.rs"]
mod slot_concurrency;
#[path = "commit_slots/slot_history.rs"]
mod slot_history;
#[path = "commit_slots/slot_lifecycle.rs"]
mod slot_lifecycle;
#[path = "commit_slots/slot_physical_inventory.rs"]
mod slot_physical_inventory;
#[path = "commit_slots/slot_protocol.rs"]
mod slot_protocol;
#[path = "commit_slots/slot_recovery.rs"]
mod slot_recovery;
#[path = "commit_slots/slot_root.rs"]
mod slot_root;
