#[path = "support/read_gate.rs"]
#[allow(dead_code)]
mod read_gate;

#[path = "lifecycle_and_gc/garbage_collection.rs"]
mod garbage_collection;
#[path = "lifecycle_and_gc/lifecycle.rs"]
mod lifecycle;
#[path = "lifecycle_and_gc/lifecycle_contracts.rs"]
mod lifecycle_contracts;
#[path = "lifecycle_and_gc/lifecycle_metadata.rs"]
mod lifecycle_metadata;
#[path = "lifecycle_and_gc/resource_engine.rs"]
mod resource_engine;
#[path = "lifecycle_and_gc/resource_lifecycle.rs"]
mod resource_lifecycle;
#[path = "lifecycle_and_gc/resource_metadata.rs"]
mod resource_metadata;
