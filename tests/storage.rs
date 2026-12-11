#[path = "support/object_coordinator.rs"]
#[allow(dead_code)] // The same provider fixture is shared across suites.
mod coordinator_support;

#[path = "storage/blob_and_envelope.rs"]
mod blob_and_envelope;
#[path = "storage/ingest_durable.rs"]
mod ingest_durable;
#[path = "storage/object_coordinator.rs"]
mod object_coordinator;
