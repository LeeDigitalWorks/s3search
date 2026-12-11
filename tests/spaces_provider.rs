//! Consolidated DigitalOcean Spaces (sfo3) provider and baseline integration suites.
#[allow(dead_code)]
#[path = "support/object_coordinator.rs"]
mod object_coordinator;

#[path = "spaces_provider/ambiguous_writes.rs"]
mod ambiguous_writes;
#[path = "spaces_provider/baseline.rs"]
mod baseline;
#[path = "spaces_provider/release_gates.rs"]
mod release_gates;
#[path = "spaces_provider/retention.rs"]
mod retention;
#[path = "spaces_provider/roundtrip.rs"]
mod roundtrip;
