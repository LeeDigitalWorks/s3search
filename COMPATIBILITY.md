# Release Versioning & Data Compatibility

`s3search` follows Semantic Versioning (`MAJOR.MINOR.PATCH`) starting with `1.0.0`.

## HTTP API & Binary Versioning

- **PATCH (`1.0.x`):** Bug fixes, performance improvements, and operational hardening with no breaking API or storage changes.
- **MINOR (`1.x.0`):** Backward-compatible API additions (new optional request/response fields or endpoints) and backward-compatible storage optimizations.
- **MAJOR (`2.0.0`):** Breaking HTTP contract or persisted object-format changes requiring an explicit migration path.

## Persisted Object-Store Format Guarantees (`1.x`)

All data written to S3-compatible object storage carries explicit version tags so readers never misinterpret unknown layouts:

- **WAL, slot control, & checkpoint formats:** WAL batches, slots, slot-control records, and recovery archives carry explicit version tags starting at `1` (`FORMAT_VERSION = 1`, `SLOT_FORMAT_VERSION = 1`, `SLOT_CONTROL_VERSION = 1`, `SLOT_RECOVERY_ARCHIVE_VERSION = 1`), and checkpoint manifests enumerate supported format versions fail-closed so unknown future versions are rejected rather than misread.
- **Encryption envelopes (`EnvelopeCodec` v1):** Encrypted objects embed version metadata and bind authenticated associated data (AAD) to tenant and object identity.
- **Additive JSON & compact binary fields:** Optional checkpoint fields (such as `lexical_pack` and `Cluster.filter_hints`) use explicit defaults (`#[serde(default)]`) so `1.x` readers decode vector-only checkpoints and manifests without per-cluster hints (including oversized `> 1 MiB` manifests stripped during publication) transparently. Scaled-flat centroid directories require `f32` center payloads (`center_f32: true`).

## Rolling Upgrade & Rollback Protocol

To keep cluster upgrades reversible with zero downtime:

1. **Upgrade readers first:** Deploy new reader nodes (`1.(x+1).0`) before enabling any new write-path optimization. Readers understand both `1.x` and `1.(x+1)` object formats.
2. **Switch writer via fenced handoff:** Promote the updated writer only after readers can decode its output. New optional write encodings remain backward-compatible or opt-in for at least one minor release so rolling back to `1.x` succeeds without rewriting existing S3 data.
3. **Verify before cleanup:** Orphan and checkpoint retirement honors persisted grace windows (`ORPHAN_GRACE`) and verified reachability before deleting superseded objects.
