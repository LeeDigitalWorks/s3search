# Changelog

All notable changes to `s3search` are documented in this file.

The format follows Semantic Versioning (`MAJOR.MINOR.PATCH`). See [`COMPATIBILITY.md`](COMPATIBILITY.md) for object-store format and upgrade rules.

## [1.0.0] - 2026-12-11

Initial Apache-2.0 open-source release of `s3search`, a zero-database vector, full-text, and agent-memory search engine stored directly on S3-compatible object storage.

### Added

- **Core `#![forbid(unsafe_code)]` Engine (`crates/s3v-*`):**
  - Single-store Direct-WAL durability via conditional object creation (`If-None-Match: *`) and conditional root updates (`If-Match`) with fenced epoch handoff (`WriterLeaseSupervisor`) and idempotent request reconciliation.
  - Unified group commit coalescing (`2..=256`), protected snapshot caching, and background checkpoint/compaction/GC maintenance respecting persisted orphan grace windows (`ORPHAN_GRACE`).
  - Filtered ANN and hybrid retrieval supporting `Int8` and `OneBit` candidate compression (`dim <= 4096`), stage-2 `f64` reranking, per-cluster filter pruning, Tantivy BM25 lexical packs with `Rrf` / `Linear` hybrid fusion and metadata facets (`--no-default-features` builds vector-only binaries without Tantivy), and WAL-tail replay overlay.
  - Per-tenant AES-256-GCM envelope encryption (`EnvelopeCodec`) with HKDF key derivation and scoped AAD, plus optional AWS KMS key wrapping (`--features kms`).
  - Encrypted local NVMe L2 S3-FIFO/LRU checkpoint disk cache with verified ciphertext integrity.
- **Dual HTTP APIs & Integrations (`src/`, `integrations/`):**
  - `s3search-api`: S3 Vectors-compatible HTTP listener with SigV4 authentication.
  - `s3search-native-api`: Native Hybrid Search and Agent Memory HTTP API ([`docs/openapi/native-v1.yaml`](docs/openapi/native-v1.yaml)) with Bearer token and SigV4 auth, batch `/queries`, opt-in `eventual` consistency reads, prefix-stable memory recall, and atomic supersession.
  - `integrations/s3search-mcp`: TypeScript MCP server adapter for agent memory and search workflows.
- **Multi-Shard Routing, Multi-Bucket Striping & Global Read Tree:**
  - Deterministic `K`-shard logical index routing (`1..=128` shards) with parallel per-shard fanout, merged `ListVectors` pagination, and balanced shard ID placement.
  - `StripedObjectStore` supporting multi-bucket pools per tenant (`S3SEARCH_BUCKET_POOL`, `S3SEARCH_TENANT_BUCKET_POOLS`), zero-downtime `shard_buckets` pinning on pool expansion, and an encrypted 2-level Global Read Tree (`build-global-tree`) for top-`M` shard probing.
- **Operations, Configuration & Verification (`config/`, `kubernetes/`, `spec/tla/`):**
  - Layered JSON configuration (`--config` / `S3SEARCH_CONFIG_FILE`) with strict `deny_unknown_fields` validation (`validate-config`), shipped CPU profiles (`small-2vcpu.json`, `medium-8vcpu.json`, `large-32vcpu.json`), and live `0600` file hot-reload for credentials, bearer tokens, and encryption keys (`auth_watch.rs`).
  - Offline recovery CLI (`recovery-plan`, `recovery-capture`, `recovery-verify`, `recovery-release-point`) and local VersityGW test harness (`scripts/local-s3.sh`).
  - Single-worker Kubernetes Kustomize manifests (`kubernetes/base/`, `kubernetes/single-worker/`) and Prometheus/Grafana observability overlay (`kubernetes/overlays/observability/`).
  - Formal TLA+ state models under `spec/tla/`.
