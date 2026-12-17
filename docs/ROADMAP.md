# `s3search` Public Roadmap

`s3search` is an Apache-2.0 vector, full-text, and agent-memory search engine stored directly on S3-compatible object storage with no external database. Downstream systems compose on stable Rust extension traits without forking core crates.

## Design Principles & Compatibility

- **Zero-Database Single-Store Architecture:** Runs on any S3-compatible object store enforcing atomic conditional object creation (`If-None-Match: *`) and conditional updates (`If-Match`).

- **Safe Core Crates:** `#![forbid(unsafe_code)]` enforced across all `9` [`crates/s3v-*`](../crates/) libraries.

- **`1.x` Format Compatibility:** On-object format evolution, upgrade paths, and backward-compatibility guarantees follow [`COMPATIBILITY.md`](../COMPATIBILITY.md).

- **Compose, Don't Fork:** Production deployments plug in authentication, bucket opening, KMS wrapping, and writer placement through public traits without modifying core engine code.

## Available Today (`v1.0.0`)

- **1-RTT Direct-WAL Durability:** Group-committed (`2..=256`) direct WAL puts, conditional lifecycle roots, and fenced single-writer leases with zero external database or consensus cluster.

- **Dual API & Agent Memory Listeners:** S3 Vectors compatible `s3search-api`, Native Hybrid Search & Agent Memory `s3search-native-api` ([OpenAPI spec](openapi/native-v1.yaml)), and the MCP adapter ([`s3search-mcp`](../integrations/s3search-mcp/README.md)).

- **Hierarchical IVF, Quantization & Columnar Execution:** Sharded tree manifests, 2-level hierarchical IVF, `RaBitQ` / `ExRaBitQ` (`2`-bit / `4`-bit) / `Int8` / `OneBit` quantization, `S3VR\x01` columnar rerank codecs, `S3CB\x01` colocated cluster blocks, chunk-authenticated `S3SE` byte-range decryption with persisted range descriptors, persistent posting-aligned filter indexes (`S3PF\x01`), two-stage late metadata materialization, adaptive cache/wave policies, Tantivy BM25 + RRF/linear fusion, and encrypted NVMe L2 S3-FIFO disk caching.

- **Horizontal Scale & Maintenance:** `K`-shard logical routing (`<= 4,096`), zstd-framed `ObjectCatalog` & streamed `GlobalReadTree` pruning with incremental delta updates, per-tenant multi-bucket striping, linearizable strong-read coalescing, localized `L1` partition splits, resumable paginated orphan scanning, persisted shard lexical stats, operational Tokio runtime isolation, `S3QB\x01` binary vector query ingress, `hint_cache_warm`, Weighted Fair Queuing admission & reconciliation, and residency-aware adaptive reader selection.

- **Composition & Shared-Ingress Overlays:** Public `RuntimeHooks` / `RuntimeBuilder` binary embedding plus `base`, `single-worker`, and [`shared-gateway`](../kubernetes/overlays/shared-gateway/kustomization.yaml) Kubernetes manifests.

## Planned `v1.x` OSS Milestones

- **Typed SDKs & AI Framework Integrations:** First-class Python, TypeScript, and Go SDKs alongside LangChain, LlamaIndex, and MCP agent-memory templates.

- **Bulk Offline Ingestion:** Chunked Parquet and Apache Arrow corpus loader for high-throughput initial backfills outside online request paths.

- **Query & Schema Polish:** Vectorless (BM25-only) namespaces, phrase and fuzzy lexical query operators, and online schema evolution.

- **Online Virtual-Partition Rebalancing:** Versioned virtual-partition live shard split/merge rebalancing across multi-thousand-shard (`<= 4,096`) deployments.

- **Security & Post-Quantum Hardening:** Dynamic AWS KMS STS/IRSA credential rotation, `S3SE` `alg_id = 2` hybrid `ML-KEM-1024 + AES-256-GCM` key wrapping, and upstream TLS 1.3 minimum floors.

## Extending `s3search` Without Forking

Downstream crates can pin `s3search` as a Cargo dependency and supply custom implementations via these public extension seams (configured alongside [`docs/CONFIGURATION.md`](CONFIGURATION.md)):

| Capability | Public Seam | Primary Module |
| --- | --- | --- |
| Binary Composition | `RuntimeHooks`, `RuntimeBuilder`, `run_api_with_hooks`, `run_native_api_with_hooks` | [`src/lib.rs`](../src/lib.rs) |
| Storage & Striping | `BucketStoreOpener`, `StaticCredentialsOpener`, reloadable `bucket_pool` | [`src/object_runtime/tenant_storage.rs`](../src/object_runtime/tenant_storage.rs) |
| Auth & Tenant Policy | `TenantResolver`, `CachedTenantResolver`, `TenantRoster`, `TenantStatus` | [`src/api/resolver.rs`](../src/api/resolver.rs), [`src/api/directory.rs`](../src/api/directory.rs) |
| Envelope Encryption | `TenantKeyProvider`, `KeyManager`, `DirectoryKeys` | [`src/crypto.rs`](../src/crypto.rs) |
| Writer Placement | `PlacementSource`, `WriterRoutesFile`, `WriterLeaseSupervisor` | [`src/api/writer_routes.rs`](../src/api/writer_routes.rs) |

External crate composition is verified end-to-end without touching core internals in [`tests/runtime_hooks_composition.rs`](../tests/runtime_hooks_composition.rs).

---

*See [`README.md`](../README.md) for the local VersityGW quickstart and [`docs/CONFIGURATION.md`](CONFIGURATION.md) for runtime environment variables and JSON profile schemas.*
