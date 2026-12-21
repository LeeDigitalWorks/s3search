# `s3search` Configuration Reference

`s3search` loads runtime configuration from versioned JSON files (`format_version: 1`) combined with environment variable overrides. Unknown JSON fields and inline secrets are rejected at startup via `#[serde(deny_unknown_fields)]`.

> **Performance & Tuning Disclaimer:** Published latency and throughput numbers apply to the shipped recommended profiles under [`config/profiles/`](../config/profiles/) (`small-2vcpu.json`, `medium-8vcpu.json`, `large-32vcpu.json`). Self-hosted operators may layer overrides and adjust Native HTTP limits, concurrency, cache sizes, or background budgets within validated bounds for their hardware and object store, without throughput or latency guarantees for custom settings.

---

## 1. Layered Config Files & Precedence

Configuration resolves in strict left-to-right order from lowest to highest precedence:

```text
compiled V1 defaults
  < layer 1 (--config base.json)
  < layer 2 (--config values_prod.json)
  < ... (up to 16 layers)
  < layer N (--config values_<region>.json)
  < explicit S3SEARCH_* environment variables
```

### How JSON Layering Works (`deep_merge_json`)

- **Objects merge recursively by key:** Keys present in `base.json` that are omitted from `values_prod.json` or `values_sfo3.json` are preserved.
- **Scalars, booleans, `null`, and arrays overwrite earlier layers.**
- **Every layer must be a JSON object** bounded to `256 KiB`. If any overlay specifies `"format_version"`, it must equal `1`.
- **Fail-closed schema check:** After merging all layers, the condensed document is deserialized strictly into `ServerConfig` (`deny_unknown_fields`) and cross-validated.

### Providing Layered Configs

**CLI flags (repeatable, left-to-right):**

```sh
s3search-native-api \
  --config config/profiles/medium-8vcpu.json \
  --config values_prod.json \
  --config values_sfo3.json
```

**Environment variable (comma-separated, left-to-right):**

```sh
export S3SEARCH_CONFIG_FILE="/etc/s3search/base.json,/etc/s3search/values_prod.json,/etc/s3search/values_sfo3.json"
s3search-native-api
```

Note: When one or more `--config` flags are passed on the CLI, they take precedence over `S3SEARCH_CONFIG_FILE`.

### Validating & Inspecting the Merged Config

Use `validate-config` on `s3search-api` or `s3search-native-api` to merge, validate, and print the final sanitized JSON summary (including any cross-section `warnings` for risky ratios such as `http.max_requests > engine.max_operations * 4` or `storage.pool_max_idle_per_host == 0`) without opening sockets or touching storage:

```sh
s3search-native-api validate-config \
  --config config/profiles/small-2vcpu.json \
  --config values_prod.json \
  --config values_sfo3.json
```

---

## 2. S3 Vectors Spec Limits vs. Native HTTP API Limits

| API Surface | Limit Policy | Why |
| :--- | :--- | :--- |
| **S3 Vectors API** (`s3search-api`) | **Fixed in code** (`MAX_MUTATIONS`, key/dimension/filter limits) | Preserves wire and contract compatibility with AWS S3 Vectors clients and SDKs. |
| **Native HTTP & Agent Memory API** (`s3search-native-api`) | **Configurable via `native_api` section** (with recommended defaults and safe upper bounds) | Self-hosted deployments often tune batch query fan-out, namespace listing page size, memory text size, or eventual staleness for their workload. |

---

## 3. Recommended Baseline Profiles

Shipped baseline profiles in [`config/`](../config/):

- [`config/local.json`](../config/local.json): Local HTTP/S3 development profile (VersityGW at `127.0.0.1:7070`).
- [`config/profiles/small-2vcpu.json`](../config/profiles/small-2vcpu.json): 2 vCPU single-node baseline (`max_cpu_tasks: 2`, `checkpoint_mib: 256`, `disk_mib: 512`, `max_requests: 16`).
- [`config/profiles/medium-8vcpu.json`](../config/profiles/medium-8vcpu.json): 8 vCPU baseline (`max_cpu_tasks: 8`, `checkpoint_mib: 2048`, `disk_mib: 2048`, `max_requests: 128`).
- [`config/profiles/large-32vcpu.json`](../config/profiles/large-32vcpu.json): 32 vCPU high-concurrency baseline (`max_cpu_tasks: 32`, `checkpoint_mib: 4096`, `disk_mib: 8192`, `max_requests: 512`).
- [`config/production.json`](../config/production.json): General production starter template.

---

## 4. Configuration Sections & Variables

### `server` — Listener & Node Identity

| Field | Default | Valid Range / Values | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `listen` | `null` | `SocketAddr` | `S3SEARCH_API_LISTEN` | Primary HTTP bind address (e.g. `0.0.0.0:8081`). |
| `metrics_listen` | `null` | Loopback `SocketAddr` (required when `storage.readiness_object` is set without opt-in) | `S3SEARCH_METRICS_LISTEN` | Loopback Prometheus & probe listener serving `/metrics`, `/livez`, `/readyz`, and `/healthz` (e.g. `127.0.0.1:9108`). `/readyz` flips to `503` during graceful `SIGTERM`/`SIGINT` drain while active HTTP and group-commit work completes, and `/metrics` returns `404` when `observability.prometheus_enabled` is `false`. |
| `region` | `null` | Non-empty string | `S3SEARCH_API_REGION` | Region reported in ARN/SigV4 validation. |
| `writer_owner` | `null` | Valid request ID | `S3SEARCH_API_WRITER_OWNER` | Writer identity for exclusive fenced slot ownership. |
| `read_only` | `null` | `true`, `false`, `null` | `S3SEARCH_API_READ_ONLY` (`0`/`1`) | Rejects write routes with `403` when `true` (reader replicas). |
| `policy_enforce` | `false` | Must be `false` | — | Legacy removal guard; `true` is rejected. |

### `storage` — Object Storage Backend & Hedged Reads

| Field | Default | Valid Range / Values | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `endpoint` | `null` | `https://...` (or loopback `http://` when `local_http=true`) | `S3SEARCH_ENDPOINT` | Object store endpoint URL. |
| `bucket` | `null` | Non-empty string | `S3SEARCH_BUCKET` | Target S3 / Spaces / GCS / R2 / VersityGW bucket name. |
| `region` | `null` | Non-empty string | `S3SEARCH_REGION` | Storage signing region (e.g. `us-east-1`, `sfo3`). |
| `namespace` | `null` | Non-empty string | `S3SEARCH_NAMESPACE` | Key prefix isolating all objects for this cluster inside the bucket. |
| `virtual_hosted` | `false` | bool | `S3SEARCH_VIRTUAL_HOSTED` (`0`/`1`) | Use virtual-hosted style S3 URLs (`<bucket>.<endpoint>`). Required for DigitalOcean Spaces. |
| `local_http` | `false` | bool | `S3SEARCH_LOCAL_HTTP` (`0`/`1`) | Allow plaintext HTTP strictly to loopback (`127.0.0.1`, `localhost`, `::1`). |
| `pool_max_idle_per_host` | `null` | `0..=1024` | `S3SEARCH_S3_POOL_MAX_IDLE_PER_HOST` | HTTP/TLS keep-alive pool idle connections per storage host. |
| `pool_idle_timeout_ms` | `null` | `1..=4294967295` | `S3SEARCH_S3_POOL_IDLE_TIMEOUT_MS` | Idle connection timeout before TCP close (ms). |
| `directory_bucket` | `null` | Non-empty string | `S3SEARCH_DIRECTORY_BUCKET` | Optional dedicated bucket for tenant directory bindings. |
| `directory_prefix` | `null` | Non-empty string | `S3SEARCH_TENANT_DIRECTORY_PREFIX` | Key prefix for tenant directory objects. |
| `bucket_pool` / `tenant_bucket_pools` | `null` | Comma-separated or `tenant=b1,b2;...` | `S3SEARCH_BUCKET_POOL`, `S3SEARCH_TENANT_BUCKET_POOLS`, `S3SEARCH_TENANT_BUCKET_POOLS_FILE` | Multi-bucket `StripedObjectStore` pools (`S3SEARCH_BUCKET_POOL` default pool or per-tenant mappings). `S3SEARCH_TENANT_BUCKET_POOLS` and `S3SEARCH_TENANT_BUCKET_POOLS_FILE` are mutually exclusive; the file loader reads `{"format_version":1,"tenants":{"<tenant>":["b1","b2"]}}` (`deny_unknown_fields`, bounded via `KeyProfile::read_file`, validated with `validate_tenant` + `validate_bucket_name`, no empty/duplicate pools) and hot-reloads changes via `watch_bucket_pools_file` -> `TenantStorage::reload_tenant_bucket_pools` without restarts. |
| `readiness_object` | `null` | Must start with `health/` | `S3SEARCH_READINESS_OBJECT` | Optional key probed with conditional HEAD during readiness checks. |
| `immutable_get_hedge_ms` | `null` (`150` in profiles) | `0` (disabled) or `20..=5000` (`1..=19` rejected) | `S3SEARCH_IMMUTABLE_GET_HEDGE_MS` | Delay (ms) before issuing one hedged duplicate GET for immutable objects when spare active I/O permits exist, cutting S3 p99 tail latency. |

### `http` — HTTP Admission & Backpressure

| Field | Default | Valid Range | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `max_connections` | `128` | `2..=16384` | `S3SEARCH_HTTP_MAX_CONNECTIONS` | Maximum concurrent accepted TCP/HTTP connections. |
| `max_requests` | `32` | `2..=1024` (`<= max_connections`) | `S3SEARCH_HTTP_MAX_REQUESTS` | Concurrent in-flight HTTP request permits. |
| `max_cold_requests` | `16` | `1..=1023` (`< max_requests` when checked with `HttpLimits`) | `S3SEARCH_HTTP_MAX_COLD_REQUESTS` | Bounds cold directory lookups / uncached cold-tenant misses (`429` above cap). |
| `max_waiting_queries` | `16` | `0..=16384` | `S3SEARCH_HTTP_MAX_WAITING_QUERIES` | Queue depth for vector read queries waiting briefly for an active request slot. |
| `reserved_vector_reads` | `4` | `0..=max_requests-1` | `S3SEARCH_HTTP_RESERVED_VECTOR_READS` | Request slots reserved strictly for vector/hybrid reads so write bursts cannot starve queries. |

### `native_api` — Tunable Native HTTP & Agent Memory Limits

Controls [`s3search-native-api`](openapi/native-v1.yaml) only; does not alter S3 Vectors API limits.

| Field | Default | Valid Range | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `max_query_batch` | `16` | `1..=64` | `S3SEARCH_NATIVE_MAX_QUERY_BATCH` | Maximum queries accepted per `POST .../queries` batch request and fan-out cap. |
| `default_list_namespaces_limit` | `50` | `1..=max_list_namespaces_limit` | — | Default `max_results` when `GET /v1/namespaces` omits it. |
| `max_list_namespaces_limit` | `100` | `1..=500` | — | Maximum allowed `max_results` on `GET /v1/namespaces`. |
| `max_facet_fields` | `8` | `1..=32` | — | Maximum facet fields requested per query. |
| `max_facet_buckets_per_field` | `32` | `1..=256` | — | Maximum facet buckets returned per field. |
| `max_memory_upsert` | `100` | `1..=500` | — | Maximum items per `POST .../memories` batch upsert. |
| `max_memory_text_bytes` | `65536` | `1024..=1048576` | — | Maximum UTF-8 byte length per agent memory text payload. |
| `max_pinned_limit` | `64` | `1..=256` | — | Maximum `pinned_limit` accepted on `POST .../memories:recall`. |
| `default_pinned_limit` | `16` | `0..=max_pinned_limit` | — | Default `pinned_limit` when omitted on `POST .../memories:recall`. |
| `default_episodic_top_k` | `10` | `1..=100` | — | Default episodic `top_k` when omitted on `POST .../memories:recall`. |
| `default_eventual_max_staleness_ms` | `2000` | `100..=30000` | `S3SEARCH_NATIVE_EVENTUAL_MAX_STALENESS_MS` | Default staleness window (ms) when `consistency="eventual"` omits `max_staleness_ms`. |

### `engine` — Engine Concurrency & I/O Isolation

| Field | Default | Valid Range | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `max_operations` | `32` | `1..=1024` | `S3SEARCH_MAX_OPERATIONS` | Concurrent engine operations allowed inside a node. |
| `max_cpu_tasks` | `16` | `1..=256` | `S3SEARCH_MAX_CPU_TASKS` | Foreground compute permit budget (scoring, query execution, WAL decoding). Eager candidate batch decoding and envelope decryption each use a separate bounded semaphore derived from `clamp(max_cpu_tasks / 2, 1, 16)`, giving a combined foreground compute ceiling of `max_cpu_tasks + 2 * clamp(max_cpu_tasks / 2, 1, 16)`. |
| `max_background_operations` | `4` | `1..=256` | `S3SEARCH_MAX_BACKGROUND_OPERATIONS` | Concurrent background checkpoint/compaction workers. When `max_cpu_tasks >= 2`, compaction CPU gets an isolated budget (`max(1, cpu_tasks / 4)`). |
| `max_immutable_io` | `16` | `1..=1024` | `S3SEARCH_MAX_IMMUTABLE_IO` | Concurrent immutable object GET/PUT permits against object storage. |
| `max_conditional_operations` | `64` | `2..=1024` | `S3SEARCH_MAX_CONDITIONAL_OPERATIONS` | Concurrent conditional CAS (`If-Match` / `If-None-Match`) metadata/root operations. |
| `max_crypto_operations` | `null` (`clamp(max_cpu_tasks * 8, 128, 512)`) | `1..=512` | `S3SEARCH_MAX_CRYPTO_OPERATIONS` | Concurrent envelope encrypt/decrypt operations (defaults to `clamp(max_cpu_tasks * 8, 128, 512)` when unset). `S3SEARCH_ENCRYPT_CPU_WAIT_MS` also bounds waits for decrypt operation and range-buffer admission within the 10s read deadline. |

### `memory` — Decode & Build Memory Budgets (MiB)

| Field | Default | Valid Range | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ann_query_workspace_mib` | `null` | `1..=2048` | `S3SEARCH_ANN_QUERY_WORKSPACE_MEMORY_MIB` | Unified shared cap across compact ANN & centroid scoring scratch workspaces (replaces legacy type-specific ANN workspace flags). |
| `decoded_value_mib` | `null` | `1..=4096` | `S3SEARCH_DECODED_VALUE_MEMORY_MIB` | Unified shared cap across decoded WAL batches and centroid pages (replaces legacy type-specific decode flags). Standalone `build-global-tree` and `bulk-load --build-global-tree` default to `512` MiB when unset. |
| `build_page_mib` | `1024` | `1..=1024` | `S3SEARCH_BUILD_PAGE_MEMORY_MIB` | Memory cap while assembling checkpoint record pages during compaction. |
| `build_centroid_training_mib` | `8` | `1..=1024` | `S3SEARCH_BUILD_CENTROID_TRAINING_MEMORY_MIB` | Memory cap during k-means centroid training / posting assignment. |

### `cache` — RAM, NVMe Disk & Startup Prewarm

| Field | Default | Valid Range | Env Override | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ram_enabled` | `true` | bool | `S3SEARCH_PROTECTED_RAM_CACHE` (`0`/`1`) | Enables in-memory protected snapshot & centroid cache; on unencrypted deployments, setting `0` also disables/rejects plaintext lexical disk staging (`lexical_dir`). |
| `checkpoint_mib` | `128` | `0..=65536` | `S3SEARCH_CHECKPOINT_CACHE_MIB` | Total RAM cache budget (MiB) for checkpoint pages/centroids (`0` disables). |
| `per_tenant_mib` | `0` | `0..=65536` (`<= checkpoint_mib` when both `> 0`) | `S3SEARCH_PER_TENANT_CACHE_MIB` | Per-tenant fair RAM cache cap (`0` disables per-tenant isolation cap; cannot exceed `checkpoint_mib` when both are non-zero). |
| `share_checkpoint_loads` | `null` (`"manifest"` behavior) | `"0"`, `"1"`, `"manifest"` | `S3SEARCH_SHARE_CHECKPOINT_LOADS` | Single-flight deduplication mode for concurrent cold checkpoint loads. Both unset (`null`) and `"manifest"` enable manifest/centroid/cut load coalescing (effective default `"manifest"`); `"1"` shares full checkpoint loads; `"0"` disables sharing. |
| `disk_dir` | `null` | Non-empty path | `S3SEARCH_CHECKPOINT_DISK_CACHE_DIR` | Local NVMe directory for verified ciphertext object cache (always uses byte-weighted S3-FIFO eviction). |
| `disk_mib` | `256` | `1..=1048576` (`> disk_min_free_mib`) | `S3SEARCH_CHECKPOINT_DISK_CACHE_MIB` | Maximum ciphertext disk cache size (MiB). |
| `disk_min_free_mib` | `0` | `0..=1048576` (`< disk_mib`) | `S3SEARCH_CHECKPOINT_DISK_CACHE_MIN_FREE_MIB` | Minimum free filesystem space preserved before admitting/retaining cached blocks (must be `< disk_mib`). |
| `disk_concurrency` | `8` | `1..=128` | `S3SEARCH_CHECKPOINT_DISK_CONCURRENCY` | Maximum concurrent ciphertext NVMe disk cache reads and writes. |
| `disk_persistent` | `false` | bool | `S3SEARCH_CHECKPOINT_DISK_CACHE_PERSISTENT` (`0`/`1`) | Retains ciphertext NVMe cache entries and a SHA-256-authenticated manifest across node restarts under `cache.disk_dir` (`false` uses ephemeral temporary files). Startup cleans orphan temp/blob files and falls back to object storage on corruption. |
| `lexical_dir` | `null` | Non-empty path | `S3SEARCH_LEXICAL_CACHE_DIR` | Local NVMe directory for immutable Tantivy lexical pack OS-page-cache `DiskDirectory` reuse (`pread` / `read_exact_at`, atomically staged and verified via `.s3search_lexical_ready.json`, zero `Cargo.lock` mmap dependency). When `protected == true` (encryption enabled), plaintext lexical disk staging (`cache.lexical_dir` / `<disk_dir>/lexical`) is always disabled/rejected (`RamDirectory` only). When `protected == false` (plaintext), default `S3SEARCH_PROTECTED_RAM_CACHE=1` (`cache.ram_enabled = true`) allows lexical disk staging (implicitly `<disk_dir>/lexical` when `disk_dir` is set), whereas `S3SEARCH_PROTECTED_RAM_CACHE=0` (`cache.ram_enabled = false`) disables `<disk_dir>/lexical` (`Ok(None)`) and rejects explicit `S3SEARCH_LEXICAL_CACHE_DIR` / `cache.lexical_dir` fail-closed. |
| `prewarm_on_publish` | `true` | bool | `S3SEARCH_PREWARM_ON_PUBLISH` (`0`/`1`) | Warms newly compacted checkpoints immediately after publication. |
| `startup_prewarm_indexes` | `0` (`16` in profiles) | `0..=256` | `S3SEARCH_STARTUP_PREWARM_INDEXES` | Number of active indexes prewarmed cleanly in background on pod startup (`0` disables; bounded to 2 concurrent / 15s total budget). |

### `wal`, `group_commit`, `maintenance`, `indexing` — Durability & Index Layout

- **`wal`**: `collapsed_direct` (`bool`), `rollup_interval` (`1..=32`, enforcing `2 * rollup_interval <= 64` within the 64-slot reader discovery horizon), `async_rollup` (`bool`), `member_locator_concurrency` (`1..=128`), `retirement_delete_batch` (`1..=64`).
- **`group_commit`**: `enabled` (`bool`), `policy` (`"backlog"` or `"opportunistic"` when enabled), `max_members` (`1..=256`), `max_bytes` (`1..=MAX_QUEUE_GROUP_BYTES`), `wait_ms` (`0..=2000`, `>0` when enabled), `idle_fill_ms` (`0..=wait_ms`), `max_index_waiters` (`1..=1024`), `max_pod_writes` (`1..=1024`).
- **`maintenance`**: `enabled` (`Option<bool>`), `checkpoint_min_batches` (`1..=127`), `directory_index_interval_seconds` (`1..=60`), `directory_index_slice_items` (`1..=8`), `writer_lease_routing` (`Option<bool>`), `writer_lease_ttl_ms` (`0` or `1000..=3600000`).
- **`indexing`**: `vector_only_checkpoints` (`bool`), `tree_manifest` (`bool`), `hierarchical_ivf` (`bool`), `hierarchical_l0_probes` (`1..=64`), `max_l1_delta_segments` (`0..=MAX_L1_DELTA_SEGMENTS`), `default_index_shards` (`1..=MAX_LOGICAL_SHARDS`), `global_tree_shard_probes` (`1..=MAX_LOGICAL_SHARDS`), `checkpoint_spill_dir` (`Option<String>`), `build_centroid_blocks` (`Option<bool>`), `scaled_flat_centroids` (`bool`), `scaled_posting_reuse` (`bool`), `compact_candidates` (`"none"`, `"int8"`, `"one-bit"`, `"one_bit"`, `"rabitq"`, `"exrabitq2"`, `"exrabitq4"`), `compact_rerank` (`1..=4096`), `columnar_rerank` (`Option<String>`: `"none"`, `"f32"`, `"f16"`), `centroid_probes` (`0..=scaled_centroid_probe_cap`), `scaled_centroid_probe_cap` (`64..=MAX_SCALED_FLAT_CLUSTERS`), `ann_replay_cache` (`Option<bool>`).

### `metering`, `observability`, `diagnostics`

- **`metering`**: Usage metering export (`enabled`, `sink`: `"none" | "jsonl" | "webhook"`, `jsonl_path`, `webhook_url`, `flush_interval_ms` `100..=60000`, `batch_size` `1..=4096`, `queue_capacity` `batch_size..=65536`). Bounded flush channel (`16`).
- **`observability`**: Unified structured logging, Prometheus (`prometheus_enabled` / `S3SEARCH_OBSERVABILITY_PROMETHEUS_ENABLED` `0`/`1` — gates `/metrics` serving, returning `404` when `false` while keeping `/livez`, `/readyz`, and `/healthz` active), OpenSearch/HTTP NDJSON bulk shipping (`log_sink`: `"none" | "stdout_json" | "opensearch_bulk" | "http_ndjson"`, `opensearch_url`, `opensearch_index_prefix`), optional OTLP trace export (`otlp_endpoint`, `service_name`), and bounded async queue settings. Non-loopback endpoints require `https://`.
- **Eventual freshness & tail-latency env toggles (strictly `0`/`1`):** `S3SEARCH_FRESHNESS_AUTHORITY_ENABLED` (`0`/`1` — enables reader/writer index-level freshness authority verification) and `S3SEARCH_STRAGGLER_HEDGE_ENABLED` (`0`/`1` — enables bounded duplicate reads for eligible immutable stragglers).
- **`diagnostics`**: Low-overhead targeted trace toggles (`checkpoint_cpu_owner_trace`, `read_cpu_owner_trace`, `vector_read_trace`, `root_cas_trace`, `fifo_put_trace`, `cpu_handoff_trace`, `query_phase_timing`) — keep `false` unless debugging a specific path.

---

## 5. Secrets & Credentials (Environment Only)

Inline credentials are **never accepted** in JSON config files (`validate-config` and runtime startup reject them fail-closed):

- `S3SEARCH_ACCESS_KEY_ID` / `S3SEARCH_SECRET_ACCESS_KEY`: S3/Spaces storage credentials.
- `S3SEARCH_API_CREDENTIALS_FILE`: Mounted SigV4 client credentials JSON (`0600` / K8s Secret).
- `S3SEARCH_NATIVE_BEARER_TOKENS_FILE`: Optional scoped bearer tokens file for `s3search-native-api` (requires structured tokens `s3s_live_<id>_<secret>` or `s3s_test_<id>_<secret>` matching each entry's `id`; hot-reloaded on file change).
- `S3SEARCH_ENCRYPTION_CONFIG_FILE`: Optional tenant envelope encryption / KMS configuration.
- `S3SEARCH_PAGE_TOKEN_KEY_FILE`: HMAC key file for opaque pagination cursors.
- `S3SEARCH_OBSERVABILITY_AUTH_HEADER`: Optional runtime auth header for external OpenSearch/OTLP collectors.

### Transport Security (`TLS 1.3` & Hybrid Post-Quantum Key Exchange)

- **Inbound Kubernetes Gateway (`kubernetes/base/gateway.yaml` + `network.yaml` + `overlays/shared-gateway/`):** Cluster-owned `Gateway` and `ClientTrafficPolicy` (`tls.minVersion: "1.3"`, `alpnProtocols: [h2, http/1.1]`) live in [`kubernetes/base/gateway.yaml`](../kubernetes/base/gateway.yaml) separately from app-owned `Service`, `HTTPRoute`, `BackendTrafficPolicy`, and `NetworkPolicy` in [`kubernetes/base/network.yaml`](../kubernetes/base/network.yaml). Clusters that already manage a shared `Gateway` / `ClientTrafficPolicy` can deploy [`kubernetes/overlays/shared-gateway/`](../kubernetes/overlays/shared-gateway/kustomization.yaml) to drop duplicate gateway definitions without forking manifests.
- **Outbound clients (`rustls` + `aws-lc-rs`):** Production HTTP clients (`WriterRoutes`, observability, metering) enforce `TLS 1.3` (`tls_version_min(TLS_1_3)`), backed by `rustls 0.23.45` + `aws-lc-rs 1.18.1` (`prefer-post-quantum` prioritizing `X25519MLKEM768`). Non-loopback endpoints reject plaintext `http://`.

---

## 6. Open-Core Rust Composition Entrypoints (`src/lib.rs`)

Downstream crates can embed `s3search` as a library dependency and inject external storage, auth, key-management, and placement adapters via `RuntimeHooks` and `RuntimeBuilder` without modifying core engine crates ([`tests/runtime_hooks_composition.rs`](../tests/runtime_hooks_composition.rs)):

- **Runtime Entrypoints & Hooks (`src/lib.rs`):** `RuntimeHooks`, `RuntimeBuilder`, `run_api_with_hooks(args, hooks)`, and `run_native_api_with_hooks(args, hooks)`.
- **Storage & Bucket Striping:** `BucketStoreOpener` (`async fn open(BucketOpenRequest)`), `StaticCredentialsOpener`, `BucketOpenRequest` (with `PermissionDenied` / `Unauthenticated` cached-client invalidation and single bounded rotation retry without permit leaks).
- **Auth, Directory & Policy:** `TenantResolver`, `CachedTenantResolver` (monotonic invalidation-epoch fencing via `invalidate_credential` / `invalidate_tenant`), `TenantRoster` (`TenantDirectoryCursor`, `TenantDirectoryPage`), `TenantContext`, `LookupError::Denied(TenantStatus)` (mapped to HTTP `403` distinct from `503` `Busy`/`Unavailable`), and `LookupResult`.
- **Encryption & Key Custody:** `TenantKeyProvider` (implemented by `DirectoryKeys` and external KMS/HSM wrappers, upcasting to `Arc<dyn KeyManager>`), `KeyManager`, `TenantChangeHook`, and `KeyProfile::codec_for_provider`.
- **Writer Placement:** `PlacementSource` (`PlacementSnapshot`, `PlacementAssignment`, `PlacementUpdate`, `RouteAuthority`), `WriterRoutes`, and `WriterMtlsConfig`.

### Build Feature Matrix (`Cargo.toml`)

The root workspace exposes only two Cargo feature flags:

| Feature / Flag | Default | Effect |
| :--- | :--- | :--- |
| `lexical-search` | Enabled (`default = ["lexical-search"]`) | Enables Tantivy BM25 full-text and `Rrf` / `Linear` hybrid search (`dep:tantivy`). Disable with `--no-default-features` for pure vector-only builds with zero Tantivy dependency. |
| `kms` (`--features kms`) | Disabled | Enables optional AWS KMS envelope key wrapping (`dep:aws-sdk-kms`) via `AwsKmsClient` without pulling cloud SDK dependencies into default or `--no-default-features` builds. |
