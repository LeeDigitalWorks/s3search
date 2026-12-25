# AGENTS.md — Contributing & Reviewing `s3search`

Project guide for coding agents and human contributors working in the public Single-Node OSS `s3search` repository.

## Architecture & Workspace Layout

- **Core `#![forbid(unsafe_code)]` libraries (`crates/`):**
  - `s3v-proto`: canonical schemas, identities, mutations, WAL/checkpoint, slot-control contracts
  - `s3v-filter`: strict metadata filter validation, scalar equality, and pushdown matching
  - `s3v-format`: canonical/packed record page codecs, checkpoint manifests, object-key layouts
  - `s3v-objstore`: conditional CAS (`If-None-Match` / `If-Match`), bounded I/O admission, verified ciphertext disk cache, hedged immutable GETs
  - `s3v-index`: centroid training, packed routing/planning, SIMD-friendly distance kernels (`chunks_exact(8)`)
  - `s3v-query`: cut replay, exact scoring, protected snapshot cache, centroid/hybrid ANN execution
  - `s3v-commit`: slot metadata, sealed cuts, Root publication, recovery holds, verified retirements
  - `s3v-ingest`: durable WAL mutation workflow and idempotent preparation
  - `s3v-catalog`: object catalog reservations, pagination, and tenant/index metadata
- **Root binary & runtime (`src/`):** `s3search-api` (S3 Vectors API) and `s3search-native-api` (Native Hybrid + Agent Memory HTTP API), AES-256-GCM `EnvelopeCodec`, admission/quotas, observability pipeline, and lifecycle maintenance.
- **Profiles, K8s & Integrations:** [`config/profiles/`](config/profiles/), [`kubernetes/base/`](kubernetes/base/), [`kubernetes/single-worker/`](kubernetes/single-worker/), [`kubernetes/overlays/observability/`](kubernetes/overlays/observability/), [`kubernetes/overlays/shared-gateway/`](kubernetes/overlays/shared-gateway/), and [`integrations/s3search-mcp/`](integrations/s3search-mcp/).

## Invariants That Must Not Be Violated

1. **No `unsafe` in core crates:** Preserve `#![forbid(unsafe_code)]` across all 9 crates under `crates/`.
2. **Conditional CAS & fencing:** Never bypass `If-None-Match` / `If-Match` checks, writer epochs, or post-reconciliation verification on uncertain writes (`UnknownOutcome`). Never treat timeouts as guaranteed failure or success.
3. **V1 compatibility (`COMPATIBILITY.md`):** Keep readers able to decode existing V1 checkpoints/WAL/envelopes fail-closed; reject unknown future versions cleanly.
4. **Preserve SIMD/performance paths:** Keep contiguous slices and `chunks_exact(8)` hot loops in `s3v-index` intact when refactoring.
5. **Pure-vector build (`--no-default-features`):** Changes touching Tantivy lexical search (`lexical-search` feature) must build and pass tests cleanly with `--no-default-features --lib --bins`.
6. **Bounded resources & explicit error classes:** Bound buffers, channels, caches, and concurrency. Map local capacity/saturation to `429 TooManyRequestsException` (`outcome="capacity"`), never masquerading as a `503` object-storage outage.
7. **Secret hygiene:** Never commit real credentials, keys, bearer tokens, or private cluster hosts/buckets. Use synthetic inputs in all tests and fixtures.
8. **Adaptive operational policies over hardcoded magic numbers:** Route operational tuning (compaction debt/age triggers, maintenance concurrency and I/O budgets, retry backoff, multi-tenant admission/CPU fairness) through typed, hardware- or demand-derived policy (`src/resource_policy.rs`) and explicit configuration—never add workload-specific or fixed-tenant-count branches. Keep only wire/storage format identifiers, versioned compatibility boundaries (`COMPATIBILITY.md`), SIMD kernel widths, and hard allocation safety caps constant.

## Build, Lint & Test Commands

Standard local Rust + Docker Compose (VersityGW) workflow:

```sh
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo test --locked --workspace --no-default-features --lib --bins
```

Local S3-compatible provider tests (VersityGW):

```sh
sh scripts/local-s3.sh up
eval "$(sh scripts/local-s3.sh env)"
S3SEARCH_LOCAL_S3_TESTS=1 cargo test --locked --test local_s3_provider -- --ignored --nocapture
sh scripts/local-s3.sh down
```

OpenAPI, Kubernetes manifests, and MCP server checks:

```sh
uv run --with pyyaml python3 scripts/test_openapi_native_v1.py
kubectl kustomize kubernetes/single-worker > /dev/null
kubectl kustomize kubernetes/overlays/observability > /dev/null
kubectl kustomize kubernetes/overlays/shared-gateway > /dev/null
cd integrations/s3search-mcp && npm install && npm run typecheck && npm test
```

## Planning, Bug Fixes & Code Review Workflow

- **Before editing:** Read callers, crate contracts, and tests around the change; state the invariant being preserved or fixed. Keep changes scoped to small reviewable slices.
- **Bug fixes:** Write a deterministic failing regression test reproducing the invariant violation before fixing it. Never stabilize flaky concurrency tests with arbitrary `sleep()` calls; use barriers/channels or `tokio::time::pause()`.
- **Review checklist:** Check for hidden `tokio::task_local!` drops across spawns, unbounded channels, unchecked offsets/lengths before slicing, stale cache reads on error, and `--no-default-features` warnings.
- **Pull requests:** Follow [`CONTRIBUTING.md`](CONTRIBUTING.md) (`git commit -s` DCO sign-off) and verify formatting, `clippy -D warnings`, workspace tests, and `--no-default-features` before opening a PR.
