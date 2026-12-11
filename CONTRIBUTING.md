# Contributing

`s3search` is licensed under the [Apache License, Version 2.0](LICENSE). Contributions require a Developer Certificate of Origin (`Signed-off-by`) sign-off (`git commit -s`).

## Code Standards

- **No `unsafe` in core crates:** All `9` crates under [`crates/`](crates/) enforce `#![forbid(unsafe_code)]`.
- **Conditional CAS invariants:** Preserve `If-None-Match` / `If-Match` checks and writer fencing across metadata, slot, and checkpoint paths.
- **Pure-vector compatibility:** Code touching text search must continue to build cleanly with `--no-default-features`.
- **Backward data compatibility:** Keep readers capable of decoding existing V1 object formats per [`COMPATIBILITY.md`](COMPATIBILITY.md).

## Local Checks

External contributors develop and test using standard Rust tooling, Docker Compose (`docker-compose.local-s3.yml`), and the root [`Dockerfile`](Dockerfile); no custom remote build environment is required.

Start VersityGW (`v1.11.0+`) via Docker Compose for local S3 integration tests:

```sh
sh scripts/local-s3.sh up
eval "$(sh scripts/local-s3.sh env)"
```

Run formatting, compilation, lints, and tests:

```sh
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --workspace --no-default-features --lib --bins
S3SEARCH_LOCAL_S3_TESTS=1 cargo test --locked --test local_s3_provider -- --ignored --nocapture
sh scripts/local-s3.sh down
```

Before opening a pull request, run the OpenAPI, Kubernetes manifest, and MCP checks:

```sh
uv run --with pyyaml python3 scripts/test_openapi_native_v1.py
kubectl kustomize kubernetes/single-worker > /dev/null
kubectl kustomize kubernetes/overlays/observability > /dev/null
cd integrations/s3search-mcp && npm install && npm run typecheck && npm test
```
