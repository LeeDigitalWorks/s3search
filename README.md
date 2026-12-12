# s3search

**s3search** is a vector, full-text, and agent-memory search engine stored directly on S3-compatible object storage with no external database. Every mutation commits durably in one conditional round-trip (`If-None-Match: *`) into a fenced write-ahead log on object storage, while stateless readers hydrate immutable checkpoints into RAM and encrypted local NVMe caches.

All nine core libraries under [`crates/`](crates/) enforce `#![forbid(unsafe_code)]`.

Full guides, architecture notes, and benchmark methodology are published on the project documentation site.

## Key Capabilities

- **Single-Store Object Durability:** Direct-WAL slots, group commit coalescing (`2..=256`), conditional lifecycle roots, and fenced epoch handoff eliminate separate metadata stores or distributed consensus clusters.
- **Dual API Listeners:**
  - `s3search-api`: S3 Vectors compatible HTTP listener with SigV4 authentication.
  - `s3search-native-api`: Native Hybrid Search and Agent Memory HTTP API ([`docs/openapi/native-v1.yaml`](docs/openapi/native-v1.yaml)) with vector + BM25 RRF/linear fusion, metadata facets, prefix-stable memory recall, and atomic supersession.
- **Compact Filtered ANN & Hybrid Retrieval:** `Int8` and `OneBit` candidate compression (`dim <= 4096`), stage-2 `f64` reranking, per-cluster filter pruning, and WAL-tail replay overlay (`--no-default-features` compiles vector-only binaries without Tantivy).
- **Confidential Storage:** Per-tenant AES-256-GCM envelope encryption (`EnvelopeCodec`) with HKDF key derivation and scoped AAD, plus optional AWS KMS key wrapping (`--features kms`).

## Running a Single Node Locally

Start VersityGW (`versity/versitygw:v1.11.0`) for local S3-compatible storage,
create a mode-`0600` credentials file, and launch `s3search-native-api`:

```sh
# 1. Start local S3 storage (also creates the `synthetic` bucket) and export S3SEARCH_* env
sh scripts/local-s3.sh up
eval "$(sh scripts/local-s3.sh env)"

# 2. Write a mode-0600 credentials file (SigV4 + Bearer token for Native HTTP)
install -m 0600 /dev/null /tmp/s3search-creds.json
cat <<'EOF' > /tmp/s3search-creds.json
{"format_version":1,"credentials":[{"access_key":"SYNTHETICAPIKEY","secret_key":"synthetic-local-service-secret-only","tenant":"synthetic"}],"bearer_credentials":[{"id":"dev-bearer","token":"s3s_live_dev-bearer_synthetic-local-secret-0001","tenant":"synthetic"}]}
EOF

# 3. Launch s3search-native-api on loopback 127.0.0.1:8081 using the 2-vCPU profile
S3SEARCH_API_LISTEN=127.0.0.1:8081 \
S3SEARCH_API_LOCAL_HTTP=1 \
S3SEARCH_API_CREDENTIALS_FILE=/tmp/s3search-creds.json \
cargo run --locked --bin s3search-native-api -- --config config/profiles/small-2vcpu.json

# 4. Create a namespace (PUT + {"vector": ...} + Bearer or SigV4 auth)
curl -sS -X PUT http://127.0.0.1:8081/v1/namespaces/demo \
  -H 'Authorization: Bearer s3s_live_dev-bearer_synthetic-local-secret-0001' \
  -H 'Content-Type: application/json' \
  -d '{"vector":{"dimension":4,"metric":"cosine"}}'
```

Or build and run via the OSS [`Dockerfile`](Dockerfile) and [`docker-compose.yml`](docker-compose.yml) (mounting mode-`0600` credentials and encryption JSON files):

```sh
install -m 0600 /dev/null /tmp/s3search-enc.json
cat <<'EOF' > /tmp/s3search-enc.json
{"format_version":1,"provider":"self_managed","tenants":[{"tenant":"synthetic","current_key_id":"dev-v1","keys":[{"key_id":"dev-v1","key_hex":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}]}]}
EOF
export S3SEARCH_CREDENTIALS_FILE=/tmp/s3search-creds.json
export S3SEARCH_ENCRYPTION_FILE=/tmp/s3search-enc.json

docker build -t s3search:1.0.0 .
docker run --rm s3search:1.0.0 validate-config --config /etc/s3search/profiles/small-2vcpu.json
docker compose up -d
```

## Supported S3 Providers

`s3search` runs on any S3-compatible object store that enforces atomic conditional object creation (`If-None-Match: *`) and conditional updates (`If-Match`):

- **Supported backends:** AWS S3, DigitalOcean Spaces (`spaces_etags: true`), Cloudflare R2, Google Cloud Storage (S3 interop), MinIO, VersityGW (`v1.11.0+`), Ceph RGW, Tigris, and Backblaze B2.
- **Provider check:** Gateways that ignore conditional headers risk split-brain metadata writes and are rejected at startup. Run the live qualification test against a test bucket before deploying:

```sh
S3SEARCH_LOCAL_S3_TESTS=1 cargo test --locked --test local_s3_provider -- --ignored --nocapture
```

## Formal Models & Releases

- License: [Apache-2.0](LICENSE)
- Release notes & upgrade contracts: [`CHANGELOG.md`](CHANGELOG.md), [`COMPATIBILITY.md`](COMPATIBILITY.md)
- Layered configuration & tuning guide: [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)
- Public roadmap & extensibility: [`docs/ROADMAP.md`](docs/ROADMAP.md)
- Formal TLA+ state models: [`spec/tla/README.md`](spec/tla/README.md)
- MCP server adapter: [`integrations/s3search-mcp/README.md`](integrations/s3search-mcp/README.md)
- Security, contributing & dependency policy: [`SECURITY.md`](SECURITY.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`deny.toml`](deny.toml)
