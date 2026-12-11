#!/bin/sh
# One-command local OSS synthetic vector + hybrid latency benchmark against VersityGW.
set -eu
set -f

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd "$SCRIPT_DIR/.." && pwd)

PROFILE=${S3SEARCH_BENCH_PROFILE:-"$REPO_ROOT/config/profiles/small-2vcpu.json"}
PORT=${S3SEARCH_BENCH_PORT:-18081}
METRICS_PORT=${S3SEARCH_BENCH_METRICS_PORT:-19108}
DOCS=${S3SEARCH_BENCH_DOCS:-500}
DIM=${S3SEARCH_BENCH_DIM:-128}
QUERIES=${S3SEARCH_BENCH_QUERIES:-100}
BATCH_SIZE=${S3SEARCH_BENCH_BATCH_SIZE:-100}
BEARER_TOKEN="s3s_live_bench-bearer_synthetic-local-secret-0001"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  cat <<'EOF'
Usage: sh scripts/bench_local.sh

Environment knobs:
  S3SEARCH_BENCH_PROFILE      Config profile path (default: config/profiles/small-2vcpu.json)
  S3SEARCH_BENCH_PORT         Native API loopback port (default: 18081)
  S3SEARCH_BENCH_METRICS_PORT Loopback metrics/probe port (default: 19108)
  S3SEARCH_BENCH_DOCS         Synthetic documents to index (default: 500)
  S3SEARCH_BENCH_DIM          Vector dimension (default: 128)
  S3SEARCH_BENCH_QUERIES      Measured queries per mode (default: 100)
  S3SEARCH_BENCH_URL          Target already-running s3search-native-api URL (skips local server launch)
  S3SEARCH_BENCH_BIN          Prebuilt s3search-native-api binary path
  S3SEARCH_BENCH_SKIP_S3=1    Do not invoke scripts/local-s3.sh up
  S3SEARCH_BENCH_STOP_S3=1    Tear down local VersityGW on exit
EOF
  exit 0
fi

find_python() {
  if [ -n "${PYTHON:-}" ] && command -v "$PYTHON" >/dev/null 2>&1; then
    printf '%s\n' "$PYTHON"
    return 0
  fi
  for candidate in python3.15 python3.14 python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  printf 'bench_local: python3 not found\n' >&2
  exit 1
}

PY=$(find_python)
TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/s3search-bench.XXXXXX")
SERVER_PID=""

cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
  if [ "${S3SEARCH_BENCH_STOP_S3:-0}" = "1" ] && [ "${S3SEARCH_BENCH_SKIP_S3:-0}" != "1" ]; then
    sh "$SCRIPT_DIR/local-s3.sh" down >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

if [ -n "${S3SEARCH_BENCH_URL:-}" ]; then
  TARGET_URL=${S3SEARCH_BENCH_URL%/}
else
  if [ "${S3SEARCH_BENCH_SKIP_S3:-0}" != "1" ]; then
    sh "$SCRIPT_DIR/local-s3.sh" up
    eval "$(sh "$SCRIPT_DIR/local-s3.sh" env)"
  fi

  CREDS_FILE="$TMP_DIR/credentials.json"
  install -m 0600 /dev/null "$CREDS_FILE"
  printf '{"format_version":1,"credentials":[{"access_key":"SYNTHETICAPIKEY","secret_key":"synthetic-local-service-secret-only","tenant":"synthetic"}],"bearer_credentials":[{"id":"bench-bearer","token":"%s","tenant":"synthetic"}]}\n' \
    "$BEARER_TOKEN" >"$CREDS_FILE"

  ENC_FILE="$TMP_DIR/encryption.json"
  install -m 0600 /dev/null "$ENC_FILE"
  "$PY" - "$ENC_FILE" <<'PY'
import json, secrets, sys
payload = {
    "format_version": 1,
    "provider": "self_managed",
    "tenants": [
        {
            "tenant": "synthetic",
            "current_key_id": "bench-v1",
            "keys": [{"key_id": "bench-v1", "key_hex": secrets.token_hex(32)}],
        }
    ],
}
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write(json.dumps(payload) + "\n")
PY

  DISK_CACHE_DIR="$TMP_DIR/cache"
  mkdir -p "$DISK_CACHE_DIR"
  SERVER_LOG="$TMP_DIR/s3search-native-api.log"
  TARGET_URL="http://127.0.0.1:$PORT"

  export S3SEARCH_API_LISTEN="127.0.0.1:$PORT"
  export S3SEARCH_METRICS_LISTEN="127.0.0.1:$METRICS_PORT"
  export S3SEARCH_API_LOCAL_HTTP=1
  export S3SEARCH_API_CREDENTIALS_FILE="$CREDS_FILE"
  export S3SEARCH_ENCRYPTION_CONFIG_FILE="$ENC_FILE"
  export S3SEARCH_CHECKPOINT_DISK_CACHE_DIR="$DISK_CACHE_DIR"

  if [ -n "${S3SEARCH_BENCH_BIN:-}" ]; then
    "$S3SEARCH_BENCH_BIN" --config "$PROFILE" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
  else
    if ! command -v cargo >/dev/null 2>&1; then
      printf 'bench_local: cargo not found and S3SEARCH_BENCH_BIN unset\n' >&2
      exit 1
    fi
    (cd "$REPO_ROOT" && cargo build --release --locked --bin s3search-native-api)
    "$REPO_ROOT/target/release/s3search-native-api" --config "$PROFILE" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
  fi

  READY_URL="http://127.0.0.1:$METRICS_PORT/readyz"
  if ! "$PY" - "$READY_URL" "$SERVER_PID" <<'PY'
import sys, time, urllib.error, urllib.request
url, pid = sys.argv[1], int(sys.argv[2])
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            if resp.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.25)
sys.stderr.write("bench_local: server failed to become ready within 60s\n")
sys.exit(1)
PY
  then
    cat "$SERVER_LOG" >&2 || true
    exit 1
  fi
fi

"$PY" - "$TARGET_URL" "$BEARER_TOKEN" "$DOCS" "$DIM" "$QUERIES" "$BATCH_SIZE" <<'PY'
import json
import math
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

base_url, token, docs_raw, dim_raw, queries_raw, batch_raw = sys.argv[1:7]
num_docs = int(docs_raw)
dim = int(dim_raw)
num_queries = int(queries_raw)
batch_size = int(batch_raw)
namespace = f"bench-{int(time.time())}"
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json",
}

def request_json(method: str, path: str, body=None, extra_headers=None):
    hdrs = dict(headers)
    if extra_headers:
        hdrs.update(extra_headers)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(f"{base_url}{path}", data=data, method=method, headers=hdrs)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        raw = resp.read().decode("utf-8")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, (json.loads(raw) if raw else {}), dt_ms

def make_vec(rng: random.Random):
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [round(x / norm, 6) for x in v]

def pct(values, p):
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]

rng = random.Random(42)
ns_desc_status, ns_desc, _ = request_json(
    "PUT",
    f"/v1/namespaces/{namespace}",
    {"vector": {"dimension": dim, "metric": "cosine"}, "text_enabled": True},
)
assert ns_desc_status in (200, 201), f"createNamespace failed: {ns_desc_status}"
lexical_enabled = bool(ns_desc.get("lexical_search_enabled", True))

ingest_t0 = time.perf_counter()
for start in range(0, num_docs, batch_size):
    end = min(num_docs, start + batch_size)
    docs = [
        {
            "key": f"doc-{i:06d}",
            "vector": make_vec(rng),
            "metadata": {"category": f"c{i % 4}", "rank": i},
            "text": f"synthetic object-store wal checkpoint benchmark item {i} category c{i % 4}",
        }
        for i in range(start, end)
    ]
    request_json(
        "POST",
        f"/v1/namespaces/{namespace}/documents",
        {"documents": docs},
        extra_headers={"Idempotency-Key": f"bench-ingest-{namespace}-{start}"},
    )
ingest_s = time.perf_counter() - ingest_t0

probe_vecs = [make_vec(rng) for _ in range(num_queries)]
for i in range(min(5, num_queries)):
    request_json(
        "POST",
        f"/v1/namespaces/{namespace}/query",
        {"mode": "vector", "vector": probe_vecs[i], "top_k": 10, "consistency": "strong"},
    )

def run_queries(label: str, payload_fn):
    lats = []
    for i in range(num_queries):
        _, _, dt_ms = request_json("POST", f"/v1/namespaces/{namespace}/query", payload_fn(i))
        lats.append(dt_ms)
    return {
        "mode": label,
        "count": len(lats),
        "p50_ms": round(statistics.median(lats), 3),
        "p95_ms": round(pct(lats, 95), 3),
        "p99_ms": round(pct(lats, 99), 3),
    }

modes = [
    run_queries(
        "vector_strong",
        lambda i: {"mode": "vector", "vector": probe_vecs[i], "top_k": 10, "consistency": "strong"},
    ),
    run_queries(
        "vector_eventual",
        lambda i: {"mode": "vector", "vector": probe_vecs[i], "top_k": 10, "consistency": "eventual"},
    ),
]
if lexical_enabled:
    modes.append(
        run_queries(
            "hybrid_strong",
            lambda i: {
                "mode": "hybrid",
                "vector": probe_vecs[i],
                "text_query": "wal checkpoint",
                "facets": ["category"],
                "top_k": 10,
                "consistency": "strong",
            },
        )
    )

try:
    request_json("DELETE", f"/v1/namespaces/{namespace}")
except Exception as err:
    print(
        f"bench_local: warning: failed to delete benchmark namespace '{namespace}': {err}",
        file=sys.stderr,
    )

summary = {
    "namespace": namespace,
    "docs": num_docs,
    "dim": dim,
    "ingest_seconds": round(ingest_s, 3),
    "ingest_docs_per_sec": round(num_docs / max(ingest_s, 1e-6), 1),
    "lexical_search_enabled": lexical_enabled,
    "results": modes,
}
print(json.dumps(summary, indent=2))
PY
