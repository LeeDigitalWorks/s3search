#!/bin/sh
# Manage the local S3-compatible VersityGW POSIX dev backend.
set -eu
set -f

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd "$SCRIPT_DIR/.." && pwd)
COMPOSE_FILE="$REPO_ROOT/docker-compose.local-s3.yml"

BUCKET=${S3SEARCH_LOCAL_BUCKET:-synthetic}
ACCESS_KEY=${S3SEARCH_LOCAL_ACCESS_KEY_ID:-GK000000000000000000000001}
SECRET_KEY=${S3SEARCH_LOCAL_SECRET_ACCESS_KEY:-0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef}
ENDPOINT="http://127.0.0.1:4900"
REGION="us-east-1"

find_python() {
  if [ -n "${PYTHON:-}" ] && command -v "$PYTHON" >/dev/null 2>&1; then
    printf '%s\n' "$PYTHON"
    return 0
  fi
  for candidate in python3 python3.15 python3.14 python3.13 python3.12; do
    if command -v "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  printf 'local-s3: required executable not found: python3\n' >&2
  exit 1
}

wait_and_ensure_bucket() {
  py=$(find_python)
  "$py" - "$ENDPOINT" "$REGION" "$BUCKET" "$ACCESS_KEY" "$SECRET_KEY" <<'PY'
from datetime import datetime, timezone
import hashlib
import hmac
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

endpoint, region, bucket, access_key, secret_key = sys.argv[1:6]
parsed = urllib.parse.urlsplit(endpoint)
host_addr = parsed.hostname or "127.0.0.1"
port = parsed.port or 4900
host_header = parsed.netloc
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def signed_put_empty(rel_uri: str, ignore_statuses: tuple[int, ...] = ()) -> None:
    now = datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    canonical_uri = "/" + urllib.parse.quote(rel_uri.lstrip("/"), safe="/-_.~")
    canonical_headers = (
        f"host:{host_header}\n"
        f"x-amz-content-sha256:{EMPTY_SHA256}\n"
        f"x-amz-date:{amz_date}\n"
    )
    signed_headers = "host;x-amz-content-sha256;x-amz-date"
    canonical_request = "\n".join(
        [
            "PUT",
            canonical_uri,
            "",
            canonical_headers,
            signed_headers,
            EMPTY_SHA256,
        ]
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = sign(k_date, region)
    k_service = sign(k_region, "s3")
    k_signing = sign(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}{canonical_uri}",
        data=b"",
        method="PUT",
        headers={
            "Host": host_header,
            "x-amz-content-sha256": EMPTY_SHA256,
            "x-amz-date": amz_date,
            "Authorization": auth,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status not in (200, 204):
                raise RuntimeError(f"unexpected PUT {canonical_uri} HTTP status: {resp.status}")
    except urllib.error.HTTPError as err:
        if err.code in ignore_statuses:
            return
        body = err.read().decode("utf-8", errors="replace")
        if err.code < 500:
            raise SystemExit(f"local-s3: PUT {canonical_uri} failed with HTTP {err.code}: {body}")
        raise RuntimeError(f"transient HTTP {err.code}: {body}")


def ensure_bucket_and_readiness() -> None:
    signed_put_empty(bucket, ignore_statuses=(409,))
    signed_put_empty(f"{bucket}/health/ready")


deadline = time.monotonic() + 30.0
last_error = "timeout waiting for TCP 127.0.0.1:4900"
while time.monotonic() < deadline:
    try:
        with socket.create_connection((host_addr, port), timeout=1.0):
            pass
        ensure_bucket_and_readiness()
        sys.exit(0)
    except (OSError, urllib.error.URLError, RuntimeError) as err:
        last_error = str(err)
        time.sleep(0.5)

raise SystemExit(f"local-s3: backend failed to become ready within 30s: {last_error}")
PY
}

check_status() {
  py=$(find_python)
  docker compose -f "$COMPOSE_FILE" ps
  "$py" - "$ENDPOINT" <<'PY'
import socket
import sys
import urllib.parse

parsed = urllib.parse.urlsplit(sys.argv[1])
host_addr = parsed.hostname or "127.0.0.1"
port = parsed.port or 4900
try:
    with socket.create_connection((host_addr, port), timeout=2.0):
        print(f"local-s3: TCP {host_addr}:{port} is reachable")
except OSError as err:
    raise SystemExit(f"local-s3: TCP {host_addr}:{port} unreachable: {err}")
PY
}

print_env() {
  cat <<EOF
export S3SEARCH_ENDPOINT="$ENDPOINT"
export S3SEARCH_REGION="$REGION"
export S3SEARCH_BUCKET="$BUCKET"
export S3SEARCH_ACCESS_KEY_ID="$ACCESS_KEY"
export S3SEARCH_SECRET_ACCESS_KEY="$SECRET_KEY"
export S3SEARCH_LOCAL_HTTP=1
export S3SEARCH_VIRTUAL_HOSTED=0
EOF
}

print_verify_instructions() {
  cat <<EOF

Local S3 backend ready at $ENDPOINT (bucket=$BUCKET, region=$REGION).
Export these synthetic dev credentials:
$(print_env)

Verify If-Match / If-None-Match conditional CAS + bulk DeleteObjects via ObjectMetadata::verify_provider:
  1. Start s3search-api against this endpoint (startup runs ObjectMetadata::verify_provider automatically;
     see README.md for credential configuration).
  2. Or run the local S3 provider qualification suite:
     eval "\$(sh scripts/local-s3.sh env)"
     S3SEARCH_LOCAL_S3_TESTS=1 cargo test --locked --test local_s3_provider -- --ignored --nocapture
  3. Or verify conditional S3 client framing without Docker:
     cargo test --locked --lib object_runtime::tenant_storage::connection_tests -- --nocapture
EOF
}

usage() {
  printf 'usage: %s {up|down|status|env}\n' "$0" >&2
  exit 2
}

cmd=${1:-up}
case "$cmd" in
  up)
    if ! command -v docker >/dev/null 2>&1; then
      printf 'local-s3: required executable not found: docker\n' >&2
      exit 1
    fi
    docker compose -f "$COMPOSE_FILE" up -d
    wait_and_ensure_bucket
    print_verify_instructions
    ;;
  down)
    docker compose -f "$COMPOSE_FILE" down -v
    ;;
  status)
    check_status
    ;;
  env)
    print_env
    ;;
  *)
    usage
    ;;
esac
