# syntax=docker/dockerfile:1

FROM busybox:1.37.0-musl@sha256:5624bb6777cf469b1fb50ae3f981b15d2715ee2fffaf20b9998cfb7843726835 AS tools

FROM rust:1.97.0-bookworm AS builder
WORKDIR /build

ARG CARGO_NO_DEFAULT_FEATURES=0
ARG CARGO_FEATURES=""

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY src ./src
COPY config ./config

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/target \
    set -eu; \
    EXTRA_FLAGS=""; \
    if [ "${CARGO_NO_DEFAULT_FEATURES}" = "1" ]; then \
      EXTRA_FLAGS="${EXTRA_FLAGS} --no-default-features"; \
    fi; \
    if [ -n "${CARGO_FEATURES}" ]; then \
      EXTRA_FLAGS="${EXTRA_FLAGS} --features ${CARGO_FEATURES}"; \
    fi; \
    cargo build --locked --release \
      --bin s3search-api \
      --bin s3search-native-api \
      ${EXTRA_FLAGS}; \
    mkdir -p /out; \
    cp target/release/s3search-api target/release/s3search-native-api /out/

FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="s3search" \
      org.opencontainers.image.description="Single-node S3-native vector, hybrid search, and agent memory engine" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="1.0.0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 s3search \
    && useradd -u 10001 -g 10001 -d /nonexistent -s /usr/sbin/nologin -M s3search \
    && mkdir -p /cache /etc/s3search/profiles \
    && chown 10001:10001 /cache

COPY --from=tools /bin/busybox /bin/busybox
COPY --from=builder --chmod=0555 /out/s3search-api /usr/local/bin/s3search-api
COPY --from=builder --chmod=0555 /out/s3search-native-api /usr/local/bin/s3search-native-api
COPY config/profiles/*.json /etc/s3search/profiles/

EXPOSE 8081 9108
USER 10001:10001
STOPSIGNAL SIGINT
ENTRYPOINT ["/usr/local/bin/s3search-api"]
