# s3search Observability Overlay

Configures Prometheus scraping (`ServiceMonitor` + `PrometheusRule`), Grafana dashboards (`grafana-dashboard.json`), and configurable structured log/trace export (`ConfigMap/s3search-observability`).

## Environments

- **Single-Node OSS**: defaults to `S3SEARCH_OBSERVABILITY_LOG_SINK=stdout_json` with Prometheus `/metrics` enabled on port `9108`.
- **Managed Cloud / Enterprise Self-Hosted**: point `S3SEARCH_OBSERVABILITY_OPENSEARCH_URL` and/or `S3SEARCH_OBSERVABILITY_OTLP_ENDPOINT` to your internal HTTPS OpenSearch cluster or OpenTelemetry collector.

## Credentials

Never place bearer tokens or Basic auth credentials in `ConfigMap/s3search-observability` or `ServerConfig` JSON. Inject `S3SEARCH_OBSERVABILITY_AUTH_HEADER` via an opaque Kubernetes `Secret` (`secretKeyRef`).
