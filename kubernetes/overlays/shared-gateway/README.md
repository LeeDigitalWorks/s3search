# s3search Shared-Gateway Overlay

Composes [`kubernetes/single-worker`](../../single-worker/README.md) on clusters that already manage their own `GatewayClass`, `Gateway`, and `ClientTrafficPolicy`.

## What This Overlay Keeps vs. Drops

- **Keeps (`kubernetes/base/network.yaml` + `kubernetes/single-worker`):**
  `StatefulSet/s3search`, `ConfigMap/s3search-settings`, `ConfigMap/s3search-storage`, `Service/s3search`, `Service/s3search-headless`, `HTTPRoute/s3search` (including inbound/outbound header sanitization filters), `BackendTrafficPolicy/s3search`, and `NetworkPolicy/s3search-ingress`.
- **Drops (`kubernetes/base/gateway.yaml`):**
  `Gateway/s3search` and `ClientTrafficPolicy/s3search`, preventing duplicate Gateway or TLS-policy ownership.

## Customizing the Target Gateway

```sh
kubectl kustomize kubernetes/overlays/shared-gateway
```

If your cluster-owned `Gateway` uses a different name, namespace, or hostname than `s3search` / `search.example.invalid`, wrap this overlay in your environment kustomization and patch:

1. `HTTPRoute/s3search`: `/spec/parentRefs/0` (`name`, `namespace`, `sectionName`) and `/spec/hostnames`.
2. `NetworkPolicy/s3search-ingress`: `gateway.envoyproxy.io/owning-gateway-name` and `gateway.envoyproxy.io/owning-gateway-namespace` (plus `namespaceSelector` if your Envoy pods run outside `envoy-gateway-system`).
