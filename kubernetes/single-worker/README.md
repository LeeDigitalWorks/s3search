# Dynamic tenant directory overlay

This overlay runs the one-replica StatefulSet in `s3search-directory`.
Set the authorized directory bucket in `storage.env` and pin a release image
and digest in `kustomization.yaml` before applying the overlay. Set
`S3SEARCH_NAMESPACE` and `S3SEARCH_TENANT_DIRECTORY_PREFIX` for the intended
directory. The control bucket must contain the readiness object configured in
`S3SEARCH_READINESS_OBJECT`.

The namespace requires the existing backend Secret and two independently
managed, whole Secret projections. Mount the Secrets read-only with
`defaultMode: 0440` and a pod group matching the volume group.

| Secret | Expected keys |
| --- | --- |
| `s3search-backend` | `access-key-id` and `secret-access-key`, scoped to the directory bucket and approved tenant buckets |
| `s3search-tenant-signing` | `<tenant>.<name>.<version>` for each signing secret referenced by a credential record |
| `s3search-tenant-keys` | `<tenant>.json`, an exact single-tenant `self_managed` or supported `aws_kms` key profile containing active and retained key versions |

The overlay inherits the base Services, Gateway API `HTTPRoute`,
`BackendTrafficPolicy`, `NetworkPolicy`, and Pod resource requests from
`kubernetes/base/network.yaml`, together with the `Gateway` and
`ClientTrafficPolicy` split into `kubernetes/base/gateway.yaml`. Clusters that
already manage a shared `Gateway` / `GatewayClass` can apply
`kubernetes/overlays/shared-gateway` instead to omit the base `Gateway` and
`ClientTrafficPolicy` without forking manifests; see
[`docs/CONFIGURATION.md`](../../docs/CONFIGURATION.md) for TLS and server
configuration options.
