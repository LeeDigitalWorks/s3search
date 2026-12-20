"""Structural and contract checks for docs/openapi/native-v1.yaml."""

from pathlib import Path
import unittest
import yaml


SPEC_PATH = Path(__file__).resolve().parent.parent / "docs" / "openapi" / "native-v1.yaml"


def collect_refs(node):
    if isinstance(node, dict):
        if "$ref" in node:
            yield node["$ref"]
        for value in node.values():
            yield from collect_refs(value)
    elif isinstance(node, list):
        for item in node:
            yield from collect_refs(item)


def resolve_pointer(doc, pointer):
    if not pointer.startswith("#/"):
        raise AssertionError(f"Unsupported non-local $ref: {pointer}")
    target = doc
    for part in pointer[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(target, dict) or key not in target:
            raise AssertionError(f"Broken $ref pointer: {pointer}")
        target = target[key]
    return target


class NativeOpenApiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))

    def test_openapi_version_and_security_schemes(self):
        self.assertEqual(self.spec.get("openapi"), "3.1.0")
        schemes = self.spec["components"]["securitySchemes"]
        self.assertIn("SigV4Auth", schemes)
        self.assertIn("BearerAuth", schemes)
        self.assertEqual(schemes["BearerAuth"].get("scheme"), "bearer")

    def test_all_local_refs_resolve(self):
        refs = list(collect_refs(self.spec))
        self.assertGreater(len(refs), 0)
        for ref in refs:
            resolve_pointer(self.spec, ref)

    def test_paths_and_methods_match_native_http_router(self):
        expected = {
            "/healthz": {"get"},
            "/livez": {"get"},
            "/readyz": {"get"},
            "/v1/namespaces": {"get"},
            "/v1/namespaces/{namespace}": {"put", "get", "delete"},
            "/v1/namespaces/{namespace}/hint_cache_warm": {"get"},
            "/v1/namespaces/{namespace}/freshness:publish": {"post"},
            "/v1/namespaces/{namespace}/documents": {"post"},
            "/v1/namespaces/{namespace}/documents:delete": {"post"},
            "/v1/namespaces/{namespace}/documents:fetch": {"post"},
            "/v1/namespaces/{namespace}/query": {"post"},
            "/v1/namespaces/{namespace}/queries": {"post"},
            "/v1/namespaces/{namespace}/memories": {"post"},
            "/v1/namespaces/{namespace}/memories:recall": {"post"},
            "/v1/namespaces/{namespace}/memories:supersede": {"post"},
            "/v1/namespaces/{namespace}/memories:fetch": {"post"},
            "/v1/namespaces/{namespace}/memories:delete": {"post"},
        }
        paths = self.spec["paths"]
        self.assertEqual(set(paths.keys()), set(expected.keys()))
        for path, methods in expected.items():
            present = {
                key
                for key in paths[path]
                if key in {"get", "put", "post", "delete", "patch", "options", "head"}
            }
            self.assertEqual(present, methods, f"method mismatch on {path}")
            for method in methods:
                op = paths[path][method]
                if path.startswith("/v1/"):
                    self.assertIn("401", op["responses"], f"missing 401 on {method} {path}")
                    if "requestBody" in op:
                        self.assertIn("413", op["responses"], f"missing 413 on {method} {path}")
                else:
                    self.assertEqual(op.get("security"), [], f"probe {path} must be unauthenticated")

        self.assertIn("503", paths["/readyz"]["get"]["responses"])
        unauth = self.spec["components"]["responses"]["UnauthorizedError"]
        self.assertIn("WWW-Authenticate", unauth["headers"])
        self.assertIn("PayloadTooLargeError", self.spec["components"]["responses"])
        self.assertIn("201", paths["/v1/namespaces/{namespace}"]["put"]["responses"])
        self.assertIn("501", paths["/v1/namespaces/{namespace}/query"]["post"]["responses"])
        self.assertIn("501", paths["/v1/namespaces/{namespace}/queries"]["post"]["responses"])
        self.assertIn("501", paths["/v1/namespaces/{namespace}/memories:recall"]["post"]["responses"])

        recall_props = self.spec["components"]["schemas"]["MemoryRecallResponse"]["properties"]
        for field in ("prefix_digest", "routing_affinity_key", "stable_prefix_memories", "dynamic_suffix_memories"):
            self.assertIn(field, recall_props)

    def test_query_and_batch_schemas_cover_v2_and_facet_fields(self):
        schemas = self.spec["components"]["schemas"]

        limits_meta = self.spec["info"]["x-s3search-native-api-limits"]
        self.assertEqual(
            set(limits_meta.keys()),
            {
                "max_query_batch",
                "default_list_namespaces_limit",
                "max_list_namespaces_limit",
                "max_facet_fields",
                "max_facet_buckets_per_field",
                "max_memory_upsert",
                "max_memory_text_bytes",
                "max_pinned_limit",
                "default_pinned_limit",
                "default_episodic_top_k",
                "default_eventual_max_staleness_ms",
            },
        )
        self.assertEqual(limits_meta["max_query_batch"]["env"], "S3SEARCH_NATIVE_MAX_QUERY_BATCH")
        self.assertEqual(
            limits_meta["default_eventual_max_staleness_ms"]["env"],
            "S3SEARCH_NATIVE_EVENTUAL_MAX_STALENESS_MS",
        )

        upsert_docs = schemas["UpsertDocumentsRequest"]["properties"]["documents"]
        self.assertEqual((upsert_docs["minItems"], upsert_docs["maxItems"]), (1, 500))

        list_params = {
            p["name"]: p["schema"] for p in self.spec["paths"]["/v1/namespaces"]["get"]["parameters"]
        }
        self.assertEqual((list_params["max_results"]["minimum"], list_params["max_results"]["maximum"]), (1, 500))

        query_props = schemas["QueryRequest"]["properties"]
        for field in (
            "mode",
            "vector",
            "text_query",
            "text_fields",
            "facets",
            "top_k",
            "filter",
            "fusion",
            "consistency",
            "max_staleness_ms",
            "include_vector",
            "include_metadata",
            "include_text",
        ):
            self.assertIn(field, query_props)
        self.assertEqual((query_props["top_k"]["minimum"], query_props["top_k"]["maximum"]), (1, 100))
        self.assertEqual(query_props["facets"]["maxItems"], 32)
        self.assertEqual(
            (query_props["text_fields"]["minProperties"], query_props["text_fields"]["maxProperties"]),
            (1, 16),
        )
        self.assertEqual(
            (query_props["max_staleness_ms"]["minimum"], query_props["max_staleness_ms"]["maximum"]),
            (100, 30000),
        )

        batch_queries = schemas["QueryBatchRequest"]["properties"]["queries"]
        self.assertEqual((batch_queries["minItems"], batch_queries["maxItems"]), (1, 64))
        self.assertIn("results", schemas["QueryBatchResponse"]["properties"])

        memory_input_text = schemas["MemoryInput"]["properties"]["text"]
        self.assertEqual((memory_input_text["minLength"], memory_input_text["maxLength"]), (1, 1048576))
        memories_upsert = schemas["UpsertMemoriesRequest"]["properties"]["memories"]
        self.assertEqual((memories_upsert["minItems"], memories_upsert["maxItems"]), (1, 500))
        pinned_limit = schemas["MemoryRecallRequest"]["properties"]["pinned_limit"]
        self.assertEqual((pinned_limit["minimum"], pinned_limit["maximum"]), (0, 256))

        hit_props = schemas["QueryHit"]["properties"]
        for field in ("score", "distance", "vector_score", "lexical_score", "vector_rank", "lexical_rank"):
            self.assertIn(field, hit_props)

        resp_props = schemas["QueryResponse"]["properties"]
        for field in ("consistency", "snapshot_age_ms", "hits", "facets"):
            self.assertIn(field, resp_props)
        self.assertEqual(resp_props["facets"]["additionalProperties"]["maxItems"], 256)
        self.assertEqual(set(schemas["FacetBucket"]["required"]), {"value", "count"})

        warm_op = self.spec["paths"]["/v1/namespaces/{namespace}/hint_cache_warm"]["get"]
        warm_200 = warm_op["responses"]["200"]
        self.assertIn("x-s3search-shard-hint", warm_200["headers"])
        self.assertIn("409", warm_op["responses"])
        self.assertIn("413", warm_op["responses"])
        warm_schema = schemas["CacheWarmHintResponse"]
        self.assertIs(warm_schema["additionalProperties"], False)
        self.assertEqual(
            set(warm_schema["required"]),
            {"namespace", "status", "shard_count", "shards_scheduled"},
        )
        self.assertEqual(
            schemas["CacheWarmStatus"]["enum"],
            ["accepted", "already_warm", "in_flight", "skipped"],
        )
        shard_cnt = warm_schema["properties"]["shard_count"]
        self.assertEqual((shard_cnt["minimum"], shard_cnt["maximum"]), (1, 4096))
        shards_sched = warm_schema["properties"]["shards_scheduled"]
        self.assertEqual((shards_sched["minimum"], shards_sched["maximum"]), (0, 32))


if __name__ == "__main__":
    unittest.main()
