import { describe, expect, it, vi } from "vitest";
import { S3SearchClient, S3SearchHttpError } from "./client.ts";

describe("S3SearchClient", () => {
  it("supports PUT /v1/namespaces/{ns}, facets, text_fields, /queries, and Idempotency-Key", async () => {
    const calls: Array<{
      method: string;
      url: string;
      headers: Record<string, string>;
      body: unknown;
    }> = [];
    const mockFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const headers = Object.fromEntries(
        Object.entries((init?.headers ?? {}) as Record<string, string>).map(([k, v]) => [
          k.toLowerCase(),
          v,
        ]),
      );
      calls.push({
        method: init?.method ?? "GET",
        url: String(input),
        headers,
        body: init?.body ? JSON.parse(String(init.body)) : null,
      });
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const client = new S3SearchClient(
      "http://127.0.0.1:8081/",
      "s3s_live_token",
      mockFetch as unknown as typeof fetch,
      { sleep: async () => {} },
    );

    await client.createNamespace({
      namespace: "docs/main",
      vector: { dimension: 768, metric: "cosine" },
      non_filterable_metadata_keys: ["raw_payload"],
      text_enabled: true,
    });
    await client.hybridSearch({
      namespace: "docs/main",
      mode: "hybrid",
      vector: [0.5, 0.5],
      text_query: "wal checkpoint",
      text_fields: { title: 2.5, body: 1.0 },
      facets: ["category", "lang"],
      top_k: 5,
      consistency: "eventual",
      max_staleness_ms: 1500,
    });
    await client.queryBatch({
      namespace: "docs/main",
      consistency: "eventual",
      max_staleness_ms: 2000,
      queries: [
        { mode: "vector", vector: [1, 0], top_k: 3, facets: ["category"] },
        { mode: "lexical", text_query: "compaction", text_fields: { title: 2.0 }, top_k: 3 },
      ],
    });
    await client.remember(
      "docs/main",
      [{ id: "m1", text: "pinned rule", vector: [1, 0], agent_id: "a1", kind: "pinned" }],
      "idem-remember-001",
    );
    await client.supersede({
      namespace: "docs/main",
      target_id: "m1",
      replacement: { id: "m2", text: "updated rule", vector: [1, 0], agent_id: "a1" },
      idempotency_key: "idem-supersede-002",
    });

    expect(calls.map((c) => [c.method, c.url])).toEqual([
      ["PUT", "http://127.0.0.1:8081/v1/namespaces/docs%2Fmain"],
      ["POST", "http://127.0.0.1:8081/v1/namespaces/docs%2Fmain/query"],
      ["POST", "http://127.0.0.1:8081/v1/namespaces/docs%2Fmain/queries"],
      ["POST", "http://127.0.0.1:8081/v1/namespaces/docs%2Fmain/memories"],
      ["POST", "http://127.0.0.1:8081/v1/namespaces/docs%2Fmain/memories:supersede"],
    ]);

    expect(calls[0].body).toEqual({
      vector: { dimension: 768, metric: "cosine" },
      non_filterable_metadata_keys: ["raw_payload"],
      text_enabled: true,
    });
    expect(calls[1].body).toMatchObject({
      mode: "hybrid",
      text_fields: { title: 2.5, body: 1.0 },
      facets: ["category", "lang"],
      max_staleness_ms: 1500,
    });
    expect(calls[2].body).toMatchObject({
      consistency: "eventual",
      max_staleness_ms: 2000,
      queries: [
        { mode: "vector", vector: [1, 0], top_k: 3, facets: ["category"] },
        { mode: "lexical", text_query: "compaction", text_fields: { title: 2.0 }, top_k: 3 },
      ],
    });
    expect(calls[3].headers["idempotency-key"]).toBe("idem-remember-001");
    expect(calls[4].headers["idempotency-key"]).toBe("idem-supersede-002");
    expect((calls[4].body as Record<string, unknown>).idempotency_key).toBeUndefined();
    for (const call of calls) {
      expect(call.headers.authorization).toBe("Bearer s3s_live_token");
    }
  });

  it("applies bounded retries on 429 and 503 for idempotent or keyed requests", async () => {
    const delays: number[] = [];
    let attempt = 0;
    const mockFetch = vi.fn(async () => {
      attempt += 1;
      if (attempt === 1) {
        return new Response(JSON.stringify({ message: "Too many requests" }), {
          status: 429,
          headers: { "Retry-After": "0.1" },
        });
      }
      if (attempt === 2) {
        return new Response(JSON.stringify({ message: "Storage busy" }), { status: 503 });
      }
      return new Response(JSON.stringify({ hits: [] }), { status: 200 });
    });

    const client = new S3SearchClient(
      "http://127.0.0.1:8081",
      "s3s_live_token",
      mockFetch as unknown as typeof fetch,
      {
        maxRetries: 2,
        baseDelayMs: 25,
        maxDelayMs: 500,
        sleep: async (ms) => {
          delays.push(ms);
        },
      },
    );

    const out = await client.hybridSearch({ namespace: "demo", top_k: 3, vector: [1, 0] });
    expect(out).toEqual({ hits: [] });
    expect(mockFetch).toHaveBeenCalledTimes(3);
    expect(delays).toEqual([100, 50]);

    const exhaustedFetch = vi.fn(async () => {
      return new Response(JSON.stringify({ message: "Service unavailable" }), {
        status: 503,
        headers: {
          "x-amzn-errortype": "ServiceUnavailableException",
          "x-amzn-requestid": "req-503",
        },
      });
    });
    const keyedClient = new S3SearchClient(
      "http://127.0.0.1:8081",
      "s3s_live_token",
      exhaustedFetch as unknown as typeof fetch,
      { maxRetries: 2, baseDelayMs: 10, maxDelayMs: 50, sleep: async () => {} },
    );

    await expect(
      keyedClient.upsertDocuments(
        "demo",
        [{ key: "k1", vector: [1, 0] }],
        "idem-upsert-bounded",
      ),
    ).rejects.toMatchObject({
      name: "S3SearchHttpError",
      status: 503,
      code: "ServiceUnavailableException",
      requestId: "req-503",
    } satisfies Partial<S3SearchHttpError>);
    expect(exhaustedFetch).toHaveBeenCalledTimes(3);
  });

  it("does not retry client errors (401/413) or unkeyed non-idempotent POST mutations", async () => {
    const authFetch = vi.fn(async () => {
      return new Response(JSON.stringify({ message: "Missing bearer token" }), {
        status: 401,
        headers: {
          "WWW-Authenticate": "Bearer",
          "x-amzn-errortype": "UnauthorizedException",
        },
      });
    });
    const client = new S3SearchClient(
      "http://127.0.0.1:8081",
      undefined,
      authFetch as unknown as typeof fetch,
      { maxRetries: 3, sleep: async () => {} },
    );
    await expect(client.getNamespace("demo")).rejects.toMatchObject({ status: 401 });
    expect(authFetch).toHaveBeenCalledTimes(1);

    const unkeyedFetch = vi.fn(async () => {
      return new Response(JSON.stringify({ message: "Timeout / unavailable" }), { status: 503 });
    });
    const writeClient = new S3SearchClient(
      "http://127.0.0.1:8081",
      "s3s_live_token",
      unkeyedFetch as unknown as typeof fetch,
      { maxRetries: 3, sleep: async () => {} },
    );
    await expect(
      writeClient.remember("demo", [{ id: "m1", text: "x", vector: [1], agent_id: "a1" }]),
    ).rejects.toMatchObject({ status: 503 });
    expect(unkeyedFetch).toHaveBeenCalledTimes(1);
  });
});
