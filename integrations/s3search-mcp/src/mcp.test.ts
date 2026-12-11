import { describe, expect, it, vi } from "vitest";
import { S3SearchClient } from "./client.ts";
import { handleMcpMessage } from "./mcp.ts";

describe("s3search-mcp dispatcher", () => {
  it("handles initialize and lists all 5 tools", async () => {
    const client = new S3SearchClient("http://127.0.0.1:8080");
    const initResp = await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 1,
      method: "initialize",
    });
    expect((initResp?.result as { serverInfo: { name: string } }).serverInfo.name).toBe(
      "s3search-mcp",
    );

    const listResp = await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/list",
    });
    const tools = (listResp?.result as { tools: Array<{ name: string }> }).tools;
    expect(tools.map((t) => t.name)).toEqual([
      "memory_remember",
      "memory_recall",
      "memory_supersede",
      "memory_delete",
      "hybrid_search",
    ]);
  });

  it("dispatches memory and hybrid search calls with Bearer auth", async () => {
    const calls: Array<{ url: string; auth?: string; body: unknown }> = [];
    const mockFetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      calls.push({
        url: String(input),
        auth: headers.Authorization,
        body: JSON.parse(String(init?.body ?? "{}")),
      });
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });
    const client = new S3SearchClient(
      "http://127.0.0.1:8080",
      "s3s_live_mcp_secret",
      mockFetch as unknown as typeof fetch,
    );

    await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: {
        name: "memory_remember",
        arguments: {
          namespace: "agent/demo",
          memories: [{ id: "m1", text: "hi", vector: [1, 0], agent_id: "a1" }],
        },
      },
    });
    await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: {
        name: "memory_recall",
        arguments: { namespace: "agent/demo", text_query: "hi", top_k: 5 },
      },
    });
    await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 5,
      method: "tools/call",
      params: {
        name: "memory_supersede",
        arguments: {
          namespace: "agent/demo",
          target_id: "m1",
          replacement: { id: "m2", text: "hi v2", vector: [1, 0], agent_id: "a1" },
        },
      },
    });
    await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 6,
      method: "tools/call",
      params: {
        name: "memory_delete",
        arguments: { namespace: "agent/demo", ids: ["m1"] },
      },
    });
    await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 7,
      method: "tools/call",
      params: {
        name: "hybrid_search",
        arguments: { namespace: "docs", mode: "hybrid", text_query: "wal", top_k: 3 },
      },
    });

    expect(calls.map((c) => c.url)).toEqual([
      "http://127.0.0.1:8080/v1/namespaces/agent%2Fdemo/memories",
      "http://127.0.0.1:8080/v1/namespaces/agent%2Fdemo/memories:recall",
      "http://127.0.0.1:8080/v1/namespaces/agent%2Fdemo/memories:supersede",
      "http://127.0.0.1:8080/v1/namespaces/agent%2Fdemo/memories:delete",
      "http://127.0.0.1:8080/v1/namespaces/docs/query",
    ]);
    for (const c of calls) {
      expect(c.auth).toBe("Bearer s3s_live_mcp_secret");
    }

    const unknownResp = await handleMcpMessage(client, {
      jsonrpc: "2.0",
      id: 8,
      method: "tools/call",
      params: { name: "nonexistent", arguments: {} },
    });
    expect(unknownResp?.error?.code).toBe(-32601);
  });
});
