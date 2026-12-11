import {
  type HybridSearchInput,
  type MemoryInput,
  type RecallMemoriesInput,
  type SupersedeMemoryInput,
  S3SearchClient,
} from "./client.ts";

export interface JsonRpcRequest {
  jsonrpc: string;
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: string | number | null;
  result?: unknown;
  error?: { code: number; message: string };
}

export const MCP_TOOLS = [
  {
    name: "memory_remember",
    description: "Store pinned or episodic memories inside an s3search namespace.",
    inputSchema: {
      type: "object",
      required: ["namespace", "memories"],
      properties: {
        namespace: { type: "string" },
        memories: { type: "array", items: { type: "object" } },
        idempotency_key: { type: "string" },
      },
    },
  },
  {
    name: "memory_recall",
    description:
      "Recall KV-prefix-stable pinned memories and temporally filtered episodic memories.",
    inputSchema: {
      type: "object",
      required: ["namespace"],
      properties: {
        namespace: { type: "string" },
        agent_id: { type: "string" },
        user_id: { type: "string" },
        session_id: { type: "string" },
        mode: { type: "string", enum: ["vector", "lexical", "hybrid"] },
        query_vector: { type: "array", items: { type: "number" } },
        text_query: { type: "string" },
        text_fields: { type: "object", additionalProperties: { type: "number" } },
        top_k: { type: "integer" },
        pinned_limit: { type: "integer" },
        as_of_ms: { type: "integer" },
        half_life_ms: { type: "number" },
        filter: { type: "object" },
        fusion: { type: "object" },
        consistency: { type: "string", enum: ["strong", "eventual"] },
        max_staleness_ms: { type: "integer" },
        include_vector: { type: "boolean" },
        include_metadata: { type: "boolean" },
      },
    },
  },
  {
    name: "memory_supersede",
    description: "Atomically mark a target memory superseded and write its replacement.",
    inputSchema: {
      type: "object",
      required: ["namespace", "target_id", "replacement"],
      properties: {
        namespace: { type: "string" },
        target_id: { type: "string" },
        replacement: { type: "object" },
        invalidated_at_ms: { type: "integer" },
        idempotency_key: { type: "string" },
      },
    },
  },
  {
    name: "memory_delete",
    description: "Delete one or more memory IDs from an s3search namespace.",
    inputSchema: {
      type: "object",
      required: ["namespace", "ids"],
      properties: {
        namespace: { type: "string" },
        ids: { type: "array", items: { type: "string" } },
        idempotency_key: { type: "string" },
      },
    },
  },
  {
    name: "hybrid_search",
    description: "Run vector, BM25 lexical, or hybrid fusion search against an s3search namespace.",
    inputSchema: {
      type: "object",
      required: ["namespace", "top_k"],
      properties: {
        namespace: { type: "string" },
        mode: { type: "string", enum: ["vector", "lexical", "hybrid"] },
        vector: { type: "array", items: { type: "number" } },
        text_query: { type: "string" },
        text_fields: { type: "object", additionalProperties: { type: "number" } },
        facets: { type: "array", items: { type: "string" } },
        top_k: { type: "integer" },
        filter: { type: "object" },
        fusion: { type: "object" },
        consistency: { type: "string", enum: ["strong", "eventual"] },
        max_staleness_ms: { type: "integer" },
        include_metadata: { type: "boolean" },
        include_text: { type: "boolean" },
      },
    },
  },
] as const;

export async function handleMcpMessage(
  client: S3SearchClient,
  req: JsonRpcRequest,
): Promise<JsonRpcResponse | null> {
  if (req.method === "notifications/initialized" || req.id === undefined) {
    return null;
  }
  const id = req.id ?? null;

  if (req.method === "initialize") {
    return {
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "s3search-mcp", version: "1.0.0" },
      },
    };
  }

  if (req.method === "tools/list") {
    return {
      jsonrpc: "2.0",
      id,
      result: { tools: MCP_TOOLS },
    };
  }

  if (req.method === "tools/call") {
    const toolName = req.params?.name;
    const args = (req.params?.arguments ?? {}) as Record<string, unknown>;
    if (typeof toolName !== "string") {
      return { jsonrpc: "2.0", id, error: { code: -32602, message: "missing tool name" } };
    }
    try {
      let data: unknown;
      switch (toolName) {
        case "memory_remember": {
          const ns = requireString(args.namespace, "namespace");
          if (!Array.isArray(args.memories)) throw new Error("memories array required");
          const key = optionalString(args.idempotency_key);
          data = await client.remember(ns, args.memories as MemoryInput[], key);
          break;
        }
        case "memory_recall": {
          requireString(args.namespace, "namespace");
          data = await client.recall(args as unknown as RecallMemoriesInput);
          break;
        }
        case "memory_supersede": {
          requireString(args.namespace, "namespace");
          requireString(args.target_id, "target_id");
          data = await client.supersede(args as unknown as SupersedeMemoryInput);
          break;
        }
        case "memory_delete": {
          const ns = requireString(args.namespace, "namespace");
          if (!Array.isArray(args.ids)) throw new Error("ids array required");
          const key = optionalString(args.idempotency_key);
          data = await client.deleteMemories(ns, args.ids as string[], key);
          break;
        }
        case "hybrid_search": {
          requireString(args.namespace, "namespace");
          if (typeof args.top_k !== "number") throw new Error("top_k integer required");
          data = await client.hybridSearch(args as unknown as HybridSearchInput);
          break;
        }
        default:
          return {
            jsonrpc: "2.0",
            id,
            error: { code: -32601, message: `unknown tool: ${toolName}` },
          };
      }
      return {
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify(data) }],
        },
      };
    } catch (err) {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          isError: true,
          content: [{ type: "text", text: (err as Error).message }],
        },
      };
    }
  }

  return {
    jsonrpc: "2.0",
    id,
    error: { code: -32601, message: `method not found: ${req.method}` },
  };
}

function requireString(val: unknown, name: string): string {
  if (typeof val !== "string" || !val.trim()) {
    throw new Error(`${name} string required`);
  }
  return val;
}

function optionalString(val: unknown): string | undefined {
  return typeof val === "string" && val.trim() ? val : undefined;
}
