export interface VectorSchemaInput {
  dimension: number;
  metric: "cosine" | "euclidean";
}

export interface CreateNamespaceInput {
  namespace: string;
  vector: VectorSchemaInput;
  non_filterable_metadata_keys?: string[];
  text_enabled?: boolean;
}

export interface DocumentInput {
  key: string;
  vector: number[];
  metadata?: Record<string, unknown>;
  text?: string | null;
}

export type FusionStrategy =
  | { type: "rrf"; k?: number }
  | { type: "linear"; alpha: number };

export interface MemoryInput {
  id: string;
  kind?: "pinned" | "episodic";
  text: string;
  vector: number[];
  agent_id: string;
  user_id?: string;
  session_id?: string;
  created_at_ms?: number;
  valid_at_ms?: number;
  expires_at_ms?: number;
  importance?: number;
  metadata?: Record<string, unknown>;
}

export interface RecallMemoriesInput {
  namespace: string;
  agent_id?: string;
  user_id?: string;
  session_id?: string;
  mode?: "vector" | "lexical" | "hybrid";
  query_vector?: number[];
  text_query?: string;
  text_fields?: Record<string, number>;
  top_k?: number;
  pinned_limit?: number;
  as_of_ms?: number;
  half_life_ms?: number;
  filter?: Record<string, unknown>;
  fusion?: FusionStrategy;
  consistency?: "strong" | "eventual";
  max_staleness_ms?: number;
  include_vector?: boolean;
  include_metadata?: boolean;
}

export interface SupersedeMemoryInput {
  namespace: string;
  target_id: string;
  replacement: MemoryInput;
  invalidated_at_ms?: number;
  idempotency_key?: string;
}

export interface HybridSearchInput {
  namespace: string;
  mode?: "vector" | "lexical" | "hybrid";
  vector?: number[];
  text_query?: string;
  text_fields?: Record<string, number>;
  facets?: string[];
  top_k: number;
  filter?: Record<string, unknown>;
  fusion?: FusionStrategy;
  consistency?: "strong" | "eventual";
  max_staleness_ms?: number;
  include_vector?: boolean;
  include_metadata?: boolean;
  include_text?: boolean;
}

export type QueryBatchItem = Omit<
  HybridSearchInput,
  "namespace" | "consistency" | "max_staleness_ms"
>;

export interface QueryBatchInput {
  namespace: string;
  consistency?: "strong" | "eventual";
  max_staleness_ms?: number;
  queries: QueryBatchItem[];
}

export interface S3SearchClientOptions {
  /** Maximum transient retry attempts on HTTP 429/503 (default 2, clamped to 0..=10). */
  maxRetries?: number;
  /** Initial exponential backoff delay in ms (default 50). */
  baseDelayMs?: number;
  /** Maximum per-attempt retry delay in ms (default 1000). */
  maxDelayMs?: number;
  /** Optional sleep hook for deterministic tests. */
  sleep?: (ms: number) => Promise<void>;
}

export class S3SearchHttpError extends Error {
  readonly status: number;
  readonly code?: string;
  readonly requestId?: string;

  constructor(
    message: string,
    status: number,
    code?: string,
    requestId?: string,
  ) {
    super(message);
    this.name = "S3SearchHttpError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

const DEFAULT_SLEEP = (ms: number): Promise<void> =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

function clampRetries(value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value)) return 2;
  return Math.max(0, Math.min(10, Math.trunc(value)));
}

function parseRetryDelayMs(
  retryAfterHeader: string | null,
  attempt: number,
  baseDelayMs: number,
  maxDelayMs: number,
): number {
  if (retryAfterHeader) {
    const seconds = Number(retryAfterHeader.trim());
    if (Number.isFinite(seconds) && seconds >= 0) {
      return Math.min(maxDelayMs, Math.round(seconds * 1000));
    }
  }
  const exp = baseDelayMs * 2 ** attempt;
  return Math.min(maxDelayMs, Math.max(0, Math.round(exp)));
}

export class S3SearchClient {
  private readonly baseUrl: string;
  private readonly bearerToken?: string;
  private readonly fetchImpl: typeof fetch;
  private readonly maxRetries: number;
  private readonly baseDelayMs: number;
  private readonly maxDelayMs: number;
  private readonly sleepImpl: (ms: number) => Promise<void>;

  constructor(
    baseUrl: string,
    bearerToken?: string,
    fetchImpl: typeof fetch = fetch,
    options: S3SearchClientOptions = {},
  ) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.bearerToken = bearerToken;
    this.fetchImpl = fetchImpl;
    this.maxRetries = clampRetries(options.maxRetries);
    this.baseDelayMs = Math.max(0, options.baseDelayMs ?? 50);
    this.maxDelayMs = Math.max(this.baseDelayMs, options.maxDelayMs ?? 1000);
    this.sleepImpl = options.sleep ?? DEFAULT_SLEEP;
  }

  private async requestJson<T>(
    method: "GET" | "PUT" | "POST" | "DELETE",
    path: string,
    body?: unknown,
    opts?: { idempotencyKey?: string; retryable?: boolean },
  ): Promise<T> {
    const headers: Record<string, string> = {};
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (this.bearerToken) {
      headers.Authorization = `Bearer ${this.bearerToken}`;
    }
    if (opts?.idempotencyKey) {
      headers["Idempotency-Key"] = opts.idempotencyKey;
    }

    const url = `${this.baseUrl}${path}`;
    const payload = body !== undefined ? JSON.stringify(body) : undefined;
    const retryable = Boolean(opts?.retryable);

    for (let attempt = 0; ; attempt += 1) {
      const res = await this.fetchImpl(url, {
        method,
        headers,
        body: payload,
      });
      const text = await res.text();
      let parsed: Record<string, unknown> | null = null;
      if (text) {
        try {
          parsed = JSON.parse(text) as Record<string, unknown>;
        } catch {
          parsed = null;
        }
      }

      if (res.ok) {
        return parsed as T;
      }

      const isTransientStatus = res.status === 429 || res.status === 503;
      if (retryable && isTransientStatus && attempt < this.maxRetries) {
        const delayMs = parseRetryDelayMs(
          res.headers.get("retry-after"),
          attempt,
          this.baseDelayMs,
          this.maxDelayMs,
        );
        if (delayMs > 0) {
          await this.sleepImpl(delayMs);
        }
        continue;
      }

      const msg =
        typeof parsed?.message === "string"
          ? parsed.message
          : typeof parsed?.error === "string"
            ? parsed.error
            : `HTTP ${res.status}`;
      throw new S3SearchHttpError(
        msg,
        res.status,
        res.headers.get("x-amzn-errortype") ?? undefined,
        res.headers.get("x-amzn-requestid") ?? undefined,
      );
    }
  }

  createNamespace(input: CreateNamespaceInput): Promise<unknown> {
    const { namespace, ...body } = input;
    return this.requestJson(
      "PUT",
      `/v1/namespaces/${encodeURIComponent(namespace)}`,
      body,
      { retryable: true },
    );
  }

  getNamespace(namespace: string): Promise<unknown> {
    return this.requestJson(
      "GET",
      `/v1/namespaces/${encodeURIComponent(namespace)}`,
      undefined,
      { retryable: true },
    );
  }

  upsertDocuments(
    namespace: string,
    documents: DocumentInput[],
    idempotencyKey?: string,
  ): Promise<unknown> {
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/documents`,
      { documents },
      { idempotencyKey, retryable: Boolean(idempotencyKey) },
    );
  }

  deleteDocuments(
    namespace: string,
    keys: string[],
    idempotencyKey?: string,
  ): Promise<unknown> {
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/documents:delete`,
      { keys },
      { idempotencyKey, retryable: Boolean(idempotencyKey) },
    );
  }

  remember(
    namespace: string,
    memories: MemoryInput[],
    idempotencyKey?: string,
  ): Promise<unknown> {
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/memories`,
      { memories },
      { idempotencyKey, retryable: Boolean(idempotencyKey) },
    );
  }

  recall(input: RecallMemoriesInput): Promise<unknown> {
    const { namespace, ...body } = input;
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/memories:recall`,
      body,
      { retryable: true },
    );
  }

  supersede(input: SupersedeMemoryInput): Promise<unknown> {
    const { namespace, idempotency_key: idempotencyKey, ...body } = input;
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/memories:supersede`,
      body,
      { idempotencyKey, retryable: Boolean(idempotencyKey) },
    );
  }

  deleteMemories(
    namespace: string,
    ids: string[],
    idempotencyKey?: string,
  ): Promise<unknown> {
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/memories:delete`,
      { ids },
      { idempotencyKey, retryable: Boolean(idempotencyKey) },
    );
  }

  hybridSearch(input: HybridSearchInput): Promise<unknown> {
    const { namespace, ...body } = input;
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/query`,
      body,
      { retryable: true },
    );
  }

  queryBatch(input: QueryBatchInput): Promise<unknown> {
    const { namespace, ...body } = input;
    return this.requestJson(
      "POST",
      `/v1/namespaces/${encodeURIComponent(namespace)}/queries`,
      body,
      { retryable: true },
    );
  }
}
