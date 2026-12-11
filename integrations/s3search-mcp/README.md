# `s3search-mcp`

Model Context Protocol (MCP) stdio server connecting coding and desktop agents to a running `s3search-native-api` listener.

Exposes five tools:

- `memory_remember` (`POST /v1/namespaces/{ns}/memories`)
- `memory_recall` (`POST /v1/namespaces/{ns}/memories:recall`)
- `memory_supersede` (`POST /v1/namespaces/{ns}/memories:supersede`)
- `memory_delete` (`POST /v1/namespaces/{ns}/memories:delete`)
- `hybrid_search` (`POST /v1/namespaces/{ns}/query`)

The typed HTTP client ([`src/client.ts`](src/client.ts)) also exposes `createNamespace` (`PUT /v1/namespaces/{ns}`), `queryBatch` (`POST .../queries`), `facets`, `text_fields`, `Idempotency-Key` support, and bounded `429`/`503` retries.

## Usage (Node.js 22+)

```sh
cd integrations/s3search-mcp
npm install
S3SEARCH_URL=http://127.0.0.1:8081 S3SEARCH_BEARER_TOKEN=<optional-key> npm start
```

Verify types and unit tests:

```sh
npm run typecheck
npm test
```
