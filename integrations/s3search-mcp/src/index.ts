#!/usr/bin/env node
import readline from "node:readline";
import { S3SearchClient } from "./client.ts";
import { handleMcpMessage, type JsonRpcRequest } from "./mcp.ts";

const baseUrl = process.env.S3SEARCH_URL ?? "http://127.0.0.1:8080";
const bearerToken = process.env.S3SEARCH_BEARER_TOKEN;
const client = new S3SearchClient(baseUrl, bearerToken);

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const req = JSON.parse(trimmed) as JsonRpcRequest;
    const resp = await handleMcpMessage(client, req);
    if (resp) {
      process.stdout.write(`${JSON.stringify(resp)}\n`);
    }
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: (err as Error).message },
      })}\n`,
    );
  }
});
