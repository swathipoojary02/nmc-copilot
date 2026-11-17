/**
 * Field-service MCP server (TypeScript).
 * A second MCP server so the agent works across MULTIPLE MCP servers:
 *   Python server -> telemetry / SNMP / Modbus / manuals
 *   This server   -> maintenance work orders (a CMMS / ServiceNow stand-in)
 *
 * Creating a ticket is a *write* action, so it is idempotent (idempotency key)
 * and only DRAFTS a ticket; a human submits it. No control of the UPS itself.
 */
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

type Priority = "P1" | "P2" | "P3";
interface WorkOrder {
  id: string;
  upsId: string;
  summary: string;
  priority: Priority;
  status: "draft" | "submitted";
  idempotencyKey: string;
  createdAt: string;
}

const orders = new Map<string, WorkOrder>();
const byKey = new Map<string, string>();

export function draftWorkOrder(upsId: string, summary: string, priority: Priority, idempotencyKey: string): WorkOrder {
  const existing = byKey.get(idempotencyKey);
  if (existing) return orders.get(existing)!; // retries from the agent never create duplicates
  const wo: WorkOrder = {
    id: `WO-${(orders.size + 1).toString().padStart(5, "0")}`,
    upsId, summary, priority, status: "draft", idempotencyKey,
    createdAt: new Date().toISOString(),
  };
  orders.set(wo.id, wo);
  byKey.set(idempotencyKey, wo.id);
  return wo;
}

const server = new McpServer({ name: "field-service", version: "1.0.0" });

server.tool(
  "draft_work_order",
  "Draft (not submit) a maintenance work order for a UPS. A human must review and submit it.",
  {
    ups_id: z.string().regex(/^UPS-[A-Z]{3}-\d{2}$/),
    summary: z.string().min(10).max(500),
    priority: z.enum(["P1", "P2", "P3"]),
    idempotency_key: z.string().min(8),
  },
  async ({ ups_id, summary, priority, idempotency_key }) => {
    const wo = draftWorkOrder(ups_id, summary, priority, idempotency_key);
    return { content: [{ type: "text", text: JSON.stringify(wo) }] };
  },
);

server.tool(
  "list_work_orders",
  "List work orders, optionally for one UPS.",
  { ups_id: z.string().optional() },
  async ({ ups_id }) => {
    const list = [...orders.values()].filter((o) => !ups_id || o.upsId === ups_id);
    return { content: [{ type: "text", text: JSON.stringify(list) }] };
  },
);

async function main(): Promise<void> {
  await server.connect(new StdioServerTransport());
  console.error("field-service MCP server running on stdio"); // stdout is reserved for JSON-RPC
}

if (process.argv[1]?.endsWith("server.js")) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
