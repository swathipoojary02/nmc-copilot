/**
 * MCP client (TypeScript): connects to the Python UPS MCP server over stdio,
 * performs the initialize handshake, lists tools and calls one.
 *
 *   npm run build && node dist/client.js UPS-ATL-01
 */
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

async function main(): Promise<void> {
  const upsId = process.argv[2] ?? "UPS-ATL-01";
  const transport = new StdioClientTransport({
    command: "python",
    args: ["-m", "mcp_server.server"],
    cwd: "..",
  });
  const client = new Client({ name: "ups-ts-client", version: "1.0.0" });
  await client.connect(transport);

  const { tools } = await client.listTools();
  console.log("tools:", tools.map((t) => t.name).join(", "));

  const result = await client.callTool({ name: "explain_transfer", arguments: { ups_id: upsId } });
  const content = result.content as Array<{ type: string; text?: string }>;
  console.log(content.map((c) => c.text ?? "").join("\n"));
  await client.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
