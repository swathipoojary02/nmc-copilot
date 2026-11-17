"""MCP server exposing the UPS tools (Model Context Protocol).

Run:
  python -m mcp_server.server                      # stdio  (Claude Desktop, Strands MCPClient)
  python -m mcp_server.server --http               # streamable HTTP on :8001/mcp (remote / AgentCore Gateway)

Exposes tools, a resource (alarm code catalogue) and a prompt template.
"""
from __future__ import annotations

import json
import sys

from app import tools as t

try:  # MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("ups-copilot-tools", host="0.0.0.0", port=8001)
    _V2 = False
except ImportError:  # MCP Python SDK 2.x renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer
    mcp = MCPServer("ups-copilot-tools")
    _V2 = True


@mcp.tool()
def list_ups() -> str:
    """List all UPS units (id, model, site, battery age)."""
    return json.dumps(t.list_ups(), default=str)


@mcp.tool()
def get_ups_status(ups_id: str) -> str:
    """Latest telemetry for a UPS: input voltage/frequency, output source, load %, battery charge/temp/runtime."""
    return json.dumps(t.get_ups_status(ups_id), default=str)


@mcp.tool()
def list_alarms(ups_id: str | None = None, active_only: bool = False) -> str:
    """Alarm log for a UPS (or all units), newest first."""
    return json.dumps(t.list_alarms(ups_id, active_only), default=str)


@mcp.tool()
def snmp_walk(ups_id: str, oid_prefix: str = "1.3.6.1.2.1.33.1") -> str:
    """SNMP walk of the UPS-MIB (RFC 1628) on the unit's network management card."""
    return json.dumps(t.snmp_walk(ups_id, oid_prefix))


@mcp.tool()
def modbus_read(ups_id: str, address: int = 0, count: int = 9) -> str:
    """Read Modbus TCP holding registers (function code 03) and decode scaled values."""
    return json.dumps(t.modbus_read(ups_id, address, count))


@mcp.tool()
def explain_transfer(ups_id: str, lookback_min: int = 10) -> str:
    """Evidence for why a UPS transferred to battery or bypass: input trend before transfer + correlated alarms."""
    return json.dumps(t.explain_transfer(ups_id, lookback_min), default=str)


@mcp.tool()
def predict_battery_risk(ups_id: str) -> str:
    """Battery failure risk (info/warning/critical) with rationale from age, temperature and runtime."""
    return json.dumps(t.predict_battery_risk(ups_id), default=str)


@mcp.tool()
def query_telemetry_sql(sql: str) -> str:
    """Read-only SQL over tables telemetry, alarms, ups_units. Only SELECT; LIMIT is enforced."""
    try:
        return json.dumps(t.query_telemetry_sql(sql), default=str)
    except ValueError as e:  # surface validation errors to the model so it can self-correct
        return json.dumps({"error": str(e)})


@mcp.tool()
def search_manuals(query: str, k: int = 4, product_line: str | None = None) -> str:
    """Hybrid search over UPS / NMC manuals. Returns chunks with source ids for citation."""
    return json.dumps(t.search_manuals(query, k, product_line))


@mcp.resource("ups://alarm-codes")
def alarm_codes() -> str:
    """Catalogue of alarm codes the simulator emits."""
    return json.dumps({
        "INPUT_UNDERVOLTAGE": "input below tolerance", "ON_BATTERY": "load on battery",
        "OUTPUT_OVERLOAD": "load > 105%", "ON_BYPASS": "load on static bypass",
        "BATTERY_HIGH_TEMP": "battery > 35 C", "BATTERY_REPLACE_SOON": "self-test capacity degraded",
    })


@mcp.prompt()
def root_cause(ups_id: str) -> str:
    """Prompt template: investigate the last transfer of a UPS."""
    return (f"Investigate why {ups_id} last left normal operation. Call explain_transfer, list_alarms and "
            f"search_manuals, then give the probable cause, evidence with timestamps and recommended actions.")


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.run("streamable-http", **({"host": "0.0.0.0", "port": 8001} if _V2 else {}))
    else:
        mcp.run("stdio")
