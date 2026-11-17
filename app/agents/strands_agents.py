"""Multi-agent orchestration with Strands Agents + MCP ("agents as tools" pattern).

                    ┌──────────────── Orchestrator (Claude on Bedrock) ───────────────┐
 user question ───► │ decides which specialist(s) to ask, then emits RootCauseReport  │
                    └───────┬───────────────────────┬──────────────────────┬──────────┘
                            ▼                       ▼                      ▼
                   telemetry_agent          knowledge_agent        maintenance_agent
                 (UPS MCP: status,         (UPS MCP: search_     (UPS MCP: predict_battery_risk
                  alarms, SNMP, Modbus,     manuals)              + TS field-service MCP:
                  explain_transfer, SQL)                           draft_work_order)

Each specialist has a narrow tool set + prompt -> fewer wrong tool calls, easier evals.
Requires: pip install strands-agents ; AWS creds with Bedrock model access.
"""
from __future__ import annotations

import os
import sys

from mcp import StdioServerParameters, stdio_client
from strands import Agent, tool
from strands.models import BedrockModel
from strands.tools.mcp import MCPClient

from app.config import settings
from app.models import RootCauseReport

TELEMETRY_TOOLS = {"list_ups", "get_ups_status", "list_alarms", "snmp_walk", "modbus_read",
                   "explain_transfer", "query_telemetry_sql"}
KNOWLEDGE_TOOLS = {"search_manuals"}
MAINTENANCE_TOOLS = {"predict_battery_risk", "draft_work_order", "list_work_orders"}


def bedrock_model(temperature: float = 0.1) -> BedrockModel:
    kwargs = dict(model_id=settings.bedrock_model_id, region_name=settings.aws_region, temperature=temperature)
    if settings.guardrail_id:
        kwargs.update(guardrail_id=settings.guardrail_id, guardrail_version=settings.guardrail_version,
                      guardrail_trace="enabled")
    return BedrockModel(**kwargs)


def ups_mcp_client() -> MCPClient:
    return MCPClient(lambda: stdio_client(StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server.server"], env={**os.environ})))


def field_service_mcp_client() -> MCPClient:
    return MCPClient(lambda: stdio_client(StdioServerParameters(
        command="node", args=["mcp-ts/dist/server.js"])))


class UPSAgentTeam:
    """Context manager: starts both MCP servers, builds specialists + orchestrator."""

    def __init__(self, use_field_service: bool = True):
        self.clients = [ups_mcp_client()] + ([field_service_mcp_client()] if use_field_service else [])

    def __enter__(self) -> "UPSAgentTeam":
        for c in self.clients:
            c.__enter__()
        all_tools = [t for c in self.clients for t in c.list_tools_sync()]

        def pick(names: set[str]):
            return [t for t in all_tools if t.tool_name in names]

        telemetry = Agent(name="telemetry_agent", model=bedrock_model(), tools=pick(TELEMETRY_TOOLS),
                          system_prompt="You query live UPS telemetry, alarms, SNMP and Modbus. Report facts with "
                                        "timestamps and units. Prefer explain_transfer for 'why' questions. "
                                        "SQL must be read-only.", callback_handler=None)
        knowledge = Agent(name="knowledge_agent", model=bedrock_model(), tools=pick(KNOWLEDGE_TOOLS),
                          system_prompt="You answer from UPS/NMC manuals via search_manuals only. Always return the "
                                        "chunk_id of every passage you rely on.", callback_handler=None)
        maintenance = Agent(name="maintenance_agent", model=bedrock_model(), tools=pick(MAINTENANCE_TOOLS),
                            system_prompt="You assess battery/component risk and DRAFT work orders (never submit). "
                                          "Use idempotency_key = '<ups_id>-<component>-<yyyymmdd>'.",
                            callback_handler=None)

        @tool
        def ask_telemetry_agent(question: str) -> str:
            """Ask the telemetry specialist about live status, alarms, SNMP/Modbus values or transfer events."""
            return str(telemetry(question))

        @tool
        def ask_knowledge_agent(question: str) -> str:
            """Ask the documentation specialist (manuals, troubleshooting, SNMP/Modbus configuration)."""
            return str(knowledge(question))

        @tool
        def ask_maintenance_agent(question: str) -> str:
            """Ask the maintenance specialist for failure risk predictions or to draft a work order."""
            return str(maintenance(question))

        self.orchestrator = Agent(
            name="orchestrator", model=bedrock_model(),
            tools=[ask_telemetry_agent, ask_knowledge_agent, ask_maintenance_agent],
            system_prompt=("You coordinate UPS specialists. For 'why' questions gather evidence from telemetry "
                           "AND the manuals before concluding. Never claim facts no specialist returned. "
                           "Never perform control actions."),
            callback_handler=None)
        return self

    def __exit__(self, *exc) -> None:
        for c in reversed(self.clients):
            c.__exit__(*exc)

    def ask(self, question: str) -> str:
        return str(self.orchestrator(question))

    def root_cause(self, ups_id: str, question: str) -> RootCauseReport:
        prompt = f"UPS {ups_id}: {question}. Investigate, then produce the RootCauseReport."
        try:  # newer Strands: structured output on the invocation
            result = self.orchestrator(prompt, structured_output_model=RootCauseReport)
            return result.structured_output
        except TypeError:  # older Strands API
            self.orchestrator(prompt)
            return self.orchestrator.structured_output(RootCauseReport, "Emit the RootCauseReport now.")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Why did UPS-ATL-01 switch to battery?"
    with UPSAgentTeam(use_field_service=os.path.exists("mcp-ts/dist/server.js")) as team:
        print(team.root_cause("UPS-ATL-01", q).model_dump_json(indent=2))
