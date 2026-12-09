"""AWS Lambda handler that backs an AgentCore Gateway target.

Gateway turns this Lambda into MCP tools: any MCP client (Strands, Claude Desktop,
LangChain...) can call the NMC tools over one authenticated HTTPS endpoint.

Contract: the Lambda `event` is the tool's arguments, and the tool name arrives in
`context.client_context.custom["bedrockAgentCoreToolName"]`, usually prefixed with
the target name (`<target>___<tool>`).

Handler string for Lambda: app.gateway_lambda.lambda_handler
"""
from __future__ import annotations

import json
from typing import Any

from app import tools

ALLOWED = {fn.__name__: fn for fn in tools.TOOLS}  # allow-list: only declared tools can be called


def tool_name_from_context(context: Any) -> str:
    raw = context.client_context.custom["bedrockAgentCoreToolName"]
    return raw.split("___", 1)[-1]


def _response(status: int, body: Any) -> dict:
    return {"statusCode": status, "body": json.dumps(body, default=str)}


def lambda_handler(event: dict | None, context: Any) -> dict:
    name = tool_name_from_context(context)
    fn = ALLOWED.get(name)
    if fn is None:
        return _response(400, {"error": f"unknown tool '{name}'", "known": sorted(ALLOWED)})
    try:
        return _response(200, fn(**(event or {})))
    except (ValueError, TypeError) as exc:  # bad arguments or rejected SQL: tell the model so it can retry
        return _response(400, {"error": str(exc)})
