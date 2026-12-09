"""Connect Strands (or any MCP client) to the AgentCore Gateway.

    python -m app.agents.gateway      # fetch a token, list the gateway's tools

Auth: OAuth 2.0 client-credentials against the Cognito pool that `infra.setup_gateway`
created. Tokens expire (about 1 hour), so we fetch a fresh one per connection unless
GATEWAY_TOKEN is set explicitly.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.config import settings

STATE_FILE = Path(".gateway_state.json")


def fetch_token() -> str:
    if settings.gateway_token:
        return settings.gateway_token
    import requests

    info = json.loads(STATE_FILE.read_text())["client_info"]
    resp = requests.post(
        info["token_endpoint"],
        data={"grant_type": "client_credentials", "client_id": info["client_id"],
              "client_secret": info["client_secret"], **({"scope": info["scope"]} if info.get("scope") else {})},
        headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=15)
    resp.raise_for_status()
    return resp.json()["access_token"]


def gateway_url() -> str:
    if settings.gateway_url:
        return settings.gateway_url
    return json.loads(STATE_FILE.read_text())["gateway_url"]


def gateway_mcp_client():
    """Strands MCPClient pointed at the Gateway (Streamable HTTP + bearer token)."""
    from mcp.client.streamable_http import streamablehttp_client
    from strands.tools.mcp import MCPClient

    url, token = gateway_url(), fetch_token()
    return MCPClient(lambda: streamablehttp_client(url, headers={"Authorization": f"Bearer {token}"}))


if __name__ == "__main__":
    with gateway_mcp_client() as client:
        for t in client.list_tools_sync():
            print(t.tool_name)
