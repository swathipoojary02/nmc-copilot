"""AutoGen (v0.4+ AgentChat) version: conversational multi-agent team.
Investigator gathers facts with tools; Reviewer critiques until it says APPROVED.
pip install "autogen-agentchat" "autogen-ext[anthropic]"
"""
from __future__ import annotations

import asyncio
import json

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.anthropic import AnthropicChatCompletionClient

from app import tools as t
from app.config import settings


def explain_transfer(ups_id: str) -> str:
    """Evidence for why a UPS transferred to battery or bypass."""
    return json.dumps(t.explain_transfer(ups_id), default=str)


def search_manuals(query: str) -> str:
    """Hybrid search over UPS manuals."""
    return json.dumps(t.search_manuals(query))


async def main() -> None:
    model = AnthropicChatCompletionClient(model=settings.anthropic_model)  # Anthropic API (Claude)
    investigator = AssistantAgent("investigator", model_client=model, tools=[explain_transfer, search_manuals],
                                  reflect_on_tool_use=True,
                                  system_message="Investigate UPS events with tools. Cite timestamps and chunk ids.")
    reviewer = AssistantAgent("reviewer", model_client=model,
                              system_message="Check every claim is backed by tool output. "
                                             "If yes reply APPROVED, otherwise say what is missing.")
    team = RoundRobinGroupChat([investigator, reviewer],
                               termination_condition=TextMentionTermination("APPROVED") | MaxMessageTermination(8))
    await Console(team.run_stream(task="Why did UPS-ATL-01 switch to battery?"))
    await model.close()


if __name__ == "__main__":
    asyncio.run(main())
