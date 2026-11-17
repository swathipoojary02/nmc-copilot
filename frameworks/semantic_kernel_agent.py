"""Semantic Kernel version: tools as a *plugin* of kernel functions; automatic
function calling by a ChatCompletionAgent on Bedrock.
pip install "semantic-kernel[aws]"
"""
from __future__ import annotations

import asyncio
import json
from typing import Annotated

from semantic_kernel.agents import ChatCompletionAgent
from semantic_kernel.connectors.ai.bedrock import BedrockChatCompletion
from semantic_kernel.functions import kernel_function

from app import tools as t
from app.config import settings


class UPSPlugin:
    @kernel_function(description="Latest telemetry for a UPS")
    def get_ups_status(self, ups_id: Annotated[str, "UPS id like UPS-ATL-01"]) -> str:
        return json.dumps(t.get_ups_status(ups_id), default=str)

    @kernel_function(description="Evidence for why a UPS transferred to battery or bypass")
    def explain_transfer(self, ups_id: Annotated[str, "UPS id"]) -> str:
        return json.dumps(t.explain_transfer(ups_id), default=str)

    @kernel_function(description="Battery failure risk with rationale")
    def predict_battery_risk(self, ups_id: Annotated[str, "UPS id"]) -> str:
        return json.dumps(t.predict_battery_risk(ups_id), default=str)

    @kernel_function(description="Search UPS manuals")
    def search_manuals(self, query: Annotated[str, "search query"]) -> str:
        return json.dumps(t.search_manuals(query))


agent = ChatCompletionAgent(
    service=BedrockChatCompletion(model_id=settings.bedrock_model_id),
    name="UPSCopilot",
    instructions="Answer UPS operations questions using the UPS plugin. Cite evidence. Never perform control actions.",
    plugins=[UPSPlugin()],
)


async def main() -> None:
    response = await agent.get_response(messages="Is UPS-ATL-02's battery at risk? What should we do?")
    print(response.content)


if __name__ == "__main__":
    asyncio.run(main())
