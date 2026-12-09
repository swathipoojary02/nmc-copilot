"""Create the AgentCore Memory resource (run once). Prints AGENTCORE_MEMORY_ID.

    python -m infra.create_agentcore_memory [--region us-east-1]
    python -m infra.create_agentcore_memory --delete <memory-id>
"""
from __future__ import annotations

import argparse

from app.agentcore_memory import NAMESPACES
from app.config import settings


def strategies() -> list[dict]:
    return [
        {"summaryMemoryStrategy": {"name": "SessionSummarizer", "namespaceTemplates": [NAMESPACES["summaries"]]}},
        {"userPreferenceMemoryStrategy": {"name": "OperatorPreferences",
                                          "namespaceTemplates": [NAMESPACES["preferences"]]}},
        {"semanticMemoryStrategy": {"name": "IncidentFacts", "namespaceTemplates": [NAMESPACES["facts"]]}},
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=settings.aws_region)
    ap.add_argument("--delete")
    args = ap.parse_args()

    from bedrock_agentcore.memory import MemoryClient

    client = MemoryClient(region_name=args.region)
    if args.delete:
        client.delete_memory_and_wait(memory_id=args.delete)
        print("deleted", args.delete)
    else:
        memory = client.create_memory_and_wait(
            name="NmcCopilotMemory", description="Operator preferences, incident facts and session summaries",
            strategies=strategies(), event_expiry_days=30)
        print(f"export AGENTCORE_MEMORY_ID={memory['id']}")
