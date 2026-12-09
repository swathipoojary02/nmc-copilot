"""AgentCore Memory for the Strands agents: remember operators and incidents across sessions.

Two layers (create the memory resource once with `python -m infra.create_agentcore_memory`):
  * short-term memory : every turn of the conversation is stored as an event (per actor + session)
  * long-term memory  : strategies extract records in the background
        summaries   /summaries/{actorId}/{sessionId}/    session summaries
        preferences /operators/{actorId}/preferences/    "always show kW", "my site is DC-ATL-01"
        facts       /incidents/{actorId}/facts/          facts learned about incidents/units

Set AGENTCORE_MEMORY_ID to turn it on; without it the agents run stateless.
"""
from __future__ import annotations

from app.config import settings

NAMESPACES = {
    "summaries": "/summaries/{actorId}/{sessionId}/",
    "preferences": "/operators/{actorId}/preferences/",
    "facts": "/incidents/{actorId}/facts/",
}


def memory_enabled() -> bool:
    return bool(settings.agentcore_memory_id)


def build_session_manager(session_id: str, actor_id: str):
    """Strands session manager that persists and retrieves memory for (actor_id, session_id)."""
    from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig, RetrievalConfig
    from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager

    config = AgentCoreMemoryConfig(
        memory_id=settings.agentcore_memory_id,
        session_id=session_id,
        actor_id=actor_id,
        retrieval_config={
            NAMESPACES["preferences"]: RetrievalConfig(top_k=5, relevance_score=0.5),
            NAMESPACES["facts"]: RetrievalConfig(top_k=5, relevance_score=0.4),
        },
    )
    return AgentCoreMemorySessionManager(agentcore_memory_config=config, region_name=settings.aws_region)
