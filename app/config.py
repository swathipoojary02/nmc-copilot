"""Central configuration. Every external dependency is optional so the project
runs fully offline (tests, demo) and switches to AWS when env vars are set."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "mock"))  # bedrock | anthropic | mock
    aws_region: str = field(default_factory=lambda: _env("AWS_REGION", "us-east-1"))
    bedrock_model_id: str = field(
        default_factory=lambda: _env("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    )
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-4-5"))
    embed_model_id: str = field(default_factory=lambda: _env("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"))
    rerank_model_arn: str | None = field(default_factory=lambda: _env("RERANK_MODEL_ARN"))

    # --- Bedrock Guardrails / Knowledge Base ---
    guardrail_id: str | None = field(default_factory=lambda: _env("BEDROCK_GUARDRAIL_ID"))
    guardrail_version: str = field(default_factory=lambda: _env("BEDROCK_GUARDRAIL_VERSION", "DRAFT"))
    knowledge_base_id: str | None = field(default_factory=lambda: _env("BEDROCK_KB_ID"))

    # --- Retrieval backend ---
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "memory"))  # memory|chroma|qdrant|pgvector
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", "http://localhost:6333"))
    chroma_path: str = field(default_factory=lambda: _env("CHROMA_PATH", "./.chroma"))

    # --- Storage ---
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///:memory:"))
    dynamodb_endpoint: str | None = field(default_factory=lambda: _env("DYNAMODB_ENDPOINT"))
    sessions_table: str = field(default_factory=lambda: _env("SESSIONS_TABLE", "ups_copilot_sessions"))

    # --- AgentCore (optional) ---
    agentcore_memory_id: str | None = field(default_factory=lambda: _env("AGENTCORE_MEMORY_ID"))
    gateway_url: str | None = field(default_factory=lambda: _env("GATEWAY_URL"))
    gateway_token: str | None = field(default_factory=lambda: _env("GATEWAY_TOKEN"))

    corpus_dir: str = field(default_factory=lambda: _env("CORPUS_DIR", "docs/corpus"))


settings = Settings()
