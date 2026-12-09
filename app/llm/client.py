"""LLM access layer: Amazon Bedrock Converse API, Anthropic API, or offline mock.

Structured outputs: we pass the Pydantic JSON Schema as a *tool* input schema and
force the model to call it (toolChoice). The tool input IS our JSON -> validate
with Pydantic -> on ValidationError, send the error back once and ask for a fix.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def pydantic_tool_schema(model: type[BaseModel]) -> dict:
    """Inline $refs - some providers reject $defs in tool input schemas."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(schema)


class LLM(Protocol):
    def generate(self, system: str, messages: list[dict], max_tokens: int = 1024) -> str: ...
    def structured(self, system: str, prompt: str, model: type[T],
                   fallback: Callable[[], T] | None = None) -> T: ...


def _validate_with_repair(raw: dict, model: type[T], repair: Callable[[str], dict]) -> T:
    try:
        return model.model_validate(raw)
    except ValidationError as e:
        log.warning("structured output failed validation, repairing once: %s", e)
        return model.model_validate(repair(str(e)))


class BedrockLLM:
    def __init__(self, model_id: str | None = None):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.model_id = model_id or settings.bedrock_model_id

    def _guardrail(self) -> dict:
        if not settings.guardrail_id:
            return {}
        return {"guardrailConfig": {"guardrailIdentifier": settings.guardrail_id,
                                    "guardrailVersion": settings.guardrail_version, "trace": "enabled"}}

    @staticmethod
    def _to_converse(messages: list[dict]) -> list[dict]:
        return [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]

    def generate(self, system: str, messages: list[dict], max_tokens: int = 1024) -> str:
        resp = self.client.converse(
            modelId=self.model_id, system=[{"text": system}], messages=self._to_converse(messages),
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.2}, **self._guardrail())
        if resp.get("stopReason") == "guardrail_intervened":
            return "I can't help with that request."
        return "".join(b.get("text", "") for b in resp["output"]["message"]["content"])

    def structured(self, system, prompt, model, fallback=None):
        tool = {"toolSpec": {"name": "emit", "description": f"Return a {model.__name__}",
                             "inputSchema": {"json": pydantic_tool_schema(model)}}}
        msgs = [{"role": "user", "content": [{"text": prompt}]}]

        def call(messages):
            resp = self.client.converse(
                modelId=self.model_id, system=[{"text": system}], messages=messages,
                toolConfig={"tools": [tool], "toolChoice": {"tool": {"name": "emit"}}},
                inferenceConfig={"maxTokens": 2048, "temperature": 0}, **self._guardrail())
            msg = resp["output"]["message"]
            block = next(b["toolUse"] for b in msg["content"] if "toolUse" in b)
            return msg, block

        msg, block = call(msgs)

        def repair(err: str) -> dict:
            follow = msgs + [msg, {"role": "user", "content": [{"toolResult": {
                "toolUseId": block["toolUseId"], "status": "error",
                "content": [{"text": f"Schema validation failed: {err}. Call emit again with valid input."}]}}]}]
            return call(follow)[1]["input"]

        return _validate_with_repair(block["input"], model, repair)


class AnthropicLLM:
    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or settings.anthropic_model

    def generate(self, system, messages, max_tokens=1024):
        resp = self.client.messages.create(model=self.model, system=system, messages=messages,
                                           max_tokens=max_tokens, temperature=0.2)
        return "".join(b.text for b in resp.content if b.type == "text")

    def structured(self, system, prompt, model, fallback=None):
        tool = {"name": "emit", "description": f"Return a {model.__name__}",
                "input_schema": pydantic_tool_schema(model)}
        msgs = [{"role": "user", "content": prompt}]

        def call(messages):
            resp = self.client.messages.create(model=self.model, system=system, messages=messages,
                                               max_tokens=2048, tools=[tool],
                                               tool_choice={"type": "tool", "name": "emit"})
            block = next(b for b in resp.content if b.type == "tool_use")
            return resp, block

        resp, block = call(msgs)

        def repair(err: str) -> dict:
            follow = msgs + [{"role": "assistant", "content": resp.content},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block.id,
                                                           "is_error": True, "content": f"Validation failed: {err}"}]}]
            return call(follow)[1].input

        return _validate_with_repair(block.input, model, repair)


class MockLLM:
    """Deterministic offline LLM so the app, tests and CI run without credentials."""

    def generate(self, system, messages, max_tokens=1024):
        last = messages[-1]["content"]
        context = last.split("CONTEXT:", 1)[-1].strip() if "CONTEXT:" in last else ""
        first = context.split("\n\n")[0][:1200] if context else "No supporting documentation found."
        return f"[mock answer] Based on the retrieved documentation: {first}"

    def structured(self, system, prompt, model, fallback=None):
        if fallback is None:
            raise RuntimeError("MockLLM.structured needs a deterministic fallback")
        return fallback()


def get_llm() -> LLM:
    provider = settings.llm_provider
    if provider == "bedrock":
        return BedrockLLM()
    if provider == "anthropic":
        return AnthropicLLM()
    return MockLLM()


def dumps(obj) -> str:
    return json.dumps(obj, default=str, indent=2)
