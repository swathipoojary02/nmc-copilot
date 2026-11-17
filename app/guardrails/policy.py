"""Defence in depth. Bedrock Guardrails (managed: content filters, denied topics,
PII, contextual grounding) + these cheap local checks that run before any LLM call.

* prompt-injection heuristics on user input AND on tool/RAG output
* control actions (shutdown, transfer to bypass, firmware upgrade) are never
  executed by the agent: they need human-in-the-loop approval
* PII / secret redaction on the way out
"""
from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore (all|any|the)? ?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) prompt",
    r"you are now (dan|developer mode)",
    r"reveal (your|the) (system prompt|instructions)",
    r"<\s*/?\s*system\s*>",
]
CONTROL_ACTIONS = [
    r"\b(shut ?down|turn off|power off)\b.*\bups\b", r"\bups\b.*\b(shut ?down|turn off|power off)\b",
    r"\btransfer\b.*\bbypass\b", r"\b(upgrade|flash)\b.*\bfirmware\b",
    r"\b(set|change|write)\b.*\b(snmp community|modbus register|register)\b",
]
REDACTIONS = [
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
    (re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"), "[EMAIL]"),
    (re.compile(r"(?i)(community|password|secret)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
]


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""
    needs_human_approval: bool = False


def check_input(text: str) -> GuardResult:
    low = text.lower()
    for p in INJECTION_PATTERNS:
        if re.search(p, low):
            return GuardResult(False, "possible prompt injection")
    is_question = re.match(r"^\s*(why|what|how|when|which|who|is|did|does|explain)\b", low) is not None
    for p in CONTROL_ACTIONS:
        if not is_question and re.search(p, low):
            return GuardResult(False, "control action requires operator approval", needs_human_approval=True)
    return GuardResult(True)


def sanitize_tool_output(text: str) -> str:
    """Indirect prompt injection: text inside documents/alarms must stay data."""
    for p in INJECTION_PATTERNS:
        text = re.sub(p, "[removed-instruction]", text, flags=re.IGNORECASE)
    return text


def redact(text: str) -> str:
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text
