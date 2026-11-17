"""Pydantic schemas: the contract between tools, agents, the API and the UI.

The `RootCauseReport` JSON Schema is what we force the LLM to emit
(structured output via a forced tool call in Bedrock Converse / Anthropic API).
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class OutputSource(str, Enum):
    NORMAL = "normal"          # UPS-MIB upsOutputSource = 3
    BATTERY = "battery"        # = 5
    BYPASS = "bypass"          # = 4
    OTHER = "other"


class BatteryStatus(str, Enum):
    UNKNOWN = "unknown"        # upsBatteryStatus = 1
    NORMAL = "batteryNormal"   # = 2
    LOW = "batteryLow"         # = 3
    DEPLETED = "batteryDepleted"  # = 4


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Telemetry(BaseModel):
    ups_id: str
    ts: datetime
    input_voltage: float = Field(description="Volts, phase average")
    input_frequency: float = Field(description="Hz")
    output_load_pct: float
    output_source: OutputSource
    battery_status: BatteryStatus
    battery_charge_pct: float
    battery_voltage: float
    battery_temp_c: float
    runtime_remaining_min: float
    seconds_on_battery: int = 0


class Alarm(BaseModel):
    ups_id: str
    ts: datetime
    code: str
    severity: Severity
    message: str
    cleared: bool = False


class Citation(BaseModel):
    source: str
    chunk_id: str
    snippet: str


class Evidence(BaseModel):
    ts: datetime | None = None
    signal: str = Field(description="e.g. input_voltage, alarm:INPUT_UNDERVOLTAGE")
    observation: str


class RootCauseReport(BaseModel):
    """Structured answer to 'why did this UPS do X?' — forced via JSON Schema."""
    ups_id: str
    question: str
    probable_cause: str = Field(description="One-sentence root cause")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    requires_field_service: bool = False
    citations: list[Citation] = Field(default_factory=list)


class FailurePrediction(BaseModel):
    ups_id: str
    component: str = Field(description="battery | fan | capacitor | ...")
    risk: Severity
    days_to_action: int | None = None
    rationale: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    ups_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    report: RootCauseReport | None = None
    tool_calls: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    blocked: bool = False
