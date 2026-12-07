from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ToolSchema(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class GuardrailEvent(BaseModel):
    step: int
    tool_name: str
    rule: str
    reason: str
    blocked_input: str


class StepTrace(BaseModel):
    step: int
    phase: Literal["plan", "tool_call", "verify", "answer", "fallback"]
    thought: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    status: Literal["ok", "error", "blocked"] = "ok"
    duration_ms: float = 0.0


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question or task")
    max_steps: int = Field(default=5, ge=1, le=10)


class AgentResponse(BaseModel):
    run_id: str | None = None
    created_at: str | None = None
    query: str
    answer: str
    status: Literal["completed", "blocked", "max_steps_reached", "failed"]
    steps_taken: int
    max_steps: int
    self_corrected: bool = False
    error_code: str | None = None
    token_usage: dict[str, int] | None = None
    traces: list[StepTrace] = Field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    total_duration_ms: float = 0.0


class RunSummary(BaseModel):
    run_id: str
    query: str
    status: Literal["completed", "blocked", "max_steps_reached", "failed"]
    error_code: str | None = None
    steps_taken: int
    max_steps: int
    self_corrected: bool = False
    total_duration_ms: float = 0.0
    guardrail_count: int = 0
    created_at: str
