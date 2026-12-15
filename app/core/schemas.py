from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Understanding(BaseModel):
    intent: Literal["chat", "plan", "build", "memory", "system"] = "chat"
    summary: str
    requires_memory: bool = False
    memory_reason: str = ""
    missing_info: list[str] = Field(default_factory=list)
    requires_tools: bool = False
    requires_approval: bool = False
    risk_level: Literal["low", "medium", "high"] = "low"


class PlanStep(BaseModel):
    id: str
    title: str
    agent: str = "orchestrator"
    tool: Optional[str] = None
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "planned", "running", "completed", "skipped", "blocked"] = "pending"
    expected_output: str = ""


class Verification(BaseModel):
    status: Literal["not_run", "passed", "failed", "skipped"] = "not_run"
    checks: list[str] = Field(default_factory=list)
    notes: str = ""


class MemoryHit(BaseModel):
    id: str
    kind: str
    content: str
    score: float = 0.0
    source: str = "memory"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolExecution(BaseModel):
    tool: str
    ok: bool
    output: Any = None
    error: str = ""


class ToolCallRequest(BaseModel):
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    approved: bool = False


class JobRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=10)


class JobStatus(BaseModel):
    id: str
    kind: str
    status: str
    attempts: int
    max_attempts: int
    created_at: str
    updated_at: str
    next_run_at: float = 0.0
    last_error: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    result: Optional[dict[str, Any]] = None


class ChatResponse(BaseModel):
    reply: str
    intent: str
    used_memory: bool = False
    understanding: Understanding
    plan: list[PlanStep] = Field(default_factory=list)
    verification: Verification = Field(default_factory=Verification)
    memory_hits: list[MemoryHit] = Field(default_factory=list)
    tool_results: list[ToolExecution] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
