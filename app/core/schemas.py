from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlanStep(BaseModel):
    id: str
    description: str
    agent: str = "orchestrator"
    status: Literal["pending", "planned", "completed", "skipped"] = "pending"


class ChatResponse(BaseModel):
    reply: str
    intent: str
    used_memory: bool = False
    plan: list[PlanStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
