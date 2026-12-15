from __future__ import annotations

from dataclasses import dataclass

from app.core.schemas import ChatRequest, ChatResponse, PlanStep
from app.llm.client import LLMClient


@dataclass
class Orchestrator:
    llm: LLMClient

    def _detect_intent(self, message: str) -> str:
        text = message.lower()
        if any(k in text for k in ["build", "create", "implement", "code", "fix"]):
            return "build"
        if any(k in text for k in ["plan", "roadmap", "steps"]):
            return "plan"
        if any(k in text for k in ["remember", "previous", "last time", "continue"]):
            return "memory"
        return "chat"

    def _needs_memory(self, intent: str, message: str) -> bool:
        text = message.lower()
        memory_markers = ["previous", "last time", "continue", "remember", "my project"]
        return intent == "memory" or any(m in text for m in memory_markers)

    def _build_plan(self, intent: str) -> list[PlanStep]:
        if intent == "build":
            return [
                PlanStep(id="1", description="Understand request and constraints", status="completed"),
                PlanStep(id="2", description="Create execution plan", status="planned"),
                PlanStep(id="3", description="Execute with tools/agents (TODO)", status="pending"),
                PlanStep(id="4", description="Verify result and respond (TODO)", status="pending"),
            ]
        if intent == "plan":
            return [
                PlanStep(id="1", description="Understand goal", status="completed"),
                PlanStep(id="2", description="Produce step-by-step plan", status="planned"),
            ]
        return [PlanStep(id="1", description="Understand request and respond", status="completed")]

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        intent = self._detect_intent(request.message)
        used_memory = self._needs_memory(intent, request.message)
        plan = self._build_plan(intent)

        prompt = (
            "You are AETHER Main Brain. Be concise and practical. "
            "Answer the user's request directly. Do not invent extra dialogue.\n\n"
            f"User request: {request.message}"
        )
        llm_result = self.llm.generate(prompt)

        warnings: list[str] = []
        if used_memory:
            warnings.append("Memory retrieval not implemented yet (placeholder).")
        if llm_result.used_fallback:
            warnings.append("LLM fallback active: install/configure MLX-LM model.")

        return ChatResponse(
            reply=llm_result.text,
            intent=intent,
            used_memory=used_memory,
            plan=plan,
            warnings=warnings,
        )
