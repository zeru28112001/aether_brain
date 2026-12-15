from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.core.schemas import ChatRequest, ChatResponse, MemoryHit, PlanStep, Understanding, Verification
from app.llm.client import LLMClient
from app.memory.store import MemoryStore


@dataclass
class Orchestrator:
    llm: LLMClient
    memory: Optional[MemoryStore] = None
    memory_top_k: int = 5

    def _detect_intent(self, message: str) -> str:
        text = message.lower()
        if any(k in text for k in ["build", "create", "implement", "code", "fix", "setup", "install"]):
            return "build"
        if any(k in text for k in ["plan", "roadmap", "steps", "how should"]):
            return "plan"
        if any(k in text for k in ["remember", "previous", "last time", "continue", "my project", "what did we decide"]):
            return "memory"
        if any(k in text for k in ["status", "health", "version", "model"]):
            return "system"
        return "chat"

    def _needs_memory(self, intent: str, message: str) -> tuple[bool, str]:
        text = message.lower()
        memory_markers = [
            "previous",
            "last time",
            "continue",
            "remember",
            "my project",
            "what did we decide",
            "what was",
            "again",
            "earlier",
            "before",
            "did we",
            "we decided",
            "remind me",
            "told you",
        ]
        if intent == "memory":
            return True, "User requested context from prior work or decisions."
        for marker in memory_markers:
            if marker in text:
                return True, f"Message references prior context ('{marker}')."
        return False, ""

    def _assess_request(self, request: ChatRequest) -> Understanding:
        intent = self._detect_intent(request.message)
        requires_memory, memory_reason = self._needs_memory(intent, request.message)
        text = request.message.lower()

        missing_info: list[str] = []
        if intent == "build" and len(request.message.split()) < 4:
            missing_info.append("target outcome/details")

        requires_tools = intent in {"build", "memory", "system"}
        high_risk_markers = ["delete", "remove", "drop", "rm ", "format", "shutdown"]
        requires_approval = any(m in text for m in high_risk_markers)
        risk_level = "high" if requires_approval else ("medium" if intent == "build" else "low")

        return Understanding(
            intent=intent,
            summary=request.message.strip()[:160],
            requires_memory=requires_memory,
            memory_reason=memory_reason,
            missing_info=missing_info,
            requires_tools=requires_tools,
            requires_approval=requires_approval,
            risk_level=risk_level,
        )

    def _build_plan(self, understanding: Understanding) -> list[PlanStep]:
        if understanding.intent == "build":
            return [
                PlanStep(id="1", title="Understand request and constraints", agent="orchestrator", status="completed", expected_output="Clear intent and constraints"),
                PlanStep(id="2", title="Decide memory/tool needs", agent="orchestrator", status="completed", expected_output="Context and tool decision"),
                PlanStep(id="3", title="Retrieve memory context (if needed)", agent="memory", tool="memory.search", status="completed" if understanding.requires_memory else "skipped", expected_output="Relevant context"),
                PlanStep(id="4", title="Create execution plan", agent="planner", status="planned", expected_output="Step-by-step plan"),
                PlanStep(id="5", title="Execute required actions", agent="developer", status="pending", depends_on=["4"], expected_output="Requested changes or artifacts"),
                PlanStep(id="6", title="Verify result and respond", agent="orchestrator", status="pending", depends_on=["5"], expected_output="Verified response"),
            ]
        if understanding.intent == "plan":
            return [
                PlanStep(id="1", title="Understand goal", agent="orchestrator", status="completed", expected_output="Goal summary"),
                PlanStep(id="2", title="Retrieve memory context (if needed)", agent="memory", tool="memory.search", status="completed" if understanding.requires_memory else "skipped", expected_output="Relevant context"),
                PlanStep(id="3", title="Draft step-by-step plan", agent="planner", status="planned", expected_output="Actionable plan"),
                PlanStep(id="4", title="Return plan to user", agent="orchestrator", status="planned", depends_on=["3"], expected_output="User-facing plan"),
            ]
        if understanding.intent == "memory":
            return [
                PlanStep(id="1", title="Understand request and context need", agent="orchestrator", status="completed", expected_output="Context requirement"),
                PlanStep(id="2", title="Retrieve relevant memory", agent="memory", tool="memory.search", status="completed", depends_on=["1"], expected_output="Relevant memory items"),
                PlanStep(id="3", title="Respond with available context", agent="orchestrator", status="planned", depends_on=["2"], expected_output="Context-aware answer"),
            ]
        return [
            PlanStep(id="1", title="Understand request", agent="orchestrator", status="completed", expected_output="Request understood"),
            PlanStep(id="2", title="Retrieve memory context (if needed)", agent="memory", tool="memory.search", status="completed" if understanding.requires_memory else "skipped", expected_output="Relevant context"),
            PlanStep(id="3", title="Generate direct response", agent="orchestrator", status="planned", depends_on=["1"], expected_output="Direct answer"),
        ]

    def _retrieve_memory(self, request: ChatRequest, understanding: Understanding) -> tuple[list[MemoryHit], list[str]]:
        warnings: list[str] = []
        if not understanding.requires_memory:
            return [], warnings
        if self.memory is None or not self.memory.enabled:
            warnings.append("Memory retrieval requested but memory backend is disabled/unavailable.")
            return [], warnings
        try:
            rows = self.memory.search(request.message, limit=self.memory_top_k, mode="hybrid")
        except Exception as e:
            warnings.append(f"Memory retrieval failed: {type(e).__name__}: {e}")
            return [], warnings

        # Ignore an exact copy of the current question so it cannot outrank the
        # real stored fact (e.g. "continue my previous project Atlas").
        current = " ".join(request.message.strip().lower().split())
        hits = [
            MemoryHit(**row)
            for row in rows
            if " ".join(str(row.get("content", "")).strip().lower().split()) != current
        ]
        if not hits:
            warnings.append("Memory retrieval ran (hybrid) but no relevant memory was found.")
        return hits, warnings

    def _build_prompt(self, request: ChatRequest, understanding: Understanding, plan: list[PlanStep], memory_hits: list[MemoryHit]) -> str:
        plan_lines = "\n".join([f"- {s.id}. {s.title} [{s.status}]" for s in plan[:6]])
        if memory_hits:
            mem_lines = "\n".join([f"- ({h.source}, score={h.score:.2f}) {h.content}" for h in memory_hits[:5]])
            memory_note = f"Relevant memory facts (background only, not dialogue to continue):\n{mem_lines}"
        elif understanding.requires_memory:
            memory_note = "Memory was requested, but no relevant memory was found."
        else:
            memory_note = "No memory retrieval needed."

        missing = ", ".join(understanding.missing_info) if understanding.missing_info else "none"
        return (
            "You are AETHER Main Brain. Be concise and practical. "
            "Answer only the user's request. Do not invent tool results or completed actions. "
            "Treat memory context as background facts, not a conversation to continue. "
            "Use those facts to answer the user's question directly. "
            "Do not invent details that are not present in the memory context or the user's request. "
            "Never say information was recorded or saved unless the user explicitly asked to save it.\n\n"
            f"Intent: {understanding.intent}\n"
            f"Context decision: {memory_note}\n"
            f"Missing info: {missing}\n"
            f"Plan:\n{plan_lines}\n\n"
            f"User request: {request.message}"
        )

    def _verify(self, reply: str, understanding: Understanding, memory_hits: list[MemoryHit]) -> Verification:
        checks = ["non_empty_reply"]
        if not reply.strip():
            return Verification(status="failed", checks=checks, notes="LLM returned empty reply")
        if understanding.requires_memory:
            checks.append("memory_retrieval_attempted")
            if memory_hits:
                checks.append("memory_context_injected")
                return Verification(status="passed", checks=checks, notes="Response generated with retrieved memory context.")
            return Verification(status="passed", checks=checks, notes="Memory retrieval attempted; no relevant context found.")
        return Verification(status="passed", checks=checks, notes="Basic response checks passed.")

    def _remember_interaction(self, request: ChatRequest, reply: str, understanding: Understanding) -> None:
        if self.memory is None or not self.memory.enabled:
            return
        # Store the user's statement as a fact. Keep the assistant reply in metadata only,
        # so future retrieval does not echo old confirmations as if they were new answers.
        content = request.message.strip()
        metadata = {
            "intent": understanding.intent,
            "assistant_reply": reply[:500],
        }
        if request.session_id:
            metadata["session_id"] = request.session_id
        try:
            self.memory.remember(content=content, kind="episodic", metadata=metadata)
        except Exception:
            pass

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        understanding = self._assess_request(request)
        plan = self._build_plan(understanding)
        memory_hits, memory_warnings = self._retrieve_memory(request, understanding)
        prompt = self._build_prompt(request, understanding, plan, memory_hits)
        llm_result = self.llm.generate(prompt)
        verification = self._verify(llm_result.text, understanding, memory_hits)

        # Save interaction after generation so future "previous/continue" queries can retrieve it.
        self._remember_interaction(request, llm_result.text, understanding)

        warnings: list[str] = []
        warnings.extend(memory_warnings)
        if understanding.missing_info:
            warnings.append("Request may be missing details: " + ", ".join(understanding.missing_info))
        if llm_result.used_fallback:
            warnings.append("LLM fallback active: install/configure local model runtime.")

        return ChatResponse(
            reply=llm_result.text,
            intent=understanding.intent,
            used_memory=bool(memory_hits),
            understanding=understanding,
            plan=plan,
            verification=verification,
            memory_hits=memory_hits,
            warnings=warnings,
        )
