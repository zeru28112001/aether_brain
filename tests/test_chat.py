from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.api import routes
from app.memory.store import MemoryStore


def _reset_memory() -> None:
    routes._orchestrator.memory = MemoryStore(backend="memory")


class FakeLLM:
    def generate(self, prompt: str, system: str | None = None, messages=None):
        class R:
            text = "ok"
            model_id = "fake-model"
            used_fallback = False
        return R()


class RecordingLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.systems: list[str | None] = []
        self.messages = []

    def generate(self, prompt: str, system: str | None = None, messages=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        self.messages.append(messages)
        class R:
            text = "ok"
            model_id = "fake-model"
            used_fallback = False
        return R()


def test_chat_placeholder() -> None:
    routes._orchestrator.llm = FakeLLM()
    client = TestClient(app)
    res = client.post("/chat", json={"message": "build a plan for AETHER"})
    assert res.status_code == 200
    body = res.json()
    assert body["reply"] == "ok"
    assert body["intent"] in {"build", "plan", "chat", "memory", "system"}
    assert isinstance(body["plan"], list)
    assert body["understanding"]["intent"] == body["intent"]
    assert "requires_memory" in body["understanding"]
    assert body["verification"]["status"] in {"not_run", "passed", "failed", "skipped"}


def test_memory_intent_runs_retrieval() -> None:
    routes._orchestrator.llm = FakeLLM()
    # ensure clean in-memory state for deterministic assertion
    _reset_memory()
    client = TestClient(app)
    res = client.post("/chat", json={"message": "continue my previous project"})
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "memory"
    assert body["understanding"]["requires_memory"] is True
    assert isinstance(body["memory_hits"], list)
    assert any("Memory retrieval ran" in w or "Memory retrieval requested" in w for w in body["warnings"])


def test_memory_retrieval_finds_previous_interaction() -> None:
    routes._orchestrator.llm = FakeLLM()
    _reset_memory()
    client = TestClient(app)

    # First message stores an episodic memory.
    r1 = client.post("/chat", json={"message": "My project name is Atlas"})
    assert r1.status_code == 200

    # Second message asks for previous context; should retrieve the stored memory.
    r2 = client.post("/chat", json={"message": "continue my previous project Atlas"})
    assert r2.status_code == 200
    body = r2.json()
    assert body["understanding"]["requires_memory"] is True
    assert body["used_memory"] is True
    assert len(body["memory_hits"]) >= 1
    assert any("Atlas" in hit["content"] for hit in body["memory_hits"])


def test_recall_question_without_explicit_marker_triggers_memory() -> None:
    routes._orchestrator.llm = FakeLLM()
    _reset_memory()
    client = TestClient(app)

    client.post("/chat", json={"message": "My project name is Atlas"})
    res = client.post("/chat", json={"message": "what was the project called Atlas again?"})

    body = res.json()
    assert body["understanding"]["requires_memory"] is True
    assert body["used_memory"] is True
    assert any("Atlas" in hit["content"] for hit in body["memory_hits"])


def test_burmese_request_triggers_memory_and_burmese_instruction() -> None:
    fake = RecordingLLM()
    routes._orchestrator.llm = fake
    _reset_memory()
    client = TestClient(app)

    client.post("/chat", json={"message": "My project name is Atlas"})
    res = client.post("/chat", json={"message": "ငါကိုသိလား"})

    body = res.json()
    assert res.status_code == 200
    assert body["understanding"]["requires_memory"] is True
    assert fake.prompts[-1] == "ငါကိုသိလား"
    system = fake.systems[-1] or ""
    assert "Reply in clear, natural Burmese" in system
    assert "Known facts:" in system
    assert "Tool decision" not in system
