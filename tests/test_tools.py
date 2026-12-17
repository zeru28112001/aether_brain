from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.tools.mcp_client import MCPWorkerClient
from app.tools.registry import ToolRegistry


class FakeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.messages = []

    def generate(self, prompt: str, system: str | None = None, messages=None):
        self.prompts.append(prompt)
        self.messages.append(messages)

        class R:
            text = "ok"
            model_id = "fake-model"
            used_fallback = False

        return R()


def test_registry_runs_local_system_status() -> None:
    registry = ToolRegistry(mcp=MCPWorkerClient())
    result = registry.execute("system.status", {}, context={"model_provider": "mlx"})

    assert result.ok is True
    assert result.output["service"] == "aether"
    assert result.output["model_provider"] == "mlx"


def test_registry_enforces_approval() -> None:
    registry = ToolRegistry(mcp=MCPWorkerClient())
    registry.register_local(
        type("Spec", (), {"name": "danger.delete", "description": "danger", "input_schema": {}, "source": "local", "requires_approval": True})(),
        lambda args, ctx: {"deleted": True},
    )

    denied = registry.execute("danger.delete", {})
    allowed = registry.execute("danger.delete", {}, approved=True)

    assert denied.ok is False
    assert "Approval required" in denied.error
    assert allowed.ok is True


def test_chat_executes_status_tool_and_feeds_prompt() -> None:
    fake = FakeLLM()
    routes._orchestrator.llm = fake
    routes._tools.mcp = MCPWorkerClient()
    client = TestClient(app)

    res = client.post("/chat", json={"message": "check system status"})
    body = res.json()

    assert res.status_code == 200
    assert len(body["tool_results"]) == 1
    assert body["tool_results"][0]["tool"] == "system.status"
    assert body["tool_results"][0]["ok"] is True
    tool_index = next(i for i, s in enumerate(body["plan"]) if s["agent"] == "tool")
    response_index = next(i for i, s in enumerate(body["plan"]) if "generate" in s["title"].lower() or "respond" in s["title"].lower())
    assert body["plan"][tool_index]["status"] == "completed"
    assert tool_index < response_index
    # Context is now passed via chat messages/system prompt (supports session history).
    joined = " ".join(
        [fake.prompts[-1]]
        + [m.get("content", "") for m in (fake.messages[-1] or []) if isinstance(m, dict)]
    )
    assert "tool results" in joined.lower()
    assert "system.status" in joined


def test_tool_endpoints() -> None:
    from app.tools.registry import ToolRegistry
    routes._mcp = MCPWorkerClient(base_url="")
    routes._tools = ToolRegistry(mcp=routes._mcp)
    routes._orchestrator.tools = routes._tools
    client = TestClient(app)

    status = client.get("/mcp/status").json()
    assert status["configured"] is False
    assert status["reachable"] is False

    tools = client.get("/tools").json()["tools"]
    names = {t["name"] for t in tools}
    assert {"system.status", "mcp.status", "tools.list"}.issubset(names)

    called = client.post("/tools/call", json={"tool": "system.status", "arguments": {}}).json()
    assert called["ok"] is True
    assert called["tool"] == "system.status"
