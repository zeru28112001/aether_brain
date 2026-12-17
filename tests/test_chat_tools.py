from __future__ import annotations

import pytest

from app.core.orchestrator import Orchestrator
from app.core.schemas import ChatRequest
from app.memory.store import MemoryStore
from app.tools.mcp_client import ToolResult, ToolSpec


class FakeLLM:
    def __init__(self, text: str = "I cannot do that directly") -> None:
        self.text = text

    def generate(self, prompt, system=None, messages=None):
        class R:
            text = self.text
            model_id = "fake-model"
            used_fallback = False

        return R()


class FakeTools:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, bool]] = []

    def get_spec(self, name: str):
        return ToolSpec(
            name=name,
            description="",
            input_schema={},
            source="mcp",
            requires_approval=name == "ubuntu.delete",
        )

    def execute(self, name, arguments=None, approved=False, context=None):
        self.calls.append((name, arguments or {}, approved))
        if name == "ubuntu.delete" and not approved:
            return ToolResult(ok=False, tool=name, error="Approval required before executing this tool")
        return ToolResult(ok=True, tool=name, output={"path": (arguments or {}).get("path", "")})


def make_orchestrator(text: str = "I cannot do that directly") -> Orchestrator:
    return Orchestrator(llm=FakeLLM(text), memory=MemoryStore(backend="memory"), tools=FakeTools())


@pytest.mark.parametrize(
    ("message", "path", "content"),
    [
        ("create a file that note.txt and write hello world in that file", "~/note.txt", "hello world"),
        ("write hello world to ~/note.txt on ubuntu", "~/note.txt", "hello world"),
        ("create file note.txt with hello world", "~/note.txt", "hello world"),
        ("save hello world as note.txt", "~/note.txt", "hello world"),
    ],
)
def test_file_write_parser(message: str, path: str, content: str) -> None:
    parsed = Orchestrator._parse_file_write(message)
    assert parsed == {"path": path, "content": content, "append": False}


def test_chat_executes_file_write_without_ubuntu_keyword() -> None:
    orch = make_orchestrator()
    res = orch.handle_chat(
        ChatRequest(message="create a file that note.txt and write hello world in that file", session_id="s1")
    )
    assert [r.tool for r in res.tool_results] == ["ubuntu.write"]
    assert res.tool_results[0].ok is True
    assert orch.tools.calls[0][1]["path"] == "~/note.txt"
    assert orch.tools.calls[0][1]["content"] == "hello world"


def test_bare_approval_reruns_blocked_call() -> None:
    orch = make_orchestrator()
    sid = "approval-session"
    blocked = orch.handle_chat(ChatRequest(message="delete folder on ubuntu ~/old", session_id=sid))
    assert blocked.tool_results[0].ok is False
    assert "Approval required" in blocked.reply

    approved = orch.handle_chat(ChatRequest(message="approved", session_id=sid))
    assert [r.tool for r in approved.tool_results] == ["ubuntu.delete"]
    assert approved.tool_results[0].ok is True
    assert orch.tools.calls[-1] == ("ubuntu.delete", {"path": "~/old"}, True)
    assert "Approved and done" in approved.reply
    assert sid not in orch._pending_approvals


def test_unresolved_file_action_does_not_fake_success() -> None:
    orch = make_orchestrator("I cannot do that directly")
    res = orch.handle_chat(ChatRequest(message="create a weird thing ~/foo.txt somehow"))
    assert res.tool_results == []
    assert res.reply.startswith("I did not execute")
