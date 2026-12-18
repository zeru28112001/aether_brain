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
        if name == "ubuntu.read":
            return ToolResult(
                ok=True,
                tool=name,
                output={"path": (arguments or {}).get("path", ""), "content": "hello world\nnew line"},
            )
        if name == "ubuntu.delete" and not approved:
            return ToolResult(ok=False, tool=name, error="Approval required before executing this tool")
        if name == "ubuntu.exec" and "invalid" in str((arguments or {}).get("command", "")):
            return ToolResult(
                ok=True,
                tool=name,
                output={"stdout": "", "stderr": "sh: invalid: not found", "returncode": 127},
            )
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


@pytest.mark.parametrize(
    ("message", "path"),
    [
        ("can you read file that note.txt can you tell me what inside of that file", "~/note.txt"),
        ("read note.txt", "~/note.txt"),
        ("read file ~/note.txt on ubuntu", "~/note.txt"),
        ("what is inside note.txt?", "~/note.txt"),
        ("cat ~/note.txt", "~/note.txt"),
    ],
)
def test_file_read_parser(message: str, path: str) -> None:
    assert Orchestrator._parse_file_read(message) == path


@pytest.mark.parametrize(
    ("message", "path", "explicit"),
    [
        ("add hello world to note.txt", "~/note.txt", "hello world"),
        ("add please on note.txt", "~/note.txt", None),
        ("add one random poem to note.txt", "~/note.txt", None),
    ],
)
def test_file_append_parser(message: str, path: str, explicit: str | None) -> None:
    parsed = Orchestrator._parse_file_append(message, "~/note.txt")
    assert parsed is not None
    assert parsed["path"] == path
    assert parsed["append"] is True
    if explicit is None:
        assert "Raduam" in parsed["content"]
    else:
        assert parsed["content"] == explicit


def test_append_strips_leading_this_and_quotes() -> None:
    parsed = Orchestrator._parse_file_append('add this "hello world" into note.txt', "")
    assert parsed == {"path": "~/note.txt", "content": "hello world", "append": True}


@pytest.mark.parametrize(
    ("message", "label", "action"),
    [
        ("open firefox", "Firefox", "opened"),
        ("close firefox", "Firefox", "closed"),
        ("open terminal", "Terminal", "opened"),
        ("open https://example.com", "https://example.com", "opened"),
        ("open chatgpt.com", "https://chatgpt.com", "opened"),
    ],
)
def test_app_control_parser(message: str, label: str, action: str) -> None:
    call = Orchestrator._parse_app_control(message)
    assert call is not None
    assert call["name"] == "ubuntu.exec"
    assert call["approved"] is True
    assert call["arguments"]["label"] == label
    assert call["arguments"]["action"] == action
    assert "python3 -c" in call["arguments"]["command"]


def test_exec_command_parser() -> None:
    call = Orchestrator._parse_exec_command("run ls -la on ubuntu")
    assert call is not None
    assert call["name"] == "ubuntu.exec"
    assert call["arguments"] == {"command": "ls -la"}
    assert call["approved"] is True


def test_exec_command_parser_strips_approval() -> None:
    call = Orchestrator._parse_exec_command("execute uptime on ubuntu approved")
    assert call is not None
    assert call["arguments"]["command"] == "uptime"
    assert call["approved"] is True


def test_exec_command_parser_requires_approval_for_unsafe() -> None:
    call = Orchestrator._parse_exec_command("run reboot on ubuntu")
    assert call is not None
    assert call["arguments"]["command"] == "reboot"
    assert call["approved"] is False


def test_browser_type_request_parses() -> None:
    wf = Orchestrator._parse_browser_type_request(
        "type on chatgpt on ubuntu -> types of people and search"
    )
    assert wf is not None
    assert wf["kind"] == "browser_type"
    assert wf["site"] == "chatgpt"
    assert wf["query"] == "types of people"
    assert wf["url"] == "https://chatgpt.com/"


def test_browser_type_request_asks_before_acting() -> None:
    orch = make_orchestrator("I will type it")
    sid = "browser-type-session"
    r1 = orch.handle_chat(
        ChatRequest(message="type on chatgpt on ubuntu -> types of people and search", session_id=sid)
    )
    assert r1.tool_results == []
    assert "Do you want me to open Chatgpt" in r1.reply
    assert "yes" in r1.reply.lower()

    r2 = orch.handle_chat(ChatRequest(message="yes", session_id=sid))
    assert [r.tool for r in r2.tool_results] == ["ubuntu.exec"]
    assert r2.reply.startswith("Opened https://chatgpt.com/ on Ubuntu.")
    assert "I did not type into the page" in r2.reply


def test_failed_exec_is_not_reported_as_success() -> None:
    orch = make_orchestrator("Ran the command successfully")
    res = orch.handle_chat(ChatRequest(message="run invalid on ubuntu approved", session_id="exec-fail"))
    assert res.reply.startswith("Command failed (exit 127)")
    assert "I did not complete that action" in res.reply


def test_bare_approval_without_pending_does_not_hallucinate() -> None:
    orch = make_orchestrator("I cannot do anything")
    res = orch.handle_chat(ChatRequest(message="approved", session_id="no-pending"))
    assert res.tool_results == []
    assert res.reply.startswith("There is nothing waiting for approval.")


def test_messenger_workflow_asks_scope_then_opens_on_done() -> None:
    orch = make_orchestrator("ok")
    sid = "messenger-session"
    r1 = orch.handle_chat(ChatRequest(message="i want to know message on messenger", session_id=sid))
    assert r1.tool_results == []
    assert "log in yourself" in r1.reply.lower()
    assert "reply 'done'" in r1.reply.lower()

    r2 = orch.handle_chat(ChatRequest(message="done", session_id=sid))
    assert [r.tool for r in r2.tool_results] == ["ubuntu.exec"]
    assert r2.tool_results[0].ok is True
    assert orch.tools.calls[-1][1]["label"] == "Messenger"
    assert "Opened Messenger on Ubuntu" in r2.reply
    assert "I will not type passwords/2FA" in r2.reply


def test_run_ls_uses_exec_not_list_parser() -> None:
    orch = make_orchestrator()
    res = orch.handle_chat(ChatRequest(message="run ls -la on ubuntu", session_id="exec-ls-session"))
    assert [r.tool for r in res.tool_results] == ["ubuntu.exec"]
    assert orch.tools.calls[0][1]["command"] == "ls -la"


def test_chat_runs_shell_command_on_ubuntu() -> None:
    orch = make_orchestrator("I cannot run terminal commands")
    res = orch.handle_chat(ChatRequest(message="run echo hello on ubuntu", session_id="exec-session"))
    assert [r.tool for r in res.tool_results] == ["ubuntu.exec"]
    assert res.tool_results[0].ok is True
    assert orch.tools.calls[0][1]["command"] == "echo hello"
    assert res.reply.startswith("Ran on Ubuntu: `echo hello`")


def test_ubuntu_control_question_never_hallucinates_cannot() -> None:
    orch = make_orchestrator("I cannot control Ubuntu")
    res = orch.handle_chat(
        ChatRequest(message="i want to controll everything on that ubuntu", session_id="control-session")
    )
    assert res.tool_results == []
    assert res.reply.startswith("Yes. I can control Ubuntu from chat.")
    assert "cannot" not in res.reply.lower()


def test_chat_opens_app_without_hallucination() -> None:
    orch = make_orchestrator("I cannot open apps directly")
    res = orch.handle_chat(ChatRequest(message="open firefox", session_id="app-session"))
    assert [r.tool for r in res.tool_results] == ["ubuntu.exec"]
    assert res.tool_results[0].ok is True
    assert orch.tools.calls[-1][2] is True
    assert res.reply.startswith("Opened Firefox")


def test_chat_appends_poem_from_context() -> None:
    orch = make_orchestrator("I cannot modify files")
    sid = "append-session"
    orch._last_file[sid] = "~/note.txt"
    res = orch.handle_chat(
        ChatRequest(
            message="can you add more i want to add more paragraph can you add one raduam poeam please",
            session_id=sid,
        )
    )
    assert [r.tool for r in res.tool_results] == ["ubuntu.write"]
    assert res.tool_results[0].ok is True
    assert orch.tools.calls[0][0] == "ubuntu.read"
    assert orch.tools.calls[0][1]["path"] == "~/note.txt"
    write_call = orch.tools.calls[-1]
    assert write_call[0] == "ubuntu.write"
    assert write_call[1]["path"] == "~/note.txt"
    assert write_call[1]["append"] is False
    assert write_call[1]["content"].startswith("hello world\nnew line\n")
    assert "Raduam" in write_call[1]["content"]
    assert res.reply.startswith("Added to")


def test_chat_read_reports_verified_content_not_history() -> None:
    orch = make_orchestrator("The file contains only hello world")
    res = orch.handle_chat(
        ChatRequest(
            message="can you read file that note.txt can you tell me what inside of that file",
            session_id="read-session",
        )
    )
    assert [r.tool for r in res.tool_results] == ["ubuntu.read"]
    assert res.reply.startswith("Content of")
    assert "hello world\nnew line" in res.reply
    assert "only hello world" not in res.reply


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
