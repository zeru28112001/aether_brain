from __future__ import annotations

import base64
import json
import re
from urllib.parse import quote
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional

from app.core.schemas import (
    ChatRequest,
    ChatResponse,
    MemoryHit,
    PlanStep,
    ToolExecution,
    Understanding,
    Verification,
)
from app.llm.client import LLMClient
from app.memory.store import MemoryStore
from app.tools.registry import ToolRegistry


@dataclass
class Orchestrator:
    llm: LLMClient
    memory: Optional[MemoryStore] = None
    memory_top_k: int = 5
    tools: Optional[ToolRegistry] = None
    tool_context: dict[str, Any] = field(default_factory=dict)
    # Last approval-blocked tool call per session, retried when user says "approved".
    _pending_approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Last file path referenced per session, used for "add please on that file".
    _last_file: dict[str, str] = field(default_factory=dict)
    # Pending browser workflow (Messenger, etc.) waiting for user confirmation.
    _pending_workflows: dict[str, dict[str, Any]] = field(default_factory=dict)

    POEM = (
        "Raduam\n\n"
        "A quiet dawn above the river town,\n"
        "Where golden light rests soft upon the ground.\n"
        "The old bells ring, the morning breezes say:\n"
        "Remember love, and let the past have sway.\n\n"
        "— added by AETHER\n"
    )

    def _detect_intent(self, message: str) -> str:
        text = message.lower()
        if any(k in text for k in ["build", "create", "implement", "code", "fix", "setup", "install"]):
            return "build"
        if any(k in text for k in ["plan", "roadmap", "steps", "how should"]):
            return "plan"
        if any(k in text for k in ["remember", "previous", "last time", "continue", "my project", "what did we decide"]):
            return "memory"
        if any(k in text for k in ["status", "health", "version", "model", "ubuntu", "worker", "tools"]):
            return "system"
        return "chat"

    @staticmethod
    def _is_burmese(text: str) -> bool:
        return any(
            "\u1000" <= ch <= "\u109f" or "\ua9e0" <= ch <= "\ua9ff" or "\uaa60" <= ch <= "\uaa7f"
            for ch in text
        )

    @staticmethod
    def _is_bare_approval(message: str) -> bool:
        """True when the user is just approving a previously blocked tool call."""
        text = " ".join(message.strip().lower().split())
        if not text or len(text) > 40:
            return False
        return bool(
            re.fullmatch(
                r"(?:yes|ok|okay|sure|please|approved|approve|i approve|i confirm|confirmed|confirm|go ahead|do it|proceed|yes approved|yes confirmed|please do it|please proceed)[.! ]*",
                text,
            )
        )

    _FILE_PATH_RE = r"(?:~?/[\w./_-]+|\b[\w-]+(?:\.[\w-]+)+\b)"

    @staticmethod
    def _normalize_path(path: str) -> str:
        path = str(path).strip().strip('"\'`').strip()
        path = re.sub(r"[.,;:!?)\]]+$", "", path)
        if path and not path.startswith(("~", "/")):
            path = "~/" + path
        return path

    @classmethod
    def _parse_file_write(cls, msg: str) -> Optional[dict[str, Any]]:
        """Resolve a natural 'create/write file' request into ubuntu.write arguments."""
        path = ""
        content = ""
        m = re.search(
            rf"\b(?:create|make|new|add)\s+(?:a\s+)?file\s+(?:that\s+|called\s+|named\s+)?({cls._FILE_PATH_RE})\s*(?:and\s+)?(?:write|put|add|say|with|containing|that\s+says|says)\s+(.+?)(?:\s+(?:in|to|into)\s+(?:that|this|the)\s+file)?\s*$",
            msg,
            flags=re.I,
        )
        if m:
            path, content = m.group(1), m.group(2)
        else:
            m = re.search(
                rf"\b(?:write|save|put)\s+(.+?)\s+(?:to|into|in)\s+({cls._FILE_PATH_RE})(?:\s+(?:on|in)\s+ubuntu)?\s*$",
                msg,
                flags=re.I,
            )
            if m:
                content, path = m.group(1), m.group(2)
            else:
                m = re.search(
                    rf"\b(?:create|make|new)\s+(?:a\s+)?file\s+(?:called\s+|named\s+)?({cls._FILE_PATH_RE})\s+with\s+(.+?)\s*$",
                    msg,
                    flags=re.I,
                )
                if m:
                    path, content = m.group(1), m.group(2)
                else:
                    m = re.search(rf"\b(?:save|write)\s+(.+?)\s+as\s+({cls._FILE_PATH_RE})\s*$", msg, flags=re.I)
                    if m:
                        content, path = m.group(1), m.group(2)
                    else:
                        m = re.search(
                            rf"\b(?:create|make|new)\s+(?:an?\s+)?file\s+(?:called\s+|named\s+|that\s+)?({cls._FILE_PATH_RE})\s*$",
                            msg,
                            flags=re.I,
                        )
                        if not m:
                            return None
                        path, content = m.group(1), ""
        path = cls._normalize_path(path)
        content = content.strip().strip('"\'`')
        content = re.sub(r"\s+(?:in|to|into)\s+(?:that|this|the)\s+file\s*$", "", content, flags=re.I)
        content = re.sub(r"\s+(?:in|to|into)\s+it\s*$", "", content, flags=re.I)
        return {"path": path, "content": content, "append": False}

    @classmethod
    def _parse_file_read(cls, msg: str) -> Optional[str]:
        """Resolve 'read note.txt' / 'what is inside that file' to a path."""
        low = msg.lower()
        read_intent = any(
            k in low
            for k in [
                "read",
                "inside",
                "contents of",
                "content of",
                "show me",
                "display",
                "cat ",
                "open file",
                "what's in",
                "what is in",
            ]
        )
        if not read_intent:
            return None
        matches = re.findall(cls._FILE_PATH_RE, msg, flags=re.I)
        if not matches:
            return None
        return cls._normalize_path(str(matches[0])) or None

    @classmethod
    def _parse_file_append(cls, msg: str, last_path: str = "") -> Optional[dict[str, Any]]:
        """Resolve 'add something to note.txt' / 'add please' into ubuntu.write(append=True)."""
        low = msg.lower()
        if not any(k in low for k in ["add", "append", "insert", "include"]):
            return None
        path = ""
        content = ""
        m = re.search(
            rf"\b(?:add|append|insert)\s+(.+?)\s+(?:to|on|in|into)\s+({cls._FILE_PATH_RE})",
            msg,
            flags=re.I,
        )
        if m:
            content, path = m.group(1), m.group(2)
        else:
            m = re.search(
                rf"\b(?:add|append|insert)\s+(?:please\s+|just\s+|more\s+|another\s+|one\s+)*"
                rf"(?:a\s+)?(?:paragraph|poem|poeam|text|line|note|story|section\s*)?"
                rf"(?:\s*(?:to|on|in|into)\s+)?({cls._FILE_PATH_RE})",
                msg,
                flags=re.I,
            )
            if m:
                path = m.group(1)
            elif last_path and (
                re.search(r"\b(?:poem|poeam|paragraph|poetry|text|line)\b", low)
                or len(msg.strip().split()) <= 5
            ):
                path = last_path
            else:
                return None
        if content:
            content = content.strip()
            content = re.sub(
                r"^(?:please\s+|just\s+|one\s+|another\s+|more\s+|this\s+|that\s+|the following\s+|the\s+|a\s+|an\s+)+",
                "",
                content,
                flags=re.I,
            )
            content = content.strip().strip('"\'`').strip()
            content = re.sub(r"\s+please\s*$", "", content, flags=re.I)
            if re.fullmatch(r"(?:please|it|this|that|more|now|one|a|an)[.! ]*", content, flags=re.I):
                content = ""
        if not content or re.search(r"\b(?:poem|poeam|paragraph|poetry)\b", content, flags=re.I):
            content = cls.POEM
        path = cls._normalize_path(path)
        if not path:
            return None
        return {"path": path, "content": content, "append": True}

    APP_COMMANDS: ClassVar[dict[str, tuple[str, str]]] = {
        "firefox": ("Firefox", "firefox"),
        "chrome": ("Chrome", "google-chrome"),
        "google chrome": ("Chrome", "google-chrome"),
        "chromium": ("Chromium", "chromium"),
        "terminal": ("Terminal", "gnome-terminal"),
        "files": ("Files", "nautilus"),
        "file manager": ("Files", "nautilus"),
        "gedit": ("Text editor", "gedit"),
        "text editor": ("Text editor", "gedit"),
        "settings": ("Settings", "gnome-control-center"),
        "calculator": ("Calculator", "gnome-calculator"),
        "screenshot": ("Screenshot tool", "gnome-screenshot"),
    }

    @classmethod
    def _parse_app_control(cls, msg: str) -> Optional[dict[str, Any]]:
        """Turn 'open firefox' / 'open URL in firefox' into a safe ubuntu.exec call."""
        low = msg.lower()
        if not any(k in low for k in ["open ", "launch ", "start ", "run ", "close ", "quit ", "kill ", "exit "]):
            return None
        closing = bool(re.search(r"\b(?:close|quit|kill|exit)\b", low))
        url = ""
        url_match = re.search(r"https?://[^\s\"'`]+", msg, flags=re.I)
        if url_match:
            url = url_match.group(0)
        else:
            domain_match = re.search(
                r"\b(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s\"'`]*)?)\b",
                msg,
                flags=re.I,
            )
            if domain_match and re.search(r"\.(?:com|org|net|io|dev|edu|gov|co|app|ai|me)\b", domain_match.group(1), flags=re.I):
                url = "https://" + domain_match.group(1)
        if url:
            label = url
            argv = ["xdg-open", url]
            action = "opened"
        else:
            found = None
            for key in sorted(cls.APP_COMMANDS, key=len, reverse=True):
                if re.search(rf"\b{re.escape(key)}\b", low):
                    found = key
                    break
            if not found:
                return None
            label, binary = cls.APP_COMMANDS[found]
            if closing:
                argv = ["pkill", "-f", binary]
                action = "closed"
            else:
                argv = [binary]
                action = "opened"
        py = (
            "import subprocess; subprocess.Popen(["
            + ", ".join(json.dumps(a) for a in argv)
            + "], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
        )
        return {
            "name": "ubuntu.exec",
            "arguments": {"command": "python3 -c " + json.dumps(py), "label": label, "action": action},
            "approved": True,
        }

    SAFE_EXEC_COMMANDS: ClassVar[tuple[str, ...]] = (
        "ls", "pwd", "whoami", "uname", "echo", "date", "df", "free", "uptime",
        "pgrep", "ps", "head", "tail", "wc", "cat", "find", "id", "hostname",
        "env", "printenv", "which", "command",
    )

    @classmethod
    def _parse_exec_command(cls, msg: str) -> Optional[dict[str, Any]]:
        """Turn 'run X on ubuntu' into a real ubuntu.exec call (approval still required)."""
        text = msg.strip()
        match = re.match(
            r"^(?:can you\s+|could you\s+|please\s+)?"
            r"(?:run|execute|exec|shell|bash|sh|terminal|type)\s+(.+?)\s*$",
            text,
            flags=re.I,
        )
        if not match:
            return None
        command = match.group(1).strip()
        command = re.sub(r"\s+(?:approved|approve|confirmed|confirm)\s*$", "", command, flags=re.I)
        command = re.sub(r"\s+(?:please|for me|now)\s*$", "", command, flags=re.I)
        command = re.sub(r"\s+(?:on\s+)?ubuntu(?:\s+machine|\s+server)?\s*$", "", command, flags=re.I)
        command = command.strip().strip('"`\'').strip()
        if not command:
            return None
        first = command.split(maxsplit=1)[0].lower() if command else ""
        return {
            "name": "ubuntu.exec",
            "arguments": {"command": command},
            "approved": first in cls.SAFE_EXEC_COMMANDS,
        }

    @staticmethod
    def _is_ubuntu_control_question(message: str) -> bool:
        text = message.strip().lower()
        if not any(k in text for k in ["ubuntu", "that machine", "remote machine"]):
            return False
        if "?" not in text and not text.endswith("ubuntu"):
            return False
        return any(
            k in text
            for k in ["control", "controll", "everything", "what can you do", "open firefox", "run commands"]
        )

    @staticmethod
    def _is_bare_continue(message: str) -> bool:
        text = " ".join(message.strip().lower().split())
        if not text or len(text) > 60:
            return False
        return bool(
            re.fullmatch(
                r"(?:done|ok done|i'?m done|i am done|logged in|i logged in|continue|go on|proceed|ready|yes continue|done continue)[.! ]*",
                text,
            )
        )

    @staticmethod
    def _parse_messenger_workflow(msg: str) -> Optional[dict[str, Any]]:
        text = msg.strip()
        low = text.lower()
        if "messenger" not in low:
            return None
        # A plain 'open messenger' should be normal app control, not a read workflow.
        if re.fullmatch(r"(?:can you\s+|please\s+)?open\s+messenger(?:\s+on\s+ubuntu)?[.! ]*", low):
            return None
        # Only trigger for explicit read/check requests.
        if not any(k in low for k in ["read", "check", "show", "see", "look", "know", "message"]):
            return None
        target = ""
        m = re.search(r"\b(?:from|with|to)\s+([A-Za-z0-9 ._-]{2,60})", text, flags=re.I)
        if m:
            target = re.sub(r"\s+", " ", m.group(1)).strip(" .,:;!?")
            target = re.sub(r"^(?:know|see|check|read|show|look|my|the)\s+", "", target, flags=re.I).strip()
            target = re.sub(r"\b(?:on|in|messages?|chats?)\b.*$", "", target, flags=re.I).strip()
            if target.lower() in {"know", "see", "check", "read", "show", "look", "my", "the"}:
                target = ""
        unread = bool(re.search(r"\bunread\b", low))
        recent = 10
        m2 = re.search(r"\b(?:last|recent)\s+(\d{1,2})\b", low)
        if m2:
            recent = max(1, min(30, int(m2.group(1))))
        return {
            "kind": "messenger_read",
            "target": target,
            "unread_only": unread,
            "recent": recent,
            "url": "https://www.messenger.com/",
            "needs_login_confirm": True,
        }

    @staticmethod
    def _messenger_instructions(workflow: dict[str, Any]) -> str:
        target = str(workflow.get("target") or "").strip()
        unread = bool(workflow.get("unread_only"))
        recent = int(workflow.get("recent") or 10)
        scope = f"unread messages from {target}" if (unread and target) else (
            f"unread messages" if unread else (f"the last {recent} messages from {target}" if target else f"the last {recent} messages")
        )
        return (
            "I can help with Messenger on Ubuntu, but I need a safe scope.\n"
            f"Planned scope: {scope}.\n"
            "Steps I will follow:\n"
            "1. Check/open Messenger on Ubuntu (Firefox/web).\n"
            "2. You log in yourself if needed (I will not type passwords/2FA).\n"
            "3. Reply 'done' after login, then tell me which chat to read.\n\n"
            "Reply with one of these:\n"
            f"- 'done' (if already logged in) and I will open Messenger\n"
            "- or tell me: 'read unread from <name>' / 'read last 10 from <name>'"
        )

    SITE_URLS: ClassVar[dict[str, str]] = {
        "chatgpt": "https://chatgpt.com/",
        "messenger": "https://www.messenger.com/",
        "google": "https://www.google.com/",
        "github": "https://github.com/",
        "youtube": "https://www.youtube.com/",
        "gmail": "https://mail.google.com/",
        "whatsapp": "https://web.whatsapp.com/",
    }

    @classmethod
    def _find_site(cls, text: str) -> str:
        low = text.lower()
        for key in sorted(cls.SITE_URLS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(key)}\b", low):
                return key
        m = re.search(r"\b(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", low)
        if m:
            return m.group(1)
        return ""

    @classmethod
    def _site_url(cls, site: str, query: str = "") -> str:
        key = site.lower().strip()
        url = cls.SITE_URLS.get(key)
        if not url and "." in key:
            url = "https://" + key
        if not url:
            url = "https://www.google.com/"
        if key == "google" and query:
            return "https://www.google.com/search?q=" + quote(query)
        return url

    @staticmethod
    def _clean_browser_query(text: str) -> str:
        q = str(text or "").strip().strip('"`\'').strip()
        q = re.sub(r"^(?:type|search|for|to|please)\s+", "", q, flags=re.I)
        q = re.sub(r"\s+(?:on|in)\s+[a-z0-9.-]+\s*(?:on\s+ubuntu)?", "", q, flags=re.I)
        q = re.sub(r"\s+(?:and\s+)?search\s*$", "", q, flags=re.I)
        q = re.sub(r"\s+on\s+ubuntu\s*$", "", q, flags=re.I)
        q = re.sub(r"\s+please\s*$", "", q, flags=re.I)
        return q.strip(" .,:;!?->")

    @classmethod
    def _parse_browser_type_request(cls, msg: str) -> Optional[dict[str, Any]]:
        """Detect 'type X on chatgpt and search' but only ask, never run a bad shell command."""
        text = msg.strip()
        low = text.lower()
        if not any(k in low for k in ["type", "search"]):
            return None
        site = ""
        query = ""
        if "->" in text:
            left, right = text.split("->", 1)
            site = cls._find_site(left) or cls._find_site(right)
            query = right
        else:
            m = re.search(r"\btype\s+(.+?)\s+(?:on|in)\s+([a-z0-9.-]+)", text, flags=re.I)
            if m:
                query, site = m.group(1), m.group(2)
            else:
                m = re.search(r"\bsearch\s+(.+?)\s+(?:on|in)\s+([a-z0-9.-]+)", text, flags=re.I)
                if m:
                    query, site = m.group(1), m.group(2)
                else:
                    m = re.search(r"\btype\s+on\s+([a-z0-9.-]+)\s*->?\s*(.+)", text, flags=re.I)
                    if m:
                        site, query = m.group(1), m.group(2)
        if not site:
            site = cls._find_site(text)
        query = cls._clean_browser_query(query)
        if not site or not query:
            return None
        return {
            "kind": "browser_type",
            "site": site,
            "query": query,
            "url": cls._site_url(site, query),
            "needs_confirm": True,
        }

    @staticmethod
    def _browser_type_question(workflow: dict[str, Any]) -> str:
        site = str(workflow.get("site", "site"))
        query = str(workflow.get("query", ""))
        return (
            f"Do you want me to open {site.capitalize()} on Ubuntu and search for \"{query}\" there?\n"
            "I can open the page, but typing into a website needs browser automation "
            "(xdotool is not installed on Ubuntu). Reply 'yes' to open it, or tell me the exact text."
        )

    def _last_file_for(self, request: ChatRequest) -> str:
        """Find the file a short 'add please' refers to, even after a restart."""
        sid = request.session_id or ""
        path = self._last_file.get(sid, "")
        if path:
            return path
        for row in reversed(self._recent_messages(request)):
            matches = re.findall(self._FILE_PATH_RE, row.get("content", ""), flags=re.I)
            if matches:
                return self._normalize_path(str(matches[-1]))
        return ""

    @staticmethod
    def _looks_like_file_action(message: str) -> bool:
        """Detect an unfulfilled file action so we never fake success."""
        text = message.strip().lower()
        if not text or "?" in text:
            return False
        has_action = any(
            k in text
            for k in [
                "create", "make", "write", "save", "delete", "remove", "install",
                "add", "append", "read", "list files", "ls ",
            ]
        )
        has_target = bool(re.search(Orchestrator._FILE_PATH_RE, text))
        return has_action and has_target

    @staticmethod
    def _action_success_reply(tool_results: list[ToolExecution]) -> str:
        parts: list[str] = []
        for result in tool_results:
            if not result.ok:
                continue
            detail = ""
            if isinstance(result.output, dict):
                detail = str(
                    result.output.get("path")
                    or result.output.get("target")
                    or result.output.get("package")
                    or ""
                )
            parts.append(f"{result.tool}" + (f" ({detail})" if detail else ""))
        return "Done: " + ", ".join(parts) + "." if parts else "Done."

    def _needs_memory(self, intent: str, message: str) -> tuple[bool, str]:
        text = message.lower()
        memory_markers = [
            # Burmese recall markers
            "ငါကိုသိ",
            "သိလား",
            "မှတ်မိ",
            "မှတ်ထား",
            "အရင်က",
            "အရင်",
            "ပြောခဲ့",
            "ကျွန်တော့် project",
            "previous",
            "last time",
            "continue",
            "remember",
            "my project",
            "what did we decide",
            "what was",
            "what is my",
            "what's my",
            "whats my",
            "who am i",
            "do you remember",
            "do you know my",
            "again",
            "earlier",
            "before",
            "did we",
            "we decided",
            "remind me",
            "told you",
            "my favorite",
            "my name",
            "i like",
            "i prefer",
            "i am ",
            "i'm ",
        ]
        if intent == "memory":
            return True, "User requested context from prior work or decisions."
        for marker in memory_markers:
            if marker in text:
                return True, f"Message references prior context ('{marker}')."
        # Personal recall questions ("what color ... my ...?") often need memory.
        if "my " in text and any(k in text for k in ["what", "which", "who", "when", "where", "color", "name", "favorite", "favourite"]):
            return True, "Message asks about user-specific information."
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

    def _tool_calls(self, request: ChatRequest, understanding: Understanding) -> list[dict[str, Any]]:
        """Resolve tool calls from explicit metadata or simple request patterns."""
        metadata = request.metadata
        raw_calls: list[dict[str, Any]] = []

        explicit = metadata.get("tool_calls")
        if isinstance(explicit, list):
            for item in explicit:
                if isinstance(item, dict) and item.get("name"):
                    raw_calls.append(
                        {"name": str(item["name"]), "arguments": item.get("arguments") if isinstance(item.get("arguments"), dict) else {}}
                    )
        if isinstance(metadata.get("tool"), str) and metadata["tool"]:
            raw_calls.append(
                {"name": metadata["tool"], "arguments": metadata.get("arguments") if isinstance(metadata.get("arguments"), dict) else {}}
            )

        text = request.message.lower()
        if not raw_calls:
            app_call = self._parse_app_control(request.message.strip())
            append_args = None if app_call else self._parse_file_append(
                request.message.strip(), self._last_file_for(request)
            )
            read_path = self._parse_file_read(request.message.strip()) if not (app_call or append_args) else ""
            if app_call:
                raw_calls.append(app_call)
            elif append_args:
                raw_calls.append({"name": "ubuntu.write", "arguments": append_args})
            elif read_path:
                raw_calls.append({"name": "ubuntu.read", "arguments": {"path": read_path}})
            elif "ubuntu status" in text or "worker status" in text or "check mcp" in text:
                raw_calls.append({"name": "mcp.status", "arguments": {}})
            elif "list tools" in text or "available tools" in text or "what tools" in text:
                raw_calls.append({"name": "tools.list", "arguments": {}})
            elif understanding.intent == "system" and any(k in text for k in ["status", "health", "model"]):
                raw_calls.append({"name": "system.status", "arguments": {}})
            else:
                # Natural chat commands for MCP/local tools.
                # Examples:
                # - "run ubuntu ping"
                # - "ubuntu uname"
                # - "create folder on ubuntu ~/aether_test"
                # - "mkdir on ubuntu ~/aether_test"
                # - "run tool ubuntu.mkdir {\"path\":\"~/aether_test\"}"
                msg = request.message.strip()
                low = msg.lower()

                m = re.search(r"\b(?:run\s+)?ubuntu[ ._-]*(?:ping|test)\b", low)
                if m:
                    raw_calls.append({"name": "ubuntu.ping", "arguments": {}})
                else:
                    m = re.search(r"\b(?:run\s+)?ubuntu[ ._-]*(?:uname|system info|info)\b", low)
                    if m:
                        raw_calls.append({"name": "ubuntu.uname", "arguments": {}})
                    else:
                        # Write/create file content (Ubuntu worker is the default file target).
                        write_args = self._parse_file_write(msg)
                        if write_args:
                            raw_calls.append({"name": "ubuntu.write", "arguments": write_args})
                        else:
                            # List files/folders (including "ls for ubuntu")
                            m = re.search(r"\b(?:list|show|ls)\s+(?:files?|folders?|dirs?|directory|contents)?\s*(?:in|at|of|for)?\s*(?:ubuntu)?\s*(.*)$", msg, flags=re.I)
                            exec_hit = self._parse_exec_command(msg)
                            list_hit = bool(
                                m
                                and not exec_hit
                                and ("ubuntu" in low or "on ubuntu" in low or "in ubuntu" in low or "for ubuntu" in low)
                            )
                            if list_hit:
                                path = (m.group(1) or "~").strip().strip('"\'`')
                                path = re.sub(r"\s+(?:on|in|for)\s+ubuntu\s*$", "", path, flags=re.I)
                                path = re.sub(r"[\s.]+$", "", path) or "~"
                                raw_calls.append({"name": "ubuntu.list", "arguments": {"path": path, "long": False}})
                            else:
                                # Delete file/folder
                                m = re.search(r"\b(?:delete|remove|rm|erase)\s+(?:a\s+)?(?:file|folder|dir|directory)?\s*(?:on|in)?\s*ubuntu\s+(.+)$", msg, flags=re.I)
                                if not m:
                                    m = re.search(r"\bubuntu\s+(?:delete|remove|rm|erase)\s+(.+)$", msg, flags=re.I)
                                if not m:
                                    m = re.search(
                                        r"\b(?:delete|remove|rm|erase)\s+(?:the\s+)?(?:file|folder|dir|directory)?\s*(.+?)\s+(?:on|in|from)\s+ubuntu\b",
                                        msg,
                                        flags=re.I,
                                    )
                                if m:
                                    path = m.group(1).strip().strip('"\'`')
                                    path = re.sub(r"\s+(?:on|in|from)\s+ubuntu\b.*$", "", path, flags=re.I)
                                    path = re.sub(r"\b(?:approved|approve|confirmed|confirm)\b\s*$", "", path, flags=re.I)
                                    path = re.sub(r"\s+(?:file|folder|dir|directory)\s*$", "", path, flags=re.I)
                                    path = re.sub(r"^(?:the\s+)?(?:file|folder|dir|directory)\s+", "", path, flags=re.I)
                                    path = re.sub(r"[\s.]+$", "", path)
                                    if path and " " not in path:
                                        raw_calls.append({"name": "ubuntu.delete", "arguments": {"path": path}})
                                else:
                                    # Install package
                                    m = re.search(r"\b(?:install|apt install)\s+(?:package\s+)?(.+)$", msg, flags=re.I)
                                    if m and "ubuntu" in low:
                                        pkg = m.group(1).strip().strip('"\'`')
                                        pkg = re.sub(r"\s+(?:on|in)\s+ubuntu\b.*$", "", pkg, flags=re.I)
                                        pkg = re.sub(r"\b(?:approved|approve|confirmed|confirm)\b\s*$", "", pkg, flags=re.I)
                                        pkg = re.sub(r"[\s.]+$", "", pkg)
                                        if pkg:
                                            raw_calls.append({"name": "ubuntu.install", "arguments": {"package": pkg}})
                                    else:
                                        # Create folder
                                        m = re.search(
                                            r"\b(?:create|make)\s+(?:a\s+)?(?:folder|dir|directory)(?:\s+named)?\s+(?:on|in)\s+ubuntu\s+(.+)$",
                                            msg,
                                            flags=re.I,
                                        )
                                        if not m:
                                            m = re.search(
                                                r"\bubuntu\s+(?:create|make|mkdir)\s+(?:a\s+)?(?:folder|dir|directory)?(?:\s+named)?\s+(.+)$",
                                                msg,
                                                flags=re.I,
                                            )
                                        if not m:
                                            m = re.search(r"\b(?:mkdir|make dir)\s+(?:on\s+)?ubuntu\s+(.+)$", msg, flags=re.I)
                                        if m:
                                            path = m.group(1).strip().strip('"\'`')
                                            path = re.sub(r"[\s.]+$", "", path)
                                            if path:
                                                raw_calls.append({"name": "ubuntu.mkdir", "arguments": {"path": path}})

                # Generic explicit tool command: "run tool <name> <json args>"
                if not raw_calls:
                    m = re.search(r"^\s*(?:run\s+tool|tool)\s+([a-zA-Z0-9_.:-]+)\s*(.*)$", msg, flags=re.I | re.S)
                    if m:
                        name = m.group(1).strip()
                        arg_text = (m.group(2) or "").strip()
                        args: dict[str, Any] = {}
                        if arg_text:
                            try:
                                parsed = json.loads(arg_text)
                                if isinstance(parsed, dict):
                                    args = parsed
                            except Exception:
                                # simple key=value fallback (path=...)
                                kv = {}
                                for part in re.split(r"\s+", arg_text):
                                    if "=" in part:
                                        k,v = part.split("=",1)
                                        if k:
                                            kv[k] = v
                                if kv:
                                    args = kv
                                else:
                                    args = {"input": arg_text}
                        raw_calls.append({"name": name, "arguments": args})

                # Natural shell command: "run ls -la on ubuntu".
                if not raw_calls:
                    exec_call = self._parse_exec_command(msg)
                    if exec_call:
                        raw_calls.append(exec_call)

        approved_all = bool(metadata.get("approved", False))
        approved_names = set(metadata.get("approved_tools") or [])
        # Chat approval phrase: "approved", "i approve", "yes approved", "confirm".
        chat_approved = bool(
            re.search(
                r"\b(?:approved|approve|confirmed|confirm)\b", request.message, flags=re.I
            )
        )
        calls: list[dict[str, Any]] = []
        for call in raw_calls:
            name = call["name"]
            spec = self.tools.get_spec(name) if self.tools else None
            approved = approved_all or chat_approved or bool(call.get("approved")) or name in approved_names
            calls.append(
                {
                    "name": name,
                    "arguments": call["arguments"],
                    "approved": approved,
                    "requires_approval": bool(spec and spec.requires_approval),
                }
            )
        for call in calls:
            args = call.get("arguments") or {}
            path = args.get("path") or args.get("target")
            if path:
                self._last_file[request.session_id or ""] = self._normalize_path(str(path))
        return calls

    def _attach_tool_steps(self, plan: list[PlanStep], calls: list[dict[str, Any]]) -> list[PlanStep]:
        if not calls:
            return plan

        # Tool execution happens before the final response, so place tool steps
        # immediately before that final step instead of after it.
        insert_at = len(plan)
        anchor = None
        if plan and any(k in plan[-1].title.lower() for k in ["respond", "generate", "return"]):
            insert_at = len(plan) - 1
            anchor = plan[insert_at]
        previous = plan[insert_at - 1].id if insert_at > 0 else "0"
        next_num = len(plan) + 1

        for call in calls:
            blocked = call["requires_approval"] and not call["approved"]
            step = PlanStep(
                id=str(next_num),
                title=f"Execute tool: {call['name']}",
                agent="tool",
                tool=call["name"],
                depends_on=[previous] if previous else [],
                status="blocked" if blocked else "planned",
                expected_output="Tool result" if not blocked else "User approval required",
            )
            plan.insert(insert_at, step)
            insert_at += 1
            previous = step.id
            next_num += 1

        if anchor is not None and previous not in anchor.depends_on:
            anchor.depends_on.append(previous)

        # Renumber after insertion so IDs match displayed order.
        id_map = {step.id: str(i + 1) for i, step in enumerate(plan)}
        for step in plan:
            old_id = step.id
            step.id = id_map[old_id]
            step.depends_on = [id_map[d] for d in step.depends_on if d in id_map]
        return plan

    def _execute_tool_calls(self, calls: list[dict[str, Any]]) -> list[ToolExecution]:
        results: list[ToolExecution] = []
        for call in calls:
            if self.tools is None:
                results.append(
                    ToolExecution(
                        tool=call["name"],
                        ok=False,
                        error="Tool registry is not configured",
                    )
                )
                continue
            name = call["name"]
            args = call.get("arguments") or {}
            # Worker write may ignore "append"; do read+overwrite here so appends are reliable.
            if name == "ubuntu.write" and args.get("append"):
                path = args.get("path", "")
                read = self.tools.execute(
                    "ubuntu.read", {"path": path}, approved=call["approved"], context=self.tool_context
                )
                if not read.ok:
                    results.append(
                        ToolExecution(
                            tool="ubuntu.write",
                            ok=False,
                            error=f"Read failed before append: {read.error}",
                        )
                    )
                    continue
                existing = str(read.output.get("content", "")) if isinstance(read.output, dict) else ""
                combined = existing
                if combined and not combined.endswith("\n"):
                    combined += "\n"
                combined += str(args.get("content", ""))
                outcome = self.tools.execute(
                    "ubuntu.write",
                    {"path": path, "content": combined, "append": False},
                    approved=call["approved"],
                    context=self.tool_context,
                )
                results.append(
                    ToolExecution(tool=outcome.tool, ok=outcome.ok, output=outcome.output, error=outcome.error)
                )
                continue
            outcome = self.tools.execute(
                call["name"],
                call["arguments"],
                approved=call["approved"],
                context=self.tool_context,
            )
            results.append(
                ToolExecution(tool=outcome.tool, ok=outcome.ok, output=outcome.output, error=outcome.error)
            )
        return results

    def _update_tool_steps(self, plan: list[PlanStep], results: list[ToolExecution]) -> None:
        tool_steps = [s for s in plan if s.agent == "tool"]
        for step, result in zip(tool_steps, results):
            if result.ok:
                step.status = "completed"
            else:
                step.status = "blocked" if "approval required" in result.error.lower() else "failed"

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

        current = " ".join(request.message.strip().lower().split())
        hits = [
            MemoryHit(**row)
            for row in rows
            if " ".join(str(row.get("content", "")).strip().lower().split()) != current
        ]
        if not hits:
            warnings.append("Memory retrieval ran (hybrid) but no relevant memory was found.")
        return hits, warnings

    def _build_prompt(
        self,
        request: ChatRequest,
        understanding: Understanding,
        plan: list[PlanStep],
        memory_hits: list[MemoryHit],
        tool_results: list[ToolExecution],
    ) -> str:
        plan_lines = "\n".join([f"- {s.id}. {s.title} [{s.status}]" for s in plan[:8]])
        if memory_hits:
            mem_lines = "\n".join([f"- ({h.source}, score={h.score:.2f}) {h.content}" for h in memory_hits[:5]])
            memory_note = f"Relevant memory facts (background only, not dialogue to continue):\n{mem_lines}"
        elif understanding.requires_memory:
            memory_note = "Memory was requested, but no relevant memory was found."
        else:
            memory_note = "No memory retrieval needed."

        if tool_results:
            tool_lines = "\n".join(
                [
                    f"- {r.tool}: {'OK' if r.ok else 'FAILED'} {r.output if r.ok else r.error}"
                    for r in tool_results
                ]
            )
            tool_note = f"Tool results (verified facts; do not claim unexecuted actions):\n{tool_lines}"
        else:
            tool_note = "No tool calls were executed."

        missing = ", ".join(understanding.missing_info) if understanding.missing_info else "none"
        return (
            "You are AETHER Main Brain. Be concise and practical. "
            "Answer only the user's request. Do not invent tool results or completed actions. "
            "Treat memory and tool results as background facts, not a conversation to continue. "
            "Use those facts to answer the user's question directly. "
            "Do not invent details that are not present in the memory context, tool results, or request. "
            "Never say information was recorded or saved unless the user explicitly asked to save it.\n\n"
            f"Intent: {understanding.intent}\n"
            f"Context decision: {memory_note}\n"
            f"Tool decision: {tool_note}\n"
            f"Missing info: {missing}\n"
            f"Plan:\n{plan_lines}\n\n"
            f"User request: {request.message}"
        )

    def _build_burmese_system(
        self,
        memory_hits: list[MemoryHit],
        tool_results: list[ToolExecution],
    ) -> str:
        """Burmese answers work best with facts in the system role, like training data."""
        facts: list[str] = []
        if memory_hits:
            facts.append("Known facts: " + "; ".join(h.content.strip() for h in memory_hits[:5]))
        if tool_results:
            facts.append(
                "Verified results (already executed): "
                + "; ".join(
                    f"{r.tool}: {r.output if r.ok else r.error}" for r in tool_results[:5]
                )
            )
            facts.append("If a tool succeeded, say the action is done. Never say you cannot do it or tell the user to run it manually.")
        fact_block = ("\n" + "\n".join(facts)) if facts else ""
        return (
            "You are AETHER, a local-first AI assistant. Reply in clear, natural Burmese only. "
            "Be concise. Use the known facts below to answer the user's question directly. "
            "Do not invent details. If a fact is not available, say you do not know."
            + fact_block
        )

    def _verify(
        self,
        reply: str,
        understanding: Understanding,
        memory_hits: list[MemoryHit],
        tool_results: list[ToolExecution],
    ) -> Verification:
        checks = ["non_empty_reply"]
        if not reply.strip():
            return Verification(status="failed", checks=checks, notes="LLM returned empty reply")

        notes = []
        if understanding.requires_memory:
            checks.append("memory_retrieval_attempted")
            if memory_hits:
                checks.append("memory_context_injected")
                notes.append("Response generated with retrieved memory context.")
            else:
                notes.append("Memory retrieval attempted; no relevant context found.")

        if tool_results:
            checks.append("tool_execution_attempted")
            if all(r.ok for r in tool_results):
                checks.append("tool_execution_passed")
                notes.append("All planned tool calls succeeded.")
                return Verification(status="passed", checks=checks, notes=" ".join(notes))
            checks.append("tool_execution_failed")
            notes.append("One or more tool calls failed or need approval.")
            return Verification(status="failed", checks=checks, notes=" ".join(notes))

        if notes:
            return Verification(status="passed", checks=checks, notes=" ".join(notes))
        return Verification(status="passed", checks=checks, notes="Basic response checks passed.")

    def _extract_memory_facts(self, message: str) -> list[tuple[str, str]]:
        """Return (kind, fact) pairs worth persisting as long-term memory."""
        raw = message.strip()
        text = " ".join(raw.split())
        low = text.lower()
        facts: list[tuple[str, str]] = []

        # Explicit remember requests.
        m = re.search(r"\bremember(?:\s+(?:this|that))?\s*[:,-]?\s+(.+)$", text, flags=re.I)
        if m:
            fact = m.group(1).strip().rstrip(".! ")
            if fact:
                facts.append(("fact", fact))

        # Clear personal preferences / identity statements.
        pref_patterns = [
            r"\bmy\s+favorite\s+[a-z0-9 _-]+\s+(?:is|=)\s+[^.?!]+",
            r"\bmy\s+favourite\s+[a-z0-9 _-]+\s+(?:is|=)\s+[^.?!]+",
            r"\bmy\s+name\s+is\s+[^.?!]+",
            r"\bmy\s+project(?:\s+name)?\s+is\s+[^.?!]+",
            r"\bi\s+(?:prefer|like|love|hate)\s+[^.?!]+",
            r"\bi\s+am\s+[^.?!]+",
            r"\bi'm\s+[^.?!]+",
        ]
        for pat in pref_patterns:
            for match in re.finditer(pat, text, flags=re.I):
                fact = match.group(0).strip().rstrip(".! ")
                # Skip long assistant-like/complex utterances.
                if 3 <= len(fact) <= 160:
                    facts.append(("fact", fact))

        # Fallback: store short, declarative first-person/project statements.
        if not facts:
            is_question = "?" in low
            starts_like_fact = low.startswith(("my ", "i ", "i'm ", "we ", "our "))
            has_fact_cue = any(k in low for k in [" is ", " are ", " =", " prefer ", " like ", " love ", " hate ", " use ", " using "])
            if (not is_question) and starts_like_fact and has_fact_cue and len(text) <= 180:
                facts.append(("episodic", text))

        # Deduplicate preserving order.
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for kind, fact in facts:
            key = " ".join(fact.lower().split())
            if not key or key in seen:
                continue
            seen.add(key)
            out.append((kind, fact))
        return out

    def _remember_interaction(self, request: ChatRequest, reply: str, understanding: Understanding) -> None:
        if self.memory is None or not self.memory.enabled:
            return
        content = request.message.strip()
        metadata: dict[str, Any] = {
            "intent": understanding.intent,
            "assistant_reply": reply[:500],
        }
        if request.session_id:
            metadata["session_id"] = request.session_id
        try:
            # Store session chat history for same-session recall.
            if request.session_id:
                self.memory.add_message(request.session_id, "user", content, metadata={"intent": understanding.intent})
                self.memory.add_message(request.session_id, "assistant", reply, metadata={"intent": understanding.intent})

            # Store explicit/clear user facts for cross-session recall.
            facts = self._extract_memory_facts(content)
            if facts:
                for kind, fact in facts:
                    meta = {**metadata, "source_type": "user_fact", "raw_message": content[:500]}
                    self.memory.remember(content=fact, kind=kind, metadata=meta)
            # Do not store arbitrary questions as long-term facts.
        except Exception:
            pass

    def _recent_messages(self, request: ChatRequest) -> list[dict[str, str]]:
        if not request.session_id or self.memory is None or not self.memory.enabled:
            return []
        try:
            rows = self.memory.get_recent_messages(request.session_id, limit=10)
        except Exception:
            return []
        out: list[dict[str, str]] = []
        for row in rows:
            role = str(row.get("role", "user"))
            if role not in {"user", "assistant"}:
                continue
            content = str(row.get("content", "")).strip()
            if content:
                out.append({"role": role, "content": content})
        return out

    def _build_system_prompt(self, memory_hits: list[MemoryHit], tool_results: list[ToolExecution]) -> str:
        facts: list[str] = []
        if memory_hits:
            facts.append("Known facts from memory: " + "; ".join(h.content.strip() for h in memory_hits[:5]))
        if tool_results:
            tool_lines = [f"{r.tool}: {r.output if r.ok else r.error}" for r in tool_results[:5]]
            facts.append(
                "TOOL RESULTS (authoritative - these actions already happened): "
                + "; ".join(tool_lines)
            )
            facts.append(
                "If a tool result is ok, state plainly that the action was completed. "
                "Never say you cannot do the action, never say it is only a suggestion, and never tell the user to run the command manually. "
                "Do not claim an action was done if the tool result is not ok. "
                "Ignore earlier assistant messages that said 'I cannot execute system commands' if a tool result shows the action succeeded; the tool result is authoritative."
            )
        fact_block = ("\n" + "\n".join(facts)) if facts else ""
        return (
            "You are AETHER, a local-first AI assistant. Primary language is English. "
            "Be clear, concise, practical, and correct. Do the task the user asked for. "
            "Answer direct questions directly. If the user asks a yes/no question, give the yes/no answer first, then a brief explanation. "
            "Use conversation history when the user refers to earlier messages. "
            "Use known facts/tool results when relevant. Do not invent facts, memory, or tool results. "
            "If information is missing or unclear, say so briefly or ask one focused question. "
            "If the user writes in Burmese or mixes Burmese and English, understand it and reply naturally; "
            "reply in English by default unless the user asks for Burmese."
            + fact_block
        )

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        understanding = self._assess_request(request)
        plan = self._build_plan(understanding)
        memory_hits, memory_warnings = self._retrieve_memory(request, understanding)

        # A bare "approved" reply re-runs the last blocked call for this session.
        session_key = request.session_id or ""
        pending = self._pending_approvals.get(session_key) if self._is_bare_approval(request.message) else None
        retried_approval = False
        if pending:
            tool_calls = [
                {
                    "name": c["name"],
                    "arguments": c["arguments"],
                    "approved": True,
                    "requires_approval": bool(c.get("requires_approval", True)),
                }
                for c in pending.get("calls", [])
                if c.get("name")
            ]
            retried_approval = bool(tool_calls)
            self._pending_approvals.pop(session_key, None)
        else:
            # A new command supersedes any older pending approval.
            self._pending_approvals.pop(session_key, None)
            workflow = self._pending_workflows.get(session_key)
            if workflow and (self._is_bare_continue(request.message) or self._is_bare_approval(request.message)):
                wf = self._pending_workflows.pop(session_key, None) or {}
                if wf.get("kind") == "browser_type":
                    url = str(wf.get("url", "https://www.google.com/"))
                    site = str(wf.get("site", "site"))
                    py = (
                        "import subprocess; subprocess.Popen([\"xdg-open\", "
                        + json.dumps(url)
                        + "], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
                    )
                    label = site.capitalize()
                else:
                    py = r'''
import json, shutil, subprocess, os
url = "https://www.messenger.com/"
candidates = ["messenger", "caprine", "facebook-messenger"]
found = next((c for c in candidates if shutil.which(c)), None)
if not found:
    for c in ["/snap/bin/messenger", "/snap/bin/caprine"]:
        if os.path.exists(c):
            found = c
            break
if found:
    subprocess.Popen([found], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(json.dumps({"opened":"app","target":found}))
else:
    subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(json.dumps({"opened":"web","target":url}))
'''.strip()
                    label = "Messenger"
                encoded = base64.b64encode(py.encode("utf-8")).decode("ascii")
                tool_calls = [{
                    "name": "ubuntu.exec",
                    "arguments": {
                        "command": "python3 -c " + json.dumps(
                            "import base64; exec(base64.b64decode(" + json.dumps(encoded) + ").decode())"
                        ),
                        "label": label,
                        "action": "opened",
                    },
                    "approved": True,
                    "requires_approval": False,
                }]
                continued_workflow = wf
            else:
                new_wf = self._parse_browser_type_request(request.message)
                if not new_wf:
                    new_wf = self._parse_messenger_workflow(request.message)
                if new_wf:
                    self._pending_workflows[session_key] = new_wf
                    question = (
                        self._browser_type_question(new_wf)
                        if new_wf.get("kind") == "browser_type"
                        else self._messenger_instructions(new_wf)
                    )
                    llm_result = type("R", (), {"text": question, "model_id": "deterministic", "used_fallback": False})()
                    plan = self._attach_tool_steps(plan, [])
                    verification = self._verify(llm_result.text, understanding, memory_hits, [])
                    self._remember_interaction(request, llm_result.text, understanding)
                    warnings = list(memory_warnings)
                    if understanding.missing_info:
                        warnings.append("Request may be missing details: " + ", ".join(understanding.missing_info))
                    return ChatResponse(
                        reply=llm_result.text,
                        intent=understanding.intent,
                        used_memory=bool(memory_hits),
                        understanding=understanding,
                        plan=plan,
                        verification=verification,
                        memory_hits=memory_hits,
                        tool_results=[],
                        warnings=warnings,
                    )
                self._pending_workflows.pop(session_key, None)
                tool_calls = self._tool_calls(request, understanding)
                continued_workflow = None

        plan = self._attach_tool_steps(plan, tool_calls)
        tool_results = self._execute_tool_calls(tool_calls)
        self._update_tool_steps(plan, tool_results)

        history = self._recent_messages(request)
        # Avoid duplicating the current user message if it was already stored.
        if history and history[-1].get("role") == "user" and history[-1].get("content") == request.message.strip():
            history = history[:-1]

        if self._is_burmese(request.message):
            system_prompt = self._build_burmese_system(memory_hits, tool_results)
            messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": request.message}]
            llm_result = self.llm.generate(request.message, system=system_prompt, messages=messages)
        else:
            system_prompt = self._build_system_prompt(memory_hits, tool_results)
            messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": request.message}]
            llm_result = self.llm.generate(request.message, system=system_prompt, messages=messages)

        # Deterministic reply for approval-blocked tool calls (avoids hallucinated success).
        approval_blocked = [r for r in tool_results if (not r.ok and "approval required" in (r.error or "").lower())]
        if approval_blocked:
            blocked_calls = [
                call
                for call, result in zip(tool_calls, tool_results)
                if not result.ok and "approval required" in (result.error or "").lower()
            ]
            self._pending_approvals[session_key] = {
                "calls": blocked_calls,
                "message": request.message.strip(),
            }
        if approval_blocked and not any(r.ok for r in tool_results):
            names = ", ".join(r.tool for r in approval_blocked)
            llm_result.text = (
                f"Approval required: {names}. "
                f"I did not run it. Just reply 'approved' and I will run it, "
                f"or re-send the command with 'approved' at the end "
                f"(example: '{request.message.strip()} approved')."
            )
        elif retried_approval and tool_results and all(r.ok for r in tool_results):
            parts: list[str] = []
            for call, result in zip(tool_calls, tool_results):
                detail = ""
                args = call.get("arguments") or {}
                if isinstance(result.output, dict):
                    detail = str(
                        result.output.get("path")
                        or result.output.get("target")
                        or result.output.get("package")
                        or ""
                    )
                if not detail:
                    detail = str(args.get("path") or args.get("target") or args.get("package") or "")
                parts.append(f"{result.tool}" + (f" ({detail})" if detail else ""))
            llm_result.text = "Approved and done: " + ", ".join(parts) + "."
        elif self._is_bare_approval(request.message) and not retried_approval and not tool_results:
            llm_result.text = (
                "There is nothing waiting for approval. Send the command again and I will ask "
                "if approval is needed."
            )
        elif not tool_calls and self._is_ubuntu_control_question(request.message):
            llm_result.text = (
                "Yes. I can control Ubuntu from chat. I can create, read, write, append, and delete files, "
                "install packages, open or close apps, and run commands. Try 'open firefox' or "
                "'run ls -la on ubuntu'. Destructive actions need you to reply 'approved'."
            )
        elif not tool_calls and not retried_approval and self._looks_like_file_action(request.message):
            llm_result.text = (
                "I did not execute that action because I could not resolve a tool from the request. "
                "Try: 'write hello world to ~/note.txt on ubuntu' or 'create file note.txt with hello world'."
            )
        elif any(r.ok for r in tool_results):
            low_reply = llm_result.text.lower()
            if any(
                marker in low_reply
                for marker in [
                    "cannot execute",
                    "can't execute",
                    "cannot directly",
                    "cannot open external",
                    "cannot interact",
                    "cannot type",
                    "i cannot",
                    "run this in your terminal",
                    "run the command manually",
                    "manually",
                ]
            ):
                llm_result.text = self._action_success_reply(tool_results)

        # File reads must report the verified file contents, never chat-history guesses.
        read_ok = [r for r in tool_results if r.tool == "ubuntu.read" and r.ok]
        read_failed = [r for r in tool_results if r.tool == "ubuntu.read" and not r.ok]
        if 'continued_workflow' in locals() and continued_workflow:
            if continued_workflow.get("kind") == "browser_type":
                url = str(continued_workflow.get("url", ""))
                query = str(continued_workflow.get("query", ""))
                if tool_results and all(r.ok for r in tool_results):
                    llm_result.text = (
                        f"Opened {url} on Ubuntu.\n"
                        f"I did not type into the page. xdotool is not installed, so I cannot reliably type there. "
                        f"Please type \"{query}\" in the site's box, or reply 'install xdotool' if you want me to try browser automation."
                    )
                else:
                    llm_result.text = f"I could not open {url} on Ubuntu. Check the worker and try again."
            elif tool_results and all(r.ok for r in tool_results):
                target = str(continued_workflow.get("target") or "").strip()
                scope = f"unread messages from {target}" if continued_workflow.get("unread_only") and target else (
                    f"last {int(continued_workflow.get('recent') or 10)} messages from {target}" if target else "the messages you asked for"
                )
                llm_result.text = (
                    "Opened Messenger on Ubuntu (https://www.messenger.com/).\n"
                    f"Next: in Firefox, log in yourself if needed, open the right chat, then tell me exactly: "
                    f"'read {scope}'. I will not type passwords/2FA."
                )
            else:
                llm_result.text = "I could not open Messenger on Ubuntu. Check the Ubuntu worker/app and try again."
        elif read_ok:
            blocks: list[str] = []
            seen_paths: set[str] = set()
            for result in read_ok:
                output = result.output if isinstance(result.output, dict) else {}
                path = str(output.get("path", ""))
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                content = str(output.get("content", ""))
                heading = f"Content of {path}:" if path else "File content:"
                blocks.append(f"{heading}\n```\n{content}\n```")
            llm_result.text = "\n\n".join(blocks)
        elif read_failed:
            llm_result.text = "Could not read file: " + "; ".join(
                r.error or "unknown error" for r in read_failed
            )
        else:
            append_ok = [
                (call, result)
                for call, result in zip(tool_calls, tool_results)
                if result.ok
                and isinstance(call.get("arguments"), dict)
                and call["arguments"].get("append")
            ]
            if append_ok:
                paths: list[str] = []
                for call, result in append_ok:
                    output = result.output if isinstance(result.output, dict) else {}
                    path = str(
                        output.get("path")
                        or (call.get("arguments") or {}).get("path", "")
                    )
                    if path and path not in paths:
                        paths.append(path)
                llm_result.text = "Added to " + ", ".join(paths) + "."
            else:
                exec_failed = [
                    (call, result)
                    for call, result in zip(tool_calls, tool_results)
                    if result.tool == "ubuntu.exec"
                    and isinstance(result.output, dict)
                    and result.output.get("returncode") not in (0, None)
                ]
                if exec_failed:
                    blocks: list[str] = []
                    for call, result in exec_failed:
                        command = str((call.get("arguments") or {}).get("command", ""))
                        output = result.output if isinstance(result.output, dict) else {}
                        code = output.get("returncode")
                        detail = str(output.get("stderr", "")).strip() or str(output.get("stdout", "")).strip()
                        line = f"Command failed (exit {code}): `{command}`"
                        if detail:
                            line += "\n```\n" + detail + "\n```"
                        blocks.append(line)
                    llm_result.text = "\n\n".join(blocks) + "\nI did not complete that action."
                else:
                    app_ok = [
                        call
                        for call, result in zip(tool_calls, tool_results)
                        if result.ok
                        and isinstance(call.get("arguments"), dict)
                        and call["arguments"].get("label")
                    ]
                    if app_ok:
                        actions: list[str] = []
                        for call in app_ok:
                            args = call["arguments"]
                            actions.append(
                                f"{str(args.get('action', 'opened')).capitalize()} {args.get('label', 'app')}"
                            )
                        llm_result.text = " and ".join(actions) + " on Ubuntu."
                    else:
                        exec_ok = [
                            (call, result)
                            for call, result in zip(tool_calls, tool_results)
                            if result.ok
                            and result.tool == "ubuntu.exec"
                            and isinstance(call.get("arguments"), dict)
                            and call["arguments"].get("command")
                            and not call["arguments"].get("label")
                        ]
                        if exec_ok:
                            blocks: list[str] = []
                            for call, result in exec_ok:
                                command = str(call["arguments"]["command"])
                                output = result.output if isinstance(result.output, dict) else {}
                                stdout = str(output.get("stdout", "")).strip()
                                code = output.get("returncode", 0)
                                line = "Ran on Ubuntu: `" + command + "`"
                                if stdout:
                                    line += "\n```\n" + stdout + "\n```"
                                if code not in (0, None):
                                    line += f"\nExit code: {code}"
                                blocks.append(line)
                            llm_result.text = "\n\n".join(blocks)

        verification = self._verify(llm_result.text, understanding, memory_hits, tool_results)
        self._remember_interaction(request, llm_result.text, understanding)

        warnings: list[str] = []
        warnings.extend(memory_warnings)
        if understanding.missing_info:
            warnings.append("Request may be missing details: " + ", ".join(understanding.missing_info))
        if llm_result.used_fallback:
            warnings.append("LLM fallback active: install/configure local model runtime.")
        for result in tool_results:
            if not result.ok:
                warnings.append(f"Tool execution failed: {result.tool}: {result.error}")

        return ChatResponse(
            reply=llm_result.text,
            intent=understanding.intent,
            used_memory=bool(memory_hits),
            understanding=understanding,
            plan=plan,
            verification=verification,
            memory_hits=memory_hits,
            tool_results=tool_results,
            warnings=warnings,
        )
