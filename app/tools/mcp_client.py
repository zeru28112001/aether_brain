from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import httpx


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    source: str = "mcp"  # mcp|local
    requires_approval: bool = False


@dataclass
class ToolResult:
    ok: bool
    tool: str
    output: Any = None
    error: str = ""


class MCPWorkerClient:
    """HTTP MCP-worker client placeholder.

    Expected (future) worker endpoints:
    - GET  /tools            -> {"tools": [{"name":..., "description":..., "input_schema":...}]}
    - POST /tools/call       -> {"ok": true, "output": ...} or {"ok": false, "error": ...}
    - GET  /health           -> {"status":"ok", ...}
    """

    def __init__(self, base_url: str = "", auth_token: str = "", timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token
        self.timeout_s = timeout_s

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def status(self) -> dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "reachable": False}
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.get(self.base_url + "/health", headers=self._headers())
                resp.raise_for_status()
                data = resp.json() if resp.content else {}
            return {"configured": True, "reachable": True, "health": data}
        except Exception as e:
            return {"configured": True, "reachable": False, "error": f"{type(e).__name__}: {e}"}

    def list_tools(self) -> list[ToolSpec]:
        if not self.is_configured():
            return []
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.get(self.base_url + "/tools", headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        tools = []
        for item in data.get("tools", []):
            if not isinstance(item, dict) or not item.get("name"):
                continue
            tools.append(
                ToolSpec(
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    input_schema=item.get("input_schema") if isinstance(item.get("input_schema"), dict) else {},
                    source="mcp",
                    requires_approval=bool(item.get("requires_approval", False)),
                )
            )
        return tools

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> ToolResult:
        if not self.is_configured():
            return ToolResult(ok=False, tool=name, error="MCP worker is not configured")
        payload = {"name": name, "arguments": arguments or {}}
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(self.base_url + "/tools/call", json=payload, headers=self._headers())
                resp.raise_for_status()
                data = resp.json() if resp.content else {}
        except Exception as e:
            return ToolResult(ok=False, tool=name, error=f"{type(e).__name__}: {e}")
        if isinstance(data, dict) and data.get("ok") is False:
            return ToolResult(ok=False, tool=name, error=str(data.get("error", "tool call failed")), output=data.get("output"))
        if isinstance(data, dict) and "output" in data:
            return ToolResult(ok=True, tool=name, output=data.get("output"))
        return ToolResult(ok=True, tool=name, output=data)
