from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from app.tools.mcp_client import MCPWorkerClient, ToolResult, ToolSpec


@dataclass
class LocalTool:
    spec: ToolSpec
    handler: Any  # callable(arguments: dict) -> Any


class ToolRegistry:
    """Unified local + MCP tool registry with simple approval checks."""

    def __init__(self, mcp: Optional[MCPWorkerClient] = None) -> None:
        self.mcp = mcp or MCPWorkerClient()
        self._local: dict[str, LocalTool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register_local(
            ToolSpec(
                name="system.status",
                description="Return local AETHER/MCP configuration status.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                source="local",
                requires_approval=False,
            ),
            self._tool_system_status,
        )
        self.register_local(
            ToolSpec(
                name="mcp.status",
                description="Check Ubuntu MCP worker connectivity.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                source="local",
                requires_approval=False,
            ),
            self._tool_mcp_status,
        )
        self.register_local(
            ToolSpec(
                name="tools.list",
                description="List available local and MCP tools.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                source="local",
                requires_approval=False,
            ),
            self._tool_list,
        )

    def register_local(self, spec: ToolSpec, handler) -> None:
        self._local[spec.name] = LocalTool(spec=spec, handler=handler)

    def _tool_system_status(self, arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return {
            "service": "aether",
            "model_provider": context.get("model_provider"),
            "model_id": context.get("model_id"),
            "memory_backend": context.get("memory_backend"),
            "mcp": self.mcp.status(),
        }

    def _tool_mcp_status(self, arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return self.mcp.status()

    def _tool_list(self, arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "source": t.source,
                    "requires_approval": t.requires_approval,
                }
                for t in self.list_tools()
            ]
        }

    def list_tools(self) -> list[ToolSpec]:
        tools = [lt.spec for lt in self._local.values()]
        try:
            tools.extend(self.mcp.list_tools())
        except Exception:
            # MCP discovery failure is non-fatal; local tools still work.
            pass
        # de-dupe by name, prefer local
        seen: set[str] = set()
        out: list[ToolSpec] = []
        for t in tools:
            if t.name in seen:
                continue
            seen.add(t.name)
            out.append(t)
        return out

    def get_spec(self, name: str) -> Optional[ToolSpec]:
        if name in self._local:
            return self._local[name].spec
        for t in self.list_tools():
            if t.name == name:
                return t
        return None

    def execute(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        approved: bool = False,
        context: Optional[dict[str, Any]] = None,
    ) -> ToolResult:
        args = arguments or {}
        spec = self.get_spec(name)
        if spec is None:
            # Unknown tools are blocked. Discover them first via GET /tools.
            return ToolResult(ok=False, tool=name, error=f"Unknown tool: {name}")

        if spec.requires_approval and not approved:
            return ToolResult(
                ok=False,
                tool=name,
                error="Approval required before executing this tool",
                output={"requires_approval": True, "tool": name},
            )

        if name in self._local:
            try:
                output = self._local[name].handler(args, context or {})
                return ToolResult(ok=True, tool=name, output=output)
            except Exception as e:
                return ToolResult(ok=False, tool=name, error=f"{type(e).__name__}: {e}")

        # MCP tool
        return self.mcp.call_tool(name, args)
