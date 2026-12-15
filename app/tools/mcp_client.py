"""MCP worker client placeholder.

Planned responsibilities:
- discover tools from Ubuntu MCP server
- validate permissions/approvals
- execute tool calls and return structured results
"""


class MCPWorkerClient:
    def __init__(self, base_url: str = "", auth_token: str = "") -> None:
        self.base_url = base_url
        self.auth_token = auth_token

    def is_configured(self) -> bool:
        return bool(self.base_url)
