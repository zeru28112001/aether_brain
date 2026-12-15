from fastapi import APIRouter

from app.core.config import settings
from app.core.orchestrator import Orchestrator
from app.core.schemas import ChatRequest, ChatResponse, ToolCallRequest, ToolExecution
from app.llm.client import LLMClient
from app.memory.store import MemoryStore
from app.tools.mcp_client import MCPWorkerClient
from app.tools.registry import ToolRegistry

router = APIRouter()

_llm = LLMClient(settings)
_memory = MemoryStore(
    database_url=settings.database_url,
    backend=settings.memory_backend,
    embedding_provider_name=settings.embedding_provider,
    embedding_model=settings.embedding_model,
    embedding_dim=settings.embedding_dim,
    vector_enabled=settings.memory_vector_enabled,
)
_mcp = MCPWorkerClient(
    base_url=settings.mcp_worker_url,
    auth_token=settings.mcp_auth_token,
    timeout_s=settings.mcp_timeout_s,
)
_tools = ToolRegistry(mcp=_mcp)
_orchestrator = Orchestrator(
    llm=_llm,
    memory=_memory,
    memory_top_k=settings.memory_top_k,
    tools=_tools,
    tool_context={
        "model_provider": settings.model_provider,
        "model_id": settings.model_id,
        "memory_backend": _memory.backend,
    },
)


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "aether",
        "env": settings.env,
        "model_id": settings.model_id,
        "memory_backend": _memory.backend,
        "mcp_configured": _mcp.is_configured(),
    }


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    return _orchestrator.handle_chat(payload)


@router.get("/memory/status")
def memory_status() -> dict:
    return _memory.status()


@router.get("/mcp/status")
def mcp_status() -> dict:
    return _mcp.status()


@router.get("/tools")
def list_tools() -> dict:
    return {
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "source": t.source,
                "requires_approval": t.requires_approval,
                "input_schema": t.input_schema,
            }
            for t in _tools.list_tools()
        ]
    }


@router.post("/tools/call", response_model=ToolExecution)
def call_tool(payload: ToolCallRequest) -> ToolExecution:
    outcome = _tools.execute(
        payload.tool,
        payload.arguments,
        approved=payload.approved,
        context=_orchestrator.tool_context,
    )
    return ToolExecution(tool=outcome.tool, ok=outcome.ok, output=outcome.output, error=outcome.error)
