from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.orchestrator import Orchestrator
from app.core.schemas import (
    ChatRequest,
    ChatResponse,
    JobRequest,
    JobStatus,
    ToolCallRequest,
    ToolExecution,
)
from app.llm.client import LLMClient
from app.memory.store import MemoryStore
from app.runtime.jobs import JobStore
from app.runtime.scheduler import JobScheduler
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

_job_store = JobStore(settings.jobs_db_path)


def _chat_job_handler(job: dict) -> dict:
    payload = job["payload"]
    request = ChatRequest(
        message=payload["message"],
        session_id=payload.get("session_id"),
        metadata=payload.get("metadata") or {},
    )
    response = _orchestrator.handle_chat(request)
    return response.model_dump()


_scheduler = JobScheduler(
    store=_job_store,
    handler=_chat_job_handler,
    poll_interval_s=settings.job_poll_interval_s,
    enabled=settings.runtime_enabled,
)


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "aether",
        "env": settings.env,
        "model_id": settings.model_id,
        "lora_adapter": settings.lora_adapter_path or None,
        "memory_backend": _memory.backend,
        "mcp_configured": _mcp.is_configured(),
        "runtime_enabled": settings.runtime_enabled,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    return _orchestrator.handle_chat(payload)


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, limit: int = 50) -> dict:
    messages = _memory.get_recent_messages(session_id, limit=limit)
    return {"session_id": session_id, "messages": messages}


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


@router.post("/jobs", response_model=JobStatus, status_code=202)
def enqueue_job(payload: JobRequest) -> JobStatus:
    job_payload = payload.model_dump(exclude={"max_attempts"})
    job_id = _job_store.enqueue("chat", job_payload, max_attempts=payload.max_attempts)
    job = _job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=500, detail="Job was not persisted")
    return JobStatus(**job)


@router.get("/jobs", response_model=list[JobStatus])
def list_jobs(limit: int = 20) -> list[JobStatus]:
    return [JobStatus(**job) for job in _job_store.list(limit=limit)]


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str) -> JobStatus:
    job = _job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(**job)


@router.post("/jobs/{job_id}/retry", response_model=JobStatus)
def retry_job(job_id: str) -> JobStatus:
    if not _job_store.retry(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = _job_store.get(job_id)
    assert job is not None
    return JobStatus(**job)


@router.get("/runtime/status")
def runtime_status() -> dict:
    return {
        "enabled": settings.runtime_enabled,
        "scheduler_running": _scheduler.running,
        "poll_interval_s": settings.job_poll_interval_s,
        "jobs_db_path": settings.jobs_db_path,
        "counts": _job_store.counts(),
    }
