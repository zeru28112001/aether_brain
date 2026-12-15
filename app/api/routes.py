from fastapi import APIRouter

from app.core.config import settings
from app.core.orchestrator import Orchestrator
from app.core.schemas import ChatRequest, ChatResponse
from app.llm.client import LLMClient
from app.memory.store import MemoryStore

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
_orchestrator = Orchestrator(llm=_llm, memory=_memory, memory_top_k=settings.memory_top_k)


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "aether",
        "env": settings.env,
        "model_id": settings.model_id,
        "memory_backend": _memory.backend,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    return _orchestrator.handle_chat(payload)


@router.get("/memory/status")
def memory_status() -> dict:
    return _memory.status()
