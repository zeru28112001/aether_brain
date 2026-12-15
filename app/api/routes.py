from fastapi import APIRouter

from app.core.config import settings
from app.core.orchestrator import Orchestrator
from app.core.schemas import ChatRequest, ChatResponse
from app.llm.client import LLMClient

router = APIRouter()

_llm = LLMClient(settings)
_orchestrator = Orchestrator(llm=_llm)


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "aether",
        "env": settings.env,
        "model_id": settings.model_id,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    return _orchestrator.handle_chat(payload)
