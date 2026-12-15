# AETHER (Scaffold)

Local-first AI brain scaffold based on the AETHER spec (`AETHER.pdf`).

## Current status
- FastAPI API (`/health`, `/chat`, `/memory/status`)
- Config via `.env`
- MLX-LM local generation with Ollama fallback
- Main Brain loop: intent, memory decision, planning, verification
- Memory: PostgreSQL exact + local vector hybrid (JSONB vectors, no server pgvector needed)
- Basic tests

## Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,llm]"
cp .env.example .env
# install MLX-LM in your env if needed:
# python3 -m pip install -U mlx-lm
PYTHONPATH=. uvicorn app.main:app --reload
```

## Endpoints
- `GET /health` - health check
- `POST /chat` - chat/orchestration entrypoint
- `GET /memory/status` - memory backend + embedding status

## Next steps
1. MCP worker client for Ubuntu tools
2. Tool execution + approval flow
3. Scheduler/background runtime (`launchd`)
4. Myanmar LoRA fine-tuning with MLX-LM

## Memory
Default embedding provider is `auto`: uses `sentence-transformers` when installed,
otherwise a dependency-free local hash embedder. Vectors are stored in Postgres
as JSONB, so the server does not need the `pgvector` extension.

```bash
# .env
AETHER_DATABASE_URL=postgresql://postgres:password@localhost:5432/aether
AETHER_MEMORY_BACKEND=auto
AETHER_MEMORY_TOP_K=5
AETHER_MEMORY_VECTOR_ENABLED=true
AETHER_EMBEDDING_PROVIDER=auto
AETHER_EMBEDDING_DIM=256
```

Check status:
```bash
curl http://127.0.0.1:8000/memory/status
```

## LLM runtime
Default is **MLX-LM** (for local Apple Silicon inference / LoRA fine-tuning path).

```bash
# .env
AETHER_MODEL_PROVIDER=mlx
AETHER_MODEL_ID=mlx-community/Qwen3-4B-Instruct-2507-4bit
```

Smoke test (downloads/loads model on first run):
```bash
PYTHONPATH=. python3 scripts/smoke_llm.py
```

### Optional: Ollama fallback
If MLX model download is blocked, you can switch temporarily:
```bash
# .env
AETHER_MODEL_PROVIDER=ollama
AETHER_MODEL_ID=qwen2.5:latest
AETHER_OLLAMA_BASE_URL=http://127.0.0.1:11434
```
Then run `PYTHONPATH=. python3 scripts/smoke_ollama.py`.
