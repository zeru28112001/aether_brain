# AETHER (Scaffold)

Local-first AI brain scaffold based on the AETHER spec (`AETHER.pdf`).

## Current status
- FastAPI skeleton (`/health`, `/chat`)
- Config via `.env`
- Placeholder LLM client (MLX-LM integration point)
- Placeholder orchestrator/agent/memory modules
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
- `POST /chat` - chat/orchestration entrypoint (placeholder response for now)

## Next steps
1. Wire MLX-LM 4B model in `app/llm/client.py`
2. Implement request understanding + planning loop in `app/core/orchestrator.py`
3. Add PostgreSQL + pgvector memory layer
4. Add MCP worker client for Ubuntu tools
5. Add scheduler/background runtime (`launchd`)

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
