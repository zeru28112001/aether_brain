# AETHER (Scaffold)

Local-first AI brain scaffold based on the AETHER spec (`AETHER.pdf`).

## Current status
- FastAPI API (`/health`, `/chat`, `/memory/status`)
- Config via `.env`
- MLX-LM local generation with Ollama fallback
- Main Brain loop: intent, memory decision, planning, verification
- Memory: PostgreSQL exact + local vector hybrid (JSONB vectors, no server pgvector needed)
- Tools/MCP: local tool registry, MCP worker client, approval checks, tool-call endpoints
- Background runtime: durable SQLite job queue, scheduler, retry/backoff
- launchd scripts for autostart
- Basic tests

## Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,llm]"
cp .env.example .env
# install MLX-LM in your env if needed:
# python3 -m pip install -U mlx-lm
./scripts/run_server.sh
```

The server port comes from `AETHER_PORT` in `.env` (default `8000`).

## Endpoints
- `GET /health` - health check
- `POST /chat` - chat/orchestration entrypoint
- `GET /memory/status` - memory backend + embedding status
- `GET /mcp/status` - Ubuntu MCP worker connectivity
- `GET /tools` - list local + MCP tools
- `POST /tools/call` - execute a tool (set `approved: true` when required)
- `POST /jobs` - enqueue a background chat job
- `GET /jobs` / `GET /jobs/{id}` - inspect jobs
- `POST /jobs/{id}/retry` - manually retry a failed/dead job
- `GET /runtime/status` - scheduler state and job counts

## Next steps
1. Remote dashboard / monitoring UI
2. Myanmar LoRA fine-tuning with MLX-LM
3. Connect a real Ubuntu MCP worker

## Background runtime
Jobs are stored in SQLite (`.data/aether_jobs.sqlite3`) and processed by a
background thread with retry/backoff. `install_launchd.sh` reads `AETHER_PORT`
from `.env` (or the shell) when generating the service. To autostart on login:

```bash
./scripts/install_launchd.sh
```

Uninstall:

```bash
./scripts/uninstall_launchd.sh
```

Enqueue a job:

```bash
curl -X POST http://127.0.0.1:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"message":"check system status"}'

curl http://127.0.0.1:8000/jobs
curl http://127.0.0.1:8000/runtime/status
```

## Tools / MCP
Default tools are local and safe (`system.status`, `mcp.status`, `tools.list`).
MCP tools are discovered from `AETHER_MCP_WORKER_URL` when configured. A tool can
require approval via its spec; execution is blocked until `approved: true` is passed.

```bash
curl http://127.0.0.1:8000/tools
curl http://127.0.0.1:8000/mcp/status

curl -X POST http://127.0.0.1:8000/tools/call \
  -H "Content-Type: application/json" \
  -d '{"tool":"system.status","arguments":{}}'

# via chat
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"check ubuntu status"}'
```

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

## Myanmar LoRA training
Training data lives in `data/train.jsonl` and `data/valid.jsonl` (chat JSONL).
It combines AETHER-specific examples with a filtered subset of
[chuuhtetnaing/myanmar-instruction-tuning-dataset](https://huggingface.co/datasets/chuuhtetnaing/myanmar-instruction-tuning-dataset)
(credit to its original source datasets; see that dataset card for details).
Regenerate the mix with:

```bash
python3 scripts/prepare_myanmar_data.py
```

```bash
# 1. Add more natural Burmese instruction/response examples to data/*.jsonl
# 2. Train a small LoRA adapter
./scripts/train_lora_mlx.sh

# 3. Test the adapter directly
./scripts/test_lora_mlx.sh ./adapters/aether-mm-lora \
  "မင်္ဂလာပါ AETHER၊ မင်းကိုယ်တိုင်အကြောင်း မြန်မာလို ပြောပြပါ"
```

To use the adapter in the API:

```bash
# .env
AETHER_LORA_ADAPTER_PATH=./adapters/aether-mm-lora
```

Restart the server. `GET /health` will show `lora_adapter`. Clear the value to
go back to the base model. Adapters are ignored by git.
