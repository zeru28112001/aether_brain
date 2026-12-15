#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJECT_DIR"

PORT="${AETHER_PORT:-}"
if [ -z "$PORT" ] && [ -f .env ]; then
  PORT="$(grep -E '^AETHER_PORT=' .env | head -1 | cut -d= -f2- | tr -d '"')"
fi
PORT="${PORT:-8000}"
HOST="${AETHER_HOST:-127.0.0.1}"

export PYTHONPATH="$PROJECT_DIR"
exec python3 -m uvicorn app.main:app --host "$HOST" --port "$PORT"
