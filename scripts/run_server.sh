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
mkdir -p "$PROJECT_DIR/.data/logs"
# Combined server output; dedicated errors also go to .data/logs/aether.error.log
exec python3 -m uvicorn app.main:app --host "$HOST" --port "$PORT" \
  --log-level info \
  --access-log \
  >> "$PROJECT_DIR/.data/logs/server.log" 2>&1
