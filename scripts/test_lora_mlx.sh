#!/usr/bin/env bash
set -euo pipefail

MODEL="${AETHER_MODEL_ID:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
ADAPTER_PATH="${1:-./adapters/aether-mm-lora}"
PROMPT="${2:-မင်္ဂလာပါ AETHER၊ မင်းကိုယ်တိုင်အကြောင်း မြန်မာလို ပြောပြပါ}"

python3 -m mlx_lm.generate \
  --model "$MODEL" \
  --adapter-path "$ADAPTER_PATH" \
  --prompt "$PROMPT" \
  --max-tokens 200
