#!/usr/bin/env bash
set -euo pipefail

MODEL="${AETHER_MODEL_ID:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
DATA_DIR="${1:-./data}"
ADAPTER_PATH="${2:-./adapters/aether-mm-lora}"
ITERS="${AETHER_LORA_ITERS:-100}"

python3 -m mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data "$DATA_DIR" \
  --adapter-path "$ADAPTER_PATH" \
  --batch-size 1 \
  --iters "$ITERS" \
  --learning-rate 1e-5 \
  --steps-per-report 10 \
  --steps-per-eval 50 \
  --val-batches 10 \
  --max-seq-length 1024
