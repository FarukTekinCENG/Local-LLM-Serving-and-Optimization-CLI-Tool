#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL="${SLIMSERVE_TEST_GGUF:-${HOME}/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf}"
PORT="${SLIMSERVE_TEST_PORT:-18161}"
PYTHON_BIN="$(cd .. && pwd)/venv/bin/python"

nvidia-smi >/dev/null

PYTHONPATH=. "${PYTHON_BIN}" run.py \
  --backend llama_server \
  --model "${MODEL}" \
  --prompt "Yapay zeka nedir? Tek cumleyle acikla." \
  --max-new-tokens 16 \
  --temperature 0.1 \
  --context-window 4096 \
  --kv-quant q4_0 \
  --max-sessions 1 \
  --server-port "${PORT}"
