#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

echo "=== Running HF Smoke Test ==="
python3 run.py --model HuggingFaceTB/SmolLM-135M --max-new-tokens 16 --context-window 512
echo "HF Smoke Test passed!"
