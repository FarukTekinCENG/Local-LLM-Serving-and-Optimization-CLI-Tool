#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python3 quality_guard.py --model HuggingFaceTB/SmolLM-135M --context-len 512 --max-new-tokens 32 --report-json reports/smoke_result.json
echo "v005 smoke PASS"
