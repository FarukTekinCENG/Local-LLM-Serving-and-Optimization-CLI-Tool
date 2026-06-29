#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python3 bench_performance.py --model HuggingFaceTB/SmolLM-135M --max-tokens 16 --report-json reports/smoke_perf_report.json
echo "v007 smoke PASS"
