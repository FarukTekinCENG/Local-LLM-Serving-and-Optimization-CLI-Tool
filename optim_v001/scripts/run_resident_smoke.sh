#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "${PY}" ]; then
  echo "Missing virtualenv. Running auto installer first."
  "${ROOT_DIR}/scripts/auto_install.sh"
fi

PYTHONPATH="${ROOT_DIR}" "${PY}" "${ROOT_DIR}/benchmarks/resident_concurrency_test.py" \
  --model HuggingFaceTB/SmolLM-135M \
  --context 2048 \
  --max-new-tokens 64 \
  --max-sessions 8 \
  --min-context-len 1024 \
  --out "${ROOT_DIR}/resident_smoke_results.json"
