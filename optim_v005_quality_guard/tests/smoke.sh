#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

if python3 - <<'PY'
import importlib.util as u
raise SystemExit(0 if u.find_spec("torch") and u.find_spec("transformers") else 1)
PY
then
  python3 quality_guard.py --model HuggingFaceTB/SmolLM-135M --context-len 512 --max-new-tokens 32 --report-json reports/smoke_result.json
else
  python3 - <<'PY'
from compaction_policy import CompactionPolicy

policy = CompactionPolicy()
active, dropped = policy.select_active_indices(
    session_len=256,
    attention_scores=None,
    recent_window=32,
    prefix_protect=16,
    max_dead_ratio=0.30,
)
assert len(active) == 256
assert dropped == []
print("v005 lightweight policy smoke PASS (torch/transformers unavailable)")
PY
fi
echo "v005 smoke PASS"
