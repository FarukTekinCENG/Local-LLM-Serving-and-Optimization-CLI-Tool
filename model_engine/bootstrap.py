from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SLIMSERVE_SOURCE = ROOT / "optim_v006_model_source"
RUNTIME_PROFILE_SOURCE = ROOT / "optim_v002_runtime_profiles"
NATIVE_BRIDGE_SOURCE = ROOT / "optim_v004_hf_bridge"


def ensure_repo_imports() -> None:
    """Expose frozen project modules without forcing a full package refactor."""
    for path in (SLIMSERVE_SOURCE, RUNTIME_PROFILE_SOURCE, NATIVE_BRIDGE_SOURCE):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
