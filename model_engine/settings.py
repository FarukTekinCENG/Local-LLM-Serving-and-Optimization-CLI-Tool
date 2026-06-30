from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .bootstrap import ROOT


CONFIG_DIR = ROOT / "config"
PRESET_FILE = CONFIG_DIR / "engine_presets.json"
BENCHMARK_SUITE_FILE = CONFIG_DIR / "benchmark_suite.json"
MODEL_CATALOG_FILE = CONFIG_DIR / "model_catalog.json"


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
