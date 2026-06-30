from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bootstrap import ensure_repo_imports, ROOT
from .settings import PRESET_FILE, load_json

ensure_repo_imports()

from slimprofiles.planner import load_profiles, plan  # type: ignore


RUNTIME_PROFILE_FILE = (
    ROOT / "optim_v002_runtime_profiles" / "profiles" / "runtime_profiles.tsv"
)


@dataclass(frozen=True)
class OptimizationPreset:
    name: str
    description: str
    backend_defaults: Dict[str, Any]
    config_patch: Dict[str, Any]
    benchmark_tags: List[str]
    experimental: bool = False


def _preset_data() -> Dict[str, Any]:
    return load_json(PRESET_FILE)


def load_presets() -> Dict[str, OptimizationPreset]:
    presets = {}
    for raw in _preset_data()["presets"]:
        presets[raw["name"]] = OptimizationPreset(
            name=raw["name"],
            description=raw["description"],
            backend_defaults=raw.get("backend_defaults", {}),
            config_patch=raw.get("config_patch", {}),
            benchmark_tags=raw.get("benchmark_tags", []),
            experimental=bool(raw.get("experimental", False)),
        )
    return presets


def optimization_inventory() -> List[Dict[str, Any]]:
    return list(_preset_data()["optimization_inventory"])


def list_runtime_profiles() -> Dict[str, Any]:
    return load_profiles(Path(RUNTIME_PROFILE_FILE))


def pick_runtime_profile(mode: str, backend: str, vram_mib: int, explicit: Optional[str]):
    profiles = list_runtime_profiles()
    if explicit:
        if explicit not in profiles:
            raise KeyError(f"Unknown runtime profile: {explicit}")
        return profiles[explicit]
    planner_backend = "hf" if backend == "hf" else "llama_cpp"
    return plan(profiles, mode=mode, backend=planner_backend, vram_mib=vram_mib)
