from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    backend: str
    mode: str
    context_length: int
    parallel: int
    batch_size: int
    ubatch_size: int
    flash_attn: str
    cache_type_k: str
    cache_type_v: str
    fit_target_mib: int
    cache_reuse: int
    context_shift: str
    env: str
    notes: str

    @property
    def slot_context(self) -> int:
        if self.parallel <= 0:
            return self.context_length
        return self.context_length // self.parallel

    def llama_cpp_args(self, model_path: str, host: str, port: int, alias: Optional[str] = None) -> List[str]:
        args = [
            "llama-server",
            "--host",
            host,
            "--port",
            str(port),
            "--no-webui",
            "--model",
            model_path,
            "--ctx-size",
            str(self.context_length),
            "--parallel",
            str(self.parallel),
            "--batch-size",
            str(self.batch_size),
            "--ubatch-size",
            str(self.ubatch_size),
            "--flash-attn",
            self.flash_attn,
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
            "--gpu-layers",
            "auto",
            "--fit",
            "on",
            "--fit-target",
            str(self.fit_target_mib),
            "--perf",
            "--cont-batching",
        ]
        if alias:
            args.extend(["--alias", alias])
        if self.context_shift == "on":
            args.append("--context-shift")
        if self.cache_reuse > 0:
            args.extend(["--cache-reuse", str(self.cache_reuse)])
        return args

    def hf_config_patch(self) -> Dict[str, object]:
        # HuggingFace does not use llama.cpp KV type flags directly. The useful
        # translation is policy intent: max context target, expected parallelism,
        # and whether prompt/prefix reuse should be prioritized.
        return {
            "mode": self.mode,
            "context_length": self.context_length,
            "parallel_target": self.parallel,
            "slot_context": self.slot_context,
            "prefer_flash_attention": self.flash_attn == "on",
            "prefer_prompt_cache": self.cache_reuse > 0,
            "kv_precision_hint": f"{self.cache_type_k}/{self.cache_type_v}",
            "context_shift": self.context_shift == "on",
        }


def _parse_tsv(lines: Iterable[str]) -> List[RuntimeProfile]:
    profiles: List[RuntimeProfile] = []
    header = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "|" in line and "name|" in line:
                header = [x.strip() for x in line.lstrip("#").split("|")]
            continue
        if header is None:
            raise ValueError("profile TSV is missing a # header row")
        values = [x.strip() for x in line.split("|")]
        if len(values) != len(header):
            raise ValueError(f"bad profile row: {line}")
        row = dict(zip(header, values))
        profiles.append(
            RuntimeProfile(
                name=row["name"],
                backend=row["backend"],
                mode=row["mode"],
                context_length=int(row["context_length"]),
                parallel=int(row["parallel"]),
                batch_size=int(row["batch_size"]),
                ubatch_size=int(row["ubatch_size"]),
                flash_attn=row["flash_attn"],
                cache_type_k=row["cache_type_k"],
                cache_type_v=row["cache_type_v"],
                fit_target_mib=int(row["fit_target_mib"]),
                cache_reuse=int(row["cache_reuse"]),
                context_shift=row["context_shift"],
                env=row["env"],
                notes=row["notes"],
            )
        )
    return profiles


def load_profiles(path: Path) -> Dict[str, RuntimeProfile]:
    profiles = _parse_tsv(path.read_text(encoding="utf-8").splitlines())
    return {profile.name: profile for profile in profiles}


def _score(profile: RuntimeProfile, mode: str, vram_mib: int, backend: str) -> int:
    score = 0
    if profile.mode == mode:
        score += 1000
    if profile.backend == backend:
        score += 100
    if profile.fit_target_mib <= max(256, int(vram_mib * 0.15)):
        score += 25
    if mode == "throughput":
        score += profile.parallel * 10 + profile.context_length // 4096
    elif mode == "capacity":
        score += profile.context_length // 1024 - profile.parallel
    else:
        score += min(profile.context_length // 1024, 24) + profile.parallel
    return score


def plan(profiles: Dict[str, RuntimeProfile], mode: str, backend: str, vram_mib: int) -> RuntimeProfile:
    candidates = [p for p in profiles.values() if p.backend in {backend, "any"}]
    if not candidates:
        raise ValueError(f"no profiles for backend={backend}")
    return max(candidates, key=lambda p: _score(p, mode, vram_mib, backend))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", default=str(Path(__file__).resolve().parents[1] / "profiles" / "runtime_profiles.tsv"))
    parser.add_argument("--mode", choices=["throughput", "capacity", "balanced"], default="throughput")
    parser.add_argument("--backend", choices=["llama_cpp", "hf"], default="llama_cpp")
    parser.add_argument("--vram-mib", type=int, default=4096)
    parser.add_argument("--model", default="/path/to/model.gguf")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18092)
    parser.add_argument("--alias", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    profiles = load_profiles(Path(args.profiles))
    selected = plan(profiles, args.mode, args.backend, args.vram_mib)
    payload = {
        "selected": asdict(selected),
        "slot_context": selected.slot_context,
        "env": {"GGML_CUDA_FORCE_MMQ": "1"} if selected.env == "MMQ" else {},
        "llama_cpp_args": selected.llama_cpp_args(args.model, args.host, args.port, args.alias)
        if args.backend == "llama_cpp"
        else None,
        "hf_config_patch": selected.hf_config_patch() if args.backend == "hf" else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"selected={selected.name}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
