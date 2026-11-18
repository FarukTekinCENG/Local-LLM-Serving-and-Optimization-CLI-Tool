#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# --- llama-server / vendor otomatik keşif (patch_llama_server.py) ---
import os as _os
import shutil as _shutil
from pathlib import Path as _Path


def _resolve_llama_server():
    """llama-server binary yolu: env -> PATH -> fallback."""
    for _var in ("MODEL_ENGINE_LLAMA_SERVER", "LLAMA_SERVER_PATH", "LLAMA_SERVER"):
        _val = _os.environ.get(_var)
        if _val and _os.path.isfile(_val) and _os.access(_val, _os.X_OK):
            return _Path(_val)
    _found = _shutil.which("llama-server")
    if _found:
        return _Path(_found)
    return _Path.home() / ".lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.23.1/llama-server"


def _resolve_llama_dir():
    """llama.cpp dizini: env -> llama-server parent."""
    _val = _os.environ.get("MODEL_ENGINE_LLAMA_DIR")
    if _val:
        return _Path(_val)
    return _resolve_llama_server().parent


def _resolve_llama_vendor():
    """CUDA vendor dizini: env -> fallback."""
    for _var in ("MODEL_ENGINE_CUDA_VENDOR", "LLAMA_CUDA_VENDOR"):
        _val = _os.environ.get(_var)
        if _val:
            return _Path(_val)
    return _Path.home() / ".lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1"
# --- /otomatik keşif ---



ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(__file__).resolve().parent / "reports"
MODEL = Path.home() / ".lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf"
SERVER = _resolve_llama_server()
VENDOR = _resolve_llama_vendor()
MODEL_SOURCE = ROOT / "optim_v006_model_source"
if str(MODEL_SOURCE) not in sys.path:
    sys.path.insert(0, str(MODEL_SOURCE))

LMSTUDIO_REFS = {
    "single_textonly_cuda_tok_s": 19.57,
    "throughput_best_p4_q8_tok_s": 70.60070400614474,
    "unified_v002_best_p6_q4_tok_s": 82.196567,
    "capacity_5x_context": 81920,
    "capacity_probe_context": 131072,
}

PROMPTS = [
    "Write exactly 120 words explaining why local language models are useful for privacy and low-latency workflows.",
    "Explain in one concise paragraph how KV cache affects long-context inference throughput.",
    "Summarize why GPU-only inference benchmarks must reject CPU fallback results.",
    "Write a short technical note about continuous batching for local LLM serving.",
    "Explain the tradeoff between q4 and q8 KV cache precision in practical serving.",
    "Describe how prompt-cache reuse improves repeated-context chat latency.",
]


def run_cmd(cmd: List[str], cwd: Path = ROOT, timeout: int = 120, env: Dict[str, str] | None = None) -> Dict[str, Any]:
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "output": proc.stdout[-6000:],
    }


def gpu_gate() -> Dict[str, Any]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{VENDOR}:{SERVER.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    checks = {
        "nvidia_smi": run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], env=env),
        "llama_server_version": run_cmd([str(SERVER), "--version"], env=env),
    }
    ok = (
        checks["nvidia_smi"]["returncode"] == 0
        and checks["llama_server_version"]["returncode"] == 0
        and "failed to initialize CUDA" not in checks["llama_server_version"]["output"]
    )
    return {"ok": ok, "checks": checks}


def native_smokes() -> Dict[str, Any]:
    tests = {
        "v003_cpp_core": ["bash", "optim_v003_cpp_core/tests/smoke.sh"],
        "v004_hf_bridge": ["python3", "optim_v004_hf_bridge/tests/smoke.py"],
        "v005_quality_guard": ["bash", "optim_v005_quality_guard/tests/smoke.sh"],
        "v009_kv_offload": ["bash", "optim_v009_kv_offload/tests/smoke.sh"],
    }
    return {name: run_cmd(cmd, timeout=180) for name, cmd in tests.items()}


def make_engine(context: int, kv: str, parallel: int, port: int):
    from slimserve import Engine, EngineConfig

    cfg = EngineConfig(
        model_path=str(MODEL),
        backend="llama_server",
        context_window=context,
        max_sessions=parallel,
        kv_quantization=kv,
        flash_attention=True,
        require_gpu=True,
        server_port=port,
        server_batch_size=2048,
        server_ubatch_size=512,
        server_fit=True,
        server_fit_target_mib=384,
        server_fit_min_context=4096,
        server_context_shift=True,
        server_cache_prompt=True,
        server_cache_reuse=256,
        server_cache_ram_mib=8192,
        server_kv_unified=True,
        server_cache_idle_slots=True,
        layer_skip_enabled=False,
    )
    return Engine(str(MODEL), config=cfg)


def run_single_benchmark(context: int, kv: str, port: int, runs: int, max_tokens: int) -> Dict[str, Any]:
    from slimserve.adapters.base import GenerateResult

    results: List[GenerateResult] = []
    with make_engine(context, kv, 1, port) as engine:
        engine.generate("Warm up in one short sentence.", max_new_tokens=16, temperature=0.1)
        for i in range(runs):
            result = engine.generate(PROMPTS[i % len(PROMPTS)], max_new_tokens=max_tokens, temperature=0.1, top_p=0.9)
            results.append(result)
        stats = engine.memory_stats()

    speeds = [r.tokens_per_sec for r in results]
    return {
        "mode": "single",
        "context": context,
        "kv": kv,
        "parallel": 1,
        "runs": runs,
        "max_tokens": max_tokens,
        "mean_tok_s": round(statistics.mean(speeds), 3),
        "min_tok_s": round(min(speeds), 3),
        "max_tok_s": round(max(speeds), 3),
        "total_generated_tokens": sum(r.tokens_generated for r in results),
        "mean_latency_sec": round(statistics.mean([r.elapsed_sec for r in results]), 3),
        "memory_stats": stats,
    }


def run_parallel_benchmark(context: int, kv: str, parallel: int, port: int, max_tokens: int) -> Dict[str, Any]:
    with make_engine(context, kv, parallel, port) as engine:
        engine.generate("Warm up in one short sentence.", max_new_tokens=16, temperature=0.1)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(
                    engine.generate,
                    PROMPTS[i % len(PROMPTS)],
                    max_tokens,
                    0.1,
                    0.9,
                    f"parallel_{i}",
                )
                for i in range(parallel)
            ]
            results = [f.result() for f in futures]
        wall = time.perf_counter() - started
        stats = engine.memory_stats()

    generated = sum(r.tokens_generated for r in results)
    per_request = [r.tokens_per_sec for r in results]
    return {
        "mode": "parallel",
        "context": context,
        "kv": kv,
        "parallel": parallel,
        "max_tokens": max_tokens,
        "wall_sec": round(wall, 3),
        "aggregate_tok_s": round(generated / max(wall, 1e-6), 3),
        "mean_request_tok_s": round(statistics.mean(per_request), 3),
        "min_request_tok_s": round(min(per_request), 3),
        "max_request_tok_s": round(max(per_request), 3),
        "total_generated_tokens": generated,
        "memory_stats": stats,
    }


def compare(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for result in results:
        if result["mode"] == "single":
            value = result["mean_tok_s"]
            ref = LMSTUDIO_REFS["single_textonly_cuda_tok_s"]
            label = "LM Studio single text-only CUDA"
        else:
            value = result["aggregate_tok_s"]
            if result["parallel"] >= 6 and result["kv"] == "q4_0":
                ref = LMSTUDIO_REFS["unified_v002_best_p6_q4_tok_s"]
                label = "LM Studio unified_v002 p6 q4"
            else:
                ref = LMSTUDIO_REFS["throughput_best_p4_q8_tok_s"]
                label = "LM Studio throughput-best p4 q8"
        rows.append(
            {
                "mode": result["mode"],
                "context": result["context"],
                "kv": result["kv"],
                "parallel": result["parallel"],
                "slimserve_tok_s": value,
                "lmstudio_ref": label,
                "lmstudio_tok_s": ref,
                "ratio_vs_lmstudio": round(value / ref, 4),
            }
        )
    return rows


def write_markdown(report: Dict[str, Any], path: Path) -> None:
    feature_rows = []
    if report["results"]:
        coverage = report["results"][0]["memory_stats"].get("feature_coverage", {})
        labels = {
            "engine_api": "Engine API path",
            "gpu_only_gate": "GPU-only gate",
            "llama_cpp_flash_attention": "llama.cpp flash attention",
            "llama_cpp_kv_quantization": "llama.cpp KV quantization",
            "llama_cpp_continuous_batching": "llama.cpp continuous batching",
            "llama_cpp_context_shift": "llama.cpp context shift",
            "llama_cpp_prompt_cache_reuse": "llama.cpp prompt-cache reuse",
            "native_cpp_policy_core_controls_real_kv": "Native C++ policy controls real KV",
            "hf_attention_mass_compaction": "HF attention-mass compaction",
            "residual_layer_skip": "Residual-stability layer skip",
        }
        for key, label in labels.items():
            feature_rows.append((label, coverage.get(key, False)))

    lines = [
        "# SlimServe GPU Benchmark Report",
        "",
        f"Timestamp: `{report['timestamp']}`",
        "",
        "## GPU Gate",
        "",
        f"- Pass: `{report['gpu_gate']['ok']}`",
        f"- NVIDIA: `{report['gpu_gate']['checks']['nvidia_smi']['output'].strip()}`",
        "",
        "## Native Smokes",
        "",
        "| Component | Pass |",
        "|---|---:|",
    ]
    for name, result in report.get("native_smokes", {}).items():
        lines.append(f"| {name} | `{result.get('returncode') == 0}` |")
    lines.extend([
        "",
        "## Engine vs LM Studio",
        "",
        "| Mode | Context | KV | Parallel | SlimServe tok/s | LM Studio ref | LM Studio tok/s | Ratio |",
        "|---|---:|---|---:|---:|---|---:|---:|",
    ])
    for row in report["comparison"]:
        lines.append(
            f"| {row['mode']} | {row['context']} | {row['kv']} | {row['parallel']} | "
            f"{row['slimserve_tok_s']} | {row['lmstudio_ref']} | {row['lmstudio_tok_s']} | "
            f"{row['ratio_vs_lmstudio']} |"
        )
    lines.extend(
        [
            "",
            "## Feature Coverage In This Run",
            "",
            "| Feature | Active |",
            "|---|---:|",
        ]
    )
    for label, active in feature_rows:
        lines.append(f"| {label} | `{active}` |")

    if report["results"]:
        profile = report["results"][0]["memory_stats"].get("server_profile", {})
        lines.extend(
            [
                "",
                "## llama-server Profile",
                "",
                f"- Batch / ubatch: `{profile.get('batch_size')}` / `{profile.get('ubatch_size')}`",
                f"- Fit: `{profile.get('fit')}`, target MiB: `{profile.get('fit_target_mib')}`, min ctx: `{profile.get('fit_min_context')}`",
                f"- Context shift: `{profile.get('context_shift')}`",
                f"- Prompt cache reuse: `{profile.get('cache_reuse')}`",
                f"- Cache RAM MiB: `{profile.get('cache_ram_mib')}`",
                f"- Unified KV: `{profile.get('kv_unified')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Single-session SlimServe should be compared to LM Studio single text-only CUDA.",
            "- Parallel SlimServe should be compared to LM Studio aggregate throughput profiles.",
            "- CPU fallback is not allowed; a failed GPU gate invalidates the run.",
            "- This GGUF run validates the Engine API plus llama.cpp runtime features, not the native C++ compaction policy on real GGUF KV memory.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")

    gate = gpu_gate()
    smokes = native_smokes()
    if not gate["ok"]:
        report = {"timestamp": timestamp, "gpu_gate": gate, "native_smokes": smokes, "results": [], "comparison": []}
        json_path = REPORT_DIR / f"{timestamp}-gpu-benchmark.json"
        md_path = REPORT_DIR / f"{timestamp}-gpu-benchmark.md"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_markdown(report, md_path)
        print("GPU gate failed; benchmark aborted.")
        return 2

    results = [
        run_single_benchmark(context=4096, kv="q4_0", port=18201, runs=3, max_tokens=128),
        run_parallel_benchmark(context=16384, kv="q8_0", parallel=4, port=18202, max_tokens=128),
        run_parallel_benchmark(context=24576, kv="q4_0", parallel=6, port=18203, max_tokens=128),
    ]
    report = {
        "timestamp": timestamp,
        "model": str(MODEL),
        "lmstudio_refs": LMSTUDIO_REFS,
        "gpu_gate": gate,
        "native_smokes": smokes,
        "results": results,
        "comparison": compare(results),
    }
    json_path = REPORT_DIR / f"{timestamp}-gpu-benchmark.json"
    md_path = REPORT_DIR / f"{timestamp}-gpu-benchmark.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, md_path)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "comparison": report["comparison"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
