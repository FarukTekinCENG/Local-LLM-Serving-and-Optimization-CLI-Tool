from __future__ import annotations

import concurrent.futures
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bootstrap import ensure_repo_imports
from .reporting import (
    make_vega_lite_specs,
    next_run_dir,
    write_csv,
    write_dashboard,
    write_json,
    write_markdown_summary,
    write_ndjson,
)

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


ensure_repo_imports()

from slimserve import Engine, EngineConfig  # type: ignore
from slimserve.adapters.hf_loading import (  # type: ignore
    build_hf_model_kwargs,
    load_hf_causal_lm_with_fallback,
    select_hf_input_device,
    summarize_hf_device_placement,
)
from slimserve.adapters.gguf_adapter import resolve_gguf_path  # type: ignore


_MODEL_HASH_SAMPLE_BYTES = 8 * 1024 * 1024


def load_spec(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _resolve_model_ref(spec: Dict[str, Any], value: str) -> str:
    if value.startswith("$models."):
        key = value.split(".", 1)[1]
        return str(spec["models"][key])
    return value


def _package_versions(names: List[str]) -> Dict[str, Dict[str, Any]]:
    versions: Dict[str, Dict[str, Any]] = {}
    for name in names:
        try:
            versions[name] = {"available": True, "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            versions[name] = {"available": False, "version": ""}
    return versions


def _nvidia_smi_probe() -> Dict[str, Any]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": proc.stdout.strip()[-2000:],
    }


def _file_fingerprint(path: Path) -> Dict[str, Any]:
    resolved = path.expanduser()
    payload: Dict[str, Any] = {
        "path": str(resolved),
        "exists": resolved.exists(),
    }
    if not resolved.exists() or not resolved.is_file():
        return payload
    stat = resolved.stat()
    payload.update(
        {
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    )
    digest = hashlib.sha1()
    with resolved.open("rb") as handle:
        first = handle.read(_MODEL_HASH_SAMPLE_BYTES)
        digest.update(first)
        if stat.st_size > _MODEL_HASH_SAMPLE_BYTES:
            handle.seek(max(0, stat.st_size - _MODEL_HASH_SAMPLE_BYTES))
            digest.update(handle.read(_MODEL_HASH_SAMPLE_BYTES))
    payload["sample_sha1"] = digest.hexdigest()[:16]
    payload["sample_bytes"] = min(stat.st_size, _MODEL_HASH_SAMPLE_BYTES * 2)
    return payload


def _model_fingerprints(spec: Dict[str, Any]) -> Dict[str, Any]:
    fingerprints: Dict[str, Any] = {}
    for key, value in spec.get("models", {}).items():
        text = str(value)
        path = Path(text).expanduser()
        if path.exists():
            fingerprints[key] = _file_fingerprint(path)
        else:
            fingerprints[key] = {"ref": text, "exists": False}
    return fingerprints


def _environment_meta(spec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "packages": _package_versions(
            [
                "torch",
                "transformers",
                "huggingface_hub",
                "llama-cpp-python",
                "numpy",
            ]
        ),
        "gpu": _nvidia_smi_probe(),
        "models": _model_fingerprints(spec),
    }


def _clear_torch_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
    except Exception:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _chat_request(api_base: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read())


def _wait_for_http(url: str, timeout_sec: int = 60) -> None:
    deadline = time.time() + timeout_sec
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3):
                return
        except Exception as exc:  # pragma: no cover - exercised only in live runs
            last_error = exc
            time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {url}: {last_error}")


def _server_path(runner: Dict[str, Any]) -> Path:
    raw = runner.get("llama_server_path") or runner.get("server_path")
    if raw:
        return Path(str(raw)).expanduser()
    return _resolve_llama_server()


def _vendor_path(runner: Dict[str, Any]) -> Path:
    raw = runner.get("cuda_vendor_path") or runner.get("vendor_path")
    if raw:
        return Path(str(raw)).expanduser()
    return _resolve_llama_vendor()


def _raw_llama_args(server: Path, cfg: EngineConfig, model_path: str) -> List[str]:
    batch_size = max(1, int(cfg.server_batch_size))
    ubatch_size = max(1, int(cfg.server_ubatch_size))
    gpu_layers = "all" if int(getattr(cfg, "n_gpu_layers", -1)) < 0 else str(cfg.n_gpu_layers)
    args = [
        str(server),
        "--host",
        cfg.server_host,
        "--port",
        str(cfg.server_port),
        "--no-ui",
        "--model",
        model_path,
        "--alias",
        cfg.server_model_alias or Path(model_path).stem,
        "--ctx-size",
        str(cfg.context_window),
        "--gpu-layers",
        gpu_layers,
        "--batch-size",
        str(min(batch_size, cfg.context_window)),
        "--ubatch-size",
        str(min(ubatch_size, cfg.context_window)),
        "--flash-attn",
        "on" if cfg.flash_attention else "off",
        "--cache-type-k",
        cfg.kv_quantization,
        "--cache-type-v",
        cfg.kv_quantization,
        "--cont-batching",
        "--perf",
        "--slots",
        "--fit",
        "on" if cfg.server_fit else "off",
    ]
    if cfg.server_fit_target_mib > 0:
        args.extend(["--fit-target", str(cfg.server_fit_target_mib)])
    if cfg.server_fit_min_context > 0:
        args.extend(["--fit-ctx", str(cfg.server_fit_min_context)])
    args.append("--context-shift" if cfg.server_context_shift else "--no-context-shift")
    args.append("--cache-prompt" if cfg.server_cache_prompt else "--no-cache-prompt")
    if cfg.server_cache_reuse > 0:
        args.extend(["--cache-reuse", str(cfg.server_cache_reuse)])
    if cfg.server_cache_ram_mib != 0:
        args.extend(["--cache-ram", str(cfg.server_cache_ram_mib)])
    args.append("--kv-unified" if cfg.server_kv_unified else "--no-kv-unified")
    args.append("--cache-idle-slots" if cfg.server_cache_idle_slots else "--no-cache-idle-slots")
    if cfg.server_threads_http > 0:
        args.extend(["--threads-http", str(cfg.server_threads_http)])
    if cfg.server_slot_prompt_similarity >= 0:
        args.extend(["--slot-prompt-similarity", str(cfg.server_slot_prompt_similarity)])
    args.extend(["--parallel", str(max(1, min(cfg.max_sessions, 8)))])
    return args


class _ManagedRawLlamaServer:
    def __init__(self, runner: Dict[str, Any], cfg: EngineConfig, model_path: str):
        self.runner = runner
        self.cfg = cfg
        self.model_path = resolve_gguf_path(model_path)
        self.server = _server_path(runner)
        self.vendor = _vendor_path(runner)
        self.proc: Optional[subprocess.Popen[str]] = None
        self._log_path: Optional[Path] = None
        self._log_handle = None

    def __enter__(self) -> "_ManagedRawLlamaServer":
        if getattr(self.cfg, "require_gpu", True):
            probe = subprocess.run(
                ["nvidia-smi"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if probe.returncode != 0:
                raise RuntimeError(f"raw llama-server GPU check failed: {probe.stdout.strip()}")
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{self.vendor}:{self.server.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        env["GGML_CUDA_FORCE_MMQ"] = "1"
        args = _raw_llama_args(self.server, self.cfg, self.model_path)
        fd, log_name = tempfile.mkstemp(prefix="model-engine-raw-llama-", suffix=".log")
        os.close(fd)
        self._log_path = Path(log_name)
        self._log_handle = self._log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            args,
            env=env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            self._wait_ready(timeout_sec=int(self.runner.get("startup_timeout_sec", 120)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def _wait_ready(self, timeout_sec: int) -> None:
        deadline = time.time() + timeout_sec
        last_error = None
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(
                    "raw llama-server baseline exited before becoming ready: "
                    f"{self._read_log_tail()}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://{self.cfg.server_host}:{self.cfg.server_port}/health",
                    timeout=2,
                ):
                    return
            except Exception as exc:
                last_error = exc
                time.sleep(0.5)
        raise RuntimeError(
            f"Timed out waiting for raw llama-server baseline: {last_error}; {self._read_log_tail()}"
        )

    def _read_log_tail(self) -> str:
        if self._log_path is None or not self._log_path.exists():
            return "no server log captured"
        return self._log_path.read_text(encoding="utf-8", errors="replace")[-4000:].strip()


def _ensure_lmstudio_ready(spec: Dict[str, Any], runner: Dict[str, Any], scenario: Dict[str, Any]) -> None:
    if not runner.get("auto_start", False):
        return
    server_url = runner["api_base"].rstrip("/")
    try:
        _wait_for_http(f"{server_url}/models", timeout_sec=3)
    except Exception:
        subprocess.run(["lms", "server", "start"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _wait_for_http(f"{server_url}/models", timeout_sec=int(runner.get("startup_timeout_sec", 90)))

    context_window = int(scenario.get("context_window", runner.get("context_window", 4096)))
    model_id = _resolve_model_ref(spec, runner["model"])
    ps = subprocess.run(
        ["lms", "ps", "--json"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    already_loaded = False
    if ps.returncode == 0:
        try:
            for item in json.loads(ps.stdout or "[]"):
                if item.get("identifier") == model_id or item.get("modelKey") == model_id:
                    already_loaded = True
                    break
        except json.JSONDecodeError:
            pass
    if not already_loaded:
        subprocess.run(
            [
                "lms",
                "load",
                "--gpu",
                runner.get("gpu_mode", "max"),
                "--context-length",
                str(context_window),
                model_id,
                "-y",
            ],
            check=True,
        )


def _unload_lmstudio_model(spec: Dict[str, Any], runner: Dict[str, Any]) -> None:
    model_id = _resolve_model_ref(spec, runner["model"])
    subprocess.run(
        ["lms", "unload", model_id],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _group_runners_for_fair_gpu_runs(runners: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baselines = [runner for runner in runners if runner["role"] == "baseline"]
    engines = [runner for runner in runners if runner["role"] == "engine"]
    others = [runner for runner in runners if runner["role"] not in {"baseline", "engine"}]
    return baselines + engines + others


def _runner_config_for_scenario(runner: Dict[str, Any], scenario: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(runner.get("config", {}))
    config.update(runner.get("scenario_configs", {}).get(scenario["name"], {}))
    config.update(scenario.get("engine_config", {}))
    return config


def _runner_result_meta(runner: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "baseline_kind": runner.get("baseline_kind", ""),
        "comparison_label": runner.get("comparison_label", runner.get("name", "")),
    }


def _runner_allows_failure(runner: Dict[str, Any]) -> bool:
    return bool(runner.get("allow_failure", runner.get("role") == "baseline"))


def _failure_result(runner: Dict[str, Any], scenario: Dict[str, Any], exc: Exception) -> Dict[str, Any]:
    result = {
        "runner": runner["name"],
        "role": runner["role"],
        "type": runner["type"],
        "scenario": scenario["name"],
        "parallel": int(scenario["parallel"]),
        "rounds": 0,
        "rounds_data": [],
        "samples": [
            {
                "runner": runner["name"],
                "role": runner["role"],
                "scenario": scenario["name"],
                "round": 0,
                "request_index": 0,
                "status": "failed",
                "error": str(exc)[-2000:],
            }
        ],
        "status": "failed",
        "error": str(exc)[-4000:],
        **_runner_result_meta(runner),
    }
    return result


def _one_openai_request(
    api_base: str,
    model_id: str,
    prompt: str,
    generation: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(generation["max_new_tokens"]),
        "temperature": float(generation["temperature"]),
        "top_p": float(generation["top_p"]),
        "stream": False,
    }
    started = time.perf_counter()
    body = _chat_request(api_base, payload)
    elapsed = time.perf_counter() - started
    usage = body.get("usage", {})
    text = body["choices"][0]["message"]["content"]
    completion_tokens = int(usage.get("completion_tokens", len(text.split())))
    return {
        "latency_sec": elapsed,
        "tokens_per_sec": completion_tokens / max(elapsed, 1e-9),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": completion_tokens,
        "output_preview": text[:160],
    }


def _run_openai_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    generation = spec["generation"]
    prompts = scenario.get("prompts") or spec["prompts"]
    rounds = int(scenario.get("rounds", spec.get("rounds", 1)))
    parallel = int(scenario["parallel"])
    if runner["type"] == "lmstudio_api":
        _ensure_lmstudio_ready(spec, runner, scenario)
    samples = []
    rounds_data = []
    for round_index in range(1, rounds + 1):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(
                    _one_openai_request,
                    runner["api_base"],
                    _resolve_model_ref(spec, runner["model"]),
                    prompts[i % len(prompts)]["text"],
                    generation,
                )
                for i in range(parallel)
            ]
            rows = [future.result() for future in futures]
        wall = time.perf_counter() - started
        total_tokens = sum(row["completion_tokens"] for row in rows)
        rounds_data.append(
            {
                "aggregate_tokens_per_sec": total_tokens / max(wall, 1e-9),
                "wall_sec": wall,
                "rows": rows,
            }
        )
        for idx, row in enumerate(rows, start=1):
            samples.append(
                {
                    "runner": runner["name"],
                    "role": runner["role"],
                    "scenario": scenario["name"],
                    "round": round_index,
                    "request_index": idx,
                    **row,
                }
            )
    result = {
        "runner": runner["name"],
        "role": runner["role"],
        "type": runner["type"],
        "scenario": scenario["name"],
        "parallel": parallel,
        "rounds": rounds,
        "rounds_data": rounds_data,
        "samples": samples,
        "status": "ok",
        **_runner_result_meta(runner),
    }
    return result


def _one_engine_request(engine: Engine, prompt: str, generation: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    result = engine.generate(
        prompt=prompt,
        max_new_tokens=int(generation["max_new_tokens"]),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        session_id=session_id,
    )
    return {
        "latency_sec": result.elapsed_sec,
        "tokens_per_sec": result.tokens_per_sec,
        "prompt_tokens": result.tokens_prompt,
        "completion_tokens": result.tokens_generated,
        "output_preview": result.text[:160],
    }


def _engine_runtime_meta(memory_stats: Dict[str, Any]) -> Dict[str, Any]:
    native_core = memory_stats.get("native_core") or {}
    sessions = memory_stats.get("sessions") or []
    feature_coverage = memory_stats.get("feature_coverage") or {}
    native_active_sessions = sum(1 for item in sessions if item.get("native_core_active"))
    native_compactions = sum(int(item.get("native_compaction_events", 0)) for item in sessions)
    native_tokens_dropped = sum(int(item.get("native_tokens_dropped", 0)) for item in sessions)
    native_last_errors = sorted(
        {
            str(item.get("native_last_error", "")).strip()
            for item in sessions
            if str(item.get("native_last_error", "")).strip()
        }
    )
    controls_real_kv = bool(
        native_core.get(
            "controls_real_hf_kv",
            feature_coverage.get("native_cpp_policy_core_controls_real_kv", False),
        )
    )
    return {
        "runtime_backend": memory_stats.get("backend", ""),
        "gguf_engine_mode": str(memory_stats.get("gguf_engine_mode", "")),
        "gguf_engine_mode_effective": str(memory_stats.get("gguf_engine_mode_effective", "")),
        "hf_quantization": str(memory_stats.get("hf_quantization", "")),
        "hf_device_map": str(memory_stats.get("hf_device_map", "")),
        "hf_cpu_fallback": bool(memory_stats.get("hf_cpu_fallback", False)),
        "hf_device_placement": memory_stats.get("hf_device_placement", {}),
        "native_core_enabled": bool(native_core.get("enabled", False)),
        "native_core_available": bool(native_core.get("available", False)),
        "native_core_required": bool(native_core.get("required", False)),
        "native_core_controls_real_kv": controls_real_kv,
        "native_active_sessions": native_active_sessions,
        "native_compaction_events": native_compactions,
        "native_tokens_dropped": native_tokens_dropped,
        "native_core_error": str(native_core.get("error", "")),
        "native_session_errors": native_last_errors,
        "feature_coverage": feature_coverage,
    }


def _run_engine_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    _clear_torch_cuda_cache()
    generation = spec["generation"]
    prompts = scenario.get("prompts") or spec["prompts"]
    rounds = int(scenario.get("rounds", spec.get("rounds", 1)))
    parallel = int(scenario["parallel"])
    config_patch = _runner_config_for_scenario(runner, scenario)
    config_patch.setdefault("backend", runner.get("backend", "llama_server"))
    config_patch.setdefault("context_window", int(scenario["context_window"]))
    config_patch.setdefault("max_sessions", parallel)
    cfg = EngineConfig.from_dict(
        {
            "model_path": _resolve_model_ref(spec, runner["model"]),
            **config_patch,
        }
    )
    samples = []
    rounds_data = []
    runtime_stats: Dict[str, Any] = {}
    runtime_meta: Dict[str, Any] = {}
    engine_obj = Engine(_resolve_model_ref(spec, runner["model"]), config=cfg)
    try:
        with engine_obj as engine:
            engine.generate("Warm up in one short sentence.", max_new_tokens=16, temperature=0.1)
            for round_index in range(1, rounds + 1):
                started = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
                    futures = [
                        pool.submit(
                            _one_engine_request,
                            engine,
                            prompts[i % len(prompts)]["text"],
                            generation,
                            f"{scenario['name']}-r{round_index}-q{i+1}",
                        )
                        for i in range(parallel)
                    ]
                    rows = [future.result() for future in futures]
                wall = time.perf_counter() - started
                total_tokens = sum(row["completion_tokens"] for row in rows)
                rounds_data.append(
                    {
                        "aggregate_tokens_per_sec": total_tokens / max(wall, 1e-9),
                        "wall_sec": wall,
                        "rows": rows,
                    }
                )
                for idx, row in enumerate(rows, start=1):
                    samples.append(
                        {
                            "runner": runner["name"],
                            "role": runner["role"],
                            "scenario": scenario["name"],
                            "round": round_index,
                            "request_index": idx,
                            **row,
                        }
                    )
            runtime_stats = engine.memory_stats()
            runtime_meta = _engine_runtime_meta(runtime_stats)
    finally:
        engine_obj.unload()
        _clear_torch_cuda_cache()
    return {
        "runner": runner["name"],
        "role": runner["role"],
        "type": runner["type"],
        "scenario": scenario["name"],
        "parallel": parallel,
        "rounds": rounds,
        "rounds_data": rounds_data,
        "samples": samples,
        "runtime_stats": runtime_stats,
        "runtime_meta": runtime_meta,
        "status": "ok",
        **_runner_result_meta(runner),
    }


def _run_raw_llama_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    model_path = _resolve_model_ref(spec, runner["model"])
    config_patch = _runner_config_for_scenario(runner, scenario)
    config_patch.setdefault("backend", "llama_server")
    config_patch.setdefault("context_window", int(scenario["context_window"]))
    config_patch.setdefault("max_sessions", int(scenario["parallel"]))
    cfg = EngineConfig.from_dict({"model_path": model_path, **config_patch})
    cfg.server_host = str(runner.get("host", cfg.server_host))
    cfg.server_port = int(runner.get("port", cfg.server_port))
    cfg.server_model_alias = str(runner.get("model_id", runner["name"]))
    with _ManagedRawLlamaServer(runner, cfg, model_path):
        api_runner = {
            **runner,
            "type": "openai_api",
            "api_base": f"http://{cfg.server_host}:{cfg.server_port}/v1",
            "model": cfg.server_model_alias,
            "auto_start": False,
        }
        result = _run_openai_runner(spec, api_runner, scenario)
    result["type"] = runner["type"]
    result.update(_runner_result_meta(runner))
    return result


def _one_hf_native_request(
    model,
    tokenizer,
    input_device,
    prompt: str,
    generation: Dict[str, Any],
) -> Dict[str, Any]:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(input_device)
    temperature = float(generation["temperature"])
    do_sample = temperature > 0
    generate_kwargs = {
        **inputs,
        "max_new_tokens": int(generation["max_new_tokens"]),
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = max(temperature, 1e-5)
        generate_kwargs["top_p"] = float(generation["top_p"])
    started = time.perf_counter()
    with torch.no_grad():
        output = model.generate(**generate_kwargs)
    elapsed = time.perf_counter() - started
    generated_ids = output[0][inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    completion_tokens = int(generated_ids.shape[-1])
    return {
        "latency_sec": elapsed,
        "tokens_per_sec": completion_tokens / max(elapsed, 1e-9),
        "prompt_tokens": int(inputs["input_ids"].shape[-1]),
        "completion_tokens": completion_tokens,
        "output_preview": text[:160],
    }


def _run_hf_native_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _clear_torch_cuda_cache()
    generation = spec["generation"]
    prompts = scenario.get("prompts") or spec["prompts"]
    rounds = int(scenario.get("rounds", spec.get("rounds", 1)))
    parallel = int(scenario["parallel"])
    model_ref = _resolve_model_ref(spec, runner["model"])
    device = str(runner.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" and torch.cuda.is_available() else torch.float32
    model_kwargs, use_device_map = build_hf_model_kwargs(
        torch_module=torch,
        device=device,
        dtype=dtype,
        quantization=str(runner.get("hf_quantization", "none")),
        hf_device_map=str(runner.get("hf_device_map", "auto")),
        hf_gpu_memory_mib=int(runner.get("hf_gpu_memory_mib", 0)),
        hf_cpu_memory_mib=int(runner.get("hf_cpu_memory_mib", 0)),
        hf_gpu_memory_margin_mib=int(runner.get("hf_gpu_memory_margin_mib", 768)),
        hf_offload_folder=str(runner.get("hf_offload_folder", "")),
        model_ref=model_ref,
    )
    model_kwargs["trust_remote_code"] = True
    model = None
    try:
        model, hf_cpu_fallback = load_hf_causal_lm_with_fallback(
            AutoModelForCausalLM,
            model_ref,
            model_kwargs,
            trust_remote_code=False,
        )
        if not use_device_map:
            model.to(device)
        model.eval()
        input_device = select_hf_input_device(model, device)
        runtime_meta = {
            "hf_quantization": str(runner.get("hf_quantization", "none")),
            "hf_device_map": str(runner.get("hf_device_map", "auto")),
            "hf_cpu_fallback": hf_cpu_fallback,
            "hf_device_placement": summarize_hf_device_placement(model, input_device),
        }

        samples = []
        rounds_data = []
        for round_index in range(1, rounds + 1):
            started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
                futures = [
                    pool.submit(
                        _one_hf_native_request,
                        model,
                        tokenizer,
                        input_device,
                        prompts[i % len(prompts)]["text"],
                        generation,
                    )
                    for i in range(parallel)
                ]
                rows = [future.result() for future in futures]
            wall = time.perf_counter() - started
            total_tokens = sum(row["completion_tokens"] for row in rows)
            rounds_data.append(
                {
                    "aggregate_tokens_per_sec": total_tokens / max(wall, 1e-9),
                    "wall_sec": wall,
                    "rows": rows,
                }
            )
            for idx, row in enumerate(rows, start=1):
                samples.append(
                    {
                        "runner": runner["name"],
                        "role": runner["role"],
                        "scenario": scenario["name"],
                        "round": round_index,
                        "request_index": idx,
                        **row,
                    }
                )
        return {
            "runner": runner["name"],
            "role": runner["role"],
            "type": runner["type"],
            "scenario": scenario["name"],
            "parallel": parallel,
            "rounds": rounds,
            "rounds_data": rounds_data,
            "samples": samples,
            "status": "ok",
            "runtime_meta": runtime_meta,
            **_runner_result_meta(runner),
        }
    finally:
        del model
        _clear_torch_cuda_cache()


def _comparison_type(baseline_kind: str, same_scenario: bool) -> str:
    if baseline_kind == "unoptimized" and not same_scenario:
        return "full_potential_vs_original_unoptimized"
    if baseline_kind == "unoptimized":
        return "same_scenario_gain_vs_unoptimized"
    if baseline_kind in {"same_hyperparams_provider", "same_settings_provider"}:
        return "engine_gain_vs_same_provider_settings"
    if baseline_kind:
        return f"engine_vs_{baseline_kind}"
    return "engine_vs_baseline"


def _build_comparisons(
    summary_rows: List[Dict[str, Any]],
    scenarios: List[Dict[str, Any]],
    runners: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    scenario_index = {scenario["name"]: scenario for scenario in scenarios}
    runner_index = {runner["name"]: runner for runner in runners}
    baselines_by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    baseline_index: Dict[str, Dict[str, Any]] = {}
    for row in summary_rows:
        if row["role"] == "baseline":
            baselines_by_scenario.setdefault(row["scenario"], []).append(row)
            baseline_index[row["runner"]] = row
            baseline_index[f"{row['scenario']}:{row['runner_name']}"] = row

    comparisons = []
    for row in summary_rows:
        if row["role"] != "engine":
            continue
        baselines = baselines_by_scenario.get(row["scenario"], [])
        if not baselines:
            continue
        runner_meta = runner_index.get(row["runner_name"], {})
        requested = runner_meta.get("compare_to")
        if requested:
            selected = []
            seen = set()
            for requested_name in requested:
                if ":" in requested_name:
                    candidate = baseline_index.get(requested_name)
                    if candidate is not None and candidate["runner"] not in seen:
                        selected.append(candidate)
                        seen.add(candidate["runner"])
                    continue
                for baseline in baselines:
                    if baseline["runner_name"] == requested_name or baseline["runner"] == requested_name:
                        if baseline["runner"] not in seen:
                            selected.append(baseline)
                            seen.add(baseline["runner"])
        else:
            selected = baselines
        if not selected:
            selected = baselines

        primary_baseline = next(
            (baseline for baseline in baselines if baseline.get("baseline_kind") == "unoptimized"),
            baselines[0],
        )
        reference = scenario_index.get(row["scenario"], {}).get("reference")
        for baseline in selected:
            baseline_kind = baseline.get("baseline_kind", "")
            baseline_failed = baseline.get("status") == "failed"
            runner_failed = row.get("status") == "failed"
            same_scenario = baseline["scenario"] == row["scenario"]
            if baseline_failed:
                speedup = None
                latency_delta = None
            else:
                speedup = row["mean_tokens_per_sec"] / max(baseline["mean_tokens_per_sec"], 1e-9)
                latency_delta = row["p95_latency_sec"] - baseline["p95_latency_sec"]
            comparison = {
                "runner": row["runner"],
                "baseline_runner": baseline["runner"],
                "baseline_kind": baseline_kind,
                "comparison_type": _comparison_type(baseline_kind, same_scenario),
                "runner_status": row.get("status", "ok"),
                "baseline_status": baseline.get("status", "ok"),
                "baseline_error": baseline.get("error", ""),
                "speedup_vs_baseline": speedup,
                "latency_delta_vs_baseline_sec": latency_delta,
                "capacity_success": baseline_failed and not runner_failed,
            }
            if reference and baseline is primary_baseline and not baseline_failed:
                reference_tokens = float(reference["tokens_per_sec"])
                ratio = row["mean_tokens_per_sec"] / max(reference_tokens, 1e-9)
                comparison.update(
                    {
                        "reference_label": reference.get("label", "reference"),
                        "reference_tokens_per_sec": reference_tokens,
                        "ratio_vs_reference": ratio,
                        "reference_min_ratio": float(reference.get("minimum_ratio", 1.0)),
                        "reference_pass": ratio >= float(reference.get("minimum_ratio", 1.0)),
                    }
                )
            comparisons.append(comparison)
    return comparisons


def run_spec(spec_path: Path, output_root: Path) -> Dict[str, Any]:
    spec = load_spec(spec_path)
    scenario_results = []
    sample_rows = []
    scenario_index = {scenario["name"]: scenario for scenario in spec["scenarios"]}
    runner_cooldown_sec = float(spec.get("runner_cooldown_sec", 0.0))
    for scenario in spec["scenarios"]:
        previous_runner: Optional[Dict[str, Any]] = None
        for runner in _group_runners_for_fair_gpu_runs(spec["runners"]):
            if (
                previous_runner
                and previous_runner.get("type") == "lmstudio_api"
                and runner.get("type") != "lmstudio_api"
            ):
                _unload_lmstudio_model(spec, previous_runner)
                time.sleep(2)
            try:
                if runner["type"] in {"openai_api", "lmstudio_api"}:
                    result = _run_openai_runner(spec, runner, scenario)
                elif runner["type"] == "raw_llama_server":
                    result = _run_raw_llama_runner(spec, runner, scenario)
                elif runner["type"] == "hf_native":
                    result = _run_hf_native_runner(spec, runner, scenario)
                elif runner["type"] == "engine":
                    result = _run_engine_runner(spec, runner, scenario)
                else:
                    raise ValueError(f"Unsupported runner type: {runner['type']}")
            except Exception as exc:
                if not _runner_allows_failure(runner):
                    raise
                result = _failure_result(runner, scenario, exc)
            if result is None:
                result = _failure_result(
                    runner,
                    scenario,
                    RuntimeError(f"{runner['type']} runner returned no result"),
                )
            scenario_results.append(result)
            sample_rows.extend(result["samples"])
            previous_runner = runner
            if runner_cooldown_sec > 0:
                _clear_torch_cuda_cache()
                time.sleep(runner_cooldown_sec)

    summary_rows = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for result in scenario_results:
        grouped.setdefault((result["scenario"], result["runner"]), []).append(result)

    baseline_index: Dict[str, Dict[str, Any]] = {}
    for result in scenario_results:
        runtime_meta = dict(result.get("runtime_meta", {}))
        scenario_meta = scenario_index.get(result["scenario"], {})
        if result.get("status") == "failed":
            summary = {
                "runner": f"{result['scenario']}:{result['runner']}",
                "role": result["role"],
                "runs": 0,
                "mean_tokens_per_sec": 0.0,
                "min_tokens_per_sec": 0.0,
                "max_tokens_per_sec": 0.0,
                "mean_latency_sec": 0.0,
                "p95_latency_sec": 0.0,
                "mean_completion_tokens": 0.0,
                "scenario": result["scenario"],
                "parallel": int(result.get("parallel", scenario_meta.get("parallel", 0)) or 0),
                "context_window": int(scenario_meta.get("context_window", 0) or 0),
                "runner_name": result["runner"],
                "baseline_kind": result.get("baseline_kind", ""),
                "comparison_label": result.get("comparison_label", result["runner"]),
                "status": "failed",
                "error": result.get("error", ""),
                **runtime_meta,
            }
        else:
            aggregate_values = [row["aggregate_tokens_per_sec"] for row in result["rounds_data"]]
            latency_values = [sample["latency_sec"] for sample in result["samples"]]
            completion_values = [sample["completion_tokens"] for sample in result["samples"]]
            summary = {
                "runner": f"{result['scenario']}:{result['runner']}",
                "role": result["role"],
                "runs": result["rounds"],
                "mean_tokens_per_sec": statistics.mean(aggregate_values),
                "min_tokens_per_sec": min(aggregate_values),
                "max_tokens_per_sec": max(aggregate_values),
                "mean_latency_sec": statistics.mean(latency_values),
                "p95_latency_sec": _percentile(latency_values, 0.95),
                "mean_completion_tokens": statistics.mean(completion_values),
                "scenario": result["scenario"],
                "parallel": int(result.get("parallel", scenario_meta.get("parallel", 0)) or 0),
                "context_window": int(scenario_meta.get("context_window", 0) or 0),
                "runner_name": result["runner"],
                "baseline_kind": result.get("baseline_kind", ""),
                "comparison_label": result.get("comparison_label", result["runner"]),
                "status": result.get("status", "ok"),
                "error": "",
                **runtime_meta,
            }
        summary_rows.append(summary)
        if result["role"] == "baseline":
            baseline_index[result["scenario"]] = summary

    comparisons = _build_comparisons(summary_rows, spec["scenarios"], spec["runners"])

    run_dir = next_run_dir(output_root)
    report = {
        "run_id": run_dir.name,
        "timestamp": dt.datetime.now().isoformat(),
        "model": spec["models"],
        "benchmark_name": spec["name"],
        "spec_path": str(spec_path),
        "benchmark_contract": spec.get("benchmark_contract", {}),
        "summary": summary_rows,
        "comparisons": comparisons,
        "results": scenario_results,
        "environment": _environment_meta(spec),
        "scenarios": spec["scenarios"],
        "runners": spec["runners"],
    }
    write_json(run_dir / "manifest.json", report)
    write_json(run_dir / "data" / "summary.json", summary_rows)
    write_ndjson(run_dir / "data" / "samples.ndjson", sample_rows)
    write_csv(
        run_dir / "data" / "summary.csv",
        summary_rows,
        [
            "runner",
            "role",
            "runs",
            "mean_tokens_per_sec",
            "min_tokens_per_sec",
            "max_tokens_per_sec",
            "mean_latency_sec",
            "p95_latency_sec",
            "mean_completion_tokens",
            "scenario",
            "parallel",
            "context_window",
            "runner_name",
            "baseline_kind",
            "comparison_label",
            "status",
            "error",
            "runtime_backend",
            "gguf_engine_mode",
            "gguf_engine_mode_effective",
            "hf_quantization",
            "hf_device_map",
            "hf_cpu_fallback",
            "hf_device_placement",
            "native_core_enabled",
            "native_core_available",
            "native_core_required",
            "native_core_controls_real_kv",
            "native_active_sessions",
            "native_compaction_events",
            "native_tokens_dropped",
            "native_core_error",
        ],
    )
    write_markdown_summary(run_dir / "summary.md", report)
    write_json(run_dir / "viz" / "vega_specs.json", make_vega_lite_specs(summary_rows))
    write_dashboard(run_dir / "viz" / "dashboard.html", report)
    return {
        "run_dir": str(run_dir),
        "summary": summary_rows,
        "comparisons": comparisons,
    }
