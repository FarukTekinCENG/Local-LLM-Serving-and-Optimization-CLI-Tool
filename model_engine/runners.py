from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .bootstrap import ROOT, ensure_repo_imports
from .presets import OptimizationPreset, pick_runtime_profile
from .settings import BENCHMARK_SUITE_FILE, load_json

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
from slimserve.adapters.gguf_adapter import resolve_gguf_path  # type: ignore
from slimserve.engine import _detect_backend  # type: ignore


def _has_accelerate() -> bool:
    return importlib.util.find_spec("accelerate") is not None


@dataclass
class BenchmarkSample:
    runner: str
    role: str
    prompt_id: str
    run_index: int
    latency_sec: float
    tokens_per_sec: float
    prompt_tokens: int
    completion_tokens: int
    output_sha1: str
    output_preview: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runner": self.runner,
            "role": self.role,
            "prompt_id": self.prompt_id,
            "run_index": self.run_index,
            "latency_sec": round(self.latency_sec, 6),
            "tokens_per_sec": round(self.tokens_per_sec, 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "output_sha1": self.output_sha1,
            "output_preview": self.output_preview,
        }


def detect_model_backend(model: str) -> str:
    return _detect_backend(model)


def load_suite(name: str) -> Dict[str, Any]:
    suite_data = load_json(BENCHMARK_SUITE_FILE)
    suites = {suite["name"]: suite for suite in suite_data["suites"]}
    if name not in suites:
        raise KeyError(f"Unknown benchmark suite: {name}")
    return suites[name]


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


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


def summarize(samples: Iterable[BenchmarkSample]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[BenchmarkSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.runner, []).append(sample)
    rows = []
    for runner, items in grouped.items():
        role = items[0].role
        latencies = [item.latency_sec for item in items]
        speeds = [item.tokens_per_sec for item in items]
        completions = [item.completion_tokens for item in items]
        rows.append(
            {
                "runner": runner,
                "role": role,
                "runs": len(items),
                "mean_tokens_per_sec": statistics.mean(speeds),
                "min_tokens_per_sec": min(speeds),
                "max_tokens_per_sec": max(speeds),
                "mean_latency_sec": statistics.mean(latencies),
                "p95_latency_sec": _percentile(latencies, 0.95),
                "mean_completion_tokens": statistics.mean(completions),
            }
        )
    return sorted(rows, key=lambda row: row["runner"])


def compare_summary(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baseline = next((row for row in summary_rows if row["role"] == "baseline"), None)
    if baseline is None:
        return []
    baseline_kind = (
        "unoptimized"
        if baseline["runner"] in {"llama-server-baseline", "hf-native"}
        else "external_provider"
    )
    rows = []
    for row in summary_rows:
        if row["role"] != "engine":
            continue
        rows.append(
            {
                "runner": row["runner"],
                "baseline_runner": baseline["runner"],
                "baseline_kind": baseline_kind,
                "comparison_type": (
                    "total_gain_vs_unoptimized"
                    if baseline_kind == "unoptimized"
                    else "engine_vs_external_provider"
                ),
                "speedup_vs_baseline": row["mean_tokens_per_sec"]
                / max(baseline["mean_tokens_per_sec"], 1e-9),
                "latency_delta_vs_baseline_sec": row["p95_latency_sec"]
                - baseline["p95_latency_sec"],
            }
        )
    return rows


class BenchmarkRunner:
    name: str
    role: str

    def run_suite(self, suite: Dict[str, Any], runs: int) -> List[BenchmarkSample]:
        raise NotImplementedError


class EngineRunner(BenchmarkRunner):
    def __init__(
        self,
        model: str,
        backend: str,
        preset: OptimizationPreset,
        mode: str,
        runtime_profile_name: Optional[str],
        vram_mib: int,
        gguf_engine_mode: str = "optim_gguf_core_python",
        engine_name: str = "slimserve-engine",
    ):
        self.model = model
        self.backend = backend
        self.preset = preset
        self.mode = mode
        self.gguf_engine_mode = gguf_engine_mode
        self.name = engine_name
        self.role = "engine"
        self.runtime_profile = pick_runtime_profile(
            mode=mode,
            backend=backend,
            vram_mib=vram_mib,
            explicit=runtime_profile_name,
        )
        self.config = self._build_config()

    def _build_config(self) -> EngineConfig:
        patch = dict(self.preset.config_patch)
        defaults = dict(self.preset.backend_defaults.get(self.backend, {}))
        runtime_patch = {}
        if self.backend == "hf":
            runtime_patch = self.runtime_profile.hf_config_patch()
            runtime_patch["context_window"] = self.runtime_profile.context_length
            runtime_patch["max_sessions"] = max(1, self.runtime_profile.parallel)
        else:
            runtime_patch = {
                "context_window": self.runtime_profile.context_length,
                "max_sessions": max(1, self.runtime_profile.parallel),
                "kv_quantization": self.runtime_profile.cache_type_k,
                "flash_attention": self.runtime_profile.flash_attn == "on",
                "server_batch_size": self.runtime_profile.batch_size,
                "server_ubatch_size": self.runtime_profile.ubatch_size,
                "server_fit_target_mib": self.runtime_profile.fit_target_mib,
                "server_cache_reuse": self.runtime_profile.cache_reuse,
                "server_context_shift": self.runtime_profile.context_shift == "on",
            }
        cfg = EngineConfig.from_dict(
            {
                "model_path": self.model,
                "backend": "hf" if self.backend == "hf" else "llama_server",
                "gguf_engine_mode": self.gguf_engine_mode,
                **defaults,
                **patch,
                **runtime_patch,
            }
        )
        return cfg

    def run_suite(self, suite: Dict[str, Any], runs: int) -> List[BenchmarkSample]:
        prompts = suite["prompts"]
        max_new_tokens = suite["max_new_tokens"]
        temperature = suite.get("temperature", 0.1)
        top_p = suite.get("top_p", 0.9)
        samples: List[BenchmarkSample] = []
        with Engine(self.model, config=self.config) as engine:
            for prompt in prompts:
                for run_index in range(1, runs + 1):
                    result = engine.generate(
                        prompt=prompt["text"],
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        session_id=f"{prompt['id']}-{run_index}",
                    )
                    samples.append(
                        BenchmarkSample(
                            runner=self.name,
                            role=self.role,
                            prompt_id=prompt["id"],
                            run_index=run_index,
                            latency_sec=result.elapsed_sec,
                            tokens_per_sec=result.tokens_per_sec,
                            prompt_tokens=result.tokens_prompt,
                            completion_tokens=result.tokens_generated,
                            output_sha1=_hash_text(result.text),
                            output_preview=result.text[:160],
                        )
                    )
        return samples


class NativeHFRunner(BenchmarkRunner):
    def __init__(self, model: str, runner_name: str = "hf-native"):
        self.model = model
        self.name = runner_name
        self.role = "baseline"

    def run_suite(self, suite: Dict[str, Any], runs: int) -> List[BenchmarkSample]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        use_device_map = torch.cuda.is_available() and _has_accelerate()
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        }
        if use_device_map:
            model_kwargs["device_map"] = "auto"
            model_kwargs["low_cpu_mem_usage"] = True
        model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)
        if not use_device_map:
            model.to("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        prompts = suite["prompts"]
        max_new_tokens = suite["max_new_tokens"]
        temperature = suite.get("temperature", 0.1)
        top_p = suite.get("top_p", 0.9)
        samples: List[BenchmarkSample] = []
        with torch.no_grad():
            for prompt in prompts:
                for run_index in range(1, runs + 1):
                    inputs = tokenizer(prompt["text"], return_tensors="pt").to(model.device)
                    started = time.perf_counter()
                    output = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0,
                        temperature=max(temperature, 1e-5),
                        top_p=top_p,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    elapsed = time.perf_counter() - started
                    generated_ids = output[0][inputs["input_ids"].shape[-1] :]
                    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    completion_tokens = int(generated_ids.shape[-1])
                    samples.append(
                        BenchmarkSample(
                            runner=self.name,
                            role=self.role,
                            prompt_id=prompt["id"],
                            run_index=run_index,
                            latency_sec=elapsed,
                            tokens_per_sec=completion_tokens / max(elapsed, 1e-9),
                            prompt_tokens=int(inputs["input_ids"].shape[-1]),
                            completion_tokens=completion_tokens,
                            output_sha1=_hash_text(text),
                            output_preview=text[:160],
                        )
                    )
        return samples


class OpenAICompatibleRunner(BenchmarkRunner):
    def __init__(self, api_base: str, model_id: str, role: str, runner_name: str):
        self.api_base = api_base.rstrip("/")
        self.model_id = model_id
        self.role = role
        self.name = runner_name

    def run_suite(self, suite: Dict[str, Any], runs: int) -> List[BenchmarkSample]:
        prompts = suite["prompts"]
        max_new_tokens = suite["max_new_tokens"]
        temperature = suite.get("temperature", 0.1)
        top_p = suite.get("top_p", 0.9)
        samples: List[BenchmarkSample] = []
        for prompt in prompts:
            for run_index in range(1, runs + 1):
                payload = {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": prompt["text"]}],
                    "max_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "stream": False,
                }
                request = urllib.request.Request(
                    f"{self.api_base}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                started = time.perf_counter()
                with urllib.request.urlopen(request, timeout=180) as response:
                    body = json.loads(response.read())
                elapsed = time.perf_counter() - started
                usage = body.get("usage", {})
                text = body["choices"][0]["message"]["content"]
                completion_tokens = int(usage.get("completion_tokens", len(text.split())))
                samples.append(
                    BenchmarkSample(
                        runner=self.name,
                        role=self.role,
                        prompt_id=prompt["id"],
                        run_index=run_index,
                        latency_sec=elapsed,
                        tokens_per_sec=completion_tokens / max(elapsed, 1e-9),
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=completion_tokens,
                        output_sha1=_hash_text(text),
                        output_preview=text[:160],
                    )
                )
        return samples


class RawLlamaServerRunner(BenchmarkRunner):
    def __init__(
        self,
        model: str,
        port: int = 18777,
        runner_name: str = "llama-server-baseline",
        llama_server_path: Optional[str] = None,
        cuda_vendor_path: Optional[str] = None,
    ):
        self.model = model
        self.port = port
        self.name = runner_name
        self.role = "baseline"
        self.llama_server_path = Path(
            llama_server_path
            or os.path.expanduser(
                str(_resolve_llama_server())
            )
        )
        self.cuda_vendor_path = Path(
            cuda_vendor_path
            or os.path.expanduser(
                str(_resolve_llama_vendor())
            )
        )
        self._proc: Optional[subprocess.Popen[str]] = None

    def _wait_ready(self, timeout_sec: int = 120) -> None:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError("llama-server baseline exited before becoming ready")
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/health",
                    timeout=2,
                ):
                    return
            except Exception:
                time.sleep(0.5)
        raise TimeoutError("Timed out waiting for baseline llama-server")

    def _start(self, suite: Dict[str, Any]) -> None:
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = (
            f"{self.cuda_vendor_path}:{self.llama_server_path.parent}:"
            f"{env.get('LD_LIBRARY_PATH', '')}"
        )
        model_path = resolve_gguf_path(self.model)
        args = [
            str(self.llama_server_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-ui",
            "--model",
            model_path,
            "--ctx-size",
            str(suite.get("baseline_context_window", 4096)),
            "--gpu-layers",
            "all",
            "--batch-size",
            str(suite.get("baseline_batch_size", 512)),
            "--ubatch-size",
            str(suite.get("baseline_ubatch_size", 512)),
            "--cache-type-k",
            suite.get("baseline_kv_quantization", "f16"),
            "--cache-type-v",
            suite.get("baseline_kv_quantization", "f16"),
            "--flash-attn",
            "off",
        ]
        self._proc = subprocess.Popen(
            args,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._wait_ready()

    def _stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def run_suite(self, suite: Dict[str, Any], runs: int) -> List[BenchmarkSample]:
        self._start(suite)
        try:
            api = OpenAICompatibleRunner(
                api_base=f"http://127.0.0.1:{self.port}/v1",
                model_id="baseline",
                role=self.role,
                runner_name=self.name,
            )
            return api.run_suite(suite, runs)
        finally:
            self._stop()


def default_baseline_runner(
    model: str,
    backend: str,
    api_base: Optional[str] = None,
    model_id: Optional[str] = None,
) -> BenchmarkRunner:
    if api_base and model_id:
        return OpenAICompatibleRunner(
            api_base=api_base,
            model_id=model_id,
            role="baseline",
            runner_name="openai-api-baseline",
        )
    if backend == "hf":
        return NativeHFRunner(model)
    return RawLlamaServerRunner(model=model)
