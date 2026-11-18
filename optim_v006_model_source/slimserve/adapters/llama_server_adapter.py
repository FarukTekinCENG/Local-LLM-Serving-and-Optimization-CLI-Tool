"""
SlimServe llama-server CUDA Adapter
===================================
Runs GGUF models through a local CUDA-enabled llama.cpp `llama-server` binary.
This is not the LM Studio API. It is a direct backend adapter for cases where
`llama-cpp-python` is CPU-only but a GPU llama.cpp backend is already installed.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from .base import BaseAdapter, GenerateResult
from .gguf_adapter import resolve_gguf_path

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


logger = logging.getLogger("slimserve.llama_server_adapter")


class LlamaServerAdapter(BaseAdapter):
    def __init__(self, config: "EngineConfig"):  # noqa: F821
        self.config = config
        self._proc: Optional[subprocess.Popen] = None
        self._model_path = ""
        self._host = config.server_host
        self._port = config.server_port
        self._last_args: List[str] = []

    def load(self) -> None:
        self._require_gpu_runtime()
        self._model_path = resolve_gguf_path(self.config.model_path)

        server = self._server_path()
        vendor = self._vendor_path()
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{vendor}:{server.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        env["GGML_CUDA_FORCE_MMQ"] = "1"

        args = self._build_server_args(server)
        self._last_args = args[:]

        logger.info("Starting CUDA llama-server: %s", " ".join(args))
        self._proc = subprocess.Popen(
            args,
            env=env,
            stdout=subprocess.PIPE if self.config.verbose else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if self.config.verbose else subprocess.DEVNULL,
            text=True,
        )
        if not self._wait_ready(timeout=120):
            tail = ""
            proc = self._proc
            self.unload()
            if proc is not None and proc.stdout is not None:
                try:
                    tail = proc.stdout.read()[-4000:]
                except Exception:
                    tail = ""
            if tail:
                raise RuntimeError(f"CUDA llama-server did not become ready: {tail.strip()}")
            raise RuntimeError("CUDA llama-server did not become ready")

    def _build_server_args(self, server: Path) -> List[str]:
        batch_size = max(1, int(self.config.server_batch_size))
        ubatch_size = max(1, int(self.config.server_ubatch_size))
        gpu_layers = "all" if int(getattr(self.config, "n_gpu_layers", -1)) < 0 else str(self.config.n_gpu_layers)
        args = [
            str(server),
            "--host",
            self._host,
            "--port",
            str(self._port),
            "--no-ui",
            "--model",
            self._model_path,
            "--alias",
            self.config.server_model_alias or Path(self._model_path).stem,
            "--ctx-size",
            str(self.config.context_window),
            "--gpu-layers",
            gpu_layers,
            "--batch-size",
            str(min(batch_size, self.config.context_window)),
            "--ubatch-size",
            str(min(ubatch_size, self.config.context_window)),
            "--flash-attn",
            "on" if self.config.flash_attention else "off",
            "--cache-type-k",
            self.config.kv_quantization,
            "--cache-type-v",
            self.config.kv_quantization,
            "--cont-batching",
            "--perf",
            "--slots",
        ]
        if self.config.server_api_key:
            args.extend(["--api-key", self.config.server_api_key])

        args.extend(["--fit", "on" if self.config.server_fit else "off"])
        if self.config.server_fit_target_mib > 0:
            args.extend(["--fit-target", str(self.config.server_fit_target_mib)])
        if self.config.server_fit_min_context > 0:
            args.extend(["--fit-ctx", str(self.config.server_fit_min_context)])

        args.append("--context-shift" if self.config.server_context_shift else "--no-context-shift")
        args.append("--cache-prompt" if self.config.server_cache_prompt else "--no-cache-prompt")
        if self.config.server_cache_reuse > 0:
            args.extend(["--cache-reuse", str(self.config.server_cache_reuse)])
        if self.config.server_cache_ram_mib != 0:
            args.extend(["--cache-ram", str(self.config.server_cache_ram_mib)])
        args.append("--kv-unified" if self.config.server_kv_unified else "--no-kv-unified")
        args.append("--cache-idle-slots" if self.config.server_cache_idle_slots else "--no-cache-idle-slots")
        if self.config.server_threads_http > 0:
            args.extend(["--threads-http", str(self.config.server_threads_http)])
        if self.config.server_slot_prompt_similarity >= 0:
            args.extend(["--slot-prompt-similarity", str(self.config.server_slot_prompt_similarity)])

        args.extend(["--parallel", str(max(1, min(self.config.max_sessions, 8)))])
        return args

    def unload(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.send_signal(signal.SIGTERM)
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        session_id: Optional[str],
    ) -> GenerateResult:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        started = time.perf_counter()
        out = self._post_json("/v1/chat/completions", payload, timeout=180)
        elapsed = time.perf_counter() - started
        usage = out.get("usage", {})
        text = out["choices"][0]["message"]["content"]
        generated = int(usage.get("completion_tokens", len(text.split())))
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        return GenerateResult(
            text=text,
            tokens_generated=generated,
            tokens_prompt=prompt_tokens,
            elapsed_sec=elapsed,
            tokens_per_sec=generated / max(elapsed, 1e-6),
            active_kv_ratio=1.0,
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        session_id: Optional[str],
    ) -> Generator[str, None, None]:
        result = self.generate(prompt, max_new_tokens, temperature, top_p, session_id)
        yield result.text

    def get_memory_stats(self) -> Dict[str, Any]:
        return {
            "backend": "llama_server",
            "gpu_only": True,
            "server_path": str(self._server_path()),
            "model_path": self._model_path,
            "model_alias": self.config.server_model_alias or Path(self._model_path).stem,
            "context_window": self.config.context_window,
            "kv_quantization": self.config.kv_quantization,
            "flash_attention": self.config.flash_attention,
            "max_sessions": self.config.max_sessions,
            "server_profile": {
                "batch_size": self.config.server_batch_size,
                "ubatch_size": self.config.server_ubatch_size,
                "fit": self.config.server_fit,
                "fit_target_mib": self.config.server_fit_target_mib,
                "fit_min_context": self.config.server_fit_min_context,
                "context_shift": self.config.server_context_shift,
                "cache_prompt": self.config.server_cache_prompt,
                "cache_reuse": self.config.server_cache_reuse,
                "cache_ram_mib": self.config.server_cache_ram_mib,
                "kv_unified": self.config.server_kv_unified,
                "cache_idle_slots": self.config.server_cache_idle_slots,
                "threads_http": self.config.server_threads_http,
                "slot_prompt_similarity": self.config.server_slot_prompt_similarity,
            },
            "feature_coverage": {
                "engine_api": True,
                "gpu_only_gate": self.config.require_gpu,
                "llama_cpp_flash_attention": self.config.flash_attention,
                "llama_cpp_kv_quantization": True,
                "llama_cpp_continuous_batching": True,
                "llama_cpp_context_shift": self.config.server_context_shift,
                "llama_cpp_prompt_cache_reuse": self.config.server_cache_prompt
                and self.config.server_cache_reuse > 0,
                "native_cpp_policy_core_controls_real_kv": False,
                "hf_attention_mass_compaction": False,
                "residual_layer_skip": False,
            },
            "launch_args": self._last_args,
        }

    def _server_path(self) -> Path:
        if self.config.llama_server_path:
            return Path(self.config.llama_server_path).expanduser()
        return _resolve_llama_server()

    def _vendor_path(self) -> Path:
        if self.config.cuda_vendor_path:
            return Path(self.config.cuda_vendor_path).expanduser()
        return _resolve_llama_vendor()

    def _require_gpu_runtime(self) -> None:
        if not getattr(self.config, "require_gpu", True):
            return
        server = self._server_path()
        vendor = self._vendor_path()
        if not server.exists():
            raise RuntimeError(f"CUDA llama-server not found: {server}")
        if not vendor.exists():
            raise RuntimeError(f"CUDA vendor runtime path not found: {vendor}")
        try:
            subprocess.run(["nvidia-smi"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError as exc:
            raise RuntimeError("nvidia-smi not found; CUDA GPU runtime is not available") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"nvidia-smi GPU check failed with exit code {exc.returncode}; "
                "no CUDA-capable GPU is visible to this process"
            ) from exc
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{vendor}:{server.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        probe = subprocess.run(
            [str(server), "--version"],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if probe.returncode != 0 or "failed to initialize CUDA" in probe.stdout:
            raise RuntimeError(f"CUDA llama-server GPU probe failed: {probe.stdout.strip()}")

    def _wait_ready(self, timeout: int) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc and self._proc.poll() is not None:
                return False
            try:
                self._get("/health", timeout=2)
                return True
            except Exception:
                time.sleep(0.5)
        return False

    def _get(self, path: str, timeout: int) -> bytes:
        with urllib.request.urlopen(f"http://{self._host}:{self._port}{path}", timeout=timeout) as resp:
            return resp.read()

    def _post_json(self, path: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"http://{self._host}:{self._port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server request failed: {exc.code} {body}") from exc
