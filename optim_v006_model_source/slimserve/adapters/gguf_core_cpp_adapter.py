from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from .base import BaseAdapter, GenerateResult
from .gguf_adapter import resolve_gguf_path
from ..gguf_modes import OPTIM_GGUF_CORE_CPP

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



class _PendingResponse:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.line = ""
        self.error = ""


class GGUFCoreCppAdapter(BaseAdapter):
    """
    Native GGUF execution path.

    The Python side owns process lifecycle and a tiny line protocol only. Model
    loading, tokenization, decode, sampling and detokenization run in the C++
    worker built under optim_v012_gguf_core_cpp.
    """

    engine_mode = OPTIM_GGUF_CORE_CPP

    def __init__(self, config: "EngineConfig"):  # noqa: F821
        self.config = config
        self._proc: Optional[subprocess.Popen[str]] = None
        self._model_path = ""
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: Dict[str, _PendingResponse] = {}
        self._reader: Optional[threading.Thread] = None
        self._stderr_reader: Optional[threading.Thread] = None
        self._stderr_lock = threading.Lock()
        self._stderr_tail: List[str] = []
        self._reader_error = ""
        self._next_request_id = 0
        self._ready_line = ""
        self._last_args: List[str] = []

    @classmethod
    def _repo_root(cls) -> Path:
        return Path(__file__).resolve().parents[3]

    @classmethod
    def _feature_root(cls) -> Path:
        return cls._repo_root() / "optim_v012_gguf_core_cpp"

    @classmethod
    def _build_dir(cls) -> Path:
        return cls._feature_root() / "build"

    @classmethod
    def _probe_binary(cls) -> Path:
        return cls._build_dir() / "gguf_core_cpp_probe"

    @classmethod
    def _worker_binary(cls) -> Path:
        return cls._build_dir() / "gguf_core_cpp_worker"

    @classmethod
    def _probe_source(cls) -> Path:
        return cls._feature_root() / "cpp" / "src" / "gguf_core_cpp_probe.cpp"

    @classmethod
    def _worker_source(cls) -> Path:
        return cls._feature_root() / "cpp" / "src" / "gguf_core_cpp_worker.cpp"

    @classmethod
    def _default_llama_include_dir(cls) -> Path:
        return cls._repo_root() / "venv" / "lib" / "python3.14" / "site-packages" / "include"

    @classmethod
    def _default_llama_library_dir(cls) -> Path:
        env_dir = os.environ.get("LLAMA_CPP_LIBRARY_DIR")
        if env_dir:
            return Path(env_dir).expanduser()

        cuda12 = (
            Path.home()
            / ".lmstudio"
            / "extensions"
            / "backends"
            / "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.23.1"
        )
        if (cuda12 / "libllama.so").exists():
            return cuda12

        return cls._repo_root() / "venv" / "lib" / "python3.14" / "site-packages" / "lib"

    @classmethod
    def _default_cuda_vendor_dir(cls) -> Path:
        env_dir = os.environ.get("LLAMA_CPP_CUDA_VENDOR_DIR")
        if env_dir:
            return Path(env_dir).expanduser()
        return _resolve_llama_vendor()

    @classmethod
    def _binary_is_fresh(cls, binary: Path, sources: List[Path]) -> bool:
        if not binary.exists():
            return False
        binary_mtime = binary.stat().st_mtime_ns
        return all(source.exists() and binary_mtime >= source.stat().st_mtime_ns for source in sources)

    @classmethod
    def _build_is_fresh(cls) -> bool:
        cmake_file = cls._feature_root() / "cpp" / "CMakeLists.txt"
        sources = [cls._probe_source(), cls._worker_source(), cmake_file]
        return cls._binary_is_fresh(cls._probe_binary(), sources) and cls._binary_is_fresh(
            cls._worker_binary(),
            sources,
        )

    @classmethod
    def _build_uses_library_dir(cls, library_dir: Path) -> bool:
        cache = cls._build_dir() / "CMakeCache.txt"
        if not cache.exists():
            return False
        text = cache.read_text(encoding="utf-8", errors="replace")
        expected_dir = str(library_dir)
        expected_lib = str(library_dir / "libllama.so")
        library_dir_matches = f"LLAMA_CPP_LIBRARY_DIR:PATH={expected_dir}" in text
        cached_library_matches = (
            f"LLAMA_LIBRARY:UNINITIALIZED={expected_lib}" in text
            or f"LLAMA_LIBRARY:FILEPATH={expected_lib}" in text
            or "LLAMA_LIBRARY:" not in text
        )
        return library_dir_matches and cached_library_matches

    @classmethod
    def preflight(cls) -> None:
        feature_root = cls._feature_root()
        if not feature_root.exists():
            raise RuntimeError(f"GGUF C++ feature track directory not found: {feature_root}")

        cmake = shutil.which("cmake")
        if cmake is None:
            raise RuntimeError("GGUF engine mode 'optim_gguf_core_cpp' requires cmake.")

        include_dir = Path(os.environ.get("LLAMA_CPP_INCLUDE_DIR", cls._default_llama_include_dir())).expanduser()
        library_dir = cls._default_llama_library_dir()
        cuda_vendor_dir = cls._default_cuda_vendor_dir()
        if not (include_dir / "llama.h").exists():
            raise RuntimeError(f"llama.cpp headers not found for native GGUF worker: {include_dir}")
        if not (library_dir / "libllama.so").exists():
            raise RuntimeError(f"libllama.so not found for native GGUF worker: {library_dir}")
        if not (cuda_vendor_dir / "libcudart.so.12").exists():
            raise RuntimeError(f"CUDA vendor runtime not found for GPU-only native GGUF worker: {cuda_vendor_dir}")

        if not cls._build_is_fresh() or not cls._build_uses_library_dir(library_dir):
            build_dir = cls._build_dir()
            build_dir.mkdir(parents=True, exist_ok=True)
            configure = subprocess.run(
                [
                    cmake,
                    "-S",
                    str(feature_root / "cpp"),
                    "-B",
                    str(build_dir),
                    "-DCMAKE_BUILD_TYPE=Release",
                    f"-DLLAMA_CPP_INCLUDE_DIR={include_dir}",
                    f"-DLLAMA_CPP_LIBRARY_DIR={library_dir}",
                    f"-DLLAMA_CPP_CUDA_VENDOR_DIR={cuda_vendor_dir}",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if configure.returncode != 0:
                raise RuntimeError(
                    "optim_gguf_core_cpp CMake configure failed: "
                    f"{configure.stdout.strip()[-4000:]}"
                )
            build = subprocess.run(
                [cmake, "--build", str(build_dir), "--config", "Release", "-j"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if build.returncode != 0:
                raise RuntimeError(
                    "optim_gguf_core_cpp CMake build failed: "
                    f"{build.stdout.strip()[-4000:]}"
                )

        probe = subprocess.run(
            [str(cls._probe_binary())],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if probe.returncode != 0:
            raise RuntimeError("optim_gguf_core_cpp probe failed: " f"{probe.stdout.strip()[-4000:]}")

    def load(self) -> None:
        self.preflight()
        self._model_path = resolve_gguf_path(self.config.model_path)
        args = self._build_worker_args()
        self._last_args = args[:]
        self._reader_error = ""
        self._pending = {}
        with self._stderr_lock:
            self._stderr_tail.clear()
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._worker_env(),
        )
        assert self._proc.stdout is not None
        self._stderr_reader = threading.Thread(
            target=self._stderr_loop,
            name="gguf-core-cpp-stderr",
            daemon=True,
        )
        self._stderr_reader.start()
        ready = ""
        for _ in range(200):
            line = self._proc.stdout.readline().strip()
            if line.startswith("READY"):
                ready = line
                break
            if self._proc.poll() is not None:
                ready = line
                break
        if not ready.startswith("READY"):
            code = self._proc.poll()
            message = (
                "native GGUF C++ worker did not become ready"
                + (f" (exit={code})" if code is not None else "")
                + (f": {ready}" if ready else "")
            )
            self.unload()
            raise RuntimeError(self._with_stderr_tail(message))
        self._ready_line = ready
        self._reader = threading.Thread(target=self._reader_loop, name="gguf-core-cpp-reader", daemon=True)
        self._reader.start()

    def unload(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                with self._write_lock:
                    proc.stdin.write("BYE\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if self._reader is not None:
            self._reader.join(timeout=2)
            self._reader = None
        if self._stderr_reader is not None:
            self._stderr_reader.join(timeout=2)
            self._stderr_reader = None
        self._fail_all_pending(self._with_stderr_tail("native GGUF C++ worker unloaded before returning a result"))
        self._proc = None

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        session_id: Optional[str],
    ) -> GenerateResult:
        del session_id
        proc = self._require_proc()
        request_id = self._new_request_id()
        encoded_prompt = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
        command = (
            f"GENERATE {request_id} {int(max_new_tokens)} "
            f"{float(temperature):.8g} {float(top_p):.8g} {encoded_prompt}\n"
        )
        pending = _PendingResponse()
        with self._pending_lock:
            self._pending[request_id] = pending
        try:
            assert proc.stdin is not None
            started = time.perf_counter()
            with self._write_lock:
                proc.stdin.write(command)
                proc.stdin.flush()
            timeout = max(300.0, float(max_new_tokens) * 30.0)
            if not pending.event.wait(timeout=timeout):
                code = proc.poll()
                raise RuntimeError(
                    self._with_stderr_tail("native GGUF C++ worker timed out before returning a result")
                    + (f" (exit={code})" if code is not None else "")
                )
            wall_elapsed = time.perf_counter() - started
            if pending.error:
                raise RuntimeError(pending.error)
            line = pending.line.strip()
            if not line:
                code = proc.poll()
                raise RuntimeError(
                    self._with_stderr_tail(
                        f"native GGUF C++ worker stopped before returning a result (exit={code})"
                    )
                )
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

        parts = line.split(" ", 5)
        if parts[0] == "ERR":
            error_text = (
                base64.b64decode(parts[2].encode("ascii")).decode("utf-8", errors="replace")
                if len(parts) >= 3
                else "unknown native worker error"
            )
            raise RuntimeError(f"native GGUF C++ worker error: {error_text}")
        if len(parts) != 6 or parts[0] != "RESULT" or parts[1] != request_id:
            raise RuntimeError(f"invalid native GGUF C++ worker response: {line[:500]}")

        prompt_tokens = int(parts[2])
        completion_tokens = int(parts[3])
        elapsed_sec = int(parts[4]) / 1_000_000.0
        text = base64.b64decode(parts[5].encode("ascii")).decode("utf-8", errors="replace")
        measured_elapsed = elapsed_sec if elapsed_sec > 0 else wall_elapsed
        return GenerateResult(
            text=text,
            tokens_generated=completion_tokens,
            tokens_prompt=prompt_tokens,
            elapsed_sec=measured_elapsed,
            tokens_per_sec=completion_tokens / max(measured_elapsed, 1e-6),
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
            "backend": "gguf_core_cpp",
            "model_path": self._model_path,
            "gguf_engine_mode": self.engine_mode,
            "gguf_engine_mode_effective": self.engine_mode,
            "context_window": self.config.context_window,
            "kv_quantization": self.config.kv_quantization,
            "flash_attention": self.config.flash_attention,
            "max_sessions": self.config.max_sessions,
            "ready": self._ready_line,
            "native_cpp_track": {
                "feature_root": str(self._feature_root()),
                "build_dir": str(self._build_dir()),
                "worker_binary": str(self._worker_binary()),
                "llama_library_dir": str(self._default_llama_library_dir()),
            },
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
                "slot_prompt_similarity": self.config.server_slot_prompt_similarity,
            },
            "feature_coverage": {
                "engine_api": True,
                "native_cpp_track_probe_validated": True,
                "in_process_llama_cpp": True,
                "python_managed_llama_server": False,
                "llama_cpp_kv_quantization": True,
                "llama_cpp_flash_attention": self.config.flash_attention,
                "llama_cpp_continuous_batching": True,
                "llama_cpp_context_shift": self.config.server_context_shift,
                "llama_cpp_prompt_cache_reuse": self.config.server_cache_prompt
                and self.config.server_cache_reuse > 0,
                "llama_cpp_kv_unified": self.config.server_kv_unified,
                "native_cpp_policy_core_controls_real_kv": True,
                "hf_attention_mass_compaction": False,
                "residual_layer_skip": False,
            },
            "launch_args": self._last_args,
        }

    def _build_worker_args(self) -> List[str]:
        n_threads = self.config.num_threads if self.config.num_threads > 0 else max(1, (os.cpu_count() or 2) // 2)
        return [
            str(self._worker_binary()),
            "--model",
            self._model_path,
            "--ctx-size",
            str(int(self.config.context_window)),
            "--gpu-layers",
            str(int(self.config.n_gpu_layers)),
            "--batch-size",
            str(min(max(1, int(self.config.server_batch_size)), int(self.config.context_window))),
            "--ubatch-size",
            str(min(max(1, int(self.config.server_ubatch_size)), int(self.config.context_window))),
            "--parallel",
            str(max(1, min(int(self.config.max_sessions), 8))),
            "--threads",
            str(n_threads),
            "--threads-batch",
            str(n_threads),
            "--cache-type",
            str(self.config.kv_quantization),
            "--require-gpu",
            "1" if self.config.require_gpu else "0",
            "--flash-attn",
            "1" if self.config.flash_attention else "0",
            "--mlock",
            "0",
            "--cache-prompt",
            "1" if self.config.server_cache_prompt else "0",
            "--cache-reuse",
            str(int(self.config.server_cache_reuse)),
            "--cache-idle-slots",
            "1" if self.config.server_cache_idle_slots else "0",
            "--slot-prompt-similarity",
            f"{float(self.config.server_slot_prompt_similarity):.8g}",
            "--context-shift",
            "1" if self.config.server_context_shift else "0",
            "--kv-unified",
            "1" if self.config.server_kv_unified else "0",
            "--seed",
            str(int(self.config.seed)),
        ]

    def _worker_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        paths = []
        if self.config.cuda_vendor_path:
            paths.append(str(Path(self.config.cuda_vendor_path).expanduser()))
        else:
            paths.append(str(self._default_cuda_vendor_dir()))
        if self.config.llama_server_path:
            paths.append(str(Path(self.config.llama_server_path).expanduser().parent))
        paths.append(str(self._default_llama_library_dir()))
        current = env.get("LD_LIBRARY_PATH")
        if current:
            paths.append(current)
        env["LD_LIBRARY_PATH"] = ":".join(paths)
        return env

    def _require_proc(self) -> subprocess.Popen[str]:
        if self._proc is None:
            raise RuntimeError("Native GGUF C++ worker is not loaded. Call load() first.")
        if self._proc.poll() is not None:
            raise RuntimeError(f"Native GGUF C++ worker is not running (exit={self._proc.returncode}).")
        return self._proc

    def _new_request_id(self) -> str:
        with self._pending_lock:
            self._next_request_id += 1
            return f"r{self._next_request_id}"

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line or line in {"PONG", "BYE"}:
                    continue
                parts = line.split(" ", 2)
                if len(parts) < 2 or parts[0] not in {"RESULT", "ERR"}:
                    # Some runtimes/debuggers can leak diagnostics such as
                    # "[New LWP ...]" onto stdout. The worker protocol is
                    # request-id framed, so non-protocol lines must not poison
                    # in-flight requests.
                    continue
                request_id = parts[1]
                with self._pending_lock:
                    pending = self._pending.get(request_id)
                if pending is None:
                    continue
                pending.line = line
                pending.event.set()
        except Exception as exc:
            self._reader_error = str(exc)
            self._fail_all_pending(f"native GGUF C++ worker reader failed: {exc}")
        finally:
            code = proc.poll()
            self._fail_all_pending(
                self._with_stderr_tail("native GGUF C++ worker stopped before returning a result")
                + (f" (exit={code})" if code is not None else "")
            )

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw_line in proc.stderr:
            line = raw_line.strip()
            if not line:
                continue
            if self.config.verbose:
                print(line, file=sys.stderr)
            with self._stderr_lock:
                self._stderr_tail.append(line)
                del self._stderr_tail[:-40]

    def _fail_all_pending(self, message: str) -> None:
        with self._pending_lock:
            pending_items = list(self._pending.values())
        for pending in pending_items:
            if not pending.event.is_set():
                pending.error = message
                pending.event.set()

    def _with_stderr_tail(self, message: str) -> str:
        with self._stderr_lock:
            tail = "\n".join(self._stderr_tail[-12:])
        if not tail:
            return message
        return f"{message}; worker stderr tail:\n{tail}"
