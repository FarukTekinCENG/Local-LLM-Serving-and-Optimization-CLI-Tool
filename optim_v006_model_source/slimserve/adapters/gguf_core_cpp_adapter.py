from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

from .llama_server_adapter import LlamaServerAdapter
from ..gguf_modes import OPTIM_GGUF_CORE_CPP


class GGUFCoreCppAdapter(LlamaServerAdapter):
    """
    Isolated GGUF C++ feature track.

    Today this mode keeps the proven CUDA llama.cpp server runtime, but removes
    the `llama-cpp-python` dependency and validates the dedicated v012 C++
    surface before launch. This lets us benchmark a separate feature mode now
    while the true in-process backend is still under construction.
    """

    engine_mode = OPTIM_GGUF_CORE_CPP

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
    def _probe_source(cls) -> Path:
        return cls._feature_root() / "cpp" / "src" / "gguf_core_cpp_probe.cpp"

    @classmethod
    def _probe_is_fresh(cls) -> bool:
        probe = cls._probe_binary()
        source = cls._probe_source()
        if not probe.exists() or not source.exists():
            return False
        return probe.stat().st_mtime_ns >= source.stat().st_mtime_ns

    @classmethod
    def preflight(cls) -> None:
        feature_root = cls._feature_root()
        if not feature_root.exists():
            raise RuntimeError(f"GGUF C++ feature track directory not found: {feature_root}")

        cmake = shutil.which("cmake")
        if cmake is None:
            raise RuntimeError(
                "GGUF engine mode 'optim_gguf_core_cpp' requires cmake to build the v012 probe."
            )

        if not cls._probe_is_fresh():
            build_dir = cls._build_dir()
            build_dir.mkdir(parents=True, exist_ok=True)
            configure = subprocess.run(
                [cmake, "-S", str(feature_root / "cpp"), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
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
            raise RuntimeError(
                "optim_gguf_core_cpp probe failed: "
                f"{probe.stdout.strip()[-4000:]}"
            )

    def load(self) -> None:
        self.preflight()
        super().load()

    def get_memory_stats(self) -> Dict[str, Any]:
        stats = super().get_memory_stats()
        stats["backend"] = "llama_server"
        stats["gguf_engine_mode"] = self.engine_mode
        stats["gguf_engine_mode_effective"] = self.engine_mode
        stats["native_cpp_track"] = {
            "feature_root": str(self._feature_root()),
            "build_dir": str(self._build_dir()),
            "probe_binary": str(self._probe_binary()),
        }
        feature_coverage = dict(stats.get("feature_coverage", {}))
        feature_coverage["native_cpp_track_probe_validated"] = True
        feature_coverage["native_cpp_policy_core_controls_real_kv"] = False
        feature_coverage["in_process_llama_cpp"] = False
        feature_coverage["python_managed_llama_server"] = True
        stats["feature_coverage"] = feature_coverage
        return stats
