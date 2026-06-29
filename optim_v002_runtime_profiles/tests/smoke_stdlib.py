from __future__ import annotations

import json
import py_compile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for path in sorted((ROOT / "slimprofiles").glob("*.py")):
        py_compile.compile(str(path), doraise=True)

    out = subprocess.check_output(
        [
            "python3",
            "-m",
            "slimprofiles.planner",
            "--profiles",
            str(ROOT / "profiles" / "runtime_profiles.tsv"),
            "--mode",
            "throughput",
            "--backend",
            "llama_cpp",
            "--vram-mib",
            "4096",
            "--model",
            "/models/test.gguf",
            "--json",
        ],
        cwd=str(ROOT),
        env={"PYTHONPATH": str(ROOT)},
        text=True,
    )
    data = json.loads(out)
    assert data["selected"]["name"] == "llama-throughput-q4-p6"
    assert data["env"]["GGML_CUDA_FORCE_MMQ"] == "1"
    assert "--cache-type-k" in data["llama_cpp_args"]
    print("runtime profile smoke: ok")


if __name__ == "__main__":
    main()
