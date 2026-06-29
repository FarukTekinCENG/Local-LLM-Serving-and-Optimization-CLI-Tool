from __future__ import annotations

import json
import py_compile
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def compile_python() -> None:
    for path in sorted((ROOT / "slimengine").glob("*.py")):
        py_compile.compile(str(path), doraise=True)
    for path in sorted((ROOT / "benchmarks").glob("*.py")):
        py_compile.compile(str(path), doraise=True)


def build_cpp() -> Path:
    build = ROOT / "build" / "cpp-smoke"
    subprocess.run(["cmake", "-S", str(ROOT / "cpp"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "-j"], check=True)
    binary = build / "kv_policy_sim"
    if not binary.exists():
        raise AssertionError(f"missing binary: {binary}")
    return binary


def run_cpp(binary: Path) -> None:
    output = subprocess.check_output(
        [
            str(binary),
            "--tokens",
            "4096",
            "--min-context-len",
            "1024",
            "--prefix-protect",
            "128",
            "--recent-window",
            "256",
            "--max-dead-per-round",
            "0.05",
        ],
        text=True,
    )
    data = json.loads(output)
    assert data["tokens"] == 4096
    assert data["selected"] > 0
    assert 0.0 < data["active_ratio_after_one_round"] < 1.0


def main() -> None:
    compile_python()
    binary = build_cpp()
    run_cpp(binary)
    print("smoke_stdlib: ok")


if __name__ == "__main__":
    main()
