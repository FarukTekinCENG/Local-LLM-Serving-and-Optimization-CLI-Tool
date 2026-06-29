from __future__ import annotations

import py_compile
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def compile_python() -> None:
    for path in sorted((ROOT / "slimbridge").glob("*.py")):
        py_compile.compile(str(path), doraise=True)


def build_native() -> None:
    build = ROOT / "build"
    subprocess.run(["cmake", "-S", str(ROOT / "cpp"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "-j"], check=True)


def run_probe() -> None:
    subprocess.run([str(ROOT / "build" / "slimserve_bridge_probe")], check=True)


def run_ctypes() -> None:
    code = """
from slimbridge.core import BridgeConfig, BridgeSession
with BridgeSession(BridgeConfig(min_context_len=1024, compaction_interval=4, compaction_threshold=0.2, max_dead_per_round=0.1, max_total_dead=0.4), 11, 2048) as sess:
    for _ in range(16):
        sess.append_token()
        sess.maybe_compact()
    summary = sess.summary()
    assert summary["absolute_position_cursor"] == 2064
    assert summary["compaction_count"] > 0
    assert summary["seq_len"] < 2064
    assert summary["active_tokens"] + summary["dead_tokens"] == summary["seq_len"]
"""
    subprocess.run(["python3", "-c", code], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT)}, check=True)


def main() -> None:
    compile_python()
    build_native()
    run_probe()
    run_ctypes()
    print("optim_v004 smoke: ok")


if __name__ == "__main__":
    main()
