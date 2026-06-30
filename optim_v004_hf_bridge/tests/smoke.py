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
with BridgeSession(BridgeConfig(min_context_len=32, prefix_protect=4, recent_window=4, anchor_stride=8, compaction_interval=1, compaction_threshold=0.2, max_dead_per_round=0.5, max_total_dead=0.8), 12, 32) as sess:
    sess.append_token()
    event = sess.maybe_compact()
    assert event["old_len"] == 33
    assert event["new_len"] == 17
    assert event["dropped"] == 16
    assert sess.active_indices() == [0, 1, 2, 3, 8, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
with BridgeSession(BridgeConfig(min_context_len=32, prefix_protect=4, recent_window=4, anchor_stride=8, compaction_interval=1, compaction_threshold=0.02, max_dead_per_round=0.04, max_total_dead=0.8), 13, 32) as sess:
    sess.append_token()
    scores = [1.0] * 33
    scores[21] = 0.0
    sess.update_token_importance(scores, beta=0.0)
    event = sess.maybe_compact()
    assert event["old_len"] == 33
    assert event["new_len"] == 32
    assert event["dropped"] == 1
    assert sess.active_indices() == [i for i in range(33) if i != 21]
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
