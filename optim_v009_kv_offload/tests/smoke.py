#!/usr/bin/env python3
"""
v009 Smoke Test — stdlib only, no torch / transformers required.
Tests:
  1. Python syntax compile of kv_offload.py
  2. KVBlock dataclass instantiation
  3. KVOffloadController register + stats logic
  4. estimate_max_context capacity formula
  5. Quantise/dequantise round-trip via numpy (if available)
"""
from __future__ import annotations

import math
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ── 1. Syntax check ─────────────────────────────────────────────────────────
def test_syntax():
    for p in sorted((ROOT / "slimserve").glob("*.py")):
        py_compile.compile(str(p), doraise=True)
    print("  [1] Syntax: ok")


# ── 2. Dataclass instantiation ───────────────────────────────────────────────
def test_kv_block():
    from slimserve.kv_offload import KVBlock
    b = KVBlock(
        block_id=0,
        session_id="test",
        layer_count=32,
        block_size=64,
        token_start=0,
        token_end=64,
        importance=0.75,
    )
    assert b.on_gpu is True
    assert b.cpu_keys is None
    print("  [2] KVBlock: ok")


# ── 3. Controller register + stats ──────────────────────────────────────────
def test_controller():
    from slimserve.kv_offload import KVOffloadController
    ctrl = KVOffloadController(session_id="s1", block_size=64)
    positions = list(range(512))
    scores = [0.1 if i < 256 else 0.9 for i in range(512)]
    ctrl.register_tokens(positions, scores)
    s = ctrl.stats()
    assert s["total_blocks"] == 8           # 512 tokens / 64 block_size
    assert s["gpu_blocks"] == 8
    assert s["cpu_blocks"] == 0
    assert s["eviction_count"] == 0
    print(f"  [3] Controller register: ok (blocks={s['total_blocks']})")


# ── 4. estimate_max_context capacity formula ─────────────────────────────────
def test_capacity_estimator():
    from slimserve.kv_offload import estimate_max_context

    # Llama-3.2-1B-like: hidden=2048, 16 layers, 32 heads, head_dim=64
    result_fp16 = estimate_max_context(
        model_hidden_dim=2048,
        n_layers=16,
        n_heads=32,
        head_dim=64,
        vram_total_mib=4096,
        kv_quant="fp16",
        cpu_offload_ratio=0.0,
        vram_model_mib=1200,
    )
    result_int8 = estimate_max_context(
        model_hidden_dim=2048,
        n_layers=16,
        n_heads=32,
        head_dim=64,
        vram_total_mib=4096,
        kv_quant="int8",
        cpu_offload_ratio=0.0,
        vram_model_mib=1200,
    )
    result_offload = estimate_max_context(
        model_hidden_dim=2048,
        n_layers=16,
        n_heads=32,
        head_dim=64,
        vram_total_mib=4096,
        kv_quant="int8",
        cpu_offload_ratio=0.60,
        vram_model_mib=1200,
    )

    # int8 should give 2x more context than fp16
    assert result_int8["max_context_tokens"] > result_fp16["max_context_tokens"], \
        "int8 should allow more context than fp16"
    # Offload should give more than GPU-only
    assert result_offload["max_context_tokens"] > result_int8["max_context_tokens"], \
        "CPU offload should expand capacity beyond GPU-only"

    print(f"  [4] Capacity estimator:")
    print(f"        fp16  GPU-only : {result_fp16['max_context_tokens']:,} tokens "
          f"({result_fp16['effective_capacity_x']}x baseline)")
    print(f"        int8  GPU-only : {result_int8['max_context_tokens']:,} tokens "
          f"({result_int8['effective_capacity_x']}x baseline)")
    print(f"        int8 +60% CPU  : {result_offload['max_context_tokens']:,} tokens "
          f"({result_offload['effective_capacity_x']}x baseline)")


# ── 5. Numpy round-trip (optional) ───────────────────────────────────────────
def test_numpy_roundtrip():
    try:
        import numpy as np
    except ImportError:
        print("  [5] Numpy round-trip: skipped (numpy not installed)")
        return

    from slimserve.kv_offload import _quantise_int8, _dequantise_int8
    arr = np.random.randn(2, 8, 64, 64).astype(np.float32)
    q, scale, zp = _quantise_int8(arr)
    restored = _dequantise_int8(q, scale, zp).astype(np.float32)
    # Mean absolute error should be < 0.02 * signal range
    mae = float(np.abs(arr - restored).mean())
    signal_range = float(arr.max() - arr.min())
    assert mae < 0.02 * signal_range, f"Round-trip MAE too large: {mae:.4f}"
    print(f"  [5] Numpy round-trip: ok (MAE={mae:.5f}, range={signal_range:.3f})")


# ────────────────────────────────────────────────────────────────────────────
def main():
    print("=== SlimServe v009 KV Offload Smoke Test ===")
    test_syntax()
    test_kv_block()
    test_controller()
    test_capacity_estimator()
    test_numpy_roundtrip()
    print("v009 smoke PASS")


if __name__ == "__main__":
    main()
