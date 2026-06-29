from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from common import build_long_prompt, cuda_snapshot, cuda_sync, require_runtime_deps, reset_cuda

from slimengine import SlimServeConfig, SlimServeEngine


@dataclass
class SingleResult:
    mode: str
    model_name: str
    context_tokens: int
    max_new_tokens: int
    oom: bool
    total_time_sec: float
    avg_decode_latency_ms: Optional[float]
    p50_decode_latency_ms: Optional[float]
    p95_decode_latency_ms: Optional[float]
    allocated_mb: float
    reserved_mb: float
    max_allocated_mb: float
    max_reserved_mb: float
    final_seq_len: Optional[int]
    num_compactions: Optional[int]
    active_kv_ratio: Optional[float]
    estimated_capacity_gain: Optional[float]


def run_one(args, mode: str) -> SingleResult:
    np, torch = require_runtime_deps()
    cfg = SlimServeConfig(
        min_context_len=args.min_context_len,
        prefix_protect=args.prefix_protect,
        recent_window=args.recent_window,
        compaction_threshold=args.compaction_threshold,
        max_dead_per_round=args.max_dead_per_round,
        max_total_dead=args.max_total_dead,
        max_new_tokens=args.max_new_tokens,
        verbose=False,
    )
    if mode == "baseline":
        cfg.max_total_dead = 0.0
        cfg.compaction_threshold = 1.0

    engine = None
    try:
        reset_cuda(torch)
        engine = SlimServeEngine(args.model, cfg, args.device)
        prompt = build_long_prompt(engine.tokenizer, args.context)
        start = time.perf_counter()
        engine.generate(prompt, args.max_new_tokens)
        cuda_sync(torch)
        elapsed = time.perf_counter() - start
        snap = cuda_snapshot(torch)
        report = engine.report()
        return SingleResult(
            mode=mode,
            model_name=args.model,
            context_tokens=args.context,
            max_new_tokens=args.max_new_tokens,
            oom=False,
            total_time_sec=elapsed,
            avg_decode_latency_ms=report["avg_decode_latency_ms"],
            p50_decode_latency_ms=report["p50_decode_latency_ms"],
            p95_decode_latency_ms=report["p95_decode_latency_ms"],
            allocated_mb=snap["allocated_mb"],
            reserved_mb=snap["reserved_mb"],
            max_allocated_mb=snap["max_allocated_mb"],
            max_reserved_mb=snap["max_reserved_mb"],
            final_seq_len=report["final_seq_len"],
            num_compactions=report["num_compactions"],
            active_kv_ratio=report["last_active_kv_ratio"],
            estimated_capacity_gain=report["estimated_capacity_gain"],
        )
    except torch.cuda.OutOfMemoryError:
        snap = cuda_snapshot(torch)
        return SingleResult(
            mode=mode,
            model_name=args.model,
            context_tokens=args.context,
            max_new_tokens=args.max_new_tokens,
            oom=True,
            total_time_sec=0.0,
            avg_decode_latency_ms=None,
            p50_decode_latency_ms=None,
            p95_decode_latency_ms=None,
            allocated_mb=snap["allocated_mb"],
            reserved_mb=snap["reserved_mb"],
            max_allocated_mb=snap["max_allocated_mb"],
            max_reserved_mb=snap["max_reserved_mb"],
            final_seq_len=None,
            num_compactions=None,
            active_kv_ratio=None,
            estimated_capacity_gain=None,
        )
    finally:
        del engine
        reset_cuda(torch)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", default="single_capacity_results.json")
    parser.add_argument("--min-context-len", type=int, default=1024)
    parser.add_argument("--prefix-protect", type=int, default=128)
    parser.add_argument("--recent-window", type=int, default=256)
    parser.add_argument("--compaction-threshold", type=float, default=0.30)
    parser.add_argument("--max-dead-per-round", type=float, default=0.05)
    parser.add_argument("--max-total-dead", type=float, default=0.35)
    args = parser.parse_args()

    results = [asdict(run_one(args, "baseline")), asdict(run_one(args, "optimized"))]
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
