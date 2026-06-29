#!/usr/bin/env python3
"""
Performance & Resource Benchmark Tool (v007)
==============================================
Compares:
1. Flash Attention (ON vs OFF)
2. KV Cache Quantization (F16 vs Q8_0 vs Q4_0)

Measures:
- Tokens per second (generation throughput)
- Peak VRAM footprint (MB)
- Session initialization latency (sec)
"""

import argparse
import sys
import os
import time
import json
import logging

# Add parent path to import slimserve
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "optim_v006_model_source")))

try:
    from slimserve import Engine, EngineConfig
    import torch
except ImportError:
    print("[ERROR] Please install dependencies first using install.sh")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("slimserve.benchmark")


def run_single_benchmark(model_path: str, config: EngineConfig, prompt: str, max_tokens: int) -> dict:
    engine = Engine(model_path, config=config)
    t_load_start = time.time()
    engine.load()
    load_time = time.time() - t_load_start

    # Track GPU memory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_gen_start = time.time()
    res = engine.generate(prompt, max_new_tokens=max_tokens, temperature=0.0)
    gen_time = time.time() - t_gen_start

    peak_vram = 0
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)  # MB

    engine.unload()

    return {
        "load_time_sec": load_time,
        "generation_time_sec": gen_time,
        "tokens_per_sec": res.tokens_per_sec,
        "active_kv_ratio": res.active_kv_ratio,
        "peak_vram_mb": peak_vram
    }


def main():
    parser = argparse.ArgumentParser(description="SlimServe v007 Performance Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model path or HF id")
    parser.add_argument("--prompt", type=str, default="Explain artificial neural networks in three sentences.", help="Prompt")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max new tokens")
    parser.add_argument("--report-json", type=str, default="reports/perf_report.json", help="Save location")
    args = parser.parse_args()

    # Detect backend
    temp_config = EngineConfig(model_path=args.model)
    from slimserve.engine import _detect_backend
    backend = _detect_backend(args.model)

    print(f"=== Starting SlimServe v007 Benchmark | Backend: {backend} ===")
    results = {}

    if backend == "gguf":
        # Benchmark GGUF specific KV configurations
        configs = [
            ("KV_F16_NoFlash", EngineConfig(kv_quantization="f16", flash_attention=False, max_sessions=1)),
            ("KV_F16_Flash", EngineConfig(kv_quantization="f16", flash_attention=True, max_sessions=1)),
            ("KV_Q8_Flash", EngineConfig(kv_quantization="q8_0", flash_attention=True, max_sessions=1)),
            ("KV_Q4_Flash", EngineConfig(kv_quantization="q4_0", flash_attention=True, max_sessions=1)),
        ]
    else:
        # Benchmark HuggingFace specific configurations
        configs = [
            ("Baseline_NoFlash", EngineConfig(flash_attention=False, kv_compaction_enabled=False)),
            ("Compacted_NoFlash", EngineConfig(flash_attention=False, kv_compaction_enabled=True)),
            ("Compacted_Flash", EngineConfig(flash_attention=True, kv_compaction_enabled=True)),
        ]

    for name, cfg in configs:
        print(f"\nRunning config: {name}...")
        try:
            metrics = run_single_benchmark(args.model, cfg, args.prompt, args.max_tokens)
            results[name] = metrics
            print(f"  Speed:    {metrics['tokens_per_sec']:.2f} tok/s")
            print(f"  VRAM:     {metrics['peak_vram_mb']:.1f} MB")
            print(f"  KV Ratio: {metrics['active_kv_ratio']:.4f}")
        except Exception as e:
            print(f"  Failed: {e}")
            results[name] = {"error": str(e)}

    os.makedirs(os.path.dirname(args.report_json) or '.', exist_ok=True)
    with open(args.report_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBenchmark completed. Report written to {args.report_json}")


if __name__ == "__main__":
    main()
