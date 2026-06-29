#!/usr/bin/env python3
"""
SlimServe CLI Run/Benchmark Tool
================================
Run inference or benchmark any HuggingFace or GGUF model:
    python3 run.py --model HuggingFaceTB/SmolLM-135M
    python3 run.py --model /path/to/model.gguf --benchmark
"""

import argparse
import sys
import logging
import json

from slimserve import Engine, EngineConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("slimserve.cli")


def main():
    parser = argparse.ArgumentParser(description="SlimServe Model Engine CLI")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model id, local dir, or GGUF path (ollama://, lmstudio:// prefix supported)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain the importance of optimization in high-performance computing systems in one paragraph.",
        help="Prompt to run generation on"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p nucleus sampling threshold"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark mode instead of single-shot generation"
    )
    parser.add_argument(
        "--no-compaction",
        action="store_true",
        help="Disable KV cache compaction"
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Disable predictive layer skipping"
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=2048,
        help="Context window length"
    )
    parser.add_argument(
        "--kv-quant",
        type=str,
        default="q8_0",
        choices=["f16", "q8_0", "q4_0"],
        help="GGUF KV cache quantization"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    # Configure engine settings
    config = EngineConfig(
        model_path=args.model,
        context_window=args.context_window,
        kv_compaction_enabled=not args.no_compaction,
        layer_skip_enabled=not args.no_skip,
        kv_quantization=args.kv_quant,
        verbose=args.verbose
    )

    try:
        engine = Engine(args.model, config=config)
        engine.load()

        if args.benchmark:
            logger.info("Running benchmark...")
            results = engine.benchmark(
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                n_runs=3
            )
            print("\n=== Benchmark Results ===")
            print(json.dumps(results, indent=2))
        else:
            logger.info("Running single generation...")
            t_start = engine.generate(
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p
            )
            print("\n=== Prompt ===")
            print(args.prompt)
            print("\n=== Generation ===")
            print(t_start.text)
            print("\n=== Performance Metrics ===")
            print(f"Tokens Prompt:      {t_start.tokens_prompt}")
            print(f"Tokens Generated:   {t_start.tokens_generated}")
            print(f"Generation Speed:   {t_start.tokens_per_sec:.2f} tokens/sec")
            print(f"Active KV Ratio:    {t_start.active_kv_ratio:.4f}")
            print(f"Memory Stats:")
            print(json.dumps(engine.memory_stats(), indent=2))

    except Exception as e:
        logger.error("Engine execution failed", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
