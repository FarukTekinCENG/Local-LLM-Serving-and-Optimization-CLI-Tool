from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bootstrap import ROOT, ensure_repo_imports
from .generic_benchmark import run_spec as run_generic_benchmark
from .presets import load_presets, optimization_inventory
from .reporting import (
    make_vega_lite_specs,
    next_run_dir,
    write_csv,
    write_dashboard,
    write_json,
    write_markdown_summary,
    write_ndjson,
)
from .runners import (
    EngineRunner,
    compare_summary,
    default_baseline_runner,
    detect_model_backend,
    load_suite,
    summarize,
)

ensure_repo_imports()

from slimserve import Engine, EngineConfig  # type: ignore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-engine",
        description="Unified CLI for running and benchmarking the project inference engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="List optimization layers and presets")
    inspect_parser.add_argument("--json", action="store_true")

    generate_parser = sub.add_parser("generate", help="Run a model through the engine")
    add_shared_engine_args(generate_parser)
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--max-new-tokens", type=int, default=160)
    generate_parser.add_argument("--temperature", type=float, default=0.2)
    generate_parser.add_argument("--top-p", type=float, default=0.9)
    generate_parser.add_argument("--memory-stats", action="store_true")

    compare_parser = sub.add_parser(
        "compare",
        help="Run auto-benchmark baseline vs engine and store artifacts under tests/runNNN",
    )
    add_shared_engine_args(compare_parser)
    compare_parser.add_argument("--suite", default="default")
    compare_parser.add_argument("--runs", type=int, default=2)
    compare_parser.add_argument("--baseline-api-base")
    compare_parser.add_argument("--baseline-model-id")
    compare_parser.add_argument(
        "--output-root",
        default=str(ROOT / "tests"),
        help="Root directory where runNNN benchmark folders are created",
    )

    benchmark_parser = sub.add_parser("benchmark", help="Engine-only benchmark")
    add_shared_engine_args(benchmark_parser)
    benchmark_parser.add_argument("--suite", default="default")
    benchmark_parser.add_argument("--runs", type=int, default=2)

    matrix_parser = sub.add_parser(
        "benchmark-matrix",
        help="Run a parametrized multi-backend benchmark spec",
    )
    matrix_parser.add_argument("--spec", required=True)
    matrix_parser.add_argument("--output-root", default=str(ROOT / "tests"))

    return parser


def add_shared_engine_args(parser: argparse.ArgumentParser) -> None:
    presets = load_presets()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--preset",
        default="balanced",
        choices=sorted(presets.keys()),
        help="Optimization preset defined in config/engine_presets.json",
    )
    parser.add_argument(
        "--mode",
        default="balanced",
        choices=["balanced", "throughput", "capacity"],
        help="Runtime planning mode used for profile selection",
    )
    parser.add_argument(
        "--runtime-profile",
        default=None,
        help="Optional explicit v002 runtime profile name",
    )
    parser.add_argument("--backend", choices=["auto", "hf", "gguf", "llama_server"], default="auto")
    parser.add_argument("--vram-mib", type=int, default=4096)
    parser.add_argument("--extra-config", default=None, help="Inline JSON object merged into EngineConfig")


def resolve_backend(requested: str, model: str) -> str:
    if requested != "auto":
        return requested
    detected = detect_model_backend(model)
    return "hf" if detected == "hf" else "llama_server"


def parse_extra_config(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--extra-config must be a JSON object")
    return parsed


def command_inspect(as_json: bool) -> int:
    payload = {
        "optimization_layers": optimization_inventory(),
        "presets": [
            {
                "name": preset.name,
                "description": preset.description,
                "benchmark_tags": preset.benchmark_tags,
                "experimental": preset.experimental,
            }
            for preset in load_presets().values()
        ],
    }
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("Optimization inventory:")
    for item in payload["optimization_layers"]:
        print(
            f"- {item['id']}: {item['title']} | runnable={item['runnable']} | "
            f"scope={item['scope']}"
        )
    print("\nCLI presets:")
    for item in payload["presets"]:
        print(f"- {item['name']}: {item['description']}")
    return 0


def _engine_runner_from_args(args) -> EngineRunner:
    presets = load_presets()
    preset = presets[args.preset]
    backend = resolve_backend(args.backend, args.model)
    runner = EngineRunner(
        model=args.model,
        backend=backend,
        preset=preset,
        mode=args.mode,
        runtime_profile_name=args.runtime_profile,
        vram_mib=args.vram_mib,
    )
    extra = parse_extra_config(args.extra_config)
    if extra:
        runner.config = EngineConfig.from_dict({**runner.config.to_dict(), **extra})
    return runner


def command_generate(args) -> int:
    runner = _engine_runner_from_args(args)
    with Engine(args.model, config=runner.config) as engine:
        result = engine.generate(
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        payload = {
            "backend": runner.config.backend,
            "preset": args.preset,
            "runtime_profile": runner.runtime_profile.name,
            "tokens_per_sec": result.tokens_per_sec,
            "latency_sec": result.elapsed_sec,
            "completion_tokens": result.tokens_generated,
            "text": result.text,
        }
        if args.memory_stats:
            payload["memory_stats"] = engine.memory_stats()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _write_report(run_dir: Path, report: Dict[str, Any], sample_rows: List[Dict[str, Any]]) -> None:
    specs = make_vega_lite_specs(report["summary"])
    write_json(run_dir / "manifest.json", report)
    write_json(run_dir / "data" / "summary.json", report["summary"])
    write_ndjson(run_dir / "data" / "samples.ndjson", sample_rows)
    write_csv(
        run_dir / "data" / "summary.csv",
        report["summary"],
        [
            "runner",
            "role",
            "runs",
            "mean_tokens_per_sec",
            "min_tokens_per_sec",
            "max_tokens_per_sec",
            "mean_latency_sec",
            "p95_latency_sec",
            "mean_completion_tokens",
        ],
    )
    write_markdown_summary(run_dir / "summary.md", report)
    write_dashboard(run_dir / "viz" / "dashboard.html", report)
    for name, spec in specs.items():
        write_json(run_dir / "viz" / f"{name}.vl.json", spec)


def command_compare(args) -> int:
    suite = load_suite(args.suite)
    engine_runner = _engine_runner_from_args(args)
    baseline_runner = default_baseline_runner(
        model=args.model,
        backend=resolve_backend(args.backend, args.model),
        api_base=args.baseline_api_base,
        model_id=args.baseline_model_id,
    )
    samples = baseline_runner.run_suite(suite, args.runs) + engine_runner.run_suite(suite, args.runs)
    sample_rows = [sample.to_dict() for sample in samples]
    summary_rows = summarize(samples)
    comparisons = compare_summary(summary_rows)
    run_dir = next_run_dir(Path(args.output_root))
    report = {
        "run_id": run_dir.name,
        "timestamp": dt.datetime.now().isoformat(),
        "model": args.model,
        "suite": suite["name"],
        "engine": {
            "preset": args.preset,
            "mode": args.mode,
            "runtime_profile": engine_runner.runtime_profile.name,
            "backend": engine_runner.config.backend,
            "config": engine_runner.config.to_dict(),
        },
        "baseline": {
            "runner": baseline_runner.name,
            "role": baseline_runner.role,
        },
        "summary": summary_rows,
        "comparisons": comparisons,
    }
    _write_report(run_dir, report, sample_rows)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "summary_md": str(run_dir / "summary.md"),
                "dashboard_html": str(run_dir / "viz" / "dashboard.html"),
                "comparisons": comparisons,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def command_benchmark(args) -> int:
    suite = load_suite(args.suite)
    engine_runner = _engine_runner_from_args(args)
    samples = engine_runner.run_suite(suite, args.runs)
    summary_rows = summarize(samples)
    print(json.dumps({"summary": summary_rows}, indent=2, ensure_ascii=False))
    return 0


def command_benchmark_matrix(args) -> int:
    result = run_generic_benchmark(Path(args.spec), Path(args.output_root))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        return command_inspect(args.json)
    if args.command == "generate":
        return command_generate(args)
    if args.command == "compare":
        return command_compare(args)
    if args.command == "benchmark":
        return command_benchmark(args)
    if args.command == "benchmark-matrix":
        return command_benchmark_matrix(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
