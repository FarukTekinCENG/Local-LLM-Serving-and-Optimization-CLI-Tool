from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bootstrap import ROOT, ensure_repo_imports
from .generic_benchmark import run_spec as run_generic_benchmark
from .model_registry import (
    default_context_length_for,
    default_runtime_profile_for,
    install_hf_gguf,
    lookup_model_spec,
    make_openai_config,
    resolve_model,
)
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
from slimserve.adapters.gguf_core_cpp_adapter import GGUFCoreCppAdapter  # type: ignore
from slimserve.gguf_modes import (  # type: ignore
    GGUF_ENGINE_MODES,
    OPTIM_GGUF_CORE_CPP,
    OPTIM_GGUF_CORE_PYTHON,
    is_cpp_gguf_engine_mode,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-engine",
        description="Unified CLI for running and benchmarking the project inference engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="List optimization layers and presets")
    inspect_parser.add_argument("--json", action="store_true")

    native_parser = sub.add_parser("native-smoke", help="Build and smoke-test the native C++ bridge")
    native_parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip CMake build and only run the bridge probe/Python ctypes smoke",
    )

    native_benchmark_parser = sub.add_parser(
        "native-benchmark",
        help="Benchmark live HuggingFace inference with the native C++ bridge",
    )
    native_benchmark_parser.add_argument(
        "--model",
        required=True,
        help="HF model id or existing local HF model directory; do not pass a placeholder path",
    )
    native_benchmark_parser.add_argument("--runs", type=int, default=1)
    native_benchmark_parser.add_argument("--parallel", type=int, default=1)
    native_benchmark_parser.add_argument("--context-window", type=int, default=4096)
    native_benchmark_parser.add_argument("--max-new-tokens", type=int, default=64)
    native_benchmark_parser.add_argument("--temperature", type=float, default=0.0)
    native_benchmark_parser.add_argument("--top-p", type=float, default=0.9)
    native_benchmark_parser.add_argument(
        "--prompt",
        default="Write a compact technical note about local model inference optimization.",
    )
    native_benchmark_parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=1,
        help="Repeat the prompt text to exercise longer prompt/KV paths",
    )
    native_benchmark_parser.add_argument("--kv-min-context-len", type=int, default=1024)
    native_benchmark_parser.add_argument("--kv-compaction-interval", type=int, default=8)
    native_benchmark_parser.add_argument("--kv-compaction-threshold", type=float, default=0.30)
    native_benchmark_parser.add_argument("--kv-max-dead-ratio", type=float, default=0.30)
    native_benchmark_parser.add_argument("--kv-recent-window", type=int, default=256)
    native_benchmark_parser.add_argument("--kv-prefix-protect", type=int, default=128)
    native_benchmark_parser.add_argument("--native-anchor-stride", type=int, default=128)
    native_benchmark_parser.add_argument(
        "--hf-quantization",
        choices=["none", "bnb-4bit", "bnb-8bit", "prequantized"],
        default="none",
        help=(
            "Apply the same HuggingFace load quantization to baseline and engine runners. "
            "Use prequantized only with HF checkpoints that already contain quantization_config."
        ),
    )
    native_benchmark_parser.add_argument(
        "--hf-device-map",
        choices=["auto", "gpu"],
        default="auto",
        help=(
            "HF placement policy for CUDA runs. auto lets Accelerate offload modules to CPU "
            "when the model cannot fit in VRAM; gpu forces the whole model onto GPU."
        ),
    )
    native_benchmark_parser.add_argument(
        "--hf-gpu-memory-mib",
        type=int,
        default=0,
        help="CUDA memory cap for HF auto placement in MiB; 0 derives it from free VRAM.",
    )
    native_benchmark_parser.add_argument(
        "--hf-cpu-memory-mib",
        type=int,
        default=0,
        help="Optional CPU memory cap for HF auto placement in MiB; 0 leaves it to Accelerate.",
    )
    native_benchmark_parser.add_argument(
        "--hf-gpu-memory-margin-mib",
        type=int,
        default=768,
        help="VRAM safety margin subtracted from free CUDA memory for HF auto placement.",
    )
    native_benchmark_parser.add_argument(
        "--hf-offload-folder",
        default="",
        help="Optional disk offload folder for HF auto placement if CPU memory is constrained.",
    )
    native_benchmark_parser.add_argument(
        "--native-attention-scores",
        action="store_true",
        help="Feed HF attention scores into the native C++ compaction policy",
    )
    native_benchmark_parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    native_benchmark_parser.add_argument("--output-root", default=str(ROOT / "tests"))
    native_benchmark_parser.add_argument("--baseline-api-base", help="Optional OpenAI-compatible external baseline")
    native_benchmark_parser.add_argument("--baseline-model-id", help="Model id for --baseline-api-base")
    native_benchmark_parser.add_argument("--skip-native-smoke", action="store_true")
    native_benchmark_parser.add_argument(
        "--allow-native-fallback",
        action="store_true",
        help="Do not fail engine-native-cpp if the bridge library is unavailable",
    )
    native_benchmark_parser.add_argument(
        "--require-native-compaction",
        action="store_true",
        help="Return non-zero unless engine-native-cpp records at least one native compaction event",
    )

    generate_parser = sub.add_parser("generate", help="Run a model through the engine")
    add_shared_engine_args(generate_parser)
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--max-new-tokens", type=int, default=160)
    generate_parser.add_argument("--temperature", type=float, default=0.2)
    generate_parser.add_argument("--top-p", type=float, default=0.9)
    generate_parser.add_argument("--memory-stats", action="store_true")

    install_parser = sub.add_parser("install", help="Resolve/download an installable GGUF model")
    install_parser.add_argument("--model", required=True)
    install_parser.add_argument("--hf-repo", help="Explicit Hugging Face GGUF repository")
    install_parser.add_argument("--hf-file", help="GGUF filename inside --hf-repo")
    install_parser.add_argument("--cache-dir", type=Path, help="Model cache root outside this repo")

    serve_parser = sub.add_parser(
        "serve",
        help="Start an OpenAI-compatible local /v1 endpoint backed by the engine",
    )
    add_shared_engine_args(serve_parser)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=18082)
    serve_parser.add_argument("--model-id", help="Public OpenAI model id/alias")
    serve_parser.add_argument("--api-key", default="", help="Optional llama-server API key gate")
    serve_parser.add_argument("--context-length", type=int, help="Override runtime context length")
    serve_parser.add_argument("--parallel", type=int, help="Override number of server slots")
    serve_parser.add_argument("--cache-dir", type=Path, help="Model cache root outside this repo")
    serve_parser.add_argument("--hf-repo", help="Explicit Hugging Face GGUF repository")
    serve_parser.add_argument("--hf-file", help="GGUF filename inside --hf-repo")
    serve_parser.add_argument(
        "--install",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download catalog/HF GGUF models when not already present",
    )

    config_parser = sub.add_parser(
        "config",
        help="Print a Continue/OpenAI-compatible config for the local endpoint",
    )
    config_parser.add_argument("--model", required=True)
    config_parser.add_argument("--model-id", help="Public OpenAI model id/alias")
    config_parser.add_argument("--host", default="127.0.0.1")
    config_parser.add_argument("--port", type=int, default=18082)
    config_parser.add_argument("--api-base", help="Full API base; defaults to http://host:port/v1/")
    config_parser.add_argument("--api-key", default="local-direct")
    config_parser.add_argument("--context-length", type=int)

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
    matrix_parser.add_argument(
        "--gguf-engine-mode",
        choices=list(GGUF_ENGINE_MODES),
        default=OPTIM_GGUF_CORE_PYTHON,
        help="Override the GGUF engine implementation for engine runners in the selected spec.",
    )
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
    parser.add_argument(
        "--gguf-engine-mode",
        choices=list(GGUF_ENGINE_MODES),
        default=OPTIM_GGUF_CORE_PYTHON,
        help="Select the GGUF engine implementation while keeping runtime/profile hyperparameters shared.",
    )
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


def command_native_smoke(args) -> int:
    smoke = ROOT / "optim_v004_hf_bridge" / "tests" / "smoke.py"
    cmd = [sys.executable, str(smoke)]
    if args.no_build:
        code = (
            "from slimbridge.core import BridgeConfig, BridgeSession\n"
            "with BridgeSession(BridgeConfig(min_context_len=1024), 1, 1024) as sess:\n"
            "    sess.append_token()\n"
            "    assert sess.summary()['absolute_position_cursor'] == 1025\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT / "optim_v004_hf_bridge"),
            env={**os.environ, "PYTHONPATH": str(ROOT / "optim_v004_hf_bridge")},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    else:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    print(
        json.dumps(
            {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": proc.stdout[-4000:],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return proc.returncode


def _native_benchmark_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _missing_python_modules(module_names: List[str]) -> List[str]:
    return [name for name in module_names if importlib.util.find_spec(name) is None]


def _looks_like_placeholder_model_ref(model: str) -> bool:
    normalized = model.strip().lower()
    return normalized in {
        "/path/to/huggingface-model",
        "/path/to/hf-model",
        "/path/to/model",
        "path/to/huggingface-model",
        "path/to/hf-model",
        "path/to/model",
    } or normalized.startswith("/path/to/")


def _is_local_model_path(model: str) -> bool:
    path = Path(model).expanduser()
    return path.is_absolute() or model.startswith(("./", "../", "~"))


def _validate_local_model_reference(model: str, command_name: str) -> None:
    if not _is_local_model_path(model):
        return
    path = Path(model).expanduser()
    if path.exists():
        return
    raise FileNotFoundError(
        f"{command_name} model path not found: {path}. "
        "If this is a GGUF file, pass the full path as one shell argument on a single line."
    )


def _validate_native_benchmark_inputs(args) -> None:
    model = args.model.strip()
    if not model:
        raise ValueError("native-benchmark --model cannot be empty")
    if _looks_like_placeholder_model_ref(model):
        raise ValueError(
            "native-benchmark --model must be a real HuggingFace model id or local HF directory. "
            "Replace the placeholder with a path like /home/terminal/models/my-hf-model or a Hub id."
        )
    if model.endswith(".gguf"):
        raise ValueError(
            "native-benchmark requires a HuggingFace-format model, not a GGUF file. "
            "Use benchmark-matrix with config/benchmark_specs/lmstudio_gemma4_engine_value.json "
            "for Gemma4 E4B GGUF runtime benchmarks."
        )
    catalog_spec = lookup_model_spec(model)
    if catalog_spec is not None and catalog_spec.backend != "hf":
        raise ValueError(
            f"native-benchmark cannot use catalog model '{catalog_spec.name}' because it is "
            f"backend={catalog_spec.backend}. Native C++ bridge benchmarking currently requires "
            "a HuggingFace-format model directory or HF Hub id."
        )
    if _is_local_model_path(model) and not Path(model).expanduser().exists():
        raise FileNotFoundError(f"HuggingFace model directory not found: {model}")

    quantization = getattr(args, "hf_quantization", "none")
    hf_device_map = getattr(args, "hf_device_map", "auto")
    if hf_device_map not in {"auto", "gpu"}:
        raise ValueError("--hf-device-map must be either 'auto' or 'gpu'")
    for name in ("hf_gpu_memory_mib", "hf_cpu_memory_mib", "hf_gpu_memory_margin_mib"):
        if int(getattr(args, name, 0)) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative")
    missing = _missing_python_modules(["torch", "transformers", "huggingface_hub"])
    if quantization in {"bnb-4bit", "bnb-8bit"}:
        missing.extend(_missing_python_modules(["bitsandbytes", "accelerate"]))
    if hf_device_map == "auto" and getattr(args, "device", "auto") == "cuda":
        missing.extend(_missing_python_modules(["accelerate"]))
    if quantization == "prequantized":
        missing.extend(_missing_python_modules(["accelerate"]))
        if _is_local_model_path(model):
            config_path = Path(model).expanduser() / "config.json"
            if not config_path.exists():
                raise FileNotFoundError(f"prequantized HF model config not found: {config_path}")
            with config_path.open("r", encoding="utf-8") as handle:
                model_config = json.load(handle)
            if not isinstance(model_config.get("quantization_config"), dict):
                raise ValueError(
                    "--hf-quantization prequantized requires a HF checkpoint that already contains "
                    "config.json:quantization_config. The selected model is not pre-quantized; "
                    "runtime bnb quantization is a different path and can still OOM on a 4GB GPU."
                )
    if missing:
        missing = sorted(set(missing))
        raise RuntimeError(
            "native-benchmark requires Python packages missing from the active environment: "
            f"{', '.join(missing)}. Install them in this environment, for example: "
            "python -m pip install torch transformers huggingface_hub accelerate bitsandbytes. "
            "--skip-native-smoke only skips the C++ bridge smoke; it does not remove HF runtime dependencies."
        )
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("native-benchmark --device cuda requires torch.cuda.is_available() == True")


def _native_benchmark_hf_loading_config(args) -> Dict[str, Any]:
    return {
        "hf_quantization": getattr(args, "hf_quantization", "none"),
        "hf_device_map": getattr(args, "hf_device_map", "auto"),
        "hf_gpu_memory_mib": int(getattr(args, "hf_gpu_memory_mib", 0)),
        "hf_cpu_memory_mib": int(getattr(args, "hf_cpu_memory_mib", 0)),
        "hf_gpu_memory_margin_mib": int(getattr(args, "hf_gpu_memory_margin_mib", 768)),
        "hf_offload_folder": getattr(args, "hf_offload_folder", ""),
    }


def _native_benchmark_spec(args) -> Dict[str, Any]:
    prompt = " ".join([args.prompt.strip()] * max(1, int(args.prompt_repeat)))
    device = _native_benchmark_device(args.device)
    hf_loading_config = _native_benchmark_hf_loading_config(args)
    runners: List[Dict[str, Any]] = [
        {
            "name": "hf-native-unoptimized",
            "role": "baseline",
            "baseline_kind": "unoptimized",
            "comparison_label": "Transformers AutoModelForCausalLM.generate without engine policy",
            "type": "hf_native",
            "model": "$models.hf_model",
            "device": device,
            "allow_failure": False,
            **hf_loading_config,
        },
        {
            "name": "engine-python-policy",
            "role": "baseline",
            "baseline_kind": "same_hyperparams_provider",
            "comparison_label": "Engine HF path with Python KV policy",
            "type": "engine",
            "model": "$models.hf_model",
            "backend": "hf",
            "allow_failure": False,
            "config": {
                "backend": "hf",
                "device": device,
                "context_window": int(args.context_window),
                "max_sessions": int(args.parallel),
                "native_core_enabled": False,
                "native_core_required": False,
                "flash_attention": False,
                "kv_compaction_enabled": True,
                "kv_min_context_len": int(args.kv_min_context_len),
                "kv_compaction_interval": int(args.kv_compaction_interval),
                "kv_compaction_threshold": float(args.kv_compaction_threshold),
                "kv_max_dead_ratio": float(args.kv_max_dead_ratio),
                "kv_recent_window": int(args.kv_recent_window),
                "kv_prefix_protect": int(args.kv_prefix_protect),
                "layer_skip_enabled": False,
                "require_gpu": device == "cuda",
                **hf_loading_config,
            },
        },
    ]
    if args.baseline_api_base and args.baseline_model_id:
        runners.append(
            {
                "name": "external-openai-compatible",
                "role": "baseline",
                "baseline_kind": "external_provider",
                "comparison_label": "External OpenAI-compatible baseline",
                "type": "openai_api",
                "api_base": args.baseline_api_base,
                "model": args.baseline_model_id,
                "allow_failure": True,
            }
        )
    compare_to = ["hf-native-unoptimized", "engine-python-policy"]
    if args.baseline_api_base and args.baseline_model_id:
        compare_to.append("external-openai-compatible")
    runners.append(
        {
            "name": "engine-native-cpp",
            "role": "engine",
            "type": "engine",
            "model": "$models.hf_model",
            "backend": "hf",
            "compare_to": compare_to,
            "config": {
                "backend": "hf",
                "device": device,
                "context_window": int(args.context_window),
                "max_sessions": int(args.parallel),
                "native_core_enabled": True,
                "native_core_required": not args.allow_native_fallback,
                "flash_attention": False,
                "kv_compaction_enabled": True,
                "kv_min_context_len": int(args.kv_min_context_len),
                "kv_compaction_interval": int(args.kv_compaction_interval),
                "kv_compaction_threshold": float(args.kv_compaction_threshold),
                "kv_max_dead_ratio": float(args.kv_max_dead_ratio),
                "kv_recent_window": int(args.kv_recent_window),
                "kv_prefix_protect": int(args.kv_prefix_protect),
                "native_anchor_stride": int(args.native_anchor_stride),
                "native_importance_from_attention": bool(args.native_attention_scores),
                "layer_skip_enabled": False,
                "require_gpu": device == "cuda",
                **hf_loading_config,
            },
        }
    )
    return {
        "name": "native-hf-cpp-live-benchmark",
        "models": {"hf_model": args.model},
        "generation": {
            "max_new_tokens": int(args.max_new_tokens),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
        },
        "rounds": int(args.runs),
        "prompts": [{"id": "native-hf", "text": prompt}],
        "scenarios": [
            {
                "name": f"hf-native-p{int(args.parallel)}-ctx{int(args.context_window)}",
                "parallel": int(args.parallel),
                "context_window": int(args.context_window),
            }
        ],
        "runners": runners,
    }


def command_native_benchmark(args) -> int:
    _validate_native_benchmark_inputs(args)
    if not args.skip_native_smoke:
        smoke_result = command_native_smoke(argparse.Namespace(no_build=False))
        if smoke_result != 0:
            return smoke_result
    spec = _native_benchmark_spec(args)
    with tempfile.NamedTemporaryFile("w", suffix="-native-hf-benchmark.json", delete=False, encoding="utf-8") as handle:
        json.dump(spec, handle, indent=2, ensure_ascii=False)
        spec_path = Path(handle.name)
    result = run_generic_benchmark(spec_path, Path(args.output_root))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.require_native_compaction:
        native_rows = [
            row
            for row in result.get("summary", [])
            if row.get("runner_name") == "engine-native-cpp"
        ]
        native_compactions = sum(int(row.get("native_compaction_events", 0)) for row in native_rows)
        if native_compactions <= 0:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "engine-native-cpp completed without a native compaction event",
                        "hint": (
                            "Use a longer prompt, increase --prompt-repeat, lower --kv-min-context-len, "
                            "or lower --kv-compaction-threshold for a compaction-focused benchmark."
                        ),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 2
    return 0


def _engine_runner_from_args(args) -> EngineRunner:
    return _engine_runner_from_model(args, args.model)


def _engine_runner_from_model(args, model: str) -> EngineRunner:
    presets = load_presets()
    preset = presets[args.preset]
    backend = resolve_backend(args.backend, model)
    runner = EngineRunner(
        model=model,
        backend=backend,
        preset=preset,
        mode=args.mode,
        runtime_profile_name=args.runtime_profile,
        vram_mib=args.vram_mib,
        gguf_engine_mode=getattr(args, "gguf_engine_mode", OPTIM_GGUF_CORE_PYTHON),
    )
    extra = parse_extra_config(args.extra_config)
    if extra:
        runner.config = EngineConfig.from_dict({**runner.config.to_dict(), **extra})
    return runner


def _ensure_gguf_cpp_backend_available(backend: str, gguf_engine_mode: str) -> None:
    if backend in {"llama_server", "gguf"} and is_cpp_gguf_engine_mode(gguf_engine_mode):
        GGUFCoreCppAdapter.preflight()


def _spec_uses_llama_server_engine(spec: Dict[str, Any]) -> bool:
    for runner in spec.get("runners", []):
        if runner.get("type") != "engine":
            continue
        backend = runner.get("backend") or runner.get("config", {}).get("backend")
        if backend == "llama_server":
            return True
    return False


def command_generate(args) -> int:
    runner = _engine_runner_from_args(args)
    _ensure_gguf_cpp_backend_available(runner.config.backend, runner.config.gguf_engine_mode)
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


def _api_base(host: str, port: int) -> str:
    return f"http://{host}:{port}/v1/"


def _public_model_id(model: str, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    spec = lookup_model_spec(model)
    if spec is not None:
        return spec.name
    path = Path(model).expanduser()
    if path.suffix == ".gguf":
        return path.stem
    return model


def command_install(args) -> int:
    if args.hf_repo:
        if not args.hf_file:
            raise ValueError("--hf-file is required with --hf-repo")
        resolved = install_hf_gguf(args.hf_repo, args.hf_file, cache_dir=args.cache_dir)
    else:
        resolved = resolve_model(
            args.model,
            auto_install=True,
            cache_dir=args.cache_dir,
        )
        if resolved.source == "raw":
            raise KeyError(
                f"Unknown installable model: {args.model}. "
                "Use a catalog model or pass --hf-repo and --hf-file."
            )
    print(json.dumps(resolved.to_dict(), indent=2, ensure_ascii=False))
    return 0


def command_config(args) -> int:
    model_id = _public_model_id(args.model, args.model_id)
    context_length = (
        args.context_length
        or default_context_length_for(args.model)
        or 4096
    )
    api_base = args.api_base or _api_base(args.host, args.port)
    print(
        make_openai_config(
            model_id=model_id,
            api_base=api_base,
            api_key=args.api_key,
            context_length=context_length,
        )
    )
    return 0


def command_serve(args) -> int:
    if is_cpp_gguf_engine_mode(getattr(args, "gguf_engine_mode", OPTIM_GGUF_CORE_PYTHON)):
        raise RuntimeError(
            "serve currently exposes an OpenAI-compatible endpoint through llama-server. "
            "Use generate or benchmark-matrix with --gguf-engine-mode optim_gguf_core_cpp "
            "to run GGUF inference in the native C++ worker."
        )
    if args.runtime_profile is None:
        args.runtime_profile = default_runtime_profile_for(args.model)
    _ensure_gguf_cpp_backend_available(
        resolve_backend(args.backend, args.model),
        getattr(args, "gguf_engine_mode", OPTIM_GGUF_CORE_PYTHON),
    )

    resolved = resolve_model(
        args.model,
        auto_install=args.install,
        cache_dir=args.cache_dir,
        hf_repo=args.hf_repo,
        hf_file=args.hf_file,
    )
    runner = _engine_runner_from_model(args, resolved.model_path)
    if runner.config.backend != "llama_server":
        raise RuntimeError(
            "OpenAI-compatible serve currently requires a GGUF/direct CUDA model. "
            "Use a catalog model like gemma-4-e4b-text-only, a .gguf path, or --hf-repo/--hf-file."
        )

    model_id = args.model_id or resolved.model_id
    runner.config.server_host = args.host
    runner.config.server_port = args.port
    runner.config.server_model_alias = model_id
    runner.config.server_api_key = args.api_key
    context_length = args.context_length or default_context_length_for(args.model)
    if context_length:
        runner.config.context_window = int(context_length)
    if args.parallel:
        runner.config.max_sessions = int(args.parallel)

    ready = {
        "status": "starting",
        "api_base": _api_base(args.host, args.port),
        "model": model_id,
        "model_path": resolved.model_path,
        "preset": args.preset,
        "runtime_profile": runner.runtime_profile.name,
        "context_length": runner.config.context_window,
        "parallel": runner.config.max_sessions,
    }
    print(json.dumps(ready, indent=2, ensure_ascii=False), flush=True)

    try:
        with Engine(resolved.model_path, config=runner.config):
            print(
                json.dumps(
                    {
                        **ready,
                        "status": "ready",
                        "models_url": f"{_api_base(args.host, args.port)}models",
                        "chat_completions_url": f"{_api_base(args.host, args.port)}chat/completions",
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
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
    _validate_local_model_reference(args.model, "compare")
    suite = load_suite(args.suite)
    engine_runner = _engine_runner_from_args(args)
    _ensure_gguf_cpp_backend_available(engine_runner.config.backend, engine_runner.config.gguf_engine_mode)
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
    _validate_local_model_reference(args.model, "benchmark")
    suite = load_suite(args.suite)
    engine_runner = _engine_runner_from_args(args)
    _ensure_gguf_cpp_backend_available(engine_runner.config.backend, engine_runner.config.gguf_engine_mode)
    samples = engine_runner.run_suite(suite, args.runs)
    summary_rows = summarize(samples)
    print(json.dumps({"summary": summary_rows}, indent=2, ensure_ascii=False))
    return 0


def command_benchmark_matrix(args) -> int:
    spec_path = Path(args.spec)
    gguf_engine_mode = getattr(args, "gguf_engine_mode", OPTIM_GGUF_CORE_PYTHON)
    if gguf_engine_mode == OPTIM_GGUF_CORE_PYTHON:
        result = run_generic_benchmark(spec_path, Path(args.output_root))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    with spec_path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)
    if _spec_uses_llama_server_engine(spec):
        _ensure_gguf_cpp_backend_available("llama_server", gguf_engine_mode)
    for runner in spec.get("runners", []):
        if runner.get("type") != "engine":
            continue
        backend = runner.get("backend") or runner.get("config", {}).get("backend")
        if backend != "llama_server":
            continue
        config = dict(runner.get("config", {}))
        config["gguf_engine_mode"] = gguf_engine_mode
        runner["config"] = config
    with tempfile.NamedTemporaryFile(
        "w",
        suffix="-benchmark-matrix.json",
        delete=False,
        encoding="utf-8",
    ) as handle:
        json.dump(spec, handle, indent=2, ensure_ascii=False)
        patched_spec_path = Path(handle.name)
    result = run_generic_benchmark(patched_spec_path, Path(args.output_root))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return command_inspect(args.json)
        if args.command == "native-smoke":
            return command_native_smoke(args)
        if args.command == "native-benchmark":
            return command_native_benchmark(args)
        if args.command == "generate":
            return command_generate(args)
        if args.command == "install":
            return command_install(args)
        if args.command == "serve":
            return command_serve(args)
        if args.command == "config":
            return command_config(args)
        if args.command == "compare":
            return command_compare(args)
        if args.command == "benchmark":
            return command_benchmark(args)
        if args.command == "benchmark-matrix":
            return command_benchmark_matrix(args)
    except (FileNotFoundError, ImportError, KeyError, RuntimeError, ValueError) as exc:
        message = exc.args[0] if exc.args else str(exc)
        print(f"model-engine: error: {message}", file=sys.stderr)
        return 1
    parser.error(f"Unknown command: {args.command}")
    return 2
