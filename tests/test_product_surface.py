from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from model_engine.bootstrap import ROOT
from model_engine.cli import main
from model_engine.generic_benchmark import _build_comparisons, _raw_llama_args, _runner_config_for_scenario
from model_engine.model_registry import (
    default_model_cache_dir,
    install_hf_gguf,
    lookup_model_spec,
    resolve_model,
)
from model_engine.presets import load_presets, optimization_inventory
from model_engine.reporting import make_vega_lite_specs, next_run_dir
from slimserve import EngineConfig  # type: ignore
from slimserve.adapters.llama_server_adapter import LlamaServerAdapter  # type: ignore


class ProductSurfaceTests(unittest.TestCase):
    def test_presets_are_loaded(self) -> None:
        presets = load_presets()
        self.assertIn("balanced", presets)
        self.assertIn("throughput", presets)

    def test_inventory_mentions_non_runnable_v009(self) -> None:
        inventory = {item["id"]: item for item in optimization_inventory()}
        self.assertFalse(inventory["v009"]["runnable"])

    def test_run_dir_increments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = next_run_dir(root)
            second = next_run_dir(root)
            self.assertEqual(first.name, "run001")
            self.assertEqual(second.name, "run002")

    def test_vega_specs_shape(self) -> None:
        specs = make_vega_lite_specs(
            [
                {
                    "runner": "baseline",
                    "role": "baseline",
                    "mean_tokens_per_sec": 12.5,
                    "p95_latency_sec": 2.1,
                    "mean_completion_tokens": 100.0,
                }
            ]
        )
        self.assertIn("throughput", specs)
        self.assertIn("$schema", specs["latency"])

    def test_cli_inspect_json(self) -> None:
        with redirect_stdout(io.StringIO()):
            result = main(["inspect", "--json"])
        self.assertEqual(result, 0)

    def test_cli_help_surfaces_benchmark_matrix(self) -> None:
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["benchmark-matrix", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_help_surfaces_serve(self) -> None:
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["serve", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_help_surfaces_native_smoke(self) -> None:
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["native-smoke", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_cli_help_surfaces_native_benchmark(self) -> None:
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["native-benchmark", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_config_prints_continue_compatible_openai_endpoint(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            result = main(["config", "--model", "gemma-4-e4b-text-only"])
        self.assertEqual(result, 0)
        text = out.getvalue()
        self.assertIn("apiBase: http://127.0.0.1:18082/v1/", text)
        self.assertIn("model: gemma-4-e4b-text-only", text)
        self.assertIn("contextLength: 81920", text)

    def test_model_catalog_contains_text_only_gemma(self) -> None:
        spec = lookup_model_spec("gemma-4-e4b")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.name, "gemma-4-e4b-text-only")
        self.assertEqual(spec.hf_file, "gemma-4-E4B-it-Q4_K_M.gguf")

    def test_resolve_direct_gguf_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "demo.gguf"
            model_path.write_text("", encoding="utf-8")
            resolved = resolve_model(str(model_path))
        self.assertEqual(resolved.model_id, "demo")
        self.assertEqual(resolved.backend, "llama_server")

    def test_default_model_cache_is_outside_project(self) -> None:
        cache = default_model_cache_dir().resolve()
        repo = ROOT.resolve()
        self.assertNotEqual(cache, repo)
        self.assertNotIn(repo, cache.parents)

    def test_project_cache_dir_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            install_hf_gguf("example/model", "model.gguf", cache_dir=ROOT / "models")

    def test_matrix_scenario_overrides_runner_config(self) -> None:
        runner = {
            "config": {"kv_quantization": "q8_0", "server_cache_reuse": 256},
            "scenario_configs": {"single-q4": {"kv_quantization": "q4_0"}},
        }
        config = _runner_config_for_scenario(runner, {"name": "single-q4"})
        self.assertEqual(config["kv_quantization"], "q4_0")
        self.assertEqual(config["server_cache_reuse"], 256)

    def test_matrix_comparisons_keep_baseline_meaning_separate(self) -> None:
        summary = [
            {
                "runner": "s:raw-unoptimized",
                "runner_name": "raw-unoptimized",
                "role": "baseline",
                "scenario": "s",
                "baseline_kind": "unoptimized",
                "mean_tokens_per_sec": 10.0,
                "p95_latency_sec": 10.0,
            },
            {
                "runner": "s:raw-same-runtime",
                "runner_name": "raw-same-runtime",
                "role": "baseline",
                "scenario": "s",
                "baseline_kind": "same_hyperparams_provider",
                "mean_tokens_per_sec": 20.0,
                "p95_latency_sec": 6.0,
            },
            {
                "runner": "s:engine",
                "runner_name": "engine",
                "role": "engine",
                "scenario": "s",
                "mean_tokens_per_sec": 30.0,
                "p95_latency_sec": 4.0,
            },
        ]
        comparisons = _build_comparisons(
            summary,
            [{"name": "s"}],
            [{"name": "engine", "compare_to": ["raw-unoptimized", "raw-same-runtime"]}],
        )
        by_type = {row["comparison_type"]: row for row in comparisons}
        self.assertAlmostEqual(by_type["same_scenario_gain_vs_unoptimized"]["speedup_vs_baseline"], 3.0)
        self.assertAlmostEqual(
            by_type["engine_gain_vs_same_provider_settings"]["speedup_vs_baseline"],
            1.5,
        )

    def test_matrix_comparisons_can_use_original_cross_scenario_baseline(self) -> None:
        summary = [
            {
                "runner": "single:raw-unoptimized",
                "runner_name": "raw-unoptimized",
                "role": "baseline",
                "scenario": "single",
                "baseline_kind": "unoptimized",
                "mean_tokens_per_sec": 40.0,
                "p95_latency_sec": 4.0,
            },
            {
                "runner": "parallel:raw-unoptimized",
                "runner_name": "raw-unoptimized",
                "role": "baseline",
                "scenario": "parallel",
                "baseline_kind": "unoptimized",
                "mean_tokens_per_sec": 60.0,
                "p95_latency_sec": 8.0,
            },
            {
                "runner": "parallel:engine",
                "runner_name": "engine",
                "role": "engine",
                "scenario": "parallel",
                "mean_tokens_per_sec": 80.0,
                "p95_latency_sec": 7.0,
            },
        ]
        comparisons = _build_comparisons(
            summary,
            [{"name": "single"}, {"name": "parallel"}],
            [{"name": "engine", "compare_to": ["single:raw-unoptimized", "raw-unoptimized"]}],
        )
        by_type = {row["comparison_type"]: row for row in comparisons}
        self.assertAlmostEqual(
            by_type["full_potential_vs_original_unoptimized"]["speedup_vs_baseline"],
            2.0,
        )
        self.assertAlmostEqual(
            by_type["same_scenario_gain_vs_unoptimized"]["speedup_vs_baseline"],
            80.0 / 60.0,
        )

    def test_matrix_comparison_marks_capacity_success_when_unoptimized_fails(self) -> None:
        summary = [
            {
                "runner": "s:raw-unoptimized",
                "runner_name": "raw-unoptimized",
                "role": "baseline",
                "scenario": "s",
                "baseline_kind": "unoptimized",
                "status": "failed",
                "error": "cudaMalloc failed: out of memory",
                "mean_tokens_per_sec": 0.0,
                "p95_latency_sec": 0.0,
            },
            {
                "runner": "s:engine",
                "runner_name": "engine",
                "role": "engine",
                "scenario": "s",
                "status": "ok",
                "mean_tokens_per_sec": 30.0,
                "p95_latency_sec": 4.0,
            },
        ]
        comparisons = _build_comparisons(
            summary,
            [{"name": "s"}],
            [{"name": "engine", "compare_to": ["raw-unoptimized"]}],
        )
        self.assertTrue(comparisons[0]["capacity_success"])
        self.assertIsNone(comparisons[0]["speedup_vs_baseline"])

    def test_engine_value_spec_has_required_baselines(self) -> None:
        spec_path = ROOT / "config" / "benchmark_specs" / "lmstudio_gemma4_engine_value.json"
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        kinds = {runner.get("baseline_kind") for runner in data["runners"] if runner["role"] == "baseline"}
        self.assertIn("unoptimized", kinds)
        self.assertIn("same_hyperparams_provider", kinds)
        self.assertIn("external_lmstudio", kinds)

    def test_raw_llama_args_can_disable_flash_attention(self) -> None:
        cfg = EngineConfig(
            model_path="/tmp/model.gguf",
            backend="llama_server",
            flash_attention=False,
        )
        args = _raw_llama_args(Path("/tmp/llama-server"), cfg, "/tmp/model.gguf")
        self.assertEqual(args[args.index("--flash-attn") + 1], "off")

    def test_llama_server_adapter_keeps_gpu_only_launch_defaults(self) -> None:
        config = EngineConfig(
            model_path="/tmp/model.gguf",
            backend="llama_server",
            server_model_alias="gemma-4-e4b-text-only",
        )
        adapter = LlamaServerAdapter(config)
        adapter._model_path = "/tmp/model.gguf"
        args = adapter._build_server_args(Path("/tmp/llama-server"))
        self.assertIn("--no-ui", args)
        self.assertEqual(args[args.index("--alias") + 1], "gemma-4-e4b-text-only")
        self.assertEqual(args[args.index("--gpu-layers") + 1], "all")


if __name__ == "__main__":
    unittest.main()
