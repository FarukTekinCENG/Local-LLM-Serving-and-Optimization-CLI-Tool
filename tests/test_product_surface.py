from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from model_engine.bootstrap import ROOT
from model_engine.cli import _native_benchmark_spec, _validate_native_benchmark_inputs, main
from model_engine.generic_benchmark import (
    _build_comparisons,
    _engine_runtime_meta,
    _raw_llama_args,
    _runner_config_for_scenario,
)
from model_engine.model_registry import (
    default_model_cache_dir,
    install_hf_gguf,
    lookup_model_spec,
    resolve_model,
)
from model_engine.presets import load_presets, optimization_inventory
from model_engine.reporting import make_vega_lite_specs, next_run_dir
from slimserve import EngineConfig  # type: ignore
from slimserve.adapters.hf_loading import select_hf_input_device  # type: ignore
from slimserve.adapters.llama_server_adapter import LlamaServerAdapter  # type: ignore


class ProductSurfaceTests(unittest.TestCase):
    def test_presets_are_loaded(self) -> None:
        presets = load_presets()
        self.assertIn("balanced", presets)
        self.assertIn("throughput", presets)

    def test_production_presets_do_not_claim_layer_skip(self) -> None:
        presets = load_presets()
        for name in ("balanced", "throughput", "capacity"):
            self.assertFalse(presets[name].config_patch["layer_skip_enabled"])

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

    def test_native_benchmark_quantization_is_applied_to_all_hf_runners(self) -> None:
        spec = _native_benchmark_spec(
            SimpleNamespace(
                model="google/gemma-4-E4B-it",
                prompt="hello",
                prompt_repeat=1,
                device="cuda",
                runs=1,
                parallel=1,
                context_window=512,
                max_new_tokens=16,
                temperature=0.0,
                top_p=0.9,
                kv_min_context_len=128,
                kv_compaction_interval=4,
                kv_compaction_threshold=0.2,
                kv_max_dead_ratio=0.3,
                kv_recent_window=16,
                kv_prefix_protect=8,
                native_anchor_stride=32,
                native_attention_scores=True,
                hf_quantization="bnb-4bit",
                hf_device_map="auto",
                hf_gpu_memory_mib=0,
                hf_cpu_memory_mib=0,
                hf_gpu_memory_margin_mib=768,
                hf_offload_folder="",
                baseline_api_base=None,
                baseline_model_id=None,
                allow_native_fallback=False,
            )
        )
        runners = {runner["name"]: runner for runner in spec["runners"]}
        self.assertEqual(runners["hf-native-unoptimized"]["hf_quantization"], "bnb-4bit")
        self.assertEqual(runners["engine-python-policy"]["config"]["hf_quantization"], "bnb-4bit")
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_quantization"], "bnb-4bit")
        self.assertEqual(runners["hf-native-unoptimized"]["hf_device_map"], "auto")
        self.assertEqual(runners["engine-python-policy"]["config"]["hf_device_map"], "auto")
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_device_map"], "auto")

    def test_native_cpp_engine_value_spec_matches_gguf_scenarios(self) -> None:
        gguf = json.loads(
            (ROOT / "config/benchmark_specs/lmstudio_gemma4_engine_value.json").read_text(encoding="utf-8")
        )
        native = json.loads(
            (ROOT / "config/benchmark_specs/native_gemma4_cpp_engine_value.json").read_text(encoding="utf-8")
        )
        self.assertEqual(native["generation"], gguf["generation"])
        self.assertEqual(native["rounds"], gguf["rounds"])
        self.assertEqual(native["prompts"], gguf["prompts"])
        self.assertEqual(native["scenarios"], gguf["scenarios"])
        self.assertEqual(
            native["benchmark_contract"]["paired_gguf_spec"],
            "config/benchmark_specs/lmstudio_gemma4_engine_value.json",
        )
        runners = {runner["name"]: runner for runner in native["runners"]}
        self.assertEqual(runners["hf-native-unoptimized"]["hf_quantization"], "none")
        self.assertTrue(runners["engine-native-cpp"]["config"]["native_core_required"])
        self.assertTrue(runners["engine-native-cpp"]["config"]["native_importance_from_attention"])

    def test_native_cpp_512_spec_matches_gguf_smoke_scenario(self) -> None:
        gguf = json.loads(
            (ROOT / "config/benchmark_specs/gemma4_matched_512_gpu.json").read_text(encoding="utf-8")
        )
        native = json.loads(
            (ROOT / "config/benchmark_specs/native_gemma4_cpp_matched_512_gpu.json").read_text(encoding="utf-8")
        )
        self.assertEqual(native["generation"], gguf["generation"])
        self.assertEqual(native["rounds"], gguf["rounds"])
        self.assertEqual(native["prompts"], gguf["prompts"])
        self.assertEqual(native["scenarios"], gguf["scenarios"])
        self.assertEqual(
            native["benchmark_contract"]["paired_gguf_spec"],
            "config/benchmark_specs/gemma4_matched_512_gpu.json",
        )
        runners = {runner["name"]: runner for runner in native["runners"]}
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_device_map"], "auto")
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_quantization"], "none")

    def test_select_hf_input_device_never_returns_meta(self) -> None:
        class _FakeTensor:
            def __init__(self, device: str) -> None:
                self.device = type("Device", (), {"type": device})()

        class _FakeEmbedding:
            def parameters(self):
                yield _FakeTensor("meta")

        class _FakeModel:
            hf_device_map = {"": "meta", "model.embed_tokens": "cpu"}

            def get_input_embeddings(self):
                return _FakeEmbedding()

            def parameters(self):
                yield _FakeTensor("meta")

        device = select_hf_input_device(_FakeModel(), "cuda")
        self.assertNotEqual(device.type, "meta")
        self.assertEqual(device.type, "cpu")

    def test_prequantized_mode_rejects_full_precision_local_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                _validate_native_benchmark_inputs(
                    SimpleNamespace(
                        model=str(model_dir),
                        device="auto",
                        hf_quantization="prequantized",
                    )
                )

    def test_native_benchmark_rejects_gguf_model_refs(self) -> None:
        with self.assertRaises(ValueError):
            _validate_native_benchmark_inputs(
                SimpleNamespace(
                    model="/tmp/model.gguf",
                    device="auto",
                )
            )

    def test_native_benchmark_rejects_non_hf_catalog_models(self) -> None:
        with self.assertRaises(ValueError):
            _validate_native_benchmark_inputs(
                SimpleNamespace(
                    model="gemma-4-e4b-text-only",
                    device="auto",
                )
            )

    def test_compare_rejects_missing_local_model_path_early(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            result = main(["compare", "--model", "/tmp/missing-model.gguf"])
        self.assertEqual(result, 1)
        self.assertIn("compare model path not found", err.getvalue())

    def test_benchmark_rejects_missing_local_model_path_early(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            result = main(["benchmark", "--model", "/tmp/missing-model.gguf"])
        self.assertEqual(result, 1)
        self.assertIn("benchmark model path not found", err.getvalue())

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

    def test_engine_runtime_meta_reports_native_hf_evidence(self) -> None:
        meta = _engine_runtime_meta(
            {
                "backend": "huggingface",
                "native_core": {
                    "enabled": True,
                    "available": True,
                    "required": True,
                    "controls_real_hf_kv": True,
                },
                "sessions": [
                    {
                        "native_core_active": True,
                        "native_compaction_events": 2,
                        "native_tokens_dropped": 64,
                    },
                    {
                        "native_core_active": False,
                        "native_compaction_events": 0,
                        "native_tokens_dropped": 0,
                        "native_last_error": "bridge disabled",
                    },
                ],
            }
        )
        self.assertTrue(meta["native_core_controls_real_kv"])
        self.assertEqual(meta["native_active_sessions"], 1)
        self.assertEqual(meta["native_compaction_events"], 2)
        self.assertEqual(meta["native_tokens_dropped"], 64)
        self.assertEqual(meta["native_session_errors"], ["bridge disabled"])

    def test_engine_runtime_meta_reports_llama_server_native_gap(self) -> None:
        meta = _engine_runtime_meta(
            {
                "backend": "llama_server",
                "feature_coverage": {
                    "native_cpp_policy_core_controls_real_kv": False,
                    "llama_cpp_flash_attention": True,
                },
            }
        )
        self.assertFalse(meta["native_core_controls_real_kv"])
        self.assertFalse(meta["native_core_available"])
        self.assertTrue(meta["feature_coverage"]["llama_cpp_flash_attention"])


if __name__ == "__main__":
    unittest.main()
