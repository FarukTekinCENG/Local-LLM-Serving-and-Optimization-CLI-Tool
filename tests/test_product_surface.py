from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from model_engine.bootstrap import ROOT
from model_engine.cli import main
from model_engine.generic_benchmark import _runner_config_for_scenario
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
