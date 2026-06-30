from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from model_engine.cli import main
from model_engine.generic_benchmark import _runner_config_for_scenario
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
        result = main(["inspect", "--json"])
        self.assertEqual(result, 0)

    def test_cli_help_surfaces_benchmark_matrix(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            main(["benchmark-matrix", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_matrix_scenario_overrides_runner_config(self) -> None:
        runner = {
            "config": {"kv_quantization": "q8_0", "server_cache_reuse": 256},
            "scenario_configs": {"single-q4": {"kv_quantization": "q4_0"}},
        }
        config = _runner_config_for_scenario(runner, {"name": "single-q4"})
        self.assertEqual(config["kv_quantization"], "q4_0")
        self.assertEqual(config["server_cache_reuse"], 256)

    def test_llama_server_adapter_keeps_gpu_only_launch_defaults(self) -> None:
        config = EngineConfig(model_path="/tmp/model.gguf", backend="llama_server")
        adapter = LlamaServerAdapter(config)
        adapter._model_path = "/tmp/model.gguf"
        args = adapter._build_server_args(Path("/tmp/llama-server"))
        self.assertIn("--no-ui", args)
        self.assertEqual(args[args.index("--gpu-layers") + 1], "all")


if __name__ == "__main__":
    unittest.main()
