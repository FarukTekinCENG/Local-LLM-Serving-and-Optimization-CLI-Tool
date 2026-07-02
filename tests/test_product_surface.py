from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

from model_engine.bootstrap import ROOT
from model_engine.cli import _native_benchmark_spec, _validate_native_benchmark_inputs, main
from model_engine.generic_benchmark import (
    _build_comparisons,
    _engine_runtime_meta,
    _run_openai_runner,
    _raw_llama_args,
    _run_hf_native_runner,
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
from model_engine.runners import EngineRunner
from slimserve import Engine, EngineConfig  # type: ignore
from slimserve.adapters.gguf_core_cpp_adapter import GGUFCoreCppAdapter  # type: ignore
from slimserve.adapters.hf_loading import (  # type: ignore
    build_hf_model_kwargs,
    load_hf_causal_lm_with_fallback,
    select_hf_input_device,
)
from slimserve.gguf_modes import OPTIM_GGUF_CORE_CPP, OPTIM_GGUF_CORE_PYTHON  # type: ignore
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

    def test_serve_rejects_native_cpp_gguf_mode(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            result = main(
                [
                    "serve",
                    "--model",
                    "gemma-4-e4b-text-only",
                    "--gguf-engine-mode",
                    OPTIM_GGUF_CORE_CPP,
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("serve currently exposes an OpenAI-compatible endpoint", err.getvalue())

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

    def test_engine_config_rejects_unknown_gguf_engine_mode(self) -> None:
        with self.assertRaises(ValueError):
            EngineConfig(model_path="/tmp/model.gguf", gguf_engine_mode="unknown-mode")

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
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_quantization"], "none")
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
        self.assertEqual(list(runners), ["engine-native-cpp"])
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_device_map"], "auto")
        self.assertEqual(runners["engine-native-cpp"]["config"]["hf_quantization"], "none")

    def test_select_hf_input_device_never_returns_meta(self) -> None:
        class _FakeTorchDevice:
            def __init__(self, value) -> None:
                if hasattr(value, "type"):
                    self.type = str(value.type)
                else:
                    self.type = str(value).split(":", 1)[0]

        fake_torch = SimpleNamespace(
            device=lambda value: _FakeTorchDevice(value),
            cuda=SimpleNamespace(is_available=lambda: False),
        )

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

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            device = select_hf_input_device(_FakeModel(), "cuda")
        self.assertNotEqual(device.type, "meta")
        self.assertEqual(device.type, "cpu")

    def test_hf_auto_device_map_includes_cpu_offload_budget_by_default(self) -> None:
        class _FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                return None

            @staticmethod
            def mem_get_info():
                return 4096 * 1024 * 1024, 4096 * 1024 * 1024

        fake_torch = SimpleNamespace(cuda=_FakeCuda())
        with (
            mock.patch("slimserve.adapters.hf_loading.has_accelerate", return_value=True),
            mock.patch("slimserve.adapters.hf_loading._default_cpu_memory_cap_mib", return_value=32768),
        ):
            model_kwargs, use_device_map = build_hf_model_kwargs(
                torch_module=fake_torch,
                device="cuda",
                dtype="float16",
                quantization="none",
                hf_device_map="auto",
                hf_gpu_memory_mib=0,
                hf_cpu_memory_mib=0,
                hf_gpu_memory_margin_mib=1024,
                hf_offload_folder="",
            )

        self.assertTrue(use_device_map)
        self.assertEqual(model_kwargs["max_memory"][0], "3072MiB")
        self.assertEqual(model_kwargs["max_memory"]["cpu"], "32768MiB")
        self.assertIn("offload_folder", model_kwargs)
        self.assertTrue(model_kwargs["offload_state_dict"])

    def test_hf_loader_retries_meta_auto_map_with_disk_offload(self) -> None:
        class _FakeModel:
            def __init__(self, is_meta: bool) -> None:
                self.is_meta = is_meta

            def parameters(self):
                yield SimpleNamespace(is_meta=self.is_meta)

        class _FakeModelClass:
            calls: list[tuple[str, dict]] = []

            @classmethod
            def from_pretrained(cls, model_ref: str, **kwargs):
                cls.calls.append((model_ref, kwargs))
                return _FakeModel(is_meta=len(cls.calls) == 1)

        model, used_fallback = load_hf_causal_lm_with_fallback(
            _FakeModelClass,
            "fake-model",
            {
                "device_map": "auto",
                "max_memory": {0: "1024MiB", "cpu": "32768MiB"},
                "offload_buffers": True,
                "dtype": "float16",
            },
        )

        self.assertFalse(model.is_meta)
        self.assertTrue(used_fallback)
        self.assertEqual(len(_FakeModelClass.calls), 2)
        self.assertEqual(_FakeModelClass.calls[1][1]["device_map"], "auto")
        self.assertIn("cpu", _FakeModelClass.calls[1][1]["max_memory"])
        self.assertTrue(_FakeModelClass.calls[1][1]["offload_buffers"])
        self.assertTrue(_FakeModelClass.calls[1][1]["offload_state_dict"])
        self.assertIn("offload_folder", _FakeModelClass.calls[1][1])

    def test_hf_native_runner_clears_cuda_cache_after_success(self) -> None:
        class _FakeTensor:
            def __init__(self, values):
                self.values = values
                self.device = "cpu"
                self.shape = self._shape(values)

            @staticmethod
            def _shape(values):
                if isinstance(values, list) and values and isinstance(values[0], list):
                    return (len(values), len(values[0]))
                if isinstance(values, list):
                    return (len(values),)
                return ()

            def to(self, device):
                self.device = device
                return self

            def __getitem__(self, item):
                if isinstance(item, tuple):
                    rows, cols = item
                    data = self.values[rows]
                    if isinstance(data, list):
                        data = data[cols]
                    return _FakeTensor(data)
                data = self.values[item]
                if isinstance(data, list):
                    return _FakeTensor(data)
                return data

        class _FakeNoGrad:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        fake_torch = ModuleType("torch")
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.device = lambda value: SimpleNamespace(type=str(value).split(":", 1)[0])
        fake_torch.tensor = lambda values: _FakeTensor(values)
        fake_torch.zeros = lambda size: _FakeTensor([0] * int(size))
        fake_torch.no_grad = lambda: _FakeNoGrad()
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)

        class _FakeInputs(dict):
            def to(self, device):
                self["input_ids"] = self["input_ids"].to(device)
                return self

        class _FakeTokenizer:
            pad_token = None
            eos_token = "<eos>"
            pad_token_id = 0

            def __call__(self, prompt: str, return_tensors: str):
                self.last_prompt = prompt
                self.last_return_tensors = return_tensors
                return _FakeInputs({"input_ids": fake_torch.tensor([[10, 11]])})

            def decode(self, token_ids, skip_special_tokens: bool):
                self.last_skip_special_tokens = skip_special_tokens
                return "ok"

        class _FakeEmbedding:
            def parameters(self):
                yield fake_torch.zeros(1)

        class _FakeModel:
            hf_device_map = {}

            def __init__(self) -> None:
                self.saw_temperature = False

            def get_input_embeddings(self):
                return _FakeEmbedding()

            def parameters(self):
                yield fake_torch.zeros(1)

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                self.evaluated = True
                return self

            def generate(self, **kwargs):
                self.saw_temperature = "temperature" in kwargs
                return fake_torch.tensor([[10, 11, 12]])

        fake_tokenizer = _FakeTokenizer()
        fake_model = _FakeModel()
        spec = {
            "models": {"hf_model": "fake-model"},
            "generation": {"max_new_tokens": 1, "temperature": 0.0, "top_p": 0.9},
            "rounds": 1,
            "prompts": [{"id": "p1", "text": "hello"}],
        }
        runner = {
            "name": "hf-native-unoptimized",
            "role": "baseline",
            "type": "hf_native",
            "model": "$models.hf_model",
            "device": "cpu",
            "hf_quantization": "none",
            "hf_device_map": "auto",
        }
        scenario = {"name": "single", "parallel": 1, "context_window": 16}
        fake_transformers = ModuleType("transformers")
        fake_transformers.AutoTokenizer = SimpleNamespace(
            from_pretrained=mock.Mock(return_value=fake_tokenizer)
        )
        fake_transformers.AutoModelForCausalLM = SimpleNamespace(
            from_pretrained=mock.Mock(return_value=fake_model)
        )

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}),
            mock.patch("model_engine.generic_benchmark._clear_torch_cuda_cache") as clear_cache,
        ):
            result = _run_hf_native_runner(spec, runner, scenario)

        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(clear_cache.call_count, 2)
        self.assertFalse(fake_model.saw_temperature)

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

    def test_engine_selects_python_gguf_mode_adapter(self) -> None:
        engine = Engine(
            "/tmp/model.gguf",
            config=EngineConfig(
                model_path="/tmp/model.gguf",
                backend="llama_server",
                gguf_engine_mode=OPTIM_GGUF_CORE_PYTHON,
            ),
        )
        self.assertEqual(type(engine._adapter).__name__, "GGUFCorePythonAdapter")

    def test_engine_selects_cpp_gguf_mode_adapter(self) -> None:
        engine = Engine(
            "/tmp/model.gguf",
            config=EngineConfig(
                model_path="/tmp/model.gguf",
                backend="llama_server",
                gguf_engine_mode=OPTIM_GGUF_CORE_CPP,
            ),
        )
        self.assertEqual(type(engine._adapter).__name__, "GGUFCoreCppAdapter")

    def test_cpp_gguf_mode_builds_native_worker_args(self) -> None:
        adapter = GGUFCoreCppAdapter(
            EngineConfig(
                model_path="/tmp/model.gguf",
                backend="llama_server",
                gguf_engine_mode=OPTIM_GGUF_CORE_CPP,
                context_window=4096,
                max_sessions=4,
                server_batch_size=1024,
                server_ubatch_size=256,
                kv_quantization="q4_0",
                server_cache_idle_slots=False,
                server_slot_prompt_similarity=0.25,
            )
        )
        adapter._model_path = "/tmp/model.gguf"
        args = adapter._build_worker_args()
        self.assertIn("gguf_core_cpp_worker", args[0])
        self.assertEqual(args[args.index("--model") + 1], "/tmp/model.gguf")
        self.assertEqual(args[args.index("--ctx-size") + 1], "4096")
        self.assertEqual(args[args.index("--batch-size") + 1], "1024")
        self.assertEqual(args[args.index("--ubatch-size") + 1], "256")
        self.assertEqual(args[args.index("--parallel") + 1], "4")
        self.assertEqual(args[args.index("--cache-type") + 1], "q4_0")
        self.assertEqual(args[args.index("--cache-idle-slots") + 1], "0")
        self.assertEqual(args[args.index("--slot-prompt-similarity") + 1], "0.25")

    def test_cpp_gguf_mode_reports_native_in_process_backend(self) -> None:
        adapter = GGUFCoreCppAdapter(
            EngineConfig(
                model_path="/tmp/model.gguf",
                backend="llama_server",
                gguf_engine_mode=OPTIM_GGUF_CORE_CPP,
            )
        )
        stats = adapter.get_memory_stats()
        self.assertEqual(stats["gguf_engine_mode"], OPTIM_GGUF_CORE_CPP)
        self.assertEqual(stats["gguf_engine_mode_effective"], OPTIM_GGUF_CORE_CPP)
        self.assertEqual(stats["backend"], "gguf_core_cpp")
        self.assertTrue(stats["feature_coverage"]["in_process_llama_cpp"])
        self.assertFalse(stats["feature_coverage"]["python_managed_llama_server"])
        self.assertTrue(stats["feature_coverage"]["llama_cpp_continuous_batching"])

    def test_gguf_engine_modes_share_runtime_profile_hyperparameters(self) -> None:
        presets = load_presets()
        python_runner = EngineRunner(
            model="/tmp/model.gguf",
            backend="llama_server",
            preset=presets["throughput"],
            mode="throughput",
            runtime_profile_name="llama-throughput-q4-p6",
            vram_mib=4096,
            gguf_engine_mode=OPTIM_GGUF_CORE_PYTHON,
        )
        cpp_runner = EngineRunner(
            model="/tmp/model.gguf",
            backend="llama_server",
            preset=presets["throughput"],
            mode="throughput",
            runtime_profile_name="llama-throughput-q4-p6",
            vram_mib=4096,
            gguf_engine_mode=OPTIM_GGUF_CORE_CPP,
        )

        for field_name in (
            "context_window",
            "max_sessions",
            "kv_quantization",
            "flash_attention",
            "server_batch_size",
            "server_ubatch_size",
            "server_fit_target_mib",
            "server_cache_reuse",
            "server_context_shift",
        ):
            self.assertEqual(
                getattr(python_runner.config, field_name),
                getattr(cpp_runner.config, field_name),
                field_name,
            )
        self.assertEqual(python_runner.config.gguf_engine_mode, OPTIM_GGUF_CORE_PYTHON)
        self.assertEqual(cpp_runner.config.gguf_engine_mode, OPTIM_GGUF_CORE_CPP)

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

    def test_benchmark_matrix_cli_overrides_gguf_engine_mode_for_engine_runners(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "demo",
                        "models": {"engine_model": "/tmp/model.gguf"},
                        "generation": {"max_new_tokens": 8, "temperature": 0.0, "top_p": 0.9},
                        "rounds": 1,
                        "prompts": [{"id": "p1", "text": "hi"}],
                        "scenarios": [{"name": "s1", "parallel": 1, "context_window": 512}],
                        "runners": [
                            {
                                "name": "engine",
                                "role": "engine",
                                "type": "engine",
                                "model": "$models.engine_model",
                                "backend": "llama_server",
                                "config": {"flash_attention": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            captured = {}

            def _fake_run(spec_file: Path, output_root: Path):
                captured["spec"] = json.loads(spec_file.read_text(encoding="utf-8"))
                captured["output_root"] = str(output_root)
                return {"run_dir": "/tmp/run001", "summary": [], "comparisons": []}

            with (
                mock.patch.object(GGUFCoreCppAdapter, "preflight", return_value=None),
                mock.patch("model_engine.cli.run_generic_benchmark", side_effect=_fake_run),
                redirect_stdout(io.StringIO()),
            ):
                result = main(
                    [
                        "benchmark-matrix",
                        "--spec",
                        str(spec_path),
                        "--gguf-engine-mode",
                        OPTIM_GGUF_CORE_CPP,
                    ]
                )

        self.assertEqual(result, 0)
        self.assertEqual(
            captured["spec"]["runners"][0]["config"]["gguf_engine_mode"],
            OPTIM_GGUF_CORE_CPP,
        )
        self.assertTrue(captured["spec"]["runners"][0]["config"]["flash_attention"])

    def test_benchmark_matrix_cpp_mode_runs_after_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "demo",
                        "generation": {"max_new_tokens": 8, "temperature": 0.0, "top_p": 0.9},
                        "rounds": 1,
                        "prompts": [{"id": "p1", "text": "hi"}],
                        "scenarios": [{"name": "s1", "parallel": 1, "context_window": 512}],
                        "runners": [
                            {
                                "name": "engine",
                                "role": "engine",
                                "type": "engine",
                                "model": "/tmp/model.gguf",
                                "backend": "llama_server",
                                "config": {"flash_attention": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(GGUFCoreCppAdapter, "preflight", return_value=None),
                mock.patch("model_engine.cli.run_generic_benchmark", return_value={"run_dir": "/tmp/run001"}) as run_benchmark,
            ):
                result = main(
                    [
                        "benchmark-matrix",
                        "--spec",
                        str(spec_path),
                        "--gguf-engine-mode",
                        OPTIM_GGUF_CORE_CPP,
                    ]
                )

        self.assertEqual(result, 0)
        run_benchmark.assert_called_once()

    def test_openai_runner_returns_structured_result(self) -> None:
        spec = {
            "generation": {"max_new_tokens": 8, "temperature": 0.0, "top_p": 0.9},
            "rounds": 1,
            "prompts": [{"id": "p1", "text": "hi"}],
        }
        runner = {
            "name": "api-baseline",
            "role": "baseline",
            "type": "openai_api",
            "api_base": "http://127.0.0.1:9999/v1",
            "model": "demo-model",
            "baseline_kind": "external_provider",
        }
        scenario = {"name": "s1", "parallel": 1}

        with mock.patch(
            "model_engine.generic_benchmark._one_openai_request",
            return_value={
                "latency_sec": 0.5,
                "tokens_per_sec": 16.0,
                "prompt_tokens": 4,
                "completion_tokens": 8,
                "output_preview": "ok",
            },
        ):
            result = _run_openai_runner(spec, runner, scenario)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["runner"], "api-baseline")
        self.assertEqual(result["type"], "openai_api")
        self.assertEqual(len(result["samples"]), 1)
        self.assertEqual(result["samples"][0]["completion_tokens"], 8)

    def test_engine_value_spec_has_required_baselines(self) -> None:
        spec_path = ROOT / "config" / "benchmark_specs" / "lmstudio_gemma4_engine_value.json"
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        kinds = {runner.get("baseline_kind") for runner in data["runners"] if runner["role"] == "baseline"}
        self.assertIn("unoptimized", kinds)
        self.assertIn("same_hyperparams_provider", kinds)
        self.assertIn("external_lmstudio", kinds)

    def test_gguf_python_vs_cpp_specs_only_differ_by_engine_mode(self) -> None:
        for filename in (
            "gguf_python_vs_cpp_same_params.json",
            "gguf_python_vs_cpp_same_params_smoke.json",
        ):
            data = json.loads((ROOT / "config" / "benchmark_specs" / filename).read_text(encoding="utf-8"))
            runners = {runner["name"]: runner for runner in data["runners"]}
            python_runner = runners["engine-python-gguf"]
            cpp_runner = runners["engine-cpp-gguf"]
            self.assertEqual(python_runner["type"], cpp_runner["type"])
            self.assertEqual(python_runner["model"], cpp_runner["model"])
            self.assertEqual(python_runner["backend"], cpp_runner["backend"])
            self.assertEqual(python_runner.get("scenario_configs", {}), cpp_runner.get("scenario_configs", {}))

            python_config = dict(python_runner["config"])
            cpp_config = dict(cpp_runner["config"])
            self.assertEqual(python_config.pop("gguf_engine_mode"), OPTIM_GGUF_CORE_PYTHON)
            self.assertEqual(cpp_config.pop("gguf_engine_mode"), OPTIM_GGUF_CORE_CPP)
            self.assertEqual(python_config, cpp_config)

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
