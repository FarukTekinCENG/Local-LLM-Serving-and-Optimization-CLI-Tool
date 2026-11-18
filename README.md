# Model Engine

Unified CLI and benchmark surface for the SlimServe model engine work.

## Current Truth

The product path is not one hard-coded optimization. CLI presets combine:

- runtime profiles: context, parallelism, batch/ubatch, prompt cache, context shift
- GGUF/llama-server runtime features: flash attention, KV quantization, continuous batching, unified KV
- HF path features: KV compaction, layer-skip controls, optional native C++ bridge

GGUF execution is now split into two named engine modes:

- `optim_gguf_core_python`: current production path, Python-managed CUDA `llama-server`
- `optim_gguf_core_cpp`: native C++ worker path using the `llama.cpp` C API

Important scope: on the GGUF/`llama_server` live path, the real measured gains
come mostly from llama.cpp runtime features. The native C++ core is buildable
for HuggingFace policy work, and GGUF native mode now runs model load,
tokenization, decode, sampling and detokenization in `gguf_core_cpp_worker`
instead of routing through Python `llama-cpp-python` or `llama-server`.

## CLI

```bash
python3 -m model_engine inspect
python3 -m model_engine native-smoke
python3 -m model_engine generate --model meta-llama/Llama-3.2-1B --prompt "..." --preset balanced
python3 -m model_engine serve --model gemma-4-e4b-text-only
python3 -m model_engine serve --model gemma-4-e4b-text-only --gguf-engine-mode optim_gguf_core_python
python3 -m model_engine generate --model /path/to/model.gguf --backend llama_server --gguf-engine-mode optim_gguf_core_cpp --prompt "..."
python3 -m model_engine serve --model gemma-4-e4b-text-only --preset throughput --mode throughput --runtime-profile llama-throughput-q4-p6 --parallel 6
```

## Documentation

- [Usage guide](docs/USAGE.md): setup, CLI, native C++ smoke, HF bridge,
  GGUF serving and benchmark commands.
- [Performance guide](docs/PERFORMANCE_GUIDE.md): practical tuning commands,
  C++ build flags and how to interpret benchmark multipliers.
- [Packaging guide](docs/PACKAGING.md): verification and release archive
  creation for handoff.
- [Delivery summary](SUMMARY.md): what changed in the latest delivery.

The out-of-scope MCP server prototype was removed. For local agentic clients,
use the OpenAI-compatible endpoint started by `python3 -m model_engine serve`.

GGUF/catalog install:

```bash
python3 -m model_engine install --model gemma-4-e4b-text-only
python3 -m model_engine config --model gemma-4-e4b-text-only
```

## Benchmark

Use the engine-value matrix for serious comparisons:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_engine_value.json
```

For the direct Python GGUF vs C++ GGUF engine comparison with the same
parameters:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params_smoke.json

python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params.json
```

That report separates four questions:

- `full_potential_vs_original_unoptimized`: optimized scenario vs the original single-slot unoptimized baseline
- `same_scenario_gain_vs_unoptimized`: engine vs direct unoptimized llama-server in the same scenario
- `engine_gain_vs_same_provider_settings`: engine vs direct llama-server with the same runtime flags
- `engine_vs_external_lmstudio`: engine vs LM Studio's OpenAI-compatible server

If the unoptimized runner cannot load the model because of VRAM pressure, the
report records that as `capacity pass` when the engine runner still completes.

The older LM Studio reference matrix is still available:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_default.json
```

Reports are written to `tests/runNNN/` as JSON, NDJSON, CSV, Markdown and HTML.

## Native C++ Benchmark

The native C++ core is live on the HuggingFace backend through the optional
bridge. Use this when you want to measure the C++ policy path against an
unoptimized HF provider path:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
  --runs 2 \
  --parallel 1 \
  --context-window 4096 \
  --max-new-tokens 128
```

Large HF models can be loaded with CPU/GPU offload across all native benchmark
runners. CUDA runs default to `--hf-device-map auto`, which lets Accelerate
keep what fits on GPU and offload the rest to CPU instead of forcing the whole
checkpoint into VRAM:

```bash
python3 -m model_engine native-benchmark \
  --model google/gemma-4-E4B-it \
  --device cuda \
  --runs 1 \
  --context-window 512 \
  --max-new-tokens 64 \
  --hf-quantization none \
  --hf-device-map auto \
  --native-attention-scores
```

Use `--hf-device-map gpu` only when proving a GPU-only fit. On 4GB cards,
full-precision Gemma4 can still OOM in that mode while loading large embedding
or output-head tensors. With `auto`, offloaded modules may remain fp32 on CPU;
the report records the resulting HF device map.

GGUF-matched C++ engine matrices are also available. Run the short matched
512-token smoke first:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_matched_512_gpu.json
```

Then run the full C++ matrix that mirrors
`config/benchmark_specs/lmstudio_gemma4_engine_value.json` scenarios:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_engine_value.json
```

To force a short, compaction-focused native run during development:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cpu \
  --runs 1 \
  --context-window 512 \
  --max-new-tokens 96 \
  --prompt-repeat 16 \
  --kv-min-context-len 128 \
  --kv-compaction-interval 4 \
  --kv-compaction-threshold 0.2 \
  --kv-max-dead-ratio 0.3 \
  --native-attention-scores \
  --require-native-compaction
```

That matrix compares:

- `hf-native-unoptimized`: direct `transformers` generation without engine policy
- `engine-python-policy`: engine HF path with the Python policy
- `engine-native-cpp`: engine HF path with the native C++ bridge required

To include LM Studio, Ollama, or another OpenAI-compatible local server as an
external reference in the same report:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --baseline-api-base http://127.0.0.1:1234/v1 \
  --baseline-model-id local-model
```

Scope: this benchmark needs a HuggingFace-format model plus `torch` and
`transformers`. GGUF/LM Studio still runs through llama.cpp, so the native C++
core cannot directly compact its real KV tensors until a llama.cpp adapter or
backend patch exists.

Important: the current Gemma 4 E4B test asset in this repo is GGUF
(`gemma-4-E4B-it-Q4_K_M.gguf`). Use the Gemma benchmark matrix commands for
that path. Do not use `native-benchmark` with a GGUF path or catalog alias;
native C++ contribution testing needs a HuggingFace-format model directory or
Hub id.

## Serve Recipes

Single user, maximum practical context:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset capacity \
  --mode capacity \
  --runtime-profile llama-capacity-5x \
  --context-length 81920 \
  --parallel 1
```

Multi-agent / parallel throughput:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q4-p6 \
  --context-length 24576 \
  --parallel 6
```

Balanced p4 throughput with q8 KV:

Important practical note: `python3 -m model_engine serve --model gemma-4-e4b-text-only`
defaults to the catalog capacity profile (`llama-capacity-5x`, `81920`
context). If you want the benchmark-like tok/s numbers in normal use, pass an
explicit throughput profile like the commands below.

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q8 \
  --context-length 16384 \
  --parallel 4
```

Default endpoint:

```text
http://127.0.0.1:18082/v1/
```

## Latest Recorded Signal

`tests/run016` is the current engine-value matrix for Gemma 4 E4B GGUF on the
local machine:

- total potential vs original unoptimized single-slot baseline: `1.828x` at
  p4/16k, `2.116x` at p6/24k, `2.116x` at p6/24k no-cache-reuse
- same-scenario unoptimized baseline: `1.049x` single, `1.086x` p4/16k, and
  capacity pass for both p6/24k scenarios because the unoptimized baseline
  failed with CUDA OOM while the engine completed
- same runtime flags vs direct `llama-server`: `1.015x` single, `1.006x`
  p4/16k, `1.000x` p6/24k, `1.010x` p6/24k no-cache-reuse
- live LM Studio reference: `1.133x` single tok/s, `1.154x` p4/16k,
  `1.511x` p6/24k, `1.543x` p6/24k no-cache-reuse

Strict interpretation: the GGUF live path delivers a clear practical runtime
and capacity win, but not a native C++ KV-control win. In `run016`,
`native_cpp_policy_core_controls_real_kv=false` for all GGUF engine rows.

Treat these as local machine results, not portable guarantees. Re-run the
engine-value matrix on the target machine before claiming a multiplier.

## Quickstart

### Requirements

- Linux x86_64
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Compatible NVIDIA CUDA environment for GPU acceleration
- Compatible llama-server binary
- GGUF model file

### Installation

```fish
git clone https://github.com/FarukTekinCENG/model-engine.git
cd model-engine
uv sync
```

### Runtime configuration

| Environment variable | Description |
|---|---|
| MODEL_ENGINE_LLAMA_SERVER | llama-server binary path |
| LLAMA_SERVER_PATH | Alternative binary path |
| LLAMA_SERVER | Alternative binary path |
| MODEL_ENGINE_LLAMA_DIR | llama.cpp directory |
| MODEL_ENGINE_CUDA_VENDOR | CUDA vendor library directory |
| LLAMA_CUDA_VENDOR | Alternative CUDA vendor path |

Example using an existing LM Studio backend:

```fish
set -gx MODEL_ENGINE_LLAMA_SERVER $HOME/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.73.0/llama-server
set -gx MODEL_ENGINE_CUDA_VENDOR $HOME/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.73.0/vendor/linux-llama-cuda12-vendor-v1
```

### Start the server

```fish
uv run python -m model_engine serve ' \

--model
gemma-4-e4b-text-only
'
    --preset capacity ' \

--mode
capacity
'
    --runtime-profile llama-capacity-5x ' \

--context-length
16384
'
    --parallel 1
```

Default API endpoint: `http://127.0.0.1:18082/v1/`

### First API request

```fish
curl -sS http://127.0.0.1:18082/v1/chat/completions ' \

-H
Content-Type: application/json
'
    -d '{"model":"gemma-4-e4b-text-only","messages":[{"role":"user","content":"Hello!"}],"max_tokens":2048}'
```

List available models:

```fish
curl -sS http://127.0.0.1:18082/v1/models | jq .
```

### Background execution

```fish
mkdir -p ~/.cache/model-engine
nohup uv run python -m model_engine serve --model gemma-4-e4b-text-only --preset capacity --mode capacity --runtime-profile llama-capacity-5x --context-length 16384 --parallel 1 > ~/.cache/model-engine/serve.log 2>&1 &
disown
tail -f ~/.cache/model-engine/serve.log
```

### Troubleshooting

| Problem | Solution |
|---|---|
| CUDA llama-server not found | Configure MODEL_ENGINE_LLAMA_SERVER |
| cudaMalloc failed | Reduce context length |
| Empty reply from server | Inspect serve.log |
| Empty content with finish_reason length | Increase max_tokens or disable thinking |

### Runtime discovery helper

`patch_llama_server.py` provides a migration utility for replacing hardcoded llama.cpp paths with environment-based discovery. Use `python3 patch_llama_server.py --help` for options.
