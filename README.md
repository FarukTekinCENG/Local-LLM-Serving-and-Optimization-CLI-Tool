# Model Engine

Unified CLI and benchmark surface for the SlimServe model engine work.

## Current Truth

The product path is not one hard-coded optimization. CLI presets combine:

- runtime profiles: context, parallelism, batch/ubatch, prompt cache, context shift
- GGUF/llama-server runtime features: flash attention, KV quantization, continuous batching, unified KV
- HF path features: KV compaction, layer-skip controls, optional native C++ bridge

Important scope: on the GGUF/`llama_server` live path, the real measured gains
come mostly from llama.cpp runtime features. The native C++ core is now
buildable and wired as an optional HuggingFace bridge; it still cannot directly
control llama.cpp/GGUF KV tensors without a deeper llama.cpp backend patch.

## CLI

```bash
python3 -m model_engine inspect
python3 -m model_engine native-smoke
python3 -m model_engine generate --model meta-llama/Llama-3.2-1B --prompt "..." --preset balanced
python3 -m model_engine serve --model gemma-4-e4b-text-only
```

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

`tests/run010` is the current engine-value matrix for Gemma 4 E4B GGUF on the
local machine:

- total potential vs original unoptimized single-slot baseline: `1.759x` at
  p4/16k, `2.045x` at p6/24k, `2.007x` at p6/24k no-cache-reuse
- same-scenario unoptimized baseline: `1.023x` single, `1.071x` p4/16k, and
  capacity pass for p6/24k because the unoptimized baseline failed with CUDA OOM
- same runtime flags vs direct `llama-server`: about `1.0x`, which confirms the
  GGUF live gain comes from selecting the right llama.cpp runtime stack, not
  from native C++ KV control
- live LM Studio reference: `1.149x` single tok/s, `1.164x` p4/16k,
  `1.551x` p6/24k, `1.457x` p6/24k no-cache-reuse

Treat these as local machine results, not portable guarantees. Re-run the
engine-value matrix on the target machine before claiming a multiplier.
