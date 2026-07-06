# Model Engine Usage Guide

This project provides a unified local model engine CLI, benchmark runner, C++
policy core and optional HuggingFace native bridge. The main supported user
surface is the root `model_engine` package.

## 1. Environment

Recommended local setup:

```bash
python3 -m venv venv
./venv/bin/python -m pip install -U pip
./venv/bin/python -m pip install -e .
```

Optional dependencies:

```bash
./venv/bin/python -m pip install -e '.[hf]'
./venv/bin/python -m pip install -e '.[bench]'
```

Use the GGUF extra only when you need the legacy Python `llama-cpp-python`
adapter:

```bash
./venv/bin/python -m pip install -e '.[gguf]'
```

GGUF work is split into two engine modes:

- `optim_gguf_core_python`: current production path through the CUDA `llama-server`
- `optim_gguf_core_cpp`: native C++ worker path using the `llama.cpp` C API

For OpenAI-compatible serving, keep using `optim_gguf_core_python` because that
path delegates HTTP serving to `llama-server`. For native C++ GGUF execution,
use `generate` or `benchmark-matrix` with `--gguf-engine-mode optim_gguf_core_cpp`.

## 2. Inspect Available Optimizations

```bash
python3 -m model_engine inspect
python3 -m model_engine inspect --json
```

This lists the runnable optimization layers and CLI presets:

- `conservative`: lower-risk correctness-sensitive runs.
- `balanced`: default mixed workload preset.
- `throughput`: aggressive concurrent serving preset.
- `capacity`: long-context resident-capacity preset.

## 3. Native C++ Core Smoke

The standalone C++ core is under `optim_v003_cpp_core`.

```bash
bash optim_v003_cpp_core/tests/smoke.sh
```

Direct CLI example:

```bash
./optim_v003_cpp_core/build/slimserve_core_cli \
  --sessions 4 \
  --prompt-len 16384 \
  --decode-steps 64 \
  --min-context-len 4096 \
  --vram-budget-mib 4096
```

The JSON report includes per-session compaction summaries, aggregate KV memory
estimate and resident capacity estimate.

## 4. Native HuggingFace Bridge

Use this to validate the C++ policy bridge that can be called from the
HuggingFace path.

```bash
python3 -m model_engine native-smoke
```

Live HF benchmark:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
  --runs 2 \
  --parallel 1 \
  --context-window 4096 \
  --max-new-tokens 128
```

Large HF model on a small CUDA GPU:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
  --runs 1 \
  --parallel 1 \
  --context-window 512 \
  --max-new-tokens 64 \
  --hf-quantization none \
  --hf-device-map auto \
  --native-attention-scores
```

GGUF-matched C++ benchmark specs:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_matched_512_gpu.json

python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_engine_value.json
```

Compaction-focused development run:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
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

Do not pass a `.gguf` file to `native-benchmark`; that command requires a
HuggingFace-format model directory or Hub id.

## 5. GGUF C++ Generate And llama-server Serving

Install or resolve a catalog model:

```bash
python3 -m model_engine install --model gemma-4-e4b-text-only
python3 -m model_engine config --model gemma-4-e4b-text-only
```

Important practical note: `python3 -m model_engine serve --model gemma-4-e4b-text-only`
does not start the benchmark throughput profile. The catalog default for this
model is `llama-capacity-5x` with `context_length=81920`, which is useful for
long-context capacity work but will usually reduce normal tok/s.

Use one of these explicit serve recipes when you want day-to-day usage to stay
close to the measured benchmark profiles:

Highest aggregate tok/s from the current Gemma 4 GGUF benchmark path:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q4-p6 \
  --context-length 24576 \
  --parallel 6
```

Practical default for regular agent/chat usage with better prompt-cache reuse:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q8 \
  --context-length 16384 \
  --parallel 4
```

Choose the long-context profile only when you actually need large context:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset capacity \
  --mode capacity \
  --runtime-profile llama-capacity-5x \
  --context-length 81920 \
  --parallel 1
```

The throughput recipes above keep the same practical runtime stack used by the
GGUF engine-value benchmark path: flash attention on, batch size `2048`,
ubatch size `512`, `--fit-target 384`, context shift on, prompt cache on,
unified KV on and idle-slot cache reuse on. The main scenario-dependent knobs
are KV quantization, slot count, context length and cache reuse.

Start the OpenAI-compatible endpoint:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --gguf-engine-mode optim_gguf_core_python \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q8 \
  --context-length 16384 \
  --parallel 4
```

Run one request through the native C++ GGUF worker:

```bash
python3 -m model_engine generate \
  --model /path/to/model.gguf \
  --backend llama_server \
  --gguf-engine-mode optim_gguf_core_cpp \
  --prompt "Write a compact note about local inference." \
  --max-new-tokens 64
```

Default endpoint:

```text
http://127.0.0.1:18082/v1/
```

## 6. Benchmarks

Same-parameter Python GGUF vs C++ GGUF comparison:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params_smoke.json

python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params.json
```

Main engine-value matrix:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_engine_value.json
```

Reports are written under `tests/runNNN/` as JSON, Markdown, CSV, NDJSON and
HTML when the selected benchmark path emits those artifacts.

## 7. Scope Notes

The optional MCP server prototype was removed from this delivery because it is
outside the engine optimization scope. Agentic development clients should use
the OpenAI-compatible local endpoint from `model_engine serve`.

For GGUF C++ mode, model load, tokenization, decode, sampling and
detokenization run in `optim_v012_gguf_core_cpp/build/gguf_core_cpp_worker`.
The Python layer only owns process lifecycle and the line protocol.
