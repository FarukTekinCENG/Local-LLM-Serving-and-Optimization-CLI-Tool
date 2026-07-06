# Performance Guide

This guide separates practical runtime gains from native C++ policy gains so
benchmark claims remain defensible.

## 1. What Was Optimized In This Delivery

Native C++ core changes:

- `apply_compaction` now compacts metadata in place instead of allocating and
  moving three replacement vectors each compaction.
- `select_dead_candidates` uses bounded candidate selection with
  `std::nth_element` before sorting only the selected budget.
- `simulate_round_robin` can process independent sessions in parallel when
  OpenMP is available while preserving deterministic round-robin output order.
- `update_token_importance` has an AVX guarded path for four-double batches
  when the compiler target exposes `__AVX__`; otherwise it uses scalar code.
- The same safe core optimizations were applied to the v004 HuggingFace bridge
  copy so native bridge smoke and live HF benchmarks use the optimized policy.

These changes optimize the engine metadata and policy hot path. They do not
magically accelerate model matmul kernels; model-token throughput still depends
on the backend runtime, model format, GPU, quantization and batching.

## 2. C++ Build Options

Default portable build:

```bash
cmake -S optim_v003_cpp_core/cpp -B optim_v003_cpp_core/build -DCMAKE_BUILD_TYPE=Release
cmake --build optim_v003_cpp_core/build --config Release -j
```

Enable OpenMP session-simulation parallelism explicitly:

```bash
cmake -S optim_v003_cpp_core/cpp -B optim_v003_cpp_core/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLIMSERVE_ENABLE_OPENMP=ON
cmake --build optim_v003_cpp_core/build --config Release -j
```

Enable local CPU SIMD tuning:

```bash
cmake -S optim_v003_cpp_core/cpp -B optim_v003_cpp_core/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLIMSERVE_ENABLE_NATIVE_ARCH=ON
cmake --build optim_v003_cpp_core/build --config Release -j
```

Use `SLIMSERVE_ENABLE_NATIVE_ARCH=ON` only for local machine builds. Do not use
it for portable binary releases because `-march=native` may emit instructions
not supported on another CPU.

v004 bridge local CPU tuning:

```bash
cmake -S optim_v004_hf_bridge/cpp -B optim_v004_hf_bridge/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLIMSERVE_ENABLE_NATIVE_ARCH=ON
cmake --build optim_v004_hf_bridge/build --config Release -j
```

## 3. GGUF Throughput Recipes

Important operational note: if you want the same class of tok/s seen in the
project benchmarks during normal use, do not rely on the catalog default serve
command by itself. For `gemma-4-e4b-text-only`, the default model metadata
selects `llama-capacity-5x` with `81920` context, which is a capacity-first
profile rather than the faster day-to-day throughput profiles.

Native C++ GGUF single request:

```bash
python3 -m model_engine generate \
  --model /path/to/model.gguf \
  --backend llama_server \
  --gguf-engine-mode optim_gguf_core_cpp \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q4-p6 \
  --prompt "Write a compact note about local inference." \
  --max-new-tokens 128 \
  --memory-stats
```

This path loads and runs the GGUF model in
`optim_v012_gguf_core_cpp/build/gguf_core_cpp_worker`. The Python layer only
manages process lifecycle and the line protocol. OpenAI-compatible serving
still uses `optim_gguf_core_python`, because that path delegates HTTP serving to
`llama-server`.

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

Multi-agent parallel throughput:

```bash
python3 -m model_engine serve \
  --model gemma-4-e4b-text-only \
  --preset throughput \
  --mode throughput \
  --runtime-profile llama-throughput-q4-p6 \
  --context-length 24576 \
  --parallel 6
```

This is the practical "match the best benchmarked throughput" recipe for
normal serving. It maps to the same runtime-profile family used by the current
engine-value matrix: q4 KV, six slots, `24576` context, flash attention on,
batch `2048`, ubatch `512`, fit target `384` MiB, context shift on, prompt
cache on, unified KV on, idle-slot cache reuse on, and `cache_reuse=0`.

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

Use this as the default recommendation for daily interactive/agentic usage when
you still want strong tok/s but also want prompt reuse enabled. Relative to the
q4/p6 profile it trades some peak aggregate throughput for a more forgiving
`16384` context and `cache_reuse=256`.

Recommended benchmark before claiming a multiplier:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_engine_value.json
```

Same-parameter Python GGUF vs C++ GGUF comparison:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params_smoke.json

python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/gguf_python_vs_cpp_same_params.json
```

In these specs, `engine-python-gguf` and `engine-cpp-gguf` use the same model,
prompts, generation settings, context windows, batch sizes, KV type and runtime
flags. The only intended config difference is `gguf_engine_mode`.

Interpret the report by comparison type:

- `full_potential_vs_original_unoptimized`: end-to-end practical gain versus
  original unoptimized single-slot baseline.
- `same_scenario_gain_vs_unoptimized`: engine scenario versus direct
  unoptimized backend in the same scenario.
- `engine_gain_vs_same_provider_settings`: engine versus direct provider with
  the same runtime flags. This is the strictest engine-owned gain check.
- `engine_vs_external_lmstudio`: reference comparison against a live external
  OpenAI-compatible local provider.

## 4. Native HF C++ Benchmark Recipe

Use this path to check native C++ bridge contribution:

```bash
python3 -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
  --runs 2 \
  --parallel 1 \
  --context-window 4096 \
  --max-new-tokens 128 \
  --native-attention-scores
```

For large HF models on small GPUs, run all HF competitors with the same
placement policy:

```bash
python3 -m model_engine native-benchmark \
  --model google/gemma-4-E4B-it \
  --device cuda \
  --runs 1 \
  --parallel 1 \
  --context-window 512 \
  --max-new-tokens 64 \
  --hf-quantization none \
  --hf-device-map auto \
  --native-attention-scores
```

This compares direct Transformers, engine Python policy and engine native C++
bridge with the same load mode. The HF model still downloads full safetensor
shards; the benchmark defaults to `--hf-device-map auto`, so Accelerate may
offload modules to CPU when the model still cannot fit fully in VRAM. Use
`--hf-device-map gpu` only when you specifically want a GPU-only fit test.
Offloaded modules can remain fp32 on CPU, so always check the HF device-map
evidence in the report before interpreting throughput.

For GGUF-to-C++ comparisons, use the paired matrix specs:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_matched_512_gpu.json

python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/native_gemma4_cpp_engine_value.json
```

These specs copy the GGUF prompt, generation, rounds, scenario names,
parallelism and context windows. They intentionally record the non-identical
parts in `benchmark_contract`: GGUF uses Q4_K_M plus llama.cpp KV
quantization, while HF uses full-precision loading with offload and native C++
KV compaction policy.

For compaction validation:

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
  --kv-recent-window 16 \
  --kv-prefix-protect 8 \
  --native-anchor-stride 32 \
  --hf-quantization bnb-4bit \
  --hf-device-map auto \
  --native-attention-scores \
  --require-native-compaction
```

Success criteria:

- `native_core_available=true`
- `native_core_controls_real_kv=true`
- `native_compaction_events > 0` for compaction-focused runs
- `engine_gain_vs_same_provider_settings >= 1.0x` or a documented capacity win
- quality gate passes before presenting speedup as valid

## 5. Latest Known Local Signals

The existing project reports were recorded before the native GGUF C++ worker
was added, so they describe the optimized `llama-server` path. Re-run the GGUF
matrix with `--gguf-engine-mode optim_gguf_core_cpp` on the target machine
before claiming native-worker speedups. The older reports show:

- `tests/run016` records the current Gemma 4 E4B GGUF engine-value matrix.
- GGUF engine-value matrix shows `1.828x` total practical gain at p4/16k and
  `2.116x` at both p6/24k scenarios versus the original unoptimized single-slot
  baseline.
- Same-scenario GGUF comparison shows `1.049x` single and `1.086x` p4/16k. In
  both p6/24k scenarios the unoptimized baseline failed with CUDA OOM while the
  engine completed, so those are capacity wins rather than speedup ratios.
- Same-runtime GGUF comparison is `1.015x`, `1.006x`, `1.000x`, and `1.010x`
  across the four scenarios. This means the GGUF live gain comes primarily from
  selecting the right llama.cpp runtime stack, not from direct native C++ KV
  control.
- Against live LM Studio, the engine measured `1.133x`, `1.154x`, `1.511x`,
  and `1.543x` across the four scenarios.
- Tiny GPT-2 HF native bridge runs show the bridge loads and controls real HF KV
  state, but latest recorded native compaction events are still `0`; use
  `--require-native-compaction` for claims about C++ compaction behavior.

Treat all multipliers as machine-local until the benchmark matrix is re-run on
the target deployment machine.
