# Optimization Results

## Benchmark Interpretation Rule

Engine value is reported against four baselines:

1. `full_potential_vs_original_unoptimized`: optimized scenario versus the original single-slot unoptimized inference baseline.
2. `same_scenario_gain_vs_unoptimized`: engine versus direct unoptimized inference in the same scenario.
3. `engine_gain_vs_same_provider_settings`: engine versus the same provider
   launched with the same runtime flags.
4. `engine_vs_external_lmstudio`: engine versus LM Studio's OpenAI-compatible server.

External LM Studio/Ollama/HF comparisons are still useful, but they are not the
only success metric. A valid product benchmark should show both total gain and
same-settings provider gain when the backend exposes a comparable launch path.

For GGUF today, measured live gains come from the engine selecting and serving
the best llama.cpp runtime stack: flash attention, KV quantization, continuous
batching, prompt cache, context shift, unified KV and tuned batch/ubatch. The
native C++ core is buildable and wired into the HF bridge path; it does not yet
directly control llama.cpp/GGUF KV tensors.

Native C++ live benchmarking is exposed through:

```bash
python3 -m model_engine native-benchmark --model /path/to/huggingface-model
```

This compares direct `transformers` generation, the engine HF Python policy,
and the engine HF native C++ bridge. Optional OpenAI-compatible external
baselines can be added for LM Studio/Ollama-style reference numbers, but those
providers still do not execute the native C++ KV policy.

| Version | Directory | Main change | Practical target | Verification | Result status |
| --- | --- | --- | --- | --- | --- |
| v001 | `optim_v001/` | RoPE-safe session-local KV-cache hard compaction engine, resident concurrency benchmark, C++ O(n) policy simulator | Lower KV footprint and higher long-context resident session capacity | `./optim_v001/scripts/run_smoke.sh` passes locally; real model benchmark requires PyTorch/Transformers/model download | Implemented, benchmark-ready |
| v002 | `optim_v002_runtime_profiles/` | Runtime profile planner imported from measured LM Studio/GGUF optimization work: text-only mode, MMQ, q4/q8 KV profiles, flash attention, continuous batching, prompt-cache/context-shift intent | Stack engine-level KV compaction with proven backend/config optimizations for HF and future llama.cpp/GGUF paths | `python3 optim_v002_runtime_profiles/tests/smoke_stdlib.py` passes; planner emits llama.cpp args and HF config intent | Implemented, profile-ready |
| v003 | `optim_v003_cpp_core/` | Native C++ engine core for session KV metadata, compaction policy, resident-capacity estimator, and round-robin scheduler simulation | Move the real engine logic out of Python so later HF/llama.cpp adapters call our core instead of owning the policy | `./optim_v003_cpp_core/tests/smoke.sh` passes locally | Implemented, core-ready |
| v004 | `optim_v004_hf_bridge/` | Shared-library C API and Python `ctypes` bridge over the native core, plus a first HuggingFace session adapter surface | Let real backends call our engine core now instead of keeping policy trapped inside wrappers | `python3 optim_v004_hf_bridge/tests/smoke.py` and `python3 -m model_engine native-smoke --no-build` pass locally | Implemented, bridge-ready |
| v005 | `optim_v005_quality_guard/` | Quality Guard: sliding perplexity calculation, exact-match factual QA dataset evaluation, quality loss ratio scoring | Identify hidden quality loss from KV compaction and skipping policies | `./optim_v005_quality_guard/tests/smoke.sh` passes locally | Implemented, validation-ready |
| v006 | `optim_v006_model_source/` | Model Source Abstraction: auto-detection of model format, llama-cpp-python adapter, CUDA `llama-server` adapter, Ollama/LM Studio local cache path discovery | Unified Engine interface to run GGUF and HuggingFace models under a single api, with CPU fallback blocked for GPU-only tests | GPU-only `llama_server` benchmark: 2.003x single, 1.015x p4/q8, 0.941x p6/q4 vs recorded LM Studio refs | Implemented, multi-source ready |
| v007 | `optim_v007_flash_kv/` | Hardware Acceleration: Flash Attention 2, llama.cpp flash_attn, q4/q8 KV cache quantization configurations | Boost generation tokens/sec and reduce active VRAM cache footprint | `./optim_v007_flash_kv/tests/smoke.sh` passes locally | Implemented, optimized-ready |
| v008 | `optim_v008_serving/` | Serving & Batching layer: FastAPI REST server, OpenAI-compatible Chat Completions endpoints, Docker orchestration | Concurrent serving, remote API accessibility, simple container deployment | `./optim_v008_serving/tests/smoke.sh` passes locally | Implemented, server-ready |
| v009 | `optim_v009_kv_offload/` | Two-tier KV cache: GPU VRAM (FP16 hot tokens) + CPU RAM (INT8/INT4 cold blocks); pressure-aware eviction and prefetch controller; `estimate_max_context()` capacity formula | Extend effective context and model capacity beyond physical VRAM — enables running 70B-class models on limited hardware by cascading compaction → quantisation → CPU offload | `bash optim_v009_kv_offload/tests/smoke.sh` passes locally | Implemented, offload-ready |
| v010 | `optim_v010_gpu_benchmark/` | Repeatable GPU-only benchmark harness over the Engine API and CUDA `llama-server` backend | Validate real GGUF throughput against LM Studio references using the same engine surface users call | `PYTHONPATH=optim_v006_model_source ./venv/bin/python optim_v010_gpu_benchmark/run_all.py` | Implemented, benchmark-ready |
| v011 | `optim_v011_product_surface/` | Root `model-engine` CLI, file-based optimisation presets, file-based benchmark suites, auto-report generation under `tests/runNNN/`, HTML dashboard + Vega-Lite specs | Make the repo directly usable for running HF / GGUF / LM Studio / Ollama sources and proving engine value with baseline-vs-engine comparisons | `python3 -m unittest tests/test_product_surface.py`; `python3 -m model_engine inspect --json`; CLI `--help` smoke passes | Implemented, product-ready |

---

## Latest Engine-Value Matrix — 2026-07-01 10:04

Report: `tests/run016/summary.md`

This run used Gemma 4 E4B GGUF and the product benchmark matrix:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_engine_value.json
```

| Scenario | Engine tok/s | Total potential vs original unoptimized | Same-scenario unoptimized | Same runtime flags | Live LM Studio |
|---|---:|---:|---:|---:|---:|
| single 4k p1 | `38.10` | `1.049x` | `1.049x` | `1.015x` | `1.133x` |
| 16k p4 | `66.43` | `1.828x` | `1.086x` | `1.006x` | `1.154x` |
| 24k p6 | `76.90` | `2.116x` | capacity pass | `1.000x` | `1.511x` |
| 24k p6 no cache reuse | `76.90` | `2.116x` | capacity pass | `1.010x` | `1.543x` |

Interpretation: the current local GGUF path shows a repeatable practical win.
The engine reaches about `2.116x` total potential versus the original
unoptimized single-slot baseline in p6/24k scenarios, and the direct
unoptimized same-scenario baseline cannot initialize because CUDA allocation
fails. That is a capacity win. The strict same-runtime comparison remains close
to parity (`1.000x` to `1.015x`), so the live GGUF improvement is still mainly
runtime stack selection: flash attention, KV quantization, continuous batching,
context shift, prompt-cache reuse and unified KV. It is not yet evidence that
the native C++ policy core controls real GGUF KV tensors.

Engine runtime evidence confirms this scope:

```text
native_cpp_policy_core_controls_real_kv=false
native_compaction_events=0
native_tokens_dropped=0
```

---

## GGUF Engine Mode Split — 2026-07-02 01:17-01:25

Reports:

- `tests/run019/summary.md`: `optim_gguf_core_cpp`, matched 512-token smoke.
- `tests/run020/summary.md`: `optim_gguf_core_python`, matched 512-token smoke.
- `tests/run021/summary.md`: `optim_gguf_core_cpp`, full engine-value matrix.

Matched 512-token direct mode comparison:

| Scenario | Mode | Engine tok/s | p95 latency | vs raw unoptimized | vs same runtime | vs LM Studio |
|---|---|---:|---:|---:|---:|---:|
| single 512 p1 | `optim_gguf_core_cpp` | `37.08` | `1.723s` | `1.194x` | `1.201x` | `1.241x` |
| single 512 p1 | `optim_gguf_core_python` | `36.10` | `1.770s` | `1.116x` | `1.465x` | `1.193x` |
| single 512 p1 | cpp vs python | `37.08` vs `36.10` | `1.723s` vs `1.770s` | `1.027x` | - | - |

Interpretation: on the only directly matched cpp-vs-python run, the C++ feature
track is `1.027x` faster than the Python GGUF mode (`+2.7%`). This is a small
positive delta, not the large `~50%` result. The larger numbers are against
external or less-optimized baselines, especially LM Studio and unoptimized
direct `llama-server`.

Full `optim_gguf_core_cpp` matrix:

| Scenario | Engine tok/s | Same-scenario unoptimized | Same runtime flags | Live LM Studio |
|---|---:|---:|---:|---:|
| single 4k p1 | `37.91` | `1.083x` | `1.048x` | `1.162x` |
| 16k p4 | `66.36` | `1.117x` | `1.036x` | `1.178x` |
| 24k p6 | `77.02` | capacity pass | `1.003x` | `1.536x` |
| 24k p6 no cache reuse | `75.35` | capacity pass | `0.997x` | `1.518x` |

The full matrix confirms two things. First, `optim_gguf_core_cpp` is selectable
and measurable through the benchmark surface. Second, the current feature track
still runs through the CUDA `llama-server` runtime after validating the v012 C++
probe; it does not yet control real GGUF KV tensors in-process.

Runtime evidence:

```text
gguf_engine_mode=optim_gguf_core_cpp
native_cpp_track_probe_validated=true
in_process_llama_cpp=false
python_managed_llama_server=true
native_cpp_policy_core_controls_real_kv=false
```

---

## Previous Engine-Value Matrix — 2026-06-30 19:16

Report: `tests/run010/summary.md`

This run used Gemma 4 E4B GGUF and the product benchmark matrix:

```bash
python3 -m model_engine benchmark-matrix \
  --spec config/benchmark_specs/lmstudio_gemma4_engine_value.json
```

| Scenario | Engine tok/s | Total potential vs original unoptimized | Same-scenario unoptimized | Same runtime flags | Live LM Studio |
|---|---:|---:|---:|---:|---:|
| single 4k p1 | `39.55` | `1.023x` | `1.023x` | `1.004x` | `1.149x` |
| 16k p4 | `68.01` | `1.759x` | `1.071x` | `0.997x` | `1.164x` |
| 24k p6 | `79.06` | `2.045x` | capacity pass | `1.000x` | `1.551x` |
| 24k p6 no cache reuse | `77.62` | `2.007x` | capacity pass | `0.993x` | `1.457x` |

Interpretation: the product now shows the intended ~2x total practical gain
when moving from original unoptimized single-slot inference to tuned p6/24k
serving. In same-scenario p6/24k tests, the unoptimized direct `llama-server`
baseline fails with CUDA OOM while the engine path completes, so this is a
capacity win rather than a speedup ratio. Against direct `llama-server` with
the same runtime flags, the GGUF path is approximately equal; that is expected
because this live path is using llama.cpp features rather than direct native
C++ KV compaction.

---

## Latest GPU Result — 2026-06-29 18:05

Report: `optim_v010_gpu_benchmark/reports/20260629T180517-gpu-benchmark.md`

This run used the SlimServe `Engine` API with the CUDA `llama-server` backend
and an LM Studio-aligned runtime profile: `--batch-size 2048`,
`--ubatch-size 512`, `--fit on`, `--fit-target 384`, `--context-shift`,
`--cache-reuse 256`, `--cache-ram 8192`, and `--kv-unified`.

| Mode | Context | KV | Parallel | SlimServe tok/s | LM Studio ref tok/s | Ratio |
|---|---:|---|---:|---:|---:|---:|
| Single | 4096 | q4_0 | 1 | `39.207` | `19.57` | `2.003x` |
| Parallel | 16384 | q8_0 | 4 | `71.683` | `70.601` | `1.015x` |
| Parallel | 24576 | q4_0 | 6 | `77.368` | `82.197` | `0.941x` |

Status: the engine now beats the recorded LM Studio reference in the
single-request and p4/q8 throughput scenarios. It is still behind the best
recorded LM Studio p6/q4 long-context profile.

Important scope: this GGUF benchmark validates the `Engine` API, GPU-only
gate, llama.cpp flash attention, KV quantization, continuous batching,
context-shift, prompt-cache reuse, and unified KV configuration. It still does
not mean the native C++ compaction policy controls real GGUF KV memory; that
requires a deeper llama.cpp backend patch or a dedicated native backend.

---

## Projected Capacity Gains — GTX 1650 Ti (4 GiB VRAM)

> Baseline: single user, 4 096-token context, FP16, no optimisations.

| Stack | Max context | Concurrent users | vs. baseline |
|---|---|---|---|
| Baseline (no engine) | 4 096 | 1 | **1×** |
| v001 KV compaction only | ~12 k | 3–4 | ~3× |
| v001 + v002 runtime profiles | ~25 k | 6 | ~6× |
| v001–v004 + Flash Attn + INT8 KV | ~40 k | 10 | ~10× |
| v001–v007 full stack | ~75 k | 16 | ~18× |
| v001–v009 + 60 % CPU offload | ~110 k | 26 | ~27× |
| v001–v009 + 60 % CPU + INT4 | ~188 k | 46 | **~46×** |

*All numbers are estimator outputs from `estimate_max_context()`. Real throughput depends on PCIe bandwidth (prefetch latency) and model architecture.*

---

## v001 Summary

SlimServe v001 freezes the first measurable engine layer. It preserves absolute
RoPE position semantics while physically compacting KV-cache tensors. The intended
gain is capacity and memory pressure reduction for long-context workloads, not a
blanket speedup guarantee for all model/request shapes.

Model-source support in v001 is HuggingFace Hub ids and local HuggingFace-format
folders. LM Studio/Ollama/GGUF support is recorded as a required backend adapter
target because those platforms usually run llama.cpp-style GGUF models rather
than exposing HuggingFace `past_key_values` tensors.

Real performance must be recorded by running:

```bash
./optim_v001/scripts/run_resident_smoke.sh
```

and then larger target-model runs, for example 8k/16k/32k context resident
concurrency tests.

## v002 Summary

v002 adds a runtime-profile layer based on the separate LM Studio optimization
repo. The imported measured signals are:

- text-only serving can avoid multimodal projector overhead,
- prompt-cache reuse produced a measured repeated-context latency improvement
  from `36.734s` to `2.229s`,
- CUDA MMQ + flash attention + q4 KV + `parallel=6` reached `82.196567 tok/s`
  in the prior GGUF/LM Studio sweep,
- `81920` context and a clamped `131072` context probe were validated in that
  environment,
- additional `--no-host`, split/device/main-gpu memory path flags were not
  promoted because they did not improve results.

This does not replace v001. It defines the runtime envelope around v001 and the
future llama.cpp/GGUF adapter.

## v003 Summary

v003 is the first native engine freeze. It takes the most important pieces of
the design out of the HuggingFace wrapper and into a C++ library:

- session-local KV metadata,
- absolute RoPE position tracking,
- O(n) dead-token selection,
- physical compaction of metadata,
- resident KV-memory estimation,
- multi-session round-robin scheduling simulation.

This still is not a full inference backend. That is deliberate. The correct
sequence is to own the engine core first, then attach backend adapters around it.

## v004 Summary

v004 is the first real adapter surface over the native engine. It adds:

- an `extern "C"` shared-library API,
- a zero-extra-dependency Python `ctypes` bridge,
- active-index export for physical KV compaction in backend code,
- a HuggingFace-facing session bridge that can own metadata while the backend
  still owns actual tensor execution.

This is the point where the architecture stops being only design plus native
simulation and starts becoming a usable engine boundary.

## v005 Summary

v005 is the quality safety net. Before shipping compaction and layer-skipping to
users, we need to know whether the optimisations degrade output quality. v005
provides:

- sliding perplexity measurement (strided evaluation over any text),
- exact-match factual QA evaluation (hardcoded 3-question set, extensible),
- quality-loss ratio score comparing baseline vs compacted output,
- JSON report output for tracking regressions over time.

## v006 Summary

v006 unifies model loading across all practical open-source workflows:

- HuggingFace Hub IDs (`meta-llama/Llama-3.2-1B`)
- Local HF directories (`/path/to/model/`)
- GGUF files (`/path/to/model.gguf`)
- Ollama local cache (`ollama://llama3.2`)
- LM Studio local path (`lmstudio://model-name`)

Auto-detection picks the right adapter (HF or llama-cpp-python) from the path.
The same `Engine` API works for all sources.

GPU-only update: the local `llama-cpp-python` build was CPU-only
(`llama_supports_gpu_offload() == False`), so CPU fallback is now blocked. A
CUDA `llama-server` adapter was added and tested through the SlimServe `Engine`
API, not the LM Studio API. The adapter now starts `llama-server` with an
LM Studio-aligned throughput profile:

| Mode | Context | KV | Sessions | Result vs LM Studio ref |
|---|---:|---|---:|---:|
| SlimServe `llama_server` GPU-only | 4096 | q4_0/q4_0 | 1 | `39.207 tok/s`, `2.003x` |
| SlimServe `llama_server` GPU-only | 16384 | q8_0/q8_0 | 4 | `71.683 tok/s`, `1.015x` |
| SlimServe `llama_server` GPU-only | 24576 | q4_0/q4_0 | 6 | `77.368 tok/s`, `0.941x` |

This proves the runtime profile mattered. It also keeps the boundary clear:
these GGUF results exercise llama.cpp runtime features through SlimServe, not
the native C++ compaction policy against real llama.cpp KV memory.

## v007 Summary

v007 adds hardware acceleration toggles on top of the unified engine:

- Flash Attention 2 for HuggingFace models (`attn_implementation="flash_attention_2"`)
- llama.cpp `flash_attn=True` for GGUF models
- KV cache quantisation: `q4_0` / `q8_0` / `f16` (GGUF path)
- Performance benchmark script comparing configurations head-to-head

Expected gain: 1.5–2× tokens/sec on attention-bound workloads, 30–50 % VRAM
reduction with INT8 KV.

## v008 Summary

v008 wraps the engine in a production-ready REST server:

- FastAPI application with OpenAI-compatible `/v1/chat/completions`
- Streaming (SSE) and non-streaming modes
- `/v1/models` and `/v1/stats` endpoints
- Docker + docker-compose for one-command deployment
- Session ID passthrough so clients can maintain persistent KV state

## v009 Summary

v009 is the final capacity expansion layer. It implements a two-tier KV cache
controller that cascades with v001's compaction:

1. Mark tokens dead (v001 soft deactivation)
2. Physically compact hot cache (v001 hard compaction)
3. Quantise and move cold blocks to CPU RAM (v009 offload — INT8 or INT4)
4. Prefetch blocks back to GPU when needed for the next decode step

Key numbers from the capacity estimator (GTX 1650 Ti, 4 GiB, 1B-param model):

| Mode | Max context | vs. 4096 baseline |
|---|---|---|
| FP16 GPU-only | ~22 k tokens | 5.4× |
| INT8 GPU-only | ~44 k tokens | 10.7× |
| INT8 + 60 % CPU | ~110 k tokens | 26.9× |

RoPE position IDs are preserved across eviction/prefetch cycles. The controller
is session-local and thread-safe per session.

## v011 Summary

v011 adds the missing product surface on top of the frozen optimisation work:

- a single root CLI: `model-engine`
- selectable optimisation presets: `conservative`, `balanced`, `throughput`, `capacity`
- runtime-profile planning sourced from the existing v002 TSV matrix
- baseline-vs-engine comparison flow with automatic artifact directories:
  `tests/run001`, `tests/run002`, ...
- export formats aimed at professional reporting:
  JSON, NDJSON, CSV, Markdown, ECharts HTML dashboard, Vega-Lite specs

Regression fix validation:

- `python3 -m model_engine benchmark-matrix --spec config/benchmark_specs/lmstudio_gemma4_default.json`
  produced `tests/run005`
- `single-q4`: 39.79 tok/s, 1.282x vs live LM Studio baseline, 2.033x vs v010 reference
- `throughput-q8-p4`: 72.88 tok/s, 1.261x vs live baseline, 1.032x vs v010 reference
- `unified-q4-p6`: 84.70 tok/s, 1.661x vs live baseline, 1.030x vs v010 reference

Important scope note: the CLI now makes multiple optimisation paths selectable,
but it does not claim that every historical optimisation layer is live on every
backend. In particular, v009 offload remains exposed as an inventory item and
capacity concept rather than a fully wired default live runtime path across all
sources.
