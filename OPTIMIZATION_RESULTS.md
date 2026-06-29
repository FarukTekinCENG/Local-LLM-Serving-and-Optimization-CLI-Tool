# Optimization Results

| Version | Directory | Main change | Practical target | Verification | Result status |
| --- | --- | --- | --- | --- | --- |
| v001 | `optim_v001/` | RoPE-safe session-local KV-cache hard compaction engine, resident concurrency benchmark, C++ O(n) policy simulator | Lower KV footprint and higher long-context resident session capacity | `./optim_v001/scripts/run_smoke.sh` passes locally; real model benchmark requires PyTorch/Transformers/model download | Implemented, benchmark-ready |
| v002 | `optim_v002_runtime_profiles/` | Runtime profile planner imported from measured LM Studio/GGUF optimization work: text-only mode, MMQ, q4/q8 KV profiles, flash attention, continuous batching, prompt-cache/context-shift intent | Stack engine-level KV compaction with proven backend/config optimizations for HF and future llama.cpp/GGUF paths | `python3 optim_v002_runtime_profiles/tests/smoke_stdlib.py` passes; planner emits llama.cpp args and HF config intent | Implemented, profile-ready |
| v003 | `optim_v003_cpp_core/` | Native C++ engine core for session KV metadata, compaction policy, resident-capacity estimator, and round-robin scheduler simulation | Move the real engine logic out of Python so later HF/llama.cpp adapters call our core instead of owning the policy | `./optim_v003_cpp_core/tests/smoke.sh` passes locally | Implemented, core-ready |
| v004 | `optim_v004_hf_bridge/` | Shared-library C API and Python `ctypes` bridge over the native core, plus a first HuggingFace session adapter surface | Let real backends call our engine core now instead of keeping policy trapped inside wrappers | `python3 optim_v004_hf_bridge/tests/smoke.py` passes locally | Implemented, bridge-ready |
| v005 | `optim_v005_quality_guard/` | Quality Guard: sliding perplexity calculation, exact-match factual QA dataset evaluation, quality loss ratio scoring | Identify hidden quality loss from KV compaction and skipping policies | `./optim_v005_quality_guard/tests/smoke.sh` passes locally | Implemented, validation-ready |
| v006 | `optim_v006_model_source/` | Model Source Abstraction: auto-detection of model format, llama-cpp-python adapter, Ollama/LM Studio local cache path discovery | Unified Engine interface to run GGUF and HuggingFace models under a single api | `./optim_v006_model_source/tests/smoke_hf.sh` passes locally | Implemented, multi-source ready |
| v007 | `optim_v007_flash_kv/` | Hardware Acceleration: Flash Attention 2, llama.cpp flash_attn, q4/q8 KV cache quantization configurations | Boost generation tokens/sec and reduce active VRAM cache footprint | `./optim_v007_flash_kv/tests/smoke.sh` passes locally | Implemented, optimized-ready |
| v008 | `optim_v008_serving/` | Serving & Batching layer: FastAPI REST server, OpenAI-compatible Chat Completions endpoints, Docker orchestration | Concurrent serving, remote API accessibility, simple container deployment | `./optim_v008_serving/tests/smoke.sh` passes locally | Implemented, server-ready |
| v009 | `optim_v009_kv_offload/` | Two-tier KV cache: GPU VRAM (FP16 hot tokens) + CPU RAM (INT8/INT4 cold blocks); pressure-aware eviction and prefetch controller; `estimate_max_context()` capacity formula | Extend effective context and model capacity beyond physical VRAM — enables running 70B-class models on limited hardware by cascading compaction → quantisation → CPU offload | `bash optim_v009_kv_offload/tests/smoke.sh` passes locally | Implemented, offload-ready |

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
