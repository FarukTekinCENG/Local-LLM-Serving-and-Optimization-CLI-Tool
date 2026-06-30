# Model Engine Roadmap

## Product Direction

The engine should be treated as an inference efficiency layer for existing open
source models. The strongest near-term value is long-context serving capacity:
reduce KV-cache pressure, keep more sessions resident, and then turn the smaller
active cache into compute gains with packed kernels and batching.

## Freeze Discipline

Every successful step is frozen under `optim_vNNN/`. The root
`OPTIMIZATION_RESULTS.md` table must be updated with:

- what changed,
- which metric it targets,
- how it was verified,
- what result was measured.

## Planned Versions

| Version | Goal | Expected value |
| --- | --- | --- |
| `optim_v001` | RoPE-safe hard KV compaction and resident capacity measurement | 1.5x+ resident capacity target on long-context workloads |
| `optim_v002_runtime_profiles` | Runtime profile layer imported from measured LM Studio/GGUF optimization work | Combine engine-level KV compaction with proven text-only, MMQ, q4/q8 KV, flash, continuous batching, prompt-cache profile choices |
| `optim_v003_cpp_core` | Native C++ engine core for session metadata, compaction policy, capacity estimation, and scheduler simulation | Make the engine ours instead of leaving core policy in wrappers |
| `optim_v004_hf_bridge` | Shared-library engine bridge and HuggingFace adapter surface | Make the native core callable by real runtimes now |
| `optim_v005` | Quality guard: exact-match QA, perplexity proxy, output diff report | Know whether compaction/profile choices are usable without hidden quality loss |
| `optim_v006` | Model source abstraction: HuggingFace local/hub plus GGUF/llama.cpp adapter implementation for LM Studio/Ollama models | Run the same engine concept against the model formats users actually download |
| `optim_v007` | Packed/varlen attention integration | Convert smaller active KV into latency/token-sec gain |
| `optim_v008` | Continuous batching and prefix cache inside SlimServe serving layer | Serving throughput and multi-user capacity |
| `optim_v009` | KV quantization/offload controller | Larger model/context capacity on constrained hardware |
| `optim_v010` | Repeatable GPU-only benchmark harness | Validate engine throughput claims against real LM Studio reference numbers |
| `optim_v011` | Product CLI + auto-benchmark surface | Make the engine directly runnable and comparable for HF, GGUF, LM Studio, and Ollama workflows |

## Engineering Rule

Work only on changes that can plausibly improve one of:

- resident sessions per GPU,
- active KV ratio,
- p95 decode latency,
- tokens/sec,
- cost per request,
- maximum stable context.
