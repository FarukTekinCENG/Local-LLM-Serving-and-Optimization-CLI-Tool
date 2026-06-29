# SlimServe v001

SlimServe v001 is a conservative long-context inference engine for HuggingFace
causal decoder models. It targets resident KV-cache capacity first: the practical
question is how many active long-context sessions can remain on the same GPU
without OOM.

Model-source scope is explicit: v001 supports HuggingFace Hub model ids and local
HuggingFace-format model folders. LM Studio and Ollama compatibility is planned
through a GGUF/llama.cpp adapter because those runtimes do not expose the same
Python `past_key_values` path. See `MODEL_SOURCES.md`.

Runtime profile selection from prior LM Studio/GGUF measurements is frozen in
`../optim_v002_runtime_profiles/`.

## What v001 Implements

- RoPE-safe session-local KV metadata.
- Absolute decode position tracking via `absolute_position_cursor`.
- Historical cached-token positions via `active_position_ids`.
- Optional `cache_position` forwarding when the model supports it.
- O(n) structural token retirement policy.
- Periodic hard KV-cache compaction with `torch.index_select`.
- Baseline vs optimized single-request benchmark.
- Baseline vs optimized resident concurrency benchmark.
- C++17 policy simulator for dependency-free smoke testing.

## What v001 Does Not Claim

This version does not promise universal 10x-200x speedups. It is the first
measurable capacity layer. Large gains require later layers such as packed
attention, continuous batching, KV quantization, prefix caching, paged attention,
and speculative decoding.

It also does not yet run GGUF/Ollama/LM Studio models directly. That is a backend
integration target, not a model-quality limitation.

## Install

```bash
./optim_v001/scripts/auto_install.sh
```

The installer creates `optim_v001/.venv`, installs the Python package, and builds
the C++ policy simulator.

## Dependency-Free Smoke Test

```bash
./optim_v001/scripts/run_smoke.sh
```

This compiles Python files and builds/runs the C++ O(n) policy simulator. It does
not download models.

## Real Resident Capacity Smoke Test

```bash
./optim_v001/scripts/run_resident_smoke.sh
```

This downloads and runs `HuggingFaceTB/SmolLM-135M` unless already cached.

Manual equivalent:

```bash
PYTHONPATH=optim_v001 optim_v001/.venv/bin/python \
  optim_v001/benchmarks/resident_concurrency_test.py \
  --model HuggingFaceTB/SmolLM-135M \
  --context 2048 \
  --max-new-tokens 64 \
  --max-sessions 8 \
  --min-context-len 1024
```

## Go / No-Go Metrics

| Metric | v001 Go threshold |
| --- | ---: |
| `capacity_gain` | >= 1.5x |
| `avg_active_kv_ratio` | <= 0.70 |
| p95 latency | not worse than baseline |
| quality loss | <= 2% in a separate QA eval |
| stability | no OOM/NaN/position mismatch in long runs |

## Expected Gains

| Workload | Expected v001 gain |
| --- | --- |
| Short chat, 512-2k context | usually small, 1.0x-1.3x |
| Medium RAG, 4k-8k context | 1.3x-2.5x capacity/throughput potential |
| Long RAG, 16k-32k context | 1.5x-3x+ capacity potential if quality holds |

## Next Freeze Targets

- `optim_v002`: quality guard and perplexity/exact-match regression runner.
- `optim_v003`: packed/varlen attention path to convert compaction into compute gain.
- `optim_v004`: continuous batching and prefix cache controller.
- `optim_v005`: KV quantization and offload policy.
