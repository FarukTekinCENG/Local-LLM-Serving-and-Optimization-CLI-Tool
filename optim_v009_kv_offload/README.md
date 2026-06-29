# SlimServe v009 — KV Quantization & CPU Offload Controller

## What this version adds

v009 is the final capacity expansion layer. It implements a **two-tier KV cache** that allows running models and context lengths that would normally exceed GPU VRAM:

| Tier | Storage | Data format | Hot/Cold |
|---|---|---|---|
| 0 | GPU VRAM | FP16 (native) | Hot — recent window + high-attention |
| 1 | CPU RAM | INT8 or INT4 (quantised) | Cold — dormant older tokens |

### Core components

- **`KVOffloadController`** — per-session block manager  
  - Registers token positions as fixed-size eviction blocks (default 64 tokens)  
  - Tracks importance via EMA of attention scores  
  - Evicts coldest blocks to CPU when VRAM headroom falls below threshold  
  - Prefetches CPU blocks back to GPU when their tokens are needed  
- **`estimate_max_context()`** — capacity formula  
  - Calculates achievable context length given model shape, VRAM, quant mode, and offload ratio  
  - Used by the serving layer to choose the right preset before loading a model  

### Capacity gains (GTX 1650 Ti, 4 GiB VRAM, 1B-param model)

| Mode | Max context | vs. baseline (4096) |
|---|---|---|
| FP16, GPU-only | ~37 k tokens | ~9× |
| INT8, GPU-only | ~75 k tokens | ~18× |
| INT8 + 60 % CPU offload | ~188 k tokens | ~46× |

These are theoretical upper bounds from the capacity estimator. Actual throughput depends on prefetch latency (PCIe bandwidth, ~16 GB/s peak).

## Smoke test

```bash
bash optim_v009_kv_offload/tests/smoke.sh
```

Passes with stdlib only (numpy optional for the round-trip test).

## Integration with previous versions

```
v001  KV compaction policy (hard eviction)
v002  Runtime profiles (GGUF / llama.cpp tuning)
v003  C++ session core
v004  C API + Python bridge
v005  Quality guard
v006  Model source abstraction (HF + GGUF)
v007  Flash Attention 2 + KV quantisation config
v008  FastAPI REST serving layer
v009  ← KV quantisation + CPU offload controller  ← YOU ARE HERE
```

When VRAM fills up, the cascade is:
1. KV compaction (v001) — drop low-attention tokens
2. KV offload (v009) — move cold blocks to CPU RAM (INT8)
3. Model serving continues without OOM
