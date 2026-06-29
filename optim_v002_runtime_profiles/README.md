# SlimServe v002 Runtime Profiles

This freeze imports the useful findings from the separate LM Studio optimization
work and turns them into a backend-neutral runtime profile layer.

The key conclusion from that work is important:

- The biggest speed win came from using GPU instead of CPU.
- The biggest workload-specific win came from text-only serving without loading
  multimodal projector files.
- The best practical throughput stack used CUDA MMQ, flash attention,
  continuous batching, parallel slots, and quantized KV cache.
- Prompt-cache reuse produced very large repeated-context latency wins.

## Imported Measured Results

| Finding | Measured result | How v002 uses it |
| --- | ---: | --- |
| Text-only serving vs multimodal app path | about 2.2x-2.5x generation speed in the previous repo | Treat text-only as an explicit serving mode. |
| Prompt-cache repeated context | 36.734s to 2.229s, about 16.48x | Keep prompt-cache/context-shift as first-class profile fields. |
| Best aggregate throughput | 82.196567 tok/s, 1.892397x vs original baseline | Freeze `llama-throughput-q4-p6`. |
| Capacity profile | 81920 context on 4GB host, 5.0x local daily baseline | Freeze `llama-capacity-5x`. |
| Capacity probe | 131072 actual slot context after backend clamp | Freeze `llama-capacity-8x` as experimental. |
| Extra memory path flags | no-host/split/device/main-gpu did not improve | Do not promote those flags. |

## Usage

Plan a llama.cpp/GGUF launch:

```bash
./optim_v002_runtime_profiles/scripts/plan_profile.sh \
  --mode throughput \
  --backend llama_cpp \
  --vram-mib 4096 \
  --model /models/gemma-4-E4B-it-Q4_K_M.gguf \
  --json
```

Plan a HuggingFace/SlimServe intent:

```bash
./optim_v002_runtime_profiles/scripts/plan_profile.sh \
  --mode capacity \
  --backend hf \
  --vram-mib 4096 \
  --model HuggingFaceTB/SmolLM-135M \
  --json
```

## Integration Rule

v001 reduces resident KV footprint inside the engine. v002 chooses the correct
runtime envelope around the engine:

- text-only model when the workload is text-only,
- quantized KV where the backend supports it,
- flash attention when needed by q4 KV profiles,
- continuous batching for aggregate throughput,
- prompt-cache/context-shift for repeated long prompts,
- conservative capacity profiles when single-session context matters more than
  aggregate throughput.

## Smoke Test

```bash
python3 optim_v002_runtime_profiles/tests/smoke_stdlib.py
```
