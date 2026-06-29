# Model Source Compatibility

SlimServe must support practical open-source model workflows. Model source and
runtime backend are separate concerns:

| Source | Typical format | v001 status | Notes |
| --- | --- | --- | --- |
| HuggingFace Hub | Transformers checkpoint, safetensors | Supported | Use `--model org/model-name`. |
| Local HuggingFace folder | `config.json`, tokenizer files, safetensors/bin | Supported | Use `--model /path/to/model-folder`. |
| LM Studio download | Usually GGUF | Planned | Requires llama.cpp/GGUF backend adapter. |
| Ollama model store | Usually GGUF or Ollama-managed blobs | Planned | Requires exporting/locating GGUF plus llama.cpp adapter. |

`optim_v002_runtime_profiles/` now adds the runtime profile layer for these
sources. It can already emit HuggingFace profile intent and llama.cpp/GGUF launch
arguments based on the measured LM Studio optimization work.

## Why v001 Starts With HuggingFace

The v001 optimization needs direct access to `past_key_values` so it can compact
K/V tensors while preserving RoPE absolute positions. HuggingFace Transformers
exposes this cache path directly for many decoder-only models, so it is the
right first backend for correctness and measurement.

LM Studio and Ollama usually run models through llama.cpp-style GGUF runtimes.
Those backends can be supported, but not by reusing the same Python
`past_key_values` path. They need a backend-specific adapter that can:

- load GGUF models,
- control context/session state,
- expose or manage KV-cache blocks,
- apply compaction/eviction without breaking RoPE positions,
- report resident memory and decode latency.

## Target API

Future versions should keep user-facing model selection backend-neutral:

```bash
slimserve run --model HuggingFaceTB/SmolLM-135M --backend hf
slimserve run --model /models/Qwen2.5-7B-Instruct --backend hf
slimserve run --model /models/mistral-7b-instruct.gguf --backend llama_cpp
slimserve run --model ollama:llama3.1:8b --backend ollama
slimserve run --model lmstudio:/path/to/model.gguf --backend llama_cpp
```

The engine should auto-detect obvious local paths, but explicit `--backend`
should always be allowed for reproducible benchmarking.

## Runtime Profile Layer

Use v002 to select the serving envelope before running a backend:

```bash
./optim_v002_runtime_profiles/scripts/plan_profile.sh \
  --mode throughput \
  --backend llama_cpp \
  --vram-mib 4096 \
  --model /models/model.gguf \
  --json
```

This keeps LM Studio/Ollama/GGUF optimization decisions out of the core KV-cache
engine while still making them part of the same system.
