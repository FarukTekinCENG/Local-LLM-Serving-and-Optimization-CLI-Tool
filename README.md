# Model Engine

This repository now exposes a single product-facing CLI over the existing
SlimServe engine and frozen optimisation work.

## What is usable now

- HuggingFace models through the engine:
  - `model-engine generate --model meta-llama/Llama-3.2-1B --prompt "..." --preset balanced`
- GGUF / LM Studio / Ollama model sources through the engine:
  - `model-engine generate --model /path/to/model.gguf --preset throughput`
  - `model-engine generate --model lmstudio://gemma-4-e4b --preset capacity`
  - `model-engine generate --model ollama://llama3.2 --preset balanced`
- Auto-benchmark baseline vs engine:
  - `model-engine compare --model meta-llama/Llama-3.2-1B --preset balanced`
  - `model-engine compare --model /path/to/model.gguf --preset throughput`
- Parametric multi-backend benchmark:
  - `model-engine benchmark-matrix --spec config/benchmark_specs/lmstudio_gemma4_default.json`

## Local OpenAI-compatible serving

The product CLI can expose the direct CUDA backend with the same OpenAI-style
surface used by LM Studio configs:

```bash
model-engine serve --model gemma-4-e4b-text-only
```

Default endpoint:

```text
http://127.0.0.1:18082/v1/
```

Generate a matching external-app config:

```bash
model-engine config --model gemma-4-e4b-text-only
```

Model weight files are not downloaded into this repository. Downloads use this
generic cache order:

1. `--cache-dir`, if explicitly provided
2. `MODEL_ENGINE_MODEL_CACHE`
3. `$XDG_CACHE_HOME/model-engine/models`
4. `~/.cache/model-engine/models`

The CLI rejects cache directories inside the project tree.

The default Gemma/LM Studio matrix is intentionally not a single short q8 smoke
test. It preserves the validated optimisation profiles from v010:
`single-q4`, `throughput-q8-p4`, and `unified-q4-p6`.

## Optimisation modes

The CLI exposes multiple selectable presets instead of hard-coding one path:

- `conservative`
- `balanced`
- `throughput`
- `capacity`

Preset definitions live in [config/engine_presets.json](/home/terminal/Documents/projects/git-repo/model-engine/config/engine_presets.json:1).
Benchmark suites live in [config/benchmark_suite.json](/home/terminal/Documents/projects/git-repo/model-engine/config/benchmark_suite.json:1).
The v002 runtime-profile matrix still lives in
[optim_v002_runtime_profiles/profiles/runtime_profiles.tsv](/home/terminal/Documents/projects/git-repo/model-engine/optim_v002_runtime_profiles/profiles/runtime_profiles.tsv:1).

## Reports

`model-engine compare ...` creates:

- `tests/run001/manifest.json`
- `tests/run001/data/summary.csv`
- `tests/run001/data/samples.ndjson`
- `tests/run001/summary.md`
- `tests/run001/viz/dashboard.html`
- `tests/run001/viz/*.vl.json`

The HTML dashboard uses Apache ECharts. The spec files use Vega-Lite so the
results can be imported into more formal reporting or BI workflows without
rewriting the data shape.

Latest local validation:
`python3 -m model_engine benchmark-matrix --spec config/benchmark_specs/lmstudio_gemma4_default.json`
created `tests/run005` with all three reference gates passing.
