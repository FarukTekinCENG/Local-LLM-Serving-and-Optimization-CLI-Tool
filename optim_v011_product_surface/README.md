# SlimServe v011 — Product CLI and Auto-Benchmark Surface

## What this version adds

This freeze turns the research-style repository into a directly usable product
surface:

- a single root CLI: `model-engine`
- selectable optimisation presets instead of one hard-coded path
- file-based preset and benchmark-suite definitions under `config/`
- automatic baseline-vs-engine benchmark runs
- normalized report artifacts under `tests/runNNN/`
- professional visual outputs:
  - HTML dashboard via Apache ECharts
  - Vega-Lite specs for downstream BI/report tooling

The default LM Studio matrix preserves the v010 optimisation proof profiles
instead of reducing the project to one short q8 smoke test:
`single-q4`, `throughput-q8-p4`, and `unified-q4-p6`.

## Commands

```bash
python3 -m model_engine inspect
python3 -m model_engine generate --model meta-llama/Llama-3.2-1B --prompt "..."
python3 -m model_engine compare --model /path/to/model.gguf --preset throughput
python3 -m model_engine benchmark-matrix --spec config/benchmark_specs/lmstudio_gemma4_default.json
```

## Design choice

Hyperparameters are intentionally not buried inside Python code. Presets and
benchmark suites are stored as repo files:

- `config/engine_presets.json`
- `config/benchmark_suite.json`
- `optim_v002_runtime_profiles/profiles/runtime_profiles.tsv`

This makes new operating modes, benchmark matrices, and tuning changes
editable without changing the CLI implementation.
