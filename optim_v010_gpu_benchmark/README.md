# SlimServe v010 GPU Benchmark

This freeze is the repeatable GPU-only comparison harness.

It does not call the LM Studio API. It uses the SlimServe `Engine` API with the
`llama_server` backend, which starts the local CUDA `llama-server` binary as a
backend process.

## What It Measures

- Native engine smoke tests.
- GPU-only gate: `nvidia-smi` and CUDA `llama-server` probe.
- Single-session decode speed.
- Parallel aggregate decode speed through SlimServe `Engine.generate`.
- Comparison against measured LM Studio references.

## Run

```bash
PYTHONPATH=optim_v006_model_source ./venv/bin/python \
  optim_v010_gpu_benchmark/run_all.py
```

The report is written under:

```text
optim_v010_gpu_benchmark/reports/
```
