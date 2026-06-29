# SlimServe v003 C++ Core

This freeze moves the engine core out of the Python wrapper and into a native
C++ library. The intent is not another benchmark harness. The intent is to own
the engine logic that later adapters will call.

## What v003 Adds

- Session-local KV metadata in C++.
- Absolute RoPE position tracking via `absolute_position_cursor`.
- Physical compaction of session metadata while preserving original positions.
- O(n) dead-token selection and compaction trigger logic.
- KV memory estimation using model shape assumptions.
- Resident-capacity estimation from KV footprint.
- Round-robin multi-session decode simulation.
- A CLI that emits a machine-readable JSON report.

## Why This Matters

v001 proved the algorithmic direction in a HuggingFace wrapper.
v003 turns the core into native code so the same policy can later drive:

- a HuggingFace adapter,
- a llama.cpp / GGUF adapter,
- a custom C++ inference backend.

This is the right split for the project goal: the engine belongs to us, backend
adapters are integration layers around it.

## Build And Smoke Test

```bash
./optim_v003_cpp_core/tests/smoke.sh
```

## Example

```bash
./optim_v003_cpp_core/build/slimserve_core_cli \
  --sessions 4 \
  --prompt-len 16384 \
  --decode-steps 64 \
  --vram-budget-mib 4096
```

The report includes:

- aggregate KV memory estimate,
- per-session compaction summary,
- average active ratio,
- estimated resident-session capacity.

## Next Step

The next engine milestone should be a real backend adapter:

1. HuggingFace adapter that delegates compaction decisions to this C++ core.
2. llama.cpp / GGUF adapter that uses the same session policy and scheduler.
