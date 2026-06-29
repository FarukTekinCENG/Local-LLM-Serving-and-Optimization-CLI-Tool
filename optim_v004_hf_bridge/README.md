# SlimServe v004 HF Bridge

This freeze turns the native C++ core into a real adapter surface.

## What v004 Adds

- Shared-library C API over the native engine core.
- Python `ctypes` bridge with no external binding dependency.
- A HuggingFace session bridge that delegates session metadata and compaction
  decisions to the native library.
- Active-index export so a backend can physically compact real KV tensors after
  the native core decides to compact.

## Why This Matters

Up to v003, the engine core existed in C++ but adapters still had no stable way
to call it. v004 closes that gap. The bridge is intentionally narrow:

- backend executes the model,
- native core owns session metadata,
- backend asks the core for next position / compaction decision,
- backend compacts its own KV storage using returned active indices.

That split is stable across HuggingFace today and llama.cpp/GGUF later.

## Smoke Test

```bash
python3 optim_v004_hf_bridge/tests/smoke.py
```

## Bridge Surface

- `slimserve_default_config`
- `slimserve_session_create`
- `slimserve_session_append_token`
- `slimserve_session_maybe_compact`
- `slimserve_session_collect_active_indices`
- `slimserve_session_summary`

## HF Integration Path

`slimbridge.hf_adapter.HFSessionBridge` is the first integration layer. It does
not run inference itself. It supplies:

- the absolute next decode position,
- compaction events,
- active indices to apply against `past_key_values`.

The next engine milestone is to wire this bridge into the existing
HuggingFace-based `optim_v001` loop so the Python wrapper stops owning policy.
