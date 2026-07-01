# optim_v012_gguf_core_cpp

Feature track for the native in-process GGUF C++ backend behind
`--gguf-engine-mode optim_gguf_core_cpp`.

Current status:

- CLI/config routing exists in `optim_v006_model_source`
- production GGUF path remains `optim_gguf_core_python`
- this directory is the isolated build surface for the future native backend

Immediate goal:

- accept an existing GGUF model path
- run the model without the Python-managed `llama-server` process boundary
- keep runtime/profile hyperparameters shared with the production GGUF mode

Initial scaffold:

- `cpp/` contains a minimal CMake target for native probing
- `tests/smoke.sh` builds and runs the probe

This feature track is intentionally separate so native backend work can proceed
without destabilizing the current production path.
