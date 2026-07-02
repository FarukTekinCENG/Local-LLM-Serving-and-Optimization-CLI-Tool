# optim_v012_gguf_core_cpp

Feature track for the native GGUF C++ worker behind
`--gguf-engine-mode optim_gguf_core_cpp`.

Current status:

- CLI/config routing exists in `optim_v006_model_source`
- `gguf_core_cpp_worker` loads GGUF models with the `llama.cpp` C API
- Python talks to the worker over a small stdin/stdout protocol
- OpenAI-compatible serving still belongs to `optim_gguf_core_python`

Immediate goal:

- accept an existing GGUF model path
- run the model without the Python-managed `llama-server` process boundary
- keep runtime/profile hyperparameters shared with the production GGUF mode

The worker is a resident C++ process. Python starts it, sends generation
requests over stdin/stdout and receives generated text plus token counts. GGUF
model execution itself stays in C++.

Build outputs:

- `gguf_core_cpp_probe`: build probe
- `gguf_core_cpp_worker`: native GGUF model worker

This feature track is intentionally separate so native backend work can proceed
without destabilizing the current production path.
