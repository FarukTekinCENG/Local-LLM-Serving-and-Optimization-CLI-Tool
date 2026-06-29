#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

echo "=== Running GGUF/llama-cpp Import & Path Resolution Test ==="
python3 -c "
import sys
from slimserve.adapters.gguf_adapter import resolve_gguf_path
print('gguf_adapter resolve_gguf_path imported successfully')
try:
    import llama_cpp
    print('llama-cpp-python is installed!')
    supports = bool(llama_cpp.llama_cpp.llama_supports_gpu_offload())
    print('gpu_offload:', supports)
    if not supports:
        raise SystemExit('GPU-only smoke failed: llama-cpp-python has no GPU offload support')
except ImportError:
    print('llama-cpp-python not installed. Run install.sh to setup.')
    raise
"
echo "GGUF Test finished!"
