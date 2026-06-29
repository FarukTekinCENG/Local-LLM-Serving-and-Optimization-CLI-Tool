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
except ImportError:
    print('llama-cpp-python not installed. Run install.sh to setup.')
"
echo "GGUF Test finished!"
