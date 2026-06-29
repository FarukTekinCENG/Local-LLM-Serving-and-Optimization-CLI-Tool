#!/usr/bin/env bash
# SlimServe Model Engine Installation Script
# GPU Only assumption as requested by the user

set -e

echo "=== SlimServe Engine Installation (GPU Focus) ==="

# Detect and activate virtual environment
if [ -f "../venv/bin/activate" ]; then
    echo "[INFO] Activating parent venv..."
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    echo "[INFO] Activating local venv..."
    source ./venv/bin/activate
else
    echo "[INFO] Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
fi

# Check if CUDA is actually usable. Command existence is not enough.
if command -v nvidia-smi &> /dev/null && nvidia-smi >/dev/null 2>&1; then
    echo "[INFO] NVIDIA GPU is accessible via nvidia-smi."
else
    echo "[ERROR] GPU-only install requires working nvidia-smi and visible /dev/nvidia* devices." >&2
    exit 2
fi

# Upgrade pip and base dependencies
python3 -m pip install --upgrade pip setuptools wheel

# Install the minimum GGUF/GPU path first. HF/PyTorch is intentionally separate:
# Python 3.14 CUDA wheels are large and not needed for the first LM Studio/GGUF comparison.
echo "[INFO] Installing llama-cpp-python with CUDA offload support..."
export CMAKE_ARGS="-DGGML_CUDA=on -DLLAMA_CUDA=on"
export FORCE_CMAKE=1
python3 -m pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir

python3 - <<'PY'
import llama_cpp
supports = bool(llama_cpp.llama_cpp.llama_supports_gpu_offload())
print(f"[INFO] llama-cpp-python gpu_offload={supports}")
if not supports:
    raise SystemExit("[ERROR] llama-cpp-python build does not support GPU offload")
PY

echo "[INFO] Installing lightweight runtime dependencies..."
python3 -m pip install fastapi uvicorn pydantic jinja2

echo "[INFO] Compiling C++ core if CMakeLists.txt exists in local workspaces..."
# Check if CMake is available to build core
if command -v cmake &> /dev/null; then
    # Compile the C++ core under optim_v003 or optim_v004 if directory exists
    for dir in ../optim_v003_cpp_core ../optim_v004_backend_bridge ../optim_v004_hf_bridge; do
        if [ -d "$dir/cpp" ]; then
            echo "[INFO] Building C++ core in $dir/cpp..."
            mkdir -p "$dir/cpp/build"
            cd "$dir/cpp/build"
            cmake .. -DCMAKE_BUILD_TYPE=Release
            make -j$(nproc)
            cd - > /dev/null
        fi
    done
fi

echo "=== SlimServe Installation Complete ==="
