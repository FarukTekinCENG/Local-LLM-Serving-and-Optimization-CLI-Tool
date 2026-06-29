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

# Check if CUDA is available via nvidia-smi
if command -v nvidia-smi &> /dev/null; then
    echo "[INFO] NVIDIA GPU detected via nvidia-smi."
else
    echo "[WARNING] nvidia-smi not found. Proceeding with GPU build assumption anyway."
fi

# Upgrade pip and base dependencies
python3 -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA
echo "[INFO] Installing PyTorch, Transformers, and related packages..."
python3 -m pip install torch torchvision torchaudio

# Install HF Transformers and dependencies
python3 -m pip install transformers accelerate huggingface_hub bitsandbytes sentencepiece protobuf fastapi uvicorn pydantic jinja2

# Install llama-cpp-python with CUDA support
echo "[INFO] Installing llama-cpp-python with CUDA offload support..."
export CMAKE_ARGS="-DLLAMA_CUDA=on"
python3 -m pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir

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
