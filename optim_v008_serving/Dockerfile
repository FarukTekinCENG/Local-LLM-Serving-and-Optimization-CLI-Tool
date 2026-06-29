FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements or directly install
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir \
    transformers \
    accelerate \
    huggingface_hub \
    bitsandbytes \
    sentencepiece \
    protobuf \
    fastapi \
    uvicorn \
    pydantic \
    jinja2

# Install llama-cpp-python with CUDA support
ENV CMAKE_ARGS="-DLLAMA_CUDA=on"
RUN pip install --no-cache-dir llama-cpp-python

# Copy source code
COPY ./optim_v006_model_source/slimserve /app/slimserve
COPY ./optim_v008_serving/server.py /app/server.py

EXPOSE 8000

ENTRYPOINT ["python3", "server.py"]
