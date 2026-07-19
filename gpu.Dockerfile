# GPU Dockerfile — Evangelion English Exploration
# LoRA fine-tuning service with CUDA support
# Build: docker build -f gpu.Dockerfile -t eva-gpu-trainer .
#
# Requires nvidia-container-runtime:
#   docker run --gpus all eva-gpu-trainer ...

FROM nvidia/cuda:12.4-runtime-ubuntu22.04

# Python 3.11 (stable with all ML libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /app

# Install PyTorch with CUDA 12.4 support
RUN pip install --no-cache-dir \
    torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

# Install training dependencies only (not full app deps)
RUN pip install --no-cache-dir \
    transformers==4.47.1 \
    peft==0.14.0 \
    trl==0.12.2 \
    datasets==3.1.0 \
    bitsandbytes==0.44.1 \
    accelerate==1.2.1 \
    scikit-learn==1.6.0 \
    sentencepiece==0.2.0 \
    protobuf==5.29.1

# Copy only training code
COPY training/ ./training/
COPY data/ ./data/

# Shared volumes for model output
VOLUME ["/app/data/models", "/app/data/training"]

ENTRYPOINT ["python3", "training/train_lora.py"]
CMD ["--help"]
