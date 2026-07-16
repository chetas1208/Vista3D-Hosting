# CUDA 12.1 runtime base (matches the cu121 PyTorch wheels). Works with the
# RTX 3090 (Ampere) on hosts with a recent NVIDIA driver + nvidia-container-toolkit.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3-pip git ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# PyTorch (CUDA 12.1) first, then the rest of the deps.
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r /app/backend/requirements.txt

COPY backend /app/backend

# Storage + model bundle are mounted at runtime (see docker-compose.yml).
ENV STORAGE_ROOT=/data/vista3d-api \
    MODEL_ROOT=/models/vista3d \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000

EXPOSE 8000

# Default command runs the API; workers override `command` in compose.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
