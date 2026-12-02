FROM python:3.11-slim-bookworm

# System libraries required by OpenCV / ONNX Runtime and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces requires non-root UID 1000
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    OMP_NUM_THREADS=2 \
    ORT_NUM_THREADS=2 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install CPU-only PyTorch wheels first to avoid pulling multi-GB CUDA packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user backend/ /app/backend/
COPY --chown=user:user frontend/ /app/frontend/
COPY --chown=user:user docs/metrics/ /app/docs/metrics/
COPY --chown=user:user scripts/download_models.py /app/scripts/download_models.py
COPY --chown=user:user REQUIREMENTS.md /app/REQUIREMENTS.md

RUN mkdir -p /app/models/yolov8s_seg_v1 /app/data/snapshots /tmp/Ultralytics && \
    chown -R user:user /app /tmp/Ultralytics

USER user

ARG MODEL_BASE_URL=https://github.com/paliwalkarunya-collab/road-damage-detection/releases/download/v1.0.0
ENV MODEL_BASE_URL=${MODEL_BASE_URL}

# Bake trained weights into image at build time for instant startup
RUN python scripts/download_models.py

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:7860/health || exit 1

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
