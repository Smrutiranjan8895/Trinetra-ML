# Trinetra ML Inference Worker (Hugging Face Spaces Docker / Oracle Cloud CPU / Generic Container)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENABLE_HEALTH_SERVER=1 \
    PORT=7860 \
    ML_DEVICE=cpu \
    TRINETRA_MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY contracts ./contracts
COPY eval ./eval

RUN pip install --no-cache-dir -e . && mkdir -p /app/models

# Download ONNX models at container build time if URLs exist (gracefully continues with fallbacks if offline)
RUN python scripts/download_models.py --models-dir /app/models || true

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health')"

CMD ["python", "-m", "trinetra_ml.main"]
