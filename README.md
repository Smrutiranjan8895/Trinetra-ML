# Trinetra ML

ONNX Runtime ML inference worker and evaluation suite for the **Trinetra Multi-Biometric Voting System**.

## Capabilities

- **Face Pipeline (`src/trinetra_ml/face/`):** SCRFD (`det_500m.onnx`) 5-point face detection, quality gate, MiniFASNet (`minifasnet_v2.onnx`) + temporal blink/motion liveness, ArcFace (`w600k_mbf.onnx`) 1:1 matching & 1:N duplicate detection. Gracefully falls back to OpenCV Haar / local descriptors when ONNX weights are absent during offline testing.
- **Multi-Camera Re-ID (`src/trinetra_ml/reid/`):** YOLOv8n (`yolov8n.onnx`) person detection, ByteTrack in-camera tracking, OSNet (`osnet_x0_25.onnx`) cross-camera appearance embeddings, zone topology gating, and face-station bounding-box disambiguation (`track_candidate`).
- **Offline Replay (`scripts/replay_videos.py`):** Feed synchronized `.mp4` test videos into the worker for deterministic multi-camera demos.
- **Evaluation Suite (`eval/`):**
  - `eval/eval_biometrics.py` — Face, Fingerprint, Linear Fusion FAR/FRR/EER & Liveness APCER/BPCER
  - `eval/eval_reid.py` — Market-1501 Rank-1 / Rank-5 / mAP & `GlobalTrackAssociator` ID-switch rate
  - `eval/bench_reid.py` — Multi-camera throughput (FPS), p50/p95 latency, and RSS memory benchmark

## Local Quick Start & Tests

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_models.py --models-dir models

# Run unit tests
python -m unittest discover -s tests -v

# Run quantitative benchmarks
python eval/eval_biometrics.py --synthetic
python eval/eval_reid.py --synthetic
python eval/bench_reid.py --cameras 4 --iterations 20 --models-dir models
```

## Cloud GPU / CPU Hosting

- **Google Colab / Kaggle (T4 GPU):** Open `notebooks/trinetra_ml_colab.ipynb` on a T4 GPU runtime, set `VZ_WORKER_WS_URL` (e.g. `wss://api.yourdomain.com/ws/worker`) and `ML_WORKER_SECRET`, and run outbound WebSocket inference without port forwarding.
- **Hugging Face Spaces / Docker (24/7 CPU):** Build `Dockerfile` (starts optional `:7860` `/health` HTTP probe alongside `trinetra_ml.main`).
