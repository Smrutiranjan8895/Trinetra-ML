# Trinetra ML

ONNX Runtime ML worker for the Trinetra Multi-Biometric Voting System:
- **Face Pipeline:** SCRFD detection, quality gate, MiniFASNet + blink liveness, ArcFace 1:1 & 1:N matching
- **Re-ID Pipeline:** YOLOv8n detection, ByteTrack in-camera tracking, OSNet cross-camera association
- **Eval Suite (`eval/`):** FAR/FRR/EER (LFW, FVC/SOCOFing) and Rank-1/mAP (Market-1501)

## Quick Start (Phase 0)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check .
pytest
```
