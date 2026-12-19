"""Benchmark multi-camera Re-ID & Face inference latency/FPS on CPU or GPU (PRD §15).

Usage:
  python eval/bench_reid.py --cameras 4 --iterations 25 --models-dir ./models
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from trinetra_ml.evidence.evidence_store import EvidenceStore
from trinetra_ml.reid.associator import GlobalTrackAssociator
from trinetra_ml.reid.osnet_embedder import OsnetEmbedder
from trinetra_ml.reid.person_detector import PersonDetector
from trinetra_ml.reid.pipeline import ReidPipeline


def _rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-untyped]

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Trinetra ReidPipeline FPS and latency")
    parser.add_argument("--cameras", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    detector = PersonDetector(args.models_dir / "yolov8n.onnx")
    embedder = OsnetEmbedder(args.models_dir / "osnet_x0_25.onnx")
    associator = GlobalTrackAssociator()
    pipeline = ReidPipeline(
        detector=detector,
        embedder=embedder,
        associator=associator,
        evidence=EvidenceStore(max_items=64),
    )

    rng = np.random.default_rng(11)
    # Synthetic 640x480 camera frames with a bright person-shaped rectangle
    frames = []
    for c in range(args.cameras):
        img = rng.integers(30, 80, size=(480, 640, 3), dtype=np.uint8)
        x0 = 180 + (c * 25) % 120
        img[80:380, x0 : x0 + 90] = (180, 140, 120)
        frames.append((f"cam-{c+1}", img))

    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    for step in range(args.iterations):
        for cam_id, img in frames:
            t0 = time.perf_counter()
            pipeline.process_frame(
                camera_id=cam_id,
                zone="QUEUE",
                frame_bgr=img,
                ts_s=step * 0.25,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_start

    arr = np.asarray(latencies_ms, dtype=np.float64)
    report = {
        "cameras": args.cameras,
        "iterations": args.iterations,
        "total_frames": len(latencies_ms),
        "total_seconds": round(total_s, 3),
        "aggregate_fps": round(len(latencies_ms) / max(total_s, 1e-6), 2),
        "latency_ms": {
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
        },
        "rss_mb": _rss_mb(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
