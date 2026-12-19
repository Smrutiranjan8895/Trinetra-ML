"""Evaluate Market-1501 Rank-1 / mAP & multi-camera GlobalTrackAssociator ID switches (PRD §15).

Usage:
  python eval/eval_reid.py --synthetic
  python eval/eval_reid.py --dataset-dir ./datasets/Market-1501-v15.09.15 --models-dir ./models --limit 300
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from eval.metrics import compute_rank1_map
from trinetra_ml.face.embedder import l2_normalize
from trinetra_ml.protocol import CameraZone
from trinetra_ml.reid.associator import GlobalTrackAssociator
from trinetra_ml.reid.osnet_embedder import OsnetEmbedder

MARKET_FILE_RE = re.compile(r"^(-?\d+)_c(\d+)s\d+_")


def _synthetic_reid_eval(seed: int = 17) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_pids = 60
    dim = 512

    prototypes = np.stack([l2_normalize(rng.normal(size=dim)) for _ in range(n_pids)], axis=0)

    q_feats, q_pids, q_cams = [], [], []
    g_feats, g_pids, g_cams = [], [], []

    for pid in range(n_pids):
        # 2 query cameras, 4 gallery cameras per PID (512-d unit-sphere sigma ~ 0.025 gives ~0.85 cos sim)
        for cam in (1, 2):
            feat = l2_normalize(prototypes[pid] + rng.normal(0.0, 0.022, size=dim))
            q_feats.append(feat)
            q_pids.append(pid)
            q_cams.append(cam)
        for cam in (1, 2, 3, 4):
            feat = l2_normalize(prototypes[pid] + rng.normal(0.0, 0.025, size=dim))
            g_feats.append(feat)
            g_pids.append(pid)
            g_cams.append(cam)

    metrics = compute_rank1_map(
        np.stack(q_feats, axis=0),
        q_pids,
        q_cams,
        np.stack(g_feats, axis=0),
        g_pids,
        g_cams,
    )

    # Also evaluate multi-camera GlobalTrackAssociator continuity across Entry -> Queue -> Face -> Exit
    associator = GlobalTrackAssociator(
        t_assoc=0.60,
        t_margin=0.05,
        t_gap_max_s=120.0,
        min_crops_for_match=1,
    )
    zone_path: list[tuple[str, CameraZone, float]] = [
        ("cam-entry", "ENTRY", 1.0),
        ("cam-queue", "QUEUE", 8.0),
        ("cam-face", "FACE_STATION", 15.0),
        ("cam-voting", "VOTING_ENTRY", 22.0),
        ("cam-exit", "EXIT", 35.0),
    ]
    id_switches = 0
    total_hops = 0
    for idx in range(20):
        expected_label: str | None = None
        for cam_id, zone, ts in zone_path:
            emb = l2_normalize(prototypes[idx] + rng.normal(0.0, 0.02, size=dim))
            gid, _sim = associator.observe(
                camera_id=cam_id,
                zone=zone,
                local_track_id=idx + 1,
                embedding=emb,
                ts_s=ts + idx * 0.2,
            )
            if expected_label is None:
                expected_label = gid
            else:
                total_hops += 1
                if gid != expected_label:
                    id_switches += 1

    return {
        "mode": "synthetic",
        "reid": metrics.__dict__,
        "cross_camera_associator": {
            "total_hops": total_hops,
            "id_switches": id_switches,
            "id_switch_rate": id_switches / max(1, total_hops),
        },
    }


def _load_market_split(
    folder: Path, embedder: OsnetEmbedder, limit: int
) -> tuple[np.ndarray, list[int], list[int]]:
    feats: list[np.ndarray] = []
    pids: list[int] = []
    cams: list[int] = []

    for img_path in sorted(folder.glob("*.jpg"))[:limit]:
        m = MARKET_FILE_RE.match(img_path.name)
        if not m:
            continue
        pid = int(m.group(1))
        cam = int(m.group(2))
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        feats.append(embedder.embed(bgr))
        pids.append(pid)
        cams.append(cam)

    if not feats:
        raise ValueError(f"No valid Market-1501 images found in {folder}")
    return np.stack(feats, axis=0), pids, cams


def _directory_reid_eval(
    dataset_dir: Path, models_dir: Path, limit: int
) -> dict[str, object]:
    embedder = OsnetEmbedder(models_dir / "osnet_x0_25.onnx")
    qf, qp, qc = _load_market_split(dataset_dir / "query", embedder, limit)
    gf, gp, gc = _load_market_split(dataset_dir / "bounding_box_test", embedder, limit * 3)
    metrics = compute_rank1_map(qf, qp, qc, gf, gp, gc)
    return {
        "mode": "market1501",
        "reid": metrics.__dict__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trinetra Multi-Camera Re-ID Evaluation")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic Market-1501 eval")
    parser.add_argument("--dataset-dir", type=Path, help="Path to Market-1501 root directory")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--limit", type=int, default=200, help="Max query images for Market-1501")
    parser.add_argument("--output-json", type=Path, help="Optional JSON metrics report path")
    args = parser.parse_args()

    if args.dataset_dir is not None:
        report = _directory_reid_eval(args.dataset_dir, args.models_dir, args.limit)
    else:
        report = _synthetic_reid_eval()

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
