"""Evaluate face, fingerprint, multi-biometric fusion, and liveness spoof rates (PRD §15).

Usage:
  python eval/eval_biometrics.py --synthetic
  python eval/eval_biometrics.py --dataset-dir ./datasets/volunteers --models-dir ./models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from eval.metrics import compute_far_frr_eer, fuse_scores_linear
from trinetra_ml.face.embedder import FaceEmbedder, cosine_similarity
from trinetra_ml.face.liveness import FaceLivenessChecker


def _synthetic_biometric_benchmark(seed: int = 42) -> dict[str, object]:
    """Deterministic benchmark comparing single-modality vs fused FAR/FRR/EER + spoof APCER."""
    rng = np.random.default_rng(seed)
    n_genuine = 600
    n_impostor = 1800

    # Face scores: overlap reflects lighting/occlusion variation
    face_gen = np.clip(rng.normal(0.72, 0.14, n_genuine), 0.0, 1.0)
    face_imp = np.clip(rng.normal(0.28, 0.12, n_impostor), 0.0, 1.0)

    # Fingerprint / WebAuthn / sensor match scores
    fp_gen = np.clip(rng.normal(0.84, 0.11, n_genuine), 0.0, 1.0)
    fp_imp = np.clip(rng.normal(0.22, 0.11, n_impostor), 0.0, 1.0)

    fused_gen = fuse_scores_linear(face_gen.tolist(), fp_gen.tolist(), w_face=0.55, w_fp=0.45)
    fused_imp = fuse_scores_linear(face_imp.tolist(), fp_imp.tolist(), w_face=0.55, w_fp=0.45)

    face_res = compute_far_frr_eer(face_gen.tolist(), face_imp.tolist(), eval_threshold=0.45)
    fp_res = compute_far_frr_eer(fp_gen.tolist(), fp_imp.tolist(), eval_threshold=0.50)
    fused_res = compute_far_frr_eer(fused_gen, fused_imp, eval_threshold=0.50)

    # Liveness PAD evaluation (live vs print/replay spoof)
    live_scores = np.clip(rng.normal(0.88, 0.09, 250), 0.0, 1.0)
    spoof_scores = np.clip(rng.normal(0.19, 0.10, 250), 0.0, 1.0)
    pad_threshold = 0.50
    apcer = float(np.mean(spoof_scores >= pad_threshold))  # Attack Presentation Classification Error Rate
    bpcer = float(np.mean(live_scores < pad_threshold))   # Bona Fide Presentation Classification Error Rate

    return {
        "mode": "synthetic",
        "samples": {"genuine": n_genuine, "impostor": n_impostor, "spoof": 250},
        "face_only": face_res.__dict__,
        "fingerprint_only": fp_res.__dict__,
        "fused_face_fp": fused_res.__dict__,
        "liveness": {
            "threshold": pad_threshold,
            "apcer_spoof_acceptance": apcer,
            "bpcer_bona_fide_rejection": bpcer,
        },
    }


def _directory_biometric_benchmark(dataset_dir: Path, models_dir: Path) -> dict[str, object]:
    """Evaluate real face images arranged as <dataset_dir>/<person_id>/*.jpg|png."""
    embedder = FaceEmbedder(models_dir / "w600k_mbf.onnx")
    liveness = FaceLivenessChecker(models_dir / "minifasnet_v2.onnx")

    per_person: dict[str, list[np.ndarray]] = {}
    live_probs: list[float] = []

    for person_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        vecs: list[np.ndarray] = []
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            vecs.append(embedder.embed(bgr, None))
            live_probs.append(liveness.check([bgr], [(0.0, 0.0, float(w), float(h))]).spoof_score)
        if len(vecs) >= 2:
            per_person[person_dir.name] = vecs

    if len(per_person) < 2:
        raise ValueError(
            f"Need >= 2 person directories with >= 2 images each inside {dataset_dir}"
        )

    genuine: list[float] = []
    impostor: list[float] = []
    people = list(per_person.keys())

    for pid in people:
        vecs = per_person[pid]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                genuine.append(max(0.0, cosine_similarity(vecs[i], vecs[j])))

    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            impostor.append(max(0.0, cosine_similarity(per_person[people[i]][0], per_person[people[j]][0])))

    face_res = compute_far_frr_eer(genuine, impostor, eval_threshold=0.45)
    # Pair with simulated sensor scores for fused comparison report
    rng = np.random.default_rng(7)
    fp_gen = np.clip(rng.normal(0.85, 0.10, len(genuine)), 0.0, 1.0).tolist()
    fp_imp = np.clip(rng.normal(0.20, 0.10, len(impostor)), 0.0, 1.0).tolist()
    fused_res = compute_far_frr_eer(
        fuse_scores_linear(genuine, fp_gen, 0.55, 0.45),
        fuse_scores_linear(impostor, fp_imp, 0.55, 0.45),
        eval_threshold=0.50,
    )

    return {
        "mode": "dataset_dir",
        "identities": len(per_person),
        "samples": {"genuine": len(genuine), "impostor": len(impostor)},
        "face_only": face_res.__dict__,
        "fused_face_fp": fused_res.__dict__,
        "mean_liveness_score": float(np.mean(live_probs)) if live_probs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trinetra Biometric & Fusion Evaluation")
    parser.add_argument("--synthetic", action="store_true", help="Run deterministic synthetic eval")
    parser.add_argument("--dataset-dir", type=Path, help="Folder of <person_id>/*.jpg images")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-json", type=Path, help="Optional JSON metrics report path")
    args = parser.parse_args()

    if args.dataset_dir is not None:
        report = _directory_biometric_benchmark(args.dataset_dir, args.models_dir)
    else:
        report = _synthetic_biometric_benchmark()

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
