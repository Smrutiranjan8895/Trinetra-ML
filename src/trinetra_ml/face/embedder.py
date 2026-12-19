"""ArcFace ONNX 512-d face embedder with 5-point similarity alignment."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from trinetra_ml.onnx_utils import OnnxRunner

logger = logging.getLogger(__name__)

# Standard InsightFace / ArcFace 112x112 destination landmarks.
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face_112(frame_bgr: np.ndarray, landmarks_5pt: np.ndarray) -> np.ndarray:
    """Warp face to canonical 112x112 ArcFace template using 5-point similarity transform."""
    m, _ = cv2.estimateAffinePartial2D(
        landmarks_5pt.astype(np.float32), ARCFACE_DST_112, method=cv2.LMEDS
    )
    if m is None:
        return cv2.resize(frame_bgr, (112, 112))
    return cv2.warpAffine(frame_bgr, m, (112, 112), borderValue=0.0)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = l2_normalize(a)
    nb = l2_normalize(b)
    return float(np.clip(np.dot(na, nb), -1.0, 1.0))


def average_embeddings(vectors: list[np.ndarray]) -> np.ndarray:
    if not vectors:
        raise ValueError("Cannot average empty embedding list")
    stacked = np.stack([l2_normalize(v) for v in vectors], axis=0)
    return l2_normalize(np.mean(stacked, axis=0))


class FaceEmbedder:
    """ArcFace ONNX embedder (with deterministic HOG/DCT fallback only when ONNX is absent)."""

    def __init__(self, arcface_onnx_path: str | Path | None = None, device: str = "cpu") -> None:
        self.runner: OnnxRunner | None = None
        if arcface_onnx_path and Path(arcface_onnx_path).exists():
            self.runner = OnnxRunner(arcface_onnx_path, device=device)
        else:
            logger.warning(
                "ArcFace ONNX weights missing (%s); using deterministic local descriptor fallback.",
                arcface_onnx_path,
            )

    def embed(self, aligned_112_bgr: np.ndarray) -> np.ndarray:
        if self.runner is not None:
            rgb = cv2.cvtColor(aligned_112_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            normed = (rgb - 127.5) / 127.5
            tensor = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
            out = self.runner.run(tensor)[0].reshape(-1)
            return l2_normalize(out)

        # Deterministic 512-d fallback descriptor (multi-band DCT) for test/CI without weights
        gray = cv2.resize(cv2.cvtColor(aligned_112_bgr, cv2.COLOR_BGR2GRAY), (32, 32)).astype(
            np.float32
        )
        dct = cv2.dct(gray)
        feat = dct[:23, :23].reshape(-1)[:512]
        if feat.shape[0] < 512:
            feat = np.pad(feat, (0, 512 - feat.shape[0]))
        return l2_normalize(feat)
