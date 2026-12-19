"""OSNet ONNX person appearance embedder and crop quality gate."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from trinetra_ml.face.embedder import l2_normalize
from trinetra_ml.onnx_utils import OnnxRunner

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def assess_person_crop_quality(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    min_height_px: int = 96,
) -> tuple[bool, float, str]:
    """Ensure person crop is tall enough, proportioned like a body, and not empty/blurry."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))

    cw = x2 - x1
    ch = y2 - y1
    if ch < min_height_px or cw < 24:
        return False, 0.0, f"Crop too small ({cw}x{ch})"

    aspect = cw / max(1.0, float(ch))
    if aspect < 0.12 or aspect > 1.35:
        return False, 0.1, f"Implausible person aspect ({aspect:.2f})"

    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur < 15.0:
        return False, 0.2, f"Blurry person crop ({blur:.1f})"

    size_score = min(1.0, ch / 240.0)
    sharp_score = min(1.0, blur / 120.0)
    quality = float(np.clip(0.55 * size_score + 0.45 * sharp_score, 0.0, 1.0))
    return True, quality, "OK"


class OsnetEmbedder:
    """Extracts 512-d appearance embeddings via OSNet ONNX (or HSV-stripe fallback)."""

    def __init__(self, osnet_onnx_path: str | Path | None = None, device: str = "cpu") -> None:
        self.runner: OnnxRunner | None = None
        if osnet_onnx_path and Path(osnet_onnx_path).exists():
            self.runner = OnnxRunner(osnet_onnx_path, device=device)
        else:
            logger.warning(
                "OSNet ONNX weights missing (%s); using multi-zone HSV appearance fallback.",
                osnet_onnx_path,
            )

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        if crop_bgr.size == 0:
            return np.zeros(512, dtype=np.float32)

        if self.runner is not None:
            resized = cv2.resize(crop_bgr, (128, 256))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            normed = (rgb - IMAGENET_MEAN) / IMAGENET_STD
            tensor = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
            out = self.runner.run(tensor)[0].reshape(-1)
            return l2_normalize(out)

        # Deterministic 512-d horizontal-stripe HSV histogram fallback (upper/torso/lower clothing)
        resized = cv2.resize(crop_bgr, (64, 128))
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        parts = np.array_split(hsv, 4, axis=0)
        hists: list[np.ndarray] = []
        for p in parts:
            hist = cv2.calcHist([p], [0, 1], None, [16, 8], [0, 180, 0, 256]).reshape(-1)
            hists.append(hist.astype(np.float32))
        feat = np.concatenate(hists, axis=0)  # 4 * 128 = 512
        return l2_normalize(feat)
