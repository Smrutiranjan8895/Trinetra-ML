"""MiniFASNet ONNX anti-spoofing + temporal micro-motion liveness check."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trinetra_ml.face.quality import measure_temporal_liveness_motion
from trinetra_ml.onnx_utils import OnnxRunner
from trinetra_ml.protocol import LivenessStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LivenessResult:
    status: LivenessStatus
    spoof_score: float  # Probability of live (0..1)
    motion_delta: float
    reason: str


def _crop_with_scale(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    scale: float = 2.7,
    out_size: int = 80,
) -> np.ndarray:
    src_h, src_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw * 0.5
    cy = y1 + bh * 0.5
    s = min(scale, (src_w - 1) / max(1.0, bw), (src_h - 1) / max(1.0, bh))
    new_w = bw * s
    new_h = bh * s
    nx1 = max(0, int(cx - new_w * 0.5))
    ny1 = max(0, int(cy - new_h * 0.5))
    nx2 = min(src_w, int(cx + new_w * 0.5))
    ny2 = min(src_h, int(cy + new_h * 0.5))
    crop = frame_bgr[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (out_size, out_size))


class FaceLivenessChecker:
    """MiniFASNet ONNX passive anti-spoof + temporal motion/blink check."""

    def __init__(
        self,
        minifasnet_onnx_path: str | Path | None = None,
        device: str = "cpu",
        live_thresh: float = 0.55,
    ) -> None:
        self.live_thresh = live_thresh
        self.runner: OnnxRunner | None = None
        if minifasnet_onnx_path and Path(minifasnet_onnx_path).exists():
            self.runner = OnnxRunner(minifasnet_onnx_path, device=device)
        else:
            logger.warning(
                "MiniFASNet ONNX weights missing (%s); using texture + motion liveness fallback.",
                minifasnet_onnx_path,
            )

    def check(
        self,
        frames_bgr: list[np.ndarray],
        bboxes: list[tuple[float, float, float, float]],
    ) -> LivenessResult:
        if not frames_bgr or not bboxes:
            return LivenessResult(status="fail", spoof_score=0.0, motion_delta=0.0, reason="No frames")

        last_frame = frames_bgr[-1]
        last_bbox = bboxes[-1]
        crops = [
            frame[
                max(0, int(b[1])) : min(frame.shape[0], int(b[3])),
                max(0, int(b[0])) : min(frame.shape[1], int(b[2])),
            ]
            for frame, b in zip(frames_bgr, bboxes)
            if b[2] > b[0] and b[3] > b[1]
        ]

        motion_ok, motion_delta = measure_temporal_liveness_motion(crops)

        if self.runner is not None:
            patch = _crop_with_scale(last_frame, last_bbox, scale=2.7, out_size=80)
            tensor = np.transpose(patch.astype(np.float32), (2, 0, 1))[None, ...]
            logits = self.runner.run(tensor)[0].reshape(-1)
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            # Silent-Face-Anti-Spoofing class 1 = real face
            live_prob = float(probs[1]) if probs.shape[0] > 1 else float(probs[0])
            if live_prob < self.live_thresh:
                return LivenessResult(
                    status="fail",
                    spoof_score=live_prob,
                    motion_delta=motion_delta,
                    reason=f"Anti-spoof rejected (p_live={live_prob:.2f})",
                )
            if len(crops) >= 2 and not motion_ok:
                return LivenessResult(
                    status="uncertain",
                    spoof_score=live_prob,
                    motion_delta=motion_delta,
                    reason="Minimal micro-motion detected; retry or blink",
                )
            return LivenessResult(
                status="pass",
                spoof_score=live_prob,
                motion_delta=motion_delta,
                reason="Liveness verified (MiniFASNet + motion)",
            )

        # Fallback heuristic when MiniFASNet ONNX is not downloaded:
        # Checks high-frequency screen moire / flat photo sharpness + temporal micro-motion.
        x1, y1, x2, y2 = (int(v) for v in last_bbox)
        face_crop = last_frame[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Phone screens often exhibit abnormally flat or grid-spiked edge distributions
        heuristic_score = float(np.clip(lap_var / 150.0, 0.0, 1.0))

        if len(crops) >= 2 and not motion_ok:
            return LivenessResult(
                status="fail",
                spoof_score=heuristic_score * 0.4,
                motion_delta=motion_delta,
                reason=f"Static presentation detected (delta={motion_delta:.2f})",
            )
        if lap_var < 25.0:
            return LivenessResult(
                status="fail",
                spoof_score=heuristic_score,
                motion_delta=motion_delta,
                reason="Low facial texture detail",
            )
        return LivenessResult(
            status="pass",
            spoof_score=max(0.65, heuristic_score),
            motion_delta=motion_delta,
            reason="Liveness passed (heuristic fallback)",
        )
