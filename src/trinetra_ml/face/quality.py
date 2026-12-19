"""Face quality gate and temporal motion/blink check per TRD §9.2."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceQualityReport:
    passed: bool
    score: float
    face_size_px: float
    blur_laplacian: float
    brightness: float
    pose_asymmetry: float
    reason: str


def assess_face_quality(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    landmarks_5pt: np.ndarray | None = None,
    min_size_px: float = 80.0,
    min_blur: float = 40.0,
    max_asymmetry: float = 0.45,
) -> FaceQualityReport:
    """Evaluate face size, sharpness, illumination, and frontal pose symmetry."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    ix1 = max(0, int(x1))
    iy1 = max(0, int(y1))
    ix2 = min(w, int(x2))
    iy2 = min(h, int(y2))

    bw = max(0.0, float(ix2 - ix1))
    bh = max(0.0, float(iy2 - iy1))
    face_size = min(bw, bh)

    if face_size < min_size_px or bw <= 4 or bh <= 4:
        return FaceQualityReport(
            passed=False,
            score=0.0,
            face_size_px=face_size,
            blur_laplacian=0.0,
            brightness=0.0,
            pose_asymmetry=1.0,
            reason=f"Face too small ({face_size:.0f}px < {min_size_px:.0f}px)",
        )

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    if blur < min_blur:
        return FaceQualityReport(
            passed=False,
            score=max(0.1, min(0.45, blur / min_blur * 0.45)),
            face_size_px=face_size,
            blur_laplacian=blur,
            brightness=brightness,
            pose_asymmetry=0.0,
            reason=f"Face too blurry (laplacian={blur:.1f} < {min_blur:.1f})",
        )

    if brightness < 35.0 or brightness > 235.0:
        return FaceQualityReport(
            passed=False,
            score=0.3,
            face_size_px=face_size,
            blur_laplacian=blur,
            brightness=brightness,
            pose_asymmetry=0.0,
            reason=f"Poor lighting (mean={brightness:.1f})",
        )

    pose_asym = 0.0
    if landmarks_5pt is not None and landmarks_5pt.shape == (5, 2):
        # Measure horizontal nose offset relative to eye midpoint.
        left_eye, right_eye, nose = landmarks_5pt[0], landmarks_5pt[1], landmarks_5pt[2]
        eye_dist = float(np.linalg.norm(right_eye - left_eye))
        if eye_dist > 1e-3:
            eye_mid_x = 0.5 * (left_eye[0] + right_eye[0])
            pose_asym = float(abs(nose[0] - eye_mid_x) / eye_dist)
            if pose_asym > max_asymmetry:
                return FaceQualityReport(
                    passed=False,
                    score=0.4,
                    face_size_px=face_size,
                    blur_laplacian=blur,
                    brightness=brightness,
                    pose_asymmetry=pose_asym,
                    reason=f"Non-frontal pose (asymmetry={pose_asym:.2f})",
                )

    size_score = min(1.0, face_size / 180.0)
    blur_score = min(1.0, blur / 180.0)
    pose_score = max(0.0, 1.0 - pose_asym)
    total_score = float(np.clip(0.35 * size_score + 0.40 * blur_score + 0.25 * pose_score, 0.0, 1.0))

    return FaceQualityReport(
        passed=True,
        score=total_score,
        face_size_px=face_size,
        blur_laplacian=blur,
        brightness=brightness,
        pose_asymmetry=pose_asym,
        reason="Quality OK",
    )


def measure_temporal_liveness_motion(
    crops_bgr: list[np.ndarray],
    min_mad_threshold: float = 1.6,
) -> tuple[bool, float]:
    """
    Check subtle frame-to-frame facial micro-motion / blink intensity variance across frames.
    Static printed or phone-held photos exhibit near-zero pixel delta once aligned, or
    uniform global shift; a live person exhibits localized eye/mouth micro-motion.
    """
    if len(crops_bgr) < 2:
        return True, 0.0  # Single frame cannot test motion; defer to MiniFASNet.

    resized = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (96, 96)) for c in crops_bgr]
    # Focus on upper-middle face (eye/brow band) where blink & natural micro-expressions occur.
    diffs: list[float] = []
    for i in range(1, len(resized)):
        eye_prev = resized[i - 1][20:56, 16:80].astype(np.float32)
        eye_curr = resized[i][20:56, 16:80].astype(np.float32)
        diffs.append(float(np.mean(np.abs(eye_curr - eye_prev))))

    mean_diff = float(np.mean(diffs))
    return mean_diff >= min_mad_threshold, mean_diff
