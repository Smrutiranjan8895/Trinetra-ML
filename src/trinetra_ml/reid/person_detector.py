"""YOLOv8n ONNX person detector with OpenCV HOG fallback when weights are absent."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trinetra_ml.face.detector import _nms
from trinetra_ml.onnx_utils import OnnxRunner

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersonDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float


class PersonDetector:
    """Detects persons (COCO class 0) using YOLOv8n ONNX or OpenCV HOG fallback."""

    def __init__(
        self,
        yolo_onnx_path: str | Path | None = None,
        device: str = "cpu",
        input_size: int = 640,
        conf_thresh: float = 0.40,
    ) -> None:
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.runner: OnnxRunner | None = None
        self._hog: cv2.HOGDescriptor | None = None

        if yolo_onnx_path and Path(yolo_onnx_path).exists():
            self.runner = OnnxRunner(yolo_onnx_path, device=device)
        else:
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            logger.warning(
                "YOLOv8n ONNX weights missing (%s); using OpenCV HOG person fallback.",
                yolo_onnx_path,
            )

    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        if self.runner is not None:
            return self._detect_yolov8(frame_bgr)
        return self._detect_hog(frame_bgr)

    def _detect_hog(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        assert self._hog is not None
        h, w = frame_bgr.shape[:2]
        if w < 64 or h < 128:
            return []
        rects, weights = self._hog.detectMultiScale(
            frame_bgr, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        dets: list[PersonDetection] = []
        for (x, y, bw, bh), weight in zip(rects, weights):
            score = float(np.clip(weight, 0.0, 1.0))
            if score >= 0.2:
                dets.append(
                    PersonDetection(bbox=(float(x), float(y), float(x + bw), float(y + bh)), score=score)
                )
        return dets

    def _detect_yolov8(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        assert self.runner is not None
        orig_h, orig_w = frame_bgr.shape[:2]
        s = self.input_size
        scale = min(s / orig_w, s / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        pad_x = (s - new_w) // 2
        pad_y = (s - new_h) // 2

        resized = cv2.resize(frame_bgr, (new_w, new_h))
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        out = self.runner.run(tensor)[0]

        # Standard YOLOv8 ONNX output shape is (1, 84, 8400); transpose to (8400, 84)
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T

        # Class 0 = person in COCO (index 4 in [cx, cy, w, h, cls0, ...])
        person_scores = out[:, 4]
        mask = person_scores >= self.conf_thresh
        if not np.any(mask):
            return []

        filtered = out[mask]
        scores = person_scores[mask]
        cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        boxes = np.stack(
            [
                np.clip(x1, 0, orig_w),
                np.clip(y1, 0, orig_h),
                np.clip(x2, 0, orig_w),
                np.clip(y2, 0, orig_h),
            ],
            axis=-1,
        )
        keep = _nms(boxes, scores, iou_thresh=0.45)
        return [
            PersonDetection(
                bbox=(float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3])),
                score=float(scores[i]),
            )
            for i in keep
        ]
