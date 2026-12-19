"""Face detection via SCRFD ONNX with OpenCV Haar fallback when weights are absent."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trinetra_ml.onnx_utils import OnnxRunner

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    landmarks: np.ndarray  # shape (5, 2): left_eye, right_eye, nose, mouth_l, mouth_r

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1])


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _estimate_5pt_from_bbox(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    w = x2 - x1
    h = y2 - y1
    return np.array(
        [
            [x1 + 0.32 * w, y1 + 0.38 * h],
            [x1 + 0.68 * w, y1 + 0.38 * h],
            [x1 + 0.50 * w, y1 + 0.56 * h],
            [x1 + 0.35 * w, y1 + 0.76 * h],
            [x1 + 0.65 * w, y1 + 0.76 * h],
        ],
        dtype=np.float32,
    )


class FaceDetector:
    """SCRFD ONNX detector with graceful Haar fallback when ONNX weights are not yet present."""

    def __init__(
        self,
        scrfd_onnx_path: str | Path | None = None,
        device: str = "cpu",
        input_size: tuple[int, int] = (640, 640),
        conf_thresh: float = 0.5,
    ) -> None:
        self.input_size = input_size
        self.conf_thresh = conf_thresh
        self.runner: OnnxRunner | None = None
        self._haar: cv2.CascadeClassifier | None = None

        if scrfd_onnx_path and Path(scrfd_onnx_path).exists():
            self.runner = OnnxRunner(scrfd_onnx_path, device=device)
        else:
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            self._haar = cv2.CascadeClassifier(cascade_path)
            logger.warning(
                "SCRFD ONNX weights missing (%s); using OpenCV Haar detector fallback.",
                scrfd_onnx_path,
            )

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        if self.runner is not None:
            return self._detect_scrfd(frame_bgr)
        return self._detect_haar(frame_bgr)

    def _detect_haar(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        assert self._haar is not None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
        faces: list[DetectedFace] = []
        for x, y, w, h in rects:
            x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
            faces.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    score=0.90,
                    landmarks=_estimate_5pt_from_bbox(x1, y1, x2, y2),
                )
            )
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces

    def _detect_scrfd(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        assert self.runner is not None
        in_w, in_h = self.input_size
        orig_h, orig_w = frame_bgr.shape[:2]
        im_ratio = float(orig_h) / orig_w
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / orig_h
        resized = cv2.resize(frame_bgr, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outputs = self.runner.run(blob)

        # SCRFD exports 9 outputs (3 strides x [scores, bboxes, kps]) or 6 without kps.
        strides = [8, 16, 32]
        fmc = 3
        has_kps = len(outputs) >= 9
        num_anchors = 2

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for idx, stride in enumerate(strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride if has_kps else None

            feat_h = in_h // stride
            feat_w = in_w // stride
            xv, yv = np.meshgrid(np.arange(feat_w), np.arange(feat_h))
            anchor_centers = np.stack([xv, yv], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape(-1, 2)

            pos = np.where(scores >= self.conf_thresh)[0]
            if len(pos) == 0:
                continue

            ac = anchor_centers[pos]
            bp = bbox_preds[pos]
            x1 = ac[:, 0] - bp[:, 0]
            y1 = ac[:, 1] - bp[:, 1]
            x2 = ac[:, 0] + bp[:, 2]
            y2 = ac[:, 1] + bp[:, 3]
            bboxes_list.append(np.stack([x1, y1, x2, y2], axis=-1) / det_scale)
            scores_list.append(scores[pos])

            if kps_preds is not None:
                kp = kps_preds[pos].reshape(-1, 5, 2)
                kp = (kp + ac[:, None, :]) / det_scale
                kps_list.append(kp)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_kps = np.concatenate(kps_list, axis=0) if kps_list else None

        keep = _nms(all_boxes, all_scores, iou_thresh=0.4)
        faces: list[DetectedFace] = []
        for idx in keep:
            x1, y1, x2, y2 = (float(v) for v in all_boxes[idx])
            lm = (
                all_kps[idx].astype(np.float32)
                if all_kps is not None
                else _estimate_5pt_from_bbox(x1, y1, x2, y2)
            )
            faces.append(DetectedFace(bbox=(x1, y1, x2, y2), score=float(all_scores[idx]), landmarks=lm))
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces
