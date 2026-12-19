"""ByteTrack-style two-stage IoU in-camera tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trinetra_ml.reid.person_detector import PersonDetection


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


@dataclass
class LocalTrack:
    local_track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    hits: int = 1
    lost_frames: int = 0


class ByteTracker:
    """Two-stage association tracker (high-score then low-score detections) per camera."""

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.20,
        iou_thresh: float = 0.25,
        max_lost: int = 25,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self._next_id = 1
        self._tracks: list[LocalTrack] = []

    def update(self, detections: list[PersonDetection]) -> list[LocalTrack]:
        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        unmatched_tracks = list(range(len(self._tracks)))
        matched_tracks: set[int] = set()

        # Stage 1: match high-confidence detections to existing tracks
        unmatched_high: list[PersonDetection] = []
        for det in high_dets:
            best_idx = -1
            best_iou = self.iou_thresh
            for idx in unmatched_tracks:
                if idx in matched_tracks:
                    continue
                score = _iou(self._tracks[idx].bbox, det.bbox)
                if score >= best_iou:
                    best_iou = score
                    best_idx = idx
            if best_idx >= 0:
                t = self._tracks[best_idx]
                t.bbox = det.bbox
                t.score = det.score
                t.hits += 1
                t.lost_frames = 0
                matched_tracks.add(best_idx)
            else:
                unmatched_high.append(det)

        # Stage 2: match low-confidence detections to remaining tracks (handles brief occlusion)
        for det in low_dets:
            best_idx = -1
            best_iou = 0.15
            for idx in unmatched_tracks:
                if idx in matched_tracks:
                    continue
                score = _iou(self._tracks[idx].bbox, det.bbox)
                if score >= best_iou:
                    best_iou = score
                    best_idx = idx
            if best_idx >= 0:
                t = self._tracks[best_idx]
                t.bbox = det.bbox
                t.score = det.score
                t.hits += 1
                t.lost_frames = 0
                matched_tracks.add(best_idx)

        # Increment lost counter on unmatched tracks
        for idx in unmatched_tracks:
            if idx not in matched_tracks:
                self._tracks[idx].lost_frames += 1

        # Create new tracks for unmatched high-confidence detections
        for det in unmatched_high:
            self._tracks.append(
                LocalTrack(
                    local_track_id=self._next_id,
                    bbox=det.bbox,
                    score=det.score,
                )
            )
            self._next_id += 1

        # Prune expired tracks
        self._tracks = [t for t in self._tracks if t.lost_frames <= self.max_lost]
        return [t for t in self._tracks if t.lost_frames == 0]
