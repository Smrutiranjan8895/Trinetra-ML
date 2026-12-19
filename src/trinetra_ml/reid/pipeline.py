"""Multi-camera Re-ID Pipeline combining YOLO detection, ByteTrack, OSNet, and topology association."""

from __future__ import annotations

import uuid

import cv2
import numpy as np

from trinetra_ml.capture.frame_queue import encode_jpeg_bgr
from trinetra_ml.evidence.evidence_store import EvidenceStore
from trinetra_ml.face.detector import DetectedFace
from trinetra_ml.protocol import CameraZone, ReidSightingEvent, TrackCandidate
from trinetra_ml.reid.associator import GlobalTrackAssociator
from trinetra_ml.reid.osnet_embedder import OsnetEmbedder, assess_person_crop_quality
from trinetra_ml.reid.person_detector import PersonDetector
from trinetra_ml.reid.tracker import ByteTracker, LocalTrack


def _point_in_box(px: float, py: float, box: tuple[float, float, float, float]) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


class ReidPipeline:
    """Processes per-camera frames into cross-camera P-labels and annotated video frames."""

    def __init__(
        self,
        detector: PersonDetector,
        embedder: OsnetEmbedder,
        associator: GlobalTrackAssociator,
        evidence: EvidenceStore,
        min_crop_height: int = 96,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.associator = associator
        self.evidence = evidence
        self.min_crop_height = min_crop_height
        self._trackers: dict[str, ByteTracker] = {}
        self._latest_local_tracks: dict[str, list[LocalTrack]] = {}

    def reset(self) -> None:
        self.associator.reset()
        self.evidence.clear()
        self._trackers.clear()
        self._latest_local_tracks.clear()

    def process_frame(
        self,
        camera_id: str,
        zone: CameraZone,
        frame_bgr: np.ndarray,
        ts_s: float,
    ) -> tuple[list[ReidSightingEvent], np.ndarray]:
        detections = self.detector.detect(frame_bgr)
        tracker = self._trackers.setdefault(camera_id, ByteTracker())
        active_tracks = tracker.update(detections)
        self._latest_local_tracks[camera_id] = active_tracks

        sightings: list[ReidSightingEvent] = []
        annotated = frame_bgr.copy()

        for lt in active_tracks:
            x1, y1, x2, y2 = (int(v) for v in lt.bbox)
            passed, quality, _ = assess_person_crop_quality(
                frame_bgr, lt.bbox, min_height_px=self.min_crop_height
            )
            global_id = self.associator.get_global_id_for_local(camera_id, lt.local_track_id) or ""
            sim = 0.0

            if passed:
                crop = frame_bgr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
                emb = self.embedder.embed(crop)
                global_id, sim = self.associator.observe(
                    camera_id=camera_id,
                    zone=zone,
                    local_track_id=lt.local_track_id,
                    embedding=emb,
                    ts_s=ts_s,
                )
                if global_id:
                    frame_ref = self.evidence.put_jpeg(encode_jpeg_bgr(annotated, quality=65))
                    sightings.append(
                        ReidSightingEvent(
                            event_id=str(uuid.uuid4()),
                            camera_id=camera_id,
                            local_track_id=lt.local_track_id,
                            global_track_id=global_id,
                            bbox=(float(x1), float(y1), float(x2 - x1), float(y2 - y1)),
                            similarity=float(np.clip(sim, -1.0, 1.0)),
                            quality=float(quality),
                            frame_ref=frame_ref,
                        )
                    )

            label = global_id if global_id else f"L{lt.local_track_id}"
            color = (34, 197, 94) if global_id else (148, 163, 184)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                f"{label} {sim:.2f}" if global_id else label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        return sightings, annotated

    def resolve_face_station_track(
        self,
        camera_id: str,
        faces: list[DetectedFace],
    ) -> tuple[str | None, list[TrackCandidate]]:
        """
        Bind the FACE_STATION scan to the track matching the largest face (TRD §9.2).
        If two faces are within 20% area of each other, return track_candidates for officer disambiguation.
        """
        if not faces:
            return None, []
        local_tracks = self._latest_local_tracks.get(camera_id, [])
        if not local_tracks:
            return None, []

        candidates: list[TrackCandidate] = []
        for f in faces:
            fcx = 0.5 * (f.bbox[0] + f.bbox[2])
            fcy = 0.5 * (f.bbox[1] + f.bbox[3])
            for lt in local_tracks:
                if _point_in_box(fcx, fcy, lt.bbox):
                    gid = self.associator.get_global_id_for_local(camera_id, lt.local_track_id)
                    if gid:
                        candidates.append(TrackCandidate(track_id=gid, area=float(f.area)))
                    break

        if not candidates:
            return None, []

        candidates.sort(key=lambda c: c.area, reverse=True)
        primary = candidates[0]
        if len(candidates) >= 2:
            second = candidates[1]
            if primary.area > 0 and (primary.area - second.area) / primary.area <= 0.20:
                return primary.track_id, candidates[:2]
        return primary.track_id, []
