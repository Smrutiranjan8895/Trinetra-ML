import unittest

import cv2
import numpy as np

from trinetra_ml.evidence.evidence_store import EvidenceStore
from trinetra_ml.face.detector import DetectedFace
from trinetra_ml.reid.associator import GlobalTrackAssociator, is_topology_plausible
from trinetra_ml.reid.osnet_embedder import OsnetEmbedder, assess_person_crop_quality
from trinetra_ml.reid.person_detector import PersonDetection
from trinetra_ml.reid.pipeline import ReidPipeline
from trinetra_ml.reid.tracker import ByteTracker


def _make_person_frame(upper_bgr: tuple[int, int, int], lower_bgr: tuple[int, int, int]) -> np.ndarray:
    img = np.full((320, 240, 3), 220, dtype=np.uint8)
    # Draw crisp patterned person box at (60, 40, 160, 280)
    cv2.rectangle(img, (60, 40), (160, 155), upper_bgr, -1)
    cv2.rectangle(img, (60, 155), (160, 280), lower_bgr, -1)
    # Add edges/texture so crop sharpness passes quality gate
    cv2.line(img, (60, 100), (160, 100), (25, 25, 25), 2)
    cv2.line(img, (110, 40), (110, 280), (240, 240, 240), 2)
    return img


class _StubPersonDetector:
    def __init__(self, boxes: list[tuple[float, float, float, float]]) -> None:
        self.boxes = boxes

    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        return [PersonDetection(bbox=b, score=0.92) for b in self.boxes]


class ReidPipelineTests(unittest.TestCase):
    def test_bytetracker_preserves_id_through_low_conf_occlusion(self) -> None:
        tracker = ByteTracker(high_thresh=0.5, low_thresh=0.2, iou_thresh=0.25)
        t1 = tracker.update([PersonDetection((50, 40, 150, 260), 0.90)])
        self.assertEqual(len(t1), 1)
        first_id = t1[0].local_track_id

        # Brief partial occlusion drops score to 0.30 (Stage 2 recovery)
        t2 = tracker.update([PersonDetection((54, 42, 154, 262), 0.30)])
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0].local_track_id, first_id)

    def test_topology_gate_and_associator_margin_and_exited_reappearance(self) -> None:
        # Physically impossible jump ENTRY -> EXIT in 1.0s blocked
        self.assertFalse(is_topology_plausible("ENTRY", "EXIT", dt_s=1.0, t_gap_max_s=120.0, exited=False))
        # Valid ENTRY -> QUEUE transition allowed
        self.assertTrue(is_topology_plausible("ENTRY", "QUEUE", dt_s=8.0, t_gap_max_s=120.0, exited=False))
        # Exited track re-appearing even after t_gap_max_s allowed
        self.assertTrue(is_topology_plausible("EXIT", "ENTRY", dt_s=600.0, t_gap_max_s=120.0, exited=True))

        assoc = GlobalTrackAssociator(t_assoc=0.60, t_margin=0.05, min_crops_for_match=1)
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        gid1, _ = assoc.observe("cam-entry", "ENTRY", 1, v1, ts_s=10.0)
        self.assertEqual(gid1, "P1")

        gid2, _ = assoc.observe("cam-entry", "ENTRY", 2, v2, ts_s=11.0)
        self.assertEqual(gid2, "P2")

        # Ambiguous probe equally similar to P1 and P2 creates new P3 instead of guessing
        ambig = np.array([0.71, 0.70, 0.0], dtype=np.float32)
        gid3, _ = assoc.observe("cam-queue", "QUEUE", 5, ambig, ts_s=20.0)
        self.assertEqual(gid3, "P3")

        # Clear match to P1 across camera at EXIT marks P1 exited, then re-appears at QUEUE
        gid_exit, sim_exit = assoc.observe("cam-exit", "EXIT", 8, v1, ts_s=35.0)
        self.assertEqual(gid_exit, "P1")
        self.assertGreater(sim_exit, 0.9)
        self.assertTrue(assoc.get_track("P1").exited)  # type: ignore[union-attr]

        gid_reenter, _ = assoc.observe("cam-queue", "QUEUE", 12, v1, ts_s=300.0)
        self.assertEqual(gid_reenter, "P1")

    def test_reid_pipeline_cross_camera_and_face_station_disambiguation(self) -> None:
        frame = _make_person_frame((20, 40, 200), (160, 40, 40))
        ok, quality, _ = assess_person_crop_quality(frame, (60, 40, 160, 280), min_height_px=96)
        self.assertTrue(ok)
        self.assertGreater(quality, 0.4)

        pipeline = ReidPipeline(
            detector=_StubPersonDetector([(60, 40, 160, 280)]),  # type: ignore[arg-type]
            embedder=OsnetEmbedder(None),
            associator=GlobalTrackAssociator(t_assoc=0.60, t_margin=0.05, min_crops_for_match=1),
            evidence=EvidenceStore(max_items=50),
            min_crop_height=96,
        )

        # Entry sighting creates P1
        s1, _ = pipeline.process_frame("cam-entry", "ENTRY", frame, ts_s=1.0)
        self.assertEqual(len(s1), 1)
        self.assertEqual(s1[0].global_track_id, "P1")

        # Same person at FACE_STATION reuses P1
        s2, _ = pipeline.process_frame("cam-face", "FACE_STATION", frame, ts_s=10.0)
        self.assertEqual(len(s2), 1)
        self.assertEqual(s2[0].global_track_id, "P1")

        # Two faces within 20% area in two tracks trigger disambiguation candidates
        two_box_pipeline = ReidPipeline(
            detector=_StubPersonDetector([(10, 40, 90, 280), (130, 40, 220, 280)]),  # type: ignore[arg-type]
            embedder=OsnetEmbedder(None),
            associator=GlobalTrackAssociator(t_assoc=0.60, t_margin=0.05, min_crops_for_match=1),
            evidence=EvidenceStore(max_items=50),
            min_crop_height=96,
        )
        two_frame = np.full((320, 240, 3), 220, dtype=np.uint8)
        cv2.rectangle(two_frame, (10, 40), (90, 280), (20, 180, 30), -1)
        cv2.line(two_frame, (10, 120), (90, 120), (250, 250, 250), 2)
        cv2.rectangle(two_frame, (130, 40), (220, 280), (180, 30, 30), -1)
        cv2.line(two_frame, (130, 120), (220, 120), (250, 250, 250), 2)
        two_box_pipeline.process_frame("cam-face", "FACE_STATION", two_frame, ts_s=5.0)

        f1 = DetectedFace(bbox=(25, 50, 75, 100), score=0.95, landmarks=np.zeros((5, 2), np.float32))
        f2 = DetectedFace(bbox=(150, 50, 198, 98), score=0.94, landmarks=np.zeros((5, 2), np.float32))
        primary, cands = two_box_pipeline.resolve_face_station_track("cam-face", [f1, f2])
        self.assertIsNotNone(primary)
        self.assertEqual(len(cands), 2)


if __name__ == "__main__":
    unittest.main()
