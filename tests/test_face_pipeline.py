import unittest

import cv2
import numpy as np

from trinetra_ml.face.detector import DetectedFace
from trinetra_ml.face.embedder import FaceEmbedder
from trinetra_ml.face.liveness import FaceLivenessChecker
from trinetra_ml.face.pipeline import FacePipeline
from trinetra_ml.face.quality import assess_face_quality, measure_temporal_liveness_motion
from trinetra_ml.gallery.face_gallery import FaceGallery


def _make_textured_face_frame(seed: int = 1, eye_blink: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((320, 320, 3), 130, dtype=np.uint8)
    # Draw crisp high-contrast synthetic facial features inside [80..240, 80..240]
    cv2.circle(img, (160, 160), 75, (185, 165, 150), -1)
    cv2.circle(img, (132, 138), 10 if not eye_blink else 2, (25, 25, 25), -1)
    cv2.circle(img, (188, 138), 10 if not eye_blink else 2, (25, 25, 25), -1)
    cv2.line(img, (160, 145), (160, 178), (70, 60, 55), 3)
    cv2.ellipse(img, (160, 198), (24, 9), 0, 0, 180, (60, 40, 40), 3)
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class _StubDetector:
    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        lm = np.array(
            [
                [132.0, 138.0],
                [188.0, 138.0],
                [160.0, 165.0],
                [136.0, 198.0],
                [184.0, 198.0],
            ],
            dtype=np.float32,
        )
        return [DetectedFace(bbox=(85.0, 85.0, 235.0, 235.0), score=0.98, landmarks=lm)]


class FacePipelineTests(unittest.TestCase):
    def test_quality_gate_rejects_small_and_blurry_faces(self) -> None:
        sharp = _make_textured_face_frame(seed=1)
        ok_report = assess_face_quality(sharp, (85.0, 85.0, 235.0, 235.0))
        self.assertTrue(ok_report.passed)

        small_report = assess_face_quality(sharp, (10.0, 10.0, 40.0, 40.0))
        self.assertFalse(small_report.passed)

        flat = np.full((320, 320, 3), 120, dtype=np.uint8)
        blur_report = assess_face_quality(flat, (85.0, 85.0, 235.0, 235.0))
        self.assertFalse(blur_report.passed)

    def test_temporal_liveness_distinguishes_static_spoof_from_live_motion(self) -> None:
        static_frame = _make_textured_face_frame(seed=1, eye_blink=False)
        crop = static_frame[85:235, 85:235]
        static_ok, static_delta = measure_temporal_liveness_motion([crop, crop.copy(), crop.copy()])
        self.assertFalse(static_ok)
        self.assertLess(static_delta, 0.5)

        blink_frame = _make_textured_face_frame(seed=2, eye_blink=True)
        crop_blink = blink_frame[85:235, 85:235]
        live_ok, live_delta = measure_temporal_liveness_motion([crop, crop_blink, crop])
        self.assertTrue(live_ok)
        self.assertGreater(live_delta, 1.6)

    def test_enroll_and_verify_1to1_and_1toN_duplicate_detection(self) -> None:
        gallery = FaceGallery()
        pipeline = FacePipeline(
            detector=_StubDetector(),  # type: ignore[arg-type]
            embedder=FaceEmbedder(None),
            liveness=FaceLivenessChecker(None),
            gallery=gallery,
            dup_threshold=0.5,
        )

        f1 = _make_textured_face_frame(seed=10, eye_blink=False)
        f2 = _make_textured_face_frame(seed=11, eye_blink=True)
        enroll = pipeline.enroll_from_frames("V1001", [f1, f2], frames_required=2)
        self.assertTrue(enroll.success)
        self.assertIsNotNone(enroll.embedding)
        self.assertEqual(gallery.count(), 1)

        # Claiming V1001 with live frames yields high 1:1 score and pass liveness
        res_same = pipeline.verify_from_frames("sess-1", "V1001", [f1, f2])
        self.assertGreater(res_same.face_score, 0.9)
        self.assertEqual(res_same.liveness, "pass")
        self.assertEqual(res_same.duplicate_candidates, [])

        # Claiming V9999 with V1001's face flags V1001 in 1:N duplicate_candidates
        res_dup = pipeline.verify_from_frames("sess-2", "V9999", [f1, f2])
        self.assertEqual(res_dup.face_score, 0.0)
        self.assertTrue(any(d.voter_id == "V1001" for d in res_dup.duplicate_candidates))


if __name__ == "__main__":
    unittest.main()
