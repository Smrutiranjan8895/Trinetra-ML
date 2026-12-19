import asyncio
import json
import unittest
from unittest.mock import patch

import numpy as np

from trinetra_ml.capture.frame_queue import encode_binary_frame, encode_jpeg_bgr
from trinetra_ml.config import load_config
from trinetra_ml.face.detector import DetectedFace
from trinetra_ml.worker import TrinetraMlWorker


class _FakeWs:
    def __init__(self) -> None:
        self.sent: list[str | bytes] = []

    async def send(self, data: str | bytes) -> None:
        self.sent.append(data)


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
        return [DetectedFace(bbox=(85.0, 85.0, 235.0, 235.0), score=0.95, landmarks=lm)]


class WorkerDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_handles_gallery_sync_enroll_and_face_scan(self) -> None:
        cfg = load_config({"ML_WORKER_SECRET": "test-worker-secret-min-16-chars"})
        worker = TrinetraMlWorker(config=cfg, models_dir="__nonexistent__")
        # Use stub detector so synthetic frames don't need Haar cascade hits
        worker.detector = _StubDetector()  # type: ignore[assignment]
        worker.face_pipeline.detector = _StubDetector()  # type: ignore[assignment]

        ws = _FakeWs()

        # 1. Configure camera
        await worker._handle_text_command(
            ws,
            json.dumps(
                {
                    "type": "camera_config",
                    "camera_id": "cam-face",
                    "zone": "FACE_STATION",
                    "status": "online",
                    "fps": 4,
                }
            ),
        )
        self.assertIn("cam-face", worker.camera_configs)

        # 2. Push two live binary JPEG frames with slight motion
        rng = np.random.default_rng(7)
        for shift in range(2):
            img = np.full((320, 320, 3), 140, dtype=np.uint8)
            img[110 + shift * 5 : 210 + shift * 5, 110:210] = (50, 90, 180)
            noise = rng.integers(-15, 16, size=img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            pkt = encode_binary_frame("cam-face", encode_jpeg_bgr(img))
            await worker._handle_binary_frame(pkt)

        # 3. Sync face gallery command
        await worker._handle_text_command(
            ws,
            json.dumps(
                {
                    "type": "sync_face_gallery",
                    "templates": [{"voter_id": "V1001", "embedding": [1.0] + [0.0] * 511}],
                }
            ),
        )
        self.assertEqual(worker.gallery.count(), 1)

        # 4. Trigger enrollment and face scan (with short sleep patch for fast unit test)
        async def fast_sleep(_sec: float) -> None:
            return None

        with patch("trinetra_ml.worker.asyncio.sleep", side_effect=fast_sleep):
            await worker._execute_enroll(
                ws,
                worker.camera_configs and __import__("trinetra_ml.protocol", fromlist=["EnrollVoterCommand"]).EnrollVoterCommand(
                    voter_id="V1002",
                    camera_id="cam-face",
                    frames_required=2,
                ),
            )
            await worker._execute_face_scan(
                ws,
                __import__("trinetra_ml.protocol", fromlist=["StartFaceScanCommand"]).StartFaceScanCommand(
                    session_id="sess-99",
                    claimed_voter_id="V1002",
                    camera_id="cam-face",
                ),
            )

        self.assertEqual(len(ws.sent), 2)
        enroll_msg = json.loads(ws.sent[0])
        scan_msg = json.loads(ws.sent[1])
        self.assertEqual(enroll_msg["type"], "enroll_result")
        self.assertTrue(enroll_msg["success"])
        self.assertEqual(scan_msg["type"], "face_result")
        self.assertEqual(scan_msg["claimed_voter_id"], "V1002")
        self.assertGreater(scan_msg["face_score"], 0.85)


if __name__ == "__main__":
    unittest.main()
