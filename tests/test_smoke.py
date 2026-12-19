import unittest

from pydantic import ValidationError

from trinetra_ml.config import load_config
from trinetra_ml.protocol import (
    CameraConfigCommand,
    FaceResultEvent,
    ReidSightingEvent,
)


class SmokeTests(unittest.TestCase):
    def test_config_validation_rejects_short_secret(self) -> None:
        with self.assertRaises(ValidationError):
            load_config({"ML_WORKER_SECRET": "short"})

    def test_config_validation_succeeds_with_valid_env(self) -> None:
        cfg = load_config({"ML_WORKER_SECRET": "super-secret-ml-worker-key"})
        self.assertEqual(cfg.ml_device, "cpu")
        self.assertEqual(cfg.t_assoc, 0.60)

    def test_protocol_models_validate_sample_payloads(self) -> None:
        sighting = ReidSightingEvent(
            event_id="evt-1",
            camera_id="cam-1",
            local_track_id=1,
            global_track_id="P1",
            bbox=(10, 20, 100, 220),
            similarity=0.81,
            quality=0.75,
            frame_ref="f_001",
        )
        self.assertEqual(sighting.global_track_id, "P1")

        face = FaceResultEvent(
            event_id="evt-2",
            session_id="s_1",
            claimed_voter_id="V1001",
            face_score=0.82,
            liveness="pass",
            quality=0.91,
        )
        self.assertEqual(face.liveness, "pass")

        cmd = CameraConfigCommand(camera_id="cam-1", zone="QUEUE", status="online", fps=4)
        self.assertEqual(cmd.zone, "QUEUE")


if __name__ == "__main__":
    unittest.main()
