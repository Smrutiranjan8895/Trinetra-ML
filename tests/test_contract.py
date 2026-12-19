import json
import unittest
from pathlib import Path

import jsonschema

from trinetra_ml.protocol import (
    CameraConfigCommand,
    EnrollResultEvent,
    EnrollVoterCommand,
    FaceGalleryEntry,
    FaceResultEvent,
    ReidSightingEvent,
    ResetGalleryCommand,
    StartFaceScanCommand,
    SyncFaceGalleryCommand,
    WorkerHealthEvent,
)

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "contract" / "trinetra_contract.schema.json"


class ContractValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def test_ml_to_node_models_match_exported_json_schema(self) -> None:
        defs = self.contract["definitions"]

        reid = ReidSightingEvent(
            event_id="evt-c1",
            camera_id="cam-queue",
            local_track_id=1,
            global_track_id="P1",
            bbox=(10, 20, 100, 220),
            similarity=0.81,
            quality=0.75,
            frame_ref="f_001",
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=reid, schema=defs["ReidSighting"])

        face = FaceResultEvent(
            event_id="evt-c2",
            session_id="sess_1",
            claimed_voter_id="V1001",
            face_score=0.82,
            liveness="pass",
            quality=0.91,
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=face, schema=defs["FaceResult"])

        enroll = EnrollResultEvent(
            event_id="evt-c3",
            voter_id="V1001",
            success=True,
            embedding=[0.1, 0.2, 0.3],
            quality=0.89,
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=enroll, schema=defs["EnrollResult"])

        health = WorkerHealthEvent(
            worker_id="w1",
            device="cpu",
            fps_by_camera={"cam-face": 4.0},
            queue_depth=1,
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=health, schema=defs["WorkerHealth"])

    def test_node_to_ml_models_match_exported_json_schema(self) -> None:
        defs = self.contract["definitions"]

        cam = CameraConfigCommand(
            camera_id="cam-queue",
            zone="QUEUE",
            status="online",
            fps=4,
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=cam, schema=defs["CameraConfigCmd"])

        scan = StartFaceScanCommand(
            session_id="sess_1",
            claimed_voter_id="V1001",
            camera_id="cam-face",
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=scan, schema=defs["StartFaceScanCmd"])

        enroll_cmd = EnrollVoterCommand(
            voter_id="V1001",
            camera_id="cam-face",
            frames_required=5,
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=enroll_cmd, schema=defs["EnrollVoterCmd"])

        sync_cmd = SyncFaceGalleryCommand(
            templates=[FaceGalleryEntry(voter_id="V1001", embedding=[0.25, 0.75])]
        ).model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=sync_cmd, schema=defs["SyncFaceGalleryCmd"])

        reset_cmd = ResetGalleryCommand().model_dump(mode="json", exclude_none=True)
        jsonschema.validate(instance=reset_cmd, schema=defs["ResetGalleryCmd"])


if __name__ == "__main__":
    unittest.main()
