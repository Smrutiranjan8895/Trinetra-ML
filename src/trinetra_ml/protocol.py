"""Shared Node <-> Python WebSocket message schemas (Phase 0 base contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CameraZone = Literal[
    "ENTRY",
    "QUEUE",
    "PRE_VERIFICATION",
    "FACE_STATION",
    "VOTING_ENTRY",
    "EXIT",
    "UNASSIGNED",
]

CameraStatus = Literal["online", "offline", "paused"]
LivenessStatus = Literal["pass", "fail", "uncertain"]


class DuplicateCandidate(BaseModel):
    voter_id: str = Field(min_length=1)
    score: float = Field(ge=-1.0, le=1.0)


class ReidSightingEvent(BaseModel):
    type: Literal["reid_sighting"] = "reid_sighting"
    event_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    local_track_id: int = Field(ge=0)
    global_track_id: str = Field(min_length=1)
    bbox: tuple[int, int, int, int]
    similarity: float = Field(ge=-1.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    frame_ref: str = Field(min_length=1)


class FaceResultEvent(BaseModel):
    type: Literal["face_result"] = "face_result"
    event_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    claimed_voter_id: str = Field(min_length=1)
    face_score: float = Field(ge=-1.0, le=1.0)
    liveness: LivenessStatus
    quality: float = Field(ge=0.0, le=1.0)
    duplicate_candidates: list[DuplicateCandidate] = Field(default_factory=list)


class CameraConfigCommand(BaseModel):
    type: Literal["camera_config"] = "camera_config"
    camera_id: str = Field(min_length=1)
    zone: CameraZone
    status: CameraStatus
    fps: int = Field(default=4, ge=1, le=30)


class StartFaceScanCommand(BaseModel):
    type: Literal["start_face_scan"] = "start_face_scan"
    session_id: str = Field(min_length=1)
    claimed_voter_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
