"""Shared Node <-> Python WebSocket message schemas."""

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
    bbox: tuple[float, float, float, float]
    similarity: float = Field(ge=-1.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    frame_ref: str = Field(min_length=1)


class TrackCandidate(BaseModel):
    track_id: str = Field(min_length=1)
    area: float = Field(ge=0.0)


class FaceResultEvent(BaseModel):
    type: Literal["face_result"] = "face_result"
    event_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    claimed_voter_id: str = Field(min_length=1)
    face_score: float = Field(ge=-1.0, le=1.0)
    liveness: LivenessStatus
    quality: float = Field(ge=0.0, le=1.0)
    duplicate_candidates: list[DuplicateCandidate] = Field(default_factory=list)
    track_id: str | None = None
    track_candidates: list[TrackCandidate] = Field(default_factory=list)


class EnrollResultEvent(BaseModel):
    type: Literal["enroll_result"] = "enroll_result"
    event_id: str = Field(min_length=1)
    voter_id: str = Field(min_length=1)
    success: bool
    embedding: list[float] | None = None
    quality: float | None = Field(default=None, ge=0.0, le=1.0)
    error: str | None = None


class WorkerHealthEvent(BaseModel):
    type: Literal["worker_health"] = "worker_health"
    worker_id: str = Field(min_length=1)
    device: Literal["cpu", "cuda"] = "cpu"
    fps_by_camera: dict[str, float] = Field(default_factory=dict)
    queue_depth: int = Field(default=0, ge=0)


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


class EnrollVoterCommand(BaseModel):
    type: Literal["enroll_voter"] = "enroll_voter"
    voter_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    frames_required: int = Field(default=5, ge=1, le=10)


class FaceGalleryEntry(BaseModel):
    voter_id: str = Field(min_length=1)
    embedding: list[float] = Field(min_length=1)


class SyncFaceGalleryCommand(BaseModel):
    type: Literal["sync_face_gallery"] = "sync_face_gallery"
    templates: list[FaceGalleryEntry] = Field(default_factory=list)


class ResetGalleryCommand(BaseModel):
    type: Literal["reset_gallery"] = "reset_gallery"
